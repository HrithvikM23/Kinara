//! YOLOX person detector + RTMPose / RTMW (WholeBody-133) ONNX inference backend.

use anyhow::Result;
use glam::{Vec2, Vec3};
use crate::video::RgbImage;
use ort::session::Session;
use std::path::Path;

use crate::inference::mediapipe::run_hand_landmarker_crop;
use crate::inference::models::{
    build_ort_session, decode_simcc_2d, ensure_model, nms_boxes, top_left_letterbox_rgb,
    ExecutionBackend, IoUTracker, ModelId,
};
use crate::skeleton::{BoundingBox, MixamoRig, Point, PoseFrame};
use crate::solver::hand_constraints::try_apply_hand_landmarks;
use crate::solver::{HandRotationCache, PoseRetargeter, SolveContext};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YoloxVariant {
    TinyHumanArt,
    Coco,
}

pub struct YoloxDetector {
    session: Session,
    input_w: usize,
    input_h: usize,
    is_nms_baked: bool,
}

impl YoloxDetector {
    pub fn load(
        model_dir: &Path,
        backend: ExecutionBackend,
        variant: YoloxVariant,
    ) -> Result<Self> {
        let id = match variant {
            YoloxVariant::TinyHumanArt => ModelId::YoloxTinyHumanArt,
            YoloxVariant::Coco => ModelId::YoloxCoco,
        };
        let path = ensure_model(model_dir, id)?;
        let session = build_ort_session(&path, backend)?;

        let mut input_h = 640;
        let mut input_w = 640;
        if let Some(inp) = session.inputs().first() {
            if let ort::value::ValueType::Tensor { shape, .. } = inp.dtype() {
                if shape.len() == 4 && shape[2] > 0 && shape[3] > 0 {
                    input_h = shape[2] as usize;
                    input_w = shape[3] as usize;
                }
            }
        }
        // NMS-baked YOLOX exports emit a float detection tensor plus an Int64 label tensor.
        // Relying on the output count alone misparsed two-output raw exports; keying off the
        // integer label tensor is unambiguous.
        let is_nms_baked = session
            .outputs()
            .iter()
            .any(|o| o.dtype().tensor_type() == Some(ort::value::TensorElementType::Int64));
        Ok(Self {
            session,
            input_w,
            input_h,
            is_nms_baked,
        })
    }

    pub fn detect_people(
        &mut self,
        img: &RgbImage,
        score_thresh: f32,
        max_people: usize,
    ) -> Result<Vec<BoundingBox>> {
        let (hwc, scale) =
            top_left_letterbox_rgb(img, self.input_w, self.input_h, [114.0, 114.0, 114.0]);
        let mut nchw = vec![0.0_f32; 3 * self.input_h * self.input_w];
        let plane = self.input_h * self.input_w;
        // MMDeploy / OpenCV YOLOX expects BGR [0..255] float32 NCHW
        for (i, &[r, g, b]) in hwc.iter().enumerate() {
            nchw[i] = b;
            nchw[plane + i] = g;
            nchw[2 * plane + i] = r;
        }
        let tensor = ort::value::Tensor::from_array(([1, 3, self.input_h, self.input_w], nchw))?;
        let outputs = self.session.run(ort::inputs![tensor])?;

        let mut candidates: Vec<BoundingBox> = Vec::new();
        if scale <= 1e-6 {
            return Ok(candidates);
        }
        if self.is_nms_baked {
            if outputs.len() < 2 {
                return Ok(candidates);
            }
            let (s_det, dets) = outputs[0].try_extract_tensor::<f32>()?;
            let (_, labels) = outputs[1].try_extract_tensor::<i64>()?;
            let count = if s_det.len() >= 2 && s_det[1] > 0 {
                (s_det[1] as usize).min(dets.len() / 5)
            } else {
                0
            };
            for i in 0..count {
                if labels.get(i).copied().unwrap_or(-1) != 0 {
                    continue;
                }
                let base = i * 5;
                let score = dets[base + 4];
                if score < score_thresh {
                    continue;
                }
                let x1 = dets[base] / scale;
                let y1 = dets[base + 1] / scale;
                let x2 = dets[base + 2] / scale;
                let y2 = dets[base + 3] / scale;
                candidates.push(BoundingBox::from_xyxy(x1, y1, x2, y2, score));
            }
        } else {
            if outputs.len() < 1 {
                return Ok(candidates);
            }
            let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
            let num_anchors = if shape.len() >= 2 && shape[1] > 0 {
                shape[1] as usize
            } else {
                0
            };
            let stride = if shape.len() >= 3 && shape[2] > 0 {
                shape[2] as usize
            } else {
                85
            };
            let mut grids: Vec<(f32, f32, f32)> = Vec::with_capacity(num_anchors);
            for &s_val in &[8usize, 16, 32] {
                let gw = self.input_w / s_val;
                let gh = self.input_h / s_val;
                for y in 0..gh {
                    for x in 0..gw {
                        grids.push((x as f32, y as f32, s_val as f32));
                    }
                }
            }
            if stride < 6 || scale <= 1e-6 {
                return Ok(Vec::new());
            }
            let n = num_anchors.min(grids.len()).min(data.len() / stride);
            for i in 0..n {
                let row = &data[i * stride..(i + 1) * stride];
                let obj = row[4];
                let person_score = obj * row[5]; // class 0 = person
                if person_score < score_thresh {
                    continue;
                }
                let (gx, gy, st) = grids[i];
                let cx = (row[0] + gx) * st / scale;
                let cy = (row[1] + gy) * st / scale;
                let bw = row[2].clamp(-20.0, 20.0).exp() * st / scale;
                let bh = row[3].clamp(-20.0, 20.0).exp() * st / scale;
                candidates.push(BoundingBox::from_xyxy(
                    cx - bw * 0.5,
                    cy - bh * 0.5,
                    cx + bw * 0.5,
                    cy + bh * 0.5,
                    person_score,
                ));
            }
            let keep = nms_boxes(&mut candidates, 0.45);
            candidates = keep.into_iter().map(|idx| candidates[idx]).collect();
        }

        let img_w = img.width() as f32;
        let img_h = img.height() as f32;
        let mut valid: Vec<BoundingBox> = candidates
            .into_iter()
            .filter_map(|b| clip_person_box(b, img_w, img_h))
            .collect();
        valid.sort_by(|a, b| {
            (b.score * b.width * b.height).total_cmp(&(a.score * a.width * a.height))
        });
        valid.truncate(max_people);
        Ok(valid)
    }
}

fn clip_person_box(b: BoundingBox, img_w: f32, img_h: f32) -> Option<BoundingBox> {
    let x2 = b.x + b.width;
    let y2 = b.y + b.height;
    if ![b.x, b.y, x2, y2, b.score].into_iter().all(f32::is_finite) {
        return None;
    }
    let clipped = BoundingBox::from_xyxy(
        b.x.clamp(0.0, img_w),
        b.y.clamp(0.0, img_h),
        x2.clamp(0.0, img_w),
        y2.clamp(0.0, img_h),
        b.score,
    );
    (clipped.width >= 16.0 && clipped.height >= 16.0).then_some(clipped)
}

pub struct RtmposePipeline {
    detector: YoloxDetector,
    pose_session: Session,
    pose_w: usize,
    pose_h: usize,
    is_wholebody: bool,
    hand_session: Option<Session>,
    hand_3d_session: Option<Session>,
    tracker: IoUTracker,
    retargeters: HashMap<u64, PoseRetargeter>,
    last_good_coco: HashMap<u64, [Point; 17]>,
    hand_caches: HashMap<u64, HandRotationCache>,
    last_3d_hand_ts: HashMap<(u64, bool), f64>,
}

impl RtmposePipeline {
    pub fn load(
        model_dir: &Path,
        backend: ExecutionBackend,
        detector_variant: YoloxVariant,
        wholebody: bool,
        hands: bool,
    ) -> Result<Self> {
        let detector = YoloxDetector::load(model_dir, backend, detector_variant)?;
        let pose_id = if wholebody {
            ModelId::RtmposeWholebody
        } else {
            ModelId::RtmposeBody
        };
        let pose_path = ensure_model(model_dir, pose_id)?;
        let pose_session = build_ort_session(&pose_path, backend)?;
        let (mut pose_w, mut pose_h) = (192usize, 256usize);
        if let Some(inp) = pose_session.inputs().first() {
            if let ort::value::ValueType::Tensor { shape, .. } = inp.dtype() {
                if shape.len() == 4 && shape[2] > 0 && shape[3] > 0 {
                    pose_h = shape[2] as usize;
                    pose_w = shape[3] as usize;
                }
            }
        }

        let hand_3d_session = if hands {
            ensure_model(model_dir, ModelId::MpHand)
                .ok()
                .and_then(|p| build_ort_session(&p, backend).ok())
        } else {
            None
        };
        let hand_session = if !wholebody && hands {
            if hand_3d_session.is_none() {
                let hand_path = ensure_model(model_dir, ModelId::RtmposeHand)?;
                Some(build_ort_session(&hand_path, backend)?)
            } else {
                ensure_model(model_dir, ModelId::RtmposeHand)
                    .ok()
                    .and_then(|p| build_ort_session(&p, backend).ok())
            }
        } else {
            None
        };

        Ok(Self {
            detector,
            pose_session,
            pose_w,
            pose_h,
            is_wholebody: wholebody,
            hand_session,
            hand_3d_session,
            tracker: IoUTracker::default(),
            retargeters: HashMap::new(),
            last_good_coco: HashMap::new(),
            hand_caches: HashMap::new(),
            last_3d_hand_ts: HashMap::new(),
        })
    }

    pub fn process_frame(
        &mut self,
        img: &RgbImage,
        rig: &MixamoRig,
        frame_index: usize,
        timestamp: f64,
        body_ik: bool,
        hand_ik: bool,
    ) -> Result<PoseFrame> {
        let people = self.infer_people(img, rig, frame_index, timestamp, body_ik, hand_ik, 1)?;
        Ok(people
            .into_iter()
            .next()
            .map(|(_, p)| p)
            .unwrap_or_else(|| {
                PoseFrame::neutral(
                    rig,
                    frame_index,
                    timestamp,
                    Vec3::new(0.0, rig.rest[0].y, 0.0),
                )
            }))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn infer_people(
        &mut self,
        img: &RgbImage,
        rig: &MixamoRig,
        frame_index: usize,
        timestamp: f64,
        body_ik: bool,
        hand_ik: bool,
        max_people: usize,
    ) -> Result<Vec<(u64, PoseFrame)>> {
        let (img_w, img_h) = (img.width() as f32, img.height() as f32);
        let detections = self.detector.detect_people(img, 0.35, max_people)?;
        if detections.is_empty() {
            let _ = self.tracker.assign(&[]);
            self.retargeters.retain(|id, _| self.tracker.has_id(*id));
            self.last_good_coco.retain(|id, _| self.tracker.has_id(*id));
            self.hand_caches.retain(|id, _| self.tracker.has_id(*id));
            self.last_3d_hand_ts
                .retain(|(id, _), _| self.tracker.has_id(*id));
            return Ok(Vec::new());
        }
        let track_ids = self.tracker.assign(&detections);
        // Preserve continuity across a mid-clip identity change (single-subject case):
        // if one retargeter is about to vanish, carry its placement state to the new id
        // instead of snapping the root back to the origin.
        let continuity_source = if self.retargeters.len() == 1
            && self.retargeters.keys().any(|id| !self.tracker.has_id(*id))
        {
            self.retargeters.values().next().cloned()
        } else {
            None
        };
        self.retargeters.retain(|id, _| self.tracker.has_id(*id));
        self.last_good_coco.retain(|id, _| self.tracker.has_id(*id));
        self.hand_caches.retain(|id, _| self.tracker.has_id(*id));
        self.last_3d_hand_ts
            .retain(|(id, _), _| self.tracker.has_id(*id));
        let mut results = Vec::with_capacity(detections.len());

        for (bbox, track_id) in detections.into_iter().zip(track_ids) {
            let cx = bbox.x + bbox.width * 0.5;
            let cy = bbox.y + bbox.height * 0.5;
            let aspect = self.pose_w as f32 / self.pose_h as f32;
            let (crop_w, crop_h) = if bbox.width / bbox.height.max(1.0) > aspect {
                let w = bbox.width * 1.25;
                (w, w / aspect)
            } else {
                let h = bbox.height * 1.25;
                (h * aspect, h)
            };
            let crop_x = cx - crop_w * 0.5;
            let crop_y = cy - crop_h * 0.5;

            let nchw = prepare_imagenet_crop_nchw(
                img,
                crop_x,
                crop_y,
                crop_w,
                crop_h,
                self.pose_w,
                self.pose_h,
            );
            let input = ort::value::Tensor::from_array(([1, 3, self.pose_h, self.pose_w], nchw))?;
            let outputs = self.pose_session.run(ort::inputs![input])?;
            if outputs.len() < 2 {
                anyhow::bail!("Expected 2 SimCC output tensors, got {}", outputs.len());
            }
            let (sx_shape, sx_data) = outputs[0].try_extract_tensor::<f32>()?;
            let (sy_shape, sy_data) = outputs[1].try_extract_tensor::<f32>()?;
            if sx_shape.len() < 3
                || sy_shape.len() < 3
                || sx_shape[1] <= 0
                || sx_shape[2] <= 0
                || sy_shape[2] <= 0
            {
                anyhow::bail!(
                    "Unexpected SimCC tensor shape: {:?} / {:?}",
                    sx_shape,
                    sy_shape
                );
            }
            let kpts = decode_simcc_2d(
                sx_data,
                sy_data,
                sx_shape[1] as usize,
                [sx_shape[2] as usize, sy_shape[2] as usize],
                [crop_x, crop_y, crop_w, crop_h],
                [self.pose_w, self.pose_h],
            );

            let coco: [Point; 17] = if kpts.len() >= 17 {
                let mut c: [Point; 17] = std::array::from_fn(|i| kpts[i]);
                let avg_conf = c.iter().map(|p| p.confidence).sum::<f32>() / 17.0;
                if avg_conf < 0.08 {
                    self.last_good_coco.get(&track_id).copied().unwrap_or(c)
                } else {
                    if let Some(&prev) = self.last_good_coco.get(&track_id) {
                        sanitize_coco_frame(&mut c, &prev);
                    }
                    self.last_good_coco.insert(track_id, c);
                    c
                }
            } else {
                self.last_good_coco
                    .get(&track_id)
                    .copied()
                    .unwrap_or([Point::zero(); 17])
            };

            let feet6: Option<[Point; 6]> = if self.is_wholebody && kpts.len() >= 23 {
                Some(std::array::from_fn(|i| kpts[17 + i]))
            } else {
                None
            };
            let face68: Option<[Point; 68]> = if self.is_wholebody && kpts.len() >= 91 {
                Some(std::array::from_fn(|i| kpts[23 + i]))
            } else {
                None
            };

            let is_new_track = !self.retargeters.contains_key(&track_id);
            let retargeter = self.retargeters.entry(track_id).or_default();
            if is_new_track {
                if let Some(ref src) = continuity_source {
                    retargeter.inherit_continuity_from(src);
                }
            }
            let mut pose = retargeter.retarget_coco_2d(
                &coco,
                feet6.as_ref(),
                face68.as_ref(),
                rig,
                SolveContext {
                    img_size: [img_w, img_h],
                    frame_index,
                    timestamp,
                    body_ik,
                },
            );

            if hand_ik {
                for &(is_right, elbow_idx, wrist_idx, wb_offset) in &[
                    (false, 7usize, 9usize, 91usize),
                    (true, 8usize, 10usize, 112usize),
                ] {
                    let wb_hand: Option<[Point; 21]> =
                        if self.is_wholebody && kpts.len() >= wb_offset + 21 {
                            Some(std::array::from_fn(|i| kpts[wb_offset + i]))
                        } else {
                            None
                        };

                    // Prefer 3D hand crop inference (`mp_hand_cv.onnx`) for true Z depth; fall back to 2D.
                    let mut solved_3d = false;
                    if let Some(ref mut h3d) = self.hand_3d_session {
                        let wholebody_hint = wb_hand.as_ref().and_then(|hpts| {
                            let avg_c = hpts.iter().map(|p| p.confidence).sum::<f32>() / 21.0;
                            let w_pt = Vec2::new(hpts[0].x, hpts[0].y);
                            let m_pt = Vec2::new(hpts[9].x, hpts[9].y);
                            let delta = m_pt - w_pt;
                            let span = delta.length();
                            if avg_c >= 0.30 && span >= 12.0 {
                                let up = delta.normalize_or_zero();
                                let up = if up.length_squared() > 0.5 {
                                    up
                                } else {
                                    Vec2::new(0.0, -1.0)
                                };
                                Some((
                                    w_pt + up * (span * 0.8),
                                    up,
                                    (span * 3.0).clamp(64.0, img_w.max(img_h).max(64.0)),
                                    w_pt,
                                ))
                            } else {
                                None
                            }
                        });
                        let hint = wholebody_hint.or_else(|| {
                            if coco[wrist_idx].confidence < 0.30 {
                                return None;
                            }
                            let elbow = Vec2::new(coco[elbow_idx].x, coco[elbow_idx].y);
                            let wrist = Vec2::new(coco[wrist_idx].x, coco[wrist_idx].y);
                            let delta = wrist - elbow;
                            let len = delta.length();
                            if len >= 16.0 {
                                let up = delta.normalize_or_zero();
                                let up = if up.length_squared() > 0.5 {
                                    up
                                } else {
                                    Vec2::new(0.0, -1.0)
                                };
                                Some((
                                    wrist + up * (len * 0.35),
                                    up,
                                    (len * 1.5).clamp(64.0, img_w.max(img_h).max(64.0)),
                                    wrist,
                                ))
                            } else {
                                None
                            }
                        });
                        if let Some((center, up, side, expected_wrist)) = hint {
                            if let Some(hand) =
                                run_hand_landmarker_crop(h3d, img, center, up, side)?
                            {
                                let min_conf = if hand.palm_span_px < 18.0 { 0.48 } else { 0.35 };
                                // Reject tiny upscaled noise while still tracking clear hands in portrait/480p video.
                                if hand.palm_span_px >= 10.0
                                    && hand.wrist_px.distance(expected_wrist) <= side * 0.32
                                {
                                    solved_3d = try_apply_hand_landmarks(
                                        &hand.world,
                                        is_right,
                                        rig,
                                        &mut pose,
                                        min_conf,
                                        false,
                                    );
                                }
                            }
                        }
                    }
                    if solved_3d {
                        self.last_3d_hand_ts.insert((track_id, is_right), timestamp);
                    }
                    let recent_3d = self
                        .last_3d_hand_ts
                        .get(&(track_id, is_right))
                        .is_some_and(|&t| (timestamp - t) >= 0.0 && (timestamp - t) <= 0.25);
                    let mut solved_2d = false;
                    // Avoid snapping between 3D wrist roll and flat planar 2D hand on brief 3D dropouts.
                    if !solved_3d && !recent_3d {
                        if let Some(ref hpts) = wb_hand {
                            let avg_c = hpts.iter().map(|p| p.confidence).sum::<f32>() / 21.0;
                            let px_palm = (hpts[9].x - hpts[0].x).hypot(hpts[9].y - hpts[0].y);
                            if avg_c >= 0.30 && px_palm >= 12.0 {
                                solved_2d = apply_hand_2d(hpts, is_right, rig, &mut pose);
                            }
                        } else if let Some(ref mut hand_sess) = self.hand_session {
                            let elbow = coco[elbow_idx];
                            let wrist = coco[wrist_idx];
                            if wrist.confidence >= 0.15 {
                                let delta = Vec2::new(wrist.x - elbow.x, wrist.y - elbow.y);
                                let len = delta.length().max(24.0);
                                let h_center = Vec2::new(wrist.x, wrist.y)
                                    + delta.normalize_or_zero() * (len * 0.35);
                                let h_side = (len * 1.4).clamp(48.0, img_w.max(img_h).max(48.0));
                                let hx = h_center.x - h_side * 0.5;
                                let hy = h_center.y - h_side * 0.5;
                                let h_nchw = prepare_imagenet_crop_nchw(
                                    img, hx, hy, h_side, h_side, 256, 256,
                                );
                                let h_in =
                                    ort::value::Tensor::from_array(([1, 3, 256, 256], h_nchw))?;
                                let h_out = hand_sess.run(ort::inputs![h_in])?;
                                if h_out.len() >= 2 {
                                    let (hsx_s, hsx) = h_out[0].try_extract_tensor::<f32>()?;
                                    let (hsy_s, hsy) = h_out[1].try_extract_tensor::<f32>()?;
                                    if hsx_s.len() >= 3
                                        && hsy_s.len() >= 3
                                        && hsx_s[1] > 0
                                        && hsx_s[2] > 0
                                        && hsy_s[2] > 0
                                    {
                                        let h_pts = decode_simcc_2d(
                                            hsx,
                                            hsy,
                                            hsx_s[1] as usize,
                                            [hsx_s[2] as usize, hsy_s[2] as usize],
                                            [hx, hy, h_side, h_side],
                                            [256, 256],
                                        );
                                        if h_pts.len() >= 21 {
                                            let arr: [Point; 21] =
                                                std::array::from_fn(|i| h_pts[i]);
                                            solved_2d =
                                                apply_hand_2d(&arr, is_right, rig, &mut pose);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let cache = self.hand_caches.entry(track_id).or_default();
                    if solved_3d || solved_2d {
                        cache.accept(is_right, rig, &mut pose);
                    } else {
                        cache.apply_decay(is_right, rig, &mut pose);
                    }
                }
            }
            results.push((track_id, pose));
        }

        Ok(results)
    }
}

fn prepare_imagenet_crop_nchw(
    img: &RgbImage,
    crop_x: f32,
    crop_y: f32,
    crop_w: f32,
    crop_h: f32,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
    const STD: [f32; 3] = [58.395, 57.12, 57.375];
    let plane = dst_w * dst_h;
    let mut nchw = vec![0.0_f32; 3 * plane];
    for ty in 0..dst_h {
        let sy = crop_y + ((ty as f32 + 0.5) / dst_h as f32) * crop_h;
        for tx in 0..dst_w {
            let sx = crop_x + ((tx as f32 + 0.5) / dst_w as f32) * crop_w;
            let [r, g, b] = crate::inference::models::sample_rgb_bilinear(img, sx, sy);
            let idx = ty * dst_w + tx;
            nchw[idx] = (r - MEAN[0]) / STD[0];
            nchw[plane + idx] = (g - MEAN[1]) / STD[1];
            nchw[2 * plane + idx] = (b - MEAN[2]) / STD[2];
        }
    }
    nchw
}

/// Retargets only the observed hand projections. Short apparent segments do
/// not establish finger curl or tell us which direction the palm faces in depth.
fn apply_hand_2d(
    pts: &[Point; 21],
    is_right: bool,
    rig: &MixamoRig,
    frame: &mut PoseFrame,
) -> bool {
    let px_palm = (pts[9].x - pts[0].x).hypot(pts[9].y - pts[0].y);
    if !px_palm.is_finite() || px_palm < 12.0 {
        return false;
    }
    let meters_per_px = (0.095 * rig.scale) / px_palm;
    let planar = pts.map(|p| {
        Point::new(
            (p.x - pts[0].x) * meters_per_px,
            -(p.y - pts[0].y) * meters_per_px,
            0.0,
            p.confidence,
        )
    });
    try_apply_hand_landmarks(&planar, is_right, rig, frame, 0.30, true)
}

/// Suppresses single-joint dropouts, limb phantom spikes, and contralateral limb stealing.
fn sanitize_coco_frame(c: &mut [Point; 17], prev: &[Point; 17]) {
    let sh_mid_p = Vec2::new((prev[5].x + prev[6].x) * 0.5, (prev[5].y + prev[6].y) * 0.5);
    let hip_mid_p = Vec2::new(
        (prev[11].x + prev[12].x) * 0.5,
        (prev[11].y + prev[12].y) * 0.5,
    );
    let sh_mid_c = Vec2::new((c[5].x + c[6].x) * 0.5, (c[5].y + c[6].y) * 0.5);
    let hip_mid_c = Vec2::new((c[11].x + c[12].x) * 0.5, (c[11].y + c[12].y) * 0.5);
    let torso_px = (sh_mid_p - hip_mid_p).length().max(24.0);
    let torso_shift = ((sh_mid_c - sh_mid_p) + (hip_mid_c - hip_mid_p)) * 0.5;
    let torso_shift = if torso_shift.is_finite() && torso_shift.length() < torso_px * 0.5 {
        torso_shift
    } else {
        Vec2::ZERO
    };
    let raw_c = *c;
    for i in 0..17 {
        let shifted_prev = Vec2::new(prev[i].x, prev[i].y) + torso_shift;
        let jump = Vec2::new(c[i].x - shifted_prev.x, c[i].y - shifted_prev.y).length();
        let hold_prev = if c[i].confidence < 0.22 && prev[i].confidence >= 0.25 {
            true
        } else if matches!(i, 7..=10 | 13..=16) {
            let spike = jump > torso_px * 0.58 && c[i].confidence < 0.52;
            let limb_steal = if matches!(i, 7..=10) {
                let opp = match i {
                    7 => 8,
                    8 => 7,
                    9 => 10,
                    _ => 9,
                };
                let parent = match i {
                    7 => 5,
                    8 => 6,
                    9 => 7,
                    _ => 8,
                };
                let dist_opp =
                    Vec2::new(raw_c[i].x - raw_c[opp].x, raw_c[i].y - raw_c[opp].y).length();
                let dist_parent =
                    Vec2::new(raw_c[i].x - c[parent].x, raw_c[i].y - c[parent].y).length();
                let prev_parent =
                    Vec2::new(shifted_prev.x - c[parent].x, shifted_prev.y - c[parent].y).length();
                let max_seg = if matches!(i, 7 | 8) { 1.25 } else { 1.45 };
                (c[i].confidence < 0.50
                    && raw_c[opp].confidence > 0.48
                    && dist_opp < torso_px * 0.30
                    && jump > torso_px * 0.40)
                    || (c[i].confidence < 0.50
                        && dist_parent > torso_px * max_seg
                        && prev_parent < torso_px * (max_seg - 0.15))
            } else {
                false
            };
            spike || limb_steal
        } else {
            jump > torso_px * 0.55 && c[i].confidence < 0.42 && prev[i].confidence >= 0.35
        };
        if hold_prev {
            let dst = if matches!(i, 7..=10 | 13..=16) {
                shifted_prev
            } else {
                Vec2::new(prev[i].x, prev[i].y)
            };
            // Ease toward sustained new detections after brief holds so a moving limb never teleports.
            let blend = if prev[i].confidence < 0.45 && c[i].confidence >= 0.35 {
                0.35
            } else {
                0.0
            };
            let nx = dst.x + (c[i].x - dst.x) * blend;
            let ny = dst.y + (c[i].y - dst.y) * blend;
            c[i] = Point::new(nx, ny, prev[i].z, (prev[i].confidence * 0.96).max(0.26));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires KINARA_RTMPOSE_TEST_IMAGE and KINARA_RTMPOSE_TEST_MODELS (local fixtures)"]
    fn rtmpose_detects_and_tracks_a_person_in_a_real_frame() {
        use crate::inference::models::{model_status, ModelStatus};

        let dir = std::env::var_os("KINARA_RTMPOSE_TEST_MODELS")
            .expect("set KINARA_RTMPOSE_TEST_MODELS to a prepopulated model directory");
        let dir = Path::new(&dir);
        for model in [
            ModelId::YoloxTinyHumanArt,
            ModelId::YoloxCoco,
            ModelId::RtmposeWholebody,
            ModelId::MpHand,
        ] {
            assert!(
                matches!(model_status(dir, model), ModelStatus::Ready(_)),
                "missing or incomplete test model {model:?} in {dir:?}"
            );
        }
        let path = std::env::var_os("KINARA_RTMPOSE_TEST_IMAGE")
            .expect("set KINARA_RTMPOSE_TEST_IMAGE to a full-body image");
        let img = crate::video::open_image_rgb(std::path::Path::new(&path)).unwrap();
        let rig = MixamoRig::default();
        for detector in [YoloxVariant::TinyHumanArt, YoloxVariant::Coco] {
            let mut pipeline =
                RtmposePipeline::load(dir, ExecutionBackend::Cpu, detector, true, true).unwrap();
            let first = pipeline
                .infer_people(&img, &rig, 0, 0.0, true, true, 1)
                .unwrap();
            let second = pipeline
                .infer_people(&img, &rig, 1, 1.0 / 30.0, true, true, 1)
                .unwrap();
            assert_eq!(first.len(), 1, "{detector:?} missed the subject");
            assert_eq!(second.len(), 1);
            assert_eq!(first[0].0, second[0].0);
            assert!(second[0].1.confidence > 0.3);
        }
    }

    #[test]
    fn detector_clips_edges_without_moving_the_box() {
        let bbox = BoundingBox::from_xyxy(-20.0, -8.0, 36.0, 72.0, 0.8);
        assert_eq!(
            clip_person_box(bbox, 64.0, 64.0),
            Some(BoundingBox::from_xyxy(0.0, 0.0, 36.0, 64.0, 0.8))
        );
        let outside = BoundingBox::from_xyxy(-40.0, 10.0, -20.0, 40.0, 0.8);
        assert!(clip_person_box(outside, 64.0, 64.0).is_none());
        let invalid = BoundingBox::from_xyxy(0.0, 0.0, 32.0, 32.0, f32::NAN);
        assert!(clip_person_box(invalid, 64.0, 64.0).is_none());
    }

    #[test]
    fn test_sanitize_coco_suppresses_wrist_steal_and_occlusion_spikes() {
        let mut prev = [Point::new(200.0, 300.0, 0.0, 0.75); 17];
        prev[5] = Point::new(210.0, 285.0, 0.0, 0.75);
        prev[6] = Point::new(185.0, 295.0, 0.0, 0.68);
        prev[7] = Point::new(220.0, 245.0, 0.0, 0.65); // L elbow up
        prev[8] = Point::new(186.0, 365.0, 0.0, 0.35); // R elbow down
        prev[9] = Point::new(200.0, 200.0, 0.0, 0.65); // L wrist up
        prev[10] = Point::new(182.0, 415.0, 0.0, 0.35); // R wrist down
        prev[11] = Point::new(207.0, 420.0, 0.0, 0.70);
        prev[12] = Point::new(184.0, 420.0, 0.0, 0.70);

        let mut curr = prev;
        // Occluded R wrist snaps 210px up onto the raised L wrist across 12 frames
        for _ in 0..12 {
            curr[10] = Point::new(195.0, 205.0, 0.0, 0.25);
            sanitize_coco_frame(&mut curr, &prev);
            assert!(
                (curr[10].y - 415.0).abs() < 1e-3,
                "R wrist stole L wrist: y={}",
                curr[10].y
            );
            prev = curr;
        }
    }
}
