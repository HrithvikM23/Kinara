//! YOLOX person detector + RTMPose / RTMW (WholeBody-133) ONNX inference backend.

use anyhow::Result;
use glam::{Vec2, Vec3};
use image::RgbImage;
use ort::session::Session;
use std::path::Path;

use crate::inference::mediapipe::run_hand_landmarker_crop;
use crate::inference::models::{
    build_ort_session, decode_simcc_2d, ensure_model, nms_boxes,
    top_left_letterbox_rgb, ExecutionBackend, IoUTracker, ModelId,
};
use crate::skeleton::{BoundingBox, MixamoRig, Point, PoseFrame};
use crate::solver::{apply_hand_landmarks, PoseRetargeter, SolveContext};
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
    pub fn load(model_dir: &Path, backend: ExecutionBackend, variant: YoloxVariant) -> Result<Self> {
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
        let is_nms_baked = session.outputs().len() >= 2;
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
        let (hwc, scale) = top_left_letterbox_rgb(img, self.input_w, self.input_h, [114.0, 114.0, 114.0]);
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
            let num_anchors = if shape.len() >= 2 && shape[1] > 0 { shape[1] as usize } else { 0 };
            let stride = if shape.len() >= 3 && shape[2] > 0 { shape[2] as usize } else { 85 };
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
            .filter_map(|mut b| {
                b.x = b.x.clamp(0.0, img_w);
                b.y = b.y.clamp(0.0, img_h);
                b.width = b.width.clamp(0.0, img_w - b.x);
                b.height = b.height.clamp(0.0, img_h - b.y);
                (b.width >= 16.0 && b.height >= 16.0).then_some(b)
            })
            .collect();
        valid.sort_by(|a, b| (b.score * b.width * b.height).total_cmp(&(a.score * a.width * a.height)));
        valid.truncate(max_people);
        Ok(valid)
    }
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

        let hand_session = if !wholebody && hands {
            let hand_path = ensure_model(model_dir, ModelId::RtmposeHand)?;
            Some(build_ort_session(&hand_path, backend)?)
        } else {
            None
        };
        let hand_3d_session = if hands {
            ensure_model(model_dir, ModelId::MpHand)
                .ok()
                .and_then(|p| build_ort_session(&p, backend).ok())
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
            .unwrap_or_else(|| PoseFrame::neutral(rig, frame_index, timestamp, Vec3::new(0.0, rig.rest[0].y, 0.0))))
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
            return Ok(Vec::new());
        }
        let track_ids = self.tracker.assign(&detections);
        self.retargeters.retain(|id, _| self.tracker.has_id(*id));
        self.last_good_coco.retain(|id, _| self.tracker.has_id(*id));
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

            let nchw = prepare_imagenet_crop_nchw(img, crop_x, crop_y, crop_w, crop_h, self.pose_w, self.pose_h);
            let input = ort::value::Tensor::from_array(([1, 3, self.pose_h, self.pose_w], nchw))?;
            let outputs = self.pose_session.run(ort::inputs![input])?;
            if outputs.len() < 2 {
                anyhow::bail!("Expected 2 SimCC output tensors, got {}", outputs.len());
            }
            let (sx_shape, sx_data) = outputs[0].try_extract_tensor::<f32>()?;
            let (sy_shape, sy_data) = outputs[1].try_extract_tensor::<f32>()?;
            if sx_shape.len() < 3 || sy_shape.len() < 3
                || sx_shape[1] <= 0 || sx_shape[2] <= 0 || sy_shape[2] <= 0
            {
                anyhow::bail!("Unexpected SimCC tensor shape: {:?} / {:?}", sx_shape, sy_shape);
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
                let c: [Point; 17] = std::array::from_fn(|i| kpts[i]);
                let avg_conf = c.iter().map(|p| p.confidence).sum::<f32>() / 17.0;
                if avg_conf < 0.08 {
                    self.last_good_coco.get(&track_id).copied().unwrap_or(c)
                } else {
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

            let retargeter = self.retargeters.entry(track_id).or_default();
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
                    let wb_hand: Option<[Point; 21]> = if self.is_wholebody && kpts.len() >= wb_offset + 21 {
                        Some(std::array::from_fn(|i| kpts[wb_offset + i]))
                    } else {
                        None
                    };

                    // Prefer 3D hand crop inference (`mp_hand_cv.onnx`) for true Z depth; fall back to 2D.
                    let mut solved_3d = false;
                    if let Some(ref mut h3d) = self.hand_3d_session {
                        let hint = if let Some(ref hpts) = wb_hand {
                            let avg_c = hpts.iter().map(|p| p.confidence).sum::<f32>() / 21.0;
                            if avg_c >= 0.15 {
                                let w_pt = Vec2::new(hpts[0].x, hpts[0].y);
                                let m_pt = Vec2::new(hpts[9].x, hpts[9].y);
                                let delta = m_pt - w_pt;
                                let span = delta.length().max(18.0);
                                let up = delta.normalize_or_zero();
                                let up = if up.length_squared() > 0.5 { up } else { Vec2::new(0.0, -1.0) };
                                Some((w_pt + up * (span * 0.8), up, (span * 3.0).clamp(64.0, img_w.max(img_h))))
                            } else {
                                None
                            }
                        } else if coco[wrist_idx].confidence >= 0.15 {
                            let elbow = Vec2::new(coco[elbow_idx].x, coco[elbow_idx].y);
                            let wrist = Vec2::new(coco[wrist_idx].x, coco[wrist_idx].y);
                            let delta = wrist - elbow;
                            let len = delta.length().max(24.0);
                            let up = delta.normalize_or_zero();
                            let up = if up.length_squared() > 0.5 { up } else { Vec2::new(0.0, -1.0) };
                            Some((wrist + up * (len * 0.35), up, (len * 1.4).clamp(64.0, img_w.max(img_h))))
                        } else {
                            None
                        };
                        if let Some((center, up, side)) = hint {
                            if let Some((world_21, _)) = run_hand_landmarker_crop(h3d, img, center, up, side)? {
                                apply_hand_landmarks(&world_21, is_right, rig, &mut pose, 0.35);
                                solved_3d = true;
                            }
                        }
                    }
                    if !solved_3d {
                        if let Some(ref hpts) = wb_hand {
                            apply_hand_2d_lifted(hpts, is_right, rig, &mut pose);
                        } else if let Some(ref mut hand_sess) = self.hand_session {
                            let elbow = coco[elbow_idx];
                            let wrist = coco[wrist_idx];
                            if wrist.confidence >= 0.15 {
                                let delta = Vec2::new(wrist.x - elbow.x, wrist.y - elbow.y);
                                let len = delta.length().max(24.0);
                                let h_center = Vec2::new(wrist.x, wrist.y) + delta.normalize_or_zero() * (len * 0.35);
                                let h_side = (len * 1.4).clamp(48.0, img_w.max(img_h));
                                let hx = h_center.x - h_side * 0.5;
                                let hy = h_center.y - h_side * 0.5;
                                let h_nchw = prepare_imagenet_crop_nchw(img, hx, hy, h_side, h_side, 256, 256);
                                let h_in = ort::value::Tensor::from_array(([1, 3, 256, 256], h_nchw))?;
                                let h_out = hand_sess.run(ort::inputs![h_in])?;
                                if h_out.len() >= 2 {
                                    let (hsx_s, hsx) = h_out[0].try_extract_tensor::<f32>()?;
                                    let (hsy_s, hsy) = h_out[1].try_extract_tensor::<f32>()?;
                                    if hsx_s.len() >= 3 && hsy_s.len() >= 3 && hsx_s[1] > 0 && hsx_s[2] > 0 && hsy_s[2] > 0 {
                                        let h_pts = decode_simcc_2d(
                                            hsx,
                                            hsy,
                                            hsx_s[1] as usize,
                                            [hsx_s[2] as usize, hsy_s[2] as usize],
                                            [hx, hy, h_side, h_side],
                                            [256, 256],
                                        );
                                        if h_pts.len() >= 21 {
                                            let arr: [Point; 21] = std::array::from_fn(|i| h_pts[i]);
                                            apply_hand_2d_lifted(&arr, is_right, rig, &mut pose);
                                        }
                                    }
                                }
                            }
                        }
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

/// Converts 2D WholeBody/RTMPose-Hand pixel coordinates into Y-up local meter space around wrist and applies IK.
fn apply_hand_2d_lifted(
    pts_2d: &[Point; 21],
    is_right: bool,
    rig: &MixamoRig,
    frame: &mut PoseFrame,
) {
    let px_palm = ((pts_2d[9].x - pts_2d[0].x).hypot(pts_2d[9].y - pts_2d[0].y)).max(6.0);
    let meters_per_px = (0.095 * rig.scale) / px_palm;
    let mut lifted = [Point::zero(); 21];
    for i in 0..21 {
        let dx = (pts_2d[i].x - pts_2d[0].x) * meters_per_px;
        let dy = -(pts_2d[i].y - pts_2d[0].y) * meters_per_px;
        lifted[i] = Point::new(dx, dy, 0.0, pts_2d[i].confidence);
    }
    // Synthesize foreshortening Z curl so 2D-lifted fingers bend toward palm-curl direction (+Z palm-facing, -Z dorsal).
    let fwd_x = lifted[9].x - lifted[0].x;
    let fwd_y = lifted[9].y - lifted[0].y;
    let across_x = lifted[5].x - lifted[17].x;
    let across_y = lifted[5].y - lifted[17].y;
    let cross_z = across_x * fwd_y - across_y * fwd_x;
    let dorsal_z = if is_right { -cross_z } else { cross_z };
    let curl_sign = if dorsal_z <= 0.0 { 1.0_f32 } else { -1.0_f32 };
    for base in [1usize, 5, 9, 13, 17] {
        let mut z_acc = 0.0_f32;
        for step in 0..4 {
            let expected_seg = if step == 0 {
                if base == 1 { 0.045 * rig.scale } else { 0.090 * rig.scale }
            } else {
                0.030 * rig.scale
            };
            let p_idx = if step == 0 { 0 } else { base + step - 1 };
            let c_idx = base + step;
            let len_2d = (lifted[c_idx].x - lifted[p_idx].x).hypot(lifted[c_idx].y - lifted[p_idx].y);
            if len_2d < expected_seg {
                z_acc += curl_sign * (expected_seg * expected_seg - len_2d * len_2d).sqrt() * 0.65;
            }
            lifted[c_idx].z = z_acc;
        }
    }
    apply_hand_landmarks(&lifted, is_right, rig, frame, 0.15);
}
