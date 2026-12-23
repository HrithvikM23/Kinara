//! MediaPipe ONNX multi-model pipeline: BlazePose 3D (Lite/Full/Heavy), Palm/Hand 3D, and FaceMesh-478.

use anyhow::Result;
use glam::Vec2;
use crate::video::RgbImage;
use ort::session::Session;
use std::path::Path;

use crate::inference::models::{
    build_ort_session, ensure_model, extract_rotated_crop_rgb, generate_ssd_anchors,
    letterbox_rgb_hwc, nms_boxes, sigmoid, ExecutionBackend, ModelId,
};
use crate::skeleton::{BoundingBox, MixamoRig, Point, PoseFrame};
use crate::solver::hand_constraints::try_apply_hand_landmarks;
use crate::solver::{HandRotationCache, PoseRetargeter, SolveContext};

type FaceMeshResult = (Vec<[f32; 3]>, Vec<(String, f32)>);
type PoseLandmarks = ([Point; 33], Option<[Point; 33]>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaPipePoseVariant {
    Lite,
    Full,
    Heavy,
}

impl MediaPipePoseVariant {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "lite" | "fast" => Self::Lite,
            "heavy" | "accurate" => Self::Heavy,
            _ => Self::Full,
        }
    }
}

/// Standalone MediaPipe FaceDet + FaceMesh-478 tracker (usable on a dedicated closeup face camera).
pub struct FaceMeshTracker {
    face_det: Session,
    face_anchors: Vec<(f32, f32)>,
    face_mesh: Session,
}

impl FaceMeshTracker {
    pub fn load(model_dir: &Path, backend: ExecutionBackend) -> Result<Self> {
        let fd_path = ensure_model(model_dir, ModelId::MpFaceDet)?;
        let fm_path = ensure_model(model_dir, ModelId::MpFaceMesh)?;
        Ok(Self {
            face_det: build_ort_session(&fd_path, backend)?,
            face_anchors: generate_ssd_anchors(&[(16, 2), (8, 6)]),
            face_mesh: build_ort_session(&fm_path, backend)?,
        })
    }

    pub fn detect(
        &mut self,
        img: &RgbImage,
        head_hint: Option<(f32, f32, f32)>,
    ) -> Result<Option<FaceMeshResult>> {
        let (img_w, img_h) = (img.width() as f32, img.height() as f32);
        let (hwc, pad_x, pad_y, det_scale) =
            letterbox_rgb_hwc(img, 128, 128, [127.5, 127.5, 127.5]);
        let mut nhwc = Vec::with_capacity(128 * 128 * 3);
        for [r, g, b] in hwc {
            nhwc.push(r / 127.5 - 1.0);
            nhwc.push(g / 127.5 - 1.0);
            nhwc.push(b / 127.5 - 1.0);
        }
        let fd_in = ort::value::Tensor::from_array(([1, 128, 128, 3], nhwc))?;
        let fd_out = self.face_det.run(ort::inputs![fd_in])?;
        if fd_out.len() < 2 {
            anyhow::bail!("Expected 2 face detector outputs, got {}", fd_out.len());
        }
        let (s0, d0) = fd_out[0].try_extract_tensor::<f32>()?;
        let (_s1, d1) = fd_out[1].try_extract_tensor::<f32>()?;
        let (scores, regs) = if s0.last() == Some(&1) {
            (d0, d1)
        } else {
            (d1, d0)
        };

        let max_dim = img_w.max(img_h);
        let pad_px_x = pad_x / det_scale;
        let pad_px_y = pad_y / det_scale;
        let mut best: Option<(f32, f32, f32, f32)> = None;
        let max_anchors = self
            .face_anchors
            .len()
            .min(scores.len())
            .min(regs.len() / 16);
        for (i, &(ax, ay)) in self.face_anchors[..max_anchors].iter().enumerate() {
            let sc = sigmoid(scores[i]);
            if sc < 0.35 || best.map(|b| b.0).unwrap_or(0.0) >= sc {
                continue;
            }
            let r = &regs[i * 16..(i + 1) * 16];
            let cx = (r[0] / 128.0 + ax) * max_dim - pad_px_x;
            let cy = (r[1] / 128.0 + ay) * max_dim - pad_px_y;
            let bw = (r[2] / 128.0) * max_dim;
            let bh = (r[3] / 128.0) * max_dim;
            best = Some((sc, cx, cy, bw.max(bh) * 1.5));
        }

        // For dedicated closeup face cameras with no body hint, fall back to a centered crop if detector misses
        let closeup_fallback =
            head_hint.unwrap_or((img_w * 0.5, img_h * 0.5, img_w.min(img_h) * 0.9));
        let candidates: Vec<(f32, f32, f32)> = best
            .into_iter()
            .map(|(_, cx, cy, side)| (cx, cy, side))
            .chain(std::iter::once(closeup_fallback))
            .collect();

        for (fcx, fcy, fside) in candidates {
            let crop = extract_rotated_crop_rgb(img, [fcx, fcy], [fside, fside], 0.0, [256, 256]);
            let mut fm_buf = Vec::with_capacity(256 * 256 * 3);
            for [r, g, b] in crop {
                fm_buf.push(r / 255.0);
                fm_buf.push(g / 255.0);
                fm_buf.push(b / 255.0);
            }
            let fm_in = ort::value::Tensor::from_array(([1, 256, 256, 3], fm_buf))?;
            let fm_out = self.face_mesh.run(ort::inputs![fm_in])?;

            let mut lms_flat: Option<Vec<f32>> = None;
            let mut face_conf: Option<f32> = None;
            for (_, v) in fm_out.iter() {
                if let Ok((sh, d)) = v.try_extract_tensor::<f32>() {
                    if d.len() >= 1404 {
                        lms_flat = Some(d.to_vec());
                    } else if sh.len() == 2 && d.len() == 1 {
                        let raw = d[0];
                        face_conf = Some(if (0.0..=1.0).contains(&raw) {
                            raw
                        } else {
                            1.0 / (1.0 + (-raw).exp())
                        });
                    }
                }
            }
            if face_conf.is_some_and(|c| c < 0.3) {
                continue;
            }
            let Some(flat) = lms_flat else {
                continue;
            };
            let n_pts = flat.len() / 3;
            let pts: Vec<[f32; 3]> = (0..n_pts)
                .map(|i| {
                    [
                        flat[i * 3] / 256.0,
                        flat[i * 3 + 1] / 256.0,
                        flat[i * 3 + 2] / 256.0,
                    ]
                })
                .collect();
            let shapes = compute_geometric_blendshapes(&pts);
            return Ok(Some((pts, shapes)));
        }
        Ok(None)
    }
}

pub struct MediaPipePipeline {
    person_det: Session,
    person_anchors: Vec<(f32, f32)>,
    pose_landmarker: Session,
    palm_det: Option<Session>,
    palm_anchors: Vec<(f32, f32)>,
    hand_landmarker: Option<Session>,
    face_tracker: Option<FaceMeshTracker>,
    retargeter: PoseRetargeter,
    last_good_world: Option<[Point; 33]>,
    last_good_screen: Option<[Point; 33]>,
    missed_frames: usize,
    hand_cache: HandRotationCache,
}

impl MediaPipePipeline {
    pub fn load(
        model_dir: &Path,
        backend: ExecutionBackend,
        variant: MediaPipePoseVariant,
        enable_hands: bool,
        enable_face: bool,
    ) -> Result<Self> {
        let person_det_path = ensure_model(model_dir, ModelId::MpPersonDet)?;
        let pose_id = match variant {
            MediaPipePoseVariant::Lite => ModelId::MpPoseLite,
            MediaPipePoseVariant::Full => ModelId::MpPoseFull,
            MediaPipePoseVariant::Heavy => ModelId::MpPoseHeavy,
        };
        let pose_path = ensure_model(model_dir, pose_id)?;

        let person_det = build_ort_session(&person_det_path, backend)?;
        let pose_landmarker = build_ort_session(&pose_path, backend)?;

        let (palm_det, hand_landmarker) = if enable_hands {
            let p_path = ensure_model(model_dir, ModelId::MpPalmDet)?;
            let h_path = ensure_model(model_dir, ModelId::MpHand)?;
            (
                Some(build_ort_session(&p_path, backend)?),
                Some(build_ort_session(&h_path, backend)?),
            )
        } else {
            (None, None)
        };

        let face_tracker = if enable_face {
            Some(FaceMeshTracker::load(model_dir, backend)?)
        } else {
            None
        };

        Ok(Self {
            person_det,
            person_anchors: generate_ssd_anchors(&[(28, 2), (14, 2), (7, 6)]),
            pose_landmarker,
            palm_det,
            palm_anchors: generate_ssd_anchors(&[(24, 2), (12, 6)]),
            hand_landmarker,
            face_tracker,
            retargeter: PoseRetargeter::new(),
            last_good_world: None,
            last_good_screen: None,
            missed_frames: 0,
            hand_cache: HandRotationCache::default(),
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
        let (img_w, img_h) = (img.width() as f32, img.height() as f32);
        let Some((world_33, screen_33)) = self.detect_pose_33(img, img_w, img_h)? else {
            return Ok(PoseFrame::neutral(rig, frame_index, timestamp, rig.rest[0]));
        };

        let mut pose = self.retargeter.retarget_mediapipe_33(
            &world_33,
            screen_33.as_ref(),
            rig,
            SolveContext {
                img_size: [img_w, img_h],
                frame_index,
                timestamp,
                body_ik,
            },
        );

        if hand_ik && self.hand_landmarker.is_some() {
            let mut hands = if let Some(ref scr) = screen_33 {
                self.detect_hands_from_pose_hints(img, scr, img_w, img_h)?
            } else {
                Vec::new()
            };
            if hands.len() < 2 && self.palm_det.is_some() {
                let fallback = self.detect_hands_3d(img, img_w, img_h, screen_33.as_ref())?;
                for (world_hand, is_right) in fallback {
                    if !hands.iter().any(|(_, side)| *side == is_right) {
                        hands.push((world_hand, is_right));
                    }
                }
            }
            let mut seen = [false, false];
            for (world_hand, is_right) in hands {
                if try_apply_hand_landmarks(&world_hand, is_right, rig, &mut pose, 0.35, false) {
                    self.hand_cache.accept(is_right, rig, &mut pose);
                    seen[usize::from(is_right)] = true;
                }
            }
            for (side, is_seen) in seen.into_iter().enumerate() {
                if !is_seen {
                    self.hand_cache.apply_decay(side == 1, rig, &mut pose);
                }
            }
        }

        if let Some(ref mut face_tracker) = self.face_tracker {
            let head_hint = screen_33.as_ref().map(|scr| {
                let nose = Vec2::new(scr[0].x, scr[0].y);
                let l_ear = Vec2::new(scr[7].x, scr[7].y);
                let r_ear = Vec2::new(scr[8].x, scr[8].y);
                let span = (l_ear - r_ear)
                    .length()
                    .max((scr[11].x - scr[12].x).abs() * 0.65);
                (
                    nose.x,
                    nose.y,
                    (span * 1.8).clamp(48.0, img_w.max(img_h).max(48.0)),
                )
            });
            if let Some((lms, shapes)) = face_tracker.detect(img, head_hint)? {
                crate::solver::apply_head_from_facemesh(&lms, rig, &mut pose);
                crate::solver::apply_face_bones_from_blendshapes(&shapes, rig, &mut pose);
                pose.face_landmarks = Some(lms);
                pose.face_blendshapes = Some(shapes);
            }
        }

        Ok(pose)
    }

    fn detect_pose_33(
        &mut self,
        img: &RgbImage,
        img_w: f32,
        img_h: f32,
    ) -> Result<Option<PoseLandmarks>> {
        // 1. Run MPPersonDet (NCHW [1, 3, 224, 224], RGB [-1, 1])
        let (hwc, pad_x, pad_y, det_scale) =
            letterbox_rgb_hwc(img, 224, 224, [127.5, 127.5, 127.5]);
        let plane = 224 * 224;
        let mut nchw = vec![0.0_f32; 3 * plane];
        for (i, &[r, g, b]) in hwc.iter().enumerate() {
            nchw[i] = (r / 255.0 - 0.5) * 2.0;
            nchw[plane + i] = (g / 255.0 - 0.5) * 2.0;
            nchw[2 * plane + i] = (b / 255.0 - 0.5) * 2.0;
        }
        let det_in = ort::value::Tensor::from_array(([1, 3, 224, 224], nchw))?;
        let det_out = self.person_det.run(ort::inputs![det_in])?;
        if det_out.len() < 2 {
            anyhow::bail!("Expected 2 person detector outputs, got {}", det_out.len());
        }
        let (s0, d0) = det_out[0].try_extract_tensor::<f32>()?;
        let (_s1, d1) = det_out[1].try_extract_tensor::<f32>()?;
        let (scores, regs) = if s0.last() == Some(&1) {
            (d0, d1)
        } else {
            (d1, d0)
        };

        let max_dim = img_w.max(img_h);
        let pad_px_x = pad_x / det_scale;
        let pad_px_y = pad_y / det_scale;

        let mut best_det: Option<(f32, Vec2, Vec2)> = None;
        let max_anchors = self
            .person_anchors
            .len()
            .min(scores.len())
            .min(regs.len() / 12);
        for (i, &(ax, ay)) in self.person_anchors[..max_anchors].iter().enumerate() {
            let score = sigmoid(scores[i]);
            if score < 0.45 {
                continue;
            }
            if best_det.as_ref().map(|b| b.0).unwrap_or(0.0) >= score {
                continue;
            }
            let r = &regs[i * 12..(i + 1) * 12];
            let hip = Vec2::new(
                (r[4] / 224.0 + ax) * max_dim - pad_px_x,
                (r[5] / 224.0 + ay) * max_dim - pad_px_y,
            );
            let full = Vec2::new(
                (r[6] / 224.0 + ax) * max_dim - pad_px_x,
                (r[7] / 224.0 + ay) * max_dim - pad_px_y,
            );
            best_det = Some((score, hip, full));
        }
        drop(det_out);

        let (center, full_dist, up_dir) = if let Some((_, hip, full)) = best_det {
            let delta = full - hip;
            let r = delta.length().max(img_h * 0.25);
            (hip, r * 2.5, crop_up_direction(delta))
        } else if self.missed_frames < 6 {
            if let Some(ref prev_scr) = self.last_good_screen {
                if let Some(roi) = roi_from_screen_landmarks(prev_scr, img_w, img_h) {
                    roi
                } else {
                    (
                        Vec2::new(img_w * 0.5, img_h * 0.5),
                        img_w.max(img_h),
                        Vec2::new(0.0, -1.0),
                    )
                }
            } else {
                (
                    Vec2::new(img_w * 0.5, img_h * 0.5),
                    img_w.max(img_h),
                    Vec2::new(0.0, -1.0),
                )
            }
        } else {
            (
                Vec2::new(img_w * 0.5, img_h * 0.5),
                img_w.max(img_h),
                Vec2::new(0.0, -1.0),
            )
        };

        // angle_rad = PI/2 - atan2(-up_dir.y, up_dir.x) -> crop top (-y) aligns along up_dir
        let angle_rad = std::f32::consts::FRAC_PI_2 - (-up_dir.y).atan2(up_dir.x);
        let crop = extract_rotated_crop_rgb(
            img,
            [center.x, center.y],
            [full_dist, full_dist],
            angle_rad,
            [256, 256],
        );
        let mut nhwc = Vec::with_capacity(256 * 256 * 3);
        for [r, g, b] in crop {
            nhwc.push(r / 255.0);
            nhwc.push(g / 255.0);
            nhwc.push(b / 255.0);
        }

        let pose_in = ort::value::Tensor::from_array(([1, 256, 256, 3], nhwc))?;
        let pose_out = self.pose_landmarker.run(ort::inputs![pose_in])?;

        // Locate outputs robustly by element count: 195 = screen(39x5), 1 = conf, 117 = world(39x3)
        let mut scr_raw: Option<Vec<f32>> = None;
        let mut world_raw: Option<Vec<f32>> = None;
        let mut conf = 0.0_f32;
        for (_, v) in pose_out.iter() {
            if let Ok((_s, data)) = v.try_extract_tensor::<f32>() {
                match data.len() {
                    195 => scr_raw = Some(data.to_vec()),
                    117 => world_raw = Some(data.to_vec()),
                    1 => conf = data[0],
                    _ => {}
                }
            }
        }
        drop(pose_out);

        let right_axis = Vec2::new(-up_dir.y, up_dir.x);
        let down_axis = Vec2::new(-up_dir.x, -up_dir.y);

        let hold_previous_or_none = |pipeline: &mut Self| -> Option<PoseLandmarks> {
            pipeline.missed_frames += 1;
            if pipeline.missed_frames > 10 {
                if pipeline.missed_frames > 15 {
                    pipeline.last_good_world = None;
                    pipeline.last_good_screen = None;
                }
                return None;
            }
            let decay = 0.88_f32.powi(pipeline.missed_frames as i32);
            pipeline.last_good_world.map(|mut world| {
                for p in &mut world {
                    p.confidence *= decay;
                }
                let scr = pipeline.last_good_screen.map(|mut s| {
                    for p in &mut s {
                        p.confidence *= decay;
                    }
                    s
                });
                (world, scr)
            })
        };

        if conf < 0.35 || world_raw.is_none() {
            return Ok(hold_previous_or_none(self));
        }

        let w_buf = world_raw.unwrap_or_else(|| vec![0.0; 117]);
        let mut world_33 = [Point::zero(); 33];
        let mut screen_33 = [Point::zero(); 33];
        let scale_scr = full_dist / 256.0;

        for k in 0..33 {
            let wx = w_buf[k * 3];
            let wy = w_buf[k * 3 + 1];
            let wz = w_buf[k * 3 + 2];
            let rx = right_axis.x * wx + down_axis.x * wy;
            let ry = right_axis.y * wx + down_axis.y * wy;

            let (sx, sy, sz, k_conf) = if let Some(ref sb) = scr_raw {
                let lx = (sb[k * 5] - 128.0) * scale_scr;
                let ly = (sb[k * 5 + 1] - 128.0) * scale_scr;
                let px = center.x + right_axis.x * lx + down_axis.x * ly;
                let py = center.y + right_axis.y * lx + down_axis.y * ly;
                let vis = sigmoid(sb[k * 5 + 3]);
                let pres = sigmoid(sb[k * 5 + 4]);
                (px, py, sb[k * 5 + 2] * scale_scr, vis.min(pres))
            } else {
                (img_w * 0.5, img_h * 0.5, 0.0, conf)
            };
            world_33[k] = Point::new(rx, ry, wz, k_conf * conf.clamp(0.0, 1.0));
            screen_33[k] = Point::new(sx, sy, sz, k_conf * conf.clamp(0.0, 1.0));
        }

        let scr_opt = scr_raw.as_ref().map(|_| screen_33);
        if !validate_mediapipe_pose(
            &world_33,
            scr_opt.as_ref(),
            img_w,
            img_h,
            best_det.is_some(),
        ) {
            return Ok(hold_previous_or_none(self));
        }

        let mut final_screen = scr_opt;
        sanitize_mediapipe_33(
            &mut world_33,
            final_screen.as_mut(),
            self.last_good_world.as_ref(),
            img_w,
            img_h,
        );

        self.missed_frames = 0;
        self.last_good_world = Some(world_33);
        if let Some(s) = final_screen {
            self.last_good_screen = Some(s);
        }
        Ok(Some((world_33, final_screen)))
    }

    fn detect_hands_3d(
        &mut self,
        img: &RgbImage,
        img_w: f32,
        img_h: f32,
        screen_33: Option<&[Point; 33]>,
    ) -> Result<Vec<([Point; 21], bool)>> {
        let Some(ref mut palm_det) = self.palm_det else {
            return Ok(Vec::new());
        };
        if self.hand_landmarker.is_none() {
            return Ok(Vec::new());
        }

        let (hwc, pad_x, pad_y, det_scale) = letterbox_rgb_hwc(img, 192, 192, [0.0, 0.0, 0.0]);
        let mut nhwc = Vec::with_capacity(192 * 192 * 3);
        for [r, g, b] in hwc {
            nhwc.push(r / 255.0);
            nhwc.push(g / 255.0);
            nhwc.push(b / 255.0);
        }
        let palm_in = ort::value::Tensor::from_array(([1, 192, 192, 3], nhwc))?;
        let palm_out = palm_det.run(ort::inputs![palm_in])?;
        if palm_out.len() < 2 {
            anyhow::bail!("Expected 2 palm detector outputs, got {}", palm_out.len());
        }
        let (s0, d0) = palm_out[0].try_extract_tensor::<f32>()?;
        let (_s1, d1) = palm_out[1].try_extract_tensor::<f32>()?;
        let (scores, regs) = if s0.last() == Some(&1) {
            (d0, d1)
        } else {
            (d1, d0)
        };

        let max_dim = img_w.max(img_h);
        let pad_px_x = pad_x / det_scale;
        let pad_px_y = pad_y / det_scale;

        let mut boxes = Vec::new();
        let mut palms = Vec::new();
        let max_anchors = self
            .palm_anchors
            .len()
            .min(scores.len())
            .min(regs.len() / 18);
        for (i, &(ax, ay)) in self.palm_anchors[..max_anchors].iter().enumerate() {
            let score = sigmoid(scores[i]);
            if score < 0.5 {
                continue;
            }
            let r = &regs[i * 18..(i + 1) * 18];
            let cx = (r[0] / 192.0 + ax) * max_dim - pad_px_x;
            let cy = (r[1] / 192.0 + ay) * max_dim - pad_px_y;
            let bw = (r[2] / 192.0) * max_dim;
            let bh = (r[3] / 192.0) * max_dim;
            let p0 = Vec2::new(
                (r[4] / 192.0 + ax) * max_dim - pad_px_x,
                (r[5] / 192.0 + ay) * max_dim - pad_px_y,
            ); // palm base
            let p2 = Vec2::new(
                (r[8] / 192.0 + ax) * max_dim - pad_px_x,
                (r[9] / 192.0 + ay) * max_dim - pad_px_y,
            ); // middle MCP
            boxes.push(BoundingBox::from_xyxy(
                cx - bw * 0.5,
                cy - bh * 0.5,
                cx + bw * 0.5,
                cy + bh * 0.5,
                score,
            ));
            palms.push((Vec2::new(cx, cy), bw.max(bh), p0, p2));
        }

        let keep = nms_boxes(&mut boxes, 0.3);
        let Some(ref mut hand_lm) = self.hand_landmarker else {
            return Ok(Vec::new());
        };
        let mut raw_results = Vec::new();
        for idx in keep.into_iter().take(2) {
            let (center, palm_sz, p0, p2) = palms[idx];
            let delta = p2 - p0;
            let up_dir = crop_up_direction(delta);
            let shift_center = center + up_dir * (palm_sz * 0.5);
            let crop_side = (palm_sz * 2.8).max(48.0);
            if let Some(res) =
                run_hand_landmarker_crop(hand_lm, img, shift_center, up_dir, crop_side)?
            {
                let min_conf = if res.palm_span_px < 18.0 { 0.48 } else { 0.35 };
                if res.palm_span_px < 10.0 || res.world[0].confidence < min_conf {
                    continue;
                }
                let mut side = res.is_right;
                if let Some(scr) = screen_33 {
                    let lw = scr[15];
                    let rw = scr[16];
                    let dl = if lw.confidence >= 0.25 {
                        res.wrist_px.distance(Vec2::new(lw.x, lw.y))
                    } else {
                        f32::INFINITY
                    };
                    let dr = if rw.confidence >= 0.25 {
                        res.wrist_px.distance(Vec2::new(rw.x, rw.y))
                    } else {
                        f32::INFINITY
                    };
                    let max_match = crop_side.max(96.0);
                    if dl < dr && dl <= max_match {
                        side = false;
                    } else if dr < dl && dr <= max_match {
                        side = true;
                    }
                }
                raw_results.push((res.world, side, res.wrist_px.x));
            }
        }
        // If two palm crops collided on the same predicted side, assign left/right by pose/image ordering.
        if raw_results.len() == 2 && raw_results[0].1 == raw_results[1].1 {
            if let Some(scr) = screen_33 {
                if scr[15].confidence >= 0.2 && scr[16].confidence >= 0.2 {
                    let dl0 = (raw_results[0].2 - scr[15].x).abs();
                    let dr0 = (raw_results[0].2 - scr[16].x).abs();
                    let dl1 = (raw_results[1].2 - scr[15].x).abs();
                    let dr1 = (raw_results[1].2 - scr[16].x).abs();
                    if dl0 + dr1 <= dr0 + dl1 {
                        raw_results[0].1 = false;
                        raw_results[1].1 = true;
                    } else {
                        raw_results[0].1 = true;
                        raw_results[1].1 = false;
                    }
                }
            }
        }
        Ok(raw_results.into_iter().map(|(w, s, _)| (w, s)).collect())
    }

    fn detect_hands_from_pose_hints(
        &mut self,
        img: &RgbImage,
        scr: &[Point; 33],
        img_w: f32,
        img_h: f32,
    ) -> Result<Vec<([Point; 21], bool)>> {
        let Some(ref mut hand_lm) = self.hand_landmarker else {
            return Ok(Vec::new());
        };
        let max_side = img_w.max(img_h);
        let mut results = Vec::new();
        // MediaPipe Pose: Left (13=elbow, 15=wrist, 17=pinky, 19=index), Right (14, 16, 18, 20)
        for &(is_right, elbow_i, wrist_i, pinky_i, index_i) in &[
            (false, 13usize, 15usize, 17usize, 19usize),
            (true, 14usize, 16usize, 18usize, 20usize),
        ] {
            let wrist = scr[wrist_i];
            if wrist.confidence < 0.25 {
                continue;
            }
            let w_pt = Vec2::new(wrist.x, wrist.y);
            let hand_mid = if scr[pinky_i].confidence > 0.2 && scr[index_i].confidence > 0.2 {
                Vec2::new(
                    0.5 * (scr[pinky_i].x + scr[index_i].x),
                    0.5 * (scr[pinky_i].y + scr[index_i].y),
                )
            } else {
                let elbow = Vec2::new(scr[elbow_i].x, scr[elbow_i].y);
                let forearm = w_pt - elbow;
                w_pt + forearm * 0.28
            };
            let delta = hand_mid - w_pt;
            let palm_span = delta.length().max(18.0);
            let up_dir = crop_up_direction(delta);
            let center = w_pt + up_dir * (palm_span * 0.75);
            let crop_side = (palm_span * 3.8).clamp(72.0, max_side.max(72.0));
            if let Some(result) = run_hand_landmarker_crop(hand_lm, img, center, up_dir, crop_side)?
            {
                let min_conf = if result.palm_span_px < 18.0 {
                    0.48
                } else {
                    0.35
                };
                if result.palm_span_px >= 10.0
                    && result.world[0].confidence >= min_conf
                    && result.wrist_px.distance(w_pt) <= crop_side * 0.34
                {
                    // Trust known pose-side handedness rather than crop classifier when wrist is tracked.
                    results.push((result.world, is_right));
                }
            }
        }
        Ok(results)
    }
}

fn crop_up_direction(delta: Vec2) -> Vec2 {
    if delta.length_squared() > 1e-6 {
        delta.try_normalize().unwrap_or(Vec2::NEG_Y)
    } else {
        Vec2::NEG_Y
    }
}

fn point_near_image(p: &Point, img_w: f32, img_h: f32, margin_frac: f32) -> bool {
    p.x.is_finite()
        && p.y.is_finite()
        && p.x >= -img_w * margin_frac
        && p.x <= img_w * (1.0 + margin_frac)
        && p.y >= -img_h * margin_frac
        && p.y <= img_h * (1.0 + margin_frac)
}

fn roi_from_screen_landmarks(
    scr: &[Point; 33],
    img_w: f32,
    img_h: f32,
) -> Option<(Vec2, f32, Vec2)> {
    if scr[23].confidence < 0.25
        || scr[24].confidence < 0.25
        || scr[11].confidence < 0.25
        || scr[12].confidence < 0.25
    {
        return None;
    }
    let hip = Vec2::new((scr[23].x + scr[24].x) * 0.5, (scr[23].y + scr[24].y) * 0.5);
    let sh = Vec2::new((scr[11].x + scr[12].x) * 0.5, (scr[11].y + scr[12].y) * 0.5);
    if !hip.is_finite() || !sh.is_finite() || (sh - hip).length() < 12.0 {
        return None;
    }
    let mut max_r = (sh - hip).length() * 1.8;
    for p in scr {
        if p.confidence >= 0.25 && p.x.is_finite() && p.y.is_finite() {
            max_r = max_r.max(Vec2::new(p.x, p.y).distance(hip));
        }
    }
    let full_dist = (max_r * 2.5).clamp(img_h * 0.4, img_w.max(img_h) * 1.4);
    Some((hip, full_dist, crop_up_direction(sh - hip)))
}

fn validate_mediapipe_pose(
    world: &[Point; 33],
    screen: Option<&[Point; 33]>,
    img_w: f32,
    img_h: f32,
    has_person_det: bool,
) -> bool {
    if world.iter().any(|p| {
        !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() || !p.confidence.is_finite()
    }) {
        return false;
    }
    let in_bounds = |k: usize, min_c: f32| -> bool {
        if world[k].confidence < min_c {
            return false;
        }
        screen.is_none_or(|scr| point_near_image(&scr[k], img_w, img_h, 0.20))
    };
    let torso_ok = [11usize, 12, 23, 24]
        .into_iter()
        .filter(|&k| in_bounds(k, 0.22))
        .count();
    let shoulders_ok = [11usize, 12]
        .into_iter()
        .filter(|&k| in_bounds(k, 0.25))
        .count();
    if has_person_det {
        let upper_ok = [0usize, 11, 12, 23, 24]
            .into_iter()
            .filter(|&k| in_bounds(k, 0.20))
            .count();
        upper_ok >= 2
    } else {
        // Without a detector box (e.g. only a close-up arm/sleeve in view), require a real torso.
        torso_ok >= 2 && shoulders_ok >= 1
    }
}

/// Attenuates off-screen landmarks and suppresses single-frame limb spikes or left/right steals.
fn sanitize_mediapipe_33(
    world: &mut [Point; 33],
    mut screen: Option<&mut [Point; 33]>,
    prev_world: Option<&[Point; 33]>,
    img_w: f32,
    img_h: f32,
) {
    if let Some(ref mut scr) = screen {
        for k in 0..33 {
            if !point_near_image(&scr[k], img_w, img_h, 0.08) {
                let capped = (world[k].confidence * 0.25).min(0.15);
                world[k].confidence = capped;
                scr[k].confidence = capped;
            }
        }
    }

    let Some(prev) = prev_world else {
        return;
    };

    // Guard against single-frame contralateral elbow/wrist/knee/ankle steals and spikes.
    let raw_world = *world;
    for &(k, opp) in &[
        (13usize, 14usize),
        (14, 13),
        (15, 16),
        (16, 15),
        (25, 26),
        (26, 25),
        (27, 28),
        (28, 27),
    ] {
        let jump = (world[k].vec3() - prev[k].vec3()).length();
        let dist_opp = (raw_world[k].vec3() - prev[opp].vec3()).length();
        let steal = world[k].confidence < 0.55
            && prev[opp].confidence >= 0.40
            && dist_opp < 0.22
            && jump > 0.32;
        let spike = prev[k].confidence >= 0.35 && world[k].confidence < 0.52 && jump > 0.35;
        if steal || spike {
            let blend = if prev[k].confidence < 0.45 && world[k].confidence >= 0.35 {
                0.35
            } else {
                0.0
            };
            world[k] = Point::new(
                prev[k].x + (world[k].x - prev[k].x) * blend,
                prev[k].y + (world[k].y - prev[k].y) * blend,
                prev[k].z + (world[k].z - prev[k].z) * blend,
                (prev[k].confidence * 0.90).max(0.20),
            );
        }
    }

    // Guard against profile-view 180-deg left/right swap on shoulders or hips in a single frame.
    for &(l_idx, r_idx) in &[(11usize, 12usize), (23, 24)] {
        let prev_lr = prev[l_idx].vec3() - prev[r_idx].vec3();
        let curr_lr = world[l_idx].vec3() - world[r_idx].vec3();
        let prev_len = prev_lr.length();
        let curr_len = curr_lr.length();
        if prev_len > 0.12 && curr_len > 0.04 {
            let cos = (curr_lr / curr_len).dot(prev_lr / prev_len);
            let min_conf = world[l_idx].confidence.min(world[r_idx].confidence);
            if cos < -0.60 && min_conf < 0.50 && curr_len < 0.20 {
                world.swap(l_idx, r_idx);
            }
        }
    }
}

pub(crate) struct HandCropDetection {
    pub world: [Point; 21],
    pub is_right: bool,
    pub wrist_px: Vec2,
    pub palm_span_px: f32,
}

/// Runs `mp_hand_cv.onnx` on an oriented square crop and un-rotates 3D world landmarks to Y-up meters.
pub(crate) fn run_hand_landmarker_crop(
    hand_lm: &mut Session,
    img: &RgbImage,
    center: Vec2,
    up_dir: Vec2,
    crop_side: f32,
) -> Result<Option<HandCropDetection>> {
    let angle_rad = std::f32::consts::FRAC_PI_2 - (-up_dir.y).atan2(up_dir.x);
    let crop = extract_rotated_crop_rgb(
        img,
        [center.x, center.y],
        [crop_side, crop_side],
        angle_rad,
        [224, 224],
    );
    let mut h_in_buf = Vec::with_capacity(224 * 224 * 3);
    for [r, g, b] in crop {
        h_in_buf.push(r / 255.0);
        h_in_buf.push(g / 255.0);
        h_in_buf.push(b / 255.0);
    }
    let h_in = ort::value::Tensor::from_array(([1, 224, 224, 3], h_in_buf))?;
    let h_out = hand_lm.run(ort::inputs![h_in])?;
    if h_out.len() < 4 {
        anyhow::bail!("Expected 4 hand landmarker outputs, got {}", h_out.len());
    }

    // mp_hand_cv outputs: Identity(63 screen), Identity_1(1 conf), Identity_2(1 handedness), Identity_3(63 world)
    let (_, screen) = h_out[0].try_extract_tensor::<f32>()?;
    let (_, conf_d) = h_out[1].try_extract_tensor::<f32>()?;
    let (_, hand_d) = h_out[2].try_extract_tensor::<f32>()?;
    let (_, w_d) = h_out[3].try_extract_tensor::<f32>()?;
    if conf_d.is_empty() || hand_d.is_empty() || w_d.len() < 63 || screen.len() < 29 {
        return Ok(None);
    }
    let conf = conf_d[0];
    if !(conf >= 0.35 && conf.is_finite()) {
        return Ok(None);
    }
    let is_right = hand_d[0] >= 0.5;
    let right_axis = Vec2::new(-up_dir.y, up_dir.x);
    let down_axis = Vec2::new(-up_dir.x, -up_dir.y);

    let mut world_21 = [Point::zero(); 21];
    for k in 0..21 {
        let wx = w_d[k * 3];
        let wy = w_d[k * 3 + 1];
        let wz = w_d[k * 3 + 2];
        // Flip from MediaPipe image(+x right, +y down, +z away) to Mixamo Y-up(+x, -y, -z)
        let sx = right_axis.x * wx + down_axis.x * wy;
        let sy = right_axis.y * wx + down_axis.y * wy;
        world_21[k] = Point::new(sx, -sy, -wz, conf);
    }
    let wrist_in_crop = (Vec2::new(screen[0], screen[1]) / 224.0 - Vec2::splat(0.5)) * crop_side;
    let wrist_px = center + right_axis * wrist_in_crop.x + down_axis * wrist_in_crop.y;
    let palm_span_px = Vec2::new(screen[27], screen[28]).distance(Vec2::new(screen[0], screen[1]))
        * crop_side
        / 224.0;
    if !wrist_px.is_finite() || !palm_span_px.is_finite() {
        return Ok(None);
    }
    Ok(Some(HandCropDetection {
        world: world_21,
        is_right,
        wrist_px,
        palm_span_px,
    }))
}

/// Computes 25 detailed ARKit-compatible facial blendshapes from FaceMesh-468/478 landmarks.
pub fn compute_geometric_blendshapes(pts: &[[f32; 3]]) -> Vec<(String, f32)> {
    if pts.len() < 468 {
        return Vec::new();
    }
    let dist = |a: usize, b: usize| -> f32 {
        let dx = pts[a][0] - pts[b][0];
        let dy = pts[a][1] - pts[b][1];
        let dz = pts[a][2] - pts[b][2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    };
    let face_h = dist(10, 152).max(1e-4);
    let eye_span = dist(33, 263).max(1e-4);
    let l_eye_w = dist(33, 133).max(1e-4);
    let r_eye_w = dist(362, 263).max(1e-4);

    // Eyes: blink, wide, squint
    let l_eye_h = (dist(159, 145) + dist(160, 144) + dist(158, 153)) / (3.0 * l_eye_w);
    let r_eye_h = (dist(386, 374) + dist(385, 380) + dist(387, 373)) / (3.0 * r_eye_w);
    let eye_blink_left = (1.0 - (l_eye_h - 0.12) / 0.18).clamp(0.0, 1.0);
    let eye_blink_right = (1.0 - (r_eye_h - 0.12) / 0.18).clamp(0.0, 1.0);
    let eye_wide_left = ((l_eye_h - 0.32) / 0.14).clamp(0.0, 1.0);
    let eye_wide_right = ((r_eye_h - 0.32) / 0.14).clamp(0.0, 1.0);
    let eye_squint_left = ((0.24 - l_eye_h) / 0.10).clamp(0.0, 1.0) * (1.0 - eye_blink_left * 0.5);
    let eye_squint_right =
        ((0.24 - r_eye_h) / 0.10).clamp(0.0, 1.0) * (1.0 - eye_blink_right * 0.5);

    // Iris gaze (landmarks 468 & 473 when 478-point model output is present)
    let (
        look_in_l,
        look_out_l,
        look_up_l,
        look_down_l,
        look_in_r,
        look_out_r,
        look_up_r,
        look_down_r,
    ) = if pts.len() >= 478 {
        let l_cx = (pts[33][0] + pts[133][0]) * 0.5;
        let l_cy = (pts[159][1] + pts[145][1]) * 0.5;
        let l_dx = (pts[468][0] - l_cx) / l_eye_w;
        let l_dy = (pts[468][1] - l_cy) / l_eye_w;

        let r_cx = (pts[362][0] + pts[263][0]) * 0.5;
        let r_cy = (pts[386][1] + pts[374][1]) * 0.5;
        let r_dx = (pts[473][0] - r_cx) / r_eye_w;
        let r_dy = (pts[473][1] - r_cy) / r_eye_w;

        (
            (-l_dx * 4.0).clamp(0.0, 1.0),
            (l_dx * 4.0).clamp(0.0, 1.0),
            (-l_dy * 5.0).clamp(0.0, 1.0),
            (l_dy * 5.0).clamp(0.0, 1.0),
            (r_dx * 4.0).clamp(0.0, 1.0),
            (-r_dx * 4.0).clamp(0.0, 1.0),
            (-r_dy * 5.0).clamp(0.0, 1.0),
            (r_dy * 5.0).clamp(0.0, 1.0),
        )
    } else {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    };

    // Brows
    let l_brow_h = dist(105, 159) / face_h;
    let r_brow_h = dist(334, 386) / face_h;
    let brow_inner_up =
        (((dist(107, 159) + dist(336, 386)) * 0.5 / face_h - 0.085) / 0.055).clamp(0.0, 1.0);
    let brow_outer_up_l = ((l_brow_h - 0.09) / 0.055).clamp(0.0, 1.0);
    let brow_outer_up_r = ((r_brow_h - 0.09) / 0.055).clamp(0.0, 1.0);
    let brow_down_l = ((0.078 - l_brow_h) / 0.035).clamp(0.0, 1.0);
    let brow_down_r = ((0.078 - r_brow_h) / 0.035).clamp(0.0, 1.0);

    // Jaw & Mouth
    let mouth_open_raw = dist(13, 14) / face_h;
    let jaw_open = ((mouth_open_raw - 0.02) / 0.22).clamp(0.0, 1.0);
    let mouth_w = dist(61, 291) / eye_span;
    let mouth_smile_l = ((-((pts[61][1] - pts[13][1]) / face_h) + 0.02) / 0.05).clamp(0.0, 1.0)
        * ((mouth_w - 0.44) / 0.22).clamp(0.2, 1.0);
    let mouth_smile_r = ((-((pts[291][1] - pts[13][1]) / face_h) + 0.02) / 0.05).clamp(0.0, 1.0)
        * ((mouth_w - 0.44) / 0.22).clamp(0.2, 1.0);
    let mouth_frown_l = (((pts[61][1] - pts[13][1]) / face_h - 0.03) / 0.04).clamp(0.0, 1.0);
    let mouth_frown_r = (((pts[291][1] - pts[13][1]) / face_h - 0.03) / 0.04).clamp(0.0, 1.0);
    let mouth_pucker = ((0.46 - mouth_w) / 0.18).clamp(0.0, 1.0) * (1.0 - jaw_open * 0.5);
    let mouth_funnel = ((0.50 - mouth_w) / 0.16).clamp(0.0, 1.0) * jaw_open;
    let jaw_dx = (pts[152][0] - pts[1][0]) / eye_span;
    let jaw_left = (jaw_dx / 0.18).clamp(0.0, 1.0);
    let jaw_right = (-jaw_dx / 0.18).clamp(0.0, 1.0);

    // Cheeks & Nose
    let cheek_squint_l = ((0.22 - dist(205, 145) / face_h) / 0.06).clamp(0.0, 1.0);
    let cheek_squint_r = ((0.22 - dist(425, 374) / face_h) / 0.06).clamp(0.0, 1.0);
    let nose_sneer_l = ((0.16 - dist(98, 133) / face_h) / 0.04).clamp(0.0, 1.0);
    let nose_sneer_r = ((0.16 - dist(327, 362) / face_h) / 0.04).clamp(0.0, 1.0);

    vec![
        ("eyeBlinkLeft".to_string(), eye_blink_left),
        ("eyeBlinkRight".to_string(), eye_blink_right),
        ("eyeWideLeft".to_string(), eye_wide_left),
        ("eyeWideRight".to_string(), eye_wide_right),
        ("eyeSquintLeft".to_string(), eye_squint_left),
        ("eyeSquintRight".to_string(), eye_squint_right),
        ("eyeLookInLeft".to_string(), look_in_l),
        ("eyeLookOutLeft".to_string(), look_out_l),
        ("eyeLookUpLeft".to_string(), look_up_l),
        ("eyeLookDownLeft".to_string(), look_down_l),
        ("eyeLookInRight".to_string(), look_in_r),
        ("eyeLookOutRight".to_string(), look_out_r),
        ("eyeLookUpRight".to_string(), look_up_r),
        ("eyeLookDownRight".to_string(), look_down_r),
        ("browInnerUp".to_string(), brow_inner_up),
        ("browOuterUpLeft".to_string(), brow_outer_up_l),
        ("browOuterUpRight".to_string(), brow_outer_up_r),
        ("browDownLeft".to_string(), brow_down_l),
        ("browDownRight".to_string(), brow_down_r),
        ("jawOpen".to_string(), jaw_open),
        ("jawLeft".to_string(), jaw_left),
        ("jawRight".to_string(), jaw_right),
        ("mouthSmileLeft".to_string(), mouth_smile_l),
        ("mouthSmileRight".to_string(), mouth_smile_r),
        ("mouthFrownLeft".to_string(), mouth_frown_l),
        ("mouthFrownRight".to_string(), mouth_frown_r),
        ("mouthPucker".to_string(), mouth_pucker),
        ("mouthFunnel".to_string(), mouth_funnel),
        ("cheekSquintLeft".to_string(), cheek_squint_l),
        ("cheekSquintRight".to_string(), cheek_squint_r),
        ("noseSneerLeft".to_string(), nose_sneer_l),
        ("noseSneerRight".to_string(), nose_sneer_r),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn degenerate_pose_crop_uses_upright_rotation() {
        assert_eq!(crop_up_direction(Vec2::ZERO), Vec2::NEG_Y);
        assert_eq!(crop_up_direction(Vec2::new(0.0, 1e-7)), Vec2::NEG_Y);
        assert_eq!(crop_up_direction(Vec2::new(3.0, 0.0)), Vec2::X);
    }

    #[test]
    fn face_blendshapes_require_a_complete_mesh() {
        assert!(compute_geometric_blendshapes(&[[0.0; 3]; 467]).is_empty());
        let shapes = compute_geometric_blendshapes(&[[0.0; 3]; 478]);
        assert!(!shapes.is_empty());
        assert!(shapes.iter().all(|(_, value)| (0.0..=1.0).contains(value)));
    }

    #[test]
    fn validate_and_sanitize_reject_closeup_phantom_and_attenuate_offscreen() {
        // Without a person detector box, a single visible arm/shoulder must be rejected.
        let mut phantom_w = [Point::new(0.0, 0.0, 0.0, 0.05); 33];
        phantom_w[12] = Point::new(-0.15, -0.4, 0.0, 0.70);
        phantom_w[14] = Point::new(-0.20, -0.1, 0.0, 0.70);
        phantom_w[16] = Point::new(-0.22, 0.2, 0.0, 0.70);
        let mut phantom_s = [Point::new(50.0, 200.0, 0.0, 0.05); 33];
        phantom_s[12] = Point::new(80.0, 180.0, 0.0, 0.70);
        phantom_s[14] = Point::new(60.0, 290.0, 0.0, 0.70);
        phantom_s[16] = Point::new(50.0, 390.0, 0.0, 0.70);
        assert!(!validate_mediapipe_pose(
            &phantom_w,
            Some(&phantom_s),
            640.0,
            480.0,
            false
        ));

        // Full torso inside image is valid and off-screen lower body gets attenuated.
        let mut prev = [Point::new(0.0, 0.0, 0.0, 0.9); 33];
        prev[11] = Point::new(0.18, -0.45, 0.0, 0.9);
        prev[12] = Point::new(-0.18, -0.45, 0.0, 0.9);
        prev[15] = Point::new(0.35, -0.10, 0.0, 0.9);
        prev[16] = Point::new(-0.35, -0.10, 0.0, 0.9);
        prev[23] = Point::new(0.10, 0.0, 0.0, 0.9);
        prev[24] = Point::new(-0.10, 0.0, 0.0, 0.9);

        let mut curr = prev;
        // Right wrist steals left wrist at low confidence
        curr[16] = Point::new(0.33, -0.12, 0.0, 0.30);
        let mut scr = [Point::new(320.0, 240.0, 0.0, 0.9); 33];
        scr[27] = Point::new(340.0, 620.0, 0.0, 0.8); // off-screen below 480p frame
        assert!(validate_mediapipe_pose(
            &curr,
            Some(&scr),
            640.0,
            480.0,
            true
        ));
        sanitize_mediapipe_33(&mut curr, Some(&mut scr), Some(&prev), 640.0, 480.0);
        assert!(curr[27].confidence <= 0.15);
        assert!(curr[16].x < -0.20);
    }

    #[test]
    #[ignore = "requires KINARA_MEDIAPIPE_TEST_IMAGE and KINARA_MEDIAPIPE_TEST_MODELS (local fixtures)"]
    fn test_mediapipe_face_and_pose_real_sample() {
        use crate::inference::models::{model_status, ModelStatus};

        let model_dir = std::env::var_os("KINARA_MEDIAPIPE_TEST_MODELS")
            .expect("set KINARA_MEDIAPIPE_TEST_MODELS to a prepopulated model directory");
        let model_dir = Path::new(&model_dir);
        for model in [
            ModelId::MpPersonDet,
            ModelId::MpPoseFull,
            ModelId::MpPalmDet,
            ModelId::MpHand,
            ModelId::MpFaceDet,
            ModelId::MpFaceMesh,
        ] {
            assert!(
                matches!(model_status(model_dir, model), ModelStatus::Ready(_)),
                "missing or incomplete test model {model:?} in {model_dir:?}"
            );
        }
        let image_path = std::env::var_os("KINARA_MEDIAPIPE_TEST_IMAGE")
            .expect("set KINARA_MEDIAPIPE_TEST_IMAGE to a full-body image with a visible face");
        let img = crate::video::open_image_rgb(std::path::Path::new(&image_path)).expect("open test image");
        let mut pipe = MediaPipePipeline::load(
            model_dir,
            ExecutionBackend::Cpu,
            MediaPipePoseVariant::Full,
            true,
            true,
        )
        .unwrap();
        let rig = MixamoRig::default();
        let pose = pipe.process_frame(&img, &rig, 0, 0.0, true, true).unwrap();
        println!(
            "MP real sample: conf={:.3}, root={:?}, face_pts={:?}, blendshapes={:?}",
            pose.confidence,
            pose.root_pos,
            pose.face_landmarks.as_ref().map(|v| v.len()),
            pose.face_blendshapes,
        );
        assert!(pose.confidence > 0.3);
        assert_eq!(pose.face_landmarks.as_ref().map(|v| v.len()), Some(478));
    }
}
