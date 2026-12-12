//! Reference hinge constraints (`ref/mocap/mixamo_rig.py::constrain_hinges`)
//! and 3D/2D-lifted Mixamo 52-bone pose solver (`PoseRetargeter`).

use glam::{DMat3, DQuat, DVec3, Mat3, Vec3, Vec3Swizzles};
use std::collections::HashMap;

use crate::skeleton::{
    align_dmat3, fit_frame, perpendicular_dvec3, unit_dvec3, MixamoRig, Point, PoseFrame,
    BODY_BONE_COUNT, BONE_COUNT, HINGES,
};
use crate::solver::head_solver::{clamp_head_and_split_neck, solve_head_from_2d};

#[derive(Debug, Clone)]
struct HingeHistory {
    normal: DVec3,
    frame: DMat3,
    axis: DVec3,
}

/// Enforces exact 2-bone anatomical bend planes on knees and elbows (`ref/mocap/mixamo_rig.py:175-260`).
#[derive(Debug, Clone, Default)]
pub struct HingeSolver {
    state: HashMap<usize, HingeHistory>,
}

impl HingeSolver {
    pub fn reset(&mut self) {
        self.state.clear();
    }

    pub fn constrain_hinges(
        &mut self,
        rig: &MixamoRig,
        observed_points: Option<&[Vec3; BODY_BONE_COUNT]>,
        frame: &mut PoseFrame,
        preserve_arms: bool,
    ) {
        self.constrain_hinges_impl(rig, observed_points, frame, preserve_arms, false);
    }

    fn constrain_hinges_impl(
        &mut self,
        rig: &MixamoRig,
        observed_points: Option<&[Vec3; BODY_BONE_COUNT]>,
        frame: &mut PoseFrame,
        preserve_arms: bool,
        retarget_segment_lengths: bool,
    ) {
        let mut rotations: [DMat3; BONE_COUNT] =
            std::array::from_fn(|j| frame.world_rotations[j].as_dmat3());

        for &(upper, middle, end, axis_f) in &HINGES {
            if preserve_arms && (upper == 16 || upper == 17) {
                continue;
            }
            let u0 = unit_dvec3(
                (rig.rest[middle] - rig.rest[upper]).as_dvec3(),
                DVec3::NEG_Y,
            );
            let l0 = unit_dvec3((rig.rest[end] - rig.rest[middle]).as_dvec3(), DVec3::NEG_Y);
            let a = (rig.rest[middle] - rig.rest[upper]).length() as f64;
            let b = (rig.rest[end] - rig.rest[middle]).length() as f64;
            let normal0 = axis_f.as_dvec3();

            let p_upper = frame.world_positions[upper].as_dvec3();
            let limb_off = observed_points
                .map(|o| p_upper - o[upper].as_dvec3())
                .unwrap_or(DVec3::ZERO);
            let p_mid = observed_points
                .map(|o| o[middle].as_dvec3() + limb_off)
                .unwrap_or_else(|| frame.world_positions[middle].as_dvec3());
            let p_end = observed_points
                .map(|o| o[end].as_dvec3() + limb_off)
                .unwrap_or_else(|| frame.world_positions[end].as_dvec3());

            let u_obs = unit_dvec3(p_mid - p_upper, u0);
            let v_obs = unit_dvec3(p_end - p_mid, l0);
            let observed = u_obs.cross(v_obs);
            let delta = p_end - p_upper;
            let direction = unit_dvec3(delta, u0);
            let observed_height = (p_mid - p_upper).cross(direction).length();

            let mut hint = perpendicular_dvec3(
                rotations[upper] * normal0,
                u_obs,
                rotations[upper] * u0.cross(normal0),
            );
            let mut transported = hint;
            let prev_opt = self.state.get(&upper).cloned();
            if let Some(ref prev) = prev_opt {
                transported = rotations[upper] * prev.frame.transpose() * prev.normal;
                transported = perpendicular_dvec3(transported, u_obs, hint);
                hint = unit_dvec3(0.8 * transported + 0.2 * hint, hint);
            }

            let candidate = unit_dvec3(observed, hint);
            let low = (a + b) * 0.01;
            let high = (a + b) * 0.03;
            let t = ((observed_height - low) / (high - low).max(1e-9)).clamp(0.0, 1.0);
            let mut weight = t * t * (3.0 - 2.0 * t);

            // Anatomical pole-vector prior: knees bend forward (+Z in pelvis), elbows soft-biased backward/outward
            let pole_prior = if upper < 3 {
                unit_dvec3(rotations[0] * DVec3::Z, DVec3::Z)
            } else {
                let lat_x = if upper == 16 { 0.35 } else { -0.35 };
                unit_dvec3(
                    rotations[9] * DVec3::new(lat_x, 0.0, -1.0).normalize(),
                    DVec3::NEG_Z,
                )
            };
            if upper < 3 && (-candidate.cross(direction)).dot(pole_prior) < 0.0 {
                weight = 0.0;
            }
            let straight_noisy = observed_height < (a + b) * 0.10;
            if candidate.dot(hint) < 0.0 && (observed_height < high || straight_noisy) {
                if observed_height < high || candidate.dot(hint) < -0.15 {
                    weight = 0.0;
                } else {
                    weight *= 0.25;
                }
            }
            if upper < 3 && (-hint.cross(direction)).dot(pole_prior) < 0.0 {
                hint = unit_dvec3(pole_prior.cross(direction), hint);
            }

            let mut normal =
                perpendicular_dvec3((1.0 - weight) * hint + weight * candidate, u_obs, hint);

            if let Some(ref prev) = prev_opt {
                let theta = normal.dot(transported).clamp(-1.0, 1.0).acos();
                let axis_step = u_obs.dot(prev.axis).clamp(-1.0, 1.0).acos();
                let max_step = if observed_height < high {
                    25.0_f64.to_radians()
                } else {
                    40.0_f64.to_radians()
                };
                if theta > max_step && axis_step < 35.0_f64.to_radians() {
                    let perp = unit_dvec3(normal - transported * normal.dot(transported), normal);
                    normal = unit_dvec3(transported + perp * max_step.tan(), normal);
                }
            }

            // Reference leg_poles & arm_poles (ref/mocap/mixamo_rig.py:225-238):
            // - Knees (1, 2): project anatomical pelvis left-right hinge axis (+X) so knees never bend sideways.
            // - Elbows (16, 17): transport proximal collar/thorax hinge axis along shoulder-to-wrist swing,
            //   blending smoothly with observed plane when confident and consistent with thorax posterior prior.
            if upper < 3 {
                let leg_pole = unit_dvec3(rotations[0] * DVec3::X, DVec3::X);
                let obs_w = 0.35 + 0.50 * weight;
                let blended = unit_dvec3(obs_w * normal + (1.0 - obs_w) * leg_pole, leg_pole);
                normal = perpendicular_dvec3(blended, direction, hint);
                let pelvis_fwd = unit_dvec3(rotations[0] * DVec3::Z, DVec3::Z);
                if (-normal.cross(direction)).dot(pelvis_fwd) < 0.0 {
                    normal = unit_dvec3(pelvis_fwd.cross(direction), leg_pole);
                }
            } else {
                let collar = if upper == 16 { 13 } else { 14 };
                let arm_pole = unit_dvec3(rotations[collar] * normal0, normal0);
                let transported_arm = align_dmat3(rotations[upper] * u0, direction) * arm_pole;
                let blended = if prev_opt.is_some() {
                    unit_dvec3(0.55 * normal + 0.45 * transported_arm, transported_arm)
                } else {
                    unit_dvec3(0.35 * normal + 0.65 * transported_arm, transported_arm)
                };
                normal = perpendicular_dvec3(blended, direction, hint);
            }

            // Clamp flexion angle: knees [2°, 150°], elbows [5°, 155°]
            let (min_flex, max_flex) = if upper < 3 {
                (2.0_f64.to_radians(), 150.0_f64.to_radians())
            } else {
                (5.0_f64.to_radians(), 155.0_f64.to_radians())
            };
            let min_reach = (a * a + b * b + 2.0 * a * b * max_flex.cos())
                .max(0.0)
                .sqrt()
                .max((a - b).abs() + 1e-7);
            let max_reach = (a * a + b * b + 2.0 * a * b * min_flex.cos())
                .max(0.0)
                .sqrt()
                .min(a + b - 1e-7);
            if a < 1e-7 || b < 1e-7 || min_reach > max_reach {
                continue;
            }
            // The COCO lift uses torso scale, not measured metric limb lengths.
            // A short projected limb is not necessarily bent: derive its reach
            // from the two observed segment directions at the rig's proportions.
            let reach = if retarget_segment_lengths {
                (a * u_obs + b * v_obs).length()
            } else {
                delta.length()
            };
            let distance = reach.clamp(min_reach, max_reach);

            let mut normal = perpendicular_dvec3(normal, direction, hint);
            if upper < 3 && (-normal.cross(direction)).dot(pole_prior) < 0.0 {
                normal = unit_dvec3(pole_prior.cross(direction), normal);
            }

            let cosine =
                ((a * a + distance * distance - b * b) / (2.0 * a * distance)).clamp(-1.0, 1.0);
            let u = direction * cosine
                - normal.cross(direction) * (1.0 - cosine * cosine).max(0.0).sqrt();
            let angle = ((distance * distance - a * a - b * b) / (2.0 * a * b))
                .clamp(-1.0, 1.0)
                .acos()
                .clamp(min_flex, max_flex);
            let v = u * angle.cos() + normal.cross(u) * angle.sin();

            self.state.insert(
                upper,
                HingeHistory {
                    normal,
                    frame: rotations[upper],
                    axis: u,
                },
            );

            // Reconstruct upper & middle in the exact shared hinge plane (ref/mocap/mixamo_rig.py:251-256)
            // while preserving distal end-effector alignment via delta_mid.
            let old_mid_rot = rotations[middle];
            for &(j, dir_j, ref_j) in &[(upper, u, u0), (middle, v, l0)] {
                let normal_j = unit_dvec3(normal - dir_j * normal.dot(dir_j), normal);
                let rest_n = unit_dvec3(normal0 - ref_j * normal0.dot(ref_j), normal0);
                let now = DMat3::from_cols(dir_j, normal_j, dir_j.cross(normal_j));
                let before = DMat3::from_cols(ref_j, rest_n, ref_j.cross(rest_n));
                rotations[j] = now * before.transpose();
            }

            // Propagate delta rotation to distal end-effector (foot/toe or hand/fingers)
            let delta_mid = rotations[middle] * old_mid_rot.transpose();
            rotations[end] = delta_mid * rotations[end];
            if end == 7 {
                rotations[10] = delta_mid * rotations[10];
            } else if end == 8 {
                rotations[11] = delta_mid * rotations[11];
            } else if end == 20 {
                for rot in &mut rotations[22..37] {
                    *rot = delta_mid * *rot;
                }
            } else if end == 21 {
                for rot in &mut rotations[37..52] {
                    *rot = delta_mid * *rot;
                }
            }
        }

        let world_f32: [Mat3; BONE_COUNT] = std::array::from_fn(|j| rotations[j].as_mat3());
        frame.set_from_world_rotations(rig, &world_f32);
    }
}

/// Frame metadata passed to [`PoseRetargeter`].
#[derive(Debug, Clone, Copy)]
pub struct SolveContext {
    pub img_size: [f32; 2],
    pub frame_index: usize,
    pub timestamp: f64,
    pub body_ik: bool,
}

/// Converts 3D MediaPipe world landmarks or 2D RTMPose COCO keypoints into Mixamo 52-bone poses.
#[derive(Debug, Clone, Default)]
pub struct PoseRetargeter {
    hinges: HingeSolver,
    origin: Option<DVec3>,
    prev_joints: Option<[DVec3; BODY_BONE_COUNT]>,
    prev_sh_lr: Option<DVec3>,
    prev_hip_lr: Option<DVec3>,
    sh_width_ref: Option<f64>,
    hip_width_ref: Option<f64>,
}

impl PoseRetargeter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.hinges.reset();
        self.origin = None;
        self.prev_joints = None;
        self.prev_sh_lr = None;
        self.prev_hip_lr = None;
        self.sh_width_ref = None;
        self.hip_width_ref = None;
    }

    /// Carries stable placement/reference state over when a track identity changes
    /// (e.g. detector re-acquisition), avoiding a root snap and yaw-sign flip.
    pub fn inherit_continuity_from(&mut self, other: &Self) {
        if self.origin.is_none() {
            self.origin = other.origin;
        }
        if self.sh_width_ref.is_none() {
            self.sh_width_ref = other.sh_width_ref;
        }
        if self.hip_width_ref.is_none() {
            self.hip_width_ref = other.hip_width_ref;
        }
        if self.prev_sh_lr.is_none() {
            self.prev_sh_lr = other.prev_sh_lr;
        }
        if self.prev_hip_lr.is_none() {
            self.prev_hip_lr = other.prev_hip_lr;
        }
    }

    /// Retargets MediaPipe 33 metric world landmarks (plus screen landmarks for camera-space placement).
    pub fn retarget_mediapipe_33(
        &mut self,
        world_33: &[Point; 33],
        screen_33: Option<&[Point; 33]>,
        rig: &MixamoRig,
        ctx: SolveContext,
    ) -> PoseFrame {
        let [img_w, img_h] = ctx.img_size;
        let to_yup = |p: &Point| DVec3::new(p.x as f64, -(p.y as f64), -(p.z as f64));
        let pts33: [DVec3; 33] = std::array::from_fn(|i| to_yup(&world_33[i]));

        let hip_mid = (pts33[23] + pts33[24]) * 0.5;
        let mut shoulder_mid = (pts33[11] + pts33[12]) * 0.5;
        let torso_vec = shoulder_mid - hip_mid;
        let torso_h = torso_vec.length().max(0.2);

        // Regularize extreme monocular backward torso pitch when arms are raised overhead
        let hands_raised =
            pts33[15].y > shoulder_mid.y + 0.05 && pts33[16].y > shoulder_mid.y + 0.05;
        let hip_lr_mp = unit_dvec3(pts33[23] - pts33[24], DVec3::X);
        let hip_fwd_mp = unit_dvec3(hip_lr_mp.cross(DVec3::Y), DVec3::Z);
        let sag_z = torso_vec.dot(hip_fwd_mp);
        let max_back = if hands_raised {
            -0.18 * torso_h
        } else {
            -0.35 * torso_h
        };
        if sag_z < max_back {
            let excess = max_back - sag_z;
            let shift = hip_fwd_mp * excess;
            shoulder_mid += shift;
        }

        let mut joints = [DVec3::ZERO; BODY_BONE_COUNT];
        joints[0] = hip_mid;
        joints[1] = pts33[23];
        joints[2] = pts33[24];
        joints[4] = pts33[25];
        joints[5] = pts33[26];
        joints[7] = pts33[27];
        joints[8] = pts33[28];
        joints[10] = pts33[31];
        joints[11] = pts33[32];
        joints[3] = hip_mid.lerp(shoulder_mid, 0.28);
        joints[6] = hip_mid.lerp(shoulder_mid, 0.62);
        joints[9] = hip_mid.lerp(shoulder_mid, 0.92);
        joints[12] = shoulder_mid + unit_dvec3(shoulder_mid - hip_mid, DVec3::Y) * (0.14 * torso_h);
        let ear_mid = (pts33[7] + pts33[8]) * 0.5;
        let ears_ok = world_33[7].confidence > 0.2 && world_33[8].confidence > 0.2;
        joints[15] = if ears_ok { ear_mid } else { pts33[0] };
        joints[13] = shoulder_mid.lerp(pts33[11], 0.35);
        joints[14] = shoulder_mid.lerp(pts33[12], 0.35);
        joints[16] = pts33[11];
        joints[17] = pts33[12];
        joints[18] = pts33[13];
        joints[19] = pts33[14];
        joints[20] = pts33[15];
        joints[21] = pts33[16];

        // Camera placement estimate (weak perspective from screen landmarks onto meter rig height)
        let min_foot_y = pts33[29]
            .y
            .min(pts33[30].y)
            .min(pts33[31].y)
            .min(pts33[32].y);
        let pelvis_above_floor =
            (hip_mid.y - min_foot_y + 0.045).clamp(0.42, rig.rest[0].y as f64 + 0.12);
        let root_pos = if let Some(scr) = screen_33 {
            let scr_hip = DVec3::new(
                (scr[23].x as f64 + scr[24].x as f64) * 0.5,
                (scr[23].y as f64 + scr[24].y as f64) * 0.5,
                0.0,
            );
            let scr_sh = DVec3::new(
                (scr[11].x as f64 + scr[12].x as f64) * 0.5,
                (scr[11].y as f64 + scr[12].y as f64) * 0.5,
                0.0,
            );
            let scr_torso_px = (scr_hip - scr_sh).length().max(12.0);
            let focal = (img_w.max(img_h).max(64.0) as f64) * 1.2;
            let depth = (torso_h * focal / scr_torso_px).clamp(0.6, 15.0);
            let cam_x = (scr_hip.x - img_w as f64 * 0.5) / focal * depth;
            let placed = DVec3::new(cam_x, pelvis_above_floor, -depth);
            let origin = *self
                .origin
                .get_or_insert(DVec3::new(placed.x, 0.0, placed.z));
            Vec3::new(
                (placed.x - origin.x) as f32,
                pelvis_above_floor as f32,
                (placed.z - origin.z) as f32,
            )
        } else {
            Vec3::new(
                hip_mid.x as f32,
                pelvis_above_floor as f32,
                hip_mid.z as f32,
            )
        };

        let head_look = ears_ok.then(|| {
            let nose = pts33[0];
            let face_fwd = unit_dvec3(nose - ear_mid, DVec3::Z);
            let face_left = unit_dvec3(pts33[7] - pts33[8], DVec3::X);
            HeadTarget::Basis(
                face_left,
                unit_dvec3(face_fwd.cross(face_left), DVec3::Y),
                face_fwd,
            )
        });
        let conf = world_33[11..29].iter().map(|p| p.confidence).sum::<f32>() / 18.0;
        self.solve_from_joints_22(&joints, head_look, root_pos, rig, conf, ctx)
    }

    /// Lifts 2D COCO-17 keypoints (+ optional WholeBody 6 foot / 68 face keypoints) into Y-up 3D meters and solves the rig.
    pub fn retarget_coco_2d(
        &mut self,
        kpts17: &[Point; 17],
        feet6: Option<&[Point; 6]>,
        face68: Option<&[Point; 68]>,
        rig: &MixamoRig,
        ctx: SolveContext,
    ) -> PoseFrame {
        let [img_w, img_h] = ctx.img_size;
        let mid_sh_2d = (kpts17[5].xy() + kpts17[6].xy()) * 0.5;
        let mid_hip_2d = (kpts17[11].xy() + kpts17[12].xy()) * 0.5;
        let rig_sh_mid = (rig.rest[16] + rig.rest[17]) * 0.5;
        let rig_torso = (rig_sh_mid - rig.rest[0]).length().max(0.35);
        let px_torso = (mid_hip_2d - mid_sh_2d).length().max(12.0);
        let meters_per_px = rig_torso / px_torso;

        // Placement depth via weak perspective (focal_factor = 1.2)
        let focal = img_w.max(img_h).max(64.0) * 1.2;
        let depth = (focal * meters_per_px).clamp(0.6, 15.0) as f64;
        let cam_x = ((mid_hip_2d.x - img_w * 0.5) * meters_per_px) as f64;
        let rig_leg_h = (rig.rest[0].y - rig.rest[7].y).max(0.5) as f64;
        let mut max_leg_seg_px = 0.0_f32;
        for &(hip_i, knee_i, ankle_i) in &[(11usize, 13usize, 15usize), (12usize, 14usize, 16usize)]
        {
            if kpts17[hip_i].confidence > 0.2
                && kpts17[knee_i].confidence > 0.2
                && kpts17[ankle_i].confidence > 0.2
            {
                let seg = (kpts17[knee_i].xy() - kpts17[hip_i].xy()).length()
                    + (kpts17[ankle_i].xy() - kpts17[knee_i].xy()).length();
                max_leg_seg_px = max_leg_seg_px.max(seg);
            }
        }
        let pelvis_above_ankle = [kpts17[15], kpts17[16]]
            .iter()
            .filter(|p| p.confidence > 0.2)
            .map(|p| p.y)
            .reduce(f32::max)
            .map(|min_ankle_y| {
                let vert_px = (min_ankle_y - mid_hip_2d.y).max(20.0);
                if max_leg_seg_px > 20.0 {
                    let straightness = (vert_px / max_leg_seg_px).clamp(0.45, 1.02) as f64;
                    rig_leg_h * straightness
                } else {
                    (vert_px * meters_per_px) as f64
                }
            })
            .unwrap_or_else(|| (rig.rest[0].y - 0.08).max(0.5) as f64);
        let placed = DVec3::new(cam_x, pelvis_above_ankle + 0.08, -depth);
        let origin = *self
            .origin
            .get_or_insert(DVec3::new(placed.x, 0.0, placed.z));
        let root_pos = Vec3::new(
            (placed.x - origin.x) as f32,
            (pelvis_above_ankle as f32 + 0.08).clamp(0.45, rig.rest[0].y + 0.12),
            (placed.z - origin.z) as f32,
        );

        let lift = |pt: &Point| -> DVec3 {
            let dx = ((pt.x - mid_hip_2d.x) * meters_per_px) as f64;
            let dy = -((pt.y - mid_hip_2d.y) * meters_per_px) as f64;
            let dz = -(pt.z * meters_per_px) as f64;
            DVec3::new(dx, dy + pelvis_above_ankle + 0.08, dz)
        };

        let mut joints = [DVec3::ZERO; BODY_BONE_COUNT];
        joints[0] = DVec3::new(0.0, pelvis_above_ankle + 0.08, 0.0);
        let mut hip_l = lift(&kpts17[11]);
        let mut hip_r = lift(&kpts17[12]);

        let sh_l_raw = lift(&kpts17[5]);
        let sh_r_raw = lift(&kpts17[6]);
        let nose = lift(&kpts17[0]);

        // Reconstruct missing Z separation on shoulders & hips during 2D profile/side views
        // so left-right span rotates smoothly in XZ instead of collapsing to vertical Y noise.
        // The reference span adapts to the observed subject instead of the fixed rig rest
        // width: a person whose natural span is narrower than the rig would otherwise be
        // reconstructed as permanently twisted (a ~15% shortfall becomes ~37 deg of yaw).
        let rest_hip_w = (rig.rest[1] - rig.rest[2]).length().max(0.14) as f64;
        let rest_sh_w = (rig.rest[16] - rig.rest[17]).length().max(0.28) as f64;
        let sh_span_obs = (sh_l_raw.x - sh_r_raw.x).abs();
        let hip_span_obs = (hip_l.x - hip_r.x).abs();
        let sh_ref = adapt_width_ref(&mut self.sh_width_ref, sh_span_obs, rest_sh_w * 0.55);
        let hip_ref = adapt_width_ref(&mut self.hip_width_ref, hip_span_obs, rest_hip_w * 0.55);

        let mut profile_z_sign = self
            .prev_sh_lr
            .map(|v| if v.z >= 0.0 { 1.0 } else { -1.0 })
            .unwrap_or(1.0);
        // 1. Foot-direction cue (WholeBody-133 toe - heel): remains accurate when head turns toward camera.
        let mut foot_facing: Option<(f64, f64)> = None;
        if let Some(f6) = feet6 {
            let mut sum_dx = 0.0_f64;
            let mut cnt = 0usize;
            let mut signs = [0.0_f64; 2];
            for (idx, &(toe_i, heel_i)) in [(0usize, 2usize), (3usize, 5usize)].iter().enumerate() {
                if usable_foot_landmark(&f6[toe_i]) && usable_foot_landmark(&f6[heel_i]) {
                    let dx = (f6[toe_i].x as f64 - f6[heel_i].x as f64) * meters_per_px as f64;
                    if dx.is_finite() {
                        signs[idx] = dx;
                        sum_dx += dx;
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                let avg_dx = sum_dx / cnt as f64;
                let agree = cnt == 1 || signs[0] * signs[1] >= 0.0;
                if agree && avg_dx.abs() > 0.045 {
                    foot_facing = Some((if avg_dx < 0.0 { 1.0 } else { -1.0 }, avg_dx.abs()));
                }
            }
        }
        // 2. Head cue (nose vs ear midpoint in consistent image-space origin).
        let mut head_facing: Option<(f64, f64)> = None;
        if kpts17[0].confidence > 0.2 {
            let cue = if kpts17[3].confidence > 0.2 && kpts17[4].confidence > 0.2 {
                let ear_mid_x = 0.5 * (kpts17[3].x + kpts17[4].x);
                ((kpts17[0].x - ear_mid_x) * meters_per_px) as f64
            } else {
                ((kpts17[0].x - mid_sh_2d.x) * meters_per_px) as f64
            };
            if cue.abs() > 0.04 {
                // Facing image-left (cue < 0) puts left shoulder toward camera (+Z -> sh_l.z - sh_r.z > 0)
                head_facing = Some((if cue < 0.0 { 1.0 } else { -1.0 }, cue.abs()));
            }
        }
        let mut applied_foot = false;
        if let Some((wanted, mag)) = foot_facing {
            if sh_span_obs < sh_ref * 0.85 || mag > 0.09 {
                if wanted == profile_z_sign || mag > 0.065 {
                    profile_z_sign = wanted;
                }
                applied_foot = true;
            }
        }
        if !applied_foot {
            if let Some((wanted, mag)) = head_facing {
                if wanted == profile_z_sign || mag > 0.07 {
                    profile_z_sign = wanted;
                }
            }
        }

        let sh_dx = (sh_l_raw.x - sh_r_raw.x).clamp(-sh_ref, sh_ref);
        let sh_dz = profile_z_sign * (sh_ref * sh_ref - sh_dx * sh_dx).max(0.0).sqrt();
        let sh_foreshorten = (1.0 - (sh_dx.abs() / sh_ref.max(1e-6))).clamp(0.0, 1.0);
        let sh_dy = (sh_l_raw.y - sh_r_raw.y) * (1.0 - 0.85 * sh_foreshorten);
        let sh_mid_y = 0.5 * (sh_l_raw.y + sh_r_raw.y);
        let sh_mid_x = 0.5 * (sh_l_raw.x + sh_r_raw.x);
        let sh_l = DVec3::new(sh_mid_x + 0.5 * sh_dx, sh_mid_y + 0.5 * sh_dy, 0.5 * sh_dz);
        let sh_r = DVec3::new(sh_mid_x - 0.5 * sh_dx, sh_mid_y - 0.5 * sh_dy, -0.5 * sh_dz);
        self.prev_sh_lr = Some(unit_dvec3(sh_l - sh_r, DVec3::X));

        let hip_dx = (hip_l.x - hip_r.x).clamp(-hip_ref, hip_ref);
        let hip_z_sign = profile_z_sign;
        let hip_dz = hip_z_sign * (hip_ref * hip_ref - hip_dx * hip_dx).max(0.0).sqrt();
        let hip_foreshorten = (1.0 - (hip_dx.abs() / hip_ref.max(1e-6))).clamp(0.0, 1.0);
        let hip_dy = (hip_l.y - hip_r.y) * (1.0 - 0.85 * hip_foreshorten);
        let hip_mid_y = 0.5 * (hip_l.y + hip_r.y);
        let hip_mid_x = 0.5 * (hip_l.x + hip_r.x);
        hip_l = DVec3::new(
            hip_mid_x + 0.5 * hip_dx,
            hip_mid_y + 0.5 * hip_dy,
            0.5 * hip_dz,
        );
        hip_r = DVec3::new(
            hip_mid_x - 0.5 * hip_dx,
            hip_mid_y - 0.5 * hip_dy,
            -0.5 * hip_dz,
        );
        self.prev_hip_lr = Some(unit_dvec3(hip_l - hip_r, DVec3::X));

        joints[1] = hip_l;
        joints[2] = hip_r;
        let hip_span_v = joints[1] - joints[2];
        let hips_fwd_xz = unit_dvec3(DVec3::new(-hip_span_v.z, 0.0, hip_span_v.x), DVec3::Z);
        let leg_rest_len = ((rig.rest[4] - rig.rest[1]).length()
            + (rig.rest[7] - rig.rest[4]).length())
        .max(0.4) as f64;
        let l_leg_2d = (lift(&kpts17[15]) - hip_l).xy().length();
        let r_leg_2d = (lift(&kpts17[16]) - hip_r).xy().length();
        let l_knee_bias =
            ((1.0 - (l_leg_2d / leg_rest_len).clamp(0.0, 1.0)) * 2.5).clamp(0.05, 1.0) * 0.35;
        let r_knee_bias =
            ((1.0 - (r_leg_2d / leg_rest_len).clamp(0.0, 1.0)) * 2.5).clamp(0.05, 1.0) * 0.35;
        joints[4] = solve_depth_child_dir(
            joints[1],
            lift(&kpts17[13]),
            (rig.rest[4] - rig.rest[1]).length() as f64,
            hips_fwd_xz,
            l_knee_bias,
        );
        joints[5] = solve_depth_child_dir(
            joints[2],
            lift(&kpts17[14]),
            (rig.rest[5] - rig.rest[2]).length() as f64,
            hips_fwd_xz,
            r_knee_bias,
        );
        joints[7] = solve_depth_child_dir(
            joints[4],
            lift(&kpts17[15]),
            (rig.rest[7] - rig.rest[4]).length() as f64,
            hips_fwd_xz,
            -0.10,
        );
        joints[8] = solve_depth_child_dir(
            joints[5],
            lift(&kpts17[16]),
            (rig.rest[8] - rig.rest[5]).length() as f64,
            hips_fwd_xz,
            -0.10,
        );
        for (ankle, toe, landmark) in [(7, 10, 0), (8, 11, 3)] {
            let observed = feet6
                .map(|feet| &feet[landmark])
                .filter(|point| usable_foot_landmark(point))
                .map(lift)
                .filter(|point| point.is_finite());
            let ankle = joints[ankle];
            let forward = hips_fwd_xz * 0.13;
            joints[toe] = if let Some(point) = observed {
                DVec3::new(point.x, point.y.min(ankle.y - 0.03), ankle.z + forward.z)
            } else {
                ankle + forward - DVec3::Y * 0.07
            };
        }

        let sh_mid = (sh_l + sh_r) * 0.5;
        let sh_span_v = sh_l - sh_r;
        let sh_fwd_xz = unit_dvec3(DVec3::new(-sh_span_v.z, 0.0, sh_span_v.x), hips_fwd_xz);
        joints[3] = joints[0].lerp(sh_mid, 0.28);
        joints[6] = joints[0].lerp(sh_mid, 0.62);
        joints[9] = joints[0].lerp(sh_mid, 0.92);
        joints[12] = sh_mid + DVec3::new(0.0, 0.07, 0.0);
        joints[15] = DVec3::new(nose.x, nose.y + 0.02, joints[12].z + sh_fwd_xz.z * 0.03);
        joints[13] = sh_mid.lerp(sh_l, 0.35);
        joints[14] = sh_mid.lerp(sh_r, 0.35);
        joints[16] = sh_l;
        joints[17] = sh_r;
        let uarm_len = (rig.rest[18] - rig.rest[16]).length().max(0.2) as f64;
        let l_uarm_2d = (lift(&kpts17[7]) - sh_l).xy().length();
        let r_uarm_2d = (lift(&kpts17[8]) - sh_r).xy().length();
        let l_elb_bias = -0.25 * (1.0 - (l_uarm_2d / uarm_len).clamp(0.0, 1.0));
        let r_elb_bias = -0.25 * (1.0 - (r_uarm_2d / uarm_len).clamp(0.0, 1.0));
        joints[18] = solve_depth_child_dir(
            joints[16],
            lift(&kpts17[7]),
            uarm_len,
            sh_fwd_xz,
            l_elb_bias,
        );
        joints[19] = solve_depth_child_dir(
            joints[17],
            lift(&kpts17[8]),
            uarm_len,
            sh_fwd_xz,
            r_elb_bias,
        );
        // COCO does not observe wrist depth. Do not push both wrists forward
        // just because a forearm looks short in the image.
        joints[20] = solve_depth_child_dir(
            joints[18],
            lift(&kpts17[9]),
            (rig.rest[20] - rig.rest[18]).length() as f64,
            sh_fwd_xz,
            0.0,
        );
        joints[21] = solve_depth_child_dir(
            joints[19],
            lift(&kpts17[10]),
            (rig.rest[21] - rig.rest[19]).length() as f64,
            sh_fwd_xz,
            0.0,
        );

        let head_target = Some(HeadTarget::Keypoints2d { kpts17, face68 });
        let conf = kpts17.iter().map(|p| p.confidence).sum::<f32>() / 17.0;
        self.solve_from_joints_22(&joints, head_target, root_pos, rig, conf, ctx)
    }

    fn solve_from_joints_22(
        &mut self,
        raw_pts: &[DVec3; BODY_BONE_COUNT],
        head_target: Option<HeadTarget<'_>>,
        root_pos: Vec3,
        rig: &MixamoRig,
        confidence: f32,
        ctx: SolveContext,
    ) -> PoseFrame {
        // Pre-IK landmark smoothing to suppress 2D/3D detector jitter before hinge solving
        let smooth_alpha = (0.35 + 0.35 * confidence as f64).clamp(0.25, 0.70);
        let pts: [DVec3; BODY_BONE_COUNT] = if let Some(prev) = self.prev_joints {
            std::array::from_fn(|i| prev[i].lerp(raw_pts[i], smooth_alpha))
        } else {
            *raw_pts
        };
        self.prev_joints = Some(pts);
        let pts = &pts;
        let mut world_rot = [DMat3::IDENTITY; BONE_COUNT];

        // 1. Pelvis rigid orientation via fit_frame
        let hip_lr_rest = unit_dvec3((rig.rest[1] - rig.rest[2]).as_dvec3(), DVec3::X);
        let hip_up_rest = unit_dvec3((rig.rest[3] - rig.rest[0]).as_dvec3(), DVec3::Y);
        let hip_lr_obs = unit_dvec3(pts[1] - pts[2], DVec3::X);
        let hip_up_obs = unit_dvec3(pts[9] - pts[0], DVec3::Y);
        let hip_fwd_obs = unit_dvec3(hip_lr_obs.cross(hip_up_obs), DVec3::Z);
        let hip_up_orth = unit_dvec3(hip_fwd_obs.cross(hip_lr_obs), DVec3::Y);
        let r_hips = fit_frame(
            &[hip_lr_rest, hip_up_rest, hip_lr_rest.cross(hip_up_rest)],
            &[hip_lr_obs, hip_up_orth, hip_fwd_obs],
        );
        world_rot[0] = r_hips;

        // 2. Thorax frame interpolated smoothly across Spine -> Spine1 -> Spine2
        let sh_lr_obs = unit_dvec3(pts[16] - pts[17], hip_lr_obs);
        let th_up_obs = unit_dvec3(pts[12] - pts[3], hip_up_orth);
        let th_fwd_obs = unit_dvec3(sh_lr_obs.cross(th_up_obs), DVec3::Z);
        let th_up_orth = unit_dvec3(th_fwd_obs.cross(sh_lr_obs), DVec3::Y);
        let r_thorax = fit_frame(
            &[DVec3::X, DVec3::Y, DVec3::Z],
            &[sh_lr_obs, th_up_orth, th_fwd_obs],
        );
        let q_hips = DQuat::from_mat3(&r_hips);
        let mut q_thorax = DQuat::from_mat3(&r_thorax);
        if q_hips.dot(q_thorax) < 0.0 {
            q_thorax = -q_thorax;
        }
        world_rot[3] = DMat3::from_quat(q_hips.slerp(q_thorax, 0.35));
        world_rot[6] = DMat3::from_quat(q_hips.slerp(q_thorax, 0.70));
        world_rot[9] = r_thorax;

        // 3. Neck & Head
        match head_target {
            Some(HeadTarget::Basis(hl, hu, hf)) => {
                let r_head_raw = fit_frame(&[DVec3::X, DVec3::Y, DVec3::Z], &[hl, hu, hf]);
                let (r_neck, r_head) = clamp_head_and_split_neck(r_thorax, r_head_raw);
                world_rot[12] = r_neck;
                world_rot[15] = r_head;
            }
            Some(HeadTarget::Keypoints2d { kpts17, face68 }) => {
                let (r_neck, r_head) = solve_head_from_2d(kpts17, face68, r_thorax);
                world_rot[12] = r_neck;
                world_rot[15] = r_head;
            }
            None => {
                let neck_r = align_dmat3(
                    r_thorax * (rig.rest[15] - rig.rest[12]).as_dvec3(),
                    pts[15] - pts[12],
                ) * r_thorax;
                world_rot[12] = neck_r;
                world_rot[15] = neck_r;
            }
        }

        // 4. Collars + Limbs
        for &(collar, arm) in &[(13usize, 16usize), (14usize, 17usize)] {
            let rest_c = (rig.rest[arm] - rig.rest[collar]).as_dvec3();
            let obs_c = pts[arm] - pts[collar];
            let swing = align_dmat3(r_thorax * rest_c, obs_c);
            world_rot[collar] = swing * r_thorax;
        }

        for &(parent_frame_idx, upper, mid, end) in &[
            (0usize, 1usize, 4usize, 7usize),
            (0usize, 2usize, 5usize, 8usize),
            (13usize, 16usize, 18usize, 20usize),
            (14usize, 17usize, 19usize, 21usize),
        ] {
            let p_rot = world_rot[parent_frame_idx];
            let r_upper_dir = p_rot * (rig.rest[mid] - rig.rest[upper]).as_dvec3();
            let u_rot = align_dmat3(r_upper_dir, pts[mid] - pts[upper]) * p_rot;
            let r_lower_dir = u_rot * (rig.rest[end] - rig.rest[mid]).as_dvec3();
            let m_rot = align_dmat3(r_lower_dir, pts[end] - pts[mid]) * u_rot;
            world_rot[upper] = u_rot;
            world_rot[mid] = m_rot;
            world_rot[end] = m_rot;
        }

        // Feet orientation from ankle->toe
        for &(ankle, toe) in &[(7usize, 10usize), (8usize, 11usize)] {
            let rest_f = world_rot[ankle] * (rig.rest[toe] - rig.rest[ankle]).as_dvec3();
            let obs_f = pts[toe] - pts[ankle];
            if obs_f.length() > 0.02 {
                world_rot[ankle] = align_dmat3(rest_f, obs_f) * world_rot[ankle];
                world_rot[toe] = world_rot[ankle];
            }
        }

        // Inherit rest-relative frames onto fingers by default (overridden when hand model active)
        for j in 22..BONE_COUNT {
            world_rot[j] = world_rot[rig.parents[j] as usize];
        }

        let mut frame = PoseFrame::neutral(rig, ctx.frame_index, ctx.timestamp, root_pos);
        frame.confidence = confidence;
        let world_f32: [Mat3; BONE_COUNT] = std::array::from_fn(|j| world_rot[j].as_mat3());
        frame.set_from_world_rotations(rig, &world_f32);

        if ctx.body_ik {
            let obs_f32: [Vec3; BODY_BONE_COUNT] = std::array::from_fn(|i| pts[i].as_vec3());
            // Translate observed points into FK pelvis root space for constrain_hinges
            let offset = frame.world_positions[0] - obs_f32[0];
            let aligned_obs: [Vec3; BODY_BONE_COUNT] = std::array::from_fn(|i| obs_f32[i] + offset);
            self.hinges.constrain_hinges_impl(
                rig,
                Some(&aligned_obs),
                &mut frame,
                false,
                matches!(head_target, Some(HeadTarget::Keypoints2d { .. })),
            );
        }

        frame
    }
}

/// Internal head orientation target passed to `solve_from_joints_22`.
enum HeadTarget<'a> {
    Basis(DVec3, DVec3, DVec3),
    Keypoints2d {
        kpts17: &'a [Point; 17],
        face68: Option<&'a [Point; 68]>,
    },
}

/// Updates an adaptive projected-width reference (meters) used for depth reconstruction.
///
/// Grows immediately to track a new maximum and decays slowly otherwise, so it converges on
/// the subject's true frontal span instead of the rig's generic rest width.
fn adapt_width_ref(slot: &mut Option<f64>, observed: f64, floor: f64) -> f64 {
    let ref_val = slot.get_or_insert_with(|| observed.max(floor));
    if observed > *ref_val {
        *ref_val = observed;
    } else {
        *ref_val = (*ref_val * 0.998).max(observed.max(floor));
    }
    *ref_val
}

fn usable_foot_landmark(point: &Point) -> bool {
    point.confidence.is_finite() && point.confidence > 0.25 && point.vec3().is_finite()
}

/// Estimates missing depth along a rigid 3D bone given 2D projection and facing direction `fwd_xz`.
fn solve_depth_child_dir(
    parent_3d: DVec3,
    raw_child: DVec3,
    seg_len: f64,
    fwd_xz: DVec3,
    fwd_bias: f64,
) -> DVec3 {
    let dx = raw_child.x - parent_3d.x;
    let dy = raw_child.y - parent_3d.y;
    let rem_sq = (seg_len * seg_len - dx * dx - dy * dy).max(0.0);
    if raw_child.z.abs() > 1e-3 {
        DVec3::new(raw_child.x, raw_child.y, raw_child.z)
    } else {
        let step = rem_sq.sqrt() * fwd_bias.clamp(-1.0, 1.0);
        DVec3::new(
            raw_child.x + fwd_xz.x * step * 0.35,
            raw_child.y,
            parent_3d.z + fwd_xz.z * step,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pose_retargeter_coco_and_mediapipe_produce_valid_rig() {
        let rig = MixamoRig::default();
        let mut retargeter = PoseRetargeter::new();

        // Construct T-pose COCO-17 keypoints in 640x480 image
        let mut coco = [Point::new(320.0, 100.0, 0.0, 0.95); 17];
        coco[0] = Point::new(320.0, 70.0, 0.0, 0.95);
        coco[3] = Point::new(335.0, 70.0, 0.0, 0.95);
        coco[4] = Point::new(305.0, 70.0, 0.0, 0.95);
        coco[5] = Point::new(355.0, 120.0, 0.0, 0.95); // L shoulder (+X = right on screen)
        coco[6] = Point::new(285.0, 120.0, 0.0, 0.95); // R shoulder
        coco[7] = Point::new(410.0, 120.0, 0.0, 0.95);
        coco[8] = Point::new(230.0, 120.0, 0.0, 0.95);
        coco[9] = Point::new(460.0, 120.0, 0.0, 0.95);
        coco[10] = Point::new(180.0, 120.0, 0.0, 0.95);
        coco[11] = Point::new(340.0, 220.0, 0.0, 0.95);
        coco[12] = Point::new(300.0, 220.0, 0.0, 0.95);
        coco[13] = Point::new(340.0, 310.0, 0.0, 0.95);
        coco[14] = Point::new(300.0, 310.0, 0.0, 0.95);
        coco[15] = Point::new(340.0, 400.0, 0.0, 0.95);
        coco[16] = Point::new(300.0, 400.0, 0.0, 0.95);

        let ctx = SolveContext {
            img_size: [640.0, 480.0],
            frame_index: 0,
            timestamp: 0.0,
            body_ik: true,
        };
        let pose = retargeter.retarget_coco_2d(&coco, None, None, &rig, ctx);
        for j in 0..BONE_COUNT {
            assert!((pose.world_rotations[j].determinant() - 1.0).abs() < 1e-4);
            assert!(pose.world_positions[j].is_finite());
        }
        // Left hand should extend to +X side of pelvis
        assert!(pose.world_positions[20].x > pose.world_positions[21].x);

        for (bad, good, fallback, driven) in [(0, 3, 7, 8), (3, 0, 8, 7)] {
            for unusable in [
                Point::new(600.0, 430.0, 0.0, 0.01),
                Point::new(f32::NAN, 430.0, 0.0, 0.95),
            ] {
                let mut feet = [Point::zero(); 6];
                feet[bad] = unusable;
                feet[good] = Point::new(450.0, 430.0, 0.0, 0.95);
                let solved =
                    PoseRetargeter::new().retarget_coco_2d(&coco, Some(&feet), None, &rig, ctx);
                assert!(solved.world_rotations[fallback]
                    .abs_diff_eq(pose.world_rotations[fallback], 1e-6));
                assert!(
                    !solved.world_rotations[driven].abs_diff_eq(pose.world_rotations[driven], 0.05)
                );
            }
        }
    }

    #[test]
    fn lifted_hinges_keep_joint_angles_when_projected_limbs_are_short() {
        let rig = MixamoRig::default();
        for (upper, middle, end, down, bent) in [
            (1, 4, 7, Vec3::NEG_Y, Vec3::NEG_Z),
            (16, 18, 20, Vec3::X, Vec3::NEG_Y),
        ] {
            for (lower_direction, flexion_range) in [(down, 0.0..6.0), (bent, 89.0..91.0)] {
                let mut frame = PoseFrame::neutral(&rig, 0, 0.0, rig.rest[0]);
                let mut observed: [Vec3; BODY_BONE_COUNT] =
                    std::array::from_fn(|j| frame.world_positions[j]);
                // Both segments are much shorter than the output rig, but their directions
                // still distinguish an extended limb from a joint visibly bent by 90°.
                observed[middle] = observed[upper] + 0.11 * down;
                observed[end] = observed[middle] + 0.10 * lower_direction;
                HingeSolver::default().constrain_hinges_impl(
                    &rig,
                    Some(&observed),
                    &mut frame,
                    false,
                    true,
                );
                let u = frame.world_positions[middle] - frame.world_positions[upper];
                let v = frame.world_positions[end] - frame.world_positions[middle];
                let flexion = u.angle_between(v).to_degrees();
                assert!(
                    flexion_range.contains(&flexion),
                    "bone {middle}: {flexion}°"
                );
            }
        }
    }

    #[test]
    fn test_hinge_solver_prevents_backward_knee_and_preserves_foot_orientation() {
        let rig = MixamoRig::default();
        let mut solver = HingeSolver::default();
        let mut frame = PoseFrame::neutral(&rig, 0, 0.0, Vec3::new(0.0, 0.94, 0.0));

        // Simulate a 2D-lifted observation where the left knee (4) is erroneously pushed -Z (backward)
        let mut obs: [Vec3; BODY_BONE_COUNT] = std::array::from_fn(|i| frame.world_positions[i]);
        obs[4].z -= 0.25;
        obs[4].y += 0.05;
        obs[7].y += 0.12;

        let pre_foot_local = frame.local_rotations[7];
        solver.constrain_hinges(&rig, Some(&obs), &mut frame, false);

        // Knee must bend forward (+Z in pelvis space), never backward (-Z)
        let knee_pos = frame.world_positions[4];
        let hip_pos = frame.world_positions[1];
        let ankle_pos = frame.world_positions[7];
        let mid_line = (hip_pos + ankle_pos) * 0.5;
        assert!(
            knee_pos.z >= mid_line.z - 1e-3,
            "knee bent backward: knee={:?}, mid_line={:?}",
            knee_pos,
            mid_line
        );

        // Knee flexion angle must be >= 2 degrees (never hyperextended/straight singularity)
        let thigh = (knee_pos - hip_pos).normalize();
        let shin = (ankle_pos - knee_pos).normalize();
        let flex_deg = thigh.dot(shin).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            (1.9..=150.1).contains(&flex_deg),
            "knee flexion out of [2, 150] deg: {flex_deg}"
        );

        // Foot local rotation relative to shin should be preserved by delta_mid propagation
        let dot_err = (frame.local_rotations[7].x_axis - pre_foot_local.x_axis).length()
            + (frame.local_rotations[7].y_axis - pre_foot_local.y_axis).length();
        assert!(dot_err < 1e-4, "ankle counter-rotated: err={dot_err}");
    }

    #[test]
    fn test_profile_coco_stays_upright_and_mediapipe_overhead_resists_backbend() {
        let rig = MixamoRig::default();
        let mut retargeter = PoseRetargeter::new();

        // Side profile COCO-17 facing left with overlapping X shoulders/hips and Y noise
        let mut coco = [Point::new(320.0, 100.0, 0.0, 0.95); 17];
        coco[0] = Point::new(295.0, 72.0, 0.0, 0.95); // nose left of ears -> facing left
        coco[3] = Point::new(322.0, 72.0, 0.0, 0.95);
        coco[4] = Point::new(320.0, 72.0, 0.0, 0.95);
        coco[5] = Point::new(321.0, 120.0, 0.0, 0.95); // L shoulder
        coco[6] = Point::new(319.0, 128.0, 0.0, 0.95); // R shoulder (8px Y noise)
        coco[7] = Point::new(318.0, 185.0, 0.0, 0.95);
        coco[8] = Point::new(316.0, 185.0, 0.0, 0.95);
        coco[9] = Point::new(305.0, 230.0, 0.0, 0.95);
        coco[10] = Point::new(305.0, 230.0, 0.0, 0.95);
        coco[11] = Point::new(321.0, 225.0, 0.0, 0.95);
        coco[12] = Point::new(319.0, 231.0, 0.0, 0.95);
        coco[13] = Point::new(320.0, 315.0, 0.0, 0.95);
        coco[14] = Point::new(318.0, 315.0, 0.0, 0.95);
        coco[15] = Point::new(320.0, 405.0, 0.0, 0.95);
        coco[16] = Point::new(318.0, 405.0, 0.0, 0.95);

        let pose = retargeter.retarget_coco_2d(
            &coco,
            None,
            None,
            &rig,
            SolveContext {
                img_size: [640.0, 480.0],
                frame_index: 0,
                timestamp: 0.0,
                body_ik: true,
            },
        );
        // Thorax (Spine2 = 9) must stay upright rather than snapping backward/upside-down
        assert!(
            pose.world_rotations[9].y_axis.y > 0.75,
            "profile thorax tilted: {:?}",
            pose.world_rotations[9].y_axis
        );

        // MediaPipe 33 with arms overhead and noisy backward +Z (in MP coords, becomes -Z in Y-up)
        let mut mp = [Point::new(0.0, 0.0, 0.0, 0.95); 33];
        mp[23] = Point::new(0.1, 0.0, 0.0, 0.95);
        mp[24] = Point::new(-0.1, 0.0, 0.0, 0.95);
        mp[11] = Point::new(0.18, -0.5, 0.35, 0.95); // severe backward monocular Z noise
        mp[12] = Point::new(-0.18, -0.5, 0.35, 0.95);
        mp[13] = Point::new(0.22, -0.8, 0.2, 0.95);
        mp[14] = Point::new(-0.22, -0.8, 0.2, 0.95);
        mp[15] = Point::new(0.15, -1.05, 0.1, 0.95);
        mp[16] = Point::new(-0.15, -1.05, 0.1, 0.95);
        mp[25] = Point::new(0.1, 0.42, 0.0, 0.95);
        mp[26] = Point::new(-0.1, 0.42, 0.0, 0.95);
        mp[27] = Point::new(0.1, 0.84, 0.0, 0.95);
        mp[28] = Point::new(-0.1, 0.84, 0.0, 0.95);
        mp[31] = Point::new(0.1, 0.90, -0.1, 0.95);
        mp[32] = Point::new(-0.1, 0.90, -0.1, 0.95);

        let mut mp_ret = PoseRetargeter::new();
        let mp_pose = mp_ret.retarget_mediapipe_33(
            &mp,
            None,
            &rig,
            SolveContext {
                img_size: [640.0, 480.0],
                frame_index: 0,
                timestamp: 0.0,
                body_ik: true,
            },
        );
        assert!(
            mp_pose.world_rotations[9].y_axis.y > 0.80,
            "MP overhead backbend too large: {:?}",
            mp_pose.world_rotations[9].y_axis
        );
        assert!(
            mp_pose.root_pos.y > 0.80,
            "MP pelvis crouched too low: {}",
            mp_pose.root_pos.y
        );
    }

    #[test]
    fn test_profile_turn_consistency_and_upright_pelvis_height() {
        let rig = MixamoRig::default();
        let mut retargeter = PoseRetargeter::new();

        // Right-facing profile (+X) while head turns slightly toward camera (nose left of ear mid),
        // with WholeBody feet6 pointing +X (toes > heels) and shorter COCO leg pixel ratio.
        let mut coco = [Point::new(300.0, 300.0, 0.0, 0.85); 17];
        coco[0] = Point::new(310.0, 260.0, 0.0, 0.90);
        coco[3] = Point::new(330.0, 256.0, 0.0, 0.65);
        coco[4] = Point::new(295.0, 250.0, 0.0, 0.90);
        coco[5] = Point::new(308.0, 307.0, 0.0, 0.70);
        coco[6] = Point::new(274.0, 302.0, 0.0, 0.82);
        coco[7] = Point::new(312.0, 382.0, 0.0, 0.70);
        coco[8] = Point::new(264.0, 382.0, 0.0, 0.76);
        coco[9] = Point::new(338.0, 443.0, 0.0, 0.76);
        coco[10] = Point::new(269.0, 450.0, 0.0, 0.80);
        coco[11] = Point::new(311.0, 442.0, 0.0, 0.70);
        coco[12] = Point::new(284.0, 443.0, 0.0, 0.72);
        coco[13] = Point::new(295.0, 545.0, 0.0, 0.75);
        coco[14] = Point::new(285.0, 545.0, 0.0, 0.75);
        coco[15] = Point::new(285.0, 648.0, 0.0, 0.75);
        coco[16] = Point::new(278.0, 650.0, 0.0, 0.75);

        let feet6 = [
            Point::new(320.0, 665.0, 0.0, 0.70), // L big toe (+X)
            Point::new(315.0, 666.0, 0.0, 0.70),
            Point::new(268.0, 652.0, 0.0, 0.75), // L heel
            Point::new(316.0, 670.0, 0.0, 0.75), // R big toe (+X)
            Point::new(310.0, 671.0, 0.0, 0.75),
            Point::new(266.0, 654.0, 0.0, 0.75), // R heel
        ];

        let p0 = retargeter.retarget_coco_2d(
            &coco,
            Some(&feet6),
            None,
            &rig,
            SolveContext {
                img_size: [478.0, 850.0],
                frame_index: 0,
                timestamp: 0.0,
                body_ik: true,
            },
        );
        assert!(
            p0.root_pos.y > 0.88,
            "standing COCO pelvis too low: {}",
            p0.root_pos.y
        );
        assert!(
            p0.world_rotations[0].z_axis.x > 0.5,
            "expected right-facing (+X) pelvis fwd, got {:?}",
            p0.world_rotations[0].z_axis
        );

        // Next frames turn smoothly across the profile zero-crossing (sh_l < sh_r, hip_l < hip_r)
        // -> must NOT snap > 25 deg across the crossing
        coco[5].x = 294.0;
        coco[6].x = 288.0;
        coco[11].x = 293.0;
        coco[12].x = 289.0;
        let p_mid = retargeter.retarget_coco_2d(
            &coco,
            Some(&feet6),
            None,
            &rig,
            SolveContext {
                img_size: [478.0, 850.0],
                frame_index: 1,
                timestamp: 1.0 / 60.0,
                body_ik: true,
            },
        );
        coco[5].x = 288.0;
        coco[6].x = 294.0;
        coco[11].x = 289.0;
        coco[12].x = 293.0;
        let p1 = retargeter.retarget_coco_2d(
            &coco,
            Some(&feet6),
            None,
            &rig,
            SolveContext {
                img_size: [478.0, 850.0],
                frame_index: 2,
                timestamp: 2.0 / 60.0,
                body_ik: true,
            },
        );
        let cos_a = p_mid.world_rotations[0]
            .z_axis
            .dot(p1.world_rotations[0].z_axis)
            .clamp(-1.0, 1.0);
        let step_deg = cos_a.acos().to_degrees();
        assert!(
            step_deg < 25.0,
            "pelvis snapped across profile crossing: {step_deg} deg"
        );
    }
}
