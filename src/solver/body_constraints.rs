//! Reference hinge constraints (`ref/mocap/mixamo_rig.py::constrain_hinges`)
//! and 3D/2D-lifted Mixamo 52-bone pose solver (`PoseRetargeter`).

use glam::{DMat3, DQuat, DVec3, Mat3, Vec3};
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
        let mut rotations: [DMat3; BONE_COUNT] = std::array::from_fn(|j| frame.world_rotations[j].as_dmat3());

        for &(upper, middle, end, axis_f) in &HINGES {
            if preserve_arms && (upper == 16 || upper == 17) {
                continue;
            }
            let u0 = unit_dvec3((rig.rest[middle] - rig.rest[upper]).as_dvec3(), DVec3::NEG_Y);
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
            if candidate.dot(hint) < 0.0 && observed_height < high {
                weight = 0.0;
            }
            if upper < 3 && (-hint.cross(direction)).dot(pole_prior) < 0.0 {
                hint = unit_dvec3(pole_prior.cross(direction), hint);
            }

            let mut normal = perpendicular_dvec3((1.0 - weight) * hint + weight * candidate, u_obs, hint);

            if let Some(ref prev) = prev_opt {
                let theta = normal.dot(transported).clamp(-1.0, 1.0).acos();
                let axis_step = u_obs.dot(prev.axis).clamp(-1.0, 1.0).acos();
                if theta > 25.0_f64.to_radians()
                    && axis_step < 30.0_f64.to_radians()
                    && observed_height < high
                {
                    let perp = unit_dvec3(normal - transported * normal.dot(transported), normal);
                    normal = unit_dvec3(transported + perp * 25.0_f64.to_radians().tan(), normal);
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
            let distance = delta.length().clamp(min_reach, max_reach);

            let mut normal = perpendicular_dvec3(normal, direction, hint);
            if upper < 3 && (-normal.cross(direction)).dot(pole_prior) < 0.0 {
                normal = unit_dvec3(pole_prior.cross(direction), normal);
            }

            let cosine = ((a * a + distance * distance - b * b) / (2.0 * a * distance)).clamp(-1.0, 1.0);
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
}

impl PoseRetargeter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.hinges.reset();
        self.origin = None;
        self.prev_joints = None;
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
        let shoulder_mid = (pts33[11] + pts33[12]) * 0.5;
        let torso_h = (shoulder_mid - hip_mid).length().max(0.2);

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
            let cam_y = -(scr_hip.y - img_h as f64 * 0.5) / focal * depth;
            let min_foot_y = (pts33[29].y.min(pts33[30].y).min(pts33[31].y).min(pts33[32].y)) - hip_mid.y;
            let placed = DVec3::new(cam_x, cam_y, -depth);
            let origin = *self.origin.get_or_insert(DVec3::new(
                placed.x,
                placed.y + min_foot_y,
                placed.z,
            ));
            let rel = placed - origin;
            Vec3::new(rel.x as f32, rel.y.max(0.1) as f32, rel.z as f32)
        } else {
            let min_foot = pts33[31].y.min(pts33[32].y);
            Vec3::new(
                hip_mid.x as f32,
                (hip_mid.y - min_foot).max(0.2) as f32,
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
        let conf = world_33[11..29]
            .iter()
            .map(|p| p.confidence)
            .sum::<f32>()
            / 18.0;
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
        let rig_torso = (rig.rest[12] - rig.rest[0]).length().max(0.35);
        let px_torso = (mid_hip_2d - mid_sh_2d).length().max(12.0);
        let meters_per_px = rig_torso / px_torso;

        // Placement depth via weak perspective (focal_factor = 1.2)
        let focal = img_w.max(img_h).max(64.0) * 1.2;
        let depth = (focal * meters_per_px).clamp(0.6, 15.0) as f64;
        let cam_x = ((mid_hip_2d.x - img_w * 0.5) * meters_per_px) as f64;
        let pelvis_above_ankle = [kpts17[15], kpts17[16]]
            .iter()
            .filter(|p| p.confidence > 0.2)
            .map(|p| p.y)
            .reduce(f32::max)
            .map(|min_ankle_y| ((min_ankle_y - mid_hip_2d.y).max(20.0) * meters_per_px) as f64)
            .unwrap_or_else(|| (rig.rest[0].y - 0.08).max(0.5) as f64);
        let placed = DVec3::new(cam_x, pelvis_above_ankle + 0.08, -depth);
        let origin = *self
            .origin
            .get_or_insert(DVec3::new(placed.x, 0.0, placed.z));
        let root_pos = Vec3::new(
            (placed.x - origin.x) as f32,
            pelvis_above_ankle as f32 + 0.08,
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
        joints[1] = lift(&kpts17[11]);
        joints[2] = lift(&kpts17[12]);
        let hip_span_v = joints[1] - joints[2];
        let hips_fwd_xz = unit_dvec3(
            DVec3::new(-hip_span_v.z, 0.0, hip_span_v.x),
            DVec3::Z,
        );
        let hip_facing_z = hips_fwd_xz.z;
        joints[4] = solve_depth_child(joints[1], lift(&kpts17[13]), (rig.rest[4] - rig.rest[1]).length() as f64, 0.35 * hip_facing_z);
        joints[5] = solve_depth_child(joints[2], lift(&kpts17[14]), (rig.rest[5] - rig.rest[2]).length() as f64, 0.35 * hip_facing_z);
        joints[7] = solve_depth_child(joints[4], lift(&kpts17[15]), (rig.rest[7] - rig.rest[4]).length() as f64, -0.15 * hip_facing_z);
        joints[8] = solve_depth_child(joints[5], lift(&kpts17[16]), (rig.rest[8] - rig.rest[5]).length() as f64, -0.15 * hip_facing_z);
        if let Some(f6) = feet6 {
            let l_toe = lift(&f6[0]);
            let r_toe = lift(&f6[3]);
            joints[10] = DVec3::new(
                l_toe.x,
                l_toe.y.min(joints[7].y - 0.03),
                joints[7].z + hips_fwd_xz.z * 0.13,
            );
            joints[11] = DVec3::new(
                r_toe.x,
                r_toe.y.min(joints[8].y - 0.03),
                joints[8].z + hips_fwd_xz.z * 0.13,
            );
        } else {
            joints[10] = joints[7] + DVec3::new(hips_fwd_xz.x * 0.13, -0.07, hips_fwd_xz.z * 0.13);
            joints[11] = joints[8] + DVec3::new(hips_fwd_xz.x * 0.13, -0.07, hips_fwd_xz.z * 0.13);
        }

        let sh_l = lift(&kpts17[5]);
        let sh_r = lift(&kpts17[6]);
        let sh_mid = (sh_l + sh_r) * 0.5;
        joints[3] = joints[0].lerp(sh_mid, 0.28);
        joints[6] = joints[0].lerp(sh_mid, 0.62);
        joints[9] = joints[0].lerp(sh_mid, 0.92);
        joints[12] = sh_mid + DVec3::new(0.0, 0.07, 0.0);
        let nose = lift(&kpts17[0]);
        joints[15] = DVec3::new(nose.x, nose.y + 0.02, joints[12].z + 0.03);
        joints[13] = sh_mid.lerp(sh_l, 0.35);
        joints[14] = sh_mid.lerp(sh_r, 0.35);
        joints[16] = sh_l;
        joints[17] = sh_r;
        let sh_facing_z = unit_dvec3(DVec3::new(-(sh_l - sh_r).z, 0.0, (sh_l - sh_r).x), hips_fwd_xz).z;
        joints[18] = solve_depth_child(joints[16], lift(&kpts17[7]), (rig.rest[18] - rig.rest[16]).length() as f64, -0.2 * sh_facing_z);
        joints[19] = solve_depth_child(joints[17], lift(&kpts17[8]), (rig.rest[19] - rig.rest[17]).length() as f64, -0.2 * sh_facing_z);
        joints[20] = solve_depth_child(joints[18], lift(&kpts17[9]), (rig.rest[20] - rig.rest[18]).length() as f64, 0.35 * sh_facing_z);
        joints[21] = solve_depth_child(joints[19], lift(&kpts17[10]), (rig.rest[21] - rig.rest[19]).length() as f64, 0.35 * sh_facing_z);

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
            self.hinges.constrain_hinges(rig, Some(&aligned_obs), &mut frame, false);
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

/// Estimates missing z-depth along a rigid 3D bone given 2D projection and anatomical bias `z_sign`.
fn solve_depth_child(parent_3d: DVec3, raw_child: DVec3, seg_len: f64, z_bias: f64) -> DVec3 {
    let dx = raw_child.x - parent_3d.x;
    let dy = raw_child.y - parent_3d.y;
    let rem_sq = (seg_len * seg_len - dx * dx - dy * dy).max(0.0);
    let dz = if raw_child.z.abs() > 1e-3 {
        raw_child.z - parent_3d.z
    } else {
        z_bias.clamp(-1.0, 1.0) * rem_sq.sqrt() * 0.35
    };
    DVec3::new(raw_child.x, raw_child.y, parent_3d.z + dz)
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
        for j in 0..BONE_COUNT {
            assert!((pose.world_rotations[j].determinant() - 1.0).abs() < 1e-4);
            assert!(pose.world_positions[j].is_finite());
        }
        // Left hand should extend to +X side of pelvis
        assert!(pose.world_positions[20].x > pose.world_positions[21].x);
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
}
