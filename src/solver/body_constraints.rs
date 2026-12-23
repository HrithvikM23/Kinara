//! Reference hinge constraints (`ref/mocap/mixamo_rig.py::constrain_hinges`)
//! and 3D/2D-lifted Mixamo 52-bone pose solver (`PoseRetargeter`).

use glam::{DMat3, DQuat, DVec3, Mat3, Vec3, Vec3Swizzles};
use std::collections::HashMap;

use crate::skeleton::{
    align_dmat3, bone, fit_frame, perpendicular_dvec3, unit_dvec3, MixamoRig, Point, PoseFrame,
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
            if preserve_arms && (upper == bone::L_ARM || upper == bone::R_ARM) {
                continue;
            }
            let is_leg = upper == bone::L_THIGH || upper == bone::R_THIGH;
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
            let pole_prior = if is_leg {
                unit_dvec3(rotations[bone::ROOT] * DVec3::Z, DVec3::Z)
            } else {
                let lat_x = if upper == bone::L_ARM { 0.35 } else { -0.35 };
                unit_dvec3(
                    rotations[bone::SPINE5] * DVec3::new(lat_x, 0.0, -1.0).normalize(),
                    DVec3::NEG_Z,
                )
            };
            if is_leg && (-candidate.cross(direction)).dot(pole_prior) < 0.0 {
                weight = 0.0;
            }
            let straight_t =
                ((observed_height - high) / ((a + b) * 0.07).max(1e-6)).clamp(0.0, 1.0);
            let align_t = ((candidate.dot(hint) + 0.25) / 0.35).clamp(0.0, 1.0);
            let damp = straight_t.min(align_t);
            weight *= damp * damp * (3.0 - 2.0 * damp);
            if is_leg && (-hint.cross(direction)).dot(pole_prior) < 0.0 {
                hint = unit_dvec3(pole_prior.cross(direction), hint);
            }

            let mut normal =
                perpendicular_dvec3((1.0 - weight) * hint + weight * candidate, u_obs, hint);

            // Reference leg_poles & arm_poles (ref/mocap/mixamo_rig.py:225-238):
            // - Knees (thighs): project anatomical pelvis left-right hinge axis (+X) so knees never bend sideways.
            // - Elbows (arms): transport proximal collar/thorax hinge axis along shoulder-to-wrist swing,
            //   blending smoothly with observed plane when confident and consistent with thorax posterior prior.
            if is_leg {
                let leg_pole = unit_dvec3(rotations[bone::ROOT] * DVec3::X, DVec3::X);
                let obs_w = 0.35 + 0.50 * weight;
                let blended = unit_dvec3(obs_w * normal + (1.0 - obs_w) * leg_pole, leg_pole);
                normal = perpendicular_dvec3(blended, direction, hint);
                let pelvis_fwd = unit_dvec3(rotations[bone::ROOT] * DVec3::Z, DVec3::Z);
                if (-normal.cross(direction)).dot(pelvis_fwd) < 0.0 {
                    normal = unit_dvec3(pelvis_fwd.cross(direction), leg_pole);
                }
            } else {
                let collar = if upper == bone::L_ARM {
                    bone::L_SHOULDER
                } else {
                    bone::R_SHOULDER
                };
                let arm_pole = unit_dvec3(rotations[collar] * normal0, normal0);
                let rest_arm_dir = unit_dvec3(rotations[collar] * u0, u0);
                let transported_arm = align_dmat3(rest_arm_dir, direction) * arm_pole;
                let blended = if prev_opt.is_some() {
                    unit_dvec3(0.55 * normal + 0.45 * transported_arm, transported_arm)
                } else {
                    unit_dvec3(0.35 * normal + 0.65 * transported_arm, transported_arm)
                };
                normal = perpendicular_dvec3(blended, direction, hint);
            }

            if let Some(ref prev) = prev_opt {
                let prev_ref = perpendicular_dvec3(transported, direction, normal);
                let theta = normal.dot(prev_ref).clamp(-1.0, 1.0).acos();
                let axis_step = u_obs.dot(prev.axis).clamp(-1.0, 1.0).acos();
                let max_step = if observed_height < high {
                    14.0_f64.to_radians()
                } else {
                    22.0_f64.to_radians()
                };
                if theta > max_step && axis_step < 35.0_f64.to_radians() {
                    let perp = unit_dvec3(normal - prev_ref * normal.dot(prev_ref), normal);
                    normal = perpendicular_dvec3(
                        prev_ref * max_step.cos() + perp * max_step.sin(),
                        direction,
                        prev_ref,
                    );
                }
            }

            // Clamp flexion angle: knees [2°, 150°], elbows [5°, 155°]
            let (min_flex, max_flex) = if is_leg {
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
            if is_leg && (-normal.cross(direction)).dot(pole_prior) < 0.0 {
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
            if end == bone::L_FOOT {
                rotations[bone::L_TOE] = delta_mid * rotations[bone::L_TOE];
            } else if end == bone::R_FOOT {
                rotations[bone::R_TOE] = delta_mid * rotations[bone::R_TOE];
            } else if end == bone::L_HAND {
                for rot in &mut rotations[bone::L_FINGERS..bone::R_FINGERS] {
                    *rot = delta_mid * *rot;
                }
            } else if end == bone::R_HAND {
                for rot in &mut rotations[bone::R_FINGERS..bone::FACE_START] {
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
    prev_pelvis_above_floor: Option<f64>,
    prev_mp_depth: Option<f64>,
    prev_root_xz: Option<(f64, f64)>,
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
        self.prev_pelvis_above_floor = None;
        self.prev_mp_depth = None;
        self.prev_root_xz = None;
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
        if self.prev_pelvis_above_floor.is_none() {
            self.prev_pelvis_above_floor = other.prev_pelvis_above_floor;
        }
        if self.prev_mp_depth.is_none() {
            self.prev_mp_depth = other.prev_mp_depth;
        }
        if self.prev_root_xz.is_none() {
            self.prev_root_xz = other.prev_root_xz;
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
        let mut pts33: [DVec3; 33] = std::array::from_fn(|i| to_yup(&world_33[i]));

        let in_frame_ok = |idx: usize, min_c: f32| -> bool {
            let w = &world_33[idx];
            if !(w.confidence.is_finite() && w.confidence >= min_c && w.vec3().is_finite()) {
                return false;
            }
            screen_33.is_none_or(|scr| {
                let s = &scr[idx];
                s.x.is_finite()
                    && s.y.is_finite()
                    && s.x >= -0.10 * img_w
                    && s.x <= 1.10 * img_w
                    && s.y >= -0.10 * img_h
                    && s.y <= 1.10 * img_h
            })
        };

        let rig_sh_mid = (rig.rest[bone::L_ARM] + rig.rest[bone::R_ARM]) * 0.5;
        let hip_rest_mid = (rig.rest[bone::L_THIGH] + rig.rest[bone::R_THIGH]) * 0.5;
        let rig_torso_rest = (rig_sh_mid - hip_rest_mid).length().max(0.35) as f64;
        let rig_sh_half = ((rig.rest[bone::L_ARM] - rig.rest[bone::R_ARM]).length() * 0.5).max(0.14) as f64;
        let rig_hip_half = ((rig.rest[bone::L_THIGH] - rig.rest[bone::R_THIGH]).length() * 0.5).max(0.07) as f64;

        let sh_l_ok = in_frame_ok(11, 0.25);
        let sh_r_ok = in_frame_ok(12, 0.25);
        let hip_l_ok = in_frame_ok(23, 0.25);
        let hip_r_ok = in_frame_ok(24, 0.25);

        // Reconstruct occluded shoulders or hips cleanly rather than twisting to hallucinated points.
        let prev_sh_lr = self.prev_sh_lr.unwrap_or(DVec3::X);
        if sh_l_ok && !sh_r_ok {
            pts33[12] = pts33[11] - prev_sh_lr * (2.0 * rig_sh_half);
        } else if sh_r_ok && !sh_l_ok {
            pts33[11] = pts33[12] + prev_sh_lr * (2.0 * rig_sh_half);
        } else if !sh_l_ok && !sh_r_ok && (hip_l_ok || hip_r_ok) {
            let h_mid = (pts33[23] + pts33[24]) * 0.5;
            pts33[11] = h_mid + DVec3::Y * rig_torso_rest + prev_sh_lr * rig_sh_half;
            pts33[12] = h_mid + DVec3::Y * rig_torso_rest - prev_sh_lr * rig_sh_half;
        }
        let mut shoulder_mid = (pts33[11] + pts33[12]) * 0.5;
        let sh_lr_now = unit_dvec3(pts33[11] - pts33[12], prev_sh_lr);
        self.prev_sh_lr = Some(sh_lr_now);

        let prev_hip_lr = self
            .prev_hip_lr
            .unwrap_or_else(|| unit_dvec3(DVec3::new(sh_lr_now.x, 0.0, sh_lr_now.z), DVec3::X));
        if hip_l_ok && !hip_r_ok {
            pts33[24] = pts33[23] - prev_hip_lr * (2.0 * rig_hip_half);
        } else if hip_r_ok && !hip_l_ok {
            pts33[23] = pts33[24] + prev_hip_lr * (2.0 * rig_hip_half);
        } else if !hip_l_ok && !hip_r_ok {
            let h_mid = shoulder_mid - DVec3::Y * rig_torso_rest;
            pts33[23] = h_mid + prev_hip_lr * rig_hip_half;
            pts33[24] = h_mid - prev_hip_lr * rig_hip_half;
        }
        let hip_mid = (pts33[23] + pts33[24]) * 0.5;
        let hip_lr_mp = unit_dvec3(pts33[23] - pts33[24], prev_hip_lr);
        self.prev_hip_lr = Some(hip_lr_mp);

        let torso_vec = shoulder_mid - hip_mid;
        let torso_h = torso_vec.length().max(0.2);

        // Regularize BlazePose monocular backward torso pitch bias across the entire upper body.
        let legs_vis = in_frame_ok(25, 0.28)
            && in_frame_ok(26, 0.28)
            && in_frame_ok(27, 0.28)
            && in_frame_ok(28, 0.28);
        let rig_leg_h = (hip_rest_mid.y - rig.rest[bone::L_FOOT].y).max(0.5) as f64;
        let legs_straight = legs_vis
            && ((pts33[23] - pts33[27]).length() > 0.72 * rig_leg_h
                || (pts33[24] - pts33[28]).length() > 0.72 * rig_leg_h);
        let hands_raised =
            pts33[15].y > shoulder_mid.y + 0.05 && pts33[16].y > shoulder_mid.y + 0.05;
        let hip_fwd_mp = unit_dvec3(hip_lr_mp.cross(DVec3::Y), DVec3::Z);
        let sag_z = torso_vec.dot(hip_fwd_mp);
        let max_back = if hands_raised {
            -0.10 * torso_h
        } else if legs_straight || !legs_vis {
            -0.14 * torso_h
        } else {
            -0.28 * torso_h
        };
        let max_fwd = if hands_raised {
            0.12 * torso_h
        } else if legs_straight || !legs_vis {
            0.14 * torso_h
        } else {
            0.50 * torso_h
        };
        let clamped_sag = sag_z.clamp(max_back, max_fwd);
        if (clamped_sag - sag_z).abs() > 1e-6 {
            let excess = clamped_sag - sag_z;
            let shift = hip_fwd_mp * excess;
            shoulder_mid += shift;
            for idx in [0usize, 7, 8, 11, 12, 13, 14, 15, 16] {
                pts33[idx] += shift;
            }
        }

        let mut joints = [DVec3::ZERO; BODY_BONE_COUNT];
        joints[bone::ROOT] = hip_mid.lerp(shoulder_mid, 0.49);
        joints[bone::L_THIGH] = pts33[23];
        joints[bone::R_THIGH] = pts33[24];
        joints[bone::L_LEG] = pts33[25];
        joints[bone::R_LEG] = pts33[26];
        joints[bone::L_FOOT] = pts33[27];
        joints[bone::R_FOOT] = pts33[28];
        joints[bone::L_TOE] = pts33[31];
        joints[bone::R_TOE] = pts33[32];

        // Replace or smoothly blend occluded/off-screen knees, ankles, and toes with stable standing legs.
        let thigh_len = (rig.rest[bone::L_LEG] - rig.rest[bone::L_THIGH]).length().max(0.25) as f64;
        let shin_len = (rig.rest[bone::L_FOOT] - rig.rest[bone::L_LEG]).length().max(0.25) as f64;
        for &(hip_mp, knee_mp, ankle_mp, toe_mp, j_hip, j_knee, j_ankle, j_toe) in &[
            (
                23usize,
                25usize,
                27usize,
                31usize,
                bone::L_THIGH,
                bone::L_LEG,
                bone::L_FOOT,
                bone::L_TOE,
            ),
            (
                24usize,
                26usize,
                28usize,
                32usize,
                bone::R_THIGH,
                bone::R_LEG,
                bone::R_FOOT,
                bone::R_TOE,
            ),
        ] {
            let _ = hip_mp;
            let stand_knee = joints[j_hip] - DVec3::Y * thigh_len + hip_fwd_mp * 0.02;
            let stand_ankle = stand_knee - DVec3::Y * shin_len - hip_fwd_mp * 0.02;
            let stand_toe = stand_ankle + hip_fwd_mp * 0.14 - DVec3::Y * 0.07;
            let knee_in = in_frame_ok(knee_mp, 0.18);
            let ankle_in = in_frame_ok(ankle_mp, 0.18);
            if !knee_in || !ankle_in {
                joints[j_knee] = stand_knee;
                joints[j_ankle] = stand_ankle;
                joints[j_toe] = stand_toe;
            } else {
                let min_leg_c = world_33[knee_mp]
                    .confidence
                    .min(world_33[ankle_mp].confidence);
                let leg_w = (((min_leg_c - 0.18) / 0.18) as f64).clamp(0.0, 1.0);
                if leg_w < 1.0 {
                    joints[j_knee] = stand_knee.lerp(joints[j_knee], leg_w);
                    joints[j_ankle] = stand_ankle.lerp(joints[j_ankle], leg_w);
                }
                if !in_frame_ok(toe_mp, 0.25) {
                    joints[j_toe] = joints[j_ankle] + hip_fwd_mp * 0.14 - DVec3::Y * 0.07;
                } else {
                    // Clamp BlazePose noisy backward/vertical toe landmarks so feet don't plunge into the floor.
                    let raw_foot = joints[j_toe] - joints[j_ankle];
                    let raw_horiz = DVec3::new(raw_foot.x, 0.0, raw_foot.z);
                    let horiz_len = raw_horiz.length();
                    if raw_foot.length() < 0.04
                        || horiz_len < 0.03
                        || raw_horiz.dot(hip_fwd_mp) <= 0.15 * horiz_len
                    {
                        joints[j_toe] = joints[j_ankle] + hip_fwd_mp * 0.14 - DVec3::Y * 0.07;
                    } else {
                        let clamped_horiz =
                            unit_dvec3(raw_horiz, hip_fwd_mp) * horiz_len.clamp(0.09, 0.18);
                        let min_dy = -0.82 * clamped_horiz.length();
                        let max_dy = 0.18 * clamped_horiz.length();
                        let clamped_dy = raw_foot.y.clamp(min_dy, max_dy);
                        joints[j_toe] = joints[j_ankle] + clamped_horiz + DVec3::Y * clamped_dy;
                    }
                }
            }
        }

        for (sp, t) in [
            (bone::SPINE1, 0.49),
            (bone::SPINE2, 0.62),
            (bone::SPINE3, 0.74),
            (bone::SPINE4, 0.86),
            (bone::SPINE5, 0.99),
        ] {
            joints[sp] = hip_mid.lerp(shoulder_mid, t);
        }
        joints[bone::NECK] = shoulder_mid + unit_dvec3(shoulder_mid - hip_mid, DVec3::Y) * (0.14 * torso_h);
        let ear_mid = (pts33[7] + pts33[8]) * 0.5;
        let ears_ok = in_frame_ok(7, 0.20) && in_frame_ok(8, 0.20);
        joints[bone::HEAD] = if ears_ok {
            ear_mid
        } else if in_frame_ok(0, 0.20) {
            pts33[0]
        } else {
            joints[bone::NECK] + DVec3::Y * 0.11
        };
        joints[bone::L_SHOULDER] = shoulder_mid.lerp(pts33[11], 0.35);
        joints[bone::R_SHOULDER] = shoulder_mid.lerp(pts33[12], 0.35);
        joints[bone::L_ARM] = pts33[11];
        joints[bone::R_ARM] = pts33[12];
        joints[bone::L_FOREARM] = pts33[13];
        joints[bone::R_FOREARM] = pts33[14];
        joints[bone::L_HAND] = pts33[15];
        joints[bone::R_HAND] = pts33[16];

        // Keep severely occluded arms (e.g. behind torso in side view) in a natural resting hang.
        let uarm_len = (rig.rest[bone::L_FOREARM] - rig.rest[bone::L_ARM]).length().max(0.2) as f64;
        let farm_len = (rig.rest[bone::L_HAND] - rig.rest[bone::L_FOREARM]).length().max(0.2) as f64;
        let torso_fwd = unit_dvec3(sh_lr_now.cross(shoulder_mid - hip_mid), hip_fwd_mp);
        for &(elb_mp, wri_mp, j_sh, j_elb, j_wri) in &[
            (13usize, 15usize, bone::L_ARM, bone::L_FOREARM, bone::L_HAND),
            (14usize, 16usize, bone::R_ARM, bone::R_FOREARM, bone::R_HAND),
        ] {
            if !in_frame_ok(elb_mp, 0.20) {
                joints[j_elb] = joints[j_sh] - DVec3::Y * uarm_len;
                joints[j_wri] = joints[j_elb] - DVec3::Y * farm_len + torso_fwd * 0.05;
            } else if !in_frame_ok(wri_mp, 0.20) {
                let u_dir = unit_dvec3(joints[j_elb] - joints[j_sh], DVec3::NEG_Y);
                joints[j_elb] = joints[j_sh] + u_dir * uarm_len;
                joints[j_wri] =
                    joints[j_elb] + unit_dvec3(u_dir + torso_fwd * 0.25, DVec3::NEG_Y) * farm_len;
            }
        }

        // Camera placement estimate: gate floor height on actually visible feet so close-up crops don't kneel.
        let visible_foot_y = [29usize, 30, 31, 32]
            .into_iter()
            .filter(|&k| in_frame_ok(k, 0.28))
            .map(|k| pts33[k].y)
            .reduce(f64::min)
            .or_else(|| {
                [27usize, 28]
                    .into_iter()
                    .filter(|&k| in_frame_ok(k, 0.28))
                    .map(|k| pts33[k].y - 0.07)
                    .reduce(f64::min)
            });
        let root_hip_dy = (rig.rest[bone::ROOT].y - hip_rest_mid.y) as f64;
        let pelvis_above_floor = if let Some(min_foot_y) = visible_foot_y {
            let h = (hip_mid.y - min_foot_y + root_hip_dy - rig.rest[bone::L_TOE].y as f64)
                .clamp(0.45, rig.rest[bone::ROOT].y as f64 + 0.12);
            self.prev_pelvis_above_floor = Some(h);
            h
        } else {
            self.prev_pelvis_above_floor
                .unwrap_or(rig.rest[bone::ROOT].y as f64)
        };

        let root_pos = if let Some(scr) = screen_33 {
            let scr_hip = if hip_l_ok && hip_r_ok {
                DVec3::new(
                    (scr[23].x as f64 + scr[24].x as f64) * 0.5,
                    (scr[23].y as f64 + scr[24].y as f64) * 0.5,
                    0.0,
                )
            } else {
                let scr_sh = DVec3::new(
                    (scr[11].x as f64 + scr[12].x as f64) * 0.5,
                    (scr[11].y as f64 + scr[12].y as f64) * 0.5,
                    0.0,
                );
                let est_torso_px = ((scr[11].x - scr[12].x) as f64)
                    .hypot((scr[11].y - scr[12].y) as f64)
                    .max(img_h as f64 * 0.18);
                scr_sh + DVec3::new(0.0, est_torso_px * 1.4, 0.0)
            };
            let scr_sh = DVec3::new(
                (scr[11].x as f64 + scr[12].x as f64) * 0.5,
                (scr[11].y as f64 + scr[12].y as f64) * 0.5,
                0.0,
            );
            let scr_torso_px = (scr_hip - scr_sh).length().max(24.0);
            let focal = (img_w.max(img_h).max(64.0) as f64) * 1.2;
            let raw_depth = (rig_torso_rest * focal / scr_torso_px).clamp(0.6, 15.0);
            let depth = if let Some(prev_d) = self.prev_mp_depth {
                let delta = (raw_depth - prev_d).clamp(-0.08, 0.08);
                prev_d + delta * 0.45
            } else {
                raw_depth
            };
            self.prev_mp_depth = Some(depth);
            let cam_x = (scr_hip.x - img_w as f64 * 0.5) / focal * depth;
            let placed = DVec3::new(cam_x, pelvis_above_floor, -depth);
            let origin = *self
                .origin
                .get_or_insert(DVec3::new(placed.x, 0.0, placed.z));
            let rx = placed.x - origin.x;
            let rz = placed.z - origin.z;
            self.prev_root_xz = Some((rx, rz));
            Vec3::new(rx as f32, pelvis_above_floor as f32, rz as f32)
        } else if let Some((rx, rz)) = self.prev_root_xz {
            Vec3::new(rx as f32, pelvis_above_floor as f32, rz as f32)
        } else {
            Vec3::new(
                hip_mid.x as f32,
                pelvis_above_floor as f32,
                hip_mid.z as f32,
            )
        };

        let head_look = (ears_ok && in_frame_ok(0, 0.20)).then(|| {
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
        let rig_sh_mid = (rig.rest[bone::L_ARM] + rig.rest[bone::R_ARM]) * 0.5;
        let hip_rest_mid = (rig.rest[bone::L_THIGH] + rig.rest[bone::R_THIGH]) * 0.5;
        // Nominal anatomical hip-to-shoulder vertical span for 2D weak-perspective pixel scaling.
        let rig_torso = (0.51 * rig.scale).max(0.35);
        let _ = rig_sh_mid;
        let px_torso = (mid_hip_2d - mid_sh_2d).length().max(12.0);
        let meters_per_px = rig_torso / px_torso;

        // Placement depth via weak perspective (focal_factor = 1.2)
        let focal = img_w.max(img_h).max(64.0) * 1.2;
        let depth = (focal * meters_per_px).clamp(0.6, 15.0) as f64;
        let cam_x = ((mid_hip_2d.x - img_w * 0.5) * meters_per_px) as f64;
        let rig_leg_h = (hip_rest_mid.y - rig.rest[bone::L_FOOT].y).max(0.5) as f64;
        let root_hip_dy = (rig.rest[bone::ROOT].y - hip_rest_mid.y) as f64;
        let foot_ground_off = rig.rest[bone::L_FOOT].y as f64 + root_hip_dy;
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
        let placed = DVec3::new(cam_x, pelvis_above_ankle + foot_ground_off, -depth);
        let origin = *self
            .origin
            .get_or_insert(DVec3::new(placed.x, 0.0, placed.z));
        let root_pos = Vec3::new(
            (placed.x - origin.x) as f32,
            (pelvis_above_ankle as f32 + foot_ground_off as f32)
                .clamp(0.45, rig.rest[bone::ROOT].y + 0.12),
            (placed.z - origin.z) as f32,
        );

        let lift = |pt: &Point| -> DVec3 {
            let dx = ((pt.x - mid_hip_2d.x) * meters_per_px) as f64;
            let dy = -((pt.y - mid_hip_2d.y) * meters_per_px) as f64;
            let dz = -(pt.z * meters_per_px) as f64;
            DVec3::new(dx, dy + pelvis_above_ankle + rig.rest[bone::L_FOOT].y as f64, dz)
        };

        let mut joints = [DVec3::ZERO; BODY_BONE_COUNT];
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
        let rest_hip_w = (rig.rest[bone::L_THIGH] - rig.rest[bone::R_THIGH]).length().max(0.14) as f64;
        let rest_sh_w = (rig.rest[bone::L_ARM] - rig.rest[bone::R_ARM]).length().max(0.28) as f64;
        let sh_dx_raw = sh_l_raw.x - sh_r_raw.x;
        let sh_dy_raw = sh_l_raw.y - sh_r_raw.y;
        let sh_span_obs = sh_dx_raw.hypot(sh_dy_raw);
        let hip_dx_raw = hip_l.x - hip_r.x;
        let hip_dy_raw = hip_l.y - hip_r.y;
        let hip_span_obs = hip_dx_raw.hypot(hip_dy_raw);
        let torso_px_ok = px_torso >= 24.0;
        let sh_reliable =
            torso_px_ok && kpts17[5].confidence >= 0.35 && kpts17[6].confidence >= 0.35;
        let hip_reliable =
            torso_px_ok && kpts17[11].confidence >= 0.35 && kpts17[12].confidence >= 0.35;
        let sh_ref = adapt_width_ref(
            &mut self.sh_width_ref,
            sh_span_obs,
            rest_sh_w,
            rest_sh_w * 0.55,
            rest_sh_w * 1.25,
            sh_reliable,
        );
        let hip_ref = adapt_width_ref(
            &mut self.hip_width_ref,
            hip_span_obs,
            rest_hip_w,
            rest_hip_w * 0.55,
            rest_hip_w * 1.30,
            hip_reliable,
        );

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
                if agree && avg_dx.abs() > 0.028 {
                    foot_facing = Some((if avg_dx < 0.0 { 1.0 } else { -1.0 }, avg_dx.abs()));
                }
            }
        }
        // 2. Head cue (nose vs ear midpoint, or visible ear / eyes in profile).
        let mut head_facing: Option<(f64, f64)> = None;
        if kpts17[0].confidence > 0.2 {
            let cue = if kpts17[3].confidence > 0.2 && kpts17[4].confidence > 0.2 {
                let ear_mid_x = 0.5 * (kpts17[3].x + kpts17[4].x);
                ((kpts17[0].x - ear_mid_x) * meters_per_px) as f64
            } else if kpts17[3].confidence > 0.30 || kpts17[4].confidence > 0.30 {
                let vis_ear_x = if kpts17[3].confidence >= kpts17[4].confidence {
                    kpts17[3].x
                } else {
                    kpts17[4].x
                };
                0.5 * ((kpts17[0].x - vis_ear_x) * meters_per_px) as f64
            } else if kpts17[1].confidence > 0.2 && kpts17[2].confidence > 0.2 {
                let eye_mid_x = 0.5 * (kpts17[1].x + kpts17[2].x);
                1.4 * ((kpts17[0].x - eye_mid_x) * meters_per_px) as f64
            } else {
                ((kpts17[0].x - mid_sh_2d.x) * meters_per_px) as f64
            };
            if cue.abs() > 0.020 {
                // Facing image-left (cue < 0) puts left shoulder toward camera (+Z -> sh_l.z - sh_r.z > 0)
                head_facing = Some((if cue < 0.0 { 1.0 } else { -1.0 }, cue.abs()));
            }
        }
        let frontal_frac = (sh_span_obs / sh_ref.max(1e-6)).clamp(0.0, 1.0);
        // Set turn direction early while still near-frontal so a small residual Z doesn't lock onto the wrong side.
        let flip_thresh = if frontal_frac >= 0.72 { 0.025 } else { 0.045 };
        let mut applied_foot = false;
        if let Some((wanted, mag)) = foot_facing {
            if sh_span_obs < sh_ref * 0.90 || mag > 0.06 {
                if wanted == profile_z_sign || mag > flip_thresh {
                    profile_z_sign = wanted;
                }
                applied_foot = true;
            }
        }
        if !applied_foot {
            if let Some((wanted, mag)) = head_facing {
                if wanted == profile_z_sign || mag > flip_thresh {
                    profile_z_sign = wanted;
                }
            }
        }

        let sh_dx = sh_dx_raw.clamp(-sh_ref, sh_ref);
        let sh_foreshorten = (1.0 - (sh_span_obs / sh_ref.max(1e-6))).clamp(0.0, 1.0);
        let sh_dy = (sh_dy_raw * (1.0 - 0.85 * sh_foreshorten)).clamp(-sh_ref, sh_ref);
        let sh_dz = profile_z_sign
            * (sh_ref * sh_ref - sh_dx * sh_dx - sh_dy * sh_dy)
                .max(0.0)
                .sqrt();
        let sh_mid_y = 0.5 * (sh_l_raw.y + sh_r_raw.y);
        let sh_mid_x = 0.5 * (sh_l_raw.x + sh_r_raw.x);
        let sh_l = DVec3::new(sh_mid_x + 0.5 * sh_dx, sh_mid_y + 0.5 * sh_dy, 0.5 * sh_dz);
        let sh_r = DVec3::new(sh_mid_x - 0.5 * sh_dx, sh_mid_y - 0.5 * sh_dy, -0.5 * sh_dz);
        self.prev_sh_lr = Some(unit_dvec3(sh_l - sh_r, DVec3::X));

        let hip_dx = hip_dx_raw.clamp(-hip_ref, hip_ref);
        let hip_z_sign = profile_z_sign;
        let hip_foreshorten = (1.0 - (hip_span_obs / hip_ref.max(1e-6))).clamp(0.0, 1.0);
        let hip_dy = (hip_dy_raw * (1.0 - 0.85 * hip_foreshorten)).clamp(-hip_ref, hip_ref);
        let hip_dz = hip_z_sign
            * (hip_ref * hip_ref - hip_dx * hip_dx - hip_dy * hip_dy)
                .max(0.0)
                .sqrt();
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

        joints[bone::L_THIGH] = hip_l;
        joints[bone::R_THIGH] = hip_r;
        let hip_mid = (hip_l + hip_r) * 0.5;
        let hip_span_v = joints[bone::L_THIGH] - joints[bone::R_THIGH];
        let hips_fwd_xz = unit_dvec3(DVec3::new(-hip_span_v.z, 0.0, hip_span_v.x), DVec3::Z);
        let leg_rest_len = ((rig.rest[bone::L_LEG] - rig.rest[bone::L_THIGH]).length()
            + (rig.rest[bone::L_FOOT] - rig.rest[bone::L_LEG]).length())
        .max(0.4) as f64;
        let l_leg_2d = (lift(&kpts17[15]) - hip_l).xy().length();
        let r_leg_2d = (lift(&kpts17[16]) - hip_r).xy().length();
        let l_knee_bias =
            ((1.0 - (l_leg_2d / leg_rest_len).clamp(0.0, 1.0)) * 2.5).clamp(0.05, 1.0) * 0.35;
        let r_knee_bias =
            ((1.0 - (r_leg_2d / leg_rest_len).clamp(0.0, 1.0)) * 2.5).clamp(0.05, 1.0) * 0.35;
        let thigh_l_len = (rig.rest[bone::L_LEG] - rig.rest[bone::L_THIGH]).length() as f64;
        let thigh_r_len = (rig.rest[bone::R_LEG] - rig.rest[bone::R_THIGH]).length() as f64;
        let shin_l_len = (rig.rest[bone::L_FOOT] - rig.rest[bone::L_LEG]).length() as f64;
        let shin_r_len = (rig.rest[bone::R_FOOT] - rig.rest[bone::R_LEG]).length() as f64;
        if kpts17[13].confidence > 0.2 && kpts17[15].confidence > 0.2 {
            joints[bone::L_LEG] = solve_depth_child_dir(
                joints[bone::L_THIGH],
                lift(&kpts17[13]),
                thigh_l_len,
                hips_fwd_xz,
                l_knee_bias,
            );
            joints[bone::L_FOOT] = solve_depth_child_dir(
                joints[bone::L_LEG],
                lift(&kpts17[15]),
                shin_l_len,
                hips_fwd_xz,
                -0.10,
            );
        } else {
            joints[bone::L_LEG] = joints[bone::L_THIGH] - DVec3::Y * thigh_l_len + hips_fwd_xz * 0.02;
            joints[bone::L_FOOT] = joints[bone::L_LEG] - DVec3::Y * shin_l_len - hips_fwd_xz * 0.02;
        }
        if kpts17[14].confidence > 0.2 && kpts17[16].confidence > 0.2 {
            joints[bone::R_LEG] = solve_depth_child_dir(
                joints[bone::R_THIGH],
                lift(&kpts17[14]),
                thigh_r_len,
                hips_fwd_xz,
                r_knee_bias,
            );
            joints[bone::R_FOOT] = solve_depth_child_dir(
                joints[bone::R_LEG],
                lift(&kpts17[16]),
                shin_r_len,
                hips_fwd_xz,
                -0.10,
            );
        } else {
            joints[bone::R_LEG] = joints[bone::R_THIGH] - DVec3::Y * thigh_r_len + hips_fwd_xz * 0.02;
            joints[bone::R_FOOT] = joints[bone::R_LEG] - DVec3::Y * shin_r_len - hips_fwd_xz * 0.02;
        }
        for (ankle, toe, landmark) in [(bone::L_FOOT, bone::L_TOE, 0), (bone::R_FOOT, bone::R_TOE, 3)] {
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
        joints[bone::ROOT] = hip_mid.lerp(sh_mid, 0.49);
        for (sp, t) in [
            (bone::SPINE1, 0.49),
            (bone::SPINE2, 0.62),
            (bone::SPINE3, 0.74),
            (bone::SPINE4, 0.86),
            (bone::SPINE5, 0.99),
        ] {
            joints[sp] = hip_mid.lerp(sh_mid, t);
        }
        joints[bone::NECK] = sh_mid + DVec3::new(0.0, 0.12, 0.0);
        joints[bone::HEAD] = DVec3::new(nose.x, nose.y + 0.02, joints[bone::NECK].z + sh_fwd_xz.z * 0.03);
        joints[bone::L_SHOULDER] = sh_mid.lerp(sh_l, 0.25);
        joints[bone::R_SHOULDER] = sh_mid.lerp(sh_r, 0.25);
        joints[bone::L_ARM] = sh_l;
        joints[bone::R_ARM] = sh_r;
        let uarm_len = (rig.rest[bone::L_FOREARM] - rig.rest[bone::L_ARM]).length().max(0.2) as f64;
        let farm_l_len = (rig.rest[bone::L_HAND] - rig.rest[bone::L_FOREARM]).length().max(0.2) as f64;
        let farm_r_len = (rig.rest[bone::R_HAND] - rig.rest[bone::R_FOREARM]).length().max(0.2) as f64;
        let arm_biases = |sh: DVec3, raw_elb: DVec3, raw_wri: DVec3, farm_len: f64| -> (f64, f64) {
            let elb_drop = (sh.y - raw_elb.y) / uarm_len;
            let wri_lift = (raw_wri.y - raw_elb.y) / farm_len;
            let raise_elb = ((0.88 - elb_drop) / 0.70).clamp(0.0, 1.0);
            let raise_wri = ((wri_lift + 0.50) / 0.75).clamp(0.0, 1.0);
            let raise_t = raise_elb.max(raise_wri);
            let raise_smooth = raise_t * raise_t * (3.0 - 2.0 * raise_t);
            let lateral = (((raw_elb.x - sh.x).abs() / uarm_len - 0.55) / 0.40).clamp(0.0, 1.0);
            let elb_bias = (0.05 + 0.83 * raise_smooth) * (1.0 - 0.80 * lateral);
            let wri_smooth = raise_wri * raise_wri * (3.0 - 2.0 * raise_wri);
            let wri_lat =
                (((raw_wri.x - raw_elb.x).abs() / farm_len - 0.55) / 0.40).clamp(0.0, 1.0);
            let wri_bias = (0.12 + 0.68 * wri_smooth) * (1.0 - 0.75 * wri_lat);
            (elb_bias, wri_bias)
        };
        for &(elb_k, wri_k, j_sh, j_elb, j_wri, farm_len) in &[
            (7usize, 9usize, bone::L_ARM, bone::L_FOREARM, bone::L_HAND, farm_l_len),
            (8usize, 10usize, bone::R_ARM, bone::R_FOREARM, bone::R_HAND, farm_r_len),
        ] {
            let sh = joints[j_sh];
            let stand_elb = sh - DVec3::Y * uarm_len;
            let stand_wri = stand_elb - DVec3::Y * farm_len + sh_fwd_xz * 0.05;
            let elb_c = kpts17[elb_k].confidence;
            let wri_c = kpts17[wri_k].confidence;
            if elb_c < 0.20 {
                joints[j_elb] = stand_elb;
                joints[j_wri] = stand_wri;
                continue;
            }
            let raw_elb = lift(&kpts17[elb_k]);
            let raw_wri = lift(&kpts17[wri_k]);
            let (elb_bias, wri_bias) = arm_biases(sh, raw_elb, raw_wri, farm_len);
            let solved_elb = solve_depth_child_dir(sh, raw_elb, uarm_len, sh_fwd_xz, elb_bias);
            let elb_w = ((elb_c - 0.18) / 0.22).clamp(0.0, 1.0) as f64;
            joints[j_elb] = stand_elb.lerp(solved_elb, elb_w);
            let u_dir = unit_dvec3(joints[j_elb] - sh, DVec3::NEG_Y);
            let hang_wri =
                joints[j_elb] + unit_dvec3(u_dir + sh_fwd_xz * 0.20, DVec3::NEG_Y) * farm_len;
            if wri_c < 0.20 {
                joints[j_wri] = hang_wri;
            } else {
                let solved_wri =
                    solve_depth_child_dir(joints[j_elb], raw_wri, farm_len, sh_fwd_xz, wri_bias);
                let wri_w = ((wri_c - 0.18) / 0.22).clamp(0.0, 1.0) as f64;
                joints[j_wri] = hang_wri.lerp(solved_wri, wri_w);
            }
        }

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
        let hip_lr_rest = unit_dvec3(
            (rig.rest[bone::L_THIGH] - rig.rest[bone::R_THIGH]).as_dvec3(),
            DVec3::X,
        );
        let hip_up_rest = unit_dvec3(
            (rig.rest[bone::SPINE5] - rig.rest[bone::ROOT]).as_dvec3(),
            DVec3::Y,
        );
        let hip_lr_obs = unit_dvec3(pts[bone::L_THIGH] - pts[bone::R_THIGH], DVec3::X);
        let hip_up_obs = unit_dvec3(pts[bone::SPINE5] - pts[bone::ROOT], DVec3::Y);
        let hip_fwd_obs = unit_dvec3(hip_lr_obs.cross(hip_up_obs), DVec3::Z);
        let hip_up_orth = unit_dvec3(hip_fwd_obs.cross(hip_lr_obs), DVec3::Y);
        let r_hips = fit_frame(
            &[hip_lr_rest, hip_up_rest, hip_lr_rest.cross(hip_up_rest)],
            &[hip_lr_obs, hip_up_orth, hip_fwd_obs],
        );
        world_rot[bone::ROOT] = r_hips;

        // 2. Thorax frame interpolated smoothly across spine_01.x -> spine_05.x
        let sh_lr_obs = unit_dvec3(pts[bone::L_ARM] - pts[bone::R_ARM], hip_lr_obs);
        let th_up_obs = unit_dvec3(pts[bone::NECK] - pts[bone::SPINE1], hip_up_orth);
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
        for (sp, t) in [
            (bone::SPINE1, 0.15),
            (bone::SPINE2, 0.35),
            (bone::SPINE3, 0.60),
            (bone::SPINE4, 0.85),
        ] {
            world_rot[sp] = DMat3::from_quat(q_hips.slerp(q_thorax, t));
        }
        world_rot[bone::SPINE5] = r_thorax;

        // 3. Neck & Head
        match head_target {
            Some(HeadTarget::Basis(hl, hu, hf)) => {
                let r_head_raw = fit_frame(&[DVec3::X, DVec3::Y, DVec3::Z], &[hl, hu, hf]);
                let (r_neck, r_head) = clamp_head_and_split_neck(r_thorax, r_head_raw);
                world_rot[bone::NECK] = r_neck;
                world_rot[bone::HEAD] = r_head;
            }
            Some(HeadTarget::Keypoints2d { kpts17, face68 }) => {
                let (r_neck, r_head) = solve_head_from_2d(kpts17, face68, r_thorax);
                world_rot[bone::NECK] = r_neck;
                world_rot[bone::HEAD] = r_head;
            }
            None => {
                let neck_r = align_dmat3(
                    r_thorax * (rig.rest[bone::HEAD] - rig.rest[bone::NECK]).as_dvec3(),
                    pts[bone::HEAD] - pts[bone::NECK],
                ) * r_thorax;
                world_rot[bone::NECK] = neck_r;
                world_rot[bone::HEAD] = neck_r;
            }
        }

        // 4. Collars + Limbs
        for &(collar, arm) in &[
            (bone::L_SHOULDER, bone::L_ARM),
            (bone::R_SHOULDER, bone::R_ARM),
        ] {
            let rest_c = (rig.rest[arm] - rig.rest[collar]).as_dvec3();
            let obs_c = pts[arm] - pts[collar];
            let swing = align_dmat3(r_thorax * rest_c, obs_c);
            world_rot[collar] = swing * r_thorax;
        }

        for &(parent_frame_idx, upper, mid, end) in &[
            (bone::ROOT, bone::L_THIGH, bone::L_LEG, bone::L_FOOT),
            (bone::ROOT, bone::R_THIGH, bone::R_LEG, bone::R_FOOT),
            (bone::L_SHOULDER, bone::L_ARM, bone::L_FOREARM, bone::L_HAND),
            (bone::R_SHOULDER, bone::R_ARM, bone::R_FOREARM, bone::R_HAND),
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
        for &(ankle, toe) in &[(bone::L_FOOT, bone::L_TOE), (bone::R_FOOT, bone::R_TOE)] {
            let rest_f = world_rot[ankle] * (rig.rest[toe] - rig.rest[ankle]).as_dvec3();
            let obs_f = pts[toe] - pts[ankle];
            if obs_f.length() > 0.02 {
                world_rot[ankle] = align_dmat3(rest_f, obs_f) * world_rot[ankle];
                world_rot[toe] = world_rot[ankle];
            }
        }

        // Inherit rest-relative frames onto fingers by default (overridden when hand model active)
        for j in bone::L_FINGERS..BONE_COUNT {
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
/// Rejects low-confidence/foreshortened outliers via `ceiling` and `reliable`, grows smoothly
/// toward broader frontal spans, and decays when foreshortened frames sit above `rest_w`.
fn adapt_width_ref(
    slot: &mut Option<f64>,
    observed: f64,
    rest_w: f64,
    floor: f64,
    ceiling: f64,
    reliable: bool,
) -> f64 {
    let clamped_obs = observed.clamp(floor, ceiling);
    if !reliable {
        return slot.unwrap_or_else(|| clamped_obs.max(rest_w * 0.85).clamp(floor, ceiling));
    }
    let ref_val = slot.get_or_insert_with(|| clamped_obs.max(floor));
    if clamped_obs > *ref_val {
        *ref_val += (clamped_obs - *ref_val) * 0.25;
    } else if clamped_obs >= *ref_val * 0.65 {
        *ref_val = (*ref_val * 0.996).max(clamped_obs.max(floor));
    } else if *ref_val > rest_w {
        *ref_val = (*ref_val * 0.996).max(rest_w);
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
        assert!(pose.world_positions[bone::L_HAND].x > pose.world_positions[bone::R_HAND].x);

        for (bad, good, fallback, driven) in [
            (0, 3, bone::L_FOOT, bone::R_FOOT),
            (3, 0, bone::R_FOOT, bone::L_FOOT),
        ] {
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
            (bone::L_THIGH, bone::L_LEG, bone::L_FOOT, Vec3::NEG_Y, Vec3::NEG_Z),
            (bone::L_ARM, bone::L_FOREARM, bone::L_HAND, Vec3::X, Vec3::NEG_Y),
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
        // Thorax (spine_05.x) must stay upright rather than snapping backward/upside-down
        assert!(
            pose.world_rotations[bone::SPINE5].y_axis.y > 0.75,
            "profile thorax tilted: {:?}",
            pose.world_rotations[bone::SPINE5].y_axis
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
            mp_pose.world_rotations[bone::SPINE5].y_axis.y > 0.80,
            "MP overhead backbend too large: {:?}",
            mp_pose.world_rotations[bone::SPINE5].y_axis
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

    #[test]
    fn occluded_legs_stay_upright_without_kneeling_collapse_and_overhead_hinges_stay_valid() {
        let rig = MixamoRig::default();
        let mut retargeter = PoseRetargeter::new();

        // Upright torso with 20-deg BlazePose monocular Z pitch bias and off-screen folded hallucinated legs.
        let mut mp = [Point::new(0.0, 0.0, 0.0, 0.95); 33];
        mp[0] = Point::new(0.0, -0.68, 0.05, 0.95);
        mp[7] = Point::new(0.07, -0.66, 0.14, 0.95);
        mp[8] = Point::new(-0.07, -0.66, 0.14, 0.95);
        mp[11] = Point::new(0.18, -0.49, 0.16, 0.95);
        mp[12] = Point::new(-0.18, -0.49, 0.16, 0.95);
        mp[13] = Point::new(0.22, -0.25, 0.14, 0.95);
        mp[14] = Point::new(-0.22, -0.25, 0.14, 0.95);
        mp[15] = Point::new(0.24, -0.02, 0.10, 0.95);
        mp[16] = Point::new(-0.24, -0.02, 0.10, 0.95);
        mp[23] = Point::new(0.10, 0.0, 0.0, 0.95);
        mp[24] = Point::new(-0.10, 0.0, 0.0, 0.95);
        // Hallucinated tucked/kneeling legs with low confidence
        for (k, pt) in mp.iter_mut().enumerate().skip(25) {
            *pt = Point::new(if k % 2 == 1 { 0.1 } else { -0.1 }, 0.15, 0.25, 0.08);
        }

        let mut scr = [Point::new(240.0, 200.0, 0.0, 0.95); 33];
        scr[11] = Point::new(290.0, 200.0, 0.0, 0.95);
        scr[12] = Point::new(190.0, 200.0, 0.0, 0.95);
        scr[23] = Point::new(270.0, 380.0, 0.0, 0.95);
        scr[24] = Point::new(210.0, 380.0, 0.0, 0.95);
        for pt in scr.iter_mut().skip(25) {
            *pt = Point::new(240.0, 720.0, 0.0, 0.08);
        }

        let pose = retargeter.retarget_mediapipe_33(
            &mp,
            Some(&scr),
            &rig,
            SolveContext {
                img_size: [480.0, 640.0],
                frame_index: 0,
                timestamp: 0.0,
                body_ik: true,
            },
        );
        assert!(
            pose.root_pos.y > 0.85,
            "occluded legs caused kneeling collapse: root_pos.y={}",
            pose.root_pos.y
        );
        assert!(
            pose.world_rotations[bone::SPINE5].y_axis.y > 0.94,
            "standing thorax leaned backward: {:?}",
            pose.world_rotations[bone::SPINE5].y_axis
        );
        assert!(
            pose.world_positions[bone::L_FOOT].y < 0.20 && pose.world_positions[bone::R_FOOT].y < 0.20,
            "occluded legs folded upward instead of standing: L={:?} R={:?}",
            pose.world_positions[bone::L_FOOT],
            pose.world_positions[bone::R_FOOT]
        );

        // Overhead and hanging arm hinge stability
        let mut solver = HingeSolver::default();
        for arm_dir in [Vec3::Y, Vec3::NEG_Y, Vec3::NEG_X] {
            let mut f = PoseFrame::neutral(&rig, 0, 0.0, rig.rest[0]);
            let mut obs: [Vec3; BODY_BONE_COUNT] = std::array::from_fn(|j| f.world_positions[j]);
            obs[bone::L_FOREARM] = obs[bone::L_ARM] + arm_dir * 0.28 + Vec3::Z * 0.02;
            obs[bone::L_HAND] = obs[bone::L_FOREARM] + arm_dir * 0.25 + Vec3::Z * 0.04;
            solver.constrain_hinges(&rig, Some(&obs), &mut f, false);
            assert!((f.world_rotations[bone::L_ARM].determinant() - 1.0).abs() < 1e-4);
            assert!((f.world_rotations[bone::L_FOREARM].determinant() - 1.0).abs() < 1e-4);
            assert!(f.world_positions[bone::L_HAND].is_finite());
        }
    }

    #[test]
    fn coco_profile_turn_without_feet_commits_early_and_raised_arm_stays_forward() {
        let rig = MixamoRig::default();
        let mut retargeter = PoseRetargeter::new();

        // Start slightly turned toward left (-X) so prev_sh_lr.z > 0, then turn right (+X) without feet6.
        let make_frame = |sh_half: f32, hip_half: f32, nose_dx: f32, raise_r: bool| {
            let mut k = [Point::new(320.0, 200.0, 0.0, 0.95); 17];
            k[0] = Point::new(320.0 + nose_dx, 70.0, 0.0, 0.95);
            k[3] = Point::new(325.0, 72.0, 0.0, 0.85);
            k[4] = Point::new(315.0, 72.0, 0.0, 0.85);
            k[5] = Point::new(320.0 + sh_half, 120.0, 0.0, 0.95);
            k[6] = Point::new(320.0 - sh_half, 120.0, 0.0, 0.95);
            k[7] = Point::new(320.0 + sh_half + 10.0, 185.0, 0.0, 0.95);
            k[9] = Point::new(320.0 + sh_half + 15.0, 240.0, 0.0, 0.95);
            if raise_r {
                // Foreshortened arm raised in front of torso (+X facing)
                k[8] = Point::new(320.0 - sh_half + 18.0, 150.0, 0.0, 0.95);
                k[10] = Point::new(320.0 - sh_half + 32.0, 105.0, 0.0, 0.95);
            } else {
                k[8] = Point::new(320.0 - sh_half - 10.0, 185.0, 0.0, 0.95);
                k[10] = Point::new(320.0 - sh_half - 15.0, 240.0, 0.0, 0.95);
            }
            k[11] = Point::new(320.0 + hip_half, 220.0, 0.0, 0.95);
            k[12] = Point::new(320.0 - hip_half, 220.0, 0.0, 0.95);
            k[13] = Point::new(320.0 + hip_half, 310.0, 0.0, 0.95);
            k[14] = Point::new(320.0 - hip_half, 310.0, 0.0, 0.95);
            k[15] = Point::new(320.0 + hip_half, 400.0, 0.0, 0.95);
            k[16] = Point::new(320.0 - hip_half, 400.0, 0.0, 0.95);
            k
        };

        // Frame 0: frontal calibration so sh_width_ref / hip_width_ref are initialized
        let _ = retargeter.retarget_coco_2d(
            &make_frame(42.0, 24.0, 0.0, false),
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

        // Frame 1: slight left turn to seed prev_sh_lr.z > 0
        let f0 = retargeter.retarget_coco_2d(
            &make_frame(39.0, 22.5, -8.0, false),
            None,
            None,
            &rig,
            SolveContext {
                img_size: [640.0, 480.0],
                frame_index: 1,
                timestamp: 1.0 / 60.0,
                body_ik: true,
            },
        );
        assert!(f0.world_rotations[0].z_axis.x < 0.0);

        // Frames 2..4: turn smoothly toward image-right (+X) with moderate nose cue
        let mut prev_yaw = f0.world_rotations[0]
            .z_axis
            .x
            .atan2(f0.world_rotations[0].z_axis.z);
        for step in 1..=3 {
            let sh = 39.0 - step as f32 * 4.0;
            let hip = 22.5 - step as f32 * 2.2;
            let nose = 7.0 + step as f32 * 2.0;
            let f = retargeter.retarget_coco_2d(
                &make_frame(sh, hip, nose, true),
                None,
                None,
                &rig,
                SolveContext {
                    img_size: [640.0, 480.0],
                    frame_index: step + 1,
                    timestamp: (step + 1) as f64 / 60.0,
                    body_ik: true,
                },
            );
            let yaw = f.world_rotations[0]
                .z_axis
                .x
                .atan2(f.world_rotations[0].z_axis.z);
            let step_deg = (yaw - prev_yaw).abs().to_degrees();
            assert!(
                step_deg < 45.0,
                "pelvis snapped by {step_deg} deg at step {step}"
            );
            assert!(
                f.world_rotations[0].z_axis.x > 0.1,
                "expected right-facing (+X) early commit at step {step}, got {:?}",
                f.world_rotations[0].z_axis
            );
            if step == 3 {
                let r_upper = (f.world_positions[bone::R_FOREARM] - f.world_positions[bone::R_ARM]).normalize();
                assert!(
                    r_upper.z > 0.0,
                    "foreshortened raised right arm shot backward at step {step}: {r_upper:?}"
                );
            }
            prev_yaw = yaw;
        }
    }

    #[test]
    fn mediapipe_noisy_downward_toe_does_not_plunge_foot_into_floor() {
        let rig = MixamoRig::default();
        let mut retargeter = PoseRetargeter::new();
        let mut mp = [Point::new(0.0, 0.0, 0.0, 0.95); 33];
        mp[0] = Point::new(0.0, -0.68, 0.0, 0.95);
        mp[11] = Point::new(0.18, -0.49, 0.0, 0.95);
        mp[12] = Point::new(-0.18, -0.49, 0.0, 0.95);
        mp[23] = Point::new(0.10, 0.0, 0.0, 0.95);
        mp[24] = Point::new(-0.10, 0.0, 0.0, 0.95);
        mp[25] = Point::new(0.10, 0.42, 0.0, 0.95);
        mp[26] = Point::new(-0.10, 0.42, 0.0, 0.95);
        mp[27] = Point::new(0.10, 0.84, 0.0, 0.95);
        mp[28] = Point::new(-0.10, 0.84, 0.0, 0.95);
        // Noisy MediaPipe toe landmarks pointing straight down / backward
        mp[31] = Point::new(0.10, 1.02, 0.02, 0.90);
        mp[32] = Point::new(-0.10, 0.96, 0.12, 0.90);

        let pose = retargeter.retarget_mediapipe_33(
            &mp,
            None,
            &rig,
            SolveContext {
                img_size: [478.0, 850.0],
                frame_index: 0,
                timestamp: 0.0,
                body_ik: true,
            },
        );
        for foot in [bone::L_FOOT, bone::R_FOOT] {
            assert!(
                pose.world_rotations[foot].z_axis.y > -0.55,
                "foot {foot} plunged vertically: z_axis={:?}",
                pose.world_rotations[foot].z_axis
            );
        }
    }

    #[test]
    fn coco_outlier_spike_and_frontal_side_bend_do_not_twist_torso_sideways() {
        let rig = MixamoRig::default();
        let mut retargeter = PoseRetargeter::new();
        let make_frontal = |conf: f32, sh_half: f32, sh_y: f32, hip_y: f32, roll_deg: f32| {
            let mut k = [Point::new(320.0, 200.0, 0.0, conf); 17];
            let (sr, cr) = roll_deg.to_radians().sin_cos();
            let rot = |dx: f32, dy: f32| {
                Point::new(
                    320.0 + dx * cr - dy * sr,
                    220.0 + dx * sr + dy * cr,
                    0.0,
                    conf,
                )
            };
            k[0] = rot(0.0, -150.0);
            k[1] = rot(8.0, -156.0);
            k[2] = rot(-8.0, -156.0);
            k[3] = rot(16.0, -148.0);
            k[4] = rot(-16.0, -148.0);
            k[5] = rot(sh_half, sh_y - 220.0);
            k[6] = rot(-sh_half, sh_y - 220.0);
            k[7] = rot(sh_half + 12.0, -40.0);
            k[8] = rot(-sh_half - 12.0, -40.0);
            k[9] = rot(sh_half + 18.0, 20.0);
            k[10] = rot(-sh_half - 18.0, 20.0);
            k[11] = Point::new(342.0, hip_y, 0.0, conf);
            k[12] = Point::new(298.0, hip_y, 0.0, conf);
            k[13] = Point::new(342.0, 310.0, 0.0, conf);
            k[14] = Point::new(298.0, 310.0, 0.0, conf);
            k[15] = Point::new(342.0, 400.0, 0.0, conf);
            k[16] = Point::new(298.0, 400.0, 0.0, conf);
            k
        };

        // 1. Early low-confidence frame with collapsed torso height and huge shoulder span (simulating bad init)
        let noisy = make_frontal(0.15, 160.0, 210.0, 220.0, 0.0);
        let _ = retargeter.retarget_coco_2d(
            &noisy,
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

        // 2. Subsequent clean frontal frames must face forward (+Z), NOT lock sideways
        let mut last = None;
        for i in 1..=15 {
            let clean = make_frontal(0.85, 38.0, 120.0, 220.0, 0.0);
            last = Some(retargeter.retarget_coco_2d(
                &clean,
                None,
                None,
                &rig,
                SolveContext {
                    img_size: [640.0, 480.0],
                    frame_index: i,
                    timestamp: i as f64 / 30.0,
                    body_ik: true,
                },
            ));
        }
        let frontal = last.unwrap();
        assert!(
            frontal.world_rotations[bone::SPINE5].z_axis.z > 0.90,
            "chest locked sideways after early outlier: {:?}",
            frontal.world_rotations[bone::SPINE5].z_axis
        );

        // 3. Frontal lateral side bend (40 deg roll in XY) must stay frontal (+Z), not twist into yaw
        let mut bent = None;
        for i in 16..=30 {
            let side_bend = make_frontal(0.85, 38.0, 120.0, 220.0, 40.0);
            bent = Some(retargeter.retarget_coco_2d(
                &side_bend,
                None,
                None,
                &rig,
                SolveContext {
                    img_size: [640.0, 480.0],
                    frame_index: i,
                    timestamp: i as f64 / 30.0,
                    body_ik: true,
                },
            ));
        }
        let bent = bent.unwrap();
        assert!(
            bent.world_rotations[bone::SPINE5].z_axis.z > 0.85,
            "frontal lateral bend twisted chest sideways: {:?}",
            bent.world_rotations[bone::SPINE5].z_axis
        );
    }
}
