//! Hand and 30-DOF Mixamo finger solver from 21 3D/2D hand landmarks (`0=wrist, 1..20=fingers`).

use glam::{DMat3, DVec3, Mat3, Quat};

use crate::skeleton::{align_dmat3, bone, unit_dvec3, MixamoRig, Point, PoseFrame};

const FINGER_LM_INDICES: [[usize; 4]; 5] = [
    [1, 2, 3, 4],     // Thumb
    [5, 6, 7, 8],     // Index
    [9, 10, 11, 12],  // Middle
    [13, 14, 15, 16], // Ring
    [17, 18, 19, 20], // Pinky
];

/// Solves Left (`is_right = false`) or Right (`is_right = true`) wrist & 15 finger bone rotations
/// from 21 hand landmarks in Y-up meters (`X = left, Y = up, Z = forward`).
pub fn apply_hand_landmarks(
    landmarks_yup: &[Point; 21],
    is_right: bool,
    rig: &MixamoRig,
    frame: &mut PoseFrame,
    min_confidence: f32,
) {
    try_apply_hand_landmarks(landmarks_yup, is_right, rig, frame, min_confidence, false);
}

/// A planar observation can steer the projected palm and finger directions, but
/// cannot determine wrist roll. Returns whether a new wrist pose was accepted.
pub(crate) fn try_apply_hand_landmarks(
    landmarks_yup: &[Point; 21],
    is_right: bool,
    rig: &MixamoRig,
    frame: &mut PoseFrame,
    min_confidence: f32,
    planar: bool,
) -> bool {
    let wrist_bone = if is_right {
        bone::R_HAND
    } else {
        bone::L_HAND
    };
    let sign = if is_right { -1.0_f64 } else { 1.0_f64 };
    let finger_base_bone = if is_right {
        bone::R_FINGERS
    } else {
        bone::L_FINGERS
    };
    let pts: [DVec3; 21] = std::array::from_fn(|i| landmarks_yup[i].vec3().as_dvec3());
    let usable = |i: usize| {
        landmarks_yup[i].confidence.is_finite()
            && landmarks_yup[i].confidence >= min_confidence
            && pts[i].is_finite()
    };
    if !usable(0) || !usable(9) {
        return false;
    }
    let palm = pts[9] - pts[0];
    if palm.length() < 0.008 * rig.scale as f64 {
        return false;
    }
    let forearm_rot = frame.world_rotations[rig.parents[wrist_bone] as usize].as_dmat3();
    let rest_fwd = DVec3::X * sign;
    let rest_across = DVec3::Z;
    let rest_palm_n = DVec3::Y;
    let forearm_forward = forearm_rot * rest_fwd;
    let observed = if planar {
        projected_direction(palm, forearm_forward).unwrap_or(forearm_forward)
    } else {
        palm.normalize()
    };
    // The palm cannot point back along the forearm. Treat a reversed observation
    // as bad tracking rather than rotating the wrist to the edge of its range.
    let cosine = forearm_forward.dot(observed).clamp(-1.0, 1.0);
    if cosine < -0.15 {
        return false;
    }
    let axis = forearm_forward.cross(observed);
    let swing = axis.try_normalize().map_or(DMat3::IDENTITY, |axis| {
        DMat3::from_axis_angle(
            axis,
            cosine
                .acos()
                .min(if planar { 35.0_f64 } else { 70.0 }.to_radians()),
        )
    });
    let mut wrist_rot = swing * forearm_rot;
    if !planar && usable(5) && usable(17) {
        // Roll and swing are different motions. Solve roll around the constrained
        // palm axis only when the detector can resolve the width of the palm.
        let forward = wrist_rot * rest_fwd;
        let across = pts[5] - pts[17];
        let lateral = across - forward * across.dot(forward);
        let relative_width = lateral.length() / palm.length();
        if let Some(lateral) = lateral.try_normalize() {
            let from = wrist_rot * rest_across;
            let max_roll = 120.0_f64.to_radians();
            let roll = forward
                .dot(from.cross(lateral))
                .atan2(from.dot(lateral))
                .clamp(-max_roll, max_roll);
            let weight = ((relative_width - 0.12) / 0.24).clamp(0.0, 1.0);
            wrist_rot = DMat3::from_axis_angle(forward, roll * weight) * wrist_rot;
        }
    }
    let mut world_rot = frame.world_rotations;
    world_rot[wrist_bone] = wrist_rot.as_mat3();

    // Solve all 5 fingers x 3 segments with biomechanical hinge, tendon, and fist-abduction rules.
    for (f_idx, lm_ids) in FINGER_LM_INDICES.iter().enumerate() {
        let mut parent_world = wrist_rot;
        let mut pip_theta = 0.0_f64;
        for seg in 0..3 {
            let bone_idx = finger_base_bone + f_idx * 3 + seg;
            let rest_dir = unit_dvec3(rig.ends[bone_idx].as_dvec3(), rest_fwd);
            let flex_down = -rest_palm_n;
            let flex_axis_local = unit_dvec3(rest_dir.cross(flex_down), rest_across * -sign);
            let seg_vec = pts[lm_ids[seg + 1]] - pts[lm_ids[seg]];
            let expected = parent_world * rest_dir;
            let direction = if !usable(lm_ids[seg])
                || !usable(lm_ids[seg + 1])
                || seg_vec.length() < 0.002 * rig.scale as f64
            {
                None
            } else if planar {
                projected_direction(seg_vec, expected)
            } else {
                seg_vec.try_normalize()
            };
            let Some(obs_dir) = direction else {
                // Keep anatomical PIP->DIP tendon coupling when fingertip is transiently occluded.
                if f_idx != 0 && seg == 2 && pip_theta > 0.05 {
                    let theta = (0.67 * pip_theta).clamp(0.0, 1.57);
                    let hinge_world = parent_world * flex_axis_local;
                    let seg_world = DMat3::from_axis_angle(hinge_world, theta) * parent_world;
                    world_rot[bone_idx] = seg_world.as_mat3();
                    parent_world = seg_world;
                } else {
                    world_rot[bone_idx] = parent_world.as_mat3();
                }
                continue;
            };
            let seg_world = if f_idx == 0 {
                if seg == 0 {
                    // Thumb CMC: 2-DOF opposition/abduction in wrist frame with anatomical cone bounds.
                    let v = wrist_rot.transpose() * obs_dir;
                    let distal = v.dot(rest_fwd).clamp(-0.25, 1.0);
                    let radial = v.dot(rest_across).clamp(-0.85, 0.95);
                    let lateral = unit_dvec3(rest_fwd * distal + rest_across * radial, rest_fwd);
                    // Preserve unit length before normalization so dorsal clamping caps Y <= +0.20 (~11.5°).
                    let palmar = v.dot(flex_down).clamp(-0.20, 0.96);
                    let bounded = unit_dvec3(
                        lateral * (1.0 - palmar * palmar).max(0.0).sqrt() + flex_down * palmar,
                        rest_dir,
                    );
                    let expected_dir = unit_dvec3(parent_world * rest_dir, DVec3::X);
                    let clamped_world = wrist_rot * bounded;
                    let axis = expected_dir.cross(clamped_world);
                    let ang = expected_dir.dot(clamped_world).clamp(-1.0, 1.0).acos();
                    let max_ang = 65.0_f64.to_radians();
                    if axis.length_squared() > 1e-8 && ang > max_ang {
                        DMat3::from_axis_angle(axis.normalize(), max_ang) * parent_world
                    } else {
                        align_dmat3(expected_dir, clamped_world) * parent_world
                    }
                } else {
                    // Thumb MCP/IP: 1-DOF flexion toward palm + ulnar side (-Y, -Z), symmetric across Left/Right.
                    let flex_pref = unit_dvec3(DVec3::new(0.0, -0.70, -0.71), flex_down);
                    let flex_in =
                        unit_dvec3(flex_pref - rest_dir * flex_pref.dot(rest_dir), flex_down);
                    let hinge_local = unit_dvec3(rest_dir.cross(flex_in), rest_across);
                    let v = parent_world.transpose() * obs_dir;
                    let mut raw_theta = v.dot(flex_in).atan2(v.dot(rest_dir));
                    if raw_theta < -std::f64::consts::FRAC_PI_2 {
                        raw_theta += std::f64::consts::TAU;
                    }
                    let max_flex = if seg == 1 { 1.31 } else { 1.48 };
                    let min_ext = if seg == 1 { -0.18 } else { -0.26 };
                    let theta = raw_theta.clamp(min_ext, max_flex);
                    let hinge_world = parent_world * hinge_local;
                    DMat3::from_axis_angle(hinge_world, theta) * parent_world
                }
            } else {
                // Finger local frame in parent_world: forward = rest_dir, palmar down = -rest_palm_n, flex axis = cross.
                let v = parent_world.transpose() * obs_dir;
                let mut raw_theta = v.dot(flex_down).atan2(v.dot(rest_dir));
                // Prevent atan2 wrap-around (-pi) from snapping deeply curled fingers open to 0.
                if raw_theta < -std::f64::consts::FRAC_PI_2 {
                    raw_theta += std::f64::consts::TAU;
                }
                if seg == 0 {
                    // MCP: clamp flexion [-15°, 95°] and shrink lateral abduction as fist closes.
                    let theta = raw_theta.clamp(-0.26, 1.66);
                    let max_lat =
                        (0.24 * (1.0 - theta.max(0.0) / std::f64::consts::FRAC_PI_2)).max(0.02);
                    let lat = v.dot(flex_axis_local).clamp(-max_lat, max_lat);
                    let clamped_local = unit_dvec3(
                        rest_dir * theta.cos() + flex_down * theta.sin() + flex_axis_local * lat,
                        rest_dir,
                    );
                    align_dmat3(parent_world * rest_dir, parent_world * clamped_local)
                        * parent_world
                } else {
                    // PIP & DIP: 1-DOF planar hinge [0°, 110°] + DIP-PIP tendon coupling (theta_DIP ~ 0.67 * theta_PIP).
                    let mut theta = raw_theta.clamp(0.0, 1.92);
                    if seg == 1 {
                        pip_theta = theta;
                    } else {
                        theta = (0.5 * theta + 0.5 * (0.67 * pip_theta)).clamp(0.0, 1.57);
                    }
                    let hinge_world = parent_world * flex_axis_local;
                    DMat3::from_axis_angle(hinge_world, theta) * parent_world
                }
            };
            world_rot[bone_idx] = seg_world.as_mat3();
            parent_world = seg_world;
        }
    }

    // Write back local rotations for wrist + fingers without perturbing body ancestors.
    frame.set_from_world_rotations(rig, &world_rot);
    true
}

/// Apply the observed azimuth in the camera plane without replacing the
/// unobserved depth component of the current bone direction.
fn projected_direction(observed: DVec3, reference: DVec3) -> Option<DVec3> {
    let xy = observed.truncate().try_normalize()?;
    let visible = reference.truncate().length();
    (visible > 0.2).then(|| (xy * visible).extend(reference.z).normalize())
}

/// Stabilizes observed hand rotations and eases toward rest during brief dropouts.
#[derive(Debug, Clone, Default)]
pub struct HandRotationCache {
    sides: [Option<HandHistory>; 2],
}

#[derive(Debug, Clone)]
struct HandHistory {
    output: [Mat3; 16],
    timestamp: f64,
    last_seen: f64,
}

impl HandRotationCache {
    fn indices(is_right: bool) -> [usize; 16] {
        let wrist = if is_right {
            bone::R_HAND
        } else {
            bone::L_HAND
        };
        let finger_base = if is_right {
            bone::R_FINGERS
        } else {
            bone::L_FINGERS
        };
        std::array::from_fn(|i| if i == 0 { wrist } else { finger_base + i - 1 })
    }

    pub fn record(&mut self, is_right: bool, frame: &PoseFrame) {
        self.sides[usize::from(is_right)] = Some(HandHistory {
            output: Self::indices(is_right).map(|i| frame.local_rotations[i]),
            timestamp: frame.timestamp,
            last_seen: frame.timestamp,
        });
    }

    pub(crate) fn accept(&mut self, is_right: bool, rig: &MixamoRig, frame: &mut PoseFrame) {
        let (prev_output, dt) = if let Some(prev) = &self.sides[usize::from(is_right)] {
            (prev.output, frame.timestamp - prev.timestamp)
        } else if frame.frame_index > 0 {
            ([Mat3::IDENTITY; 16], 1.0 / 30.0)
        } else {
            self.record(is_right, frame);
            return;
        };
        if (0.0..=0.25).contains(&dt) {
            for (i, j) in Self::indices(is_right).into_iter().enumerate() {
                let tau = if i == 0 { 0.055 } else { 0.035 };
                let alpha = (1.0 - (-dt / tau).exp()) as f32;
                let max_step = if i == 0 {
                    (8.0_f32).max(420.0 * dt as f32).to_radians()
                } else {
                    (10.0_f32).max(600.0 * dt as f32).to_radians()
                };
                frame.local_rotations[j] = smooth_rotation_capped(
                    prev_output[i],
                    frame.local_rotations[j],
                    alpha,
                    max_step,
                );
            }
            frame.update_fk(rig);
        }
        self.record(is_right, frame);
    }

    pub fn apply_decay(&mut self, is_right: bool, rig: &MixamoRig, frame: &mut PoseFrame) {
        let slot = &mut self.sides[usize::from(is_right)];
        let Some(history) = slot else {
            return;
        };
        let dt = frame.timestamp - history.timestamp;
        if !(0.0..=0.25).contains(&dt) {
            *slot = None;
            return;
        }
        if frame.timestamp - history.last_seen >= 0.65 {
            history.output = [Mat3::IDENTITY; 16];
            history.timestamp = frame.timestamp;
            return;
        }
        let alpha = (1.0 - (-dt / 0.14).exp()) as f32;
        for (i, j) in Self::indices(is_right).into_iter().enumerate() {
            history.output[i] = smooth_rotation(history.output[i], Mat3::IDENTITY, alpha);
            frame.local_rotations[j] = history.output[i];
        }
        history.timestamp = frame.timestamp;
        frame.update_fk(rig);
    }
}

fn smooth_rotation(previous: Mat3, measured: Mat3, alpha: f32) -> Mat3 {
    let prev = Quat::from_mat3(&previous).normalize();
    let mut next = Quat::from_mat3(&measured).normalize();
    if prev.dot(next) < 0.0 {
        next = -next;
    }
    Mat3::from_quat(prev.slerp(next, alpha))
}

fn smooth_rotation_capped(previous: Mat3, measured: Mat3, alpha: f32, max_step_rad: f32) -> Mat3 {
    let prev = Quat::from_mat3(&previous).normalize();
    let mut next = Quat::from_mat3(&measured).normalize();
    if prev.dot(next) < 0.0 {
        next = -next;
    }
    let angle = (2.0 * prev.dot(next).clamp(-1.0, 1.0).acos()).abs();
    let eff_alpha = if angle > max_step_rad && angle > 1e-5 {
        alpha.min(max_step_rad / angle)
    } else {
        alpha
    };
    Mat3::from_quat(prev.slerp(next, eff_alpha))
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Mat3, Vec3};

    #[test]
    fn test_hand_landmarks_bend_fingers_without_nan() {
        let rig = MixamoRig::default();
        let mut frame = PoseFrame::neutral(&rig, 0, 0.0, Vec3::new(0.0, 0.94, 0.0));
        let mut hand = [Point::new(0.0, 0.0, 0.0, 0.95); 21];
        // Left hand pointing along +X, curved downward along -Y for index/middle
        hand[5] = Point::new(0.09, 0.0, 0.023, 0.95);
        hand[6] = Point::new(0.12, -0.02, 0.023, 0.95);
        hand[7] = Point::new(0.13, -0.05, 0.023, 0.95);
        hand[8] = Point::new(0.125, -0.075, 0.023, 0.95);
        hand[9] = Point::new(0.095, 0.0, 0.0, 0.95);
        hand[10] = Point::new(0.13, -0.02, 0.0, 0.95);
        hand[11] = Point::new(0.14, -0.05, 0.0, 0.95);
        hand[12] = Point::new(0.13, -0.08, 0.0, 0.95);
        hand[17] = Point::new(0.081, 0.0, -0.038, 0.95);
        hand[1] = Point::new(0.025, 0.02, 0.027, 0.95);
        hand[2] = Point::new(0.05, 0.01, 0.045, 0.95);
        hand[3] = Point::new(0.07, -0.01, 0.06, 0.95);
        hand[4] = Point::new(0.085, -0.025, 0.07, 0.95);

        apply_hand_landmarks(&hand, false, &rig, &mut frame, 0.3);
        for rotation in &frame.world_rotations[bone::L_FINGERS..bone::R_FINGERS] {
            assert!((rotation.determinant() - 1.0).abs() < 1e-4);
        }
        // Index fingertip must curl downward compared to neutral T-pose
        assert!(frame.local_rotations[bone::L_FINGERS + 4] != Mat3::IDENTITY);
    }

    #[test]
    fn test_finger_hinge_clamps_hyperextension_and_couples_dip() {
        let rig = MixamoRig::default();
        let mut frame = PoseFrame::neutral(&rig, 0, 0.0, Vec3::new(0.0, 0.94, 0.0));
        let mut hand = [Point::new(0.0, 0.0, 0.0, 0.95); 21];
        hand[5] = Point::new(0.09, 0.0, 0.023, 0.95);
        hand[9] = Point::new(0.095, 0.0, 0.0, 0.95);
        hand[17] = Point::new(0.081, 0.0, -0.038, 0.95);
        // Index: MCP flat, PIP bent 60 deg downward, DIP noisy upward hyperextension
        hand[6] = Point::new(0.125, 0.0, 0.023, 0.95);
        hand[7] = Point::new(0.140, -0.026, 0.023, 0.95);
        hand[8] = Point::new(0.160, 0.010, 0.023, 0.95); // upward noise -> clamped >= 0 and coupled to 0.67 * PIP

        apply_hand_landmarks(&hand, false, &rig, &mut frame, 0.3);
        // Index DIP must NOT hyperextend upward (y-component of its forward +X axis must be <= 0)
        assert!(frame.world_rotations[bone::L_FINGERS + 5].x_axis.y <= 1e-4);
        assert!(frame.world_rotations[bone::L_FINGERS + 5].x_axis.y < -0.2);
    }

    #[test]
    fn palm_roll_does_not_bend_the_wrist_and_planar_input_cannot_infer_roll() {
        let rig = MixamoRig::default();
        for (is_right, sign, wrist) in [(false, 1.0_f32, bone::L_HAND), (true, -1.0, bone::R_HAND)] {
            let roll = Mat3::from_rotation_x(105.0_f32.to_radians());
            let mut hand = [Point::zero(); 21];
            for (i, p) in [
                (0, Vec3::ZERO),
                (9, Vec3::X * sign * 0.095),
                (5, Vec3::new(sign * 0.085, 0.0, 0.025)),
                (17, Vec3::new(sign * 0.080, 0.0, -0.030)),
            ] {
                let p = roll * p;
                hand[i] = Point::new(p.x, p.y, p.z, 0.95);
            }
            let mut frame = PoseFrame::neutral(&rig, 0, 0.0, rig.rest[0]);
            assert!(try_apply_hand_landmarks(
                &hand, is_right, &rig, &mut frame, 0.35, false
            ));
            assert!(frame.local_rotations[wrist].abs_diff_eq(roll, 1e-4));
            assert!(try_apply_hand_landmarks(
                &hand, is_right, &rig, &mut frame, 0.35, true
            ));
            assert!(frame.local_rotations[wrist].abs_diff_eq(Mat3::IDENTITY, 1e-4));
            hand[9].x *= -1.0;
            assert!(!try_apply_hand_landmarks(
                &hand, is_right, &rig, &mut frame, 0.35, false
            ));
            assert!(frame.local_rotations[wrist].abs_diff_eq(Mat3::IDENTITY, 1e-4));
        }
    }

    #[test]
    fn test_hand_rotation_cache_relaxes_smoothly_without_cliff_snap() {
        let rig = MixamoRig::default();
        let mut cache = HandRotationCache::default();
        let mut frame = PoseFrame::neutral(&rig, 0, 0.0, Vec3::new(0.0, 0.94, 0.0));
        frame.local_rotations[bone::L_HAND] = Mat3::from_rotation_x(1.2);
        frame.update_fk(&rig);
        cache.record(false, &frame);

        let mut prev_rot = frame.local_rotations[bone::L_HAND];
        for step in 1..=42 {
            let mut f =
                PoseFrame::neutral(&rig, step, step as f64 / 60.0, Vec3::new(0.0, 0.94, 0.0));
            cache.apply_decay(false, &rig, &mut f);
            let tr = prev_rot.x_axis.dot(f.local_rotations[bone::L_HAND].x_axis)
                + prev_rot.y_axis.dot(f.local_rotations[bone::L_HAND].y_axis)
                + prev_rot.z_axis.dot(f.local_rotations[bone::L_HAND].z_axis);
            let step_deg = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees();
            assert!(step_deg < 10.0, "step {step} snapped by {step_deg} deg");
            prev_rot = f.local_rotations[bone::L_HAND];
        }
        assert!(prev_rot.abs_diff_eq(Mat3::IDENTITY, 1e-3));
    }

    #[test]
    fn thumb_opposition_is_mirror_symmetric_and_clamps_dorsal_hyperextension() {
        let rig = MixamoRig::default();
        let make_hand = |sign: f32, curl_palm: bool| {
            let mut hand = [Point::new(0.0, 0.0, 0.0, 0.95); 21];
            hand[5] = Point::new(sign * 0.09, 0.0, 0.023, 0.95);
            hand[9] = Point::new(sign * 0.095, 0.0, 0.0, 0.95);
            hand[17] = Point::new(sign * 0.081, 0.0, -0.038, 0.95);
            if curl_palm {
                hand[1] = Point::new(sign * 0.025, -0.01, 0.027, 0.95);
                hand[2] = Point::new(sign * 0.055, -0.025, 0.030, 0.95);
                hand[3] = Point::new(sign * 0.070, -0.045, 0.010, 0.95);
                hand[4] = Point::new(sign * 0.075, -0.060, -0.015, 0.95);
            } else {
                // Extreme dorsal hyperextension test: tip points way up dorsally (+Y)
                hand[1] = Point::new(sign * 0.025, 0.01, 0.027, 0.95);
                hand[2] = Point::new(sign * 0.045, 0.07, 0.040, 0.95);
                hand[3] = Point::new(sign * 0.055, 0.11, 0.050, 0.95);
                hand[4] = Point::new(sign * 0.060, 0.14, 0.055, 0.95);
            }
            hand
        };

        let mut left = PoseFrame::neutral(&rig, 0, 0.0, rig.rest[0]);
        let mut right = PoseFrame::neutral(&rig, 0, 0.0, rig.rest[0]);
        apply_hand_landmarks(&make_hand(1.0, true), false, &rig, &mut left, 0.3);
        apply_hand_landmarks(&make_hand(-1.0, true), true, &rig, &mut right, 0.3);

        // Mirrored opposing thumbs must bend palmar-inward symmetrically on Y and Z
        let l_tip_dir = left.world_rotations[bone::L_FINGERS + 2]
            * rig.ends[bone::L_FINGERS + 2].normalize();
        let r_tip_dir = right.world_rotations[bone::R_FINGERS + 2]
            * rig.ends[bone::R_FINGERS + 2].normalize();
        assert!(
            l_tip_dir.y < -0.25 && l_tip_dir.z < 0.1,
            "left thumb failed opposition: {l_tip_dir:?}"
        );
        assert!(
            (l_tip_dir.y - r_tip_dir.y).abs() < 1e-4 && (l_tip_dir.z - r_tip_dir.z).abs() < 1e-4
        );
        assert!((l_tip_dir.x + r_tip_dir.x).abs() < 1e-4);

        // Extreme dorsal hyperextension must remain clamped near neutral rather than snapping upside-down
        let mut hyper = PoseFrame::neutral(&rig, 0, 0.0, rig.rest[0]);
        apply_hand_landmarks(&make_hand(1.0, false), false, &rig, &mut hyper, 0.3);
        let hyper_dir =
            hyper.world_rotations[bone::L_FINGERS] * rig.ends[bone::L_FINGERS].normalize();
        assert!(
            hyper_dir.y < 0.35,
            "thumb CMC hyperextended dorsally: {hyper_dir:?}"
        );
    }

    #[test]
    fn occluded_dip_follows_pip_tendon_coupling_and_deep_curl_does_not_snap_open() {
        let rig = MixamoRig::default();
        let mut hand = [Point::new(0.0, 0.0, 0.0, 0.95); 21];
        hand[5] = Point::new(0.09, 0.0, 0.023, 0.95);
        hand[9] = Point::new(0.095, 0.0, 0.0, 0.95);
        hand[17] = Point::new(0.081, 0.0, -0.038, 0.95);
        // Index PIP bent ~80 deg downward, fingertip landmark 8 occluded (conf 0.0)
        hand[6] = Point::new(0.132, 0.0, 0.023, 0.95);
        hand[7] = Point::new(0.136, -0.026, 0.023, 0.95);
        hand[8] = Point::new(0.15, 0.05, 0.023, 0.0);

        let mut frame = PoseFrame::neutral(&rig, 0, 0.0, rig.rest[0]);
        apply_hand_landmarks(&hand, false, &rig, &mut frame, 0.3);
        // DIP must inherit coupled flexion from PIP even when tip confidence is 0
        assert!(frame.local_rotations[bone::L_FINGERS + 5] != Mat3::IDENTITY);
        assert!(frame.world_rotations[bone::L_FINGERS + 5].x_axis.y < -0.5);

        // Test deep-curl atan2 wrap-around (-160° local angle relative to PIP) stays flexed, not clamped to 0°
        hand[8] = Point::new(0.115, -0.005, 0.023, 0.95);
        let mut curled = PoseFrame::neutral(&rig, 0, 0.0, rig.rest[0]);
        apply_hand_landmarks(&hand, false, &rig, &mut curled, 0.3);
        let angle_pip_to_dip = curled.world_rotations[bone::L_FINGERS + 4]
            .x_axis
            .dot(curled.world_rotations[bone::L_FINGERS + 5].x_axis)
            .clamp(-1.0, 1.0)
            .acos();
        assert!(
            angle_pip_to_dip > 0.6,
            "deeply curled DIP snapped open ({angle_pip_to_dip} rad)"
        );
    }

    #[test]
    fn accept_caps_single_frame_wrist_reacquisition_snap() {
        let rig = MixamoRig::default();
        let mut cache = HandRotationCache::default();
        let mut f0 = PoseFrame::neutral(&rig, 0, 0.0, rig.rest[0]);
        cache.record(false, &f0);

        // Sudden 150-degree wrist flip 1/60s later must be rate-limited cleanly.
        f0.timestamp = 1.0 / 60.0;
        f0.local_rotations[bone::L_HAND] = Mat3::from_rotation_x(150.0_f32.to_radians());
        f0.update_fk(&rig);
        cache.accept(false, &rig, &mut f0);

        let tr = f0.local_rotations[bone::L_HAND].x_axis.x
            + f0.local_rotations[bone::L_HAND].y_axis.y
            + f0.local_rotations[bone::L_HAND].z_axis.z;
        let step_deg = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(step_deg <= 15.5, "wrist snapped by {step_deg} deg");
    }

    #[test]
    fn accept_smooths_initial_post_idle_hand_acquisition() {
        let rig = MixamoRig::default();
        let mut cache = HandRotationCache::default();
        let mut f = PoseFrame::neutral(&rig, 3, 3.0 / 60.0, rig.rest[0]);
        f.local_rotations[bone::R_HAND] = Mat3::from_rotation_x(110.0_f32.to_radians());
        f.update_fk(&rig);
        cache.accept(true, &rig, &mut f);

        let tr = f.local_rotations[bone::R_HAND].x_axis.x
            + f.local_rotations[bone::R_HAND].y_axis.y
            + f.local_rotations[bone::R_HAND].z_axis.z;
        let step_deg = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            step_deg < 20.0,
            "first post-idle hand acquisition snapped by {step_deg} deg"
        );
    }
}
