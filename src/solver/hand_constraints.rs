//! Hand and 30-DOF Mixamo finger solver from 21 3D/2D hand landmarks (`0=wrist, 1..20=fingers`).

use glam::{DMat3, DVec3, Mat3, Quat};

use crate::skeleton::{align_dmat3, unit_dvec3, MixamoRig, Point, PoseFrame};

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
    let wrist_bone = if is_right { 21usize } else { 20usize };
    let sign = if is_right { -1.0_f64 } else { 1.0_f64 };
    let finger_base_bone = if is_right { 37usize } else { 22usize };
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
            let roll = forward.dot(from.cross(lateral)).atan2(from.dot(lateral));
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
                world_rot[bone_idx] = parent_world.as_mat3();
                continue;
            };
            let seg_world = if f_idx == 0 {
                // Thumb CMC/MCP/IP retains 3-DOF opposition with 75° max rotation guard per phalanx.
                let expected_dir = unit_dvec3(parent_world * rest_dir, DVec3::X);
                let axis = expected_dir.cross(obs_dir);
                let ang = expected_dir.dot(obs_dir).clamp(-1.0, 1.0).acos();
                let max_ang = 75.0_f64.to_radians();
                if axis.length_squared() > 1e-8 && ang > max_ang {
                    DMat3::from_axis_angle(axis.normalize(), max_ang) * parent_world
                } else {
                    align_dmat3(expected_dir, obs_dir) * parent_world
                }
            } else {
                // Finger local frame in parent_world: forward = rest_dir, palmar down = -rest_palm_n, flex axis = cross.
                let flex_down = -rest_palm_n;
                let flex_axis_local = unit_dvec3(rest_dir.cross(flex_down), rest_across * -sign);
                let v = parent_world.transpose() * obs_dir;
                let raw_theta = v.dot(flex_down).atan2(v.dot(rest_dir));
                if seg == 0 {
                    // MCP: clamp flexion [-15°, 95°] and shrink lateral abduction as fist closes.
                    let theta = raw_theta.clamp(-0.26, 1.66);
                    let max_lat =
                        (0.35 * (1.0 - theta.max(0.0) / std::f64::consts::FRAC_PI_2)).max(0.03);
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
        std::array::from_fn(|i| match (is_right, i) {
            (false, 0) => 20,
            (true, 0) => 21,
            (false, _) => 21 + i,
            (true, _) => 36 + i,
        })
    }

    pub fn record(&mut self, is_right: bool, frame: &PoseFrame) {
        self.sides[usize::from(is_right)] = Some(HandHistory {
            output: Self::indices(is_right).map(|i| frame.local_rotations[i]),
            timestamp: frame.timestamp,
            last_seen: frame.timestamp,
        });
    }

    pub(crate) fn accept(&mut self, is_right: bool, rig: &MixamoRig, frame: &mut PoseFrame) {
        if let Some(prev) = &self.sides[usize::from(is_right)] {
            let dt = frame.timestamp - prev.timestamp;
            if (0.0..=0.25).contains(&dt) {
                for (i, j) in Self::indices(is_right).into_iter().enumerate() {
                    let tau = if i == 0 { 0.075 } else { 0.050 };
                    let alpha = (1.0 - (-dt / tau).exp()) as f32;
                    frame.local_rotations[j] =
                        smooth_rotation(prev.output[i], frame.local_rotations[j], alpha);
                }
                frame.update_fk(rig);
            }
        }
        self.record(is_right, frame);
    }

    pub fn apply_decay(&mut self, is_right: bool, rig: &MixamoRig, frame: &mut PoseFrame) {
        let slot = &mut self.sides[usize::from(is_right)];
        let Some(history) = slot else {
            return;
        };
        let dt = frame.timestamp - history.timestamp;
        if !(0.0..=0.25).contains(&dt) || frame.timestamp - history.last_seen >= 0.65 {
            *slot = None;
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
        for rotation in &frame.world_rotations[22..37] {
            assert!((rotation.determinant() - 1.0).abs() < 1e-4);
        }
        // Index fingertip must curl downward compared to neutral T-pose
        assert!(frame.local_rotations[26] != Mat3::IDENTITY);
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
        // Bone 25 = LeftHandIndex1 (MCP), 26 = LeftHandIndex2 (PIP), 27 = LeftHandIndex3 (DIP)
        // DIP must NOT hyperextend upward (y-component of its forward +X axis must be <= 0)
        assert!(frame.world_rotations[27].x_axis.y <= 1e-4);
        assert!(frame.world_rotations[27].x_axis.y < -0.2);
    }

    #[test]
    fn palm_roll_does_not_bend_the_wrist_and_planar_input_cannot_infer_roll() {
        let rig = MixamoRig::default();
        for (is_right, sign, wrist) in [(false, 1.0_f32, 20), (true, -1.0, 21)] {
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
        frame.local_rotations[20] = Mat3::from_rotation_x(1.2);
        frame.update_fk(&rig);
        cache.record(false, &frame);

        let mut prev_rot = frame.local_rotations[20];
        for step in 1..=42 {
            let mut f =
                PoseFrame::neutral(&rig, step, step as f64 / 60.0, Vec3::new(0.0, 0.94, 0.0));
            cache.apply_decay(false, &rig, &mut f);
            let tr = prev_rot.x_axis.dot(f.local_rotations[20].x_axis)
                + prev_rot.y_axis.dot(f.local_rotations[20].y_axis)
                + prev_rot.z_axis.dot(f.local_rotations[20].z_axis);
            let step_deg = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos().to_degrees();
            assert!(step_deg < 10.0, "step {step} snapped by {step_deg} deg");
            prev_rot = f.local_rotations[20];
        }
        assert!(prev_rot.abs_diff_eq(Mat3::IDENTITY, 1e-3));
    }
}
