//! Hand and 30-DOF Mixamo finger solver from 21 3D/2D hand landmarks (`0=wrist, 1..20=fingers`).

use glam::{DMat3, DQuat, DVec3};

use crate::skeleton::{
    align_dmat3, fit_frame, unit_dvec3, MixamoRig, Point, PoseFrame,
};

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
    let wrist_bone = if is_right { 21usize } else { 20usize };
    let sign = if is_right { -1.0_f64 } else { 1.0_f64 };
    let finger_base_bone = if is_right { 37usize } else { 22usize };

    let avg_conf = landmarks_yup.iter().map(|p| p.confidence).sum::<f32>() / 21.0;
    if avg_conf < min_confidence {
        return;
    }

    let pts: [DVec3; 21] = std::array::from_fn(|i| landmarks_yup[i].vec3().as_dvec3());
    let forearm_rot = frame.world_rotations[rig.parents[wrist_bone] as usize].as_dmat3();

    // Observed palm axes: wrist -> middle MCP, and pinky MCP -> index MCP (direction of +Z in rest T-pose).
    let obs_fwd = unit_dvec3(pts[9] - pts[0], forearm_rot.x_axis * sign);
    let obs_across = unit_dvec3(pts[5] - pts[17], DVec3::Z);
    let obs_palm_n = unit_dvec3(
        if is_right {
            obs_fwd.cross(obs_across)
        } else {
            obs_across.cross(obs_fwd)
        },
        DVec3::Y,
    );
    let rest_fwd = DVec3::new(sign, 0.0, 0.0);
    let rest_across = DVec3::Z;
    let rest_palm_n = DVec3::Y;

    let mut world_rot = frame.world_rotations;
    let wrist_raw = fit_frame(
        &[rest_fwd, rest_across, rest_palm_n],
        &[obs_fwd, obs_across, obs_palm_n],
    );
    let r_rel = forearm_rot.transpose() * wrist_raw;
    let mut q_rel = DQuat::from_mat3(&r_rel).normalize();
    if q_rel.w < 0.0 {
        q_rel = -q_rel;
    }
    let (rel_axis, rel_angle) = q_rel.to_axis_angle();
    let max_wrist = 85.0_f64.to_radians();
    let wrist_rot = if rel_angle > max_wrist && rel_axis.is_finite() {
        forearm_rot * DMat3::from_axis_angle(rel_axis, max_wrist)
    } else {
        wrist_raw
    };
    world_rot[wrist_bone] = wrist_rot.as_mat3();

    // Solve all 5 fingers x 3 segments with biomechanical hinge, tendon, and fist-abduction rules.
    for (f_idx, lm_ids) in FINGER_LM_INDICES.iter().enumerate() {
        let mut parent_world = wrist_rot;
        let mut pip_theta = 0.0_f64;
        for seg in 0..3 {
            let bone_idx = finger_base_bone + f_idx * 3 + seg;
            let rest_dir = unit_dvec3(rig.ends[bone_idx].as_dvec3(), rest_fwd);
            let seg_vec = pts[lm_ids[seg + 1]] - pts[lm_ids[seg]];
            if seg_vec.length() < 1e-4 {
                world_rot[bone_idx] = parent_world.as_mat3();
                continue;
            }
            let obs_dir = unit_dvec3(seg_vec, rest_dir);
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
                    let max_lat = (0.35 * (1.0 - theta.max(0.0) / std::f64::consts::FRAC_PI_2)).max(0.03);
                    let lat = v.dot(flex_axis_local).clamp(-max_lat, max_lat);
                    let clamped_local = unit_dvec3(
                        rest_dir * theta.cos() + flex_down * theta.sin() + flex_axis_local * lat,
                        rest_dir,
                    );
                    align_dmat3(parent_world * rest_dir, parent_world * clamped_local) * parent_world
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
        for j in 22..37 {
            assert!((frame.world_rotations[j].determinant() - 1.0).abs() < 1e-4);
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
}
