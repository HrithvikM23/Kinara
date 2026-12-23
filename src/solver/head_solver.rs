//! Anatomical 3D head & neck orientation solver for 2D keypoints (COCO-17 / WholeBody-133)
//! and 3D MediaPipe FaceMesh-478 landmarks.

use glam::{DMat3, DQuat, DVec2, DVec3, EulerRot, Mat3};

use crate::skeleton::{bone, fit_frame, unit_dvec3, MixamoRig, Point, PoseFrame};

/// Anatomical cervical/head ROM limits relative to Spine2 (radians).
const MAX_YAW_RAD: f64 = 80.0_f64.to_radians();
const MIN_PITCH_RAD: f64 = -55.0_f64.to_radians(); // look up
const MAX_PITCH_RAD: f64 = 60.0_f64.to_radians(); // look down
const MAX_ROLL_RAD: f64 = 40.0_f64.to_radians();

/// Clamps raw world head rotation against `r_thorax` (Spine2) and splits across Neck (45%) and Head (100%).
pub fn clamp_head_and_split_neck(r_thorax: DMat3, r_head_raw: DMat3) -> (DMat3, DMat3) {
    let r_rel = r_thorax.transpose() * r_head_raw;
    let (yaw, pitch, roll) = r_rel.to_euler(EulerRot::YXZ);
    let yaw = yaw.clamp(-MAX_YAW_RAD, MAX_YAW_RAD);
    let pitch = pitch.clamp(MIN_PITCH_RAD, MAX_PITCH_RAD);
    let roll = roll.clamp(-MAX_ROLL_RAD, MAX_ROLL_RAD);
    let r_head_world = r_thorax * DMat3::from_euler(EulerRot::YXZ, yaw, pitch, roll);

    let q_thorax = DQuat::from_mat3(&r_thorax);
    let mut q_head = DQuat::from_mat3(&r_head_world);
    if q_thorax.dot(q_head) < 0.0 {
        q_head = -q_head;
    }
    let r_neck = DMat3::from_quat(q_thorax.slerp(q_head, 0.45));
    (r_neck, r_head_world)
}

/// Recovers 3D `(Neck, Head)` world rotations from 2D COCO-17 keypoints (+ optional 68 WholeBody face landmarks).
pub fn solve_head_from_2d(
    kpts17: &[Point; 17],
    face68: Option<&[Point; 68]>,
    r_thorax: DMat3,
) -> (DMat3, DMat3) {
    let nose = kpts17[0];
    let l_eye = kpts17[1];
    let r_eye = kpts17[2];
    let l_ear = kpts17[3];
    let r_ear = kpts17[4];

    let sh_span = ((kpts17[5].x - kpts17[6].x).hypot(kpts17[5].y - kpts17[6].y) as f64).max(16.0);
    let torso_px = if kpts17[11].confidence > 0.15 && kpts17[12].confidence > 0.15 {
        let sx = 0.5 * (kpts17[5].x + kpts17[6].x) as f64;
        let sy = 0.5 * (kpts17[5].y + kpts17[6].y) as f64;
        let hx = 0.5 * (kpts17[11].x + kpts17[12].x) as f64;
        let hy = 0.5 * (kpts17[11].y + kpts17[12].y) as f64;
        (sx - hx).hypot(sy - hy)
    } else {
        0.0
    };
    let scale_span = sh_span.max(torso_px * 0.72);
    let valid = |p: Point| p.confidence > 0.15 && p.x.is_finite() && p.y.is_finite();
    let eyes_ok = valid(l_eye) && valid(r_eye);
    let ears_ok = valid(l_ear) && valid(r_ear);
    let nose_ok = valid(nose);

    let (p_left, p_right) = if eyes_ok {
        (
            DVec2::new(l_eye.x as f64, l_eye.y as f64),
            DVec2::new(r_eye.x as f64, r_eye.y as f64),
        )
    } else if ears_ok {
        (
            DVec2::new(l_ear.x as f64, l_ear.y as f64),
            DVec2::new(r_ear.x as f64, r_ear.y as f64),
        )
    } else {
        return clamp_head_and_split_neck(r_thorax, r_thorax);
    };

    let eye_vec_img = p_left - p_right;
    let raw_span = eye_vec_img.length();
    if raw_span < 2.0 {
        return clamp_head_and_split_neck(r_thorax, r_thorax);
    }

    // 1. Roll relative to thorax frontal plane
    let eye_vec_yup = DVec3::new(eye_vec_img.x, -eye_vec_img.y, 0.0);
    let roll = if raw_span >= 4.0 {
        let lx = eye_vec_yup.dot(r_thorax * DVec3::X);
        let ly = eye_vec_yup.dot(r_thorax * DVec3::Y);
        if lx > 0.0 {
            ly.atan2(lx)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let eye_mid = (p_left + p_right) * 0.5;
    let eye_dir = eye_vec_img / raw_span;
    let down_dir = DVec2::new(-eye_dir.y, eye_dir.x);

    // Floor inter-ocular distance with shoulder/torso-derived scale so profile views don't blow up yaw
    let iod = raw_span.max(scale_span * (if eyes_ok { 0.18 } else { 0.35 }));
    let nose_2d = DVec2::new(nose.x as f64, nose.y as f64);
    let nose_off = nose_2d - eye_mid;

    // A nose offset is measured in the camera, not relative to the thorax.
    // For a roughly frontal face under weak perspective, offset / eye span
    // varies like tan(camera yaw). This is a shape prior, not recovered depth.
    // Trust the torso instead when the eye line is reversed or severely foreshortened.
    let torso_yaw = r_thorax.z_axis.x.atan2(r_thorax.z_axis.z);
    let yaw_delta = if nose_ok && eye_dir.x > 0.0 && torso_yaw.abs() < std::f64::consts::FRAC_PI_2 {
        let camera_yaw = nose_off.dot(eye_dir).atan2(0.85 * iod);
        let reliability = (raw_span / iod).powi(2);
        reliability * (camera_yaw - torso_yaw)
    } else {
        0.0
    };

    // 3. Pitch from vertical nose offset relative to eye-chin (or 1.6 * IOD) face height
    let pitch = if nose_ok {
        let chin_opt = face68.and_then(|f| {
            let c = f[8];
            valid(c).then(|| DVec2::new(c.x as f64, c.y as f64))
        });
        let vert_ratio = if let Some(chin) = chin_opt {
            let face_vec = chin - eye_mid;
            let face_h = face_vec.length().max(iod * 1.2);
            let face_down = face_vec / face_h;
            (nose_off.dot(face_down) / face_h) - 0.32
        } else {
            let face_h = 1.6 * iod;
            (nose_off.dot(down_dir) / face_h) - 0.18
        };
        vert_ratio.clamp(-0.85, 0.85).asin()
    } else {
        0.0
    };

    let r_head_raw = DMat3::from_rotation_y(yaw_delta)
        * r_thorax
        * DMat3::from_euler(EulerRot::YXZ, 0.0, pitch, roll);
    clamp_head_and_split_neck(r_thorax, r_head_raw)
}

/// Computes 3D head orientation from MediaPipe FaceMesh-478 landmarks and updates Neck (12) and Head (15).
pub fn apply_head_from_facemesh(pts: &[[f32; 3]], rig: &MixamoRig, frame: &mut PoseFrame) {
    if pts.len() < 468 {
        return;
    }
    let to_yup = |idx: usize| -> DVec3 {
        let p = pts[idx];
        DVec3::new(p[0] as f64, -(p[1] as f64), -(p[2] as f64))
    };

    let head_left_raw = to_yup(454) - to_yup(234);
    let head_up_raw = to_yup(10) - to_yup(152);
    if !head_left_raw.is_finite()
        || !head_up_raw.is_finite()
        || head_left_raw.length() < 1e-4
        || head_up_raw.length() < 1e-4
    {
        return;
    }

    let head_left = unit_dvec3(head_left_raw, DVec3::X);
    let head_up_approx = unit_dvec3(head_up_raw, DVec3::Y);
    let cross = head_left.cross(head_up_approx);
    let r_thorax = frame.world_rotations[bone::SPINE5].as_dmat3();
    let (r_neck, r_head) = if cross.length() < 1e-4 {
        clamp_head_and_split_neck(r_thorax, r_thorax)
    } else {
        let head_fwd = cross.normalize();
        let head_up = unit_dvec3(head_fwd.cross(head_left), DVec3::Y);
        let r_head_raw = fit_frame(
            &[DVec3::X, DVec3::Y, DVec3::Z],
            &[head_left, head_up, head_fwd],
        );
        clamp_head_and_split_neck(r_thorax, r_head_raw)
    };

    frame.local_rotations[bone::NECK] = (r_thorax.transpose() * r_neck).as_mat3();
    frame.local_rotations[bone::HEAD] = (r_neck.transpose() * r_head).as_mat3();
    frame.update_fk(rig);
}

/// Drives the 100 standard face bones (`FACE_START..BONE_COUNT`) from geometric facial blendshapes and updates FK.
pub fn apply_face_bones_from_blendshapes(
    shapes: &[(String, f32)],
    rig: &MixamoRig,
    frame: &mut PoseFrame,
) {
    if shapes.is_empty() {
        return;
    }
    const F: usize = bone::FACE_START - 52;
    let get = |name: &str| -> f32 {
        shapes
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| {
                if v.is_finite() {
                    v.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0)
    };
    let rot_deg = |yaw_deg: f32, pitch_deg: f32, roll_deg: f32| -> Mat3 {
        Mat3::from_euler(
            EulerRot::YXZ,
            yaw_deg.to_radians(),
            pitch_deg.to_radians(),
            roll_deg.to_radians(),
        )
    };

    let jaw_open = get("jawOpen");
    let jaw_lat = get("jawLeft") - get("jawRight");
    let smile_l = get("mouthSmileLeft");
    let smile_r = get("mouthSmileRight");
    let frown_l = get("mouthFrownLeft");
    let frown_r = get("mouthFrownRight");
    let pucker = get("mouthPucker");
    let funnel = get("mouthFunnel");
    let brow_in = get("browInnerUp");
    let brow_out_l = get("browOuterUpLeft");
    let brow_out_r = get("browOuterUpRight");
    let brow_dn_l = get("browDownLeft");
    let brow_dn_r = get("browDownRight");
    let cheek_l = get("cheekSquintLeft");
    let cheek_r = get("cheekSquintRight");
    let sneer_l = get("noseSneerLeft");
    let sneer_r = get("noseSneerRight");
    let squint_l = get("eyeSquintLeft");
    let squint_r = get("eyeSquintRight");

    // 52..58: Jaw & Chin
    frame.local_rotations[F + 52] = rot_deg(jaw_lat * 8.0, jaw_open * 28.0, 0.0);
    frame.local_rotations[F + 53] = rot_deg(jaw_lat * 3.0, -pucker * 6.0 + jaw_open * 4.0, 0.0);
    frame.local_rotations[F + 54] = rot_deg(jaw_lat * 3.0, -pucker * 5.0 + smile_l * 3.0, 0.0);
    frame.local_rotations[F + 55] = rot_deg(jaw_lat * 3.0, -pucker * 5.0 + smile_r * 3.0, 0.0);
    frame.local_rotations[F + 56] = rot_deg(jaw_lat * 4.0, jaw_open * 6.0, 0.0);
    frame.local_rotations[F + 57] = rot_deg(jaw_lat * 4.0, jaw_open * 6.0, 0.0);

    // 58..60: Eyes (gaze)
    frame.local_rotations[F + 58] = rot_deg(
        (get("eyeLookOutLeft") - get("eyeLookInLeft")) * 25.0,
        (get("eyeLookDownLeft") - get("eyeLookUpLeft")) * 22.0,
        0.0,
    );
    frame.local_rotations[F + 59] = rot_deg(
        (get("eyeLookInRight") - get("eyeLookOutRight")) * 25.0,
        (get("eyeLookDownRight") - get("eyeLookUpRight")) * 22.0,
        0.0,
    );

    // 60..76: Upper & Lower Eyelids (8 per eye: inner/mid/outer/corner)
    for (base, blink, wide, squint) in [
        (F + 60, get("eyeBlinkLeft"), get("eyeWideLeft"), squint_l),
        (F + 68, get("eyeBlinkRight"), get("eyeWideRight"), squint_r),
    ] {
        let up_pitch = blink * 38.0 + squint * 10.0 - wide * 18.0;
        let lo_pitch = -(blink * 10.0 + squint * 16.0 - wide * 6.0);
        for (i, w) in [0.75_f32, 1.0, 0.75, 0.45].into_iter().enumerate() {
            frame.local_rotations[base + i] = rot_deg(0.0, up_pitch * w, 0.0);
            frame.local_rotations[base + 4 + i] = rot_deg(0.0, lo_pitch * w, 0.0);
        }
    }

    // 76..90: Eyebrows (5 main + 2 ridge per side)
    for (base, sign, out_up, dn) in [
        (F + 76, 1.0_f32, brow_out_l, brow_dn_l),
        (F + 83, -1.0_f32, brow_out_r, brow_dn_r),
    ] {
        for (i, &(w_in, w_out)) in [
            (1.0_f32, 0.0),
            (0.75, 0.25),
            (0.45, 0.65),
            (0.15, 0.90),
            (0.0, 1.0),
            (0.8, 0.1),
            (0.1, 0.8),
        ]
        .iter()
        .enumerate()
        {
            let pitch = -(brow_in * w_in + out_up * w_out) * 18.0 + dn * 15.0;
            let roll = sign * (brow_in * w_in - out_up * w_out) * 8.0;
            frame.local_rotations[base + i] = rot_deg(0.0, pitch, roll);
        }
    }

    // 90..102: Nose & Nasolabial
    let sneer_avg = 0.5 * (sneer_l + sneer_r);
    frame.local_rotations[F + 90] = rot_deg(0.0, -sneer_avg * 4.0, 0.0);
    frame.local_rotations[F + 91] = rot_deg(0.0, -sneer_avg * 6.0, 0.0);
    frame.local_rotations[F + 92] = rot_deg(0.0, -sneer_avg * 8.0, 0.0);
    frame.local_rotations[F + 93] = rot_deg(0.0, -funnel * 6.0, 0.0);
    frame.local_rotations[F + 94] = rot_deg(sneer_l * 4.0, -sneer_l * 8.0, 0.0);
    frame.local_rotations[F + 95] = rot_deg(-sneer_r * 4.0, -sneer_r * 8.0, 0.0);
    frame.local_rotations[F + 96] = rot_deg(sneer_l * 10.0, -sneer_l * 14.0, 0.0);
    frame.local_rotations[F + 97] = rot_deg(-sneer_r * 10.0, -sneer_r * 14.0, 0.0);
    frame.local_rotations[F + 98] = rot_deg(sneer_l * 8.0, -sneer_l * 10.0, 0.0);
    frame.local_rotations[F + 99] = rot_deg(-sneer_r * 8.0, -sneer_r * 10.0, 0.0);
    frame.local_rotations[F + 100] = rot_deg(smile_l * 8.0, -(smile_l + sneer_l) * 10.0, 0.0);
    frame.local_rotations[F + 101] = rot_deg(-smile_r * 8.0, -(smile_r + sneer_r) * 10.0, 0.0);

    // 102..114: Cheeks (6 per side: upper, mid, lower, puff, cheekbone, hollow)
    for (base, sign, ch, sm) in [
        (F + 102, 1.0_f32, cheek_l, smile_l),
        (F + 108, -1.0_f32, cheek_r, smile_r),
    ] {
        frame.local_rotations[base] = rot_deg(0.0, -ch * 16.0, 0.0);
        frame.local_rotations[base + 1] = rot_deg(sign * sm * 6.0, -(ch * 12.0 + sm * 8.0), 0.0);
        frame.local_rotations[base + 2] = rot_deg(sign * sm * 8.0, -sm * 10.0, 0.0);
        frame.local_rotations[base + 3] = rot_deg(sign * pucker * 8.0, 0.0, 0.0);
        frame.local_rotations[base + 4] = rot_deg(0.0, -ch * 12.0, 0.0);
        frame.local_rotations[base + 5] = rot_deg(sign * sm * 5.0, pucker * 6.0, 0.0);
    }

    // 114..124: Upper Lip & Philtrum
    frame.local_rotations[F + 114] = rot_deg(0.0, -funnel * 18.0 - sneer_avg * 10.0, 0.0);
    frame.local_rotations[F + 115] = rot_deg(smile_l * 4.0, -funnel * 15.0 - smile_l * 6.0, 0.0);
    frame.local_rotations[F + 116] = rot_deg(smile_l * 7.0, -funnel * 12.0 - smile_l * 9.0, 0.0);
    frame.local_rotations[F + 117] = rot_deg(smile_l * 10.0, -funnel * 10.0 - smile_l * 12.0, 0.0);
    frame.local_rotations[F + 118] = rot_deg(-smile_r * 4.0, -funnel * 15.0 - smile_r * 6.0, 0.0);
    frame.local_rotations[F + 119] = rot_deg(-smile_r * 7.0, -funnel * 12.0 - smile_r * 9.0, 0.0);
    frame.local_rotations[F + 120] = rot_deg(-smile_r * 10.0, -funnel * 10.0 - smile_r * 12.0, 0.0);
    frame.local_rotations[F + 121] = rot_deg(0.0, -sneer_l * 10.0 - pucker * 8.0, 0.0);
    frame.local_rotations[F + 122] = rot_deg(0.0, -sneer_r * 10.0 - pucker * 8.0, 0.0);
    frame.local_rotations[F + 123] = rot_deg(0.0, -funnel * 14.0 - pucker * 6.0, 0.0);

    // 124..135: Lower Lip (parented to Jaw) & Mouth Corners / Dimples
    frame.local_rotations[F + 124] = rot_deg(0.0, funnel * 18.0 + pucker * 12.0, 0.0);
    frame.local_rotations[F + 125] = rot_deg(smile_l * 4.0, funnel * 15.0 + pucker * 10.0, 0.0);
    frame.local_rotations[F + 126] = rot_deg(smile_l * 6.0, funnel * 12.0 + pucker * 9.0, 0.0);
    frame.local_rotations[F + 127] = rot_deg(smile_l * 8.0, funnel * 10.0 + pucker * 8.0, 0.0);
    frame.local_rotations[F + 128] = rot_deg(-smile_r * 4.0, funnel * 15.0 + pucker * 10.0, 0.0);
    frame.local_rotations[F + 129] = rot_deg(-smile_r * 6.0, funnel * 12.0 + pucker * 9.0, 0.0);
    frame.local_rotations[F + 130] = rot_deg(-smile_r * 8.0, funnel * 10.0 + pucker * 8.0, 0.0);
    frame.local_rotations[F + 131] = rot_deg(
        smile_l * 15.0 - pucker * 20.0,
        frown_l * 18.0 - smile_l * 20.0,
        0.0,
    );
    frame.local_rotations[F + 132] = rot_deg(
        -smile_r * 15.0 + pucker * 20.0,
        frown_r * 18.0 - smile_r * 20.0,
        0.0,
    );
    frame.local_rotations[F + 133] = rot_deg(smile_l * 10.0, -smile_l * 10.0, 0.0);
    frame.local_rotations[F + 134] = rot_deg(-smile_r * 10.0, -smile_r * 10.0, 0.0);

    // 135..152: Squint, Forehead, Masseter, Temples & Jawline
    frame.local_rotations[F + 135] = rot_deg(0.0, -squint_l * 12.0, 0.0);
    frame.local_rotations[F + 136] = rot_deg(0.0, -(squint_l + cheek_l) * 8.0, 0.0);
    frame.local_rotations[F + 137] = rot_deg(0.0, -squint_r * 12.0, 0.0);
    frame.local_rotations[F + 138] = rot_deg(0.0, -(squint_r + cheek_r) * 8.0, 0.0);
    frame.local_rotations[F + 139] = rot_deg(0.0, -brow_in * 10.0, 0.0);
    frame.local_rotations[F + 140] = rot_deg(0.0, -brow_in * 10.0 + brow_dn_l * 8.0, 0.0);
    frame.local_rotations[F + 141] = rot_deg(0.0, -(brow_in + brow_out_l) * 5.0 + brow_dn_l * 7.0, 0.0);
    frame.local_rotations[F + 142] = rot_deg(0.0, -brow_out_l * 10.0 + brow_dn_l * 6.0, 0.0);
    frame.local_rotations[F + 143] = rot_deg(0.0, -brow_in * 10.0 + brow_dn_r * 8.0, 0.0);
    frame.local_rotations[F + 144] = rot_deg(0.0, -(brow_in + brow_out_r) * 5.0 + brow_dn_r * 7.0, 0.0);
    frame.local_rotations[F + 145] = rot_deg(0.0, -brow_out_r * 10.0 + brow_dn_r * 6.0, 0.0);
    frame.local_rotations[F + 146] = rot_deg(0.0, jaw_open * 8.0, 0.0);
    frame.local_rotations[F + 147] = rot_deg(0.0, jaw_open * 8.0, 0.0);
    frame.local_rotations[F + 148] = rot_deg(0.0, -brow_out_l * 4.0, 0.0);
    frame.local_rotations[F + 149] = rot_deg(0.0, -brow_out_r * 4.0, 0.0);
    frame.local_rotations[F + 150] = rot_deg(jaw_lat * 3.0, jaw_open * 5.0, 0.0);
    frame.local_rotations[F + 151] = rot_deg(jaw_lat * 3.0, jaw_open * 5.0, 0.0);

    frame.update_fk(rig);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn neutral_coco_face() -> [Point; 17] {
        let mut k = [Point::new(320.0, 200.0, 0.0, 0.95); 17];
        k[0] = Point::new(320.0, 108.0, 0.0, 0.95); // Nose
        k[1] = Point::new(340.0, 95.0, 0.0, 0.95); // LeftEye (+x on screen)
        k[2] = Point::new(300.0, 95.0, 0.0, 0.95); // RightEye
        k[3] = Point::new(365.0, 100.0, 0.0, 0.95); // LeftEar
        k[4] = Point::new(275.0, 100.0, 0.0, 0.95); // RightEar
        k[5] = Point::new(400.0, 180.0, 0.0, 0.95); // L shoulder
        k[6] = Point::new(240.0, 180.0, 0.0, 0.95); // R shoulder
        k
    }

    #[test]
    fn test_solve_head_from_2d_yaw_pitch_roll() {
        let mut k = neutral_coco_face();
        // Turn head left (+x nose offset -> positive yaw around +Y)
        k[0].x = 345.0;
        let (_neck, head_yaw) = solve_head_from_2d(&k, None, DMat3::IDENTITY);
        let (yaw, _, _) = head_yaw.to_euler(EulerRot::YXZ);
        assert!(yaw > 0.3, "expected positive yaw, got {yaw}");

        // Look down (+y nose offset -> positive pitch around +X)
        let mut k_pitch = neutral_coco_face();
        k_pitch[0].y = 135.0;
        let (_, head_pitch) = solve_head_from_2d(&k_pitch, None, DMat3::IDENTITY);
        let (_, pitch, _) = head_pitch.to_euler(EulerRot::YXZ);
        assert!(pitch > 0.2, "expected positive pitch down, got {pitch}");

        // Tilt head left (LeftEye higher -> smaller y -> positive roll around +Z)
        let mut k_roll = neutral_coco_face();
        k_roll[1].y = 80.0;
        k_roll[2].y = 110.0;
        let (_, head_roll) = solve_head_from_2d(&k_roll, None, DMat3::IDENTITY);
        let (_, _, roll) = head_roll.to_euler(EulerRot::YXZ);
        assert!(roll > 0.4, "expected positive roll, got {roll}");
    }

    #[test]
    fn camera_yaw_is_not_added_twice_to_rigid_torso_turns() {
        for (torso_deg, head_deg) in [
            (45.0_f64, 45.0_f64),
            (-45.0, -45.0),
            (30.0, 10.0),
            (0.0, -35.0),
        ] {
            let yaw = head_deg.to_radians();
            let mut k = neutral_coco_face();
            k[1].x = (320.0 + 20.0 * yaw.cos()) as f32;
            k[2].x = (320.0 - 20.0 * yaw.cos()) as f32;
            k[0].x = (320.0 + 34.0 * yaw.sin()) as f32;
            let torso = DMat3::from_rotation_y(torso_deg.to_radians());
            let (_, head) = solve_head_from_2d(&k, None, torso);
            let actual = head.z_axis.x.atan2(head.z_axis.z);
            assert!(
                (actual - yaw).abs() < 0.02,
                "torso={torso_deg}, expected={head_deg}, got={}",
                actual.to_degrees()
            );
        }
    }

    #[test]
    fn test_rom_clamping_blocks_180_spin() {
        let extreme = DMat3::from_euler(EulerRot::YXZ, 2.8, 2.0, 1.5);
        let (_neck, head) = clamp_head_and_split_neck(DMat3::IDENTITY, extreme);
        let (yaw, pitch, roll) = head.to_euler(EulerRot::YXZ);
        assert!(yaw.abs() <= MAX_YAW_RAD + 1e-4);
        assert!((MIN_PITCH_RAD - 1e-4..=MAX_PITCH_RAD + 1e-4).contains(&pitch));
        assert!(roll.abs() <= MAX_ROLL_RAD + 1e-4);
    }

    #[test]
    fn test_apply_head_from_facemesh_updates_neck_and_head() {
        let rig = MixamoRig::default();
        let mut frame = PoseFrame::neutral(&rig, 0, 0.0, glam::Vec3::new(0.0, 0.94, 0.0));
        let mut pts = vec![[0.5_f32, 0.5, 0.0]; 478];
        // Yawed left ~30 deg in 256-normalized crop (Y-down, Z-into-screen)
        pts[234] = [0.25, 0.5, -0.15];
        pts[454] = [0.75, 0.5, 0.15];
        pts[10] = [0.5, 0.2, 0.0];
        pts[152] = [0.5, 0.8, 0.0];

        apply_head_from_facemesh(&pts, &rig, &mut frame);
        let head_fwd = frame.world_rotations[bone::HEAD] * glam::Vec3::Z;
        assert!(
            head_fwd.x > 0.3,
            "expected head_fwd.x > 0.3, got {:?}",
            head_fwd
        );
        assert!((frame.world_rotations[bone::HEAD].determinant() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_apply_face_bones_from_blendshapes_drives_jaw_and_eyelids() {
        let rig = MixamoRig::default();
        let mut frame = PoseFrame::neutral(&rig, 0, 0.0, glam::Vec3::new(0.0, 0.94, 0.0));
        let shapes = vec![
            ("jawOpen".to_string(), 0.8),
            ("eyeBlinkLeft".to_string(), 1.0),
            ("mouthSmileRight".to_string(), 0.7),
        ];
        apply_face_bones_from_blendshapes(&shapes, &rig, &mut frame);
        // Jaw (+0), LeftUpperLidMid (+9), RightLipCorner (+80) should all rotate
        assert!(!frame.local_rotations[bone::FACE_START].abs_diff_eq(Mat3::IDENTITY, 1e-2));
        assert!(!frame.local_rotations[bone::FACE_START + 9].abs_diff_eq(Mat3::IDENTITY, 1e-2));
        assert!(!frame.local_rotations[bone::FACE_START + 80].abs_diff_eq(Mat3::IDENTITY, 1e-2));
        for j in bone::FACE_START..crate::skeleton::BONE_COUNT {
            assert!((frame.world_rotations[j].determinant() - 1.0).abs() < 1e-4);
            assert!(frame.world_positions[j].is_finite());
        }
    }
}
