//! BVH hierarchy and motion exporter matching `ref/mocap/source_bvh.py`.

use anyhow::{bail, Result};
use glam::{DMat3, DQuat, DVec3, EulerRot};
use std::io::Write;
use std::path::Path;

use crate::export::coords::{continuous_angles, ExportBinding};
use crate::skeleton::{MixamoRig, PoseFrame, BONE_COUNT};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EulerOrder {
    XYZ,
    XZY,
    YXZ,
    YZX,
    ZXY,
    ZYX,
}

const ALL_ORDERS: [EulerOrder; 6] = [
    EulerOrder::XYZ,
    EulerOrder::XZY,
    EulerOrder::YXZ,
    EulerOrder::YZX,
    EulerOrder::ZXY,
    EulerOrder::ZYX,
];

impl EulerOrder {
    fn channel_names(self) -> [&'static str; 3] {
        match self {
            Self::XYZ => ["Xrotation", "Yrotation", "Zrotation"],
            Self::XZY => ["Xrotation", "Zrotation", "Yrotation"],
            Self::YXZ => ["Yrotation", "Xrotation", "Zrotation"],
            Self::YZX => ["Yrotation", "Zrotation", "Xrotation"],
            Self::ZXY => ["Zrotation", "Xrotation", "Yrotation"],
            Self::ZYX => ["Zrotation", "Yrotation", "Xrotation"],
        }
    }

    fn glam_rot(self) -> EulerRot {
        match self {
            Self::XYZ => EulerRot::XYZ,
            Self::XZY => EulerRot::XZY,
            Self::YXZ => EulerRot::YXZ,
            Self::YZX => EulerRot::YZX,
            Self::ZXY => EulerRot::ZXY,
            Self::ZYX => EulerRot::ZYX,
        }
    }
}

/// Extracts intrinsic Tait-Bryan Euler radians `(alpha, beta, gamma)` matching `scipy`'s uppercase order.
pub fn mat3_to_intrinsic_euler(m: DMat3, order: EulerOrder) -> DVec3 {
    let (a, b, c) = m.to_euler(order.glam_rot());
    DVec3::new(a, b, c)
}

pub fn intrinsic_euler_to_mat3(e: DVec3, order: EulerOrder) -> DMat3 {
    DMat3::from_euler(order.glam_rot(), e.x, e.y, e.z)
}

fn select_best_order(rots: &[DMat3]) -> (EulerOrder, Vec<DVec3>) {
    let mut best_order = EulerOrder::XYZ;
    let mut best_margin = -1.0_f64;
    let mut best_angles = Vec::new();

    for &order in &ALL_ORDERS {
        let mut angles: Vec<DVec3> = rots
            .iter()
            .map(|&r| mat3_to_intrinsic_euler(r, order))
            .collect();
        continuous_angles(&mut angles);
        let margin = angles
            .iter()
            .map(|a| a.y.cos().abs())
            .fold(f64::INFINITY, f64::min);
        if margin > best_margin {
            best_margin = margin;
            best_order = order;
            best_angles = angles;
        }
    }

    // Refine wrist/complex rotation order using SLERP midpoint fidelity when multiple orders clear 0.02
    if rots.len() >= 2 {
        let mut admissible: Vec<(f64, EulerOrder, Vec<DVec3>)> = Vec::new();
        for &order in &ALL_ORDERS {
            let mut angles: Vec<DVec3> = rots
                .iter()
                .map(|&r| mat3_to_intrinsic_euler(r, order))
                .collect();
            continuous_angles(&mut angles);
            let margin = angles
                .iter()
                .map(|a| a.y.cos().abs())
                .fold(f64::INFINITY, f64::min);
            if margin > 0.02 {
                let mut max_err = 0.0_f64;
                for t in 0..(rots.len() - 1) {
                    let q0 = DQuat::from_mat3(&rots[t]);
                    let mut q1 = DQuat::from_mat3(&rots[t + 1]);
                    if q0.dot(q1) < 0.0 {
                        q1 = -q1;
                    }
                    let mid_ref = DMat3::from_quat(q0.slerp(q1, 0.5));
                    let mid_euler =
                        intrinsic_euler_to_mat3((angles[t] + angles[t + 1]) * 0.5, order);
                    let diff = DQuat::from_mat3(&(mid_euler * mid_ref.transpose()));
                    let ang_err = 2.0 * diff.w.abs().min(1.0).acos();
                    max_err = max_err.max(ang_err);
                }
                admissible.push((max_err, order, angles));
            }
        }
        if let Some((_, order, angles)) = admissible.into_iter().min_by(|a, b| a.0.total_cmp(&b.0))
        {
            return (order, angles);
        }
    }

    (best_order, best_angles)
}

/// Exports 52-bone animation frames into ASCII BVH in meters (`ref/mocap/source_bvh.py`).
pub fn export_to_bvh(path: &Path, rig: &MixamoRig, frames: &[PoseFrame], fps: f64) -> Result<()> {
    let first_index = super::animation_origin(frames, fps)?;
    let frame_time = fps.recip();
    if !frame_time.is_finite() {
        bail!("BVH frame time is out of range for FPS {fps}");
    }
    let n = (frames.last().unwrap().frame_index - first_index)
        .checked_add(1)
        .ok_or_else(|| anyhow::anyhow!("BVH frame count is out of range"))?;
    let binding = ExportBinding::from_rig(rig);

    let mut bone_orders = [EulerOrder::XYZ; BONE_COUNT];
    let mut bone_degs: Vec<Vec<DVec3>> = Vec::with_capacity(BONE_COUNT);

    for (j, order_slot) in bone_orders.iter_mut().enumerate() {
        let rots: Vec<DMat3> = frames
            .iter()
            .map(|f| {
                let l = f.local_rotations[j];
                let lm = DMat3::from_cols(
                    l.x_axis.as_dvec3(),
                    l.y_axis.as_dvec3(),
                    l.z_axis.as_dvec3(),
                );
                let p = binding.parents[j];
                if p < 0 {
                    lm * binding.basis[j]
                } else {
                    binding.basis[p as usize].transpose() * lm * binding.basis[j]
                }
            })
            .collect();
        let (order, rads) = select_best_order(&rots);
        *order_slot = order;
        bone_degs.push(
            rads.into_iter()
                .map(|r| r * (180.0 / std::f64::consts::PI))
                .collect(),
        );
    }

    crate::export::atomic_write_file(path, |out| {
        let mut dfs_order = Vec::with_capacity(BONE_COUNT);

        fn write_joint<W: Write>(
            w: &mut W,
            j: usize,
            depth: usize,
            binding: &ExportBinding,
            orders: &[EulerOrder; BONE_COUNT],
            dfs_order: &mut Vec<usize>,
        ) -> Result<()> {
            let pad = "  ".repeat(depth);
            dfs_order.push(j);
            let p = binding.parents[j];
            let kw = if p < 0 { "ROOT" } else { "JOINT" };
            writeln!(w, "{pad}{kw} {}", binding.names[j])?;
            writeln!(w, "{pad}{{")?;
            let offset = if p < 0 {
                // Absolute root channels work both with readers that add OFFSET and those that don't.
                DVec3::ZERO
            } else {
                binding.rest[j] - binding.rest[p as usize]
            };
            writeln!(
                w,
                "{pad}  OFFSET {:.9} {:.9} {:.9}",
                offset.x, offset.y, offset.z
            )?;
            let ch = orders[j].channel_names();
            if p < 0 {
                writeln!(
                    w,
                    "{pad}  CHANNELS 6 Xposition Yposition Zposition {} {} {}",
                    ch[0], ch[1], ch[2]
                )?;
            } else {
                writeln!(w, "{pad}  CHANNELS 3 {} {} {}", ch[0], ch[1], ch[2])?;
            }
            let children: Vec<usize> = (0..BONE_COUNT)
                .filter(|&c| binding.parents[c] == j as i32)
                .collect();
            if children.is_empty() {
                let e = binding.ends[j];
                writeln!(w, "{pad}  End Site")?;
                writeln!(w, "{pad}  {{")?;
                writeln!(w, "{pad}    OFFSET {:.9} {:.9} {:.9}", e.x, e.y, e.z)?;
                writeln!(w, "{pad}  }}")?;
            } else {
                for c in children {
                    write_joint(w, c, depth + 1, binding, orders, dfs_order)?;
                }
            }
            writeln!(w, "{pad}}}")?;
            Ok(())
        }

        writeln!(out, "HIERARCHY")?;
        write_joint(out, 0, 0, &binding, &bone_orders, &mut dfs_order)?;
        writeln!(out, "MOTION")?;
        writeln!(out, "Frames: {n}")?;
        writeln!(out, "Frame Time: {frame_time}")?;

        let origin_shift = rig.rest[0].as_dvec3() - binding.rest[0];
        for (t, frame) in frames.iter().enumerate() {
            let r = frame.root_pos.as_dvec3() - origin_shift;
            let next = frames.get(t + 1).unwrap_or(frame);
            let interval = (next.frame_index - frame.frame_index).max(1);
            let next_r = next.root_pos.as_dvec3() - origin_shift;
            // BVH has no sparse keys; fill gaps on the output frame grid in channel space.
            for step in 0..interval {
                let alpha = step as f64 / interval as f64;
                let root = r.lerp(next_r, alpha);
                write!(out, "{:.9} {:.9} {:.9}", root.x, root.y, root.z)?;
                for &j in &dfs_order {
                    let samples = &bone_degs[j];
                    let d =
                        samples[t].lerp(samples.get(t + 1).copied().unwrap_or(samples[t]), alpha);
                    write!(out, " {:.9} {:.9} {:.9}", d.x, d.y, d.z)?;
                }
                writeln!(out)?;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Mat3, Vec3};

    #[test]
    fn test_intrinsic_euler_all_orders_roundtrip() {
        for &order in &ALL_ORDERS {
            let e = DVec3::new(0.35, -0.45, 0.85);
            let m = intrinsic_euler_to_mat3(e, order);
            let rec = mat3_to_intrinsic_euler(m, order);
            let m2 = intrinsic_euler_to_mat3(rec, order);
            assert!(m.abs_diff_eq(m2, 1e-6), "order {order:?} roundtrip failed");
        }
    }

    use crate::skeleton::bone;

    #[test]
    fn bvh_preserves_grounded_fk_and_actor_frame_spacing() {
        let mut source = crate::skeleton::canonical_rest_22();
        for joint in &mut source {
            *joint += Vec3::new(0.35, 0.2, -0.1);
        }
        source[bone::L_FOREARM].y -= 0.12;
        let rig = MixamoRig::from_rest_22(&source);
        let f0 = PoseFrame::neutral(&rig, 17, 17.0 / 30.0, rig.rest[0]);
        let mut f1 = PoseFrame::neutral(
            &rig,
            20,
            20.0 / 30.0,
            rig.rest[0] + Vec3::new(0.12, 0.03, 0.06),
        );
        f1.local_rotations[0] = Mat3::from_rotation_y(0.6);
        f1.local_rotations[bone::L_ARM] = Mat3::from_rotation_z(-0.5);
        f1.update_fk(&rig);

        let dir = crate::export::tests::TestDir::new();
        let path = dir.0.join("clip.bvh");
        export_to_bvh(&path, &rig, &[f0.clone(), f1.clone()], 60.0).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let (hierarchy, motion) = text.split_once("MOTION\n").unwrap();
        let mut rows = motion.lines();
        assert_eq!(rows.next(), Some("Frames: 4"));
        let frame_time: f64 = rows
            .next()
            .unwrap()
            .strip_prefix("Frame Time: ")
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(frame_time, 1.0 / 60.0);
        let values = |row: &str| -> Vec<f64> {
            row.split_whitespace().map(|s| s.parse().unwrap()).collect()
        };
        let rows: Vec<_> = rows.map(values).collect();
        assert_eq!(rows.len(), 4);

        let binding = ExportBinding::from_rig(&rig);
        let origin = rig.rest[0].as_dvec3() - binding.rest[0];
        let lines: Vec<_> = hierarchy.lines().map(str::trim).collect();
        assert!(lines.contains(&"ROOT root.x"));
        assert!(lines.contains(&"End Site"));
        let mut joints = Vec::new();
        for (i, line) in lines.iter().enumerate() {
            if let Some(name) = line
                .strip_prefix("ROOT ")
                .or_else(|| line.strip_prefix("JOINT "))
            {
                let j = rig.names.iter().position(|n| n == name).unwrap();
                let offset =
                    DVec3::from_slice(&values(lines[i + 2].strip_prefix("OFFSET ").unwrap()));
                let channel_names: Vec<_> = lines[i + 3].split_whitespace().collect();
                let channels = &channel_names[channel_names.len() - 3..];
                let order = ALL_ORDERS
                    .into_iter()
                    .find(|o| o.channel_names() == channels)
                    .unwrap();
                joints.push((j, offset, order));
            }
        }
        assert_eq!(joints.len(), BONE_COUNT);
        assert_eq!(joints[0].1, DVec3::ZERO);
        for (sample, row) in rows.iter().enumerate() {
            let a = sample as f32 / 3.0;
            let root = f0.root_pos.lerp(f1.root_pos, a);
            let mut local = [Mat3::IDENTITY; BONE_COUNT];
            local[0] = Mat3::from_rotation_y(0.6 * a);
            local[bone::L_ARM] = Mat3::from_rotation_z(-0.5 * a);
            let (expected_pos, expected_rot) = if sample == 0 {
                (f0.world_positions, f0.world_rotations)
            } else if sample == 3 {
                (f1.world_positions, f1.world_rotations)
            } else {
                rig.fk(root, &local)
            };
            let mut pos = [DVec3::ZERO; BONE_COUNT];
            let mut rot = [DMat3::IDENTITY; BONE_COUNT];
            for (k, &(j, offset, order)) in joints.iter().enumerate() {
                let p = binding.parents[j];
                let radians = DVec3::from_slice(&row[3 + 3 * k..]) * (std::f64::consts::PI / 180.0);
                let local_rot = intrinsic_euler_to_mat3(radians, order);
                if p < 0 {
                    pos[j] = offset + DVec3::from_slice(row);
                    rot[j] = local_rot;
                } else {
                    pos[j] = pos[p as usize] + rot[p as usize] * offset;
                    rot[j] = rot[p as usize] * local_rot;
                }
                // Euler interpolation need not reproduce local SLERP for compound bind rotations.
                let endpoint = sample == 0 || sample == 3;
                if endpoint || p <= 0 {
                    assert!(
                        pos[j].abs_diff_eq(expected_pos[j].as_dvec3() - origin, 1e-6),
                        "joint {j}, sample {sample}"
                    );
                }
                if endpoint {
                    assert!(
                        rot[j].abs_diff_eq(expected_rot[j].as_dmat3() * binding.basis[j], 1e-6),
                        "joint {j}, sample {sample}"
                    );
                }
            }
        }
    }
}
