//! BVH hierarchy and motion exporter matching `ref/mocap/source_bvh.py`.

use anyhow::{bail, Result};
use glam::{DMat3, DQuat, DVec3, EulerRot};
use std::fs::File;
use std::io::{BufWriter, Write};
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
    fn axes(self) -> [usize; 3] {
        match self {
            Self::XYZ => [0, 1, 2],
            Self::XZY => [0, 2, 1],
            Self::YXZ => [1, 0, 2],
            Self::YZX => [1, 2, 0],
            Self::ZXY => [2, 0, 1],
            Self::ZYX => [2, 1, 0],
        }
    }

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
    let [i, j, k] = order.axes();
    let even = (i == 0 && j == 1) || (i == 1 && j == 2) || (i == 2 && j == 0);
    let sign = if even { 1.0 } else { -1.0 };

    // Index helper: entry (row, col) on column-major DMat3
    let elem = |r: usize, c: usize| -> f64 { m.col(c).to_array()[r] };

    let b = (sign * elem(i, k)).clamp(-1.0, 1.0).asin();
    let cb = b.cos();
    if cb.abs() > 1e-6 {
        let a = (-sign * elem(j, k)).atan2(elem(k, k));
        let c = (-sign * elem(i, j)).atan2(elem(i, i));
        DVec3::new(a, b, c)
    } else {
        let a = (sign * elem(j, i)).atan2(elem(j, j));
        DVec3::new(a, b, 0.0)
    }
}

pub fn intrinsic_euler_to_mat3(e: DVec3, order: EulerOrder) -> DMat3 {
    DMat3::from_euler(order.glam_rot(), e.x, e.y, e.z)
}

fn select_best_order(rots: &[DMat3]) -> (EulerOrder, Vec<DVec3>) {
    let mut best_order = EulerOrder::XYZ;
    let mut best_margin = -1.0_f64;
    let mut best_angles = Vec::new();

    for &order in &ALL_ORDERS {
        let mut angles: Vec<DVec3> = rots.iter().map(|&r| mat3_to_intrinsic_euler(r, order)).collect();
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
            let mut angles: Vec<DVec3> = rots.iter().map(|&r| mat3_to_intrinsic_euler(r, order)).collect();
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
                    let mid_euler = intrinsic_euler_to_mat3((angles[t] + angles[t + 1]) * 0.5, order);
                    let diff = DQuat::from_mat3(&(mid_euler * mid_ref.transpose()));
                    let ang_err = 2.0 * diff.w.abs().min(1.0).acos();
                    max_err = max_err.max(ang_err);
                }
                admissible.push((max_err, order, angles));
            }
        }
        if let Some((_, order, angles)) = admissible
            .into_iter()
            .min_by(|a, b| a.0.total_cmp(&b.0))
        {
            return (order, angles);
        }
    }

    (best_order, best_angles)
}

/// Exports 52-bone animation frames into ASCII BVH in meters (`ref/mocap/source_bvh.py`).
pub fn export_to_bvh(path: &Path, rig: &MixamoRig, frames: &[PoseFrame], fps: f64) -> Result<()> {
    if frames.is_empty() || !fps.is_finite() || fps <= 0.0 {
        bail!("Cannot export empty frames or invalid fps ({fps}) to BVH");
    }

    let binding = ExportBinding::from_rig(rig);
    let n = frames.len();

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

    let mut out = BufWriter::new(File::create(path)?);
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
            binding.rest[j]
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
    write_joint(&mut out, 0, 0, &binding, &bone_orders, &mut dfs_order)?;
    writeln!(out, "MOTION")?;
    writeln!(out, "Frames: {n}")?;
    writeln!(out, "Frame Time: {:.10}", 1.0 / fps)?;

    for (t, frame) in frames.iter().enumerate() {
        let r = frame.root_pos;
        write!(out, "{:.9} {:.9} {:.9}", r.x, r.y, r.z)?;
        for &j in &dfs_order {
            let d = bone_degs[j][t];
            write!(out, " {:.9} {:.9} {:.9}", d.x, d.y, d.z)?;
        }
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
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

    #[test]
    fn test_export_bvh_valid_hierarchy_and_motion() {
        let rig = MixamoRig::default();
        let f0 = PoseFrame::neutral(&rig, 0, 0.0, Vec3::new(0.0, 0.94, 0.0));
        let mut f1 = PoseFrame::neutral(&rig, 1, 1.0 / 30.0, Vec3::new(0.1, 0.96, 0.05));
        f1.local_rotations[16] = Mat3::from_rotation_z(-0.5);
        f1.update_fk(&rig);

        let path = std::env::temp_dir().join("test_kinara_export.bvh");
        export_to_bvh(&path, &rig, &[f0, f1], 30.0).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("ROOT Hips"));
        assert!(text.contains("Frames: 2"));
        assert!(text.contains("End Site"));
        let _ = std::fs::remove_file(&path);
    }
}
