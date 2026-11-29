//! Reference coordinate conversions, bind-pose basis preparation, and Euler unwrapping.

use crate::skeleton::{align_dmat3, reference_frame, unit_dvec3, MixamoRig, BONE_COUNT};
use glam::{DMat3, DVec3, EulerRot};

/// Precomputed bind/display frames for BVH, FBX, and Blender live streaming (`ref/mocap/bvh_bind.py`).
#[derive(Debug, Clone)]
pub struct ExportBinding {
    pub names: [String; BONE_COUNT],
    pub parents: [i32; BONE_COUNT],
    pub rest: [DVec3; BONE_COUNT],
    pub ends: [DVec3; BONE_COUNT],
    pub basis: [DMat3; BONE_COUNT],
    pub display: [DMat3; BONE_COUNT],
    pub tip_local: [DVec3; BONE_COUNT],
    pub scale: f32,
}

impl ExportBinding {
    /// Builds the meter-scale export binding matching `ref/mocap/bvh_bind.py::bind_pose`
    /// and `ref/mocap/fbx_bind.py::prepare`.
    pub fn from_rig(rig: &MixamoRig) -> Self {
        let mut raw_rest: [DVec3; BONE_COUNT] = std::array::from_fn(|j| rig.rest[j].as_dvec3());
        let raw_ends: [DVec3; BONE_COUNT] = std::array::from_fn(|j| rig.ends[j].as_dvec3());
        let mut basis = [DMat3::IDENTITY; BONE_COUNT];

        // Align limb axes when rig provides non-identity limb alignment matrices.
        for j in [1usize, 2, 4, 5, 16, 17, 18, 19] {
            basis[j] = mat3_to_dmat3(rig.alignment[j]);
        }

        // Open-hand & thumb reference alignment matching `ref/mocap/bvh_bind.py:35-48`.
        for &(side, hand, sign) in &[("Left", 20usize, 1.0_f64), ("Right", 21usize, -1.0_f64)] {
            let middle1_name = format!("{side}HandMiddle1");
            if let Some(middle) = rig.names.iter().position(|n| n == &middle1_name) {
                let palm = raw_rest[middle] - raw_rest[hand];
                if palm.length() > 1e-8 {
                    basis[hand] = align_dmat3(DVec3::new(sign, 0.0, 0.0), palm);
                }
            }
            for &finger in &["Thumb", "Index", "Middle", "Ring", "Pinky"] {
                let ids: [usize; 3] = std::array::from_fn(|k| {
                    let target = format!("{side}Hand{finger}{}", k + 1);
                    rig.names.iter().position(|n| n == &target).expect("finger bone present")
                });
                let direction = if finger == "Thumb" {
                    unit_dvec3(DVec3::new(sign * 0.769, -0.447, 0.458), DVec3::X * sign)
                } else {
                    DVec3::new(sign, 0.0, 0.0)
                };
                for k in 0..3 {
                    let j = ids[k];
                    let outgoing = if k < 2 {
                        raw_rest[ids[k + 1]] - raw_rest[j]
                    } else {
                        raw_ends[j]
                    };
                    if outgoing.length() > 1e-8 {
                        basis[j] = align_dmat3(direction, outgoing);
                    }
                }
            }
        }

        // Foot pitch & head alignment matching `bvh_bind.py:52-55`.
        for (foot, toe) in [(7usize, 10usize), (8usize, 11usize)] {
            let v = raw_rest[toe] - raw_rest[foot];
            if v.length() > 1e-8 {
                basis[foot] = align_dmat3(DVec3::new(0.0, -0.632, 0.775), v);
            }
        }
        if raw_ends[15].length() > 1e-8 {
            basis[15] = align_dmat3(DVec3::new(0.0, 0.993, -0.121), raw_ends[15]);
        }

        // Transport rest & ends into the bind basis (`bvh_bind.py:66-74`).
        let old_rest = raw_rest;
        for j in 1..BONE_COUNT {
            let p = rig.parents[j] as usize;
            raw_rest[j] = raw_rest[p] + basis[p].transpose() * (old_rest[j] - old_rest[p]);
        }
        let ends: [DVec3; BONE_COUNT] =
            std::array::from_fn(|j| basis[j].transpose() * raw_ends[j]);

        // Shift rest origin so toes rest at Y = 0, centered between ankles in X/Z.
        let origin = DVec3::new(
            (raw_rest[7].x + raw_rest[8].x) * 0.5,
            raw_rest[10].y.min(raw_rest[11].y),
            (raw_rest[7].z + raw_rest[8].z) * 0.5,
        );
        for p in &mut raw_rest {
            *p -= origin;
        }

        let display: [DMat3; BONE_COUNT] = std::array::from_fn(|j| {
            let mut sum = DVec3::ZERO;
            let mut count = 0usize;
            for (c, &p) in rig.parents.iter().enumerate() {
                if p == j as i32 {
                    sum += raw_rest[c];
                    count += 1;
                }
            }
            let mut delta = if count > 0 {
                sum / (count as f64) - raw_rest[j]
            } else {
                ends[j]
            };
            if delta.length() < 0.001 {
                delta += DVec3::new(0.0, 0.1, 0.0);
            }
            reference_frame(delta)
        });
        let tip_local: [DVec3; BONE_COUNT] =
            std::array::from_fn(|j| display[j].transpose() * ends[j]);

        Self {
            names: rig.names.clone(),
            parents: rig.parents,
            rest: raw_rest,
            ends,
            basis,
            display,
            tip_local,
            scale: rig.scale,
        }
    }
}

fn mat3_to_dmat3(m: glam::Mat3) -> DMat3 {
    DMat3::from_cols(
        m.x_axis.as_dvec3(),
        m.y_axis.as_dvec3(),
        m.z_axis.as_dvec3(),
    )
}

/// Converts a proper 3x3 rotation matrix to extrinsic `xyz` (intrinsic `ZYX`) Euler radians
/// matching `scipy.spatial.transform.Rotation.as_euler('xyz')`.
pub fn mat3_to_euler_xyz_rad(m: DMat3) -> DVec3 {
    let sy = (-m.x_axis.z).clamp(-1.0, 1.0);
    let y = sy.asin();
    let cy = y.cos();
    if cy.abs() > 1e-6 {
        let x = m.y_axis.z.atan2(m.z_axis.z);
        let z = m.x_axis.y.atan2(m.x_axis.x);
        DVec3::new(x, y, z)
    } else {
        let x = if m.x_axis.z < 0.0 {
            m.y_axis.x.atan2(m.y_axis.y)
        } else {
            (-m.y_axis.x).atan2(m.y_axis.y)
        };
        DVec3::new(x, y, 0.0)
    }
}

pub fn euler_xyz_rad_to_mat3(euler: DVec3) -> DMat3 {
    DMat3::from_euler(EulerRot::ZYX, euler.z, euler.y, euler.x)
}

/// Unwraps extrinsic `xyz` Euler triples continuously across time (`ref/mocap/source_bvh.py:8-15`).
pub fn continuous_angles(angles: &mut [DVec3]) {
    let mut previous = DVec3::ZERO;
    let tau = std::f64::consts::TAU;
    let pi = std::f64::consts::PI;
    for angle in angles.iter_mut() {
        let mut x = *angle;
        let mut y = DVec3::new(x.x + pi, pi - x.y, x.z + pi);
        x += tau * ((previous - x) / tau).round();
        y += tau * ((previous - y) / tau).round();
        if (x - previous).length() <= (y - previous).length() {
            *angle = x;
        } else {
            *angle = y;
        }
        previous = *angle;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_euler_xyz_roundtrip_and_continuity() {
        for &(rx, ry, rz) in &[
            (0.25, -0.4, 1.1),
            (-2.3, 0.9, -1.7),
            (0.7, std::f64::consts::FRAC_PI_2, -0.3),
            (-0.4, -std::f64::consts::FRAC_PI_2, 0.8),
        ] {
            let m = euler_xyz_rad_to_mat3(DVec3::new(rx, ry, rz));
            let recovered = mat3_to_euler_xyz_rad(m);
            let m2 = euler_xyz_rad_to_mat3(recovered);
            assert!(m.abs_diff_eq(m2, 1e-6), "failed roundtrip at ({rx},{ry},{rz})");
        }

        let mut seq = vec![
            DVec3::new(3.1, 0.1, 0.0),
            DVec3::new(-3.12, 0.1, 0.0),
        ];
        continuous_angles(&mut seq);
        assert!((seq[1].x - seq[0].x).abs() < 0.1);
    }

    #[test]
    fn test_export_binding_feet_at_ground() {
        let rig = MixamoRig::default();
        let bind = ExportBinding::from_rig(&rig);
        let min_toe_y = bind.rest[10].y.min(bind.rest[11].y);
        assert!(min_toe_y.abs() < 1e-9);
        for d in bind.display {
            assert!((d.determinant() - 1.0).abs() < 1e-6);
        }
    }
}
