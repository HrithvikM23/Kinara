//! Binary FBX mesh loader and automatic body and hand skinning for `assets/dummy.fbx`.

use flate2::read::ZlibDecoder;
use glam::{Mat3, Vec3};
use std::io::Read;
use std::path::Path;

use crate::skeleton::{MixamoRig, PoseFrame, BODY_BONE_COUNT, BONE_COUNT, FACE_BONE_COUNT};

pub struct BoundVertex {
    pub bones: [usize; 2],
    pub offsets: [Vec3; 2],
    pub weights: [f32; 2],
}

pub struct MannequinMesh {
    /// Two-bone linear blend skinning weights `(bone_idx, local_offset, weight)` per vertex.
    pub bound_verts: Vec<BoundVertex>,
    /// Triangulated vertex indices `(i0, i1, i2)`.
    pub triangles: Vec<[u32; 3]>,
}

impl MannequinMesh {
    pub fn load_from_fbx(path: &Path, rig: &MixamoRig) -> Option<Self> {
        let data = std::fs::read(path).ok()?;
        if data.len() < 27 || !data.starts_with(b"Kaydara FBX Binary") {
            return None;
        }
        let ver = u32::from_le_bytes(data[23..27].try_into().ok()?);
        let mut verts_raw: Vec<f64> = Vec::new();
        let mut poly_idx: Vec<i32> = Vec::new();
        parse_fbx_arrays(
            &data,
            27,
            data.len(),
            ver >= 7500,
            &mut verts_raw,
            &mut poly_idx,
        );
        if verts_raw.len() < 9 || poly_idx.is_empty() {
            return None;
        }

        // Convert raw vertices to Vec3 and align height/feet to MixamoRig::default()
        let mut raw: Vec<Vec3> = verts_raw
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&[x, y, z]| Vec3::new(x as f32, y as f32, z as f32))
            .collect();

        let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
        for v in &raw {
            min_y = min_y.min(v.y);
            max_y = max_y.max(v.y);
        }
        let mesh_h = (max_y - min_y).max(1e-4);
        let rig_h = (rig.rest[15].y + 0.14 * rig.scale).max(1.2);
        let s = rig_h / mesh_h;
        for v in &mut raw {
            v.x *= s;
            v.y = (v.y - min_y) * s;
            v.z *= s;
        }

        // Triangulate FBX PolygonVertexIndex (negative index marks polygon end via `!idx`)
        let mut triangles = Vec::with_capacity(poly_idx.len());
        let mut poly: Vec<u32> = Vec::with_capacity(4);
        for &idx in &poly_idx {
            if idx < 0 {
                poly.push((!idx) as u32);
                for k in 1..poly.len().saturating_sub(1) {
                    triangles.push([poly[0], poly[k], poly[k + 1]]);
                }
                poly.clear();
            } else {
                poly.push(idx as u32);
            }
        }
        triangles.retain(|&[a, b, c]| {
            (a as usize) < raw.len() && (b as usize) < raw.len() && (c as usize) < raw.len()
        });

        // Auto-bind each vertex to its nearest Mixamo body bone in UE4 Mannequin A-pose
        let mut bind_local = [Mat3::IDENTITY; BONE_COUNT];
        for (sign, shoulder, arm, forearm, hand) in [
            (1.0_f32, 13usize, 16usize, 18usize, 20usize),
            (-1.0_f32, 14usize, 17usize, 19usize, 21usize),
        ] {
            let ry = |deg: f32| Mat3::from_rotation_y((deg * sign).to_radians());
            let rz = |deg: f32| Mat3::from_rotation_z((deg * sign).to_radians());
            bind_local[shoulder] = ry(-10.0) * rz(-6.0);
            bind_local[arm] = ry(24.0) * rz(-46.0);
            bind_local[forearm] = ry(-42.0) * rz(2.0);
            let forearm_world = bind_local[shoulder] * bind_local[arm] * bind_local[forearm];
            // Local +X points outboard (+X) on left hand and inboard (+X across body) on right hand.
            let palm_x = Vec3::new(0.65, -0.75 * sign, -0.04 * sign).normalize();
            let palm_z = Vec3::Z;
            let palm_y = palm_z.cross(palm_x).normalize();
            let palm_z = palm_x.cross(palm_y).normalize();
            let hand_world = Mat3::from_cols(palm_x, palm_y, palm_z);
            bind_local[hand] = forearm_world.transpose() * hand_world;
        }
        let (bind_pos, bind_rot) = rig.fk(rig.rest[0], &bind_local);

        const SKIN_BONES: usize = BONE_COUNT - FACE_BONE_COUNT;
        let mut segs = Vec::with_capacity(SKIN_BONES);
        for j in 0..SKIN_BONES {
            let a = bind_pos[j];
            let child = if matches!(j, 20 | 21) {
                // Palm runs from the wrist toward the middle knuckle, not the
                // first child (the thumb), and has no terminal end vector.
                bind_pos[if j == 20 { 28 } else { 43 }]
            } else {
                let child_range = if j < BODY_BONE_COUNT {
                    1..BODY_BONE_COUNT
                } else {
                    BODY_BONE_COUNT..SKIN_BONES
                };
                child_range
                    .filter(|&c| rig.parents[c] as usize == j)
                    .map(|c| bind_pos[c])
                    .next()
                    .unwrap_or_else(|| a + bind_rot[j] * rig.ends[j])
            };
            segs.push((j, a, child));
        }

        let hip_y = bind_pos[0].y;

        let bind_vertex = |v: Vec3, gate: bool| -> BoundVertex {
            // Torso half-width in dummy.fbx: ~0.195 at pecs/shoulders, ~0.175 at ribs/waist.
            // Everything lateral to torso_max_x (and above hip_y - 0.20 for hanging hands) is arm/hand.
            let torso_max_x = if v.y >= 1.28 { 0.195 } else { 0.175 };
            let mut best = [(0usize, f32::INFINITY); 2];
            for &(j, a, b) in &segs {
                if j >= BODY_BONE_COUNT {
                    let (wrist, knuckle, sign) = if j < 37 {
                        (20, 28, 1.0)
                    } else {
                        (21, 43, -1.0)
                    };
                    let palm = bind_pos[knuckle] - bind_pos[wrist];
                    let local = v - bind_pos[wrist];
                    let is_thumb = matches!(j, 22..=24 | 37..=39);
                    let min_dot = if is_thumb { 0.05 } else { 0.35 };
                    let max_rad = if is_thumb { 0.16 } else { 0.085 };
                    if v.x * sign < torso_max_x
                        || local.dot(palm) < min_dot * palm.length_squared()
                        || local.cross(palm).length() > max_rad * rig.scale * palm.length()
                    {
                        continue;
                    }
                } else if gate {
                    let allowed = match j {
                        16 | 18 | 20 => v.x >= torso_max_x && v.y >= hip_y - 0.25,
                        17 | 19 | 21 => v.x <= -torso_max_x && v.y >= hip_y - 0.25,
                        13 => v.x >= torso_max_x - 0.04 && v.y >= 1.26,
                        14 => v.x <= -(torso_max_x - 0.04) && v.y >= 1.26,
                        1 | 4 | 7 | 10 => v.x >= -0.015 && v.y <= hip_y + 0.04,
                        2 | 5 | 8 | 11 => v.x <= 0.015 && v.y <= hip_y + 0.04,
                        _ => v.x.abs() < torso_max_x || v.y > 1.44,
                    };
                    if !allowed {
                        continue;
                    }
                }
                let ab = b - a;
                let len2 = ab.length_squared().max(1e-6);
                let t = ((v - a).dot(ab) / len2).clamp(0.0, 1.0);
                let d2 = (v - (a + ab * t)).length_squared();
                if d2 < best[0].1 {
                    best[1] = best[0];
                    best[0] = (j, d2);
                } else if d2 < best[1].1 {
                    best[1] = (j, d2);
                }
            }
            let j0 = best[0].0;
            let j1 = if best[1].1.is_finite() { best[1].0 } else { j0 };
            let off0 = bind_rot[j0].transpose() * (v - bind_pos[j0]);
            let off1 = bind_rot[j1].transpose() * (v - bind_pos[j1]);
            let (w0, w1) = if j0 == j1 || !best[1].1.is_finite() {
                (1.0, 0.0)
            } else {
                // Subtract the closest distance before exponentiating so a distant vertex
                // still gets weights that sum to one.
                let blend_width = if j0 >= BODY_BONE_COUNT || j1 >= BODY_BONE_COUNT {
                    0.012
                } else {
                    0.045
                };
                let relative =
                    ((best[0].1.sqrt() - best[1].1.sqrt()) / (blend_width * rig.scale)).exp();
                let sum = 1.0 + relative;
                (1.0 / sum, relative / sum)
            };
            BoundVertex {
                bones: [j0, j1],
                offsets: [off0, off1],
                weights: [w0, w1],
            }
        };

        let mut bound_verts: Vec<BoundVertex> =
            raw.iter().copied().map(|v| bind_vertex(v, true)).collect();

        // Safety net for meshes whose proportions differ from dummy.fbx: if the torso/limb
        // gating yielded an implausible arm split, rebind with pure nearest-segment matching.
        let arm_count = bound_verts
            .iter()
            .filter(|bv| (16..SKIN_BONES).contains(&bv.bones[0]))
            .count();
        let arm_ratio = arm_count as f32 / bound_verts.len().max(1) as f32;
        if !(0.02..=0.55).contains(&arm_ratio) {
            bound_verts = raw.iter().copied().map(|v| bind_vertex(v, false)).collect();
        }

        Some(Self {
            bound_verts,
            triangles,
        })
    }

    pub fn deform(&self, pose: &PoseFrame) -> Vec<Vec3> {
        self.bound_verts
            .iter()
            .map(|bv| {
                let p0 = pose.world_positions[bv.bones[0]]
                    + pose.world_rotations[bv.bones[0]] * bv.offsets[0];
                if bv.weights[1] <= 1e-4 {
                    p0
                } else {
                    let p1 = pose.world_positions[bv.bones[1]]
                        + pose.world_rotations[bv.bones[1]] * bv.offsets[1];
                    p0 * bv.weights[0] + p1 * bv.weights[1]
                }
            })
            .collect()
    }
}

fn parse_fbx_arrays(
    data: &[u8],
    mut pos: usize,
    end: usize,
    is_7500: bool,
    verts: &mut Vec<f64>,
    poly_idx: &mut Vec<i32>,
) {
    let hdr_sz = if is_7500 { 25 } else { 13 };
    while pos.checked_add(hdr_sz).is_some_and(|p| p <= end) {
        let (end_off, prop_len) = if is_7500 {
            let e = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap()) as usize;
            let p = u64::from_le_bytes(data[pos + 16..pos + 24].try_into().unwrap()) as usize;
            (e, p)
        } else {
            let e = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            let p = u32::from_le_bytes(data[pos + 8..pos + 12].try_into().unwrap()) as usize;
            (e, p)
        };
        if end_off == 0 || end_off <= pos || end_off > end {
            break;
        }
        let nlen = data[pos + hdr_sz - 1] as usize;
        let name_start = pos + hdr_sz;
        let Some(pstart) = name_start.checked_add(nlen) else {
            break;
        };
        if pstart > end_off {
            break;
        }
        let name = &data[name_start..pstart];
        if name == b"Vertices" && pstart + 13 <= end_off && data[pstart] == b'd' {
            if let Some(bytes) = decode_fbx_array(&data[pstart + 1..end_off]) {
                *verts = bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(f64::from_le_bytes)
                    .collect();
            }
        } else if name == b"PolygonVertexIndex" && pstart + 13 <= end_off && data[pstart] == b'i' {
            if let Some(bytes) = decode_fbx_array(&data[pstart + 1..end_off]) {
                *poly_idx = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(i32::from_le_bytes)
                    .collect();
            }
        }
        let Some(child_start) = pstart.checked_add(prop_len) else {
            break;
        };
        if (!verts.is_empty() && !poly_idx.is_empty()) || child_start >= end_off {
            pos = end_off;
            continue;
        }
        parse_fbx_arrays(data, child_start, end_off, is_7500, verts, poly_idx);
        pos = end_off;
    }
}

fn decode_fbx_array(slice: &[u8]) -> Option<Vec<u8>> {
    if slice.len() < 12 {
        return None;
    }
    let enc = u32::from_le_bytes(slice[4..8].try_into().ok()?);
    let comp_len = u32::from_le_bytes(slice[8..12].try_into().ok()?) as usize;
    let payload = slice.get(12..12usize.checked_add(comp_len)?)?;
    if enc == 0 {
        Some(payload.to_vec())
    } else if enc == 1 {
        let mut out = Vec::new();
        ZlibDecoder::new(payload).read_to_end(&mut out).ok()?;
        Some(out)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_mannequin_deforms_vertices_on_both_finger_chains() {
        let rig = MixamoRig::default();
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/dummy.fbx");
        let mesh = MannequinMesh::load_from_fbx(&path, &rig).expect("bundled mannequin");
        let rest = PoseFrame::neutral(&rig, 0, 0.0, rig.rest[0]);
        let before = mesh.deform(&rest);
        for (base, sign) in [(22, 1.0_f32), (37, -1.0)] {
            for f in 0..5 {
                let mut curled = rest.clone();
                curled.local_rotations[base + 3 * f] = Mat3::from_rotation_z(-sign * 0.5);
                curled.update_fk(&rig);
                let after = mesh.deform(&curled);
                let moved = before
                    .iter()
                    .zip(after)
                    .filter(|(p, q)| p.distance(*q) > 0.005)
                    .count();
                assert!(
                    moved > 0,
                    "no visible movement for finger {f} at base {base}"
                );
            }
        }
    }
}
