//! Binary FBX mesh loader and automatic 22-bone skinning for `assets/dummy.fbx`.

use flate2::read::ZlibDecoder;
use glam::{Mat3, Vec3};
use std::io::Read;
use std::path::Path;

use crate::skeleton::{MixamoRig, PoseFrame, BODY_BONE_COUNT, BONE_COUNT};

pub struct MannequinMesh {
    /// `(bone_idx, local_offset_in_bone_rest_space)` per vertex.
    pub bound_verts: Vec<(usize, Vec3)>,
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
        parse_fbx_arrays(&data, 27, data.len(), ver >= 7500, &mut verts_raw, &mut poly_idx);
        if verts_raw.len() < 9 || poly_idx.is_empty() {
            return None;
        }

        // Convert raw vertices to Vec3 and align height/feet to MixamoRig::default()
        let mut raw: Vec<Vec3> = verts_raw
            .chunks_exact(3)
            .map(|c| Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32))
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

        // Auto-bind each vertex to its nearest Mixamo body bone in UE4 A-pose (-/+ 45 deg arms)
        let mut bind_local = [Mat3::IDENTITY; BONE_COUNT];
        bind_local[16] = Mat3::from_rotation_z(-45.0_f32.to_radians());
        bind_local[17] = Mat3::from_rotation_z(45.0_f32.to_radians());
        let (bind_pos, bind_rot) = rig.fk(rig.rest[0], &bind_local);

        let mut segs: Vec<(usize, Vec3, Vec3)> = Vec::with_capacity(BODY_BONE_COUNT);
        for j in 0..BODY_BONE_COUNT {
            let a = bind_pos[j];
            let child = (1..BODY_BONE_COUNT)
                .find(|&c| rig.parents[c] as usize == j)
                .map(|c| bind_pos[c])
                .unwrap_or_else(|| a + bind_rot[j] * rig.ends[j]);
            segs.push((j, a, child));
        }

        let hip_y = bind_pos[0].y;

        let bound_verts = raw
            .into_iter()
            .map(|v| {
                // Torso half-width in dummy.fbx: ~0.195 at pecs/shoulders, ~0.175 at ribs/waist.
                // Everything lateral to torso_max_x (and above hip_y - 0.20 for hanging hands) is arm/hand.
                let torso_max_x = if v.y >= 1.28 { 0.195 } else { 0.175 };
                let mut best_j = 0usize;
                let mut best_d2 = f32::INFINITY;
                for &(j, a, b) in &segs {
                    let allowed = match j {
                        16 | 18 | 20 => v.x >= torso_max_x && v.y >= hip_y - 0.25,
                        17 | 19 | 21 => v.x <= -torso_max_x && v.y >= hip_y - 0.25,
                        1 | 4 | 7 | 10 => v.x >= -0.015 && v.y <= hip_y + 0.04,
                        2 | 5 | 8 | 11 => v.x <= 0.015 && v.y <= hip_y + 0.04,
                        _ => v.x.abs() < torso_max_x || v.y > 1.44,
                    };
                    if !allowed {
                        continue;
                    }
                    let ab = b - a;
                    let len2 = ab.length_squared().max(1e-6);
                    let t = ((v - a).dot(ab) / len2).clamp(0.0, 1.0);
                    let d2 = (v - (a + ab * t)).length_squared();
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_j = j;
                    }
                }
                (best_j, bind_rot[best_j].transpose() * (v - bind_pos[best_j]))
            })
            .collect();

        Some(Self { bound_verts, triangles })
    }

    pub fn deform(&self, pose: &PoseFrame) -> Vec<Vec3> {
        self.bound_verts
            .iter()
            .map(|&(j, off)| pose.world_positions[j] + pose.world_rotations[j] * off)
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
                    .chunks_exact(8)
                    .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                    .collect();
            }
        } else if name == b"PolygonVertexIndex" && pstart + 13 <= end_off && data[pstart] == b'i' {
            if let Some(bytes) = decode_fbx_array(&data[pstart + 1..end_off]) {
                *poly_idx = bytes
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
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
