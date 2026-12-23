//! Binary FBX mesh loader and embedded skin-cluster binder for `assets/dummy_rigged.fbx`.

use flate2::read::ZlibDecoder;
use glam::{Mat3, Vec3};
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::Path;

use crate::skeleton::{bone, MixamoRig, PoseFrame, BODY_BONE_COUNT, BONE_COUNT, FACE_BONE_COUNT};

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

const SKIN_BONES: usize = BONE_COUNT - FACE_BONE_COUNT;

impl MannequinMesh {
    pub fn load_from_fbx(path: &Path, rig: &MixamoRig) -> Option<Self> {
        let data = std::fs::read(path).ok()?;
        if data.len() < 27 || !data.starts_with(b"Kaydara FBX Binary") {
            return None;
        }
        let ver = u32::from_le_bytes(data[23..27].try_into().ok()?);
        let mesh = parse_fbx_mesh(&data, ver >= 7500)?;
        if mesh.verts.len() < 9 || mesh.poly_idx.is_empty() {
            return None;
        }

        // Convert raw vertices to Vec3 and align height/feet to `rig`
        let mut raw: Vec<Vec3> = mesh
            .verts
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
        let rig_h = (rig.rest[bone::HEAD].y + 0.2314 * rig.scale).max(1.2);
        let s = rig_h / mesh_h;
        for v in &mut raw {
            v.x *= s;
            v.y = (v.y - min_y) * s;
            v.z *= s;
        }

        // Triangulate FBX PolygonVertexIndex (negative index marks polygon end via `!idx`)
        let mut triangles = Vec::with_capacity(mesh.poly_idx.len());
        let mut poly: Vec<u32> = Vec::with_capacity(4);
        for &idx in &mesh.poly_idx {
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

        let bound_verts = if !mesh.clusters.is_empty() {
            bind_from_clusters(&raw, rig, &mesh.clusters)
        } else {
            bind_geometric(&raw, rig)
        };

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

fn bind_from_clusters(raw: &[Vec3], rig: &MixamoRig, clusters: &[SkinCluster]) -> Vec<BoundVertex> {
    let mut bind_rot = [Mat3::IDENTITY; BONE_COUNT];
    for j in [
        bone::L_THIGH,
        bone::R_THIGH,
        bone::L_LEG,
        bone::R_LEG,
        bone::L_ARM,
        bone::R_ARM,
        bone::L_FOREARM,
        bone::R_FOREARM,
    ] {
        bind_rot[j] = rig.alignment[j];
    }
    let l_hand = bind_rot[bone::L_FOREARM];
    let r_hand = bind_rot[bone::R_FOREARM];
    bind_rot[bone::L_HAND] = l_hand;
    bind_rot[bone::R_HAND] = r_hand;
    bind_rot[bone::L_FINGERS..bone::R_FINGERS].fill(l_hand);
    bind_rot[bone::R_FINGERS..SKIN_BONES].fill(r_hand);
    let root_bind = rig.rest[bone::ROOT] - Vec3::new(0.0, rig.rest[bone::L_TOE].y - 0.024, 0.0);
    let bind_pos = rig.points_from_world(root_bind, &bind_rot);

    let mut per_vert = vec![[0.0_f32; SKIN_BONES]; raw.len()];
    for cluster in clusters {
        let Some(bone_idx) = map_arp_cluster_bone(&cluster.name, rig) else {
            continue;
        };
        for (&vi, &w) in cluster.indexes.iter().zip(&cluster.weights) {
            if let Some(slot) = usize::try_from(vi).ok().and_then(|idx| per_vert.get_mut(idx)) {
                if w > 0.0 {
                    slot[bone_idx] += w as f32;
                }
            }
        }
    }

    raw.iter()
        .enumerate()
        .map(|(vi, &v)| {
            let mut b0 = 0usize;
            let mut w0 = 0.0_f32;
            let mut b1 = 0usize;
            let mut w1 = 0.0_f32;
            for (j, &w) in per_vert[vi].iter().enumerate() {
                if w > w0 {
                    b1 = b0;
                    w1 = w0;
                    b0 = j;
                    w0 = w;
                } else if w > w1 {
                    b1 = j;
                    w1 = w;
                }
            }
            if w0 <= 1e-6 {
                b0 = (0..SKIN_BONES)
                    .min_by(|&a, &b| {
                        (v - bind_pos[a])
                            .length_squared()
                            .total_cmp(&(v - bind_pos[b]).length_squared())
                    })
                    .unwrap_or(0);
                return BoundVertex {
                    bones: [b0, b0],
                    offsets: [bind_rot[b0].transpose() * (v - bind_pos[b0]), Vec3::ZERO],
                    weights: [1.0, 0.0],
                };
            }
            let sum = w0 + w1;
            let (w0, w1) = if w1 > 1e-5 { (w0 / sum, w1 / sum) } else { (1.0, 0.0) };
            BoundVertex {
                bones: [b0, b1],
                offsets: [
                    bind_rot[b0].transpose() * (v - bind_pos[b0]),
                    bind_rot[b1].transpose() * (v - bind_pos[b1]),
                ],
                weights: [w0, w1],
            }
        })
        .collect()
}

fn map_arp_cluster_bone(name: &str, rig: &MixamoRig) -> Option<usize> {
    if let Some(idx) = rig.names[..SKIN_BONES].iter().position(|n| n == name) {
        return Some(idx);
    }
    let is_left = name.contains(".l");
    let is_right = name.contains(".r");
    let side = |l: usize, r: usize| if is_left { Some(l) } else if is_right { Some(r) } else { None };
    if name.starts_with("foot.") {
        side(bone::L_FOOT, bone::R_FOOT)
    } else if name.starts_with("thigh_") {
        side(bone::L_THIGH, bone::R_THIGH)
    } else if name.starts_with("leg_") {
        side(bone::L_LEG, bone::R_LEG)
    } else if name.starts_with("arm_") || name.starts_with("c_arm_twist_offset") {
        side(bone::L_ARM, bone::R_ARM)
    } else if name.starts_with("forearm_") {
        side(bone::L_FOREARM, bone::R_FOREARM)
    } else if name.ends_with("_base.l")
        || name.ends_with("_base.r")
        || name.starts_with("hand_ref")
    {
        side(bone::L_HAND, bone::R_HAND)
    } else if name.starts_with("thumb1_ref") {
        side(bone::L_FINGERS, bone::R_FINGERS)
    } else if name.starts_with("subneck_") {
        Some(bone::NECK)
    } else {
        None
    }
}

fn bind_geometric(raw: &[Vec3], rig: &MixamoRig) -> Vec<BoundVertex> {
    // Auto-bind unskinned meshes to the nearest body bone in A-pose
    let rig_h = (rig.rest[bone::HEAD].y + 0.1965 * rig.scale).max(1.2);
    let mut bind_local = [Mat3::IDENTITY; BONE_COUNT];
        for (sign, shoulder, arm, forearm, hand) in [
            (1.0_f32, bone::L_SHOULDER, bone::L_ARM, bone::L_FOREARM, bone::L_HAND),
            (-1.0_f32, bone::R_SHOULDER, bone::R_ARM, bone::R_FOREARM, bone::R_HAND),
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

        let mut segs = Vec::with_capacity(SKIN_BONES);
        for j in 0..SKIN_BONES {
            let a = bind_pos[j];
            let child = if j == bone::L_HAND || j == bone::R_HAND {
                // Palm runs from the wrist toward the middle knuckle, not the
                // first child (the thumb), and has no terminal end vector.
                bind_pos[if j == bone::L_HAND {
                    bone::L_MIDDLE1
                } else {
                    bone::R_MIDDLE1
                }]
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

        let hip_y = bind_pos[bone::L_THIGH].y;
        let mesh_scale = rig_h / 1.68;

        let bind_vertex = |v: Vec3, gate: bool| -> BoundVertex {
            // Torso half-width in dummy.fbx scaled to the current rig height.
            let torso_max_x = (if v.y >= 1.28 * mesh_scale { 0.195 } else { 0.175 }) * mesh_scale;
            let mut best = [(0usize, f32::INFINITY); 2];
            for &(j, a, b) in &segs {
                if j >= BODY_BONE_COUNT {
                    let (wrist, knuckle, sign) = if j < bone::R_FINGERS {
                        (bone::L_HAND, bone::L_MIDDLE1, 1.0)
                    } else {
                        (bone::R_HAND, bone::R_MIDDLE1, -1.0)
                    };
                    let palm = bind_pos[knuckle] - bind_pos[wrist];
                    let local = v - bind_pos[wrist];
                    let is_thumb = matches!(
                        j,
                        x if (bone::L_FINGERS..bone::L_FINGERS + 3).contains(&x)
                            || (bone::R_FINGERS..bone::R_FINGERS + 3).contains(&x)
                    );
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
                        bone::L_ARM | bone::L_FOREARM | bone::L_HAND => {
                            v.x >= torso_max_x && v.y >= hip_y - 0.25 * mesh_scale
                        }
                        bone::R_ARM | bone::R_FOREARM | bone::R_HAND => {
                            v.x <= -torso_max_x && v.y >= hip_y - 0.25 * mesh_scale
                        }
                        bone::L_SHOULDER => {
                            v.x >= torso_max_x - 0.04 * mesh_scale && v.y >= 1.26 * mesh_scale
                        }
                        bone::R_SHOULDER => {
                            v.x <= -(torso_max_x - 0.04 * mesh_scale) && v.y >= 1.26 * mesh_scale
                        }
                        bone::L_THIGH | bone::L_LEG | bone::L_FOOT | bone::L_TOE => {
                            v.x >= -0.015 * mesh_scale && v.y <= hip_y + 0.04 * mesh_scale
                        }
                        bone::R_THIGH | bone::R_LEG | bone::R_FOOT | bone::R_TOE => {
                            v.x <= 0.015 * mesh_scale && v.y <= hip_y + 0.04 * mesh_scale
                        }
                        _ => v.x.abs() < torso_max_x || v.y > 1.44 * mesh_scale,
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
        bound_verts
}

struct ParsedFbxMesh {
    verts: Vec<f64>,
    poly_idx: Vec<i32>,
    clusters: Vec<SkinCluster>,
}

struct SkinCluster {
    name: String,
    indexes: Vec<i32>,
    weights: Vec<f64>,
}

struct FbxNode {
    prop_start: usize,
    child_start: usize,
    end: usize,
    name_start: usize,
    name_end: usize,
}

fn iter_fbx_nodes(data: &[u8], mut pos: usize, end: usize, is_7500: bool) -> Vec<FbxNode> {
    let hdr_sz = if is_7500 { 25 } else { 13 };
    let mut out = Vec::new();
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
        let Some(child_start) = pstart.checked_add(prop_len) else {
            break;
        };
        if child_start > end_off {
            break;
        }
        out.push(FbxNode {
            prop_start: pstart,
            child_start,
            end: end_off,
            name_start,
            name_end: pstart,
        });
        pos = end_off;
    }
    out
}

fn read_fbx_i64(data: &[u8], pos: usize) -> Option<(i64, usize)> {
    (data.get(pos) == Some(&b'L')).then(|| {
        let bytes = data.get(pos + 1..pos + 9)?;
        Some((i64::from_le_bytes(bytes.try_into().ok()?), pos + 9))
    })?
}

fn read_fbx_str(data: &[u8], pos: usize) -> Option<(&str, usize)> {
    if data.get(pos) != Some(&b'S') {
        return None;
    }
    let len = u32::from_le_bytes(data.get(pos + 1..pos + 5)?.try_into().ok()?) as usize;
    let s = std::str::from_utf8(data.get(pos + 5..pos + 5 + len)?).ok()?;
    Some((s, pos + 5 + len))
}

fn parse_fbx_mesh(data: &[u8], is_7500: bool) -> Option<ParsedFbxMesh> {
    let top = iter_fbx_nodes(data, 27, data.len(), is_7500);
    let objs = top.iter().find(|n| &data[n.name_start..n.name_end] == b"Objects")?;
    let conns = top.iter().find(|n| &data[n.name_start..n.name_end] == b"Connections");

    let mut target_uid = None;
    let mut best_verts: Vec<f64> = Vec::new();
    let mut best_poly: Vec<i32> = Vec::new();
    let mut skin_uids = HashSet::new();
    let mut all_clusters: HashMap<i64, SkinCluster> = HashMap::new();

    for node in iter_fbx_nodes(data, objs.child_start, objs.end, is_7500) {
        let tag = &data[node.name_start..node.name_end];
        if tag == b"Geometry" {
            let Some((uid, _)) = read_fbx_i64(data, node.prop_start) else {
                continue;
            };
            let (mut verts, mut poly_idx) = (Vec::new(), Vec::new());
            for child in iter_fbx_nodes(data, node.child_start, node.end, is_7500) {
                let cname = &data[child.name_start..child.name_end];
                if cname == b"Vertices" && data.get(child.prop_start) == Some(&b'd') {
                    if let Some(bytes) = decode_fbx_array(&data[child.prop_start + 1..child.end]) {
                        verts = bytes
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .copied()
                            .map(f64::from_le_bytes)
                            .collect();
                    }
                } else if cname == b"PolygonVertexIndex" && data.get(child.prop_start) == Some(&b'i')
                {
                    if let Some(bytes) = decode_fbx_array(&data[child.prop_start + 1..child.end]) {
                        poly_idx = bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .copied()
                            .map(i32::from_le_bytes)
                            .collect();
                    }
                }
            }
            if verts.len() > best_verts.len() && !poly_idx.is_empty() {
                target_uid = Some(uid);
                best_verts = verts;
                best_poly = poly_idx;
            }
        } else if tag == b"Deformer" {
            let Some((uid, nx)) = read_fbx_i64(data, node.prop_start) else {
                continue;
            };
            let Some((raw_name, nx)) = read_fbx_str(data, nx) else {
                continue;
            };
            let Some((sub, _)) = read_fbx_str(data, nx) else {
                continue;
            };
            let name = raw_name.split('\0').next().unwrap_or(raw_name).to_string();
            if sub == "Skin" {
                skin_uids.insert(uid);
            } else if sub == "Cluster" {
                let (mut indexes, mut weights) = (Vec::new(), Vec::new());
                for child in iter_fbx_nodes(data, node.child_start, node.end, is_7500) {
                    let cname = &data[child.name_start..child.name_end];
                    if cname == b"Indexes" && data.get(child.prop_start) == Some(&b'i') {
                        if let Some(bytes) =
                            decode_fbx_array(&data[child.prop_start + 1..child.end])
                        {
                            indexes = bytes
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .copied()
                                .map(i32::from_le_bytes)
                                .collect();
                        }
                    } else if cname == b"Weights" && child.prop_start < child.end {
                        let dt = data[child.prop_start];
                        if let Some(bytes) =
                            decode_fbx_array(&data[child.prop_start + 1..child.end])
                        {
                            weights = if dt == b'd' {
                                bytes
                                    .as_chunks::<8>()
                                    .0
                                    .iter()
                                    .copied()
                                    .map(f64::from_le_bytes)
                                    .collect()
                            } else if dt == b'f' {
                                bytes
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .copied()
                                    .map(|b| f32::from_le_bytes(b) as f64)
                                    .collect()
                            } else {
                                Vec::new()
                            };
                        }
                    }
                }
                if !indexes.is_empty() && indexes.len() == weights.len() {
                    all_clusters.insert(
                        uid,
                        SkinCluster {
                            name,
                            indexes,
                            weights,
                        },
                    );
                }
            }
        }
    }

    let geo_uid = target_uid?;
    let mut linked_skins = HashSet::new();
    let mut linked_clusters = Vec::new();
    if let Some(conns) = conns {
        let mut pairs = Vec::new();
        for c in iter_fbx_nodes(data, conns.child_start, conns.end, is_7500) {
            if &data[c.name_start..c.name_end] != b"C" {
                continue;
            }
            if let Some((_, nx)) = read_fbx_str(data, c.prop_start) {
                if let Some((src, nx)) = read_fbx_i64(data, nx) {
                    if let Some((dst, _)) = read_fbx_i64(data, nx) {
                        if dst == geo_uid && skin_uids.contains(&src) {
                            linked_skins.insert(src);
                        }
                        pairs.push((src, dst));
                    }
                }
            }
        }
        for (src, dst) in pairs {
            if linked_skins.contains(&dst) {
                if let Some(cluster) = all_clusters.remove(&src) {
                    linked_clusters.push(cluster);
                }
            }
        }
    }

    Some(ParsedFbxMesh {
        verts: best_verts,
        poly_idx: best_poly,
        clusters: linked_clusters,
    })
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
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/dummy_rigged.fbx");
        let mesh = MannequinMesh::load_from_fbx(&path, &rig).expect("bundled rigged mannequin");
        let rest = PoseFrame::neutral(&rig, 0, 0.0, rig.rest[0]);
        let before = mesh.deform(&rest);
        for (base, sign) in [(bone::L_FINGERS, 1.0_f32), (bone::R_FINGERS, -1.0)] {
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
