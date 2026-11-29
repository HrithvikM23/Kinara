//! Binary FBX 7.4 skeleton and animation exporter matching `ref/mocap/fbx_writer.py`.
//!
//! Node defaults carry the registered rest pose (`PreRotation` carries parent-relative axes).
//! Only `Hips` has animated `Lcl Translation`; all 52 bones have animated `Lcl Rotation` XYZ (deg).
//! Terminal leaf bones include `<bone>_end` markers so Blender/Maya preserve tip lengths.

use anyhow::{bail, Result};
use glam::{DMat3, DMat4, DVec3, DVec4};
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use crate::export::coords::{continuous_angles, mat3_to_euler_xyz_rad, ExportBinding};
use crate::skeleton::{MixamoRig, PoseFrame, BONE_COUNT, FBX_TIME_UNIT};

const FBX_MAGIC: &[u8; 23] = b"Kaydara FBX Binary  \0\x1a\0";
const FBX_VERSION: u32 = 7400;
const FBX_FOOTER_UUID_1: [u8; 16] = [
    0xfa, 0xbc, 0xab, 0x09, 0xd0, 0xc8, 0xd4, 0x66, 0xb1, 0x76, 0xfb, 0x83, 0x1c, 0xf7, 0x26, 0x7e,
];
const FBX_FOOTER_UUID_2: [u8; 16] = [
    0xf8, 0x5a, 0x8c, 0x6a, 0xde, 0xf5, 0xd9, 0x7e, 0xec, 0xe9, 0x0c, 0xe3, 0x75, 0x8f, 0x29, 0x0b,
];

enum Prop<'a> {
    Str(&'a str),
    StrOwned(String),
    I32(i32),
    I64(i64),
    F64(f64),
    ArrI32(&'a [i32]),
    ArrI64(&'a [i64]),
    ArrF32(&'a [f32]),
    ArrF64(&'a [f64]),
}

impl<'a> Prop<'a> {
    fn write_to<W: Write>(&self, w: &mut W) -> Result<()> {
        match self {
            Prop::Str(s) => {
                let b = s.as_bytes();
                w.write_all(b"S")?;
                w.write_all(&(b.len() as u32).to_le_bytes())?;
                w.write_all(b)?;
            }
            Prop::StrOwned(s) => {
                let b = s.as_bytes();
                w.write_all(b"S")?;
                w.write_all(&(b.len() as u32).to_le_bytes())?;
                w.write_all(b)?;
            }
            Prop::I32(v) => {
                w.write_all(b"I")?;
                w.write_all(&v.to_le_bytes())?;
            }
            Prop::I64(v) => {
                w.write_all(b"L")?;
                w.write_all(&v.to_le_bytes())?;
            }
            Prop::F64(v) => {
                w.write_all(b"D")?;
                w.write_all(&v.to_le_bytes())?;
            }
            Prop::ArrI32(arr) => write_array_header(w, b'i', arr.len(), arr.len() * 4, |out| {
                for &v in *arr {
                    out.write_all(&v.to_le_bytes())?;
                }
                Ok(())
            })?,
            Prop::ArrI64(arr) => write_array_header(w, b'l', arr.len(), arr.len() * 8, |out| {
                for &v in *arr {
                    out.write_all(&v.to_le_bytes())?;
                }
                Ok(())
            })?,
            Prop::ArrF32(arr) => write_array_header(w, b'f', arr.len(), arr.len() * 4, |out| {
                for &v in *arr {
                    out.write_all(&v.to_le_bytes())?;
                }
                Ok(())
            })?,
            Prop::ArrF64(arr) => write_array_header(w, b'd', arr.len(), arr.len() * 8, |out| {
                for &v in *arr {
                    out.write_all(&v.to_le_bytes())?;
                }
                Ok(())
            })?,
        }
        Ok(())
    }
}

fn write_array_header<W: Write, F: FnOnce(&mut W) -> Result<()>>(
    w: &mut W,
    tag: u8,
    count: usize,
    byte_len: usize,
    write_body: F,
) -> Result<()> {
    w.write_all(&[tag])?;
    w.write_all(&(count as u32).to_le_bytes())?;
    w.write_all(&0u32.to_le_bytes())?; // uncompressed standard FBX 7.4 encoding = 0
    w.write_all(&(byte_len as u32).to_le_bytes())?;
    write_body(w)
}

fn begin_elem<W: Write + Seek>(
    w: &mut W,
    name: &str,
    props: &[Prop<'_>],
) -> Result<(u64, u64)> {
    let start = w.stream_position()?;
    w.write_all(&[0u8; 13])?;
    w.write_all(name.as_bytes())?;
    let prop_start = w.stream_position()?;
    for p in props {
        p.write_to(w)?;
    }
    let prop_size = w.stream_position()? - prop_start;
    Ok((start, prop_size))
}

fn end_elem<W: Write + Seek>(
    w: &mut W,
    name: &str,
    num_props: usize,
    state: (u64, u64),
    has_children: bool,
) -> Result<()> {
    if has_children {
        w.write_all(&[0u8; 13])?;
    }
    let end = w.stream_position()?;
    if end >= u32::MAX as u64 {
        bail!("FBX exceeds 4 GiB FBX 7.4 limit; split the clip");
    }
    let (start, prop_size) = state;
    w.seek(SeekFrom::Start(start))?;
    w.write_all(&(end as u32).to_le_bytes())?;
    w.write_all(&(num_props as u32).to_le_bytes())?;
    w.write_all(&(prop_size as u32).to_le_bytes())?;
    w.write_all(&[name.len() as u8])?;
    w.seek(SeekFrom::Start(end))?;
    Ok(())
}

fn write_leaf<W: Write + Seek>(w: &mut W, name: &str, props: &[Prop<'_>]) -> Result<()> {
    let s = begin_elem(w, name, props)?;
    end_elem(w, name, props.len(), s, false)
}

fn write_prop<W: Write + Seek>(
    w: &mut W,
    name: &str,
    kind: &str,
    subtype: &str,
    flags: &str,
    vals: &[Prop<'_>],
) -> Result<()> {
    let mut all = Vec::with_capacity(4 + vals.len());
    all.push(Prop::Str(name));
    all.push(Prop::Str(kind));
    all.push(Prop::Str(subtype));
    all.push(Prop::Str(flags));
    let s = begin_elem(w, "P", &[])?;
    let prop_start = w.stream_position()?;
    for p in all.iter().chain(vals.iter()) {
        p.write_to(w)?;
    }
    let prop_size = w.stream_position()? - prop_start;
    end_elem(w, "P", 4 + vals.len(), (s.0, prop_size), false)
}

struct Conn(bool, i64, i64, Option<String>);

fn write_conn<W: Write + Seek>(w: &mut W, c: &Conn) -> Result<()> {
    if let Some(ref prop_name) = c.3 {
        write_leaf(
            w,
            "C",
            &[
                Prop::Str(if c.0 { "OP" } else { "OO" }),
                Prop::I64(c.1),
                Prop::I64(c.2),
                Prop::Str(prop_name),
            ],
        )
    } else {
        write_leaf(
            w,
            "C",
            &[Prop::Str("OO"), Prop::I64(c.1), Prop::I64(c.2)],
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestPose {
    T,
    A,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FbxExportOptions {
    pub rest_pose: Option<RestPose>,
    pub prepend_tpose: bool,
}

/// Exports 52-bone animation frames into Binary FBX 7.4 (`ref/mocap/fbx_writer.py`).
pub fn export_to_fbx(path: &Path, rig: &MixamoRig, frames: &[PoseFrame], fps: f64) -> Result<()> {
    export_to_fbx_with_options(path, rig, frames, fps, FbxExportOptions::default())
}

/// Exports 52-bone animation frames into Binary FBX 7.4 with optional A/T bind rest pose and leading T-pose key.
pub fn export_to_fbx_with_options(
    path: &Path,
    rig: &MixamoRig,
    frames: &[PoseFrame],
    fps: f64,
    options: FbxExportOptions,
) -> Result<()> {
    if frames.is_empty() || !fps.is_finite() || fps <= 0.0 {
        bail!("Cannot export empty frames or invalid fps ({fps}) to FBX");
    }

    let binding = ExportBinding::from_rig(rig);
    let rig_name = "KinaraAnimation";
    let key_count = frames.len() + usize::from(options.prepend_tpose);
    let times: Vec<i64> = (0..key_count)
        .map(|i| ((i as f64 / fps) * FBX_TIME_UNIT as f64).round() as i64)
        .collect();
    let stop_time = *times.last().unwrap_or(&0);

    // Physical rest world axes F_j = basis[j] * display[j] and world positions aligned to bind origin.
    let rest_frames: [DMat3; BONE_COUNT] =
        std::array::from_fn(|j| binding.basis[j] * binding.display[j]);
    let mut bind_positions = [DVec3::ZERO; BONE_COUNT];
    bind_positions[0] = DVec3::new(
        (rig.rest[7].x as f64 + rig.rest[8].x as f64) * 0.5,
        -(rig.rest[10].y.min(rig.rest[11].y) as f64),
        (rig.rest[7].z as f64 + rig.rest[8].z as f64) * 0.5,
    );
    // Use exact binding rest positions projected into world Y-up meters so feet sit at Y = 0.
    for j in 0..BONE_COUNT {
        let p = binding.parents[j];
        bind_positions[j] = if p < 0 {
            rig.rest[0].as_dvec3()
                - DVec3::new(
                    (rig.rest[7].x + rig.rest[8].x) as f64 * 0.5,
                    rig.rest[10].y.min(rig.rest[11].y) as f64,
                    (rig.rest[7].z + rig.rest[8].z) as f64 * 0.5,
                )
        } else {
            bind_positions[p as usize]
                + rest_frames[p as usize] * (binding.display[p as usize].transpose() * (binding.rest[j] - binding.rest[p as usize]))
        };
    }

    let local_rest: [DMat3; BONE_COUNT] = std::array::from_fn(|j| {
        let p = binding.parents[j];
        if p < 0 {
            rest_frames[j]
        } else {
            rest_frames[p as usize].transpose() * rest_frames[j]
        }
    });

    // Optional A-pose (-45 deg arm bind) matching `ref/mocap/fbx_writer.py::_arm_bind`
    let mut bind_axes = rest_frames;
    let mut arm_defaults = [None::<DMat3>; BONE_COUNT];
    if let Some(rp) = options.rest_pose {
        let target_ang = if rp == RestPose::A { -45.0_f64.to_radians() } else { 0.0 };
        for (arm, elbow, sign) in [(16usize, 18usize, 1.0_f64), (17usize, 19usize, -1.0_f64)] {
            let dir = bind_positions[elbow] - bind_positions[arm];
            let horiz = dir.x.hypot(dir.z);
            let axis = if horiz >= 1e-10 {
                DVec3::new(-dir.z, 0.0, dir.x) / horiz
            } else {
                DVec3::new(0.0, 0.0, sign)
            };
            let delta_ang = target_ang - dir.y.atan2(horiz);
            let rot = DMat3::from_axis_angle(axis, delta_ang);
            let mut subtree = [false; BONE_COUNT];
            subtree[arm] = true;
            for j in (arm + 1)..BONE_COUNT {
                subtree[j] = subtree[binding.parents[j] as usize];
            }
            let pivot = bind_positions[arm];
            for j in arm..BONE_COUNT {
                if subtree[j] {
                    bind_positions[j] = rot * (bind_positions[j] - pivot) + pivot;
                    bind_axes[j] = rot * rest_frames[j];
                }
            }
            arm_defaults[arm] = Some(rest_frames[arm].transpose() * bind_axes[arm]);
        }
    }

    let file = File::create(path)?;
    let mut out = BufWriter::new(file);

    out.write_all(FBX_MAGIC)?;
    out.write_all(&FBX_VERSION.to_le_bytes())?;

    // FBXHeaderExtension
    let h_elem = begin_elem(&mut out, "FBXHeaderExtension", &[])?;
    write_leaf(&mut out, "FBXHeaderVersion", &[Prop::I32(1003)])?;
    write_leaf(&mut out, "FBXVersion", &[Prop::I32(FBX_VERSION as i32)])?;
    write_leaf(&mut out, "Creator", &[Prop::Str("Kinara")])?;
    end_elem(&mut out, "FBXHeaderExtension", 0, h_elem, true)?;

    // GlobalSettings
    let gs_elem = begin_elem(&mut out, "GlobalSettings", &[])?;
    write_leaf(&mut out, "Version", &[Prop::I32(1000)])?;
    let p70 = begin_elem(&mut out, "Properties70", &[])?;
    for (k, v) in [
        ("UpAxis", 1),
        ("UpAxisSign", 1),
        ("FrontAxis", 2),
        ("FrontAxisSign", 1),
        ("CoordAxis", 0),
        ("CoordAxisSign", 1),
    ] {
        write_prop(&mut out, k, "int", "Integer", "", &[Prop::I32(v)])?;
    }
    write_prop(&mut out, "UnitScaleFactor", "double", "Number", "", &[Prop::F64(100.0)])?;
    write_prop(&mut out, "OriginalUnitScaleFactor", "double", "Number", "", &[Prop::F64(100.0)])?;
    write_prop(&mut out, "TimeMode", "enum", "", "", &[Prop::I32(14)])?;
    write_prop(&mut out, "CustomFrameRate", "double", "Number", "", &[Prop::F64(fps)])?;
    write_prop(&mut out, "TimeSpanStart", "KTime", "", "", &[Prop::I64(0)])?;
    write_prop(&mut out, "TimeSpanStop", "KTime", "", "", &[Prop::I64(stop_time)])?;
    end_elem(&mut out, "Properties70", 0, p70, true)?;
    end_elem(&mut out, "GlobalSettings", 0, gs_elem, true)?;

    // Documents
    let docs_elem = begin_elem(&mut out, "Documents", &[])?;
    write_leaf(&mut out, "Count", &[Prop::I32(1)])?;
    let doc_elem = begin_elem(
        &mut out,
        "Document",
        &[Prop::I64(800), Prop::Str("Scene"), Prop::Str("Scene")],
    )?;
    let dp = begin_elem(&mut out, "Properties70", &[])?;
    end_elem(&mut out, "Properties70", 0, dp, false)?;
    write_leaf(&mut out, "RootNode", &[Prop::I64(0)])?;
    end_elem(&mut out, "Document", 3, doc_elem, true)?;
    end_elem(&mut out, "Documents", 0, docs_elem, true)?;

    // References
    write_leaf(&mut out, "References", &[])?;

    let mut is_parent = [false; BONE_COUNT];
    for &p in &binding.parents[1..] {
        if p >= 0 {
            is_parent[p as usize] = true;
        }
    }
    let leaf_count = is_parent.iter().filter(|&&has_child| !has_child).count();
    let static_obj_count = 1 + BONE_COUNT * 2 + leaf_count * 2 + 3; // armature + limbs + attrs + ends + bindpose + stack + layer

    let defs_elem = begin_elem(&mut out, "Definitions", &[])?;
    write_leaf(&mut out, "Version", &[Prop::I32(100)])?;
    write_leaf(&mut out, "Count", &[Prop::I32(static_obj_count as i32)])?;
    end_elem(&mut out, "Definitions", 0, defs_elem, true)?;

    // Objects
    let objs_elem = begin_elem(&mut out, "Objects", &[])?;
    let mut conns: Vec<Conn> = Vec::new();

    // Armature Null container 900
    let arm_name = format!("{rig_name}\0\x01Model");
    let arm_elem = begin_elem(
        &mut out,
        "Model",
        &[Prop::I64(900), Prop::Str(&arm_name), Prop::Str("Null")],
    )?;
    write_leaf(&mut out, "Version", &[Prop::I32(232)])?;
    let ap70 = begin_elem(&mut out, "Properties70", &[])?;
    end_elem(&mut out, "Properties70", 0, ap70, false)?;
    end_elem(&mut out, "Model", 3, arm_elem, true)?;
    conns.push(Conn(false, 900, 0, None));

    // 52 LimbNodes + NodeAttributes
    for (j, &local_rest_j) in local_rest.iter().enumerate() {
        let p = binding.parents[j];
        let id = 1000 + j as i64;
        let t = if p < 0 {
            bind_positions[0]
        } else {
            binding.display[p as usize].transpose() * (binding.rest[j] - binding.rest[p as usize])
        };
        let pre_deg = mat3_to_euler_xyz_rad(local_rest_j) * (180.0 / std::f64::consts::PI);
        let def_deg = arm_defaults[j]
            .map(|m| mat3_to_euler_xyz_rad(m) * (180.0 / std::f64::consts::PI))
            .unwrap_or(DVec3::ZERO);
        let model_name = format!("{}\0\x01Model", binding.names[j]);
        let m_elem = begin_elem(
            &mut out,
            "Model",
            &[Prop::I64(id), Prop::Str(&model_name), Prop::Str("LimbNode")],
        )?;
        write_leaf(&mut out, "Version", &[Prop::I32(232)])?;
        let mp70 = begin_elem(&mut out, "Properties70", &[])?;
        write_prop(
            &mut out,
            "Lcl Translation",
            "Lcl Translation",
            "",
            "A",
            &[Prop::F64(t.x), Prop::F64(t.y), Prop::F64(t.z)],
        )?;
        write_prop(
            &mut out,
            "Lcl Rotation",
            "Lcl Rotation",
            "",
            "A",
            &[Prop::F64(def_deg.x), Prop::F64(def_deg.y), Prop::F64(def_deg.z)],
        )?;
        write_prop(
            &mut out,
            "Lcl Scaling",
            "Lcl Scaling",
            "",
            "A",
            &[Prop::F64(1.0), Prop::F64(1.0), Prop::F64(1.0)],
        )?;
        write_prop(
            &mut out,
            "PreRotation",
            "Vector3D",
            "",
            "",
            &[Prop::F64(pre_deg.x), Prop::F64(pre_deg.y), Prop::F64(pre_deg.z)],
        )?;
        write_prop(&mut out, "RotationActive", "bool", "", "", &[Prop::I32(1)])?;
        write_prop(&mut out, "RotationOrder", "enum", "", "", &[Prop::I32(0)])?;
        write_prop(&mut out, "InheritType", "enum", "", "", &[Prop::I32(1)])?;
        end_elem(&mut out, "Properties70", 0, mp70, true)?;
        end_elem(&mut out, "Model", 3, m_elem, true)?;

        let attr_id = 2000 + j as i64;
        let attr_name = format!("{}\0\x01NodeAttribute", binding.names[j]);
        let a_elem = begin_elem(
            &mut out,
            "NodeAttribute",
            &[Prop::I64(attr_id), Prop::Str(&attr_name), Prop::Str("LimbNode")],
        )?;
        write_leaf(&mut out, "TypeFlags", &[Prop::Str("Skeleton")])?;
        end_elem(&mut out, "NodeAttribute", 3, a_elem, true)?;

        conns.push(Conn(false, attr_id, id, None));
        let parent_id = if p < 0 { 900 } else { 1000 + p as i64 };
        conns.push(Conn(false, id, parent_id, None));
    }

    // Terminal _end LimbNodes for leaf bones
    for (j, &has_child) in is_parent.iter().enumerate() {
        if has_child {
            continue;
        }
        let marker = 3000 + j as i64;
        let end_name = format!("{}_end\0\x01Model", binding.names[j]);
        let e_elem = begin_elem(
            &mut out,
            "Model",
            &[Prop::I64(marker), Prop::Str(&end_name), Prop::Str("LimbNode")],
        )?;
        write_leaf(&mut out, "Version", &[Prop::I32(232)])?;
        let ep70 = begin_elem(&mut out, "Properties70", &[])?;
        let tip = binding.tip_local[j];
        write_prop(
            &mut out,
            "Lcl Translation",
            "Lcl Translation",
            "",
            "A",
            &[Prop::F64(tip.x), Prop::F64(tip.y), Prop::F64(tip.z)],
        )?;
        end_elem(&mut out, "Properties70", 0, ep70, true)?;
        end_elem(&mut out, "Model", 3, e_elem, true)?;

        let attr_id = 4000 + j as i64;
        let attr_name = format!("{}_end\0\x01NodeAttribute", binding.names[j]);
        let a_elem = begin_elem(
            &mut out,
            "NodeAttribute",
            &[Prop::I64(attr_id), Prop::Str(&attr_name), Prop::Str("LimbNode")],
        )?;
        write_leaf(&mut out, "TypeFlags", &[Prop::Str("Skeleton")])?;
        end_elem(&mut out, "NodeAttribute", 3, a_elem, true)?;

        conns.push(Conn(false, attr_id, marker, None));
        conns.push(Conn(false, marker, 1000 + j as i64, None));
    }

    // BindPose 5000
    let bp_elem = begin_elem(
        &mut out,
        "Pose",
        &[Prop::I64(5000), Prop::Str("BindPose\0\x01Pose"), Prop::Str("BindPose")],
    )?;
    write_leaf(&mut out, "Type", &[Prop::Str("BindPose")])?;
    write_leaf(&mut out, "Version", &[Prop::I32(100)])?;
    write_leaf(&mut out, "NbPoseNodes", &[Prop::I32((1 + BONE_COUNT) as i32)])?;
    let id_m = DMat4::IDENTITY.to_cols_array();
    let pn0 = begin_elem(&mut out, "PoseNode", &[])?;
    write_leaf(&mut out, "Node", &[Prop::I64(900)])?;
    write_leaf(&mut out, "Matrix", &[Prop::ArrF64(&id_m)])?;
    end_elem(&mut out, "PoseNode", 0, pn0, true)?;
    for (j, &pos) in bind_positions.iter().enumerate() {
        let r = bind_axes[j];
        let m = DMat4::from_cols(
            DVec4::from((r.x_axis, 0.0)),
            DVec4::from((r.y_axis, 0.0)),
            DVec4::from((r.z_axis, 0.0)),
            DVec4::from((pos, 1.0)),
        )
        .to_cols_array();
        let pn = begin_elem(&mut out, "PoseNode", &[])?;
        write_leaf(&mut out, "Node", &[Prop::I64(1000 + j as i64)])?;
        write_leaf(&mut out, "Matrix", &[Prop::ArrF64(&m)])?;
        end_elem(&mut out, "PoseNode", 0, pn, true)?;
    }
    end_elem(&mut out, "Pose", 3, bp_elem, true)?;

    // AnimationStack 6000 & AnimationLayer 6001
    let stack_id = 6000_i64;
    let layer_id = 6001_i64;
    let as_elem = begin_elem(
        &mut out,
        "AnimationStack",
        &[Prop::I64(stack_id), Prop::Str("Motion\0\x01AnimStack"), Prop::Str("")],
    )?;
    let asp70 = begin_elem(&mut out, "Properties70", &[])?;
    for k in ["LocalStart", "ReferenceStart"] {
        write_prop(&mut out, k, "KTime", "", "", &[Prop::I64(0)])?;
    }
    for k in ["LocalStop", "ReferenceStop"] {
        write_prop(&mut out, k, "KTime", "", "", &[Prop::I64(stop_time)])?;
    }
    end_elem(&mut out, "Properties70", 0, asp70, true)?;
    end_elem(&mut out, "AnimationStack", 3, as_elem, true)?;

    let al_elem = begin_elem(
        &mut out,
        "AnimationLayer",
        &[Prop::I64(layer_id), Prop::Str("BaseLayer\0\x01AnimLayer"), Prop::Str("")],
    )?;
    let alp70 = begin_elem(&mut out, "Properties70", &[])?;
    end_elem(&mut out, "Properties70", 0, alp70, false)?;
    end_elem(&mut out, "AnimationLayer", 3, al_elem, true)?;
    conns.push(Conn(false, layer_id, stack_id, None));

    // Stream AnimationCurveNodes & AnimationCurves
    let mut next_id = 10_000_i64;
    let attr_flags = [4i32];
    let attr_data = [0.0f32; 4];
    let attr_ref_count = [key_count as i32];

    let mut write_curve_triple = |bone_id: i64, prop_kind: &str, tag: &str, values: &[DVec3]| -> Result<()> {
        let cid = next_id;
        next_id += 1;
        let cn_name = format!("{tag}\0\x01AnimCurveNode");
        let cn = begin_elem(
            &mut out,
            "AnimationCurveNode",
            &[Prop::I64(cid), Prop::StrOwned(cn_name), Prop::Str("")],
        )?;
        let cp70 = begin_elem(&mut out, "Properties70", &[])?;
        for axis in ["d|X", "d|Y", "d|Z"] {
            write_prop(&mut out, axis, "Number", "", "", &[Prop::F64(0.0)])?;
        }
        end_elem(&mut out, "Properties70", 0, cp70, true)?;
        end_elem(&mut out, "AnimationCurveNode", 3, cn, true)?;

        conns.push(Conn(false, cid, layer_id, None));
        conns.push(Conn(true, cid, bone_id, Some(prop_kind.to_string())));

        for (axis_idx, axis_label) in [(0usize, "d|X"), (1usize, "d|Y"), (2usize, "d|Z")] {
            let uid = next_id;
            next_id += 1;
            let key_vals: Vec<f32> = values
                .iter()
                .map(|v| match axis_idx {
                    0 => v.x as f32,
                    1 => v.y as f32,
                    _ => v.z as f32,
                })
                .collect();
            let c_elem = begin_elem(
                &mut out,
                "AnimationCurve",
                &[Prop::I64(uid), Prop::Str("\0\x01AnimCurve"), Prop::Str("")],
            )?;
            write_leaf(&mut out, "Default", &[Prop::F64(key_vals[0] as f64)])?;
            write_leaf(&mut out, "KeyVer", &[Prop::I32(4008)])?;
            write_leaf(&mut out, "KeyTime", &[Prop::ArrI64(&times)])?;
            write_leaf(&mut out, "KeyValueFloat", &[Prop::ArrF32(&key_vals)])?;
            write_leaf(&mut out, "KeyAttrFlags", &[Prop::ArrI32(&attr_flags)])?;
            write_leaf(&mut out, "KeyAttrDataFloat", &[Prop::ArrF32(&attr_data)])?;
            write_leaf(&mut out, "KeyAttrRefCount", &[Prop::ArrI32(&attr_ref_count)])?;
            end_elem(&mut out, "AnimationCurve", 3, c_elem, true)?;
            conns.push(Conn(true, uid, cid, Some(axis_label.to_string())));
        }
        Ok(())
    };

    for j in 0..BONE_COUNT {
        let p = binding.parents[j];
        let bone_id = 1000 + j as i64;
        if p < 0 {
            let mut positions: Vec<DVec3> = frames.iter().map(|f| f.root_pos.as_dvec3()).collect();
            if options.prepend_tpose {
                positions.insert(0, positions[0]);
            }
            write_curve_triple(bone_id, "Lcl Translation", "T", &positions)?;
        }

        let pre_t = local_rest[j].transpose();
        let mut rads: Vec<DVec3> = frames
            .iter()
            .map(|f| {
                let w_j = dmat3_from_mat3(f.world_rotations[j]) * rest_frames[j];
                let local = if p < 0 {
                    w_j
                } else {
                    let w_p = dmat3_from_mat3(f.world_rotations[p as usize]) * rest_frames[p as usize];
                    w_p.transpose() * w_j
                };
                mat3_to_euler_xyz_rad(pre_t * local)
            })
            .collect();
        continuous_angles(&mut rads);
        if options.prepend_tpose {
            let lead_mat = arm_defaults[j].unwrap_or(DMat3::IDENTITY);
            let mut pair = [rads[0], mat3_to_euler_xyz_rad(lead_mat)];
            continuous_angles(&mut pair);
            rads.insert(0, pair[1]);
        }
        let degs: Vec<DVec3> = rads.into_iter().map(|r| r * (180.0 / std::f64::consts::PI)).collect();
        write_curve_triple(bone_id, "Lcl Rotation", "R", &degs)?;
    }

    end_elem(&mut out, "Objects", 0, objs_elem, true)?;

    // Connections
    let conn_elem = begin_elem(&mut out, "Connections", &[])?;
    for c in &conns {
        write_conn(&mut out, c)?;
    }
    end_elem(&mut out, "Connections", 0, conn_elem, true)?;

    // Takes
    let takes_elem = begin_elem(&mut out, "Takes", &[])?;
    write_leaf(&mut out, "Current", &[Prop::Str("Motion")])?;
    end_elem(&mut out, "Takes", 0, takes_elem, true)?;

    // End sentinel for root Objects + Footer
    out.write_all(&[0u8; 13])?;
    out.write_all(&FBX_FOOTER_UUID_1)?;
    let pad = (16 - (out.stream_position()? % 16)) % 16;
    if pad > 0 {
        out.write_all(&vec![0u8; pad as usize])?;
    }
    out.write_all(&FBX_VERSION.to_le_bytes())?;
    out.write_all(&[0u8; 120])?;
    out.write_all(&FBX_FOOTER_UUID_2)?;
    out.flush()?;
    Ok(())
}

fn dmat3_from_mat3(m: glam::Mat3) -> DMat3 {
    DMat3::from_cols(
        m.x_axis.as_dvec3(),
        m.y_axis.as_dvec3(),
        m.z_axis.as_dvec3(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use std::io::Read;

    #[test]
    fn test_export_binary_fbx_valid_structure_and_rest_keys() {
        let rig = MixamoRig::default();
        let f0 = PoseFrame::neutral(&rig, 0, 0.0, Vec3::new(0.0, 0.94, 0.0));
        let mut f1 = PoseFrame::neutral(&rig, 1, 1.0 / 30.0, Vec3::new(0.05, 0.96, 0.1));
        f1.local_rotations[16] = glam::Mat3::from_rotation_z(-0.5);
        f1.update_fk(&rig);

        let path = std::env::temp_dir().join("test_kinara_binary.fbx");
        export_to_fbx(&path, &rig, &[f0.clone(), f1], 30.0).unwrap();

        let mut bytes = Vec::new();
        File::open(&path).unwrap().read_to_end(&mut bytes).unwrap();
        assert!(bytes.starts_with(FBX_MAGIC));
        assert_eq!(&bytes[23..27], &FBX_VERSION.to_le_bytes());
        assert!(bytes.ends_with(&FBX_FOOTER_UUID_2));
        assert!(bytes.windows(15).any(|w| w == b"KinaraAnimation"));
        assert!(bytes.windows(16).any(|w| w == b"LeftToeBase_end\0"));
        assert!(bytes.windows(4).any(|w| w == b"Jaw\0"));
        assert!(bytes.windows(9).any(|w| w == b"Chin_end\0"));
        let _ = std::fs::remove_file(&path);
    }
}
