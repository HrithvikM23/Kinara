//! Canonical Mixamo/SMPL-X JSON clip serialization and deserialization.

use anyhow::{bail, Context, Result};
use glam::{Mat3, Vec3};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use crate::skeleton::{MixamoRig, PoseFrame, BODY_BONE_COUNT, BONE_COUNT};

const VERSION: u32 = 2;
const COORDINATE_SYSTEM: &str = "Y-up meters right-handed";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CanonicalFrame {
    pub frame_index: usize,
    pub timestamp: f64,
    pub confidence: f32,
    pub root_pos: Vec3,
    pub local_rotations: Vec<Mat3>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_landmarks: Option<Vec<[f32; 3]>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_blendshapes: Option<Vec<(String, f32)>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalClip {
    pub version: u32,
    pub fps: f64,
    pub backend: String,
    pub coordinate_system: String,
    pub rest_22: Vec<Vec3>,
    /// Limb alignments cannot be recovered from `rest_22`, which is already straightened.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rig_alignment: Option<[Mat3; BODY_BONE_COUNT]>,
    pub bone_names: Vec<String>,
    pub bone_parents: Vec<i32>,
    pub frames: Vec<CanonicalFrame>,
}

impl CanonicalClip {
    pub fn from_frames(rig: &MixamoRig, frames: &[PoseFrame], fps: f64, backend: &str) -> Self {
        Self {
            version: VERSION,
            fps,
            backend: backend.to_string(),
            coordinate_system: COORDINATE_SYSTEM.to_string(),
            rest_22: rig.rest[..BODY_BONE_COUNT].to_vec(),
            rig_alignment: Some(rig.alignment),
            bone_names: rig.names.to_vec(),
            bone_parents: rig.parents.to_vec(),
            frames: frames
                .iter()
                .map(|f| CanonicalFrame {
                    frame_index: f.frame_index,
                    timestamp: f.timestamp,
                    confidence: f.confidence,
                    root_pos: f.root_pos,
                    local_rotations: f.local_rotations.to_vec(),
                    face_landmarks: f.face_landmarks.clone(),
                    face_blendshapes: f.face_blendshapes.clone(),
                })
                .collect(),
        }
    }

    pub fn build_rig(&self) -> Result<MixamoRig> {
        if self.version != VERSION {
            bail!(
                "Unsupported canonical clip version {} (expected {VERSION})",
                self.version
            );
        }
        if self.coordinate_system != COORDINATE_SYSTEM {
            bail!(
                "Unsupported canonical coordinate system {:?} (expected {COORDINATE_SYSTEM})",
                self.coordinate_system
            );
        }
        if !self.fps.is_finite() || self.fps <= 0.0 {
            bail!("Invalid canonical clip FPS: {}", self.fps);
        }
        let mut rig = if self.rest_22.is_empty() {
            MixamoRig::default()
        } else {
            let rest: &[Vec3; BODY_BONE_COUNT] =
                self.rest_22.as_slice().try_into().map_err(|_| {
                    anyhow::anyhow!(
                        "Expected {BODY_BONE_COUNT} body rest joints in canonical clip, got {}",
                        self.rest_22.len()
                    )
                })?;
            if rest.iter().any(|p| !p.is_finite()) {
                bail!("Canonical clip contains non-finite rest coordinates");
            }
            MixamoRig::from_rest_22(rest)
        };
        if self.bone_names.as_slice() != rig.names.as_slice() {
            bail!("Canonical clip bone_names do not match the supported Mixamo rig");
        }
        if self.bone_parents.as_slice() != rig.parents.as_slice() {
            bail!("Canonical clip bone_parents do not match the supported Mixamo rig");
        }
        if let Some(alignment) = self.rig_alignment {
            if alignment.iter().any(|m| {
                !m.is_finite()
                    || !(m.transpose() * *m).abs_diff_eq(Mat3::IDENTITY, 1e-3)
                    || m.determinant() <= 0.0
            }) {
                bail!("Canonical clip rig_alignment must contain proper rotation matrices");
            }
            rig.alignment = alignment;
        }
        Ok(rig)
    }

    fn validate_frames(&self) -> Result<()> {
        super::validate_frame_indices(self.frames.iter().map(|f| f.frame_index))?;
        for f in &self.frames {
            if f.local_rotations.len() != BONE_COUNT {
                bail!(
                    "Frame {} expected {BONE_COUNT} bone rotations, got {}",
                    f.frame_index,
                    f.local_rotations.len()
                );
            }
            if !f.timestamp.is_finite()
                || !f.confidence.is_finite()
                || !f.root_pos.is_finite()
                || f.local_rotations.iter().any(|r| !r.is_finite())
                || f.face_landmarks
                    .as_ref()
                    .is_some_and(|l| l.iter().flatten().any(|v| !v.is_finite()))
                || f.face_blendshapes
                    .as_ref()
                    .is_some_and(|s| s.iter().any(|(_, v)| !v.is_finite()))
            {
                bail!("Frame {} contains non-finite pose data", f.frame_index);
            }
        }
        Ok(())
    }

    pub fn to_pose_frames(&self, rig: &MixamoRig) -> Result<Vec<PoseFrame>> {
        self.validate_frames()?;
        let mut out = Vec::with_capacity(self.frames.len());
        for cf in &self.frames {
            let local_rotations: [Mat3; BONE_COUNT] =
                cf.local_rotations.as_slice().try_into().map_err(|_| {
                    anyhow::anyhow!(
                        "Frame {} expected {BONE_COUNT} bone rotations",
                        cf.frame_index
                    )
                })?;
            let (world_positions, world_rotations) = rig.fk(cf.root_pos, &local_rotations);
            out.push(PoseFrame {
                frame_index: cf.frame_index,
                timestamp: cf.timestamp,
                root_pos: cf.root_pos,
                local_rotations,
                world_rotations,
                world_positions,
                confidence: cf.confidence,
                face_landmarks: cf.face_landmarks.clone(),
                face_blendshapes: cf.face_blendshapes.clone(),
            });
        }
        Ok(out)
    }

    pub fn save_json(&self, path: &Path) -> Result<()> {
        self.build_rig()?;
        self.validate_frames()?;
        crate::export::atomic_write_file(path, |writer| {
            serde_json::to_writer_pretty(writer, self)?;
            Ok(())
        })
    }

    pub fn load_json(path: &Path) -> Result<Self> {
        let reader = BufReader::new(File::open(path)?);
        let clip: Self = serde_json::from_reader(reader)?;
        clip.build_rig()
            .and_then(|_| clip.validate_frames())
            .with_context(|| format!("Invalid canonical clip at {}", path.display()))?;
        Ok(clip)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::{tests::TestDir, ExportBinding};
    use crate::skeleton::{bone, canonical_rest_22};

    #[test]
    fn test_canonical_json_roundtrip() {
        let mut source = canonical_rest_22();
        source[bone::L_FOREARM].y -= 0.12;
        source[bone::L_HAND].z += 0.15;
        let rig = MixamoRig::from_rest_22(&source);
        assert!(!rig.alignment[bone::L_ARM].abs_diff_eq(Mat3::IDENTITY, 1e-3));
        let mut f = PoseFrame::neutral(&rig, 14, 14.0 / 30.0, rig.rest[0]);
        f.local_rotations[bone::L_ARM] = Mat3::from_rotation_x(0.4);
        f.update_fk(&rig);

        let dir = TestDir::new();
        let path = dir.0.join("clip_v2.json");
        let mut clip = CanonicalClip::from_frames(&rig, std::slice::from_ref(&f), 30.0, "test");
        clip.save_json(&path).unwrap();
        let loaded = CanonicalClip::load_json(&path).unwrap();
        let loaded_rig = loaded.build_rig().unwrap();
        let decoded = loaded.to_pose_frames(&loaded_rig).unwrap();
        assert_eq!(loaded.frames, clip.frames);
        assert_eq!(loaded_rig.alignment, rig.alignment);
        let expected_bind = ExportBinding::from_rig(&rig);
        let decoded_bind = ExportBinding::from_rig(&loaded_rig);
        for j in 0..BONE_COUNT {
            assert!(decoded[0].world_positions[j].abs_diff_eq(f.world_positions[j], 1e-6));
            assert!(decoded_bind.rest[j].abs_diff_eq(expected_bind.rest[j], 1e-6));
            assert!(decoded_bind.basis[j].abs_diff_eq(expected_bind.basis[j], 1e-5));
        }

        // A legacy version-2 file omits alignment and uses the previously reconstructed rig.
        clip.rig_alignment = None;
        clip.save_json(&path).unwrap();
        let loaded = CanonicalClip::load_json(&path).unwrap();
        assert!(loaded.rig_alignment.is_none());
        assert!(loaded.build_rig().unwrap().alignment[bone::L_ARM].abs_diff_eq(Mat3::IDENTITY, 1e-6));
    }

    #[test]
    fn invalid_metadata_cannot_be_loaded_or_saved() {
        let rig = MixamoRig::default();
        let f0 = PoseFrame::neutral(&rig, 7, 0.0, rig.rest[0]);
        let f1 = PoseFrame::neutral(&rig, 10, 0.1, rig.rest[0]);
        let clip = CanonicalClip::from_frames(&rig, &[f0, f1], 30.0, "test");
        let dir = TestDir::new();
        let path = dir.0.join("invalid.json");
        type MutateClip = fn(&mut CanonicalClip);
        let cases: [(&str, MutateClip); 8] = [
            ("version", |c| c.version += 1),
            ("coordinate system", |c| c.coordinate_system = "Z-up".into()),
            ("FPS", |c| c.fps = 0.0),
            ("rest joints", |c| {
                c.rest_22.pop();
            }),
            ("bone_names", |c| c.bone_names.swap(1, 2)),
            ("bone_parents", |c| c.bone_parents[1] = 1),
            ("rig_alignment", |c| {
                c.rig_alignment.as_mut().unwrap()[1] = Mat3::ZERO
            }),
            ("Frame indices", |c| {
                c.frames[1].frame_index = c.frames[0].frame_index
            }),
        ];
        for (expected, mutate) in cases {
            let mut invalid = clip.clone();
            mutate(&mut invalid);
            assert!(invalid
                .save_json(&path)
                .unwrap_err()
                .to_string()
                .contains(expected));
            std::fs::write(&path, serde_json::to_vec(&invalid).unwrap()).unwrap();
            let err = CanonicalClip::load_json(&path).unwrap_err();
            assert!(format!("{err:#}").contains(expected), "{err:#}");
        }
    }
}
