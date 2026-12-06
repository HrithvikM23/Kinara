//! Canonical 52-bone JSON clip serialization and deserialization.

use anyhow::{bail, Result};
use glam::{Mat3, Vec3};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use crate::skeleton::{MixamoRig, PoseFrame, BODY_BONE_COUNT, BONE_COUNT};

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
    pub bone_names: Vec<String>,
    pub bone_parents: Vec<i32>,
    pub frames: Vec<CanonicalFrame>,
}

impl CanonicalClip {
    pub fn from_frames(rig: &MixamoRig, frames: &[PoseFrame], fps: f64, backend: &str) -> Self {
        Self {
            version: 2,
            fps,
            backend: backend.to_string(),
            coordinate_system: "Y-up meters right-handed".to_string(),
            rest_22: rig.rest[..BODY_BONE_COUNT].to_vec(),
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
        if self.rest_22.is_empty() {
            return Ok(MixamoRig::default());
        }
        if self.rest_22.len() != BODY_BONE_COUNT {
            bail!(
                "Expected {BODY_BONE_COUNT} body rest joints in canonical clip, got {}",
                self.rest_22.len()
            );
        }
        let arr: [Vec3; BODY_BONE_COUNT] = self
            .rest_22
            .clone()
            .try_into()
            .map_err(|_| anyhow::anyhow!("Expected {BODY_BONE_COUNT} body rest joints in canonical clip"))?;
        Ok(MixamoRig::from_rest_22(&arr))
    }

    pub fn to_pose_frames(&self, rig: &MixamoRig) -> Result<Vec<PoseFrame>> {
        let mut out = Vec::with_capacity(self.frames.len());
        for cf in &self.frames {
            if cf.local_rotations.len() != BONE_COUNT {
                bail!(
                    "Frame {} expected {BONE_COUNT} bone rotations, got {}",
                    cf.frame_index,
                    cf.local_rotations.len()
                );
            }
            let local_rotations: [Mat3; BONE_COUNT] = cf
                .local_rotations
                .clone()
                .try_into()
                .map_err(|_| anyhow::anyhow!("Frame {} expected {BONE_COUNT} bone rotations", cf.frame_index))?;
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
        crate::export::atomic_write_file(path, |writer| {
            serde_json::to_writer_pretty(writer, self)?;
            Ok(())
        })
    }

    pub fn load_json(path: &Path) -> Result<Self> {
        let reader = BufReader::new(File::open(path)?);
        let clip: Self = serde_json::from_reader(reader)?;
        if clip.rest_22.len() != BODY_BONE_COUNT && !clip.rest_22.is_empty() {
            bail!("Invalid rest_22 length in {:?}", path);
        }
        Ok(clip)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_canonical_json_roundtrip() {
        let rig = MixamoRig::default();
        let mut f = PoseFrame::neutral(&rig, 0, 0.0, Vec3::new(0.0, 0.94, 0.0));
        f.local_rotations[16] = Mat3::from_rotation_x(0.4);
        f.update_fk(&rig);

        let clip = CanonicalClip::from_frames(&rig, &[f.clone()], 30.0, "test");
        let tmp = std::env::temp_dir().join("test_kinara_clip_v2.json");
        clip.save_json(&tmp).unwrap();
        let loaded = CanonicalClip::load_json(&tmp).unwrap();
        let loaded_rig = loaded.build_rig().unwrap();
        let decoded = loaded.to_pose_frames(&loaded_rig).unwrap();
        assert_eq!(decoded.len(), 1);
        assert!((decoded[0].root_pos - f.root_pos).length() < 1e-6);
        assert!(decoded[0].local_rotations[16].abs_diff_eq(f.local_rotations[16], 1e-6));
        let _ = std::fs::remove_file(tmp);
    }
}
