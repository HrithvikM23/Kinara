//! Pipeline configuration management and JSON persistence.

use serde::{Deserialize, Serialize};
use std::path::Path;

/// Global pipeline configuration parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineConfig {
    pub input_source: String,
    pub output_path: String,
    pub fps: f64,
    pub model_dir: String,
    pub execution_backend: String,
    pub inference_backend: String,
    pub mediapipe_pose: String,
    pub mediapipe_hand: bool,
    pub mediapipe_face: bool,
    pub hmr_model: String,
    pub body_ik_enabled: bool,
    pub hand_ik_enabled: bool,
    pub foot_lock_enabled: bool,
    pub filter_strength: f64,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            input_source: "synthetic:30:640x480".to_string(),
            output_path: "output.fbx".to_string(),
            fps: 30.0,
            model_dir: "models".to_string(),
            execution_backend: "cuda".to_string(),
            inference_backend: "rtmpose".to_string(),
            mediapipe_pose: "full".to_string(),
            mediapipe_hand: true,
            mediapipe_face: false,
            hmr_model: "pear".to_string(),
            body_ik_enabled: true,
            hand_ik_enabled: true,
            foot_lock_enabled: true,
            filter_strength: 50.0,
        }
    }
}

impl PipelineConfig {
    pub fn load_or_default(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|content| serde_json::from_str(&content).ok())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pipeline_config_serialization_and_load() {
        let cfg = PipelineConfig {
            fps: 60.0,
            inference_backend: "mediapipe".to_string(),
            ..Default::default()
        };
        let path = std::env::temp_dir().join("test_kinara_cfg_v2.json");
        std::fs::write(&path, serde_json::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(PipelineConfig::load_or_default(&path), cfg);
        let _ = std::fs::remove_file(path);
    }
}
