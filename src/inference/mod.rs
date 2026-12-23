//! Unified inference orchestration across RTMPose ONNX, MediaPipe ONNX, and PyTorch HMR IPC.

pub mod hmr;
pub mod mediapipe;
pub mod models;
pub mod rtmpose;

use anyhow::{bail, Result};
use crate::video::RgbImage;
use std::path::PathBuf;

use crate::inference::hmr::{HmrIpcClient, HmrModel};
use crate::inference::mediapipe::{MediaPipePipeline, MediaPipePoseVariant};
use crate::inference::models::ExecutionBackend;
use crate::inference::rtmpose::{RtmposePipeline, YoloxVariant};
use crate::skeleton::{MixamoRig, PoseFrame};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InferenceBackendKind {
    Rtmpose {
        wholebody: bool,
        detector: YoloxVariant,
    },
    MediaPipe {
        pose: MediaPipePoseVariant,
        hands: bool,
        face: bool,
    },
    Hmr {
        model: HmrModel,
    },
}

impl InferenceBackendKind {
    pub fn parse(
        backend_str: &str,
        mp_pose: &str,
        mp_hand: bool,
        mp_face: bool,
        hmr_model: Option<&str>,
    ) -> Result<Self> {
        let low = backend_str.trim().to_ascii_lowercase();
        if let Some(rest) = low.strip_prefix("hmr:") {
            return Ok(Self::Hmr {
                model: HmrModel::parse(rest)?,
            });
        }
        match low.as_str() {
            "rtmpose" | "rtmpose-wholebody" | "wholebody" | "onnx" => Ok(Self::Rtmpose {
                wholebody: true,
                detector: YoloxVariant::TinyHumanArt,
            }),
            "rtmpose-body" | "rtmpose-modular" => Ok(Self::Rtmpose {
                wholebody: false,
                detector: YoloxVariant::TinyHumanArt,
            }),
            "rtmpose-coco" => Ok(Self::Rtmpose {
                wholebody: true,
                detector: YoloxVariant::Coco,
            }),
            "mediapipe" | "mp" | "blazepose" => Ok(Self::MediaPipe {
                pose: MediaPipePoseVariant::parse(mp_pose),
                hands: mp_hand,
                face: mp_face,
            }),
            "hmr" => Ok(Self::Hmr {
                model: HmrModel::parse(hmr_model.unwrap_or("pear"))?,
            }),
            other => bail!(
                "Unsupported backend '{other}'. Options: rtmpose, rtmpose-body, mediapipe, hmr[:pear]"
            ),
        }
    }
}

pub struct InferenceOptions {
    pub model_dir: PathBuf,
    pub execution: ExecutionBackend,
    pub kind: InferenceBackendKind,
    pub body_ik: bool,
    pub hand_ik: bool,
}

fn hmr_device(execution: ExecutionBackend) -> &'static str {
    match execution {
        ExecutionBackend::Cpu => "cpu",
        ExecutionBackend::Cuda => "cuda",
        ExecutionBackend::Auto | ExecutionBackend::DirectMl => "auto",
    }
}

pub enum MotionInferenceSession {
    Rtmpose(Box<RtmposePipeline>),
    MediaPipe(Box<MediaPipePipeline>),
    Hmr(HmrIpcClient),
}

impl MotionInferenceSession {
    pub fn open(opts: &InferenceOptions) -> Result<Self> {
        match &opts.kind {
            InferenceBackendKind::Rtmpose {
                wholebody,
                detector,
            } => Ok(Self::Rtmpose(Box::new(RtmposePipeline::load(
                &opts.model_dir,
                opts.execution,
                *detector,
                *wholebody,
                opts.hand_ik,
            )?))),
            InferenceBackendKind::MediaPipe { pose, hands, face } => {
                Ok(Self::MediaPipe(Box::new(MediaPipePipeline::load(
                    &opts.model_dir,
                    opts.execution,
                    *pose,
                    *hands && opts.hand_ik,
                    *face,
                )?)))
            }
            InferenceBackendKind::Hmr { model } => {
                Ok(Self::Hmr(HmrIpcClient::spawn_with_model_dir(
                    *model,
                    hmr_device(opts.execution),
                    false,
                    &opts.model_dir,
                )?))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn infer_people(
        &mut self,
        img: &RgbImage,
        rig: &MixamoRig,
        frame_index: usize,
        timestamp: f64,
        body_ik: bool,
        hand_ik: bool,
        max_people: usize,
    ) -> Result<Vec<(u64, PoseFrame)>> {
        match self {
            Self::Rtmpose(p) => p.infer_people(
                img,
                rig,
                frame_index,
                timestamp,
                body_ik,
                hand_ik,
                max_people,
            ),
            Self::MediaPipe(m) => Ok(vec![(
                1,
                m.process_frame(img, rig, frame_index, timestamp, body_ik, hand_ik)?,
            )]),
            Self::Hmr(h) => Ok(vec![(1, h.infer_frame(img, rig, frame_index, timestamp)?)]),
        }
    }
}

pub(crate) fn configure_no_window(cmd: &mut std::process::Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

pub fn resolve_bundled_path(rel: &str) -> Option<PathBuf> {
    let p = PathBuf::from(rel);
    if p.exists() {
        return Some(p);
    }
    let exe = std::env::current_exe().ok()?;
    exe.ancestors()
        .skip(1)
        .take(3)
        .map(|base| base.join(rel))
        .find(|cand| cand.exists())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmr_preserves_explicit_cpu_and_cuda() {
        assert_eq!(hmr_device(ExecutionBackend::parse("cpu")), "cpu");
        assert_eq!(hmr_device(ExecutionBackend::parse("cuda")), "cuda");
        assert_eq!(hmr_device(ExecutionBackend::parse("auto")), "auto");
    }
}
