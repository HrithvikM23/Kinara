//! Kinara — Real-Time & Offline Markerless 3D Motion Capture CLI.

use anyhow::{bail, Result};
use clap::{Args, Parser, Subcommand};
use glam::{Mat3, Vec3};
use std::path::{Path, PathBuf};

use kinara::config::PipelineConfig;
use kinara::export::canonical::CanonicalClip;
use kinara::export::fbx::export_to_fbx;
use kinara::inference::mediapipe::MediaPipePoseVariant;
use kinara::inference::models::{ensure_model, ExecutionBackend, ModelId};
use kinara::inference::{InferenceBackendKind, InferenceOptions, MotionInferenceSession};
use kinara::network::{BlenderStreamServer, BLENDER_STREAM_PORT};
use kinara::skeleton::{MixamoRig, PoseFrame, BONE_COUNT};
use kinara::solver::{LiveFootLock, PoseTemporalFilter};
use kinara::video::VideoInputSource;

#[derive(Parser, Debug)]
#[command(
    name = "kinara",
    version,
    about = "Markerless 52-bone motion capture with ONNX, MediaPipe, HMR IPC, Blender live stream, and Binary FBX 7.4"
)]
struct CliArgs {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Args, Debug, Clone)]
struct BackendArgs {
    /// Pose backend: rtmpose, rtmpose-body, rtmpose-coco, mediapipe, hmr[:pear|exmr|flowhmr|gvhmr|gemx|prompthmr]
    #[arg(long, default_value = "rtmpose")]
    backend: String,

    /// MediaPipe pose variant: lite, full, heavy
    #[arg(long, default_value = "full")]
    mediapipe_pose: String,

    /// Disable MediaPipe 3D hand pipeline
    #[arg(long)]
    no_mediapipe_hand: bool,

    /// Enable MediaPipe 478-point FaceMesh & blendshapes
    #[arg(long, default_value_t = false)]
    mediapipe_face: bool,

    /// Default HMR checkpoint/model when `--backend hmr` is selected
    #[arg(long)]
    hmr_model: Option<String>,

    /// ONNX/PyTorch execution device: cpu, cuda, directml
    #[arg(long, default_value = "cuda")]
    device: String,

    /// Directory where `.onnx` and checkpoint files are cached
    #[arg(long, default_value = "models")]
    model_dir: PathBuf,

    /// Adaptive temporal filter strength (1.0 - 100.0)
    #[arg(long, default_value_t = 50.0)]
    filter_strength: f64,

    /// Disable knee/elbow hinge constraints
    #[arg(long)]
    no_body_ik: bool,

    /// Disable finger/hand solving
    #[arg(long)]
    no_hand_ik: bool,

    /// Disable causal bipedal foot lock
    #[arg(long)]
    no_foot_lock: bool,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Process video/images into Binary FBX 7.4 or canonical 52-bone JSON
    Process {
        #[arg(short, long)]
        input: String,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long, default_value_t = 30.0)]
        fps: f64,
        #[command(flatten)]
        opts: BackendArgs,
    },

    /// Stream live 52-bone poses to Blender over TCP (with live bake & selection support)
    Stream {
        #[arg(short, long, default_value = "synthetic:30:640x480")]
        input: String,
        #[arg(long, default_value_t = BLENDER_STREAM_PORT)]
        port: u16,
        #[arg(long, default_value_t = 30.0)]
        fps: f64,
        #[arg(long)]
        output: Option<PathBuf>,
        /// Keep TCP server open after input finishes so Blender can trigger Bake
        #[arg(long)]
        hold: bool,
        #[command(flatten)]
        opts: BackendArgs,
    },

    /// Convert a canonical 52-bone JSON clip into Binary FBX 7.4
    Export {
        #[arg(short, long)]
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        #[arg(long)]
        fps: Option<f64>,
    },

    /// Pre-fetch ONNX models into the model cache directory
    FetchModels {
        /// Preset to fetch: rtmpose, mediapipe, or all
        #[arg(long, default_value = "all")]
        preset: String,
        #[arg(long, default_value = "full")]
        mediapipe_pose: String,
        #[arg(long, default_value = "models")]
        model_dir: PathBuf,
    },

    /// Display 52-bone rig & backend information
    Info,
}

fn synthetic_oscillating_frame(
    rig: &MixamoRig,
    frame_index: usize,
    timestamp: f64,
) -> PoseFrame {
    let mut frame = PoseFrame::neutral(rig, frame_index, timestamp, Vec3::new(0.0, 0.94, 0.0));
    let phase = (timestamp as f32 * 2.5).sin();
    frame.local_rotations[16] = Mat3::from_rotation_z(-0.35 + 0.25 * phase);
    frame.local_rotations[17] = Mat3::from_rotation_z(0.35 - 0.25 * phase);
    frame.local_rotations[18] = Mat3::from_rotation_y(-0.4 * phase.abs());
    frame.local_rotations[19] = Mat3::from_rotation_y(0.4 * phase.abs());
    frame.update_fk(rig);
    frame
}

fn run_pipeline(
    input_source: &str,
    fps: f64,
    args: &BackendArgs,
    mut stream_server: Option<&mut BlenderStreamServer>,
) -> Result<(MixamoRig, Vec<PoseFrame>, String)> {
    let rig = MixamoRig::default();
    let is_synthetic = input_source.starts_with("synthetic:");
    let mut video = VideoInputSource::open(input_source, Some(fps))?;

    let backend_kind = InferenceBackendKind::parse(
        &args.backend,
        &args.mediapipe_pose,
        !args.no_mediapipe_hand,
        args.mediapipe_face,
        args.hmr_model.as_deref(),
    )?;

    let mut session = if is_synthetic {
        None
    } else {
        Some(MotionInferenceSession::open(&InferenceOptions {
            model_dir: args.model_dir.clone(),
            execution: ExecutionBackend::parse(&args.device),
            kind: backend_kind,
            body_ik: !args.no_body_ik,
            hand_ik: !args.no_hand_ik,
        })?)
    };

    let mut filter = PoseTemporalFilter::new(args.filter_strength);
    let mut foot_lock = LiveFootLock::new();
    let mut frames = Vec::new();
    let mut frame_index = 0usize;

    while let Some(rgb) = video.read_frame()? {
        let timestamp = frame_index as f64 / fps.max(1.0);
        let mut pose = if let Some(ref mut infer) = session {
            infer.infer_frame(
                &rgb,
                &rig,
                frame_index,
                timestamp,
                !args.no_body_ik,
                !args.no_hand_ik,
            )?
        } else {
            synthetic_oscillating_frame(&rig, frame_index, timestamp)
        };

        filter.apply(&mut pose, &rig);
        foot_lock.apply(&mut pose, &rig, !args.no_foot_lock);

        if let Some(ref mut srv) = stream_server {
            srv.broadcast_frame(&pose);
        }

        frames.push(pose);
        frame_index += 1;
    }

    if frames.is_empty() {
        bail!("No frames were produced from input source '{input_source}'");
    }

    Ok((rig, frames, args.backend.clone()))
}

fn write_output(path: &Path, rig: &MixamoRig, frames: &[PoseFrame], fps: f64, backend: &str) -> Result<()> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "fbx" => export_to_fbx(path, rig, frames, fps),
        "json" => CanonicalClip::from_frames(rig, frames, fps, backend).save_json(path),
        _ => bail!("Unsupported output extension '.{ext}' (expected .fbx or .json)"),
    }
}

fn fetch_preset(preset: &str, mp_pose: &str, model_dir: &Path) -> Result<()> {
    let mut ids = Vec::new();
    let low = preset.trim().to_ascii_lowercase();
    if low == "rtmpose" || low == "all" {
        ids.extend([
            ModelId::YoloxTinyHumanArt,
            ModelId::RtmposeWholebody,
            ModelId::RtmposeBody,
            ModelId::RtmposeHand,
        ]);
    }
    if low == "mediapipe" || low == "all" {
        ids.extend([
            ModelId::MpPersonDet,
            match MediaPipePoseVariant::parse(mp_pose) {
                MediaPipePoseVariant::Lite => ModelId::MpPoseLite,
                MediaPipePoseVariant::Heavy => ModelId::MpPoseHeavy,
                MediaPipePoseVariant::Full => ModelId::MpPoseFull,
            },
            ModelId::MpPalmDet,
            ModelId::MpHand,
            ModelId::MpFaceDet,
            ModelId::MpFaceMesh,
        ]);
    }
    if ids.is_empty() {
        bail!("Unknown preset '{preset}'. Expected: rtmpose, mediapipe, all");
    }
    for id in ids {
        let p = ensure_model(model_dir, id)?;
        println!("Ready: {:?}", p);
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = CliArgs::parse();
    match cli.command {
        Commands::Process {
            input,
            output,
            fps,
            opts,
        } => {
            let (rig, frames, backend) = run_pipeline(&input, fps, &opts, None)?;
            write_output(&output, &rig, &frames, fps, &backend)?;
            println!(
                "Exported {} frames (52 Mixamo bones, meters) via '{}' -> {:?}",
                frames.len(),
                backend,
                output
            );
        }
        Commands::Stream {
            input,
            port,
            fps,
            output,
            hold,
            opts,
        } => {
            let rig_init = MixamoRig::default();
            let mut server = BlenderStreamServer::bind(port, &rig_init, "Kinara Actor", fps)?;
            println!(
                "Kinara BoneStream listening on {} (Blender addon port {port})",
                server.local_addr()
            );
            let (rig, frames, backend) = run_pipeline(&input, fps, &opts, Some(&mut server))?;
            if let Some(ref out_path) = output {
                write_output(out_path, &rig, &frames, fps, &backend)?;
            }
            if hold {
                println!(
                    "Capture finished ({} frames buffered for Bake). Serving TCP commands (Ctrl+C to stop)...",
                    frames.len()
                );
                loop {
                    server.accept_new_connections();
                    server.poll_client_commands();
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
            } else {
                for _ in 0..5 {
                    server.accept_new_connections();
                    server.poll_client_commands();
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
            }
        }
        Commands::Export { input, output, fps } => {
            let clip = CanonicalClip::load_json(&input)?;
            let rig = clip.build_rig()?;
            let frames = clip.to_pose_frames(&rig)?;
            let out_fps = fps.unwrap_or(clip.fps).max(1.0);
            write_output(&output, &rig, &frames, out_fps, &clip.backend)?;
            println!(
                "Converted {} frames {:?} -> {:?}",
                frames.len(),
                input,
                output
            );
        }
        Commands::FetchModels {
            preset,
            mediapipe_pose,
            model_dir,
        } => {
            fetch_preset(&preset, &mediapipe_pose, &model_dir)?;
        }
        Commands::Info => {
            let cfg = PipelineConfig::default();
            let rig = MixamoRig::default();
            println!(
                "Kinara MoCap Engine | Bones: {BONE_COUNT} (Mixamo/SMPL-X, Y-up meters, Binary FBX 7.4)"
            );
            println!("Default config: {:?}", cfg);
            println!("Rig scale: {:.3}, Bones: {}", rig.scale, rig.names.join(", "));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_synthetic_end_to_end_process_to_binary_fbx_and_json() {
        let dir = std::env::temp_dir().join("kinara_e2e_cli");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let fbx = dir.join("out.fbx");
        let json = dir.join("out.json");

        let args = BackendArgs {
            backend: "rtmpose".to_string(),
            mediapipe_pose: "full".to_string(),
            no_mediapipe_hand: false,
            mediapipe_face: false,
            hmr_model: None,
            device: "cpu".to_string(),
            model_dir: dir.clone(),
            filter_strength: 50.0,
            no_body_ik: false,
            no_hand_ik: false,
            no_foot_lock: false,
        };
        let (rig, frames, backend) = run_pipeline("synthetic:8:320x240", 30.0, &args, None).unwrap();
        assert_eq!(frames.len(), 8);
        write_output(&fbx, &rig, &frames, 30.0, &backend).unwrap();
        write_output(&json, &rig, &frames, 30.0, &backend).unwrap();

        let fbx2 = dir.join("from_json.fbx");
        let clip = CanonicalClip::load_json(&json).unwrap();
        let loaded_rig = clip.build_rig().unwrap();
        let loaded_frames = clip.to_pose_frames(&loaded_rig).unwrap();
        export_to_fbx(&fbx2, &loaded_rig, &loaded_frames, 30.0).unwrap();
        assert!(std::fs::metadata(&fbx).unwrap().len() > 5000);
        assert!(std::fs::metadata(&fbx2).unwrap().len() > 5000);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
