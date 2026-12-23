#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! Kinara — Real-Time & Offline Markerless 3D Motion Capture CLI & Desktop UI.

use anyhow::{bail, Context, Result};
use glam::{Mat3, Vec3};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use kinara::export::bvh::export_to_bvh;
use kinara::export::canonical::CanonicalClip;
use kinara::export::fbx::{export_to_fbx_with_options, FbxExportOptions, RestPose};
use kinara::inference::hmr::{fetch_hmr_weights_in, setup_hmr_venv};
use kinara::inference::mediapipe::{FaceMeshTracker, MediaPipePoseVariant};
use kinara::inference::models::{
    all_model_statuses, ensure_model, ExecutionBackend, ModelId, ModelStatus,
};
use kinara::inference::{InferenceBackendKind, InferenceOptions, MotionInferenceSession};
use kinara::network::{BlenderStreamServer, BLENDER_STREAM_PORT};
use kinara::skeleton::{MixamoRig, PoseFrame, BONE_COUNT};
use kinara::solver::{
    apply_face_bones_from_blendshapes, apply_offline_foot_contacts, LiveFootLock,
    PoseTemporalFilter,
};
use kinara::video::{is_camera_source, VideoInputSource};

fn open_desktop_ui() -> Result<()> {
    #[cfg(feature = "ui")]
    {
        kinara::ui::launch_desktop_ui()
    }
    #[cfg(not(feature = "ui"))]
    {
        bail!("Desktop UI is disabled in this headless build (rebuild with `--features ui`)")
    }
}

#[derive(Debug)]
struct CliArgs {
    log_file: Option<PathBuf>,
    verbose: bool,
    help: bool,
    version: bool,
    command: Option<Commands>,
}

#[derive(Debug, Clone)]
struct BackendArgs {
    backend: String,
    mediapipe_pose: String,
    no_mediapipe_hand: bool,
    mediapipe_face: bool,
    face_input: Option<String>,
    hmr_model: Option<String>,
    device: String,
    model_dir: PathBuf,
    filter_strength: f64,
    max_people: usize,
    no_body_ik: bool,
    no_hand_ik: bool,
    no_foot_lock: bool,
}

impl Default for BackendArgs {
    fn default() -> Self {
        Self {
            backend: "rtmpose".into(),
            mediapipe_pose: "full".into(),
            no_mediapipe_hand: false,
            mediapipe_face: false,
            face_input: None,
            hmr_model: None,
            device: "auto".into(),
            model_dir: PathBuf::from("models"),
            filter_strength: 50.0,
            max_people: 1,
            no_body_ik: false,
            no_hand_ik: false,
            no_foot_lock: false,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct ExportFlags {
    rest_pose: Option<String>,
    overwrite: bool,
    prepend_tpose: bool,
}

impl ExportFlags {
    fn to_fbx_options(&self) -> Result<FbxExportOptions> {
        let rest_pose = match self
            .rest_pose
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
        {
            None => None,
            Some(ref s) if s == "t" => Some(RestPose::T),
            Some(ref s) if s == "a" => Some(RestPose::A),
            Some(other) => bail!("Invalid --rest-pose '{other}' (expected 't' or 'a')"),
        };
        Ok(FbxExportOptions {
            rest_pose,
            prepend_tpose: self.prepend_tpose,
        })
    }
}

#[derive(Debug)]
enum Commands {
    Process {
        input: String,
        output: PathBuf,
        fps: f64,
        opts: BackendArgs,
        export: ExportFlags,
    },
    Stream {
        input: String,
        port: u16,
        fps: f64,
        output: Option<PathBuf>,
        hold: bool,
        opts: BackendArgs,
        export: ExportFlags,
    },
    Export {
        input: PathBuf,
        output: PathBuf,
        fps: Option<f64>,
        export: ExportFlags,
    },
    FetchModels {
        preset: String,
        mediapipe_pose: String,
        hmr_model: String,
        model_dir: PathBuf,
    },
    SetupHmr {
        venv: PathBuf,
        cuda: Option<String>,
    },
    Ui,
    Info {
        model_dir: PathBuf,
    },
}

const HELP_TEXT: &str = "\
Kinara - Markerless 152-bone motion capture (ONNX/DirectML/CUDA, MediaPipe, HMR IPC, Blender TCP, FBX 7.4 & BVH)

USAGE:
  kinara [OPTIONS] [COMMAND]

GLOBAL OPTIONS:
  --log-file <PATH>   Write diagnostic logs to a file (rotates previous log to .zip)
  -v, --verbose       Enable verbose diagnostic logging
  -h, --help          Print help
  -V, --version       Print version

COMMANDS:
  process       Process video/images into Binary FBX 7.4, BVH, or canonical JSON
  stream        Stream live 152-bone poses to Blender over TCP
  export        Convert a canonical JSON clip into Binary FBX 7.4 or BVH
  fetch-models  Pre-fetch ONNX or HMR models into the model cache directory
  setup-hmr     Create venv-base and install optional HMR Python dependencies (from Cargo.toml)
  ui            Launch native desktop live capture & 3D skeleton preview UI (default)
  info          Display 152-bone rig, backend, and model cache information";

fn next_flag_val(
    flag: &str,
    inline: Option<&str>,
    iter: &mut impl Iterator<Item = String>,
) -> Result<String> {
    if let Some(v) = inline {
        return Ok(v.to_owned());
    }
    iter.next()
        .with_context(|| format!("Missing value for {flag}"))
}

fn parse_backend_or_export(
    flag: &str,
    inline: Option<&str>,
    iter: &mut impl Iterator<Item = String>,
    opts: &mut BackendArgs,
    export: &mut ExportFlags,
) -> Result<bool> {
    match flag {
        "--backend" => opts.backend = next_flag_val(flag, inline, iter)?,
        "--mediapipe-pose" => opts.mediapipe_pose = next_flag_val(flag, inline, iter)?,
        "--no-mediapipe-hand" => opts.no_mediapipe_hand = true,
        "--mediapipe-face" => opts.mediapipe_face = true,
        "--face-input" => opts.face_input = Some(next_flag_val(flag, inline, iter)?),
        "--hmr-model" => opts.hmr_model = Some(next_flag_val(flag, inline, iter)?),
        "--device" => opts.device = next_flag_val(flag, inline, iter)?,
        "--model-dir" => opts.model_dir = PathBuf::from(next_flag_val(flag, inline, iter)?),
        "--filter-strength" => opts.filter_strength = next_flag_val(flag, inline, iter)?.parse()?,
        "--max-people" => opts.max_people = next_flag_val(flag, inline, iter)?.parse()?,
        "--no-body-ik" => opts.no_body_ik = true,
        "--no-hand-ik" => opts.no_hand_ik = true,
        "--no-foot-lock" => opts.no_foot_lock = true,
        "--rest-pose" => export.rest_pose = Some(next_flag_val(flag, inline, iter)?),
        "--overwrite" => export.overwrite = true,
        "--prepend-tpose" => export.prepend_tpose = true,
        _ => return Ok(false),
    }
    Ok(true)
}

fn parse_cli(args: impl IntoIterator<Item = String>) -> Result<CliArgs> {
    let mut iter = args.into_iter().skip(1);
    let (mut log_file, mut verbose, mut help, mut version) = (None, false, false, false);
    let mut subcmd: Option<String> = None;

    let (mut input, mut output, mut fps) = (None, None, None);
    let (mut port, mut hold) = (BLENDER_STREAM_PORT, false);
    let (mut preset, mut hmr_opt) = ("all".to_string(), "pear".to_string());
    let (mut venv, mut cuda) = (PathBuf::from("venv-base"), None);
    let mut opts = BackendArgs::default();
    let mut export = ExportFlags::default();

    while let Some(arg) = iter.next() {
        let (flag, inline) = arg
            .split_once('=')
            .map_or((arg.as_str(), None), |(f, v)| (f, Some(v)));
        if !flag.starts_with('-') && subcmd.is_none() {
            subcmd = Some(arg);
            continue;
        }
        match flag {
            "--log-file" => log_file = Some(PathBuf::from(next_flag_val(flag, inline, &mut iter)?)),
            "-v" | "--verbose" => verbose = true,
            "-h" | "--help" => help = true,
            "-V" | "--version" => version = true,
            "-i" | "--input" => input = Some(next_flag_val(flag, inline, &mut iter)?),
            "-o" | "--output" => output = Some(PathBuf::from(next_flag_val(flag, inline, &mut iter)?)),
            "--fps" => fps = Some(next_flag_val(flag, inline, &mut iter)?.parse()?),
            "--port" => port = next_flag_val(flag, inline, &mut iter)?.parse()?,
            "--hold" => hold = true,
            "--preset" => preset = next_flag_val(flag, inline, &mut iter)?,
            "--venv" => venv = PathBuf::from(next_flag_val(flag, inline, &mut iter)?),
            "--cuda" => cuda = Some(next_flag_val(flag, inline, &mut iter)?),
            "--hmr-model" => {
                let v = next_flag_val(flag, inline, &mut iter)?;
                hmr_opt = v.clone();
                opts.hmr_model = Some(v);
            }
            _ => {
                if !parse_backend_or_export(flag, inline, &mut iter, &mut opts, &mut export)? {
                    bail!("Unexpected argument '{arg}'. Run `kinara --help` for usage.");
                }
            }
        }
    }

    if help || version || subcmd.is_none() {
        return Ok(CliArgs {
            log_file,
            verbose,
            help,
            version,
            command: None,
        });
    }

    let command = match subcmd.as_deref().unwrap() {
        "process" => Commands::Process {
            input: input.context("Missing required `--input` for `process`")?,
            output: output.context("Missing required `--output` for `process`")?,
            fps: fps.unwrap_or(30.0),
            opts,
            export,
        },
        "stream" => Commands::Stream {
            input: input.unwrap_or_else(|| "synthetic:30:640x480".to_string()),
            port,
            fps: fps.unwrap_or(30.0),
            output,
            hold,
            opts,
            export,
        },
        "export" => Commands::Export {
            input: PathBuf::from(input.context("Missing required `--input` for `export`")?),
            output: output.context("Missing required `--output` for `export`")?,
            fps,
            export,
        },
        "fetch-models" => Commands::FetchModels {
            preset,
            mediapipe_pose: opts.mediapipe_pose,
            hmr_model: hmr_opt,
            model_dir: opts.model_dir,
        },
        "setup-hmr" => Commands::SetupHmr { venv, cuda },
        "ui" => Commands::Ui,
        "info" => Commands::Info {
            model_dir: opts.model_dir,
        },
        other => bail!("Unknown command '{other}'. Run `kinara --help` for usage."),
    };

    Ok(CliArgs {
        log_file,
        verbose,
        help,
        version,
        command: Some(command),
    })
}

fn synthetic_oscillating_frame(rig: &MixamoRig, frame_index: usize, timestamp: f64) -> PoseFrame {
    let mut frame = PoseFrame::neutral(
        rig,
        frame_index,
        timestamp,
        Vec3::new(0.0, rig.rest[0].y, 0.0),
    );
    let phase = (timestamp as f32 * 2.5).sin();
    frame.local_rotations[16] = Mat3::from_rotation_z(-0.35 + 0.25 * phase);
    frame.local_rotations[17] = Mat3::from_rotation_z(0.35 - 0.25 * phase);
    frame.local_rotations[18] = Mat3::from_rotation_y(-0.4 * phase.abs());
    frame.local_rotations[19] = Mat3::from_rotation_y(0.4 * phase.abs());
    frame.update_fk(rig);
    frame
}

type ActorFrames = BTreeMap<u64, Vec<PoseFrame>>;
type FaceSample = (Vec<[f32; 3]>, Vec<(String, f32)>);

struct PipelineOutput {
    rig: MixamoRig,
    actors: ActorFrames,
    backend: String,
    fps: f64,
}

fn run_pipeline(
    input_source: &str,
    fps: f64,
    args: &BackendArgs,
    mut stream_server: Option<&mut BlenderStreamServer>,
) -> Result<PipelineOutput> {
    let rig = MixamoRig::default();
    let is_synthetic = input_source.starts_with("synthetic:");
    let mut video = VideoInputSource::open(input_source, Some(fps))?;
    let mut face_video = match args.face_input.as_deref() {
        Some(src) => Some(VideoInputSource::open(src, Some(fps))?),
        None => None,
    };

    // When a dedicated closeup face camera is provided, the body camera tracks body + head while ignoring face mesh
    let body_mediapipe_face = args.mediapipe_face && face_video.is_none();
    let backend_kind = InferenceBackendKind::parse(
        &args.backend,
        &args.mediapipe_pose,
        !args.no_mediapipe_hand,
        body_mediapipe_face,
        args.hmr_model.as_deref(),
    )?;

    let exec_backend = ExecutionBackend::parse(&args.device);
    let mut session = if is_synthetic {
        None
    } else {
        Some(MotionInferenceSession::open(&InferenceOptions {
            model_dir: args.model_dir.clone(),
            execution: exec_backend,
            kind: backend_kind,
            body_ik: !args.no_body_ik,
            hand_ik: !args.no_hand_ik,
        })?)
    };
    let mut face_tracker = if face_video.is_some() && !is_synthetic {
        Some(FaceMeshTracker::load(&args.model_dir, exec_backend)?)
    } else {
        None
    };

    let mut filters: HashMap<u64, PoseTemporalFilter> = HashMap::new();
    let mut foot_locks: HashMap<u64, LiveFootLock> = HashMap::new();
    let mut actor_frames: BTreeMap<u64, Vec<PoseFrame>> = BTreeMap::new();
    let mut frame_index = 0usize;
    let is_streaming = stream_server.is_some();
    let mut face_track_id: Option<u64> = None;
    // Allow short detection gaps without freezing expressions for the rest of a take.
    let mut last_face: Option<(f64, FaceSample)> = None;
    let safe_fps = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        30.0
    };
    // Prefer the clip's native frame rate for pose timestamps and pacing. Using the requested
    // --fps here mislabeled 60 fps source frames as 30 fps, exporting 2x slow motion.
    let motion_fps = video
        .source_fps
        .filter(|f| f.is_finite() && *f > 0.0)
        .unwrap_or(safe_fps);
    let frame_period = std::time::Duration::try_from_secs_f64(1.0 / motion_fps)
        .context("Frame rate cannot be represented as a frame period")?;
    if let Some(server) = stream_server.as_deref_mut() {
        server.set_capture_fps(motion_fps);
    }

    while let Some(rgb) = video.read_frame()? {
        let frame_start = std::time::Instant::now();
        let timestamp = frame_index as f64 / motion_fps;
        let mut people = if let Some(ref mut infer) = session {
            infer.infer_people(
                &rgb,
                &rig,
                frame_index,
                timestamp,
                !args.no_body_ik,
                !args.no_hand_ik,
                args.max_people.max(1),
            )?
        } else {
            vec![(1, synthetic_oscillating_frame(&rig, frame_index, timestamp))]
        };

        if let Some(ref mut fv) = face_video {
            let face_fps = fv
                .source_fps
                .filter(|f| f.is_finite() && *f > 0.0)
                .unwrap_or(motion_fps);
            let mut new_face = None;
            if let Some(face_rgb) = fv.read_frame_until(timestamp, face_fps)? {
                if let Some(ref mut ft) = face_tracker {
                    if let Some(detected) = ft.detect(&face_rgb, None)? {
                        new_face = Some(detected);
                    }
                }
            }
            if let Some(detected) = new_face {
                last_face = Some((timestamp, detected));
            }
            if let Some((_, (lms, shapes))) =
                last_face.as_ref().filter(|(t, _)| timestamp - t <= 0.2)
            {
                if let Some(first_tid) = people.first().map(|(tid, _)| *tid) {
                    let target_tid = face_track_id
                        .filter(|pin| people.iter().any(|(tid, _)| tid == pin))
                        .unwrap_or(first_tid);
                    face_track_id = Some(target_tid);
                    if let Some((_, primary)) =
                        people.iter_mut().find(|(tid, _)| *tid == target_tid)
                    {
                        // Uncalibrated secondary-camera orientation is not body-camera orientation.
                        apply_face_bones_from_blendshapes(shapes, &rig, primary);
                        primary.face_landmarks = Some(lms.clone());
                        primary.face_blendshapes = Some(shapes.clone());
                    }
                }
            }
        }

        for (tid, pose) in &mut people {
            filters
                .entry(*tid)
                .or_insert_with(|| PoseTemporalFilter::new(args.filter_strength))
                .apply(pose, &rig);
            if is_streaming {
                foot_locks
                    .entry(*tid)
                    .or_default()
                    .apply(pose, &rig, !args.no_foot_lock);
            }
        }

        if std::env::var_os("KINARA_DEBUG_POSE").is_some() {
            for (tid, pose) in &people {
                let p = |j: usize| pose.world_positions[j];
                eprintln!(
                    "KINARA_POSE f={frame_index} t={timestamp:.4} id={tid} \
                     Lsh={:?} Rsh={:?} Lelb={:?} Lwr={:?} Relb={:?} Rwr={:?}",
                    p(16),
                    p(17),
                    p(18),
                    p(20),
                    p(19),
                    p(21)
                );
            }
        }

        if let Some(ref mut srv) = stream_server {
            let batch: Vec<(u64, String, PoseFrame)> = people
                .iter()
                .map(|(tid, p)| (*tid, format!("Kinara Actor {tid}"), p.clone()))
                .collect();
            srv.broadcast_actors(&batch);
            if !is_camera_source(input_source) {
                if let Some(rem) = frame_period.checked_sub(frame_start.elapsed()) {
                    std::thread::sleep(rem);
                }
            }
        }

        for (tid, pose) in people {
            actor_frames.entry(tid).or_default().push(pose);
        }
        frame_index += 1;
    }

    if actor_frames.is_empty() {
        bail!("No frames were produced from input source '{input_source}'");
    }

    if !is_streaming {
        for frames in actor_frames.values_mut() {
            apply_offline_foot_contacts(frames, &rig, !args.no_foot_lock);
        }
    }

    Ok(PipelineOutput {
        rig,
        actors: actor_frames,
        backend: if is_synthetic {
            "synthetic".to_owned()
        } else {
            args.backend.clone()
        },
        fps: motion_fps,
    })
}

fn actor_output_path(base: &Path, actor_id: u64, actor_count: usize) -> PathBuf {
    if actor_count <= 1 {
        return base.to_path_buf();
    }
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let ext = base.extension().and_then(|e| e.to_str()).unwrap_or("fbx");
    base.with_file_name(format!("{stem}_actor{actor_id}.{ext}"))
}

fn write_multi_actor_output(
    base: &Path,
    rig: &MixamoRig,
    actors: &ActorFrames,
    fps: f64,
    backend: &str,
    fbx_opts: FbxExportOptions,
    overwrite: bool,
) -> Result<Vec<(u64, usize, PathBuf)>> {
    let mut written = Vec::with_capacity(actors.len());
    for &tid in actors.keys() {
        validate_output_path(&actor_output_path(base, tid, actors.len()), overwrite)?;
    }
    for (&tid, frames) in actors {
        let path = actor_output_path(base, tid, actors.len());
        write_output(&path, rig, frames, fps, backend, fbx_opts)?;
        written.push((tid, frames.len(), path));
    }
    Ok(written)
}

fn validate_output_path(path: &Path, overwrite: bool) -> Result<()> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default();
    if !["fbx", "bvh", "json"]
        .iter()
        .any(|e| ext.eq_ignore_ascii_case(e))
    {
        bail!("Unsupported output extension '.{ext}' (expected .fbx, .bvh, or .json)");
    }
    if !overwrite && std::fs::symlink_metadata(path).is_ok() {
        bail!(
            "Output already exists: {:?}. Choose a new path or pass --overwrite.",
            path
        );
    }
    Ok(())
}

fn write_output(
    path: &Path,
    rig: &MixamoRig,
    frames: &[PoseFrame],
    fps: f64,
    backend: &str,
    fbx_opts: FbxExportOptions,
) -> Result<()> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "fbx" => export_to_fbx_with_options(path, rig, frames, fps, fbx_opts),
        "bvh" => export_to_bvh(path, rig, frames, fps),
        "json" => CanonicalClip::from_frames(rig, frames, fps, backend).save_json(path),
        _ => bail!("Unsupported output extension '.{ext}' (expected .fbx, .bvh, or .json)"),
    }
}

fn fetch_preset(preset: &str, mp_pose: &str, hmr_model: &str, model_dir: &Path) -> Result<()> {
    let mut ids = Vec::new();
    let low = preset.trim().to_ascii_lowercase();
    if low == "rtmpose" || low == "all" {
        ids.extend([
            ModelId::YoloxTinyHumanArt,
            ModelId::YoloxCoco,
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
    if low != "hmr" && ids.is_empty() {
        bail!("Unknown preset '{preset}'. Expected: rtmpose, mediapipe, hmr, all");
    }
    for id in ids {
        let p = ensure_model(model_dir, id)?;
        println!("Ready: {:?}", p);
    }
    if low == "hmr" || (low == "all" && kinara::inference::hmr::is_pear_configured()) {
        fetch_hmr_weights_in(hmr_model, model_dir)?;
    } else if low == "all" {
        kinara::logging::info(
            "models",
            "Skipped optional HMR/PEAR weights (PEAR engine not configured); pass `--preset hmr` to force download.",
        );
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        let report = kinara::logging::report_error("cli", &err);
        eprintln!("Error: {}", report.details);
        if let Some(hint) = report.hint {
            eprintln!("Why / Fix: {hint}");
        }
        if let Some(log_path) = kinara::logging::log_file_path() {
            eprintln!("Log: {}", log_path.display());
        }
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = parse_cli(std::env::args())?;
    if cli.help {
        println!("{HELP_TEXT}");
        return Ok(());
    }
    if cli.version {
        println!("kinara {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    kinara::logging::init(cli.log_file.as_deref(), cli.verbose)?;
    let Some(cmd) = cli.command else {
        let res = open_desktop_ui();
        kinara::logging::info("kinara", "Session ended");
        return res;
    };
    match cmd {
        Commands::Process {
            input,
            output,
            fps,
            opts,
            export,
        } => {
            if !fps.is_finite() || fps <= 0.0 {
                bail!("--fps must be a positive finite number, got {fps}");
            }
            let fbx_opts = export.to_fbx_options()?;
            validate_output_path(&output, export.overwrite || opts.max_people > 1)?;
            let PipelineOutput {
                rig,
                actors,
                backend,
                fps,
            } = run_pipeline(&input, fps, &opts, None)?;
            let written = write_multi_actor_output(
                &output,
                &rig,
                &actors,
                fps,
                &backend,
                fbx_opts,
                export.overwrite,
            )?;
            for (tid, count, path) in &written {
                println!(
                    "Exported actor {tid}: {count} frames ({BONE_COUNT} bones, meters) via '{backend}' -> {path:?}"
                );
            }
        }
        Commands::Stream {
            input,
            port,
            fps,
            output,
            hold,
            opts,
            export,
        } => {
            if !fps.is_finite() || fps <= 0.0 {
                bail!("--fps must be a positive finite number, got {fps}");
            }
            let fbx_opts = export.to_fbx_options()?;
            if let Some(path) = &output {
                validate_output_path(path, export.overwrite || opts.max_people > 1)?;
            }
            let rig_init = MixamoRig::default();
            let mut server = BlenderStreamServer::bind(port, &rig_init, "Kinara Actor", fps)?;
            println!(
                "Kinara BoneStream listening on {} (Blender addon port {port})",
                server.local_addr()
            );
            let PipelineOutput {
                rig,
                actors,
                backend,
                fps,
            } = run_pipeline(&input, fps, &opts, Some(&mut server))?;
            if let Some(ref out_path) = output {
                write_multi_actor_output(
                    out_path,
                    &rig,
                    &actors,
                    fps,
                    &backend,
                    fbx_opts,
                    export.overwrite,
                )?;
            }
            let total_frames: usize = actors.values().map(Vec::len).max().unwrap_or(0);
            if hold {
                println!(
                    "Capture finished ({total_frames} frames buffered for Bake). Serving TCP commands (Ctrl+C to stop)..."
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
        Commands::Export {
            input,
            output,
            fps,
            export,
        } => {
            let fbx_opts = export.to_fbx_options()?;
            validate_output_path(&output, export.overwrite)?;
            let clip = CanonicalClip::load_json(&input)?;
            let rig = clip.build_rig()?;
            let frames = clip.to_pose_frames(&rig)?;
            let out_fps = fps.unwrap_or(clip.fps);
            if !out_fps.is_finite() || out_fps <= 0.0 {
                bail!("--fps / clip.fps must be a positive finite number, got {out_fps}");
            }
            write_output(&output, &rig, &frames, out_fps, &clip.backend, fbx_opts)?;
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
            hmr_model,
            model_dir,
        } => {
            fetch_preset(&preset, &mediapipe_pose, &hmr_model, &model_dir)?;
        }
        Commands::SetupHmr { venv, cuda } => {
            setup_hmr_venv(&venv, cuda.as_deref())?;
            println!("HMR Python environment ready at {venv:?}");
        }
        Commands::Ui => {
            open_desktop_ui()?;
        }
        Commands::Info { model_dir } => {
            let rig = MixamoRig::default();
            println!(
                "Kinara MoCap Engine | Bones: {BONE_COUNT} (Auto-Rig Pro 24 body + 30 hand + 100 face, Y-up meters, Binary FBX 7.4 & BVH)"
            );
            println!("Rig scale: {:.3}", rig.scale);
            println!("Model cache ({:?}):", model_dir);
            for (name, status) in all_model_statuses(&model_dir) {
                match status {
                    ModelStatus::Ready(bytes) => {
                        println!(
                            "  [ready]      {name} ({:.1} MB)",
                            bytes as f64 / (1024.0 * 1024.0)
                        );
                    }
                    ModelStatus::Incomplete(bytes) => {
                        println!("  [incomplete] {name} ({bytes} bytes)");
                    }
                    ModelStatus::Missing => {
                        println!("  [missing]    {name}");
                    }
                }
            }
        }
    }
    kinara::logging::info("kinara", "Session ended");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_output_dir(label: &str) -> PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("kinara-{label}-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        path
    }

    #[test]
    fn test_synthetic_end_to_end_process_to_binary_fbx_bvh_and_json() {
        let dir = temp_output_dir("cli");
        let fbx = dir.join("out.fbx");
        let bvh = dir.join("out.bvh");
        let json = dir.join("out.json");

        let args = BackendArgs {
            backend: "rtmpose".to_string(),
            mediapipe_pose: "full".to_string(),
            no_mediapipe_hand: false,
            mediapipe_face: false,
            face_input: None,
            hmr_model: None,
            device: "cpu".to_string(),
            model_dir: dir.clone(),
            filter_strength: 50.0,
            max_people: 1,
            no_body_ik: false,
            no_hand_ik: false,
            no_foot_lock: false,
        };
        let PipelineOutput {
            rig,
            actors,
            backend,
            fps,
        } = run_pipeline("synthetic:8:320x240", 30.0, &args, None).unwrap();
        assert_eq!((backend.as_str(), fps), ("synthetic", 30.0));
        let frames = actors.get(&1).expect("primary actor 1");
        assert_eq!(frames.len(), 8);
        let opts = FbxExportOptions {
            rest_pose: Some(RestPose::A),
            prepend_tpose: true,
        };
        write_output(&fbx, &rig, frames, 30.0, &backend, opts).unwrap();
        write_output(&bvh, &rig, frames, 30.0, &backend, opts).unwrap();
        write_output(&json, &rig, frames, 30.0, &backend, opts).unwrap();

        let clip = CanonicalClip::load_json(&json).unwrap();
        assert_eq!(clip.frames.len(), 8);
        assert!(std::fs::metadata(&fbx).unwrap().len() > 5000);
        assert!(std::fs::read_to_string(&bvh).unwrap().contains("Frames: 8"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_multi_actor_export_paths_and_files() {
        let dir = temp_output_dir("multi-actor");
        let base = dir.join("scene.json");

        let rig = MixamoRig::default();
        let mut actors = BTreeMap::new();
        actors.insert(
            1,
            vec![
                synthetic_oscillating_frame(&rig, 0, 0.0),
                synthetic_oscillating_frame(&rig, 1, 1.0 / 30.0),
            ],
        );
        actors.insert(2, vec![synthetic_oscillating_frame(&rig, 0, 0.0)]);

        let written = write_multi_actor_output(
            &base,
            &rig,
            &actors,
            30.0,
            "rtmpose",
            FbxExportOptions::default(),
            false,
        )
        .unwrap();
        assert_eq!(written.len(), 2);
        assert!(dir.join("scene_actor1.json").exists());
        assert!(dir.join("scene_actor2.json").exists());
        let original = std::fs::read(dir.join("scene_actor1.json")).unwrap();
        assert!(write_multi_actor_output(
            &base,
            &rig,
            &actors,
            30.0,
            "different",
            FbxExportOptions::default(),
            false
        )
        .is_err());
        assert_eq!(
            std::fs::read(dir.join("scene_actor1.json")).unwrap(),
            original
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
