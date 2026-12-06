//! Native desktop studio UI and live 3D skeleton viewport (`kinara ui`).

pub mod mannequin;
pub mod timeline;
pub mod viewport3d;

use anyhow::Result;
use eframe::egui;
use glam::{Mat3, Vec3};
use image::RgbImage;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::export::bvh::export_to_bvh;
use crate::export::canonical::CanonicalClip;
use crate::export::fbx::{export_to_fbx_with_options, FbxExportOptions, RestPose};
use crate::inference::hmr::{fetch_hmr_weights, HmrModel};
use crate::inference::mediapipe::FaceMeshTracker;
use crate::inference::models::{ensure_model, ExecutionBackend, ModelId};
use crate::inference::{InferenceBackendKind, InferenceOptions, MotionInferenceSession};
use crate::network::{BlenderStreamServer, BLENDER_STREAM_PORT};
use crate::skeleton::{MixamoRig, PoseFrame, BONE_COUNT};
use crate::solver::{
    apply_face_bones_from_blendshapes, apply_head_from_facemesh, LiveFootLock, PoseTemporalFilter,
};
use crate::video::VideoInputSource;
use mannequin::MannequinMesh;
use timeline::{draw_timeline, ClipTarget, TimelineState};
use viewport3d::{draw_3d_viewport, ViewportCamera};

#[derive(Default)]
struct UiSharedState {
    latest_rgb: Option<RgbImage>,
    latest_face_rgb: Option<RgbImage>,
    latest_poses: Vec<(u64, PoseFrame)>,
    recorded: Vec<PoseFrame>,
    status: String,
    fps_actual: f32,
    running: bool,
    paused: bool,
    logs: Vec<String>,
}

pub struct KinaraApp {
    input_source: String,
    face_input_source: String,
    backend: String,
    mp_pose: String,
    mp_hand: bool,
    mp_face: bool,
    hmr_model: String,
    device: String,
    model_dir: String,
    fps: f64,
    filter_strength: f64,
    body_ik: bool,
    hand_ik: bool,
    foot_lock: bool,
    stream_blender: bool,
    hold_stream: bool,
    stream_port: u16,
    max_people: usize,
    export_path: String,
    rest_pose: String,
    prepend_tpose: bool,
    fetch_preset: String,
    rig: MixamoRig,
    mannequin: Option<MannequinMesh>,
    shared: Arc<Mutex<UiSharedState>>,
    stop_flag: Arc<AtomicBool>,
    kill_flag: Arc<AtomicBool>,
    pause_flag: Arc<AtomicBool>,
    worker_handle: Option<std::thread::JoinHandle<()>>,
    last_tl_body: Option<String>,
    last_tl_head: Option<String>,
    video_tex: Option<egui::TextureHandle>,
    face_tex: Option<egui::TextureHandle>,
    viewport_cam: ViewportCamera,
    timeline: TimelineState,
    show_controls: bool,
    show_timeline: bool,
    show_terminal: bool,
    terminal_input: String,
    theme_applied: bool,
}

impl Default for KinaraApp {
    fn default() -> Self {
        let rig = MixamoRig::default();
        let mannequin = MannequinMesh::load_from_fbx(std::path::Path::new("assets/dummy.fbx"), &rig);
        let mut logs = vec!["[Kinara] Studio initialized.".to_string()];
        if mannequin.is_none() {
            logs.push("[Kinara] Warning: assets/dummy.fbx not found or unreadable; using capsule fallback.".to_string());
        }
        Self {
            input_source: "synthetic:90:640x480".to_string(),
            face_input_source: String::new(),
            backend: "rtmpose".to_string(),
            mp_pose: "full".to_string(),
            mp_hand: true,
            mp_face: false,
            hmr_model: "pear".to_string(),
            device: "auto".to_string(),
            model_dir: "models".to_string(),
            fps: 30.0,
            filter_strength: 50.0,
            body_ik: true,
            hand_ik: true,
            foot_lock: true,
            stream_blender: false,
            hold_stream: true,
            stream_port: BLENDER_STREAM_PORT,
            max_people: 4,
            export_path: "output.fbx".to_string(),
            rest_pose: "none".to_string(),
            prepend_tpose: false,
            fetch_preset: "all".to_string(),
            rig,
            mannequin,
            shared: Arc::new(Mutex::new(UiSharedState {
                status: "Ready - Drop videos on timeline or press Start".to_string(),
                logs,
                ..Default::default()
            })),
            stop_flag: Arc::new(AtomicBool::new(false)),
            kill_flag: Arc::new(AtomicBool::new(false)),
            pause_flag: Arc::new(AtomicBool::new(false)),
            worker_handle: None,
            last_tl_body: None,
            last_tl_head: None,
            video_tex: None,
            face_tex: None,
            viewport_cam: ViewportCamera::default(),
            timeline: TimelineState::default(),
            show_controls: true,
            show_timeline: true,
            show_terminal: false,
            terminal_input: String::new(),
            theme_applied: false,
        }
    }
}

fn split_shell_args(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in raw.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => cur.push(ch),
            None if ch == '"' || ch == '\'' => quote = Some(ch),
            None if ch.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn sanitized_fps(fps: f64) -> f64 {
    if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        30.0
    }
}

impl KinaraApp {
    fn apply_studio_theme(&mut self, ctx: &egui::Context) {
        if self.theme_applied {
            return;
        }
        self.theme_applied = true;
        let mut style = (*ctx.style()).clone();
        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.visuals = egui::Visuals::dark();
        style.visuals.panel_fill = egui::Color32::from_rgb(9, 16, 32);
        style.visuals.window_fill = egui::Color32::from_rgb(12, 21, 42);
        style.visuals.extreme_bg_color = egui::Color32::from_rgb(7, 13, 27);
        style.visuals.faint_bg_color = egui::Color32::from_rgb(14, 24, 48);
        style.visuals.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(15, 27, 52);
        style.visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(28, 50, 92));
        style.visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(20, 36, 68);
        style.visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(30, 56, 104);
        style.visuals.widgets.active.bg_fill = egui::Color32::from_rgb(42, 118, 210);
        style.visuals.selection.bg_fill = egui::Color32::from_rgb(36, 102, 188);
        ctx.set_style(style);
    }

    fn kill_all(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        self.kill_flag.store(true, Ordering::SeqCst);
        self.pause_flag.store(false, Ordering::SeqCst);
        self.video_tex = None;
        self.face_tex = None;
        let mut st = self.shared.lock().unwrap();
        st.running = false;
        st.paused = false;
        st.latest_poses.clear();
        st.latest_rgb = None;
        st.latest_face_rgb = None;
        st.recorded.clear();
        st.status = "Killed - All tasks halted".to_string();
        st.logs.push("[Kinara] Killed all active capture & stream tasks.".to_string());
    }

    fn start_worker(&mut self) {
        if let Some(prev) = self.worker_handle.take() {
            self.stop_flag.store(true, Ordering::SeqCst);
            let _ = prev.join();
        }
        self.stop_flag.store(false, Ordering::SeqCst);
        self.kill_flag.store(false, Ordering::SeqCst);
        self.pause_flag.store(false, Ordering::SeqCst);
        let shared = Arc::clone(&self.shared);
        let stop = Arc::clone(&self.stop_flag);
        let kill = Arc::clone(&self.kill_flag);
        let pause = Arc::clone(&self.pause_flag);
        let input_src = self.input_source.clone();
        let face_src = self.face_input_source.trim().to_string();
        let backend_str = self.backend.clone();
        let mp_pose = self.mp_pose.clone();
        let mp_hand = self.mp_hand;
        let mp_face = self.mp_face;
        let hmr_model = self.hmr_model.clone();
        let device = self.device.clone();
        let model_dir = PathBuf::from(&self.model_dir);
        let fps = sanitized_fps(self.fps);
        let filter_strength = self.filter_strength;
        let body_ik = self.body_ik;
        let hand_ik = self.hand_ik;
        let foot_lock_on = self.foot_lock;
        let stream_on = self.stream_blender;
        let hold_stream = self.hold_stream;
        let stream_port = self.stream_port;
        let max_people = self.max_people.max(1);
        let rig = self.rig.clone();

        {
            let mut s = shared.lock().unwrap();
            s.running = true;
            s.recorded.clear();
            s.fps_actual = 0.0;
            s.status = "Initializing capture & models...".to_string();
        }

        self.worker_handle = Some(std::thread::spawn(move || {
            let res = (|| -> Result<()> {
                let mut video = VideoInputSource::open(&input_src, Some(fps))?;
                let mut face_video = if face_src.is_empty() {
                    None
                } else {
                    Some(VideoInputSource::open(&face_src, Some(fps))?)
                };

                let is_synthetic = input_src.starts_with("synthetic:");
                let exec_backend = ExecutionBackend::parse(&device);
                let mut session = if is_synthetic {
                    None
                } else {
                    let body_mp_face = mp_face && face_video.is_none();
                    let kind = InferenceBackendKind::parse(
                        &backend_str,
                        &mp_pose,
                        mp_hand,
                        body_mp_face,
                        Some(&hmr_model),
                    )?;
                    Some(MotionInferenceSession::open(&InferenceOptions {
                        model_dir: model_dir.clone(),
                        execution: exec_backend,
                        kind,
                        body_ik,
                        hand_ik,
                    })?)
                };
                let mut face_tracker = if face_video.is_some() && !is_synthetic {
                    Some(FaceMeshTracker::load(&model_dir, exec_backend)?)
                } else {
                    None
                };

                let mut server = if stream_on {
                    Some(BlenderStreamServer::bind(stream_port, &rig, "Kinara Actor", fps)?)
                } else {
                    None
                };

                let mut filters: HashMap<u64, PoseTemporalFilter> = HashMap::new();
                let mut foot_locks: HashMap<u64, LiveFootLock> = HashMap::new();
                let mut frame_idx = 0usize;

                while !stop.load(Ordering::SeqCst) {
                    while pause.load(Ordering::SeqCst) && !stop.load(Ordering::SeqCst) {
                        std::thread::sleep(std::time::Duration::from_millis(30));
                    }
                    if stop.load(Ordering::SeqCst) {
                        break;
                    }
                    let t0 = std::time::Instant::now();
                    let Some(rgb) = video.read_frame()? else {
                        break;
                    };
                    let ts = frame_idx as f64 / fps;
                    let mut people = if let Some(ref mut sess) = session {
                        sess.infer_people(&rgb, &rig, frame_idx, ts, body_ik, hand_ik, max_people)?
                    } else {
                        let mut f = PoseFrame::neutral(&rig, frame_idx, ts, Vec3::new(0.0, rig.rest[0].y, 0.0));
                        let ph = (ts as f32 * 2.5).sin();
                        f.local_rotations[16] = Mat3::from_rotation_z(-0.35 + 0.25 * ph);
                        f.local_rotations[17] = Mat3::from_rotation_z(0.35 - 0.25 * ph);
                        f.update_fk(&rig);
                        vec![(1, f)]
                    };

                    let mut latest_face_rgb = None;
                    if let Some(ref mut fv) = face_video {
                        if let Some(face_rgb) = fv.read_frame()? {
                            if let Some(ref mut ft) = face_tracker {
                                if let Some((lms, shapes)) = ft.detect(&face_rgb, None)? {
                                    if let Some((_, primary)) = people.first_mut() {
                                        apply_head_from_facemesh(&lms, &rig, primary);
                                        apply_face_bones_from_blendshapes(&shapes, &rig, primary);
                                        primary.face_landmarks = Some(lms);
                                        primary.face_blendshapes = Some(shapes);
                                    }
                                }
                            }
                            latest_face_rgb = Some(face_rgb);
                        }
                    }

                    for (tid, pose) in &mut people {
                        filters
                            .entry(*tid)
                            .or_insert_with(|| PoseTemporalFilter::new(filter_strength))
                            .apply(pose, &rig);
                        foot_locks
                            .entry(*tid)
                            .or_default()
                            .apply(pose, &rig, foot_lock_on);
                    }

                    if let Some(ref mut srv) = server {
                        let batch: Vec<(u64, String, PoseFrame)> = people
                            .iter()
                            .map(|(tid, p)| (*tid, format!("Actor {tid}"), p.clone()))
                            .collect();
                        srv.broadcast_actors(&batch);
                    }

                    if !input_src.starts_with("camera:") {
                        let target_dt = std::time::Duration::from_secs_f64(1.0 / fps);
                        if let Some(rem) = target_dt.checked_sub(t0.elapsed()) {
                            std::thread::sleep(rem);
                        }
                    }

                    let dt = t0.elapsed().as_secs_f32().max(1e-4);
                    if stop.load(Ordering::SeqCst) || kill.load(Ordering::SeqCst) {
                        break;
                    }
                    {
                        let mut st = shared.lock().unwrap();
                        st.latest_rgb = Some(rgb);
                        if latest_face_rgb.is_some() {
                            st.latest_face_rgb = latest_face_rgb;
                        }
                        if let Some((_, primary)) = people.first() {
                            st.recorded.push(primary.clone());
                        }
                        st.latest_poses = people;
                        st.fps_actual = 1.0 / dt;
                        st.status = format!(
                            "Live - frame {} - {} actor(s) - {:.1} fps",
                            frame_idx + 1,
                            st.latest_poses.len(),
                            st.fps_actual
                        );
                    }
                    frame_idx += 1;
                }

                if hold_stream {
                    if let Some(ref mut srv) = server {
                        while !stop.load(Ordering::SeqCst) && srv.client_count() > 0 {
                            srv.accept_new_connections();
                            srv.poll_client_commands();
                            std::thread::sleep(std::time::Duration::from_millis(20));
                        }
                    }
                }
                Ok(())
            })();

            let mut st = shared.lock().unwrap();
            st.running = false;
            st.paused = false;
            if !kill.load(Ordering::SeqCst) {
                st.status = match res {
                    Ok(()) => format!("Finished - {} frame(s) buffered", st.recorded.len()),
                    Err(e) => format!("Error: {e}"),
                };
            }
        }));
    }

    fn fbx_options(&self) -> FbxExportOptions {
        let rest_pose = match self.rest_pose.trim().to_ascii_lowercase().as_str() {
            "t" => Some(RestPose::T),
            "a" => Some(RestPose::A),
            _ => None,
        };
        FbxExportOptions {
            rest_pose,
            prepend_tpose: self.prepend_tpose,
        }
    }

    fn export_recorded(&self) -> String {
        let frames = {
            let st = self.shared.lock().unwrap();
            if st.recorded.is_empty() {
                return "No frames recorded yet.".to_string();
            }
            st.recorded.clone()
        };
        let path = PathBuf::from(&self.export_path);
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let fps = sanitized_fps(self.fps);
        let res = match ext.as_str() {
            "fbx" => export_to_fbx_with_options(&path, &self.rig, &frames, fps, self.fbx_options()),
            "bvh" => export_to_bvh(&path, &self.rig, &frames, fps),
            "json" => CanonicalClip::from_frames(&self.rig, &frames, fps, &self.backend).save_json(&path),
            _ => Err(anyhow::anyhow!("Unsupported extension '.{ext}' (use .fbx, .bvh, or .json)")),
        };
        match res {
            Ok(()) => format!("Exported {} frames -> {}", frames.len(), path.display()),
            Err(e) => format!("Export error: {e}"),
        }
    }

    fn fetch_models_bg(&self, preset: String) {
        let dir = PathBuf::from(&self.model_dir);
        let mp_pose = self.mp_pose.clone();
        let hmr_model = self.hmr_model.clone();
        let shared = Arc::clone(&self.shared);
        shared.lock().unwrap().logs.push(format!("[Models] Fetching preset '{preset}' into {}...", dir.display()));
        std::thread::spawn(move || {
            let res = (|| -> Result<usize> {
                let mut count = 0usize;
                let p = preset.trim().to_ascii_lowercase();
                if p == "rtmpose" || p == "all" {
                    for id in [ModelId::YoloxTinyHumanArt, ModelId::YoloxCoco, ModelId::RtmposeWholebody, ModelId::RtmposeBody, ModelId::RtmposeHand] {
                        ensure_model(&dir, id)?;
                        count += 1;
                    }
                }
                if p == "mediapipe" || p == "all" {
                    let pose_id = match mp_pose.as_str() {
                        "lite" => ModelId::MpPoseLite,
                        "heavy" => ModelId::MpPoseHeavy,
                        _ => ModelId::MpPoseFull,
                    };
                    for id in [ModelId::MpPersonDet, pose_id, ModelId::MpPalmDet, ModelId::MpHand, ModelId::MpFaceDet, ModelId::MpFaceMesh] {
                        ensure_model(&dir, id)?;
                        count += 1;
                    }
                }
                if p == "hmr" || p == "all" {
                    fetch_hmr_weights(HmrModel::parse(&hmr_model)?)?;
                    count += 1;
                }
                Ok(count)
            })();
            let mut st = shared.lock().unwrap();
            match res {
                Ok(n) => st.logs.push(format!("[Models] Ready ({n} model(s) verified).")),
                Err(e) => st.logs.push(format!("[Models] Error: {e}")),
            }
        });
    }

    fn run_terminal_command(&mut self, raw: &str) {
        let tokens = split_shell_args(raw);
        if tokens.is_empty() {
            return;
        }
        let cmd = tokens[0].to_ascii_lowercase();
        let mut i = if matches!(cmd.as_str(), "process" | "stream" | "set" | "fetch-models") { 1 } else { 0 };
        let mut start_after = matches!(cmd.as_str(), "process" | "stream" | "start");
        if cmd == "stream" {
            self.stream_blender = true;
        }

        while i < tokens.len() {
            let tok = tokens[i].as_str();
            let next = tokens.get(i + 1).map(String::as_str);
            match tok {
                "-i" | "--input" if next.is_some() => { self.input_source = next.unwrap().to_string(); i += 2; continue; }
                "--face-input" if next.is_some() => { self.face_input_source = next.unwrap().to_string(); i += 2; continue; }
                "-o" | "--output" if next.is_some() => { self.export_path = next.unwrap().to_string(); i += 2; continue; }
                "--fps" if next.is_some() => { if let Ok(v) = next.unwrap().parse::<f64>() { self.fps = v.max(1.0); } i += 2; continue; }
                "--backend" if next.is_some() => { self.backend = next.unwrap().to_string(); i += 2; continue; }
                "--mediapipe-pose" if next.is_some() => { self.mp_pose = next.unwrap().to_string(); i += 2; continue; }
                "--no-mediapipe-hand" => { self.mp_hand = false; }
                "--mediapipe-face" => { self.mp_face = true; }
                "--hmr-model" if next.is_some() => { self.hmr_model = next.unwrap().to_string(); i += 2; continue; }
                "--device" if next.is_some() => { self.device = next.unwrap().to_string(); i += 2; continue; }
                "--model-dir" if next.is_some() => { self.model_dir = next.unwrap().to_string(); i += 2; continue; }
                "--filter-strength" if next.is_some() => { if let Ok(v) = next.unwrap().parse::<f64>() { self.filter_strength = v.clamp(1.0, 100.0); } i += 2; continue; }
                "--max-people" if next.is_some() => { if let Ok(v) = next.unwrap().parse::<usize>() { self.max_people = v.clamp(1, 16); } i += 2; continue; }
                "--no-body-ik" => { self.body_ik = false; }
                "--no-hand-ik" => { self.hand_ik = false; }
                "--no-foot-lock" => { self.foot_lock = false; }
                "--port" if next.is_some() => { if let Ok(v) = next.unwrap().parse::<u16>() { self.stream_port = v; } i += 2; continue; }
                "--hold" => { self.hold_stream = true; }
                "--rest-pose" if next.is_some() => { self.rest_pose = next.unwrap().to_string(); i += 2; continue; }
                "--prepend-tpose" => { self.prepend_tpose = true; }
                "--preset" if next.is_some() => { self.fetch_preset = next.unwrap().to_string(); i += 2; continue; }
                _ => {}
            }
            i += 1;
        }

        match cmd.as_str() {
            "help" => {
                self.shared.lock().unwrap().logs.push(
                    "[CLI] Commands: process | stream | set | fetch-models | export | info | start | pause | resume | stop | kill | clear\n  Flags: --input --face-input --output --fps --backend --mediapipe-pose --no-mediapipe-hand --mediapipe-face --hmr-model --device --model-dir --filter-strength --max-people --no-body-ik --no-hand-ik --no-foot-lock --port --hold --rest-pose --prepend-tpose".to_string()
                );
                start_after = false;
            }
            "info" => {
                self.shared.lock().unwrap().logs.push(format!(
                    "[Info] Bones: {BONE_COUNT} | Scale: {:.3} | Backend: {} | Device: {} | FPS: {} | Rest: {}",
                    self.rig.scale, self.backend, self.device, self.fps, self.rest_pose
                ));
                start_after = false;
            }
            "fetch-models" => {
                self.fetch_models_bg(self.fetch_preset.clone());
                start_after = false;
            }
            "export" => {
                let msg = self.export_recorded();
                self.shared.lock().unwrap().logs.push(format!("[Export] {msg}"));
                start_after = false;
            }
            "pause" => {
                self.pause_flag.store(true, Ordering::SeqCst);
                let mut st = self.shared.lock().unwrap();
                st.paused = true;
                st.status = "Paused".to_string();
                start_after = false;
            }
            "resume" => {
                self.pause_flag.store(false, Ordering::SeqCst);
                self.shared.lock().unwrap().paused = false;
                start_after = false;
            }
            "stop" => {
                self.stop_flag.store(true, Ordering::SeqCst);
                start_after = false;
            }
            "kill" => {
                self.kill_all();
                start_after = false;
            }
            "clear" => {
                self.shared.lock().unwrap().logs.clear();
                start_after = false;
            }
            "process" | "stream" | "set" | "start" => {}
            other => {
                self.shared.lock().unwrap().logs.push(format!(
                    "[CLI] Unknown command '{other}'. Type 'help' for commands."
                ));
                start_after = false;
            }
        }

        if start_after {
            self.start_worker();
        }
    }
}

fn update_texture(
    ctx: &egui::Context,
    slot: &mut Option<egui::TextureHandle>,
    name: &str,
    rgb: Option<RgbImage>,
) {
    if let Some(img) = rgb {
        let size = [img.width() as usize, img.height() as usize];
        let color_img = egui::ColorImage::from_rgb(size, img.as_raw());
        if let Some(ref mut tex) = slot {
            tex.set(color_img, egui::TextureOptions::LINEAR);
        } else {
            *slot = Some(ctx.load_texture(name, color_img, egui::TextureOptions::LINEAR));
        }
    }
}

impl eframe::App for KinaraApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.apply_studio_theme(ctx);

        let (running, paused, status, latest_rgb, latest_face_rgb, latest_poses, rec_len) = {
            let mut st = self.shared.lock().unwrap();
            (
                st.running,
                st.paused,
                st.status.clone(),
                st.latest_rgb.take(),
                st.latest_face_rgb.take(),
                st.latest_poses.clone(),
                st.recorded.len(),
            )
        };

        update_texture(ctx, &mut self.video_tex, "kinara_cam", latest_rgb);
        update_texture(ctx, &mut self.face_tex, "kinara_face_cam", latest_face_rgb);

        if running {
            ctx.request_repaint();
        }

        egui::TopBottomPanel::top("kinara_header").show(ctx, |ui| {
            egui::menu::bar(ui, |ui| {
                ui.strong(egui::RichText::new("Kinara").size(15.0).color(egui::Color32::from_rgb(96, 195, 255)));
                ui.separator();

                ui.menu_button("File", |ui| {
                    if ui.button("Add Body Video to Timeline").clicked() {
                        let p = self.input_source.clone();
                        self.timeline.add_video_file(p);
                        ui.close_menu();
                    }
                    if !self.face_input_source.trim().is_empty()
                        && ui.button("Add Face Closeup to Timeline").clicked()
                    {
                        let p = self.face_input_source.clone();
                        self.timeline.add_video_file(p);
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Export (.fbx / .bvh / .json)").clicked() {
                        let msg = self.export_recorded();
                        let mut st = self.shared.lock().unwrap();
                        st.logs.push(format!("[Export] {msg}"));
                        st.status = msg;
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Exit").clicked() {
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                });

                ui.menu_button("View", |ui| {
                    ui.checkbox(&mut self.show_controls, "Controls Panel");
                    ui.checkbox(&mut self.show_timeline, "Video Timeline");
                    ui.checkbox(&mut self.show_terminal, "Terminal");
                    ui.separator();
                    ui.checkbox(&mut self.viewport_cam.show_bones, "3D Skeleton Overlay");
                    if ui.button("Reset 3D Camera").clicked() {
                        self.viewport_cam = ViewportCamera {
                            show_bones: self.viewport_cam.show_bones,
                            ..Default::default()
                        };
                        ui.close_menu();
                    }
                    if ui.button("Reload Mannequin").clicked() {
                        self.mannequin = MannequinMesh::load_from_fbx(
                            std::path::Path::new("assets/dummy.fbx"),
                            &self.rig,
                        );
                        if let Ok(mut st) = self.shared.lock() {
                            st.logs.push(if self.mannequin.is_some() {
                                "[Kinara] Reloaded assets/dummy.fbx.".to_string()
                            } else {
                                "[Kinara] Failed to reload assets/dummy.fbx.".to_string()
                            });
                        }
                        ui.close_menu();
                    }
                });

                ui.menu_button("Terminal", |ui| {
                    let label = if self.show_terminal { "Hide Terminal" } else { "Open Terminal" };
                    if ui.button(label).clicked() {
                        self.show_terminal = !self.show_terminal;
                        ui.close_menu();
                    }
                    if ui.button("Clear Logs").clicked() {
                        self.shared.lock().unwrap().logs.clear();
                        ui.close_menu();
                    }
                });

                ui.menu_button("Capture", |ui| {
                    if !running {
                        if ui.button("Start Capture").clicked() {
                            self.start_worker();
                            ui.close_menu();
                        }
                    } else {
                        let p_lbl = if paused { "Resume" } else { "Pause" };
                        if ui.button(p_lbl).clicked() {
                            let next = !paused;
                            self.pause_flag.store(next, Ordering::SeqCst);
                            let mut st = self.shared.lock().unwrap();
                            st.paused = next;
                            if next {
                                st.status = "Paused".to_string();
                            }
                            ui.close_menu();
                        }
                        if ui.button("Stop Capture").clicked() {
                            self.stop_flag.store(true, Ordering::SeqCst);
                            ui.close_menu();
                        }
                        if ui.button("Kill Everything").clicked() {
                            self.kill_all();
                            ui.close_menu();
                        }
                    }
                });

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let pill_color = if running {
                        egui::Color32::from_rgb(28, 110, 195)
                    } else {
                        egui::Color32::from_rgb(22, 42, 78)
                    };
                    egui::Frame::new()
                        .fill(pill_color)
                        .corner_radius(10.0)
                        .inner_margin(egui::Margin::symmetric(10, 2))
                        .show(ui, |ui| {
                            ui.label(egui::RichText::new(&status).size(12.0).color(egui::Color32::WHITE));
                        });
                });
            });
        });

        if self.show_controls {
            egui::SidePanel::left("kinara_controls").min_width(280.0).show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.label(egui::RichText::new("CAPTURE SOURCES").small().strong().color(egui::Color32::from_rgb(130, 150, 175)));
                ui.label("Body Camera / Video");
                ui.text_edit_singleline(&mut self.input_source);
                ui.label("Face Closeup Source (optional)");
                ui.text_edit_singleline(&mut self.face_input_source);
                ui.separator();

                ui.label(egui::RichText::new("SOLVER & BACKEND").small().strong().color(egui::Color32::from_rgb(130, 150, 175)));
                ui.horizontal(|ui| {
                    ui.label("Backend:");
                    egui::ComboBox::from_id_salt("backend_cb")
                        .selected_text(&self.backend)
                        .show_ui(ui, |ui| {
                            for b in ["rtmpose", "rtmpose-body", "mediapipe", "hmr"] {
                                ui.selectable_value(&mut self.backend, b.to_string(), b);
                            }
                        });
                });

                if self.backend == "mediapipe" {
                    ui.horizontal(|ui| {
                        ui.label("MP Pose:");
                        egui::ComboBox::from_id_salt("mp_pose_cb")
                            .selected_text(&self.mp_pose)
                            .show_ui(ui, |ui| {
                                for p in ["lite", "full", "heavy"] {
                                    ui.selectable_value(&mut self.mp_pose, p.to_string(), p);
                                }
                            });
                    });
                    ui.checkbox(&mut self.mp_hand, "MediaPipe Hands 3D");
                    ui.checkbox(&mut self.mp_face, "MediaPipe FaceMesh 478");
                } else if self.backend == "hmr" {
                    ui.horizontal(|ui| {
                        ui.label("HMR Model:");
                        egui::ComboBox::from_id_salt("hmr_cb")
                            .selected_text(&self.hmr_model)
                            .show_ui(ui, |ui| {
                                for m in ["pear", "exmr", "flowhmr", "gvhmr", "gemx", "prompthmr"] {
                                    ui.selectable_value(&mut self.hmr_model, m.to_string(), m);
                                }
                            });
                    });
                }

                ui.horizontal(|ui| {
                    ui.label("Device:");
                    egui::ComboBox::from_id_salt("dev_cb")
                        .selected_text(&self.device)
                        .show_ui(ui, |ui| {
                            for d in ["auto", "directml", "cuda", "cpu"] {
                                ui.selectable_value(&mut self.device, d.to_string(), d);
                            }
                        });
                });

                ui.add(egui::Slider::new(&mut self.fps, 1.0..=120.0).text("FPS"));
                ui.add(egui::Slider::new(&mut self.filter_strength, 1.0..=100.0).text("Filter"));
                ui.checkbox(&mut self.body_ik, "Hinge Constraints");
                ui.checkbox(&mut self.hand_ik, "Hand / Finger Solver");
                ui.checkbox(&mut self.foot_lock, "Live Foot Lock");
                ui.checkbox(&mut self.stream_blender, "Blender Stream");
                if self.stream_blender {
                    ui.horizontal(|ui| {
                        ui.label("Port:");
                        ui.add(egui::DragValue::new(&mut self.stream_port).range(1024..=65535));
                        ui.checkbox(&mut self.hold_stream, "Hold");
                    });
                }
                ui.add(egui::Slider::new(&mut self.max_people, 1..=16).text("Max Actors"));

                ui.horizontal(|ui| {
                    ui.label("Models:");
                    ui.text_edit_singleline(&mut self.model_dir);
                });
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("fetch_cb")
                        .selected_text(&self.fetch_preset)
                        .show_ui(ui, |ui| {
                            for p in ["all", "rtmpose", "mediapipe", "hmr"] {
                                ui.selectable_value(&mut self.fetch_preset, p.to_string(), p);
                            }
                        });
                    if ui.button("Fetch Models").clicked() {
                        self.fetch_models_bg(self.fetch_preset.clone());
                    }
                });

                ui.separator();
                ui.horizontal(|ui| {
                    if !running {
                        let btn = egui::Button::new("Start Capture").fill(egui::Color32::from_rgb(35, 130, 185));
                        if ui.add(btn).clicked() {
                            self.start_worker();
                        }
                    } else {
                        let p_lbl = if paused { "Resume" } else { "Pause" };
                        if ui.button(p_lbl).clicked() {
                            let next = !paused;
                            self.pause_flag.store(next, Ordering::SeqCst);
                            let mut st = self.shared.lock().unwrap();
                            st.paused = next;
                            if next {
                                st.status = "Paused".to_string();
                            }
                        }
                        let stop_btn = egui::Button::new("Stop").fill(egui::Color32::from_rgb(42, 85, 145));
                        if ui.add(stop_btn).clicked() {
                            self.stop_flag.store(true, Ordering::SeqCst);
                        }
                        let kill_btn = egui::Button::new("Kill").fill(egui::Color32::from_rgb(165, 45, 60));
                        if ui.add(kill_btn).clicked() {
                            self.kill_all();
                        }
                    }
                });

                ui.separator();
                ui.label(egui::RichText::new(format!("EXPORT ({rec_len} FRAMES)")).small().strong().color(egui::Color32::from_rgb(130, 150, 175)));
                ui.text_edit_singleline(&mut self.export_path);
                ui.horizontal(|ui| {
                    ui.label("Rest Pose:");
                    egui::ComboBox::from_id_salt("rest_pose_cb")
                        .selected_text(&self.rest_pose)
                        .show_ui(ui, |ui| {
                            for r in ["none", "t", "a"] {
                                ui.selectable_value(&mut self.rest_pose, r.to_string(), r);
                            }
                        });
                    ui.checkbox(&mut self.prepend_tpose, "Prepend T");
                });
                if ui.button("Save (.fbx / .bvh / .json)").clicked() {
                    let msg = self.export_recorded();
                    self.shared.lock().unwrap().status = msg;
                }

                if let Some((_, primary)) = latest_poses.first() {
                    if let Some(ref shapes) = primary.face_blendshapes {
                        ui.separator();
                        ui.label(egui::RichText::new("FACE EXPRESSIONS").small().strong().color(egui::Color32::from_rgb(110, 185, 255)));
                        for (name, val) in shapes.iter().filter(|(_, v)| *v > 0.05).take(8) {
                            ui.add(egui::ProgressBar::new(*val).text(format!("{name}: {:.0}%", val * 100.0)));
                        }
                    }
                }
            });
            });
        }

        if self.show_terminal {
            egui::TopBottomPanel::bottom("kinara_terminal")
                .resizable(true)
                .min_height(110.0)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong("TERMINAL");
                        if ui.small_button("Clear").clicked() {
                            self.shared.lock().unwrap().logs.clear();
                        }
                        if ui.small_button("Close").clicked() {
                            self.show_terminal = false;
                        }
                    });
                    let logs = self.shared.lock().unwrap().logs.clone();
                    egui::ScrollArea::vertical().max_height(80.0).stick_to_bottom(true).show(ui, |ui| {
                        for line in &logs {
                            ui.monospace(egui::RichText::new(line).size(11.5));
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.monospace(">");
                        let resp = ui.text_edit_singleline(&mut self.terminal_input);
                        if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                            let cmd = self.terminal_input.trim().to_string();
                            self.terminal_input.clear();
                            if !cmd.is_empty() {
                                self.shared.lock().unwrap().logs.push(format!("> {cmd}"));
                                self.run_terminal_command(&cmd);
                            }
                        }
                    });
                });
        }

        if self.show_timeline {
            egui::TopBottomPanel::bottom("kinara_timeline")
                .resizable(true)
                .min_height(145.0)
                .show(ctx, |ui| {
                    draw_timeline(ui, &mut self.timeline);
                });
        }

        let body_tl = self.timeline.active_target_path(ClipTarget::Body);
        if body_tl != self.last_tl_body {
            if let Some(ref body_p) = body_tl {
                self.input_source = body_p.clone();
            }
            self.last_tl_body = body_tl;
        }
        let head_tl = self.timeline.active_target_path(ClipTarget::Head);
        if head_tl != self.last_tl_head {
            if let Some(ref head_p) = head_tl {
                self.face_input_source = head_p.clone();
            }
            self.last_tl_head = head_tl;
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            let avail = ui.available_size();
            let half_w = (avail.x * 0.42 - 8.0).max(160.0);
            let right_w = (avail.x - half_w - 16.0).max(220.0);

            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label("Body Camera Feed");
                    let body_h = (if self.face_tex.is_some() { avail.y * 0.55 } else { avail.y - 36.0 }).max(1.0);
                    if let Some(ref tex) = self.video_tex {
                        let tsize = tex.size_vec2();
                        let scale = (half_w / tsize.x).min(body_h / tsize.y).min(1.0);
                        ui.image((tex.id(), tsize * scale));
                    } else {
                        ui.label("Drop a video onto the timeline below.");
                    }

                    if let Some(ref ftex) = self.face_tex {
                        ui.separator();
                        ui.label("Face Closeup Feed");
                        let tsize = ftex.size_vec2();
                        let scale = (half_w / tsize.x).min((avail.y * 0.35).max(1.0) / tsize.y).min(1.0);
                        ui.image((ftex.id(), tsize * scale));
                    }
                });

                ui.separator();

                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        ui.label("3D Figurine Viewport (Drag: Orbit | Right/Mid Drag: Pan | Scroll: Zoom)");
                        ui.checkbox(&mut self.viewport_cam.show_bones, "Bones");
                        if ui.small_button("Reset").clicked() {
                            self.viewport_cam = ViewportCamera {
                                show_bones: self.viewport_cam.show_bones,
                                ..Default::default()
                            };
                        }
                    });
                    draw_3d_viewport(
                        ui,
                        &mut self.viewport_cam,
                        &self.rig,
                        self.mannequin.as_ref(),
                        &latest_poses,
                        egui::vec2(right_w, (avail.y - 36.0).max(200.0)),
                    );
                });
            });
        });
    }
}

pub fn launch_desktop_ui() -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1240.0, 740.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Kinara MoCap Studio",
        options,
        Box::new(|_cc| Ok(Box::<KinaraApp>::default())),
    )
    .map_err(|e| anyhow::anyhow!("Desktop UI exited with error: {e}"))
}
