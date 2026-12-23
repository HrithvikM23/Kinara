//! Native desktop studio UI and live 3D skeleton viewport (`kinara ui`).

pub mod mannequin;
pub mod timeline;
pub mod viewport3d;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ThemeMode {
    Light,
    Dark,
}

#[derive(Clone, Copy)]
pub struct StudioPalette {
    pub canvas: egui::Color32,
    pub surface: egui::Color32,
    pub surface_subtle: egui::Color32,
    pub hover: egui::Color32,
    pub active_row: egui::Color32,
    pub border: egui::Color32,
    pub control_border: egui::Color32,
    pub ink: egui::Color32,
    pub ink_muted: egui::Color32,
    pub cta_bg: egui::Color32,
    pub cta_fg: egui::Color32,
    pub blue_bg: egui::Color32,
    pub blue_fg: egui::Color32,
    pub green_bg: egui::Color32,
    pub green_fg: egui::Color32,
    pub amber_bg: egui::Color32,
    pub amber_fg: egui::Color32,
    pub red_bg: egui::Color32,
    pub red_fg: egui::Color32,
    pub vp_bg: egui::Color32,
    pub vp_grid: egui::Color32,
    pub vp_axis: egui::Color32,
    pub vp_outline: egui::Color32,
}

impl StudioPalette {
    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Light => Self {
                canvas: egui::Color32::from_rgb(247, 246, 243),
                surface: egui::Color32::from_rgb(255, 255, 255),
                surface_subtle: egui::Color32::from_rgb(240, 239, 234),
                hover: egui::Color32::from_rgb(233, 232, 226),
                active_row: egui::Color32::from_rgb(227, 225, 218),
                border: egui::Color32::from_rgb(228, 226, 220),
                control_border: egui::Color32::from_rgb(138, 136, 129),
                ink: egui::Color32::from_rgb(17, 17, 17),
                ink_muted: egui::Color32::from_rgb(89, 88, 84),
                cta_bg: egui::Color32::from_rgb(17, 17, 17),
                cta_fg: egui::Color32::from_rgb(255, 255, 255),
                blue_bg: egui::Color32::from_rgb(225, 243, 254),
                blue_fg: egui::Color32::from_rgb(24, 90, 135),
                green_bg: egui::Color32::from_rgb(237, 243, 236),
                green_fg: egui::Color32::from_rgb(43, 91, 47),
                amber_bg: egui::Color32::from_rgb(251, 243, 219),
                amber_fg: egui::Color32::from_rgb(125, 83, 0),
                red_bg: egui::Color32::from_rgb(253, 235, 236),
                red_fg: egui::Color32::from_rgb(159, 47, 45),
                vp_bg: egui::Color32::from_rgb(242, 241, 236),
                vp_grid: egui::Color32::from_rgb(221, 218, 210),
                vp_axis: egui::Color32::from_rgb(181, 178, 168),
                vp_outline: egui::Color32::from_rgb(38, 37, 35),
            },
            ThemeMode::Dark => Self {
                canvas: egui::Color32::from_rgb(17, 18, 20),
                surface: egui::Color32::from_rgb(24, 26, 29),
                surface_subtle: egui::Color32::from_rgb(30, 32, 37),
                hover: egui::Color32::from_rgb(37, 40, 46),
                active_row: egui::Color32::from_rgb(42, 46, 54),
                border: egui::Color32::from_rgb(44, 48, 56),
                control_border: egui::Color32::from_rgb(96, 101, 112),
                ink: egui::Color32::from_rgb(242, 241, 237),
                ink_muted: egui::Color32::from_rgb(168, 167, 161),
                cta_bg: egui::Color32::from_rgb(234, 233, 228),
                cta_fg: egui::Color32::from_rgb(17, 17, 17),
                blue_bg: egui::Color32::from_rgb(24, 49, 72),
                blue_fg: egui::Color32::from_rgb(148, 206, 248),
                green_bg: egui::Color32::from_rgb(25, 48, 28),
                green_fg: egui::Color32::from_rgb(158, 214, 163),
                amber_bg: egui::Color32::from_rgb(51, 38, 15),
                amber_fg: egui::Color32::from_rgb(242, 201, 107),
                red_bg: egui::Color32::from_rgb(61, 25, 27),
                red_fg: egui::Color32::from_rgb(247, 161, 163),
                vp_bg: egui::Color32::from_rgb(21, 23, 27),
                vp_grid: egui::Color32::from_rgb(36, 40, 48),
                vp_axis: egui::Color32::from_rgb(62, 69, 84),
                vp_outline: egui::Color32::from_rgb(11, 12, 14),
            },
        }
    }
}

use anyhow::Result;
use eframe::egui;
use glam::{Mat3, Vec3};
use crate::video::{is_camera_source, RgbImage, VideoInputSource};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use crate::export::bvh::export_to_bvh;
use crate::export::canonical::CanonicalClip;
use crate::export::fbx::{export_to_fbx_with_options, FbxExportOptions, RestPose};
use crate::inference::hmr::fetch_hmr_weights_in;
use crate::inference::mediapipe::FaceMeshTracker;
use crate::inference::models::{ensure_model, ExecutionBackend, ModelId};
use crate::inference::{
    resolve_bundled_path, InferenceBackendKind, InferenceOptions, MotionInferenceSession,
};
use crate::network::{BlenderStreamServer, BLENDER_STREAM_PORT};
use crate::skeleton::{MixamoRig, PoseFrame};
use crate::solver::{apply_face_bones_from_blendshapes, LiveFootLock, PoseTemporalFilter};
use mannequin::MannequinMesh;
use timeline::{draw_timeline, ClipTarget, TimelineState};
use viewport3d::{draw_3d_viewport, ViewportCamera};

#[derive(Default)]
struct UiSharedState {
    latest_rgb: Option<RgbImage>,
    latest_face_rgb: Option<RgbImage>,
    clear_face_tex: bool,
    ui_ctx: Option<egui::Context>,
    latest_poses: Vec<(u64, PoseFrame)>,
    recorded: Vec<PoseFrame>,
    export_fps: f64,
    recorded_backend: String,
    live_playhead_sec: Option<f64>,
    status: String,
    fps_actual: f32,
    running: bool,
    paused: bool,
    fetching_models: bool,
    logs: Vec<String>,
    last_error: Option<crate::logging::ErrorReport>,
}

#[derive(Clone)]
struct ExplorerEntry {
    name: String,
    path: PathBuf,
    is_dir: bool,
}

struct FileExplorer {
    root: PathBuf,
    root_input: String,
    filter_query: String,
    media_only: bool,
    path_error: Option<String>,
    expanded: HashSet<PathBuf>,
    cache: BTreeMap<PathBuf, Vec<ExplorerEntry>>,
}

impl Default for FileExplorer {
    fn default() -> Self {
        let root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let root_input = root.to_string_lossy().to_string();
        Self {
            root,
            root_input,
            filter_query: String::new(),
            media_only: false,
            path_error: None,
            expanded: HashSet::new(),
            cache: BTreeMap::new(),
        }
    }
}

impl FileExplorer {
    fn set_root(&mut self, dir: PathBuf) {
        self.root_input = dir.to_string_lossy().to_string();
        self.root = dir;
        self.path_error = None;
        self.expanded.clear();
        self.cache.clear();
    }

    fn navigate_input(&mut self) {
        let trimmed = self.root_input.trim();
        let candidate = PathBuf::from(trimmed);
        if candidate.is_dir() {
            if candidate != self.root {
                self.set_root(candidate);
            } else {
                self.path_error = None;
            }
        } else {
            self.path_error = Some(format!("Folder not found: {trimmed}"));
        }
    }

    fn refresh(&mut self) {
        self.cache.clear();
    }

    fn visible_entries_for(&mut self, dir: &Path) -> Vec<ExplorerEntry> {
        let q = self.filter_query.trim().to_ascii_lowercase();
        let media_only = self.media_only;
        self.entries_for(dir)
            .into_iter()
            .filter(|e| {
                if e.is_dir {
                    q.is_empty() || e.name.to_ascii_lowercase().contains(&q)
                } else {
                    (!media_only || is_media_file(&e.name))
                        && (q.is_empty() || e.name.to_ascii_lowercase().contains(&q))
                }
            })
            .collect()
    }

    fn read_sorted_entries(dir: &Path) -> Vec<ExplorerEntry> {
        let mut entries: Vec<ExplorerEntry> = std::fs::read_dir(dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                let is_dir = e.file_type().ok()?.is_dir();
                if is_dir && matches!(name.as_str(), ".git" | "target" | "node_modules" | "__pycache__" | "venv-base") {
                    return None;
                }
                Some(ExplorerEntry {
                    name,
                    path: e.path(),
                    is_dir,
                })
            })
            .collect();
        entries.sort_by(|a, b| {
            b.is_dir
                .cmp(&a.is_dir)
                .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
        });
        entries
    }

    fn entries_for(&mut self, dir: &Path) -> Vec<ExplorerEntry> {
        self.cache
            .entry(dir.to_path_buf())
            .or_insert_with(|| Self::read_sorted_entries(dir))
            .clone()
    }
}

fn is_media_file(name: &str) -> bool {
    let low = name.to_ascii_lowercase();
    [".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".wmv", ".png", ".jpg", ".jpeg", ".webp", ".ppm"]
        .iter()
        .any(|ext| low.ends_with(ext))
}

fn short_source_label(path: &str) -> &str {
    if path.is_empty() {
        return "none";
    }
    Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(path)
}

pub struct KinaraApp {
    input_source: String,
    face_input_source: String,
    explorer: FileExplorer,
    backend: String,
    pear_ready: bool,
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
    stop_state: Arc<AtomicU8>,
    pause_flag: Arc<AtomicBool>,
    worker_handle: Option<std::thread::JoinHandle<()>>,
    last_tl_body: Option<String>,
    last_tl_head: Option<String>,
    video_tex: Option<egui::TextureHandle>,
    face_tex: Option<egui::TextureHandle>,
    viewport_cam: ViewportCamera,
    timeline: TimelineState,
    latest_capture_sec: f64,
    show_controls: bool,
    show_explorer: bool,
    show_timeline: bool,
    show_logs: bool,
    log_level_filter: usize,
    log_export_path: String,
    theme_mode: ThemeMode,
    applied_theme: Option<ThemeMode>,
}

fn resolve_model_dir(path: &str) -> PathBuf {
    if path == "models" {
        resolve_bundled_path(path).unwrap_or_else(|| PathBuf::from(path))
    } else {
        PathBuf::from(path)
    }
}

fn load_bundled_mannequin(rig: &MixamoRig) -> Option<MannequinMesh> {
    let path = resolve_bundled_path("assets/dummy_rigged.fbx")
        .unwrap_or_else(|| PathBuf::from("assets/dummy_rigged.fbx"));
    MannequinMesh::load_from_fbx(&path, rig)
}

impl Default for KinaraApp {
    fn default() -> Self {
        let rig = MixamoRig::default();
        let mannequin = load_bundled_mannequin(&rig);
        let mut logs = vec!["[Kinara] Studio initialized.".to_string()];
        if mannequin.is_none() {
            logs.push("[Kinara] Warning: assets/dummy_rigged.fbx not found or unreadable; using capsule fallback.".to_string());
        }
        let pear_ready = crate::inference::hmr::is_pear_configured();
        Self {
            input_source: "synthetic:90:640x480".to_string(),
            face_input_source: String::new(),
            backend: "rtmpose".to_string(),
            pear_ready,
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
            fetch_preset: "rtmpose".to_string(),
            rig,
            mannequin,
            shared: Arc::new(Mutex::new(UiSharedState {
                status: "Ready - Drop videos on timeline or press Start".to_string(),
                logs,
                ..Default::default()
            })),
            stop_state: Arc::new(AtomicU8::new(0)),
            pause_flag: Arc::new(AtomicBool::new(false)),
            worker_handle: None,
            last_tl_body: None,
            last_tl_head: None,
            video_tex: None,
            face_tex: None,
            viewport_cam: ViewportCamera::default(),
            timeline: TimelineState::default(),
            explorer: FileExplorer::default(),
            latest_capture_sec: 0.0,
            show_controls: true,
            show_explorer: true,
            show_timeline: true,
            show_logs: false,
            log_level_filter: 0,
            log_export_path: "logs/kinara_export.log".to_string(),
            theme_mode: ThemeMode::Light,
            applied_theme: None,
        }
    }
}

fn sanitized_fps(fps: f64) -> f64 {
    if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        30.0
    }
}

impl KinaraApp {
    fn palette(&self) -> StudioPalette {
        StudioPalette::for_mode(self.theme_mode)
    }

    fn apply_studio_theme(&mut self, ctx: &egui::Context) {
        if self.applied_theme == Some(self.theme_mode) {
            return;
        }
        self.applied_theme = Some(self.theme_mode);
        let pal = self.palette();
        let mut style = (*ctx.style()).clone();
        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.visuals = match self.theme_mode {
            ThemeMode::Light => egui::Visuals::light(),
            ThemeMode::Dark => egui::Visuals::dark(),
        };
        style.visuals.panel_fill = pal.canvas;
        style.visuals.window_fill = pal.surface;
        style.visuals.extreme_bg_color = pal.surface;
        style.visuals.faint_bg_color = pal.surface_subtle;
        style.visuals.window_corner_radius = egui::CornerRadius::same(8);
        style.visuals.menu_corner_radius = egui::CornerRadius::same(6);
        style.visuals.window_stroke = egui::Stroke::new(1.0_f32, pal.border);
        style.visuals.window_shadow = egui::epaint::Shadow {
            offset: [0, 2],
            blur: 8,
            spread: 0,
            color: egui::Color32::from_black_alpha(12),
        };
        style.visuals.slider_trailing_fill = true;
        style.visuals.hyperlink_color = pal.blue_fg;

        let ctrl_r = egui::CornerRadius::same(5);

        style.visuals.widgets.noninteractive.bg_fill = pal.surface_subtle;
        style.visuals.widgets.noninteractive.weak_bg_fill = pal.surface_subtle;
        style.visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, pal.border);
        style.visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0_f32, pal.ink);
        style.visuals.widgets.noninteractive.corner_radius = ctrl_r;

        style.visuals.widgets.inactive.bg_fill = pal.surface;
        style.visuals.widgets.inactive.weak_bg_fill = pal.surface;
        style.visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, pal.control_border);
        style.visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, pal.ink);
        style.visuals.widgets.inactive.corner_radius = ctrl_r;

        style.visuals.widgets.hovered.bg_fill = pal.hover;
        style.visuals.widgets.hovered.weak_bg_fill = pal.hover;
        style.visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, pal.ink);
        style.visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.2_f32, pal.ink);
        style.visuals.widgets.hovered.corner_radius = ctrl_r;

        style.visuals.widgets.active.bg_fill = pal.cta_bg;
        style.visuals.widgets.active.weak_bg_fill = pal.cta_bg;
        style.visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0_f32, pal.cta_bg);
        style.visuals.widgets.active.fg_stroke = egui::Stroke::new(1.2_f32, pal.cta_fg);
        style.visuals.widgets.active.corner_radius = ctrl_r;

        style.visuals.widgets.open.bg_fill = pal.hover;
        style.visuals.widgets.open.weak_bg_fill = pal.hover;
        style.visuals.widgets.open.bg_stroke = egui::Stroke::new(1.0_f32, pal.ink);
        style.visuals.widgets.open.fg_stroke = egui::Stroke::new(1.0_f32, pal.ink);
        style.visuals.widgets.open.corner_radius = ctrl_r;

        style.visuals.selection.bg_fill = pal.blue_bg;
        style.visuals.selection.stroke = egui::Stroke::new(1.0_f32, pal.ink);
        ctx.set_style(style);
    }

    fn kill_all(&mut self) {
        self.stop_state.store(2, Ordering::SeqCst);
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
        st.logs
            .push("[Kinara] Killed all active capture & stream tasks.".to_string());
    }

    fn start_worker(&mut self) {
        if let Some(prev) = self.worker_handle.take() {
            self.stop_state.store(1, Ordering::SeqCst);
            let _ = prev.join();
        }
        self.stop_state.store(0, Ordering::SeqCst);
        self.pause_flag.store(false, Ordering::SeqCst);
        let shared = Arc::clone(&self.shared);
        let stop = Arc::clone(&self.stop_state);
        let pause = Arc::clone(&self.pause_flag);
        let input_src = self.input_source.clone();
        let face_src = self.face_input_source.trim().to_string();
        let backend_str = self.backend.clone();
        let mp_pose = self.mp_pose.clone();
        let mp_hand = self.mp_hand;
        let mp_face = self.mp_face;
        let hmr_model = self.hmr_model.clone();
        let device = self.device.clone();
        let model_dir = resolve_model_dir(&self.model_dir);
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
            s.paused = false;
            s.last_error = None;
            s.status = "Initializing capture & models...".to_string();
        }
        crate::logging::info(
            "capture",
            &format!("Start backend='{backend_str}' device='{device}' source='{input_src}'"),
        );

        self.worker_handle = Some(std::thread::spawn(move || {
            let mut has_recorded = false;
            let res = (|| -> Result<()> {
                let mut video = VideoInputSource::open(&input_src, Some(fps))?;
                let motion_fps = video.source_fps.unwrap_or(fps);
                let mut face_video = if face_src.is_empty() {
                    None
                } else {
                    Some(VideoInputSource::open(&face_src, Some(motion_fps))?)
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
                    Some(BlenderStreamServer::bind(
                        stream_port,
                        &rig,
                        "Kinara Actor",
                        motion_fps,
                    )?)
                } else {
                    None
                };

                let mut filters: HashMap<u64, PoseTemporalFilter> = HashMap::new();
                let mut foot_locks: HashMap<u64, LiveFootLock> = HashMap::new();
                let mut frame_idx = 0usize;
                let mut last_face = None;
                let mut recorded_actor = None;

                while stop.load(Ordering::SeqCst) == 0 {
                    while pause.load(Ordering::SeqCst) && stop.load(Ordering::SeqCst) == 0 {
                        std::thread::sleep(std::time::Duration::from_millis(30));
                    }
                    if stop.load(Ordering::SeqCst) != 0 {
                        break;
                    }
                    let t0 = std::time::Instant::now();
                    let Some(rgb) = video.read_frame()? else {
                        break;
                    };
                    let ts = frame_idx as f64 / motion_fps;
                    let mut people = if let Some(ref mut sess) = session {
                        sess.infer_people(&rgb, &rig, frame_idx, ts, body_ik, hand_ik, max_people)?
                    } else {
                        let mut f = PoseFrame::neutral(
                            &rig,
                            frame_idx,
                            ts,
                            Vec3::new(0.0, rig.rest[0].y, 0.0),
                        );
                        let ph = (ts as f32 * 2.5).sin();
                        f.local_rotations[16] = Mat3::from_rotation_z(-0.35 + 0.25 * ph);
                        f.local_rotations[17] = Mat3::from_rotation_z(0.35 - 0.25 * ph);
                        f.update_fk(&rig);
                        vec![(1, f)]
                    };

                    if recorded_actor.is_none() {
                        recorded_actor = people.first().map(|(id, _)| *id);
                    }
                    let mut latest_face_rgb = None;
                    if let Some(ref mut fv) = face_video {
                        let face_fps = fv
                            .source_fps
                            .filter(|f| f.is_finite() && *f > 0.0)
                            .unwrap_or(motion_fps);
                        let face_dt = 1.0 / face_fps;
                        let frame_due = fv.current_index as f64 * face_dt <= ts + 0.5 * face_dt;
                        if frame_due {
                            let face_rgb = fv.read_frame_until(ts, face_fps)?;
                            if let (Some(ft), Some(rgb)) = (&mut face_tracker, &face_rgb) {
                                if let Some(sample) = ft.detect(rgb, None)? {
                                    last_face = Some((ts, sample));
                                }
                            }
                            latest_face_rgb = face_rgb;
                        }
                        if let Some((_, (lms, shapes))) =
                            last_face.as_ref().filter(|(t, _)| ts - t <= 0.2)
                        {
                            if let Some((_, primary)) = people
                                .iter_mut()
                                .find(|(id, _)| Some(*id) == recorded_actor)
                            {
                                // A separate, uncalibrated camera drives expressions only.
                                apply_face_bones_from_blendshapes(shapes, &rig, primary);
                                primary.face_landmarks = Some(lms.clone());
                                primary.face_blendshapes = Some(shapes.clone());
                            }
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

                    let preview_fps = fps.min(motion_fps);
                    if !is_camera_source(&input_src) {
                        let target_dt = std::time::Duration::from_secs_f64(1.0 / preview_fps);
                        if let Some(rem) = target_dt.checked_sub(t0.elapsed()) {
                            std::thread::sleep(rem);
                        }
                    }

                    let dt = t0.elapsed().as_secs_f32().max(1e-4);
                    if stop.load(Ordering::SeqCst) != 0 {
                        break;
                    }
                    let ui_ctx = {
                        let mut st = shared.lock().unwrap();
                        if let Some((_, primary)) =
                            people.iter().find(|(id, _)| Some(*id) == recorded_actor)
                        {
                            if !has_recorded {
                                // Preserve the previous take if opening a backend or obtaining
                                // the first pose fails (e.g. a missing HMR environment).
                                st.recorded.clear();
                                st.export_fps = motion_fps;
                                st.recorded_backend = if is_synthetic {
                                    "synthetic".to_owned()
                                } else {
                                    backend_str.clone()
                                };
                                st.latest_face_rgb = None;
                                st.clear_face_tex = face_video.is_none();
                                has_recorded = true;
                            }
                            st.recorded.push(primary.clone());
                        }
                        st.latest_rgb = Some(rgb);
                        if latest_face_rgb.is_some() {
                            st.latest_face_rgb = latest_face_rgb;
                            st.clear_face_tex = false;
                        }
                        st.latest_poses = people;
                        st.live_playhead_sec = Some(ts);
                        st.fps_actual = 1.0 / dt;
                        st.status = format!(
                            "Live - frame {} - {} actor(s) - {:.1} fps",
                            frame_idx + 1,
                            st.latest_poses.len(),
                            st.fps_actual
                        );
                        st.ui_ctx.clone()
                    };
                    if let Some(ctx) = ui_ctx {
                        ctx.request_repaint();
                    }
                    frame_idx += 1;
                }

                if hold_stream {
                    if let Some(ref mut srv) = server {
                        while stop.load(Ordering::SeqCst) == 0 && srv.client_count() > 0 {
                            srv.accept_new_connections();
                            srv.poll_client_commands();
                            std::thread::sleep(std::time::Duration::from_millis(20));
                        }
                    }
                }
                Ok(())
            })();

            let ui_ctx = {
                let mut st = shared.lock().unwrap();
                st.running = false;
                st.paused = false;
                if stop.load(Ordering::SeqCst) != 2 {
                    st.status = match res {
                        Ok(()) if has_recorded => {
                            let n = st.recorded.len();
                            crate::logging::info("capture", &format!("Finished ({n} frames recorded)"));
                            format!("Finished - {n} frame(s) (buffered)")
                        }
                        Ok(()) => {
                            crate::logging::info("capture", "Finished with no new poses recorded");
                            "No new poses recorded; previous take kept".to_owned()
                        }
                        Err(e) => {
                            let report = crate::logging::report_error("capture", &e);
                            let msg = format!("Error: {}", report.summary);
                            st.logs.push(format!("[Capture] {msg}"));
                            if let Some(hint) = report.hint {
                                st.logs.push(format!("[Hint] {hint}"));
                            }
                            st.last_error = Some(report);
                            msg
                        }
                    };
                }
                st.ui_ctx.clone()
            };
            if let Some(ctx) = ui_ctx {
                ctx.request_repaint();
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
        let (frames, export_fps, backend) = {
            let st = self.shared.lock().unwrap();
            if st.recorded.is_empty() {
                return "No frames recorded yet.".to_string();
            }
            let ef = if st.export_fps.is_finite() && st.export_fps > 0.0 {
                st.export_fps
            } else {
                sanitized_fps(self.fps)
            };
            (st.recorded.clone(), ef, st.recorded_backend.clone())
        };
        let path = PathBuf::from(&self.export_path);
        if std::fs::symlink_metadata(&path).is_ok() {
            let err = anyhow::anyhow!(
                "Output file already exists: {}. Choose a new path.",
                path.display()
            );
            let report = crate::logging::report_error("export", &err);
            let msg = format!("Export error: {}", report.summary);
            self.shared.lock().unwrap().last_error = Some(report);
            return msg;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let res = match ext.as_str() {
            "fbx" => export_to_fbx_with_options(
                &path,
                &self.rig,
                &frames,
                export_fps,
                self.fbx_options(),
            ),
            "bvh" => export_to_bvh(&path, &self.rig, &frames, export_fps),
            "json" => CanonicalClip::from_frames(&self.rig, &frames, export_fps, &backend)
                .save_json(&path),
            _ => Err(anyhow::anyhow!(
                "Unsupported extension '.{ext}' (use .fbx, .bvh, or .json)"
            )),
        };
        match res {
            Ok(()) => {
                let msg = format!("Exported {} frames -> {}", frames.len(), path.display());
                crate::logging::info("export", &msg);
                msg
            }
            Err(e) => {
                let report = crate::logging::report_error("export", &e);
                let msg = format!("Export error: {}", report.summary);
                self.shared.lock().unwrap().last_error = Some(report);
                msg
            }
        }
    }

    fn fetch_models_bg(&self, preset: String) {
        let model_dir = resolve_model_dir(&self.model_dir);
        let mp_pose = self.mp_pose.clone();
        let hmr_model = self.hmr_model.clone();
        let shared = Arc::clone(&self.shared);
        {
            let mut st = shared.lock().unwrap();
            if st.fetching_models {
                return;
            }
            st.fetching_models = true;
            st.logs.push(format!(
                "[Models] Fetching preset '{preset}' into {}...",
                model_dir.display()
            ));
        }
        crate::logging::info(
            "models",
            &format!("Fetching preset '{preset}' into {}", model_dir.display()),
        );
        std::thread::spawn(move || {
            let res = (|| -> Result<usize> {
                let mut count = 0usize;
                let p = preset.trim().to_ascii_lowercase();
                if p == "rtmpose" || p == "all" {
                    for id in [
                        ModelId::YoloxTinyHumanArt,
                        ModelId::YoloxCoco,
                        ModelId::RtmposeWholebody,
                        ModelId::RtmposeBody,
                        ModelId::RtmposeHand,
                    ] {
                        ensure_model(&model_dir, id)?;
                        count += 1;
                    }
                }
                if p == "mediapipe" || p == "all" {
                    let pose_id = match mp_pose.as_str() {
                        "lite" => ModelId::MpPoseLite,
                        "heavy" => ModelId::MpPoseHeavy,
                        _ => ModelId::MpPoseFull,
                    };
                    for id in [
                        ModelId::MpPersonDet,
                        pose_id,
                        ModelId::MpPalmDet,
                        ModelId::MpHand,
                        ModelId::MpFaceDet,
                        ModelId::MpFaceMesh,
                    ] {
                        ensure_model(&model_dir, id)?;
                        count += 1;
                    }
                }
                if p == "hmr" || (p == "all" && crate::inference::hmr::is_pear_configured()) {
                    fetch_hmr_weights_in(&hmr_model, &model_dir)?;
                    count += 1;
                } else if p == "all" {
                    crate::logging::info(
                        "models",
                        "Skipped optional HMR/PEAR weights (PEAR engine not configured); select preset `hmr` to force download.",
                    );
                }
                Ok(count)
            })();
            let ui_ctx = {
                let mut st = shared.lock().unwrap();
                st.fetching_models = false;
                match res {
                    Ok(n) => {
                        crate::logging::info("models", &format!("Ready ({n} model(s) verified)"));
                        st.logs.push(format!("[Models] Ready ({n} model(s) verified)."));
                    }
                    Err(e) => {
                        let report = crate::logging::report_error("models", &e);
                        st.logs.push(format!("[Models] Error: {}", report.summary));
                        st.status = format!("Error: {}", report.summary);
                        st.last_error = Some(report);
                    }
                }
                st.ui_ctx.clone()
            };
            if let Some(ctx) = ui_ctx {
                ctx.request_repaint();
            }
        });
    }
}

fn update_texture(
    ctx: &egui::Context,
    slot: &mut Option<egui::TextureHandle>,
    name: &str,
    rgb: Option<RgbImage>,
) {
    // Only overwrite when a new frame arrived; `latest_rgb.take()` yields `None` on
    // intermediate UI repaints, so clearing here would make the feed flicker on and off.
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

impl KinaraApp {
    fn collected_logs(&self) -> Vec<String> {
        let mut out = crate::logging::recent_logs();
        let ui_logs = self.shared.lock().unwrap().logs.clone();
        out.extend(ui_logs);
        out
    }

    fn export_logs_to_disk(&self) {
        let path = PathBuf::from(self.log_export_path.trim());
        let target = if path.as_os_str().is_empty() {
            PathBuf::from("logs/kinara.log")
        } else {
            path
        };
        if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = std::fs::create_dir_all(parent);
        }
        let content = self.collected_logs().join("\n");
        let mut st = self.shared.lock().unwrap();
        match std::fs::write(&target, content) {
            Ok(()) => st.logs.push(format!("[Logs] Exported to {target:?}")),
            Err(e) => st.logs.push(format!("[Logs] Export failed: {e}")),
        }
    }

    fn open_logs_folder(&self) {
        let target = PathBuf::from(self.log_export_path.trim());
        let dir = target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("logs"));
        let _ = std::fs::create_dir_all(dir);
        #[cfg(target_os = "windows")]
        let _ = std::process::Command::new("explorer").arg(dir).spawn();
        #[cfg(target_os = "macos")]
        let _ = std::process::Command::new("open").arg(dir).spawn();
        #[cfg(all(unix, not(target_os = "macos")))]
        let _ = std::process::Command::new("xdg-open").arg(dir).spawn();
    }

    fn draw_logs_window(&mut self, ctx: &egui::Context) {
        if self.show_logs && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.show_logs = false;
            return;
        }
        let mut open = self.show_logs;
        egui::Window::new("Kinara Logs")
            .open(&mut open)
            .default_size([680.0, 360.0])
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Level:");
                    for (idx, label) in ["All", "Info", "Warn", "Error"].iter().enumerate() {
                        ui.selectable_value(&mut self.log_level_filter, idx, *label);
                    }
                    ui.separator();
                    if ui.button("Copy All").clicked() {
                        ctx.copy_text(self.collected_logs().join("\n"));
                    }
                    if ui.button("Clear").clicked() {
                        self.shared.lock().unwrap().logs.clear();
                        crate::logging::clear();
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Export path:");
                    ui.text_edit_singleline(&mut self.log_export_path);
                    if ui.button("Export").clicked() {
                        self.export_logs_to_disk();
                    }
                    if ui.button("Open Folder").clicked() {
                        self.open_logs_folder();
                    }
                });
                ui.separator();
                let filter = self.log_level_filter;
                let logs = self.collected_logs();
                egui::ScrollArea::vertical()
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for line in &logs {
                            let show = match filter {
                                1 => line.contains("[INFO]") || !line.contains('['),
                                2 => line.contains("[WARN]"),
                                3 => line.contains("[ERROR]") || line.contains("Error"),
                                _ => true,
                            };
                            if show {
                                ui.monospace(egui::RichText::new(line).size(11.5));
                            }
                        }
                    });
            });
        self.show_logs = open;
    }

    fn draw_error_window(&mut self, ctx: &egui::Context) {
        let Some(report) = self.shared.lock().unwrap().last_error.clone() else {
            return;
        };
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.shared.lock().unwrap().last_error = None;
            return;
        }
        let pal = self.palette();
        let mut open = true;
        let mut dismiss = false;
        egui::Window::new("Error Details")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(480.0)
            .show(ctx, |ui| {
                ui.colored_label(
                    pal.red_fg,
                    egui::RichText::new(&report.summary).strong(),
                );
                if report.details != report.summary {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new(&report.details).small());
                }
                if let Some(hint) = report.hint {
                    ui.add_space(6.0);
                    ui.group(|ui| {
                        ui.label(egui::RichText::new("Why this might have happened").strong());
                        ui.label(hint);
                    });
                }
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("Open Logs").clicked() {
                        self.show_logs = true;
                    }
                    if ui.button("Copy").clicked() {
                        let mut text = report.details.clone();
                        if let Some(h) = report.hint {
                            text.push_str("\nHint: ");
                            text.push_str(h);
                        }
                        ctx.copy_text(text);
                    }
                    if ui.button("Dismiss").clicked() {
                        dismiss = true;
                    }
                });
            });
        if !open || dismiss {
            self.shared.lock().unwrap().last_error = None;
        }
    }

    fn assign_source(&mut self, target: ClipTarget, path_str: String) {
        match target {
            ClipTarget::Body => {
                self.input_source = path_str.clone();
                self.timeline.add_video_with_target(path_str.clone(), Some(ClipTarget::Body));
                self.last_tl_body = Some(path_str);
            }
            ClipTarget::Head => {
                self.face_input_source = path_str.clone();
                self.timeline.add_video_with_target(path_str.clone(), Some(ClipTarget::Head));
                self.last_tl_head = Some(path_str);
            }
            ClipTarget::Unassigned => {
                self.timeline.add_video_file(path_str);
            }
        }
    }

    fn paint_explorer_chevron(painter: &egui::Painter, center: egui::Pos2, expanded: bool, color: egui::Color32) {
        let stroke = egui::Stroke::new(1.3_f32, color);
        let pts = if expanded {
            [
                center + egui::vec2(-3.0, -1.5),
                center + egui::vec2(0.0, 2.0),
                center + egui::vec2(3.0, -1.5),
            ]
        } else {
            [
                center + egui::vec2(-1.5, -3.0),
                center + egui::vec2(2.0, 0.0),
                center + egui::vec2(-1.5, 3.0),
            ]
        };
        painter.line_segment([pts[0], pts[1]], stroke);
        painter.line_segment([pts[1], pts[2]], stroke);
    }

    fn paint_explorer_folder_icon(painter: &egui::Painter, center: egui::Pos2, expanded: bool, stroke_color: egui::Color32) {
        let base = egui::Rect::from_center_size(center + egui::vec2(0.0, 1.0), egui::vec2(11.0, 8.0));
        let tab = egui::Rect::from_min_size(base.left_top() - egui::vec2(0.0, 2.0), egui::vec2(5.0, 2.5));
        let fill = if expanded {
            egui::Color32::from_rgba_unmultiplied(stroke_color.r(), stroke_color.g(), stroke_color.b(), 42)
        } else {
            egui::Color32::TRANSPARENT
        };
        painter.rect(tab, 1.0, fill, egui::Stroke::new(1.0_f32, stroke_color), egui::StrokeKind::Inside);
        painter.rect(base, 1.5, fill, egui::Stroke::new(1.1_f32, stroke_color), egui::StrokeKind::Inside);
    }

    fn paint_explorer_file_icon(painter: &egui::Painter, center: egui::Pos2, color: egui::Color32) {
        let doc = egui::Rect::from_center_size(center, egui::vec2(9.0, 11.0));
        let stroke = egui::Stroke::new(1.0_f32, color);
        painter.rect_stroke(doc, 1.5, stroke, egui::StrokeKind::Inside);
        painter.line_segment(
            [doc.left_top() + egui::vec2(2.0, 4.0), doc.right_top() + egui::vec2(-2.0, 4.0)],
            stroke,
        );
        painter.line_segment(
            [doc.left_top() + egui::vec2(2.0, 7.0), doc.right_top() + egui::vec2(-3.0, 7.0)],
            stroke,
        );
    }

    fn paint_explorer_guides(painter: &egui::Painter, rect: egui::Rect, depth: usize, guide_color: egui::Color32) {
        for level in 0..depth {
            let gx = rect.left() + 8.0 + level as f32 * 14.0;
            painter.line_segment(
                [egui::pos2(gx, rect.top()), egui::pos2(gx, rect.bottom())],
                egui::Stroke::new(1.0_f32, guide_color),
            );
        }
    }

    fn draw_explorer_tree(
        &mut self,
        ui: &mut egui::Ui,
        dir: &Path,
        depth: usize,
        running: bool,
        pal: &StudioPalette,
    ) {
        if depth > 6 {
            return;
        }
        let entries = if depth == 0 {
            self.explorer.visible_entries_for(dir)
        } else {
            self.explorer.entries_for(dir)
        };
        if depth == 0 && entries.is_empty() {
            let empty_msg = if !self.explorer.filter_query.trim().is_empty() || self.explorer.media_only {
                "No matching files in this folder"
            } else {
                "Folder is empty or unreadable"
            };
            ui.add_space(14.0);
            ui.centered_and_justified(|ui| {
                ui.label(egui::RichText::new(empty_msg).size(11.5).color(pal.ink_muted));
            });
            return;
        }
        let mut clicked_dir: Option<PathBuf> = None;
        let mut assign_req: Option<(ClipTarget, String)> = None;
        let body_active = PathBuf::from(self.input_source.trim());
        let face_active = PathBuf::from(self.face_input_source.trim());

        for entry in entries {
            let row_w = ui.available_width().max(120.0);
            let row_h = 24.0_f32;
            let indent = depth as f32 * 14.0;

            if entry.is_dir {
                let open = self.explorer.expanded.contains(&entry.path);
                let (rect, resp) = ui.allocate_exact_size(egui::vec2(row_w, row_h), egui::Sense::click());
                if resp.hovered() {
                    ui.painter().rect_filled(rect, 4.0, pal.hover);
                }
                let painter = ui.painter();
                Self::paint_explorer_guides(painter, rect, depth, pal.border);
                let chev_c = if resp.hovered() { pal.ink } else { pal.ink_muted };
                Self::paint_explorer_chevron(painter, egui::pos2(rect.left() + 9.0 + indent, rect.center().y), open, chev_c);
                let folder_c = if open || resp.hovered() { pal.ink } else { pal.ink_muted };
                Self::paint_explorer_folder_icon(painter, egui::pos2(rect.left() + 24.0 + indent, rect.center().y), open, folder_c);

                let text_rect = egui::Rect::from_min_max(
                    egui::pos2(rect.left() + 34.0 + indent, rect.top()),
                    rect.right_bottom() - egui::vec2(6.0, 0.0),
                );
                let galley = painter.layout_no_wrap(
                    entry.name.clone(),
                    egui::FontId::proportional(12.5),
                    if resp.hovered() { pal.ink } else { pal.ink_muted },
                );
                painter.with_clip_rect(text_rect).galley(
                    egui::pos2(text_rect.left(), rect.center().y - galley.size().y * 0.5),
                    galley,
                    pal.ink,
                );
                if resp.clicked() {
                    clicked_dir = Some(entry.path.clone());
                }
                if open {
                    self.draw_explorer_tree(ui, &entry.path, depth + 1, running, pal);
                }
            } else {
                let is_media = is_media_file(&entry.name);
                let is_body = entry.path == body_active;
                let is_face = !self.face_input_source.is_empty() && entry.path == face_active;
                let tag: Option<(&str, egui::Color32, egui::Color32)> = if is_body {
                    Some(("BODY", pal.blue_bg, pal.blue_fg))
                } else if is_face {
                    Some(("FACE", pal.amber_bg, pal.amber_fg))
                } else if is_media {
                    let ext = entry.path.extension().and_then(|e| e.to_str()).unwrap_or("");
                    match ext.to_ascii_lowercase().as_str() {
                        "mp4" | "mov" | "mkv" | "avi" | "webm" | "m4v" | "wmv" => {
                            Some(("VID", pal.blue_bg, pal.blue_fg))
                        }
                        _ => Some(("IMG", pal.green_bg, pal.green_fg)),
                    }
                } else {
                    None
                };

                let dnd = ui.dnd_drag_source(
                    egui::Id::new(("kinara_exp_file", &entry.path)),
                    entry.path.clone(),
                    |ui| {
                        let (rect, resp) = ui.allocate_exact_size(egui::vec2(row_w, row_h), egui::Sense::click());
                        let hovered = resp.hovered();
                        if is_body || is_face {
                            ui.painter().rect_filled(rect, 4.0, pal.active_row);
                        } else if hovered {
                            ui.painter().rect_filled(rect, 4.0, pal.hover);
                        }

                        let painter = ui.painter();
                        Self::paint_explorer_guides(painter, rect, depth, pal.border);

                        let icon_c = if is_media || is_body || is_face { pal.ink } else { pal.ink_muted };
                        Self::paint_explorer_file_icon(painter, egui::pos2(rect.left() + 22.0 + indent, rect.center().y), icon_c);

                        let badge_reserve = if tag.is_some() { 44.0 } else { 6.0 };
                        let text_rect = egui::Rect::from_min_max(
                            egui::pos2(rect.left() + 33.0 + indent, rect.top()),
                            egui::pos2((rect.right() - badge_reserve).max(rect.left() + 44.0 + indent), rect.bottom()),
                        );
                        let name_c = if is_media || is_body || is_face || hovered {
                            pal.ink
                        } else {
                            pal.ink_muted
                        };
                        let galley = painter.layout_no_wrap(entry.name.clone(), egui::FontId::proportional(12.5), name_c);
                        painter.with_clip_rect(text_rect).galley(
                            egui::pos2(text_rect.left(), rect.center().y - galley.size().y * 0.5),
                            galley,
                            pal.ink,
                        );

                        if let Some((label, bg, fg)) = tag {
                            let badge = egui::Rect::from_min_size(
                                egui::pos2(rect.right() - 40.0, rect.center().y - 8.0),
                                egui::vec2(35.0, 16.0),
                            );
                            painter.rect_filled(badge, 4.0, bg);
                            painter.text(
                                badge.center(),
                                egui::Align2::CENTER_CENTER,
                                label,
                                egui::FontId::proportional(9.5),
                                fg,
                            );
                        }
                        resp
                    },
                );
                let resp = dnd.inner.on_hover_text(format!(
                    "{}\nDrag onto Body / Face / Timeline, double-click for Body, or right-click.",
                    entry.path.display()
                ));
                if !running {
                    if resp.double_clicked() {
                        assign_req = Some((ClipTarget::Body, entry.path.to_string_lossy().to_string()));
                    }
                    resp.context_menu(|ui| {
                        if ui.button("Set as Body Source").clicked() {
                            assign_req = Some((ClipTarget::Body, entry.path.to_string_lossy().to_string()));
                            ui.close_menu();
                        }
                        if ui.button("Set as Face Source").clicked() {
                            assign_req = Some((ClipTarget::Head, entry.path.to_string_lossy().to_string()));
                            ui.close_menu();
                        }
                    });
                }
            }
        }

        if let Some(dir_path) = clicked_dir {
            if !self.explorer.expanded.remove(&dir_path) {
                self.explorer.expanded.insert(dir_path);
            }
        }
        if let Some((target, path_str)) = assign_req {
            self.assign_source(target, path_str);
        }
    }

    fn render_ui(&mut self, ctx: &egui::Context) {
        self.apply_studio_theme(ctx);

        let (
            running,
            paused,
            status,
            latest_rgb,
            latest_face_rgb,
            clear_face_tex,
            latest_poses,
            rec_len,
        ) = {
            let mut st = self.shared.lock().unwrap();
            if st.ui_ctx.is_none() {
                st.ui_ctx = Some(ctx.clone());
            }
            if let Some(t) = st.live_playhead_sec.take() {
                self.timeline.playhead_sec = t;
                self.latest_capture_sec = t;
            }
            let t = self.timeline.playhead_sec;
            let scrubbed = if !st.running && t != self.latest_capture_sec {
                let i = st.recorded.partition_point(|p| p.timestamp < t);
                let before = i.checked_sub(1).and_then(|j| st.recorded.get(j));
                let after = st.recorded.get(i);
                match (before, after) {
                    (Some(a), Some(b)) if t - a.timestamp > b.timestamp - t => Some(b),
                    (a, b) => a.or(b),
                }
            } else {
                None
            };
            let poses = scrubbed.map_or_else(|| st.latest_poses.clone(), |p| vec![(1, p.clone())]);
            (
                st.running,
                st.paused,
                st.status.clone(),
                st.latest_rgb.take(),
                st.latest_face_rgb.take(),
                std::mem::take(&mut st.clear_face_tex),
                poses,
                st.recorded.len(),
            )
        };

        update_texture(ctx, &mut self.video_tex, "kinara_cam", latest_rgb);
        if clear_face_tex && latest_face_rgb.is_none() {
            self.face_tex = None;
        }
        update_texture(ctx, &mut self.face_tex, "kinara_face_cam", latest_face_rgb);

        if running {
            let delay_ms = if paused { 100 } else { 33 };
            ctx.request_repaint_after(std::time::Duration::from_millis(delay_ms));
        }

        let pal = self.palette();
        egui::TopBottomPanel::top("kinara_header").show(ctx, |ui| {
            egui::menu::bar(ui, |ui| {
                ui.strong(egui::RichText::new("Kinara").size(15.0).color(pal.ink));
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
                    ui.checkbox(&mut self.show_explorer, "File Explorer");
                    ui.checkbox(&mut self.show_controls, "Capture Inspector");
                    ui.checkbox(&mut self.show_timeline, "Video Timeline");
                    ui.checkbox(&mut self.show_logs, "Logs Window");
                    ui.separator();
                    let mut is_dark = self.theme_mode == ThemeMode::Dark;
                    if ui.checkbox(&mut is_dark, "Dark Studio Theme").changed() {
                        self.theme_mode = if is_dark { ThemeMode::Dark } else { ThemeMode::Light };
                    }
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
                        self.mannequin = load_bundled_mannequin(&self.rig);
                        if let Ok(mut st) = self.shared.lock() {
                            st.logs.push(if self.mannequin.is_some() {
                                "[Kinara] Reloaded assets/dummy_rigged.fbx.".to_string()
                            } else {
                                "[Kinara] Failed to reload assets/dummy_rigged.fbx.".to_string()
                            });
                        }
                        ui.close_menu();
                    }
                });

                ui.menu_button("Logs", |ui| {
                    let label = if self.show_logs {
                        "Hide Logs"
                    } else {
                        "Open Logs"
                    };
                    if ui.button(label).clicked() {
                        self.show_logs = !self.show_logs;
                        ui.close_menu();
                    }
                    if ui.button("Export Logs").clicked() {
                        self.export_logs_to_disk();
                        ui.close_menu();
                    }
                    if ui.button("Open Logs Folder").clicked() {
                        self.open_logs_folder();
                        ui.close_menu();
                    }
                    if ui.button("Clear Logs").clicked() {
                        self.shared.lock().unwrap().logs.clear();
                        crate::logging::clear();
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
                            self.stop_state.store(1, Ordering::SeqCst);
                            ui.close_menu();
                        }
                        if ui.button("Kill Everything").clicked() {
                            self.kill_all();
                            ui.close_menu();
                        }
                    }
                });

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let max_pill_w = (ui.available_width() - 96.0).max(80.0);
                    let (tag_bg, tag_fg) = if status.starts_with("Error") || status.starts_with("Killed") {
                        (pal.red_bg, pal.red_fg)
                    } else if running {
                        (pal.amber_bg, pal.amber_fg)
                    } else if status.starts_with("Finished") {
                        (pal.green_bg, pal.green_fg)
                    } else {
                        (pal.surface_subtle, pal.ink_muted)
                    };
                    egui::Frame::new()
                        .fill(tag_bg)
                        .stroke(egui::Stroke::new(1.0_f32, pal.border))
                        .corner_radius(5.0)
                        .inner_margin(egui::Margin::symmetric(10, 3))
                        .show(ui, |ui| {
                            ui.set_max_width((max_pill_w - 24.0).max(60.0));
                            ui.add(
                                egui::Label::new(egui::RichText::new(&status).size(12.0).color(tag_fg))
                                    .truncate(),
                            )
                            .on_hover_text(&status);
                        });
                    let next_lbl = if self.theme_mode == ThemeMode::Light {
                        "Dark"
                    } else {
                        "Light"
                    };
                    if ui
                        .small_button(next_lbl)
                        .on_hover_text("Switch between Warm Light and Matte Dark themes")
                        .clicked()
                    {
                        self.theme_mode = if self.theme_mode == ThemeMode::Light {
                            ThemeMode::Dark
                        } else {
                            ThemeMode::Light
                        };
                    }
                });
            });
        });

          if self.show_explorer {
            egui::SidePanel::left("kinara_explorer")
                .resizable(true)
                .default_width(255.0)
                .min_width(180.0)
                .max_width(360.0)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Explorer").strong().size(13.5).color(pal.ink));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add_enabled(!running, egui::Button::new(egui::RichText::new("Cam 0").size(11.0)).min_size(egui::vec2(0.0, 22.0)))
                                .on_hover_text("Use live webcam camera:0")
                                .clicked()
                            {
                                self.input_source = "camera:0".to_string();
                            }
                            if ui
                                .add(egui::Button::new(egui::RichText::new("Refresh").size(11.0)).min_size(egui::vec2(0.0, 22.0)))
                                .on_hover_text("Reload current folder")
                                .clicked()
                            {
                                self.explorer.refresh();
                            }
                            if ui
                                .add(egui::Button::new(egui::RichText::new("Up").size(11.0)).min_size(egui::vec2(0.0, 22.0)))
                                .on_hover_text("Open parent folder")
                                .clicked()
                            {
                                if let Some(parent) = self.explorer.root.parent().map(Path::to_path_buf) {
                                    self.explorer.set_root(parent);
                                }
                            }
                        });
                    });
                    ui.add_space(4.0);
                    let path_resp = ui
                        .add(
                            egui::TextEdit::singleline(&mut self.explorer.root_input)
                                .desired_width(f32::INFINITY)
                                .font(egui::FontId::monospace(11.0)),
                        )
                        .on_hover_text("Workspace folder path (press Enter to open)");
                    if path_resp.lost_focus()
                        || (path_resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                    {
                        self.explorer.navigate_input();
                    }
                    if let Some(ref err) = self.explorer.path_error {
                        ui.label(egui::RichText::new(err).size(11.0).color(pal.red_fg));
                    }
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let fw = (ui.available_width() - 62.0).max(80.0);
                        ui.add(
                            egui::TextEdit::singleline(&mut self.explorer.filter_query)
                                .hint_text("Filter files...")
                                .desired_width(fw),
                        );
                        let m_btn = egui::Button::new(
                            egui::RichText::new("Media")
                                .size(11.0)
                                .color(if self.explorer.media_only { pal.cta_fg } else { pal.ink }),
                        )
                        .fill(if self.explorer.media_only { pal.cta_bg } else { pal.surface });
                        if ui
                            .add(m_btn)
                            .on_hover_text("Show video & image files only")
                            .clicked()
                        {
                            self.explorer.media_only = !self.explorer.media_only;
                        }
                    });
                    ui.add_space(6.0);

                    let tree_h = (ui.available_height() - 64.0).max(120.0);
                    egui::Frame::new()
                        .fill(pal.surface)
                        .stroke(egui::Stroke::new(1.0_f32, pal.border))
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::symmetric(5, 5))
                        .show(ui, |ui| {
                            ui.set_min_height(tree_h);
                            egui::ScrollArea::vertical()
                                .id_salt("kinara_explorer_tree")
                                .max_height(tree_h)
                                .show(ui, |ui| {
                                    let root = self.explorer.root.clone();
                                    self.draw_explorer_tree(ui, &root, 0, running, &pal);
                                });
                        });

                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        let chip = |ui: &mut egui::Ui, label: &str, value: &str, bg: egui::Color32, fg: egui::Color32| {
                            egui::Frame::new()
                                .fill(bg)
                                .stroke(egui::Stroke::new(1.0_f32, pal.border))
                                .corner_radius(5.0)
                                .inner_margin(egui::Margin::symmetric(6, 2))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 4.0;
                                        ui.label(egui::RichText::new(label).size(10.0).strong().color(fg));
                                        ui.label(egui::RichText::new(value).size(10.5).color(pal.ink));
                                    });
                                });
                        };
                        chip(ui, "BODY", short_source_label(&self.input_source), pal.blue_bg, pal.blue_fg);
                        if !self.face_input_source.is_empty() {
                            chip(ui, "FACE", short_source_label(&self.face_input_source), pal.amber_bg, pal.amber_fg);
                            if ui
                                .add_enabled(!running, egui::Button::new(egui::RichText::new("x").size(10.5)).corner_radius(5.0))
                                .on_hover_text("Clear Face Closeup source")
                                .clicked()
                            {
                                self.face_input_source.clear();
                            }
                        }
                    });
                });
        }

        if self.show_controls {
            egui::SidePanel::right("kinara_inspector")
                .default_width(255.0)
                .min_width(230.0)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.label(egui::RichText::new("Capture").strong().size(13.5).color(pal.ink));
                        ui.add_space(4.0);
                        ui.add_enabled_ui(!running, |ui| {
                            ui.horizontal(|ui| {
                                ui.label("Backend:");
                                egui::ComboBox::from_id_salt("backend_cb")
                                    .selected_text(&self.backend)
                                    .show_ui(ui, |ui| {
                                        for b in ["rtmpose", "rtmpose-body", "mediapipe"] {
                                            ui.selectable_value(&mut self.backend, b.to_string(), b);
                                        }
                                        if self.pear_ready {
                                            ui.selectable_value(&mut self.backend, "hmr".to_string(), "hmr");
                                        } else {
                                            ui.add_enabled(
                                                false,
                                                egui::Button::new("hmr (requires external PEAR)")
                                                    .selected(self.backend == "hmr"),
                                            )
                                            .on_disabled_hover_text(
                                                "Optional PEAR backend needs external Pixel-Talk/PEAR + SMPL-X assets in KINARA_PEAR_ENGINE_DIR.",
                                            );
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
                                            ui.selectable_value(&mut self.hmr_model, "pear".to_owned(), "PEAR");
                                        });
                                });
                                ui.small("Requires an external PEAR checkout, CUDA PyTorch and model weights.")
                                    .on_hover_text("See docs/verification.md. RTMPose and MediaPipe work without HMR setup.");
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
                            ui.add(egui::Slider::new(&mut self.fps, 1.0..=120.0).text("Preview FPS"))
                                .on_hover_text("Maximum file preview speed and fallback capture rate. Pre-recorded videos use native FPS for motion timestamps & export when known.");
                            ui.add(egui::Slider::new(&mut self.max_people, 1..=16).text("Max Actors"));
                        });
                        if running {
                            ui.label(egui::RichText::new("Stop capture to switch backend or sources.").small().color(pal.ink_muted));
                        }

                        ui.add_space(6.0);
                        let start_btn = egui::Button::new(
                            egui::RichText::new("Start Capture").color(pal.cta_fg).strong(),
                        )
                        .fill(pal.cta_bg)
                        .min_size(egui::vec2(ui.available_width(), 30.0))
                        .corner_radius(5.0);
                        if ui.add_enabled(!running, start_btn).clicked() {
                            self.start_worker();
                        }
                        if running {
                            ui.horizontal(|ui| {
                                let p_lbl = if paused { "Resume" } else { "Pause" };
                                if ui.add(egui::Button::new(p_lbl)).clicked() {
                                    let next = !paused;
                                    self.pause_flag.store(next, Ordering::SeqCst);
                                    let mut st = self.shared.lock().unwrap();
                                    st.paused = next;
                                    if next {
                                        st.status = "Paused".to_string();
                                    }
                                }
                                if ui.add(egui::Button::new("Stop")).clicked() {
                                    self.stop_state.store(1, Ordering::SeqCst);
                                }
                                let kill_btn = egui::Button::new(egui::RichText::new("Kill").color(pal.red_fg))
                                    .fill(pal.red_bg);
                                if ui.add(kill_btn).clicked() {
                                    self.kill_all();
                                }
                            });
                        }

                        ui.add_space(8.0);
                        ui.separator();
                        ui.label(egui::RichText::new("Solver & Stream").strong().size(13.0).color(pal.ink));
                        ui.add_enabled_ui(!running, |ui| {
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
                            ui.horizontal(|ui| {
                                ui.label("Models:");
                                ui.text_edit_singleline(&mut self.model_dir);
                            });
                        });
                        let fetching = self.shared.lock().unwrap().fetching_models;
                        ui.horizontal(|ui| {
                            egui::ComboBox::from_id_salt("fetch_cb")
                                .selected_text(&self.fetch_preset)
                                .show_ui(ui, |ui| {
                                    for p in ["all", "rtmpose", "mediapipe", "hmr"] {
                                        ui.selectable_value(&mut self.fetch_preset, p.to_string(), p);
                                    }
                                });
                            let btn_label = if fetching { "Fetching..." } else { "Fetch Models" };
                            if ui.add_enabled(!fetching, egui::Button::new(btn_label)).clicked() {
                                self.fetch_models_bg(self.fetch_preset.clone());
                            }
                        });

                        ui.add_space(8.0);
                        ui.separator();
                        ui.label(egui::RichText::new(format!("Export ({rec_len} frames)")).strong().size(13.0).color(pal.ink));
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
                        if ui
                            .add(egui::Button::new("Save (.fbx / .bvh / .json)").min_size(egui::vec2(ui.available_width(), 26.0)))
                            .clicked()
                        {
                            let msg = self.export_recorded();
                            self.shared.lock().unwrap().status = msg;
                        }

                        if let Some((_, primary)) = latest_poses.first() {
                            if let Some(ref shapes) = primary.face_blendshapes {
                                ui.add_space(8.0);
                                ui.separator();
                                ui.label(egui::RichText::new("Face Expressions").strong().size(13.0).color(pal.ink));
                                for (name, val) in shapes.iter().filter(|(_, v)| *v > 0.05).take(8) {
                                    ui.add(
                                        egui::ProgressBar::new(*val)
                                            .fill(pal.blue_fg)
                                            .text(format!("{name}: {:.0}%", val * 100.0)),
                                    );
                                }
                            }
                        }
                    });
                });
        }

        if self.show_logs {
            self.draw_logs_window(ctx);
        }
        self.draw_error_window(ctx);

        if self.show_timeline {
            egui::TopBottomPanel::bottom("kinara_timeline")
                .resizable(true)
                .min_height(145.0)
                .show(ctx, |ui| {
                    draw_timeline(ui, &mut self.timeline, &pal);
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
            let sep_w = ui.spacing().item_spacing.x;
            let usable_w = (avail.x - sep_w).max(1.0);
            let half_w = (usable_w * 0.44).clamp(120.0, (usable_w - 120.0).max(120.0));
            let dragging_file = egui::DragAndDrop::has_payload_of_type::<PathBuf>(ctx);
            let mut dropped_body: Option<String> = None;
            let mut dropped_face: Option<String> = None;

            ui.horizontal_top(|ui| {
                ui.allocate_ui_with_layout(
                    egui::vec2(half_w, avail.y),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        ui.set_max_width(half_w);
                        let show_face_zone = self.face_tex.is_some()
                            || !self.face_input_source.is_empty()
                            || dragging_file;
                        let body_h = (if show_face_zone {
                            avail.y * 0.55
                        } else {
                            avail.y - 36.0
                        })
                        .max(80.0);

                        ui.label(egui::RichText::new("Body Camera Feed").strong().color(pal.ink));
                        let (body_inner, body_drop) = ui.dnd_drop_zone::<PathBuf, _>(
                            egui::Frame::new()
                                .corner_radius(8.0)
                                .stroke(if dragging_file {
                                    egui::Stroke::new(1.5_f32, pal.cta_bg)
                                } else {
                                    egui::Stroke::NONE
                                }),
                            |ui| {
                                if let Some(ref tex) = self.video_tex {
                                    let tsize = tex.size_vec2();
                                    let scale = (half_w / tsize.x).min(body_h / tsize.y).min(1.0);
                                    ui.image((tex.id(), tsize * scale));
                                } else {
                                    let box_size = egui::vec2(half_w, body_h);
                                    let (rect, _) =
                                        ui.allocate_exact_size(box_size, egui::Sense::hover());
                                    let painter = ui.painter_at(rect);
                                    painter.rect_filled(rect, 8.0, pal.surface);
                                    painter.rect_stroke(
                                        rect,
                                        8.0,
                                        egui::Stroke::new(
                                            1.0_f32,
                                            if dragging_file { pal.cta_bg } else { pal.border },
                                        ),
                                        egui::StrokeKind::Inside,
                                    );
                                    let msg = if dragging_file {
                                        "Drop here -> Body Video".to_string()
                                    } else {
                                        format!(
                                            "No active feed\nDrop a video from Explorer or press Start Capture ({})",
                                            self.backend
                                        )
                                    };
                                    painter.text(
                                        rect.center(),
                                        egui::Align2::CENTER_CENTER,
                                        msg,
                                        egui::FontId::proportional(12.5),
                                        pal.ink_muted,
                                    );
                                }
                            },
                        );
                        let _ = body_inner;
                        if let Some(p) = body_drop {
                            dropped_body = Some(p.to_string_lossy().to_string());
                        }

                        if show_face_zone {
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.label(egui::RichText::new("Face Closeup Feed").strong().color(pal.ink));
                                if !self.face_input_source.is_empty()
                                    && !running
                                    && ui.small_button("Clear").clicked()
                                {
                                    self.face_input_source.clear();
                                    self.face_tex = None;
                                }
                            });
                            let face_h = (avail.y * 0.30).max(56.0);
                            let (_, face_drop) = ui.dnd_drop_zone::<PathBuf, _>(
                                egui::Frame::new()
                                    .corner_radius(8.0)
                                    .stroke(if dragging_file {
                                        egui::Stroke::new(1.5_f32, pal.cta_bg)
                                    } else {
                                        egui::Stroke::NONE
                                    }),
                                |ui| {
                                    if let Some(ref ftex) = self.face_tex {
                                        let tsize = ftex.size_vec2();
                                        let scale = (half_w / tsize.x)
                                            .min(face_h / tsize.y)
                                            .min(1.0);
                                        ui.image((ftex.id(), tsize * scale));
                                    } else {
                                        let (rect, _) = ui.allocate_exact_size(
                                            egui::vec2(half_w, face_h),
                                            egui::Sense::hover(),
                                        );
                                        let painter = ui.painter_at(rect);
                                        painter.rect_filled(rect, 8.0, pal.surface);
                                        painter.rect_stroke(
                                            rect,
                                            8.0,
                                            egui::Stroke::new(1.0_f32, pal.control_border),
                                            egui::StrokeKind::Inside,
                                        );
                                        let text = if dragging_file {
                                            "Drop here -> Face Closeup"
                                        } else {
                                            short_source_label(&self.face_input_source)
                                        };
                                        painter.text(
                                            rect.center(),
                                            egui::Align2::CENTER_CENTER,
                                            text,
                                            egui::FontId::proportional(12.5),
                                            pal.ink,
                                        );
                                    }
                                },
                            );
                            if let Some(p) = face_drop {
                                dropped_face = Some(p.to_string_lossy().to_string());
                            }
                        }
                    },
                );

                ui.separator();

                let right_w = ui.available_width().max(1.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(right_w, avail.y),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        ui.set_max_width(right_w);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new("3D Figurine Viewport").strong().color(pal.ink),
                            );
                            ui.small("(Drag: Orbit | Right/Mid Drag: Pan | Scroll: Zoom)");
                            ui.checkbox(&mut self.viewport_cam.show_bones, "Bones");
                            if ui.small_button("Reset").clicked() {
                                self.viewport_cam = ViewportCamera {
                                    show_bones: self.viewport_cam.show_bones,
                                    ..Default::default()
                                };
                            }
                        });
                        let vp_h = ui.available_height().max(1.0);
                        draw_3d_viewport(
                            ui,
                            &mut self.viewport_cam,
                            &self.rig,
                            self.mannequin.as_ref(),
                            &latest_poses,
                            egui::vec2(right_w, vp_h),
                            &pal,
                        );
                    },
                );
            });
            if !running {
                if let Some(path_str) = dropped_body {
                    self.assign_source(ClipTarget::Body, path_str);
                }
                if let Some(path_str) = dropped_face {
                    self.assign_source(ClipTarget::Head, path_str);
                }
            }
        });
    }
}

impl eframe::App for KinaraApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.render_ui(ctx);
    }
}

fn load_app_icon() -> Option<Arc<egui::IconData>> {
    let (width, height, rgba) =
        crate::video::decode_png_rgba(include_bytes!("../../assets/logo.png")).ok()?;
    Some(Arc::new(egui::IconData {
        rgba,
        width,
        height,
    }))
}

pub fn launch_desktop_ui() -> Result<()> {
    let mut viewport = egui::ViewportBuilder::default().with_inner_size([1240.0, 740.0]);
    if let Some(icon) = load_app_icon() {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    eframe::run_native(
        "Kinara MoCap Studio",
        options,
        Box::new(|_cc| Ok(Box::<KinaraApp>::default())),
    )
    .map_err(|e| anyhow::anyhow!("Desktop UI exited with error: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_capture_start_preserves_previous_take() {
        let mut app = KinaraApp {
            input_source: "synthetic:0:32x32".to_owned(),
            ..KinaraApp::default()
        };
        {
            let mut state = app.shared.lock().unwrap();
            state
                .recorded
                .push(PoseFrame::neutral(&app.rig, 7, 0.2, app.rig.rest[0]));
            state.export_fps = 60.0;
            state.recorded_backend = "previous".to_owned();
        }
        app.start_worker();
        app.worker_handle.take().unwrap().join().unwrap();
        let state = app.shared.lock().unwrap();
        assert!(state.status.starts_with("Error:"));
        assert_eq!(state.recorded.len(), 1);
        assert_eq!(state.recorded[0].frame_index, 7);
        assert_eq!(state.export_fps, 60.0);
        assert_eq!(state.recorded_backend, "previous");
    }

    #[test]
    fn update_texture_keeps_frame_between_worker_ticks() {
        let ctx = egui::Context::default();
        let mut slot: Option<egui::TextureHandle> = None;
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            let img = RgbImage::new(16, 12);
            update_texture(ctx, &mut slot, "cam", Some(img));
            assert!(slot.is_some());
            // Intermediate UI repaint where latest_rgb.take() was None must keep the texture.
            update_texture(ctx, &mut slot, "cam", None);
            assert!(slot.is_some());
        });
    }

    #[test]
    fn long_error_status_does_not_overflow_header_or_shift_viewport() {
        let ctx = egui::Context::default();
        let mut app = KinaraApp::default();
        {
            let mut st = app.shared.lock().unwrap();
            st.status = "Error: Missing /SMPLX/smpl_mean_params.npz. Get the complete upstream source from https://github.com/Pixel-Talk/PEAR in a separate directory and set KINARA_PEAR_ENGINE_DIR to that directory. The bundled PEAR files are not a complete engine.".to_owned();
        }
        let raw = || egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1240.0, 740.0),
            )),
            ..Default::default()
        };
        let mut used = egui::Rect::NOTHING;
        for _ in 0..2 {
            let _ = ctx.run(raw(), |ctx| {
                app.render_ui(ctx);
                used = ctx.used_rect();
            });
        }
        assert!(
            used.is_finite() && used.min.x >= -0.5 && used.max.x <= 1240.5,
            "UI overflowed window horizontally: {used:?}"
        );
    }

    #[test]
    fn file_explorer_sorts_folders_first_skips_noise_and_assigns_sources() {
        let mut exp = FileExplorer::default();
        let entries = exp.entries_for(&exp.root.clone());
        assert!(!entries.iter().any(|e| matches!(e.name.as_str(), ".git" | "target")));
        if let Some(first_file) = entries.iter().position(|e| !e.is_dir) {
            assert!(entries[..first_file].iter().all(|e| e.is_dir));
        }

        let mut app = KinaraApp::default();
        app.assign_source(ClipTarget::Body, "clip_a.mp4".to_string());
        app.assign_source(ClipTarget::Head, "face_b.mp4".to_string());
        assert_eq!(app.input_source, "clip_a.mp4");
        assert_eq!(app.face_input_source, "face_b.mp4");
        assert_eq!(
            app.timeline.active_target_path(ClipTarget::Body).as_deref(),
            Some("clip_a.mp4")
        );
        assert_eq!(
            app.timeline.active_target_path(ClipTarget::Head).as_deref(),
            Some("face_b.mp4")
        );

        app.explorer.root_input = "nonexistent_kinara_dir_xyz".to_string();
        app.explorer.navigate_input();
        assert!(app.explorer.path_error.is_some());

        app.explorer.filter_query = "Cargo.toml".to_string();
        let filtered = app.explorer.visible_entries_for(&app.explorer.root.clone());
        assert!(filtered.iter().any(|e| e.name == "Cargo.toml"));
    }

    #[test]
    fn minimalist_theme_supports_warm_light_and_matte_dark_modes() {
        let ctx = egui::Context::default();
        let mut app = KinaraApp::default();
        app.apply_studio_theme(&ctx);
        let light = ctx.style();
        assert_eq!(light.visuals.panel_fill, egui::Color32::from_rgb(247, 246, 243));
        assert_eq!(light.visuals.window_fill, egui::Color32::from_rgb(255, 255, 255));
        assert_eq!(light.visuals.widgets.active.bg_fill, egui::Color32::from_rgb(17, 17, 17));
        assert_eq!(light.visuals.widgets.inactive.corner_radius, egui::CornerRadius::same(5));

        app.theme_mode = ThemeMode::Dark;
        app.apply_studio_theme(&ctx);
        let dark = ctx.style();
        assert_eq!(dark.visuals.panel_fill, egui::Color32::from_rgb(17, 18, 20));
        assert_eq!(dark.visuals.window_fill, egui::Color32::from_rgb(24, 26, 29));
        assert_eq!(dark.visuals.widgets.active.bg_fill, egui::Color32::from_rgb(234, 233, 228));
    }
}
