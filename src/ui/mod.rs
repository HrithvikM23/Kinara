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
use crate::export::fbx::export_to_fbx;
use crate::inference::mediapipe::FaceMeshTracker;
use crate::inference::models::ExecutionBackend;
use crate::inference::{InferenceBackendKind, InferenceOptions, MotionInferenceSession};
use crate::network::{BlenderStreamServer, BLENDER_STREAM_PORT};
use crate::skeleton::{MixamoRig, PoseFrame};
use crate::solver::{apply_face_bones_from_blendshapes, LiveFootLock, PoseTemporalFilter};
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
    filter_strength: f64,
    body_ik: bool,
    hand_ik: bool,
    foot_lock: bool,
    stream_blender: bool,
    stream_port: u16,
    max_people: usize,
    export_path: String,
    rig: MixamoRig,
    mannequin: Option<MannequinMesh>,
    shared: Arc<Mutex<UiSharedState>>,
    stop_flag: Arc<AtomicBool>,
    video_tex: Option<egui::TextureHandle>,
    face_tex: Option<egui::TextureHandle>,
    viewport_cam: ViewportCamera,
    timeline: TimelineState,
    theme_applied: bool,
}

impl Default for KinaraApp {
    fn default() -> Self {
        Self {
            input_source: "ref/docs/samples/motion-capture.jpg".to_string(),
            face_input_source: String::new(),
            backend: "rtmpose".to_string(),
            mp_pose: "full".to_string(),
            mp_hand: true,
            mp_face: false,
            hmr_model: "pear".to_string(),
            device: "auto".to_string(),
            filter_strength: 50.0,
            body_ik: true,
            hand_ik: true,
            foot_lock: true,
            stream_blender: false,
            stream_port: BLENDER_STREAM_PORT,
            max_people: 4,
            export_path: "output.fbx".to_string(),
            rig: MixamoRig::default(),
            mannequin: MannequinMesh::load_from_fbx(std::path::Path::new("assets/dummy.fbx"), &MixamoRig::default()),
            shared: Arc::new(Mutex::new(UiSharedState {
                status: "Ready · Drop videos on timeline or press Start".to_string(),
                ..Default::default()
            })),
            stop_flag: Arc::new(AtomicBool::new(false)),
            video_tex: None,
            face_tex: None,
            viewport_cam: ViewportCamera::default(),
            timeline: TimelineState::default(),
            theme_applied: false,
        }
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

    fn start_worker(&mut self) {
        self.stop_flag.store(false, Ordering::SeqCst);
        let shared = Arc::clone(&self.shared);
        let stop = Arc::clone(&self.stop_flag);
        let input_src = self.input_source.clone();
        let face_src = self.face_input_source.trim().to_string();
        let backend_str = self.backend.clone();
        let mp_pose = self.mp_pose.clone();
        let mp_hand = self.mp_hand;
        let mp_face = self.mp_face;
        let hmr_model = self.hmr_model.clone();
        let device = self.device.clone();
        let filter_strength = self.filter_strength;
        let body_ik = self.body_ik;
        let hand_ik = self.hand_ik;
        let foot_lock_on = self.foot_lock;
        let stream_on = self.stream_blender;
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

        std::thread::spawn(move || {
            let res = (|| -> Result<()> {
                let fps = 30.0;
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
                        model_dir: PathBuf::from("models"),
                        execution: exec_backend,
                        kind,
                        body_ik,
                        hand_ik,
                    })?)
                };
                let mut face_tracker = if face_video.is_some() && !is_synthetic {
                    Some(FaceMeshTracker::load(&PathBuf::from("models"), exec_backend)?)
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
                    let t0 = std::time::Instant::now();
                    let Some(rgb) = video.read_frame()? else {
                        break;
                    };
                    let ts = frame_idx as f64 / fps;
                    let mut people = if let Some(ref mut sess) = session {
                        sess.infer_people(&rgb, &rig, frame_idx, ts, body_ik, hand_ik, max_people)?
                    } else {
                        let mut f = PoseFrame::neutral(&rig, frame_idx, ts, Vec3::new(0.0, 0.94, 0.0));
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

                    let dt = t0.elapsed().as_secs_f32().max(1e-4);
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
                            "Live · frame {} · {} actor(s) · {:.1} fps",
                            frame_idx + 1,
                            st.latest_poses.len(),
                            st.fps_actual
                        );
                    }
                    frame_idx += 1;
                }

                if let Some(ref mut srv) = server {
                    while !stop.load(Ordering::SeqCst) && srv.client_count() > 0 {
                        srv.accept_new_connections();
                        srv.poll_client_commands();
                        std::thread::sleep(std::time::Duration::from_millis(20));
                    }
                }
                Ok(())
            })();

            let mut st = shared.lock().unwrap();
            st.running = false;
            st.status = match res {
                Ok(()) => format!("Finished · {} frame(s) buffered", st.recorded.len()),
                Err(e) => format!("Error: {e}"),
            };
        });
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
        let res = match ext.as_str() {
            "fbx" => export_to_fbx(&path, &self.rig, &frames, 30.0),
            "bvh" => export_to_bvh(&path, &self.rig, &frames, 30.0),
            "json" => CanonicalClip::from_frames(&self.rig, &frames, 30.0, &self.backend).save_json(&path),
            _ => Err(anyhow::anyhow!("Unsupported extension '.{ext}' (use .fbx, .bvh, or .json)")),
        };
        match res {
            Ok(()) => format!("Exported {} frames -> {}", frames.len(), path.display()),
            Err(e) => format!("Export error: {e}"),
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

        let (running, status, latest_rgb, latest_face_rgb, latest_poses, rec_len) = {
            let mut st = self.shared.lock().unwrap();
            (
                st.running,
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
            ui.horizontal(|ui| {
                ui.strong(egui::RichText::new("KINARA").size(16.0).color(egui::Color32::from_rgb(96, 195, 255)));
                ui.label(egui::RichText::new("152-Bone MoCap Studio").color(egui::Color32::from_rgb(140, 172, 218)));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let pill_color = if running {
                        egui::Color32::from_rgb(28, 110, 195)
                    } else {
                        egui::Color32::from_rgb(22, 42, 78)
                    };
                    egui::Frame::new()
                        .fill(pill_color)
                        .corner_radius(10.0)
                        .inner_margin(egui::Margin::symmetric(10, 3))
                        .show(ui, |ui| {
                            ui.label(egui::RichText::new(&status).size(12.0).color(egui::Color32::WHITE));
                        });
                });
            });
        });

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

                ui.add(egui::Slider::new(&mut self.filter_strength, 1.0..=100.0).text("Filter"));
                ui.checkbox(&mut self.body_ik, "Hinge Constraints");
                ui.checkbox(&mut self.hand_ik, "Hand / Finger Solver");
                ui.checkbox(&mut self.foot_lock, "Live Foot Lock");
                ui.checkbox(&mut self.stream_blender, "Blender Stream (49168)");
                ui.add(egui::Slider::new(&mut self.max_people, 1..=16).text("Max Actors"));

                ui.separator();
                ui.horizontal(|ui| {
                    if !running {
                        let btn = egui::Button::new("▶ Start Capture").fill(egui::Color32::from_rgb(35, 130, 185));
                        if ui.add(btn).clicked() {
                            self.start_worker();
                        }
                    } else {
                        let btn = egui::Button::new("⏹ Stop").fill(egui::Color32::from_rgb(175, 55, 65));
                        if ui.add(btn).clicked() {
                            self.stop_flag.store(true, Ordering::SeqCst);
                        }
                    }
                });

                ui.separator();
                ui.label(egui::RichText::new(format!("EXPORT ({rec_len} FRAMES)")).small().strong().color(egui::Color32::from_rgb(130, 150, 175)));
                ui.text_edit_singleline(&mut self.export_path);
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

        egui::TopBottomPanel::bottom("kinara_timeline")
            .resizable(true)
            .min_height(145.0)
            .show(ctx, |ui| {
                draw_timeline(ui, &mut self.timeline);
            });

        if let Some(body_p) = self.timeline.active_target_path(ClipTarget::Body) {
            self.input_source = body_p;
        }
        if let Some(head_p) = self.timeline.active_target_path(ClipTarget::Head) {
            self.face_input_source = head_p;
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            let avail = ui.available_size();
            let half_w = (avail.x * 0.42 - 8.0).max(160.0);
            let right_w = (avail.x - half_w - 16.0).max(220.0);

            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label("Body Camera Feed");
                    let body_h = if self.face_tex.is_some() { avail.y * 0.55 } else { avail.y - 36.0 };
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
                        let scale = (half_w / tsize.x).min((avail.y * 0.35) / tsize.y).min(1.0);
                        ui.image((ftex.id(), tsize * scale));
                    }
                });

                ui.separator();

                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        ui.label("3D Figurine Viewport (Drag: Orbit · Right/Mid Drag: Pan · Scroll: Zoom)");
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
