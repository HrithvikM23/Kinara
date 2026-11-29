//! Native desktop control panel and live 3D skeleton viewport (`kinara ui`).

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
use crate::inference::models::ExecutionBackend;
use crate::inference::{InferenceBackendKind, InferenceOptions, MotionInferenceSession};
use crate::network::{BlenderStreamServer, BLENDER_STREAM_PORT};
use crate::skeleton::{MixamoRig, PoseFrame, BONE_COUNT};
use crate::solver::{LiveFootLock, PoseTemporalFilter};
use crate::video::VideoInputSource;

#[derive(Default)]
struct UiSharedState {
    latest_rgb: Option<RgbImage>,
    latest_poses: Vec<(u64, PoseFrame)>,
    recorded: Vec<PoseFrame>,
    status: String,
    running: bool,
}

pub struct KinaraApp {
    input_source: String,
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
    shared: Arc<Mutex<UiSharedState>>,
    stop_flag: Arc<AtomicBool>,
    video_tex: Option<egui::TextureHandle>,
    yaw_rad: f32,
}

impl Default for KinaraApp {
    fn default() -> Self {
        Self {
            input_source: "ref/docs/samples/motion-capture.jpg".to_string(),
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
            shared: Arc::new(Mutex::new(UiSharedState {
                status: "Idle - configure input and click Start".to_string(),
                ..Default::default()
            })),
            stop_flag: Arc::new(AtomicBool::new(false)),
            video_tex: None,
            yaw_rad: 0.35,
        }
    }
}

impl KinaraApp {
    fn start_worker(&mut self) {
        self.stop_flag.store(false, Ordering::SeqCst);
        let shared = Arc::clone(&self.shared);
        let stop = Arc::clone(&self.stop_flag);
        let input_src = self.input_source.clone();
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
            s.status = "Initializing capture & models...".to_string();
        }

        std::thread::spawn(move || {
            let res = (|| -> Result<()> {
                let fps = 30.0;
                let mut video = VideoInputSource::open(&input_src, Some(fps))?;
                let is_synthetic = input_src.starts_with("synthetic:");
                let mut session = if is_synthetic {
                    None
                } else {
                    let kind = InferenceBackendKind::parse(
                        &backend_str,
                        &mp_pose,
                        mp_hand,
                        mp_face,
                        Some(&hmr_model),
                    )?;
                    Some(MotionInferenceSession::open(&InferenceOptions {
                        model_dir: PathBuf::from("models"),
                        execution: ExecutionBackend::parse(&device),
                        kind,
                        body_ik,
                        hand_ik,
                    })?)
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

                    {
                        let mut st = shared.lock().unwrap();
                        st.latest_rgb = Some(rgb);
                        if let Some((_, primary)) = people.first() {
                            st.recorded.push(primary.clone());
                        }
                        st.latest_poses = people;
                        st.status = format!("Running · frame {} ({} actor(s))", frame_idx + 1, st.latest_poses.len());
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

impl eframe::App for KinaraApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let (running, status, latest_rgb, latest_poses, rec_len) = {
            let mut st = self.shared.lock().unwrap();
            (
                st.running,
                st.status.clone(),
                st.latest_rgb.take(),
                st.latest_poses.clone(),
                st.recorded.len(),
            )
        };

        if let Some(rgb) = latest_rgb {
            let size = [rgb.width() as usize, rgb.height() as usize];
            let color_img = egui::ColorImage::from_rgb(size, rgb.as_raw());
            if let Some(ref mut tex) = self.video_tex {
                tex.set(color_img, egui::TextureOptions::LINEAR);
            } else {
                self.video_tex = Some(ctx.load_texture("kinara_cam", color_img, egui::TextureOptions::LINEAR));
            }
        }

        if running {
            ctx.request_repaint();
        }

        egui::SidePanel::left("kinara_controls").min_width(270.0).show(ctx, |ui| {
            ui.heading("Kinara MoCap");
            ui.separator();

            ui.label("Input Source");
            ui.text_edit_singleline(&mut self.input_source);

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
                    if ui.button("▶ Start").clicked() {
                        self.start_worker();
                    }
                } else if ui.button("⏹ Stop").clicked() {
                    self.stop_flag.store(true, Ordering::SeqCst);
                }
            });

            ui.separator();
            ui.label(format!("Export ({rec_len} frames)"));
            ui.text_edit_singleline(&mut self.export_path);
            if ui.button("Save (.fbx / .bvh / .json)").clicked() {
                let msg = self.export_recorded();
                self.shared.lock().unwrap().status = msg;
            }
            ui.separator();
            ui.label(status);
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            let avail = ui.available_size();
            let half_w = (avail.x * 0.5 - 8.0).max(160.0);
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label("Camera / Input Feed");
                    if let Some(ref tex) = self.video_tex {
                        let tsize = tex.size_vec2();
                        let scale = (half_w / tsize.x).min((avail.y - 36.0) / tsize.y).min(1.0);
                        ui.image((tex.id(), tsize * scale));
                    } else {
                        ui.label("No frame loaded yet.");
                    }
                });

                ui.separator();

                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        ui.label("3D Rig Preview");
                        ui.add(egui::Slider::new(&mut self.yaw_rad, -std::f32::consts::PI..=std::f32::consts::PI).text("Orbit"));
                    });
                    let (rect, _) = ui.allocate_exact_size(
                        egui::vec2(half_w, (avail.y - 48.0).max(200.0)),
                        egui::Sense::drag(),
                    );
                    let painter = ui.painter_at(rect);
                    painter.rect_filled(rect, 4.0, egui::Color32::from_rgb(18, 22, 30));

                    let center = rect.center();
                    let scale = rect.height() * 0.36;
                    let (sy, cy) = self.yaw_rad.sin_cos();
                    let project = |p: Vec3| -> egui::Pos2 {
                        let rx = p.x * cy - p.z * sy;
                        let ry = p.y - 0.85;
                        egui::pos2(center.x + rx * scale, center.y - ry * scale)
                    };

                    for (_, pose) in &latest_poses {
                        for j in 1..BONE_COUNT {
                            let p = self.rig.parents[j] as usize;
                            let a = project(pose.world_positions[p]);
                            let b = project(pose.world_positions[j]);
                            let color = if j < 22 {
                                egui::Color32::from_rgb(80, 210, 255)
                            } else {
                                egui::Color32::from_rgb(120, 255, 160)
                            };
                            painter.line_segment([a, b], egui::Stroke::new(2.0_f32, color));
                        }
                    }
                });
            });
        });
    }
}

pub fn launch_desktop_ui() -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1120.0, 680.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Kinara MoCap",
        options,
        Box::new(|_cc| Ok(Box::<KinaraApp>::default())),
    )
    .map_err(|e| anyhow::anyhow!("Desktop UI exited with error: {e}"))
}
