//! Multi-track drag-and-drop video/audio timeline with trim, split, audio detach, and target assignment.

use eframe::egui;
use std::path::PathBuf;

use super::{ACCENT_PURPLE, ACCENT_PURPLE_SOFT, GLINT_WHITE};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipTarget {
    Unassigned,
    Body,
    Head,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipKind {
    Video(ClipTarget),
    Audio,
}

#[derive(Debug, Clone)]
pub struct TimelineClip {
    pub id: u64,
    pub name: String,
    pub path: String,
    pub kind: ClipKind,
    pub track: usize,
    pub start_sec: f64,
    pub trim_in_sec: f64,
    pub trim_out_sec: f64,
    pub source_duration_sec: f64,
    pub has_audio: bool,
}

impl TimelineClip {
    pub fn duration_sec(&self) -> f64 {
        (self.trim_out_sec - self.trim_in_sec).max(0.0)
    }

    pub fn end_sec(&self) -> f64 {
        self.start_sec + self.duration_sec()
    }
}

pub struct TimelineState {
    pub clips: Vec<TimelineClip>,
    pub playhead_sec: f64,
    pub px_per_sec: f32,
    pub next_id: u64,
    pub status_msg: Option<String>,
    pending_probes: Vec<(u64, String, std::sync::mpsc::Receiver<Option<f64>>)>,
    pending_audio: Vec<PendingAudio>,
}

struct PendingAudio {
    parent_id: u64,
    clip: TimelineClip,
    result: std::sync::mpsc::Receiver<bool>,
}

impl Default for TimelineState {
    fn default() -> Self {
        Self {
            clips: Vec::new(),
            playhead_sec: 0.0,
            px_per_sec: 70.0,
            next_id: 1,
            status_msg: None,
            pending_probes: Vec::new(),
            pending_audio: Vec::new(),
        }
    }
}

impl TimelineState {
    pub fn add_video_file(&mut self, path_str: String) {
        let name = PathBuf::from(&path_str)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&path_str)
            .to_string();
        let has_body = self
            .clips
            .iter()
            .any(|c| c.kind == ClipKind::Video(ClipTarget::Body));
        let has_head = self
            .clips
            .iter()
            .any(|c| c.kind == ClipKind::Video(ClipTarget::Head));
        let (target, track) = if !has_body {
            (ClipTarget::Body, 0)
        } else if !has_head {
            (ClipTarget::Head, 1)
        } else {
            (ClipTarget::Unassigned, 1)
        };
        let dur = 10.0;
        let id = self.next_id;
        self.next_id += 1;
        let probe_path = path_str.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(probe_duration_sec(&probe_path));
        });
        self.pending_probes.push((id, name.clone(), rx));
        self.clips.push(TimelineClip {
            id,
            name,
            path: path_str,
            kind: ClipKind::Video(target),
            track,
            start_sec: 0.0,
            trim_in_sec: 0.0,
            trim_out_sec: dur,
            source_duration_sec: dur,
            has_audio: true,
        });
    }

    pub fn active_target_path(&self, target: ClipTarget) -> Option<String> {
        let t = self.playhead_sec;
        self.clips
            .iter()
            .find(|c| c.kind == ClipKind::Video(target) && t >= c.start_sec && t <= c.end_sec())
            .or_else(|| {
                self.clips
                    .iter()
                    .find(|c| c.kind == ClipKind::Video(target))
            })
            .map(|c| c.path.clone())
    }

    pub fn split_clip(&mut self, clip_id: u64, at_sec: f64) {
        let Some(idx) = self.clips.iter().position(|c| c.id == clip_id) else {
            return;
        };
        let c = self.clips[idx].clone();
        if at_sec <= c.start_sec + 0.1 || at_sec >= c.end_sec() - 0.1 {
            return;
        }
        let offset = at_sec - c.start_sec;
        let split_src = c.trim_in_sec + offset;
        self.clips[idx].trim_out_sec = split_src;
        let new_id = self.next_id;
        self.next_id += 1;
        self.clips.push(TimelineClip {
            id: new_id,
            name: format!("{} (2)", c.name),
            start_sec: at_sec,
            trim_in_sec: split_src,
            ..c
        });
    }

    pub fn split_audio(&mut self, clip_id: u64) {
        let Some(idx) = self.clips.iter().position(|c| c.id == clip_id) else {
            return;
        };
        if !self.clips[idx].has_audio
            || self.clips[idx].kind == ClipKind::Audio
            || self.pending_audio.iter().any(|p| p.parent_id == clip_id)
        {
            return;
        }
        let c = self.clips[idx].clone();
        let new_id = self.next_id;
        self.next_id += 1;
        let wav_path = PathBuf::from(&c.path).with_extension(format!("kinara-{new_id}.wav"));
        let audio_path = wav_path.to_string_lossy().to_string();
        let src_path = c.path.clone();
        let (tx, result) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let ffmpeg_bin = ffmpeg_sidecar::paths::ffmpeg_path();
            let mut cmd = std::process::Command::new(ffmpeg_bin);
            cmd.args([
                "-nostdin",
                "-n",
                "-i",
                &src_path,
                "-vn",
                "-acodec",
                "pcm_s16le",
                &audio_path,
            ]);
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(0x08000000);
            }
            let _ = tx.send(cmd.output().is_ok_and(|out| out.status.success()));
        });
        self.status_msg = Some(format!("Splitting audio from {}…", c.name));
        self.pending_audio.push(PendingAudio {
            parent_id: clip_id,
            clip: TimelineClip {
                id: new_id,
                name: format!("{} [Audio]", c.name),
                path: wav_path.to_string_lossy().to_string(),
                kind: ClipKind::Audio,
                track: 2,
                has_audio: true,
                ..c
            },
            result,
        });
    }

    pub fn set_target(&mut self, clip_id: u64, target: ClipTarget) {
        if target != ClipTarget::Unassigned {
            for c in &mut self.clips {
                if c.kind == ClipKind::Video(target) {
                    c.kind = ClipKind::Video(ClipTarget::Unassigned);
                }
            }
        }
        if let Some(c) = self.clips.iter_mut().find(|c| c.id == clip_id) {
            c.kind = ClipKind::Video(target);
            c.track = match target {
                ClipTarget::Body => 0,
                ClipTarget::Head => 1,
                ClipTarget::Unassigned => c.track,
            };
        }
    }
}

fn probe_duration_sec(path: &str) -> Option<f64> {
    let mut cmd = std::process::Command::new("ffprobe");
    cmd.args([
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        path,
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    if let Ok(out) = cmd.output() {
        if let Ok(d) = String::from_utf8_lossy(&out.stdout).trim().parse::<f64>() {
            if out.status.success() && d.is_finite() && d > 0.0 {
                return Some(d);
            }
        }
    }
    // Fallback: parse `Duration: HH:MM:SS.xx` from bundled ffmpeg stderr
    let ffmpeg_bin = ffmpeg_sidecar::paths::ffmpeg_path();
    let mut ff = std::process::Command::new(ffmpeg_bin);
    ff.args(["-i", path]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        ff.creation_flags(0x08000000);
    }
    let out = ff.output().ok()?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    let rest = stderr
        .lines()
        .find_map(|line| line.trim_start().strip_prefix("Duration:"))?;
    let token = rest.split(',').next()?.trim();
    let mut parts = token.split(':');
    let h: f64 = parts.next()?.parse().ok()?;
    let m: f64 = parts.next()?.parse().ok()?;
    let s: f64 = parts.next()?.parse().ok()?;
    let total = h * 3600.0 + m * 60.0 + s;
    (total.is_finite() && total > 0.0).then_some(total)
}

pub fn draw_timeline(ui: &mut egui::Ui, tl: &mut TimelineState) {
    let mut i = 0;
    while i < tl.pending_audio.len() {
        let ok = match tl.pending_audio[i].result.try_recv() {
            Ok(ok) => ok,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => false,
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                i += 1;
                continue;
            }
        };
        let pending = tl.pending_audio.swap_remove(i);
        if let Some(source) = tl.clips.iter_mut().find(|c| c.id == pending.parent_id) {
            if ok {
                source.has_audio = false;
                tl.status_msg = Some(format!("Split audio from {}", source.name));
                let clip = TimelineClip {
                    start_sec: source.start_sec,
                    trim_in_sec: source.trim_in_sec,
                    trim_out_sec: source.trim_out_sec,
                    source_duration_sec: source.source_duration_sec,
                    ..pending.clip
                };
                tl.clips.push(clip);
            } else {
                tl.status_msg = Some(format!("Could not split audio from {}", source.name));
            }
        }
    }
    let mut resolved = Vec::new();
    tl.pending_probes
        .retain(|(id, name, rx)| match rx.try_recv() {
            Ok(res) => {
                resolved.push((*id, name.clone(), res));
                false
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => false,
            Err(std::sync::mpsc::TryRecvError::Empty) => true,
        });
    if !tl.pending_probes.is_empty() || !tl.pending_audio.is_empty() {
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(50));
    }
    for (id, name, res) in resolved {
        if let Some(d) = res {
            if let Some(c) = tl.clips.iter_mut().find(|c| c.id == id) {
                if (c.trim_out_sec - c.source_duration_sec).abs() < 1e-3 {
                    c.trim_out_sec = d;
                }
                let min_len = d.min(0.2);
                c.trim_in_sec = c.trim_in_sec.min(d - min_len);
                c.trim_out_sec = c.trim_out_sec.clamp((c.trim_in_sec + min_len).min(d), d);
                c.source_duration_sec = d;
            }
        } else {
            tl.status_msg = Some(format!(
                "ffprobe unavailable for {name}; using 10.0s default"
            ));
        }
    }
    // Handle OS drag-and-drop onto the window
    let dropped: Vec<PathBuf> = ui.ctx().input(|i| {
        i.raw
            .dropped_files
            .iter()
            .filter_map(|f| f.path.clone())
            .collect()
    });
    for p in dropped {
        tl.add_video_file(p.to_string_lossy().to_string());
    }

    ui.horizontal_wrapped(|ui| {
        ui.strong("TIMELINE");
        ui.label(format!("Playhead: {:.2}s", tl.playhead_sec));
        ui.add(egui::Slider::new(&mut tl.px_per_sec, 25.0..=180.0).text("Zoom"));
        if ui.small_button("Split Selected / At Playhead").clicked() {
            let ids: Vec<u64> = tl
                .clips
                .iter()
                .filter(|c| {
                    tl.playhead_sec > c.start_sec + 0.1 && tl.playhead_sec < c.end_sec() - 0.1
                })
                .map(|c| c.id)
                .collect();
            for id in ids {
                tl.split_clip(id, tl.playhead_sec);
            }
        }
        ui.label(
            egui::RichText::new(
                "Drop video files here - Right-click clip for Target (Head / Body), Trim, Split",
            )
            .small()
            .color(egui::Color32::from_rgb(145, 160, 180)),
        );
        if let Some(ref msg) = tl.status_msg {
            ui.label(
                egui::RichText::new(msg)
                    .small()
                    .color(egui::Color32::from_rgb(230, 185, 95)),
            );
        }
    });

    let avail = ui.available_size();
    let track_h = 34.0_f32;
    let ruler_h = 20.0_f32;
    let label_w = 72.0_f32;
    let total_h = (ruler_h + track_h * 3.0 + 10.0).min(avail.y.max(120.0));

    let (rect, ruler_resp) =
        ui.allocate_exact_size(egui::vec2(avail.x, total_h), egui::Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(
        rect,
        4.0,
        egui::Color32::from_rgba_unmultiplied(8, 14, 28, 125),
    );

    let origin_x = rect.left() + label_w;
    if (ruler_resp.clicked() || ruler_resp.dragged())
        && ruler_resp
            .interact_pointer_pos()
            .is_some_and(|p| p.x >= origin_x && p.y <= rect.top() + ruler_h + 6.0)
    {
        if let Some(pos) = ruler_resp.interact_pointer_pos() {
            tl.playhead_sec = ((pos.x - origin_x) / tl.px_per_sec).max(0.0) as f64;
        }
    }

    // Track labels & lanes
    for (t_idx, title) in ["BODY (T1)", "HEAD (T2)", "AUDIO (T3)"].iter().enumerate() {
        let y = rect.top() + ruler_h + t_idx as f32 * track_h;
        let lane_rect = egui::Rect::from_min_max(
            egui::pos2(rect.left(), y),
            egui::pos2(rect.right(), y + track_h - 2.0),
        );
        painter.rect_filled(
            lane_rect,
            2.0,
            egui::Color32::from_rgba_unmultiplied(13, 23, 45, 165),
        );
        painter.text(
            egui::pos2(rect.left() + 6.0, y + track_h * 0.5),
            egui::Align2::LEFT_CENTER,
            *title,
            egui::FontId::proportional(10.5),
            ACCENT_PURPLE_SOFT,
        );
    }

    // Time ruler ticks
    let max_sec = ((rect.width() - label_w) / tl.px_per_sec).ceil() as i32;
    for s in 0..=max_sec.max(1) {
        let x = origin_x + s as f32 * tl.px_per_sec;
        painter.line_segment(
            [
                egui::pos2(x, rect.top() + 12.0),
                egui::pos2(x, rect.top() + ruler_h),
            ],
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(75, 85, 105)),
        );
        painter.text(
            egui::pos2(x + 3.0, rect.top() + 4.0),
            egui::Align2::LEFT_TOP,
            format!("{s}s"),
            egui::FontId::proportional(10.0),
            egui::Color32::from_rgb(140, 155, 175),
        );
    }

    // Render clips + interactive trim/drag + right-click context menu
    let mut action_target: Option<(u64, ClipTarget)> = None;
    let mut action_split: Option<u64> = None;
    let mut action_audio: Option<u64> = None;
    let mut action_delete: Option<u64> = None;

    let clip_snapshots: Vec<TimelineClip> = tl.clips.clone();
    for clip in &clip_snapshots {
        let y = rect.top() + ruler_h + (clip.track.min(2) as f32) * track_h + 2.0;
        let x0 = origin_x + clip.start_sec as f32 * tl.px_per_sec;
        let w = (clip.duration_sec() as f32 * tl.px_per_sec).max(18.0);
        let clip_rect = egui::Rect::from_min_size(egui::pos2(x0, y), egui::vec2(w, track_h - 6.0));

        let (fill, stroke) = match clip.kind {
            ClipKind::Video(ClipTarget::Body) => {
                (egui::Color32::from_rgb(122, 58, 198), ACCENT_PURPLE_SOFT)
            }
            ClipKind::Video(ClipTarget::Head) => (ACCENT_PURPLE, GLINT_WHITE),
            ClipKind::Video(ClipTarget::Unassigned) => (
                egui::Color32::from_rgb(36, 44, 84),
                egui::Color32::from_rgb(130, 118, 185),
            ),
            ClipKind::Audio => (
                egui::Color32::from_rgb(68, 52, 142),
                egui::Color32::from_rgb(175, 145, 245),
            ),
        };
        painter.rect_filled(clip_rect, 8.0, fill);
        painter.rect_stroke(
            clip_rect,
            8.0,
            egui::Stroke::new(1.0_f32, stroke),
            egui::StrokeKind::Inside,
        );

        let tag = match clip.kind {
            ClipKind::Video(ClipTarget::Body) => "[BODY] ",
            ClipKind::Video(ClipTarget::Head) => "[HEAD] ",
            ClipKind::Video(ClipTarget::Unassigned) => "",
            ClipKind::Audio => "[WAV] ",
        };
        let clip_painter = painter.with_clip_rect(clip_rect.shrink(2.0));
        clip_painter.text(
            clip_rect.left_center() + egui::vec2(8.0, 0.0),
            egui::Align2::LEFT_CENTER,
            format!("{tag}{}", clip.name),
            egui::FontId::proportional(11.0),
            egui::Color32::WHITE,
        );

        let resp = ui.interact(
            clip_rect,
            egui::Id::new(("tl_clip", clip.id)),
            egui::Sense::click_and_drag(),
        );
        if resp.dragged_by(egui::PointerButton::Primary) {
            let dx = resp.drag_delta().x as f64 / tl.px_per_sec as f64;
            if let Some(pos) = resp.interact_pointer_pos() {
                if let Some(mc) = tl.clips.iter_mut().find(|c| c.id == clip.id) {
                    let min_len = mc.duration_sec().min(0.2);
                    if (pos.x - clip_rect.left()).abs() < 8.0 {
                        let new_in =
                            (mc.trim_in_sec + dx).clamp(0.0, (mc.trim_out_sec - min_len).max(0.0));
                        mc.start_sec = (mc.start_sec + (new_in - mc.trim_in_sec)).max(0.0);
                        mc.trim_in_sec = new_in;
                    } else if (pos.x - clip_rect.right()).abs() < 8.0 {
                        let min_out = (mc.trim_in_sec + min_len).min(mc.source_duration_sec);
                        mc.trim_out_sec =
                            (mc.trim_out_sec + dx).clamp(min_out, mc.source_duration_sec);
                    } else {
                        mc.start_sec = (mc.start_sec + dx).max(0.0);
                    }
                }
            }
        }

        resp.context_menu(|ui| {
            if matches!(clip.kind, ClipKind::Video(_)) {
                ui.menu_button("Target >", |ui| {
                    if ui.button("Head (Face Closeup)").clicked() {
                        action_target = Some((clip.id, ClipTarget::Head));
                        ui.close_menu();
                    }
                    if ui.button("Body (Full Pose + Head)").clicked() {
                        action_target = Some((clip.id, ClipTarget::Body));
                        ui.close_menu();
                    }
                });
                if ui.button("Split at Playhead").clicked() {
                    action_split = Some(clip.id);
                    ui.close_menu();
                }
                if clip.has_audio && ui.button("Split Audio").clicked() {
                    action_audio = Some(clip.id);
                    ui.close_menu();
                }
            }
            if ui.button("Delete Clip").clicked() {
                action_delete = Some(clip.id);
                ui.close_menu();
            }
        });
    }

    if let Some((id, tgt)) = action_target {
        tl.set_target(id, tgt);
    }
    if let Some(id) = action_split {
        tl.split_clip(id, tl.playhead_sec);
    }
    if let Some(id) = action_audio {
        tl.split_audio(id);
    }
    if let Some(id) = action_delete {
        tl.clips.retain(|c| c.id != id);
    }

    // Playhead line
    let px = origin_x + tl.playhead_sec as f32 * tl.px_per_sec;
    if px >= origin_x && px <= rect.right() {
        painter.line_segment(
            [egui::pos2(px, rect.top()), egui::pos2(px, rect.bottom())],
            egui::Stroke::new(2.0_f32, GLINT_WHITE),
        );
        let cap =
            egui::Rect::from_center_size(egui::pos2(px, rect.top() + 6.0), egui::vec2(10.0, 10.0));
        painter.rect_filled(cap, 5.0, ACCENT_PURPLE);
    }
}
