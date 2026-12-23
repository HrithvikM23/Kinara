//! Cross-platform video ingestion pipeline.
//! Supports frame image sequences, video/webcam streams, and synthetic video sources.

use anyhow::{anyhow, Context};
use ffmpeg_sidecar::child::FfmpegChild;
use ffmpeg_sidecar::command::FfmpegCommand;
use ffmpeg_sidecar::event::{FfmpegEvent, LogLevel};
use image::RgbImage;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError};
use std::time::Duration;

fn has_ext(path: &Path, exts: &[&str]) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| exts.iter().any(|&ext| e.eq_ignore_ascii_case(ext)))
}

const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "bmp", "ppm", "webp"];
const VIDEO_EXTS: &[&str] = &["mp4", "mkv", "avi", "mov", "webm", "flv", "wmv", "m4v"];

/// Cross-platform video input source for decoding video streams or frame sequences.
#[derive(Debug)]
pub struct VideoInputSource {
    pub width: u32,
    pub height: u32,
    pub source_fps: Option<f64>,
    pub current_index: usize,
    pub total_frames: usize,
    pub frame_paths: Vec<PathBuf>,
    pub memory_frames: Option<Vec<RgbImage>>,
    pub pending_frame: Option<RgbImage>,
    pub frame_receiver: Option<Receiver<RgbImage>>,
    decoder: Option<Decoder>,
    synthetic: bool,
}

const DECODE_TIMEOUT: Duration = Duration::from_secs(15);

struct Decoder {
    child: FfmpegChild,
    diagnostic: Receiver<Option<String>>,
    source: String,
}

impl std::fmt::Debug for Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Decoder")
            .field("source", &self.source)
            .finish_non_exhaustive()
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub fn is_camera_source(src: &str) -> bool {
    ["camera:", "webcam:", "dshow:", "/dev/video"]
        .iter()
        .any(|prefix| src.starts_with(prefix))
}

fn camera_name(src: &str) -> &str {
    src.strip_prefix("camera:")
        .or_else(|| src.strip_prefix("webcam:"))
        .or_else(|| src.strip_prefix("dshow:"))
        .unwrap_or(src)
}

#[cfg(windows)]
fn dshow_camera_name(index: usize) -> anyhow::Result<String> {
    use std::os::windows::process::CommandExt;
    let output = std::process::Command::new(ffmpeg_sidecar::paths::ffmpeg_path())
        .creation_flags(0x08000000)
        .args([
            "-hide_banner",
            "-list_devices",
            "true",
            "-f",
            "dshow",
            "-i",
            "dummy",
        ])
        .output()
        .context("Failed to list DirectShow camera devices")?;
    // DirectShow prints the list to stderr and intentionally exits non-zero.
    String::from_utf8_lossy(&output.stderr)
        .lines()
        .filter(|line| line.trim_end().ends_with("(video)"))
        .filter_map(|line| line.split('"').nth(1))
        .nth(index)
        .map(str::to_owned)
        .with_context(|| {
            format!(
                "DirectShow camera index {index} was not found. Use dshow:<device name> if needed."
            )
        })
}

fn valid_source_rate(rate: f64) -> Option<f64> {
    (rate.is_finite() && rate > 0.5 && rate <= 240.0).then_some(rate)
}

fn rational_source_rate(value: &str) -> Option<f64> {
    let (n, d) = value.trim().split_once('/')?;
    valid_source_rate(n.parse::<f64>().ok()? / d.parse::<f64>().ok()?)
}

fn ffprobe_video_fps(path: &str) -> Option<f64> {
    let exe = if cfg!(windows) {
        "ffprobe.exe"
    } else {
        "ffprobe"
    };
    let adjacent = ffmpeg_sidecar::paths::ffmpeg_path().with_file_name(exe);
    let mut cmd = std::process::Command::new(if adjacent.is_file() {
        adjacent
    } else {
        PathBuf::from(exe)
    });
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let output = cmd
        .args([
            "-v",
            "error",
            "-select_streams",
            "V:0",
            "-show_entries",
            "stream=r_frame_rate,avg_frame_rate",
            "-of",
            "default=nw=1",
            "-i",
            path,
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let rate = |key| {
        text.lines()
            .find_map(|line| rational_source_rate(line.strip_prefix(key)?))
    };
    rate("r_frame_rate=").or_else(|| rate("avg_frame_rate="))
}

fn probe_video_fps(path: &str) -> Option<f64> {
    if let Some(rate) = ffprobe_video_fps(path) {
        return Some(rate);
    }
    // Bundles without ffprobe can still use FFmpeg's rounded stream metadata.
    let ffmpeg_bin = ffmpeg_sidecar::paths::ffmpeg_path();
    let mut cmd = std::process::Command::new(ffmpeg_bin);
    cmd.args(["-i", path]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let out = cmd.output().ok()?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    for line in stderr.lines() {
        if !line.contains("Video:") || line.contains("(attached pic)") {
            continue;
        }
        // Prefer the nominal time-base rate ("tbr", e.g. 59.94) over the average
        // rate ("fps"). Containers often report a stale `nb_frames`, making the
        // average rate drift (59.33) while the stream actually decodes at the
        // nominal rate; using the average would stretch timestamps ~1% slow.
        let mut avg_fps = None;
        let mut tbr_fps = None;
        for part in line.split(',') {
            let trimmed = part.trim();
            let (num_str, is_tbr) = if let Some(s) = trimmed.strip_suffix(" tbr") {
                (s, true)
            } else if let Some(s) = trimmed.strip_suffix(" fps") {
                (s, false)
            } else {
                continue;
            };
            if let Some(fps) = num_str
                .trim()
                .parse::<f64>()
                .ok()
                .and_then(valid_source_rate)
            {
                if is_tbr {
                    tbr_fps.get_or_insert(fps);
                } else {
                    avg_fps.get_or_insert(fps);
                }
            }
        }
        if let Some(fps) = tbr_fps.or(avg_fps) {
            return Some(fps);
        }
    }
    None
}

impl VideoInputSource {
    /// Opens a video file, image sequence directory, or memory stream.
    pub fn open(src: &str, fps_hint: Option<f64>) -> anyhow::Result<Self> {
        let path = Path::new(src);

        if path.is_dir() {
            let mut entries: Vec<PathBuf> = fs::read_dir(path)
                .context("Failed to read image frames directory")?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| has_ext(p, IMAGE_EXTS))
                .collect();
            entries.sort();

            if entries.is_empty() {
                return Err(anyhow!("No valid image frames found in directory: {}", src));
            }

            let first_img = image::open(&entries[0])
                .context("Failed to open first frame in sequence")?
                .to_rgb8();
            let (width, height) = first_img.dimensions();

            return Ok(Self {
                width,
                height,
                source_fps: fps_hint.filter(|f| f.is_finite() && *f > 0.0),
                current_index: 0,
                total_frames: entries.len(),
                frame_paths: entries,
                memory_frames: None,
                pending_frame: None,
                frame_receiver: None,
                decoder: None,
                synthetic: false,
            });
        }

        if let Some(spec) = src.strip_prefix("synthetic:") {
            let (count, dims) = spec.split_once(':').unwrap_or((spec, "640x480"));
            let count: usize = if count.is_empty() {
                10
            } else {
                count.parse().context("Invalid synthetic frame count")?
            };
            let (w, h) = dims
                .split_once('x')
                .context("Expected synthetic dimensions WxH")?;
            let width: u32 = w.parse().context("Invalid synthetic width")?;
            let height: u32 = h.parse().context("Invalid synthetic height")?;
            anyhow::ensure!(
                count > 0 && width > 0 && height > 0 && width <= 8192 && height <= 8192,
                "Synthetic frame count must be positive and dimensions must be 1..=8192"
            );

            return Ok(Self {
                width,
                height,
                source_fps: fps_hint.filter(|f| f.is_finite() && *f > 0.0),
                current_index: 0,
                total_frames: count,
                frame_paths: Vec::new(),
                memory_frames: None,
                pending_frame: None,
                frame_receiver: None,
                decoder: None,
                synthetic: true,
            });
        }

        if path.is_file() && has_ext(path, IMAGE_EXTS) {
            let img = image::open(path)
                .with_context(|| format!("Failed to open image file: {:?}", path))?
                .to_rgb8();
            let (width, height) = img.dimensions();
            return Ok(Self {
                width,
                height,
                source_fps: fps_hint.filter(|f| f.is_finite() && *f > 0.0),
                current_index: 0,
                total_frames: 1,
                frame_paths: vec![path.to_path_buf()],
                memory_frames: Some(vec![img]),
                pending_frame: None,
                frame_receiver: None,
                decoder: None,
                synthetic: false,
            });
        }

        let is_webcam = is_camera_source(src);

        if (path.is_file() && has_ext(path, VIDEO_EXTS)) || is_webcam {
            if !ffmpeg_sidecar::command::ffmpeg_is_installed() {
                ffmpeg_sidecar::download::auto_download()
                    .context("FFmpeg not found and auto-download failed")?;
            }

            let source_fps = if is_webcam {
                fps_hint.filter(|f| f.is_finite() && *f > 0.0)
            } else {
                probe_video_fps(src).or_else(|| fps_hint.filter(|f| f.is_finite() && *f > 0.0))
            };
            let mut cmd = FfmpegCommand::new();
            cmd.create_no_window();
            if !is_webcam {
                cmd.arg("-xerror");
            }
            if is_webcam {
                let cam_id = camera_name(src);
                let cam_id = if cam_id.is_empty() { "0" } else { cam_id };

                #[cfg(target_os = "windows")]
                {
                    let dev_arg = if let Ok(index) = cam_id.parse::<usize>() {
                        format!("video={}", dshow_camera_name(index)?)
                    } else if cam_id.starts_with("video=") {
                        cam_id.to_string()
                    } else {
                        format!("video={cam_id}")
                    };
                    cmd.args(["-f", "dshow", "-i", &dev_arg]);
                }
                #[cfg(not(target_os = "windows"))]
                {
                    let dev_path = if cam_id.starts_with("/dev/") {
                        cam_id.to_string()
                    } else {
                        format!("/dev/video{}", cam_id)
                    };
                    cmd.args(["-f", "v4l2", "-i", &dev_path]);
                }
            } else {
                cmd.input(src);
            }

            cmd.args(["-map", "0:V:0"]);
            // Raw RGB carries no presentation timestamps. Resample against the
            // input timestamps before Kinara assigns constant-rate indices.
            if let Some(rate) = source_fps {
                cmd.args(["-r", &rate.to_string(), "-fps_mode", "cfr"]);
            }
            cmd.rawvideo();

            let (tx, rx) = sync_channel::<RgbImage>(8);
            let (diagnostics, diagnostic) = sync_channel(1);
            let mut decoder = Decoder {
                child: cmd
                    .spawn()
                    .with_context(|| format!("Failed to spawn FFmpeg for {src}"))?,
                diagnostic,
                source: src.to_owned(),
            };
            let iter = decoder
                .child
                .iter()
                .context("Failed to start reading FFmpeg output")?;
            std::thread::spawn(move || {
                let mut last_error = None;
                for event in iter {
                    match event {
                        FfmpegEvent::OutputFrame(frame) => {
                            if let Some(rgb) =
                                RgbImage::from_raw(frame.width, frame.height, frame.data)
                            {
                                if tx.send(rgb).is_err() {
                                    return;
                                }
                            }
                        }
                        FfmpegEvent::Log(LogLevel::Error | LogLevel::Fatal, message)
                        | FfmpegEvent::Error(message) => {
                            crate::logging::error("ffmpeg", &message);
                            last_error = Some(message);
                        }
                        FfmpegEvent::Log(LogLevel::Warning, message) => {
                            crate::logging::warn("ffmpeg", &message);
                        }
                        FfmpegEvent::Log(LogLevel::Info, message) => {
                            crate::logging::debug("ffmpeg", &message);
                        }
                        _ => {}
                    }
                }
                let _ = diagnostics.send(last_error);
            });

            let mut source = Self {
                width: 0,
                height: 0,
                source_fps,
                current_index: 0,
                total_frames: 0,
                frame_paths: Vec::new(),
                memory_frames: None,
                pending_frame: None,
                frame_receiver: Some(rx),
                decoder: Some(decoder),
                synthetic: false,
            };
            source.pending_frame = Some(
                source
                    .read_frame()?
                    .with_context(|| format!("FFmpeg produced no video frames for {src}"))?,
            );
            source.current_index = 0;
            return Ok(source);
        }

        Err(anyhow!(
            "Input source not found or unsupported format: {}",
            src
        ))
    }

    /// Reads the next frame in the stream into an RGB buffer.
    pub fn read_frame(&mut self) -> anyhow::Result<Option<RgbImage>> {
        if let Some(frame) = self.pending_frame.take() {
            self.current_index += 1;
            return Ok(Some(frame));
        }

        if self.synthetic {
            if self.current_index >= self.total_frames {
                return Ok(None);
            }
            let shade = (self.current_index as f64 / self.total_frames as f64 * 255.0) as u8;
            self.current_index += 1;
            return Ok(Some(RgbImage::from_pixel(
                self.width,
                self.height,
                image::Rgb([shade, shade, 255 - shade]),
            )));
        }

        if let Some(ref mem_frames) = self.memory_frames {
            if self.current_index < mem_frames.len() {
                let frame = mem_frames[self.current_index].clone();
                self.current_index += 1;
                return Ok(Some(frame));
            }
            return Ok(None);
        }

        if self.current_index < self.frame_paths.len() {
            let path = &self.frame_paths[self.current_index];
            let img = image::open(path)
                .with_context(|| format!("Failed to read frame at {:?}", path))?
                .to_rgb8();
            self.current_index += 1;
            return Ok(Some(img));
        }

        if let Some(ref rx) = self.frame_receiver {
            return match rx.recv_timeout(DECODE_TIMEOUT) {
                Ok(frame) => {
                    let (fw, fh) = frame.dimensions();
                    self.width = fw;
                    self.height = fh;
                    self.current_index += 1;
                    Ok(Some(frame))
                }
                Err(RecvTimeoutError::Timeout) => {
                    let source = self.decoder.take().map(|d| d.source.clone());
                    self.frame_receiver = None;
                    Err(anyhow!(
                        "Timed out waiting for a decoded frame from {}",
                        source.as_deref().unwrap_or("video stream")
                    ))
                }
                Err(RecvTimeoutError::Disconnected) => {
                    self.frame_receiver = None;
                    if let Some(mut decoder) = self.decoder.take() {
                        let status = decoder.child.wait().context("Failed waiting for FFmpeg")?;
                        let diagnostic = decoder
                            .diagnostic
                            .try_recv()
                            .context("FFmpeg reader ended unexpectedly")?;
                        if !status.success() || diagnostic.is_some() {
                            return Err(anyhow!(
                                "FFmpeg could not fully decode {} ({status}): {}",
                                decoder.source,
                                diagnostic.as_deref().unwrap_or("no further diagnostics")
                            ));
                        }
                    }
                    Ok(None)
                }
            };
        }

        Ok(None)
    }

    /// Returns the latest new frame no later than half a frame ahead of `target_sec`.
    /// Returns `None` when no frame is due, so callers can hold their previous frame. Used to keep a secondary stream (e.g. a
    /// dedicated face camera) in sync with the primary stream's timestamps.
    pub fn read_frame_until(
        &mut self,
        target_sec: f64,
        fps: f64,
    ) -> anyhow::Result<Option<RgbImage>> {
        if !(fps.is_finite() && fps > 0.0) || !target_sec.is_finite() {
            return self.read_frame();
        }
        let dt = 1.0 / fps;
        let next_t = self.current_index as f64 * dt;
        if next_t > target_sec + 0.5 * dt {
            return Ok(None);
        }
        let mut last = None;
        loop {
            let t = self.current_index as f64 * dt;
            if t > target_sec + 0.5 * dt {
                break;
            }
            match self.read_frame()? {
                Some(frame) => last = Some(frame),
                None => break,
            }
        }
        Ok(last)
    }

    /// Seeks to a specific frame timestamp or index.
    pub fn seek_frame(&mut self, index: usize) -> anyhow::Result<()> {
        if self.frame_receiver.is_some() {
            return Err(anyhow!("Seeking is not supported on live video streams"));
        }
        if self.total_frames > 0 && index >= self.total_frames {
            return Err(anyhow!(
                "Seek target {} exceeds total frames {}",
                index,
                self.total_frames
            ));
        }
        self.current_index = index;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_synthetic_video_input_source() {
        let mut source = VideoInputSource::open("synthetic:5:320x240", Some(30.0))
            .expect("Failed to open synthetic source");

        assert_eq!(source.total_frames, 5);
        assert_eq!(source.width, 320);
        assert_eq!(source.height, 240);

        assert!(source.read_frame().expect("Read frame failed").is_some());
        assert_eq!(source.current_index, 1);

        source.seek_frame(4).expect("Seek failed");
        assert_eq!(source.current_index, 4);

        assert!(source.read_frame().expect("Read frame 5 failed").is_some());
        assert!(source.read_frame().expect("EOF read failed").is_none());
    }

    #[test]
    fn nominal_rate_parser_preserves_ntsc_fraction() {
        assert_eq!(rational_source_rate("60000/1001"), Some(60_000.0 / 1_001.0));
        for invalid in ["0/0", "240/0", "-1/1", "1000/1", "unknown"] {
            assert_eq!(rational_source_rate(invalid), None);
        }
    }

    #[test]
    fn synthetic_allocation_is_per_frame_and_rejects_invalid_input() {
        let mut source = VideoInputSource::open("synthetic:1000000000:2x3", None).unwrap();
        assert!(source.memory_frames.is_none());
        source.seek_frame(999_999_999).unwrap();
        assert_eq!(source.read_frame().unwrap().unwrap().dimensions(), (2, 3));
        assert!(source.read_frame().unwrap().is_none());
        for invalid in [
            "synthetic:0:2x3",
            "synthetic:2:0x1",
            "synthetic:no:1x1",
            "synthetic:1:32768x1",
        ] {
            assert!(VideoInputSource::open(invalid, None).is_err(), "{invalid}");
        }
    }

    #[test]
    fn secondary_mixed_rate_frames_do_not_repeat_or_advance_too_early() {
        let mut source = VideoInputSource::open("synthetic:3:2x2", Some(30.0)).unwrap();
        assert!(source.read_frame_until(0.0, 30.0).unwrap().is_some());
        assert!(source.read_frame_until(0.01, 30.0).unwrap().is_none());
        assert!(source.read_frame_until(0.04, 30.0).unwrap().is_some());
        assert!(source.read_frame_until(0.10, 30.0).unwrap().is_some());
        assert!(source.read_frame_until(0.20, 30.0).unwrap().is_none());
        assert_eq!(source.current_index, 3);
    }

    #[test]
    fn test_single_image_and_dir_input_source() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let temp_dir =
            std::env::temp_dir().join(format!("kinara-video-{}-{nonce}", std::process::id()));
        fs::create_dir(&temp_dir).unwrap();

        let frame_a = RgbImage::new(128, 96);
        let p_a = temp_dir.join("frame_000001.png");
        frame_a.save(&p_a).expect("Save frame_a failed");

        let frame_b = RgbImage::new(128, 96);
        let p_b = temp_dir.join("frame_000002.png");
        frame_b.save(&p_b).expect("Save frame_b failed");

        let mut single_src = VideoInputSource::open(p_a.to_str().unwrap(), Some(24.0))
            .expect("Failed to open single image");
        assert_eq!(single_src.width, 128);
        assert_eq!(single_src.height, 96);
        assert_eq!(single_src.total_frames, 1);
        assert!(single_src.read_frame().unwrap().is_some());
        assert!(single_src.read_frame().unwrap().is_none());

        let mut dir_src = VideoInputSource::open(temp_dir.to_str().unwrap(), Some(24.0))
            .expect("Failed to open directory sequence");
        assert_eq!(dir_src.width, 128);
        assert_eq!(dir_src.height, 96);
        assert_eq!(dir_src.total_frames, 2);
        assert!(dir_src.read_frame().unwrap().is_some());
        assert!(dir_src.read_frame().unwrap().is_some());
        assert!(dir_src.read_frame().unwrap().is_none());
        fs::remove_dir_all(&temp_dir).unwrap();
    }
}
