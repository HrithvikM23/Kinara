//! Cross-platform video ingestion pipeline.
//! Supports frame image sequences, video/webcam streams, and synthetic video sources.

use anyhow::{anyhow, Context};
use ffmpeg_sidecar::command::FfmpegCommand;
use image::RgbImage;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, Receiver};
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
    pub current_index: usize,
    pub total_frames: usize,
    pub frame_paths: Vec<PathBuf>,
    pub memory_frames: Option<Vec<RgbImage>>,
    pub pending_frame: Option<RgbImage>,
    pub frame_receiver: Option<Receiver<RgbImage>>,
}

impl VideoInputSource {
    /// Opens a video file, image sequence directory, or memory stream.
    pub fn open(src: &str, _fps: Option<f64>) -> anyhow::Result<Self> {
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
                current_index: 0,
                total_frames: entries.len(),
                frame_paths: entries,
                memory_frames: None,
                pending_frame: None,
                frame_receiver: None,
            });
        }

        if src.starts_with("synthetic:") {
            let parts: Vec<&str> = src.split(':').collect();
            let count: usize = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(10);
            let mut dim_parts = parts.get(2).copied().unwrap_or("640x480").split('x');
            let width: u32 = dim_parts.next().and_then(|s| s.parse().ok()).unwrap_or(640);
            let height: u32 = dim_parts.next().and_then(|s| s.parse().ok()).unwrap_or(480);

            let frames = (0..count)
                .map(|i| {
                    let shade = ((i * 255) / count.max(1)) as u8;
                    RgbImage::from_pixel(width, height, image::Rgb([shade, shade, 255 - shade]))
                })
                .collect();

            return Ok(Self {
                width,
                height,
                current_index: 0,
                total_frames: count,
                frame_paths: Vec::new(),
                memory_frames: Some(frames),
                pending_frame: None,
                frame_receiver: None,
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
                current_index: 0,
                total_frames: 1,
                frame_paths: vec![path.to_path_buf()],
                memory_frames: Some(vec![img]),
                pending_frame: None,
                frame_receiver: None,
            });
        }

        let is_webcam = src.starts_with("camera:")
            || src.starts_with("webcam:")
            || src.starts_with("dshow:")
            || src.starts_with("/dev/video");

        if (path.is_file() && has_ext(path, VIDEO_EXTS)) || is_webcam {
            if !ffmpeg_sidecar::command::ffmpeg_is_installed() {
                ffmpeg_sidecar::download::auto_download()
                    .context("FFmpeg not found and auto-download failed")?;
            }

            let mut cmd = FfmpegCommand::new();
            if is_webcam {
                let cam_id = src
                    .strip_prefix("camera:")
                    .or_else(|| src.strip_prefix("webcam:"))
                    .or_else(|| src.strip_prefix("dshow:"))
                    .unwrap_or("0");

                #[cfg(target_os = "windows")]
                {
                    let dev_arg = if cam_id.starts_with("video=") {
                        cam_id.to_string()
                    } else {
                        format!("video={}", cam_id)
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

            cmd.rawvideo().pix_fmt("rgb24");

            let mut child = cmd.spawn().with_context(|| {
                format!("Failed to spawn FFmpeg to decode video stream: {}", src)
            })?;

            let (tx, rx) = sync_channel::<RgbImage>(8);
            std::thread::spawn(move || {
                if let Ok(iter) = child.iter() {
                    for frame in iter.filter_frames() {
                        if let Some(rgb) = RgbImage::from_raw(frame.width, frame.height, frame.data) {
                            if tx.send(rgb).is_err() {
                                break;
                            }
                        }
                    }
                }
                let _ = child.kill();
                let _ = child.wait();
            });

            let (pending_frame, width, height) = match rx.recv_timeout(Duration::from_millis(3000)) {
                Ok(frame) => {
                    let (fw, fh) = frame.dimensions();
                    (Some(frame), fw, fh)
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => (None, 640, 480),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(anyhow!("FFmpeg exited before producing any frames for: {}", src));
                }
            };

            return Ok(Self {
                width,
                height,
                current_index: 0,
                total_frames: 0,
                frame_paths: Vec::new(),
                memory_frames: None,
                pending_frame,
                frame_receiver: Some(rx),
            });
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
            return match rx.recv() {
                Ok(frame) => {
                    let (fw, fh) = frame.dimensions();
                    self.width = fw;
                    self.height = fh;
                    self.current_index += 1;
                    Ok(Some(frame))
                }
                Err(_) => Ok(None),
            };
        }

        Ok(None)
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
    fn test_single_image_and_dir_input_source() {
        let temp_dir = std::env::temp_dir().join("kinara_test_frames");
        let _ = fs::remove_dir_all(&temp_dir);
        fs::create_dir_all(&temp_dir).expect("Failed to create temp test dir");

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

        let _ = fs::remove_dir_all(&temp_dir);
    }
}
