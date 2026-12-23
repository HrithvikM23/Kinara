//! Cross-platform video & image ingestion pipeline (direct FFmpeg PPM pipe + native PNG/PPM).

use anyhow::{anyhow, bail, Context};
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::{Compression, Crc};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::ops::Index;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rgb(pub [u8; 3]);

impl Index<usize> for Rgb {
    type Output = u8;
    fn index(&self, idx: usize) -> &u8 {
        &self.0[idx]
    }
}

/// Minimal packed RGB24 image buffer replacing the external `image` crate.
#[derive(Debug, Clone)]
pub struct RgbImage {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: u32, height: u32) -> Self {
        let len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .expect("RgbImage dimensions overflow");
        Self {
            width,
            height,
            data: vec![0; len],
        }
    }

    pub fn from_raw(width: u32, height: u32, data: Vec<u8>) -> Option<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))?;
        (data.len() == expected).then_some(Self {
            width,
            height,
            data,
        })
    }

    pub fn from_pixel(width: u32, height: u32, pixel: Rgb) -> Self {
        let mut img = Self::new(width, height);
        for chunk in img.data.as_chunks_mut::<3>().0 {
            *chunk = pixel.0;
        }
        img
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn as_raw(&self) -> &[u8] {
        &self.data
    }

    pub fn get_pixel(&self, x: u32, y: u32) -> Rgb {
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        Rgb([self.data[idx], self.data[idx + 1], self.data[idx + 2]])
    }

    pub fn put_pixel(&mut self, x: u32, y: u32, pixel: Rgb) {
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        self.data[idx..idx + 3].copy_from_slice(&pixel.0);
    }

    pub fn save(&self, path: impl AsRef<Path>) -> anyhow::Result<()> {
        let path = path.as_ref();
        if has_ext(path, &["ppm"]) {
            let mut out = format!("P6\n{} {}\n255\n", self.width, self.height).into_bytes();
            out.extend_from_slice(&self.data);
            fs::write(path, out).with_context(|| format!("Failed to write PPM {path:?}"))
        } else {
            let png = encode_png_rgb(self.width, self.height, &self.data);
            fs::write(path, png).with_context(|| format!("Failed to write PNG {path:?}"))
        }
    }
}

fn png_chunk(kind: &[u8; 4], payload: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    let mut crc = Crc::new();
    crc.update(kind);
    crc.update(payload);
    out.extend_from_slice(&crc.sum().to_be_bytes());
}

fn encode_png_rgb(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    let mut raw = Vec::with_capacity((width as usize * 3 + 1) * height as usize);
    for row in rgb.chunks_exact(width as usize * 3) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    let _ = enc.write_all(&raw);
    let idat = enc.finish().unwrap_or_default();

    let mut out = Vec::with_capacity(64 + idat.len());
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // RGB
    png_chunk(b"IHDR", &ihdr, &mut out);
    png_chunk(b"IDAT", &idat, &mut out);
    png_chunk(b"IEND", &[], &mut out);
    out
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (i32::from(a), i32::from(b), i32::from(c));
    let p = a + b - c;
    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Decodes a standard 8-bit non-interlaced PNG into `(width, height, rgba8)`.
pub fn decode_png_rgba(bytes: &[u8]) -> anyhow::Result<(u32, u32, Vec<u8>)> {
    anyhow::ensure!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"), "Not a PNG file");
    let mut pos = 8usize;
    let (mut w, mut h, mut depth, mut ctype, mut interlace) = (0u32, 0u32, 0u8, 0u8, 0u8);
    let mut plte: Vec<u8> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let kind = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .filter(|&e| e + 4 <= bytes.len())
            .context("Truncated PNG chunk")?;
        let data = &bytes[data_start..data_end];
        match kind {
            b"IHDR" if data.len() >= 13 => {
                w = u32::from_be_bytes(data[0..4].try_into().unwrap());
                h = u32::from_be_bytes(data[4..8].try_into().unwrap());
                depth = data[8];
                ctype = data[9];
                interlace = data[12];
            }
            b"PLTE" => plte.extend_from_slice(data),
            b"tRNS" => trns.extend_from_slice(data),
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        pos = data_end + 4;
    }

    anyhow::ensure!(
        w > 0 && h > 0 && depth == 8 && interlace == 0,
        "Unsupported PNG format (dims={w}x{h} depth={depth} interlace={interlace})"
    );
    let bpp: usize = match ctype {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => bail!("Unsupported PNG color type {ctype}"),
    };
    let stride = (w as usize)
        .checked_mul(bpp)
        .context("PNG row stride overflow")?;
    let expected = (stride + 1)
        .checked_mul(h as usize)
        .context("PNG size overflow")?;
    let mut raw = Vec::with_capacity(expected);
    ZlibDecoder::new(idat.as_slice())
        .read_to_end(&mut raw)
        .context("Failed to decompress PNG IDAT")?;
    anyhow::ensure!(raw.len() >= expected, "Truncated PNG pixel data");

    let mut recon = vec![0u8; stride * h as usize];
    for y in 0..h as usize {
        let f = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        let row_off = y * stride;
        for x in 0..stride {
            let a = if x >= bpp { recon[row_off + x - bpp] } else { 0 };
            let b = if y > 0 { recon[row_off - stride + x] } else { 0 };
            let c = if x >= bpp && y > 0 {
                recon[row_off - stride + x - bpp]
            } else {
                0
            };
            recon[row_off + x] = match f {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add(((u16::from(a) + u16::from(b)) / 2) as u8),
                4 => src[x].wrapping_add(paeth(a, b, c)),
                _ => bail!("Invalid PNG filter type {f}"),
            };
        }
    }

    let mut rgba = Vec::with_capacity((w as usize) * (h as usize) * 4);
    match ctype {
        0 => {
            for &g in &recon {
                rgba.extend_from_slice(&[g, g, g, 255]);
            }
        }
        2 => {
            for px in recon.as_chunks::<3>().0 {
                rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        3 => {
            for &idx in &recon {
                let off = idx as usize * 3;
                anyhow::ensure!(off + 3 <= plte.len(), "PNG palette index out of range");
                let alpha = trns.get(idx as usize).copied().unwrap_or(255);
                rgba.extend_from_slice(&[plte[off], plte[off + 1], plte[off + 2], alpha]);
            }
        }
        4 => {
            for px in recon.as_chunks::<2>().0 {
                rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        }
        6 => rgba = recon,
        _ => unreachable!(),
    }
    Ok((w, h, rgba))
}

fn rgba_to_rgb(w: u32, h: u32, rgba: &[u8]) -> RgbImage {
    let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
    for px in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&px[..3]);
    }
    RgbImage::from_raw(w, h, rgb).expect("RGBA->RGB size mismatch")
}

fn next_ppm_token(r: &mut impl BufRead) -> std::io::Result<Option<String>> {
    let mut token = Vec::new();
    let mut in_comment = false;
    loop {
        let buf = r.fill_buf()?;
        if buf.is_empty() {
            return Ok((!token.is_empty()).then(|| String::from_utf8_lossy(&token).into_owned()));
        }
        let mut consumed = 0;
        for &b in buf {
            consumed += 1;
            if in_comment {
                if b == b'\n' {
                    in_comment = false;
                }
            } else if b == b'#' {
                if !token.is_empty() {
                    r.consume(consumed - 1);
                    return Ok(Some(String::from_utf8_lossy(&token).into_owned()));
                }
                in_comment = true;
            } else if b.is_ascii_whitespace() {
                if !token.is_empty() {
                    r.consume(consumed);
                    return Ok(Some(String::from_utf8_lossy(&token).into_owned()));
                }
            } else {
                token.push(b);
            }
        }
        r.consume(consumed);
    }
}

fn read_ppm_frame(r: &mut impl BufRead) -> anyhow::Result<Option<RgbImage>> {
    let Some(magic) = next_ppm_token(r)? else {
        return Ok(None);
    };
    anyhow::ensure!(magic == "P6", "Expected PPM P6 frame, got {magic:?}");
    let w: u32 = next_ppm_token(r)?
        .context("Missing PPM width")?
        .parse()
        .context("Invalid PPM width")?;
    let h: u32 = next_ppm_token(r)?
        .context("Missing PPM height")?
        .parse()
        .context("Invalid PPM height")?;
    let maxval: u32 = next_ppm_token(r)?
        .context("Missing PPM maxval")?
        .parse()
        .context("Invalid PPM maxval")?;
    anyhow::ensure!(
        maxval == 255 && w > 0 && h > 0 && w <= 8192 && h <= 8192,
        "Unsupported PPM frame ({w}x{h} maxval={maxval})"
    );
    let len = (w as usize) * (h as usize) * 3;
    let mut data = vec![0u8; len];
    r.read_exact(&mut data)
        .context("Truncated PPM frame payload")?;
    Ok(RgbImage::from_raw(w, h, data))
}

/// Resolves the FFmpeg executable from `KINARA_FFMPEG`, adjacent to `kinara`, or `PATH`.
pub(crate) fn ffmpeg_path() -> PathBuf {
    if let Some(p) = std::env::var_os("KINARA_FFMPEG").filter(|s| !s.is_empty()) {
        return PathBuf::from(p);
    }
    let bin = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let adjacent = dir.join(bin);
            if adjacent.is_file() {
                return adjacent;
            }
        }
    }
    PathBuf::from(bin)
}

fn no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

fn ensure_ffmpeg() -> anyhow::Result<PathBuf> {
    let bin = ffmpeg_path();
    let mut cmd = Command::new(&bin);
    cmd.arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    no_window(&mut cmd);
    let ok = cmd.status().is_ok_and(|s| s.success());
    if !ok {
        bail!(
            "FFmpeg executable ({bin:?}) could not be started. Run install.cmd to bundle dist/ffmpeg.exe, install FFmpeg on PATH, or set KINARA_FFMPEG."
        );
    }
    Ok(bin)
}

pub fn open_image_rgb(path: &Path) -> anyhow::Result<RgbImage> {
    if has_ext(path, &["png"]) {
        let bytes = fs::read(path).with_context(|| format!("Failed to read {path:?}"))?;
        let (w, h, rgba) = decode_png_rgba(&bytes)?;
        return Ok(rgba_to_rgb(w, h, &rgba));
    }
    if has_ext(path, &["ppm"]) {
        let file = File::open(path).with_context(|| format!("Failed to read {path:?}"))?;
        return read_ppm_frame(&mut BufReader::new(file))?
            .with_context(|| format!("Empty PPM image {path:?}"));
    }
    let bin = ensure_ffmpeg()?;
    let mut cmd = Command::new(bin);
    cmd.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(["-frames:v", "1", "-f", "image2pipe", "-vcodec", "ppm", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    no_window(&mut cmd);
    let out = cmd
        .output()
        .with_context(|| format!("Failed to decode image {path:?} via FFmpeg"))?;
    if !out.status.success() {
        bail!(
            "FFmpeg failed decoding {path:?}: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    read_ppm_frame(&mut BufReader::new(out.stdout.as_slice()))?
        .with_context(|| format!("FFmpeg returned no pixels for {path:?}"))
}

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

const DECODE_TIMEOUT: Duration = Duration::from_secs(10);

struct Decoder {
    child: Child,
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

#[cfg(windows)]
fn camera_name(src: &str) -> &str {
    src.strip_prefix("camera:")
        .or_else(|| src.strip_prefix("webcam:"))
        .or_else(|| src.strip_prefix("dshow:"))
        .unwrap_or(src)
}

#[cfg(not(windows))]
fn camera_name(src: &str) -> &str {
    src.strip_prefix("camera:")
        .or_else(|| src.strip_prefix("webcam:"))
        .or_else(|| src.strip_prefix("dshow:"))
        .unwrap_or(src)
}

#[cfg(windows)]
fn dshow_camera_name(ffmpeg_bin: &Path, index: usize) -> anyhow::Result<String> {
    let mut cmd = Command::new(ffmpeg_bin);
    no_window(&mut cmd);
    let output = cmd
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

fn ffprobe_video_fps(ffmpeg_bin: &Path, path: &str) -> Option<f64> {
    let exe = if cfg!(windows) {
        "ffprobe.exe"
    } else {
        "ffprobe"
    };
    let adjacent = ffmpeg_bin.with_file_name(exe);
    let mut cmd = Command::new(if adjacent.is_file() {
        adjacent
    } else {
        PathBuf::from(exe)
    });
    no_window(&mut cmd);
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

fn probe_video_fps(ffmpeg_bin: &Path, path: &str) -> Option<f64> {
    if let Some(rate) = ffprobe_video_fps(ffmpeg_bin, path) {
        return Some(rate);
    }
    let mut cmd = Command::new(ffmpeg_bin);
    cmd.args(["-i", path]);
    no_window(&mut cmd);
    let out = cmd.output().ok()?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    for line in stderr.lines() {
        if !line.contains("Video:") || line.contains("(attached pic)") {
            continue;
        }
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

            let first_img =
                open_image_rgb(&entries[0]).context("Failed to open first frame in sequence")?;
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
            let img = open_image_rgb(path)
                .with_context(|| format!("Failed to open image file: {:?}", path))?;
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
            let ffmpeg_bin = ensure_ffmpeg()?;
            let source_fps = if is_webcam {
                fps_hint.filter(|f| f.is_finite() && *f > 0.0)
            } else {
                probe_video_fps(&ffmpeg_bin, src)
                    .or_else(|| fps_hint.filter(|f| f.is_finite() && *f > 0.0))
            };
            let mut cmd = Command::new(&ffmpeg_bin);
            no_window(&mut cmd);
            cmd.args(["-nostdin", "-hide_banner", "-loglevel", "warning"]);
            if !is_webcam {
                cmd.arg("-xerror");
            }
            if is_webcam {
                let cam_id = camera_name(src);
                let cam_id = if cam_id.is_empty() { "0" } else { cam_id };

                #[cfg(target_os = "windows")]
                {
                    let dev_arg = if let Ok(index) = cam_id.parse::<usize>() {
                        format!("video={}", dshow_camera_name(&ffmpeg_bin, index)?)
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
                cmd.args(["-i", src]);
            }

            cmd.args(["-map", "0:V:0"]);
            if let Some(rate) = source_fps {
                cmd.args(["-r", &rate.to_string(), "-fps_mode", "cfr"]);
            }
            cmd.args(["-f", "image2pipe", "-vcodec", "ppm", "pipe:1"])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());

            let (tx, rx) = sync_channel::<RgbImage>(8);
            let (diagnostics, diagnostic) = sync_channel(1);
            let mut child = cmd
                .spawn()
                .with_context(|| format!("Failed to spawn FFmpeg for {src}"))?;
            let stdout = child.stdout.take().context("Missing FFmpeg stdout")?;
            let stderr = child.stderr.take().context("Missing FFmpeg stderr")?;

            std::thread::spawn(move || {
                let mut reader = BufReader::with_capacity(256 * 1024, stdout);
                while let Ok(Some(rgb)) = read_ppm_frame(&mut reader) {
                    if tx.send(rgb).is_err() {
                        break;
                    }
                }
            });
            std::thread::spawn(move || {
                let mut last_error = None;
                for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        crate::logging::warn("ffmpeg", trimmed);
                        last_error = Some(trimmed.to_owned());
                    }
                }
                let _ = diagnostics.send(last_error);
            });

            let decoder = Decoder {
                child,
                diagnostic,
                source: src.to_owned(),
            };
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
                Rgb([shade, shade, 255 - shade]),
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
            let img = open_image_rgb(path)
                .with_context(|| format!("Failed to read frame at {:?}", path))?;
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
                            .recv_timeout(Duration::from_millis(200))
                            .ok()
                            .flatten();
                        if !status.success() {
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

    #[test]
    fn bundled_logo_png_decodes_cleanly() {
        let (w, h, rgba) = decode_png_rgba(include_bytes!("../assets/logo.png")).unwrap();
        assert_eq!((w, h), (1024, 1024));
        assert_eq!(rgba.len(), 1024 * 1024 * 4);
    }
}
