//! Minimal per-runtime logging (zipping previous log on startup) and error diagnostics.

use anyhow::{Context, Result};
use flate2::write::DeflateEncoder;
use flate2::{Compression, Crc};
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_LOG_LINES: usize = 2000;
const DEFAULT_LOG_PATH: &str = "logs/kinara.log";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LogLevel {
    Debug,
    Info,
    Warn,
    Error,
}

impl LogLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Debug => "DEBUG",
            Self::Info => "INFO",
            Self::Warn => "WARN",
            Self::Error => "ERROR",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ErrorReport {
    pub summary: String,
    pub details: String,
    pub hint: Option<&'static str>,
}

struct LogState {
    lines: VecDeque<String>,
    file: Option<BufWriter<File>>,
    file_path: Option<PathBuf>,
}

impl Default for LogState {
    fn default() -> Self {
        Self {
            lines: VecDeque::with_capacity(256),
            file: None,
            file_path: None,
        }
    }
}

static STATE: OnceLock<Mutex<LogState>> = OnceLock::new();
static VERBOSE: AtomicBool = AtomicBool::new(false);

fn state() -> &'static Mutex<LogState> {
    STATE.get_or_init(|| Mutex::new(LogState::default()))
}

fn utc_ymdhms(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let rem = (secs % 86_400) as u32;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = y + i64::from(m <= 2);
    (year, m, d, rem / 3600, (rem % 3600) / 60, rem % 60)
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn timestamp_hms() -> String {
    let (_, _, _, h, m, s) = utc_ymdhms(now_secs());
    format!("{h:02}:{m:02}:{s:02}")
}

fn write_single_file_zip(zip_path: &Path, entry_name: &str, data: &[u8]) -> Result<()> {
    let mut crc = Crc::new();
    crc.update(data);
    let crc32 = crc.sum();

    let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
    enc.write_all(data)?;
    let compressed = enc.finish()?;

    let name = entry_name.as_bytes();
    let name_len = u16::try_from(name.len()).context("Log entry name too long for zip")?;
    let comp_len = u32::try_from(compressed.len()).context("Compressed log too large for zip")?;
    let raw_len = u32::try_from(data.len()).context("Log file too large for zip")?;

    let mut out = Vec::with_capacity(30 + name.len() + compressed.len() + 46 + name.len() + 22);
    // Local file header (method 8 = deflate, DOS date 2022-01-01 = 0x5421)
    out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&8u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0x5421u16.to_le_bytes());
    out.extend_from_slice(&crc32.to_le_bytes());
    out.extend_from_slice(&comp_len.to_le_bytes());
    out.extend_from_slice(&raw_len.to_le_bytes());
    out.extend_from_slice(&name_len.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(name);
    out.extend_from_slice(&compressed);

    let cd_offset = out.len() as u32;
    out.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&8u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0x5421u16.to_le_bytes());
    out.extend_from_slice(&crc32.to_le_bytes());
    out.extend_from_slice(&comp_len.to_le_bytes());
    out.extend_from_slice(&raw_len.to_le_bytes());
    out.extend_from_slice(&name_len.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(name);

    let cd_size = (out.len() as u32) - cd_offset;
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());

    fs::write(zip_path, out).with_context(|| format!("Failed to write zip {zip_path:?}"))
}

fn archive_previous_log(path: &Path) -> Result<Option<PathBuf>> {
    let Ok(meta) = fs::metadata(path) else {
        return Ok(None);
    };
    if meta.len() == 0 {
        return Ok(None);
    }
    let data = fs::read(path).with_context(|| format!("Failed to read previous log {path:?}"))?;
    let stamp_secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or_else(now_secs);
    let (y, mo, d, h, mi, s) = utc_ymdhms(stamp_secs);
    let stem = path.file_stem().and_then(|v| v.to_str()).unwrap_or("kinara");
    let entry = path
        .file_name()
        .and_then(|v| v.to_str())
        .unwrap_or("kinara.log");
    let parent = path.parent().unwrap_or_else(|| Path::new("."));

    let mut zip_path = parent.join(format!("{stem}-{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}.zip"));
    let mut suffix = 1u32;
    while zip_path.exists() {
        zip_path =
            parent.join(format!("{stem}-{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}-{suffix}.zip"));
        suffix += 1;
    }
    write_single_file_zip(&zip_path, entry, &data)?;
    let _ = fs::remove_file(path);
    Ok(Some(zip_path))
}

/// Starts a fresh log file (default `logs/kinara.log`), zipping any non-empty previous log first.
pub fn init(log_file: Option<&Path>, verbose: bool) -> Result<()> {
    VERBOSE.store(verbose, Ordering::Relaxed);
    let path = log_file.unwrap_or_else(|| Path::new(DEFAULT_LOG_PATH));
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create log directory {parent:?}"))?;
    }
    let archived = archive_previous_log(path).ok().flatten();
    let file = File::create(path).with_context(|| format!("Failed to create log file {path:?}"))?;

    {
        let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
        guard.file = Some(BufWriter::new(file));
        guard.file_path = Some(path.to_path_buf());
    }

    info(
        "kinara",
        &format!("Session started (v{})", env!("CARGO_PKG_VERSION")),
    );
    if let Some(zip) = archived {
        info("kinara", &format!("Archived previous log -> {}", zip.display()));
    }
    Ok(())
}

pub fn log(level: LogLevel, target: &str, message: &str) {
    let trimmed = message.trim_end_matches(['\r', '\n']);
    if trimmed.is_empty() {
        return;
    }
    let line = format!("[{}] [{}] [{}] {}", timestamp_hms(), level.as_str(), target, trimmed);
    if level >= LogLevel::Warn || VERBOSE.load(Ordering::Relaxed) {
        eprintln!("{line}");
    }
    let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
    if guard.lines.len() >= MAX_LOG_LINES {
        guard.lines.pop_front();
    }
    guard.lines.push_back(line.clone());
    if let Some(ref mut writer) = guard.file {
        let _ = writeln!(writer, "{line}");
        let _ = writer.flush();
    }
}

pub fn debug(target: &str, message: &str) {
    if VERBOSE.load(Ordering::Relaxed) {
        log(LogLevel::Debug, target, message);
    }
}

pub fn info(target: &str, message: &str) {
    log(LogLevel::Info, target, message);
}

pub fn warn(target: &str, message: &str) {
    log(LogLevel::Warn, target, message);
}

pub fn error(target: &str, message: &str) {
    log(LogLevel::Error, target, message);
}

/// Maps an error chain to a user-friendly summary and probable cause/fix hint.
pub fn describe_error(err: &anyhow::Error) -> ErrorReport {
    let summary = err.to_string();
    let details = format!("{err:#}");
    let low = details.to_ascii_lowercase();

    const HINTS: &[(&[&str], &str)] = &[
        (
            &["kinara_python", "setup-hmr", "kinara_pear_engine_dir", "hmr_worker"],
            "HMR needs Python + PyTorch/CUDA and a PEAR checkout (KINARA_PYTHON is an env var, not a package to install). Run `kinara setup-hmr` for venv-base and set KINARA_PEAR_ENGINE_DIR, or switch Backend to rtmpose/mediapipe (no Python needed).",
        ),
        (
            &["dshow", "v4l2", "camera", "/dev/video", "webcam"],
            "Camera could not be opened. Check OS camera permissions, close other apps using the camera, or try `camera:0`.",
        ),
        (
            &["ffmpeg", "ffprobe", "failed to decode", "failed to spawn ffmpeg"],
            "FFmpeg failed or is missing. Ensure ffmpeg.exe is next to kinara.exe or on PATH, and verify the media file is valid.",
        ),
        (
            &["directml", "cuda", "execution provider", "ort::", "onnxruntime", "onnx"],
            "ONNX accelerator initialization failed. Switch Device to `cpu` or update your GPU drivers.",
        ),
        (
            &["sha256", "download", "huggingface", "invoke-webrequest", "curl", "corrupt"],
            "Model download or integrity check failed. Check your internet connection/firewall or run `kinara fetch-models`.",
        ),
        (
            &["already exists", "--overwrite", "choose a new path"],
            "Output file already exists. Pick a new output path or pass `--overwrite`.",
        ),
        (
            &["permission denied", "access is denied", "being used by another process"],
            "File is locked or lacks write permission. Close any app using it or pick a writable folder.",
        ),
        (
            &["address already in use", "49168", "tcp", "bind"],
            "Blender stream port is busy or blocked. Close any other Kinara stream or change the port.",
        ),
        (
            &["cannot find the path", "no such file", "does not exist", "missing"],
            "A required file or path was not found. Double-check the input path and extension.",
        ),
    ];

    let hint = HINTS
        .iter()
        .find(|(keys, _)| keys.iter().any(|k| low.contains(k)))
        .map(|(_, msg)| *msg);

    ErrorReport {
        summary,
        details,
        hint,
    }
}

/// Logs an error chain with its hint and returns the structured report for UI/CLI display.
pub fn report_error(target: &str, err: &anyhow::Error) -> ErrorReport {
    let report = describe_error(err);
    error(target, &report.details);
    if let Some(hint) = report.hint {
        warn(target, &format!("Hint: {hint}"));
    }
    report
}

pub fn recent_logs() -> Vec<String> {
    state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .lines
        .iter()
        .cloned()
        .collect()
}

pub fn clear() {
    state().lock().unwrap_or_else(|e| e.into_inner()).lines.clear();
}

pub fn log_file_path() -> Option<PathBuf> {
    state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .file_path
        .clone()
}

pub fn export_logs(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create log directory {parent:?}"))?;
    }
    let lines = recent_logs();
    let mut out = lines.join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    fs::write(path, out).with_context(|| format!("Failed to write logs to {path:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_rotates_to_zip_on_next_init_and_describes_errors() {
        let dir = std::env::temp_dir().join(format!("kinara_log_rot_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let file = dir.join("kinara.log");

        init(Some(&file), false).unwrap();
        info("test", "first runtime line");
        assert!(file.is_file());

        // Next runtime zips previous log and starts a fresh file.
        init(Some(&file), false).unwrap();
        let zips: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("zip"))
            .collect();
        assert_eq!(zips.len(), 1);
        let zip_bytes = fs::read(&zips[0]).unwrap();
        assert_eq!(&zip_bytes[..4], b"PK\x03\x04");
        let fresh = fs::read_to_string(&file).unwrap();
        assert!(!fresh.contains("first runtime line"));
        assert!(fresh.contains("Session started"));

        let err = anyhow::anyhow!("Failed to spawn FFmpeg for clip.mp4");
        let report = describe_error(&err);
        assert!(report.hint.is_some_and(|h| h.contains("FFmpeg")));

        // Detach file handle before cleanup on Windows.
        {
            let mut g = state().lock().unwrap();
            g.file = None;
            g.file_path = None;
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
