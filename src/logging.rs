//! Lightweight in-memory + optional file log sink for CLI, UI, and subprocess diagnostics.

use anyhow::{Context, Result};
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_LOG_LINES: usize = 2000;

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

fn timestamp_hms() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let day = secs % 86_400;
    format!("{:02}:{:02}:{:02}", day / 3600, (day % 3600) / 60, day % 60)
}

/// Initializes optional file logging and verbose console output.
pub fn init(log_file: Option<&Path>, verbose: bool) -> Result<()> {
    VERBOSE.store(verbose, Ordering::Relaxed);
    let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(path) = log_file {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create log directory {parent:?}"))?;
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("Failed to open log file {path:?}"))?;
        guard.file = Some(BufWriter::new(file));
        guard.file_path = Some(path.to_path_buf());
    } else {
        guard.file = None;
        guard.file_path = None;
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
    let mut out = String::new();
    for line in &lines {
        out.push_str(line);
        out.push('\n');
    }
    fs::write(path, out).with_context(|| format!("Failed to write logs to {path:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_buffer_records_and_exports() {
        let dir = std::env::temp_dir().join(format!("kinara_log_test_{}", std::process::id()));
        let file = dir.join("test.log");
        init(Some(&file), false).unwrap();
        info("test", "hello log");
        warn("test", "warn log");
        let logs = recent_logs();
        assert!(logs.iter().any(|l| l.contains("[INFO] [test] hello log")));
        assert!(logs.iter().any(|l| l.contains("[WARN] [test] warn log")));
        let export_path = dir.join("exported.log");
        export_logs(&export_path).unwrap();
        let content = fs::read_to_string(&export_path).unwrap();
        assert!(content.contains("hello log"));
        let _ = init(None, false);
        let _ = fs::remove_dir_all(&dir);
    }
}
