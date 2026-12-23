//! Thin PyTorch HMR subprocess IPC bridge (`tools/hmr_worker.py`).

use anyhow::{bail, Context, Result};
use glam::{Mat3, Quat, Vec3};
use crate::video::RgbImage;
use serde::Deserialize;
use std::ffi::OsString;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::skeleton::{bone, MixamoRig, PoseFrame, BONE_COUNT};

const HMR_MODEL: &str = "pear";
const PEAR_ENGINE_FILES: &[&str] = &[
    "models/pipeline/ehm_pipeline.py",
    "models/smplx/smplx_head.py",
    "configs/infer.yaml",
    "assets/SMPLX/smpl_mean_params.npz",
];

fn pear_candidate_dir(explicit: Option<OsString>) -> std::path::PathBuf {
    explicit
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| super::resolve_bundled_path("tools/pear_engine"))
        .unwrap_or_else(|| std::path::PathBuf::from("tools/pear_engine"))
}

/// Validates that a PEAR checkout exists with all required source and SMPL-X files.
pub fn validate_pear_engine_in(dir: &Path) -> Result<()> {
    let missing: Vec<&str> = PEAR_ENGINE_FILES
        .iter()
        .copied()
        .filter(|rel| !dir.join(rel).is_file())
        .collect();
    if !missing.is_empty() {
        bail!(
            "PEAR engine is not configured at {:?} (missing {}). Clone https://github.com/Pixel-Talk/PEAR with SMPL-X assets and set KINARA_PEAR_ENGINE_DIR, or switch Backend to rtmpose/mediapipe (no Python or PEAR needed).",
            dir,
            missing.join(", "),
        );
    }
    Ok(())
}

/// Validates the active `KINARA_PEAR_ENGINE_DIR` or bundled `tools/pear_engine` directory.
pub fn validate_pear_engine() -> Result<std::path::PathBuf> {
    let dir = pear_candidate_dir(std::env::var_os("KINARA_PEAR_ENGINE_DIR"));
    validate_pear_engine_in(&dir)?;
    Ok(dir)
}

/// Returns `true` when an external or bundled PEAR checkout has all required files.
pub fn is_pear_configured() -> bool {
    validate_pear_engine().is_ok()
}

pub fn validate_hmr_model(s: &str) -> Result<()> {
    let low = s.trim().to_ascii_lowercase();
    anyhow::ensure!(low == HMR_MODEL, "Unknown HMR model '{low}'. Expected: {HMR_MODEL}");
    Ok(())
}

#[derive(Deserialize)]
struct WorkerHandshake {
    ready: bool,
    #[serde(default)]
    error: String,
}

pub struct HmrIpcClient {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

fn resolve_hmr_script() -> Result<std::path::PathBuf> {
    super::resolve_bundled_path("tools/hmr_worker.py")
        .filter(|p| p.is_file())
        .context("HMR IPC worker script missing: expected tools/hmr_worker.py in the working directory or next to the Kinara installation")
}

fn read_handshake(
    stdout: &mut impl BufRead,
    py: &std::ffi::OsStr,
    script: &Path,
) -> Result<()> {
    let mut line = String::new();
    let context = || format!("HMR '{HMR_MODEL}' via {py:?} ({script:?})");
    if stdout
        .read_line(&mut line)
        .with_context(|| format!("Failed waiting for {} startup handshake", context()))?
        == 0
    {
        bail!(
            "{} exited before its startup handshake. Check worker stderr and KINARA_PYTHON.",
            context()
        );
    }
    let handshake: WorkerHandshake = serde_json::from_str(line.trim()).with_context(|| {
        format!(
            "{} returned an invalid startup handshake: {line:?}",
            context()
        )
    })?;
    if !handshake.ready {
        bail!("{} failed to initialize: {}", context(), handshake.error);
    }
    Ok(())
}

fn spawn_stderr_drain(stderr: Option<std::process::ChildStderr>) {
    if let Some(err) = stderr {
        std::thread::spawn(move || {
            let reader = BufReader::new(err);
            for line in reader.lines().map_while(Result::ok) {
                crate::logging::warn("hmr_worker", &line);
            }
        });
    }
}

impl HmrIpcClient {
    pub fn spawn(device: &str, self_test: bool) -> Result<Self> {
        Self::spawn_with_model_dir(device, self_test, Path::new("models"))
    }

    pub(crate) fn spawn_with_model_dir(
        device: &str,
        self_test: bool,
        model_dir: &Path,
    ) -> Result<Self> {
        let script = resolve_hmr_script()?;
        if !self_test {
            validate_pear_engine()?;
        }
        let py = find_python_exe();
        if !self_test {
            validate_hmr_environment(&py)?;
        }
        let mut cmd = Command::new(&py);
        cmd.arg(&script)
            .args(["--model", HMR_MODEL, "--device", device])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if model_dir != Path::new("models") {
            cmd.env("KINARA_HMR_MODEL_DIR", model_dir);
        }
        if self_test {
            cmd.arg("--protocol-self-test");
        }
        super::configure_no_window(&mut cmd);
        let mut child = ChildGuard(Some(cmd.spawn().with_context(|| {
            format!("Failed to launch HMR via {py:?}; run `kinara setup-hmr` or set env var KINARA_PYTHON to your Python executable")
        })?));
        let c_ref = child.0.as_mut().unwrap();
        let stdin = BufWriter::with_capacity(
            256 * 1024,
            c_ref.stdin.take().context("Missing worker stdin")?,
        );
        let mut stdout = BufReader::new(c_ref.stdout.take().context("Missing worker stdout")?);
        spawn_stderr_drain(c_ref.stderr.take());

        read_handshake(&mut stdout, &py, &script)?;

        Ok(Self {
            child: child.0.take().unwrap(),
            stdin,
            stdout,
        })
    }

    pub fn infer_frame(
        &mut self,
        img: &RgbImage,
        rig: &MixamoRig,
        frame_index: usize,
        timestamp: f64,
    ) -> Result<PoseFrame> {
        let (w, h) = img.dimensions();
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&w.to_le_bytes());
        hdr[4..8].copy_from_slice(&h.to_le_bytes());
        hdr[8..16].copy_from_slice(&timestamp.to_le_bytes());
        self.stdin.write_all(&hdr)?;
        self.stdin.write_all(img.as_raw())?;
        self.stdin.flush()?;

        // Response packet: 2B "KP" + u32 status + f64 ts + f32 conf + 3 f32 root + 52*9 f32 row-major rot
        let mut buf = [0u8; KP_RECORD_BYTES];
        self.stdout
            .read_exact(&mut buf)
            .context("HMR worker disconnected while sending pose")?;
        parse_kp_record(&buf, rig, frame_index)
    }
}

/// HMR IPC protocol emits 52 SMPL-X body + hand rotations mapped onto the 54 Auto-Rig Pro body/hand bones.
const HMR_BONE_COUNT: usize = 52;
const KP_RECORD_BYTES: usize = 2 + 4 + 8 + 4 + 12 + HMR_BONE_COUNT * 36;

/// Splits an orthogonal rotation half-way (`sqrt`) along its geodesic from identity.
fn half_rot(rot: Mat3) -> Mat3 {
    let mut q = Quat::from_mat3(&rot).normalize();
    if q.w < 0.0 {
        q = -q;
    }
    Mat3::from_quat(Quat::IDENTITY.slerp(q, 0.5))
}

fn parse_kp_record(buf: &[u8], rig: &MixamoRig, frame_index: usize) -> Result<PoseFrame> {
    if buf.len() != KP_RECORD_BYTES || &buf[0..2] != b"KP" {
        bail!("Corrupted HMR worker magic bytes");
    }
    let status = u32::from_le_bytes(buf[2..6].try_into().unwrap());
    if status != 1 {
        bail!("HMR worker signaled inference error (status {status})");
    }
    let ts = f64::from_le_bytes(buf[6..14].try_into().unwrap());
    let conf = f32::from_le_bytes(buf[14..18].try_into().unwrap());
    let rx = f32::from_le_bytes(buf[18..22].try_into().unwrap());
    let ry = f32::from_le_bytes(buf[22..26].try_into().unwrap());
    let rz = f32::from_le_bytes(buf[26..30].try_into().unwrap());
    let root_pos = Vec3::new(rx, ry, rz);
    if !ts.is_finite() || !(0.0..=1.0).contains(&conf) || !root_pos.is_finite() {
        bail!("Invalid HMR pose timestamp, confidence, or root position");
    }

    let mut smplx = [Mat3::IDENTITY; HMR_BONE_COUNT];
    let base = 30usize;
    for (j, slot) in smplx.iter_mut().enumerate() {
        let mut row_major = [0.0_f32; 9];
        for (k, val) in row_major.iter_mut().enumerate() {
            let off = base + (j * 9 + k) * 4;
            *val = f32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
            if !val.is_finite() {
                bail!("Non-finite HMR rotation for bone {j}");
            }
        }
        *slot = Mat3::from_cols(
            Vec3::new(row_major[0], row_major[3], row_major[6]),
            Vec3::new(row_major[1], row_major[4], row_major[7]),
            Vec3::new(row_major[2], row_major[5], row_major[8]),
        );
    }

    let mut local_rotations = [Mat3::IDENTITY; BONE_COUNT];
    // Map SMPL-X pelvis, legs, and spine1 directly; distribute spine2/spine3 across spine_02..05.x
    // so the cumulative thorax orientation matches `smplx[3] * smplx[6] * smplx[9]`.
    let spine2_half = half_rot(smplx[6]);
    let spine3_half = half_rot(smplx[9]);
    for (dst, src) in [
        (bone::ROOT, smplx[0]),
        (bone::L_THIGH, smplx[1]),
        (bone::R_THIGH, smplx[2]),
        (bone::SPINE1, smplx[3]),
        (bone::L_LEG, smplx[4]),
        (bone::R_LEG, smplx[5]),
        (bone::SPINE2, spine2_half),
        (bone::L_FOOT, smplx[7]),
        (bone::R_FOOT, smplx[8]),
        (bone::SPINE3, spine2_half),
        (bone::L_TOE, smplx[10]),
        (bone::R_TOE, smplx[11]),
        (bone::SPINE4, spine3_half),
        (bone::SPINE5, spine3_half),
        (bone::NECK, smplx[12]),
        (bone::L_SHOULDER, smplx[13]),
        (bone::R_SHOULDER, smplx[14]),
        (bone::HEAD, smplx[15]),
        (bone::L_ARM, smplx[16]),
        (bone::R_ARM, smplx[17]),
        (bone::L_FOREARM, smplx[18]),
        (bone::R_FOREARM, smplx[19]),
        (bone::L_HAND, smplx[20]),
        (bone::R_HAND, smplx[21]),
    ] {
        local_rotations[dst] = src;
    }
    local_rotations[bone::L_FINGERS..bone::R_FINGERS].copy_from_slice(&smplx[22..37]);
    local_rotations[bone::R_FINGERS..bone::FACE_START].copy_from_slice(&smplx[37..52]);

    let (mut world_positions, mut world_rotations) = rig.fk(root_pos, &local_rotations);
    let sole_offsets = rig.sole_offsets();
    let left_heel_y =
        world_positions[bone::L_FOOT].y + (world_rotations[bone::L_FOOT] * sole_offsets[0]).y;
    let right_heel_y =
        world_positions[bone::R_FOOT].y + (world_rotations[bone::R_FOOT] * sole_offsets[1]).y;
    let min_sole_y = left_heel_y
        .min(right_heel_y)
        .min(world_positions[bone::L_TOE].y)
        .min(world_positions[bone::R_TOE].y);
    let mut root_pos = root_pos;
    if min_sole_y.is_finite() && min_sole_y.abs() > 1e-4 {
        root_pos.y =
            (root_pos.y - min_sole_y).clamp(0.35 * rig.scale, rig.rest[0].y + 0.25 * rig.scale);
        let (grounded_pos, grounded_rot) = rig.fk(root_pos, &local_rotations);
        world_positions = grounded_pos;
        world_rotations = grounded_rot;
    }
    Ok(PoseFrame {
        frame_index,
        timestamp: ts,
        root_pos,
        local_rotations,
        world_rotations,
        world_positions,
        confidence: conf,
        face_landmarks: None,
        face_blendshapes: None,
    })
}

struct ChildGuard(Option<Child>);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for HmrIpcClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Fetches open-weight PyTorch HMR checkpoints into `models/` using `tools/hmr_worker.py --fetch-hmr`.
pub fn fetch_hmr_weights(model: &str) -> Result<()> {
    fetch_hmr_weights_in(model, Path::new("models"))
}

pub fn fetch_hmr_weights_in(model: &str, model_dir: &Path) -> Result<()> {
    validate_hmr_model(model)?;
    let py = find_python_exe();
    let script = resolve_hmr_script()?;
    validate_hmr_environment(&py)?;
    let mut cmd = Command::new(&py);
    cmd.arg(&script)
        .args(["--model", HMR_MODEL, "--fetch-hmr"]);
    if model_dir != Path::new("models") {
        cmd.env("KINARA_HMR_MODEL_DIR", model_dir);
    }
    super::configure_no_window(&mut cmd);
    let output = cmd.output().with_context(|| {
        format!("Failed to invoke {py:?} for HMR asset download; check Python / env var KINARA_PYTHON")
    })?;
    print!("{}", String::from_utf8_lossy(&output.stdout));
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        bail!(
            "HMR '{HMR_MODEL}' checkpoint fetch failed ({}): {}",
            output.status,
            stderr.trim()
        );
    }
    eprint!("{stderr}");
    Ok(())
}

/// Validates that the selected Python interpreter can import core HMR dependencies.
pub fn validate_hmr_environment(py: &std::ffi::OsStr) -> Result<()> {
    let mut cmd = Command::new(py);
    cmd.args([
        "-c",
        "import numpy, torch, torchvision, cv2, omegaconf, yaml, ultralytics",
    ]);
    super::configure_no_window(&mut cmd);
    let out = cmd.output().with_context(|| {
        format!(
            "Failed to launch Python interpreter {py:?}; run `kinara setup-hmr` or set env var KINARA_PYTHON to your Python executable"
        )
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!(
            "Python environment {py:?} is missing HMR dependencies ({}). Run `kinara setup-hmr` or set env var KINARA_PYTHON (optional; rtmpose/mediapipe need no Python).",
            stderr.lines().last().unwrap_or("import check failed").trim()
        );
    }
    Ok(())
}

fn hmr_python_deps() -> Vec<&'static str> {
    let manifest = include_str!("../../Cargo.toml");
    let Some(sec) = manifest.split("[package.metadata.hmr]").nth(1) else {
        return Vec::new();
    };
    let Some(arr) = sec.split('[').nth(1).and_then(|s| s.split(']').next()) else {
        return Vec::new();
    };
    arr.lines()
        .filter_map(|l| l.trim().trim_end_matches(',').strip_prefix('"')?.strip_suffix('"'))
        .collect()
}

fn has_nvidia_gpu() -> bool {
    let mut cmd = Command::new("nvidia-smi");
    super::configure_no_window(&mut cmd);
    cmd.output().is_ok_and(|o| o.status.success())
}

/// Creates a `venv-base` virtual environment and installs HMR Python deps from `Cargo.toml`.
pub fn setup_hmr_venv(venv_dir: &Path, cuda: Option<&str>) -> Result<()> {
    let deps = hmr_python_deps();
    anyhow::ensure!(!deps.is_empty(), "No [package.metadata.hmr] Python deps found in Cargo.toml");
    if !venv_dir.exists() {
        let base_py = std::env::var_os("KINARA_PYTHON").unwrap_or_else(|| "python".into());
        crate::logging::info("hmr_setup", &format!("Creating virtual environment at {venv_dir:?}..."));
        let status = Command::new(&base_py)
            .arg("-m")
            .arg("venv")
            .arg(venv_dir)
            .status()
            .with_context(|| format!("Failed to run {base_py:?} -m venv {venv_dir:?}"))?;
        if !status.success() {
            bail!("python -m venv {venv_dir:?} failed with {status}");
        }
    }
    let venv_py = if cfg!(windows) {
        venv_dir.join("Scripts").join("python.exe")
    } else {
        venv_dir.join("bin").join("python")
    };
    if !venv_py.is_file() {
        bail!("Expected Python executable missing at {venv_py:?}");
    }
    let detected_cuda = match cuda {
        Some(tag) => (!tag.eq_ignore_ascii_case("cpu")).then(|| tag.to_string()),
        None if has_nvidia_gpu() => Some("cu121".to_string()),
        None => None,
    };
    if let Some(tag) = detected_cuda {
        let index_url = format!("https://download.pytorch.org/whl/{tag}");
        crate::logging::info("hmr_setup", &format!("Installing PyTorch ({tag}) from {index_url}..."));
        let status = Command::new(&venv_py)
            .args(["-m", "pip", "install", "torch", "torchvision", "--index-url", &index_url])
            .status()
            .context("Failed to install CUDA PyTorch wheels")?;
        if !status.success() {
            bail!("CUDA PyTorch wheel installation failed with {status}");
        }
    }
    crate::logging::info("hmr_setup", "Installing HMR Python dependencies...");
    let status = Command::new(&venv_py)
        .args(["-m", "pip", "install"])
        .args(&deps)
        .status()
        .context("Failed to install HMR Python dependencies")?;
    if !status.success() {
        bail!("pip install failed with {status}");
    }
    if let Err(err) = validate_pear_engine() {
        crate::logging::warn(
            "hmr_setup",
            &format!("venv-base base packages installed, but HMR still needs external setup: {err}"),
        );
    }
    Ok(())
}

fn selected_python(explicit: Option<OsString>, virtual_env: Option<OsString>) -> Option<OsString> {
    explicit.or_else(|| {
        virtual_env.map(|root| {
            let path = if cfg!(windows) {
                "Scripts/python.exe"
            } else {
                "bin/python"
            };
            Path::new(&root).join(path).into_os_string()
        })
    })
}

fn find_python_exe() -> OsString {
    if let Some(python) = selected_python(
        std::env::var_os("KINARA_PYTHON"),
        std::env::var_os("VIRTUAL_ENV"),
    ) {
        // Explicit configuration is authoritative, including a command found via PATH.
        // Command::spawn reports the actual launch error if the selection is invalid.
        return python;
    }
    let rel_candidates = [
        "venv-base/Scripts/python.exe",
        "../venv-base/Scripts/python.exe",
        "../../venv-base/Scripts/python.exe",
        ".venv/Scripts/python.exe",
        "../.venv/Scripts/python.exe",
        "venv-base/bin/python",
        "../venv-base/bin/python",
        "../../venv-base/bin/python",
        ".venv/bin/python",
        "../.venv/bin/python",
    ];
    for candidate in rel_candidates {
        if Path::new(candidate).exists() {
            return candidate.into();
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        // Walk up exe dir, target/<profile>, target/, and repo root when running from cargo build.
        for base in exe.ancestors().skip(1).take(4) {
            for sub in [
                "venv-base/Scripts/python.exe",
                ".venv/Scripts/python.exe",
                "venv-base/bin/python",
                ".venv/bin/python",
            ] {
                let p = base.join(sub);
                if p.exists() {
                    return p.into_os_string();
                }
            }
        }
    }
    "python".into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_selection_prefers_explicit_then_activated_environment() {
        let explicit = OsString::from("missing-custom-python");
        let env = OsString::from("activated-venv");
        assert_eq!(
            selected_python(Some(explicit.clone()), Some(env.clone())),
            Some(explicit)
        );
        let python = selected_python(None, Some(env)).unwrap();
        assert!(Path::new(&python).ends_with(if cfg!(windows) {
            "activated-venv/Scripts/python.exe"
        } else {
            "activated-venv/bin/python"
        }));
        assert_eq!(selected_python(None, None), None);
    }

    #[test]
    fn test_hmr_worker_ipc_binary_roundtrip() {
        let mut client = HmrIpcClient::spawn("cpu", true)
            .expect("spawn hmr_worker.py self-test");
        let rig = MixamoRig::default();
        let img = RgbImage::new(64, 64);
        for (idx, ts) in [1.0, 2.0].into_iter().enumerate() {
            let frame = client.infer_frame(&img, &rig, idx, ts).unwrap();
            assert_eq!(frame.frame_index, idx);
            assert_eq!(frame.timestamp, ts);
            let expected_y = rig.rest[bone::ROOT].y - rig.rest[bone::L_TOE].y;
            assert!((frame.root_pos - Vec3::new(0.0, expected_y, 0.0)).length() < 1e-4);
            // Signed check detects accidentally interpreting row-major as column-major.
            let expected_arm = Mat3::from_rotation_z(ts as f32 * 0.5);
            assert!(frame.local_rotations[bone::L_ARM].abs_diff_eq(expected_arm, 1e-6));
            assert_eq!(frame.local_rotations[bone::R_ARM], Mat3::IDENTITY);
            assert_eq!(frame.local_rotations[bone::FACE_START], Mat3::IDENTITY);
        }
    }

    #[test]
    fn nonfinite_worker_rotation_is_rejected_before_fk() {
        let mut packet = [0; KP_RECORD_BYTES];
        packet[..2].copy_from_slice(b"KP");
        packet[2..6].copy_from_slice(&1_u32.to_le_bytes());
        packet[30..34].copy_from_slice(&f32::NAN.to_le_bytes());
        let Err(error) = parse_kp_record(&packet, &MixamoRig::default(), 0) else {
            panic!("non-finite rotation accepted");
        };
        assert!(error.to_string().contains("Non-finite HMR rotation"));
    }

    #[test]
    fn cargo_toml_hmr_deps_parse_cleanly() {
        let deps = hmr_python_deps();
        assert!(deps.iter().any(|d| d.starts_with("numpy")));
        assert!(deps.iter().any(|d| d.starts_with("torch")));
    }

    #[test]
    fn unsupported_hmr_model_is_rejected() {
        let Err(error) = validate_hmr_model("flowhmr") else {
            panic!("unsupported HMR model accepted");
        };
        assert!(error.to_string().contains("Unknown HMR model 'flowhmr'"));
    }

    #[test]
    fn validate_pear_engine_requires_all_upstream_files() {
        let tmp = std::env::temp_dir().join(format!("kinara_pear_check_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let err = validate_pear_engine_in(&tmp).unwrap_err();
        assert!(err.to_string().contains("KINARA_PEAR_ENGINE_DIR"));
        for rel in PEAR_ENGINE_FILES {
            let p = tmp.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, b"ok").unwrap();
        }
        validate_pear_engine_in(&tmp).unwrap();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
