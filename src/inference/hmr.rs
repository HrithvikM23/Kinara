//! Thin PyTorch HMR subprocess IPC bridge (`tools/hmr_worker.py`).

use anyhow::{bail, Context, Result};
use glam::{Mat3, Vec3};
use image::RgbImage;
use serde::Deserialize;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::skeleton::{MixamoRig, PoseFrame, BONE_COUNT};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HmrModel {
    Pear,
    Exmr,
    FlowHmr,
    Gvhmr,
    Gemx,
    PromptHmr,
}

impl HmrModel {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pear" => Ok(Self::Pear),
            "exmr" => Ok(Self::Exmr),
            "flowhmr" | "flow" => Ok(Self::FlowHmr),
            "gvhmr" => Ok(Self::Gvhmr),
            "gemx" | "gem-x" => Ok(Self::Gemx),
            "prompthmr" | "prompt" => Ok(Self::PromptHmr),
            other => bail!(
                "Unknown HMR model '{other}'. Expected: pear, exmr, flowhmr, gvhmr, gemx, prompthmr"
            ),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pear => "pear",
            Self::Exmr => "exmr",
            Self::FlowHmr => "flowhmr",
            Self::Gvhmr => "gvhmr",
            Self::Gemx => "gemx",
            Self::PromptHmr => "prompthmr",
        }
    }
}

#[derive(Deserialize)]
struct WorkerHandshake {
    ready: bool,
    #[serde(default)]
    error: String,
}

pub struct HmrIpcClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl HmrIpcClient {
    pub fn spawn(model: HmrModel, device: &str, self_test: bool) -> Result<Self> {
        let py = find_python_exe();
        let script = Path::new("tools/hmr_worker.py");
        if !script.exists() {
            bail!("HMR IPC worker script missing at {:?}", script);
        }
        let mut cmd = Command::new(&py);
        cmd.arg(script)
            .args(["--model", model.as_str(), "--device", device])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if self_test {
            cmd.arg("--protocol-self-test");
        }
        let mut child = ChildGuard(Some(
            cmd.spawn()
                .with_context(|| format!("Failed to spawn HMR worker via {py}"))?,
        ));
        let c_ref = child.0.as_mut().unwrap();
        let stdin = c_ref.stdin.take().context("Missing worker stdin")?;
        let mut stdout = BufReader::new(c_ref.stdout.take().context("Missing worker stdout")?);

        let mut line = String::new();
        stdout
            .read_line(&mut line)
            .context("Failed waiting for HMR worker handshake")?;
        let hs: WorkerHandshake = serde_json::from_str(line.trim())
            .with_context(|| format!("Invalid HMR worker handshake JSON: {line:?}"))?;
        if !hs.ready {
            bail!("HMR worker failed to initialize: {}", hs.error);
        }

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
        self.stdin.write_all(&w.to_le_bytes())?;
        self.stdin.write_all(&h.to_le_bytes())?;
        self.stdin.write_all(&timestamp.to_le_bytes())?;
        self.stdin.write_all(img.as_raw())?;
        self.stdin.flush()?;

        // Response packet: 2B "KP" + u32 status + f64 ts + f32 conf + 3 f32 root + 52*9 f32 row-major rot
        let mut buf = vec![0u8; KP_RECORD_BYTES];
        self.stdout
            .read_exact(&mut buf)
            .context("HMR worker disconnected while sending pose")?;
        parse_kp_record(&buf, rig, frame_index)
    }
}

/// HMR IPC protocol emits the 52 body + hand SMPL-X bones (face bones 52..152 stay identity).
const HMR_BONE_COUNT: usize = 52;
const KP_RECORD_BYTES: usize = 2 + 4 + 8 + 4 + 12 + HMR_BONE_COUNT * 36;

fn parse_kp_record(buf: &[u8], rig: &MixamoRig, frame_index: usize) -> Result<PoseFrame> {
    if buf.len() < KP_RECORD_BYTES || &buf[0..2] != b"KP" {
        bail!("Corrupted HMR worker magic bytes");
    }
    let status = u32::from_le_bytes(buf[2..6].try_into().unwrap());
    if status == 0 {
        bail!("HMR worker signaled inference error");
    }
    let ts = f64::from_le_bytes(buf[6..14].try_into().unwrap());
    let conf = f32::from_le_bytes(buf[14..18].try_into().unwrap());
    let rx = f32::from_le_bytes(buf[18..22].try_into().unwrap());
    let ry = f32::from_le_bytes(buf[22..26].try_into().unwrap());
    let rz = f32::from_le_bytes(buf[26..30].try_into().unwrap());
    let root_pos = Vec3::new(rx, ry, rz);

    let mut local_rotations = [Mat3::IDENTITY; BONE_COUNT];
    let base = 30usize;
    for (j, slot) in local_rotations[..HMR_BONE_COUNT].iter_mut().enumerate() {
        let mut row_major = [0.0_f32; 9];
        for (k, val) in row_major.iter_mut().enumerate() {
            let off = base + (j * 9 + k) * 4;
            *val = f32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        }
        *slot = Mat3::from_cols(
            Vec3::new(row_major[0], row_major[3], row_major[6]),
            Vec3::new(row_major[1], row_major[4], row_major[7]),
            Vec3::new(row_major[2], row_major[5], row_major[8]),
        );
    }

    let (world_positions, world_rotations) = rig.fk(root_pos, &local_rotations);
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

/// Runs sequence-level HMR inference over an entire video clip via `tools/hmr_worker.py --batch-video`.
pub fn infer_video_batch(
    model: HmrModel,
    device: &str,
    video_path: &Path,
    rig: &MixamoRig,
) -> Result<Vec<PoseFrame>> {
    let py = find_python_exe();
    let script = Path::new("tools/hmr_worker.py");
    if !script.exists() {
        bail!("HMR IPC worker script missing at {:?}", script);
    }
    let mut child = ChildGuard(Some(
        Command::new(&py)
            .arg(script)
            .args(["--model", model.as_str(), "--device", device, "--batch-video"])
            .arg(video_path)
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("Failed to spawn batch HMR worker via {py}"))?,
    ));
    let mut stdout = BufReader::new(
        child
            .0
            .as_mut()
            .unwrap()
            .stdout
            .take()
            .context("Missing worker stdout")?,
    );
    let mut line = String::new();
    stdout.read_line(&mut line).context("Failed waiting for batch HMR handshake")?;
    let hs: WorkerHandshake = serde_json::from_str(line.trim())
        .with_context(|| format!("Invalid HMR worker handshake JSON: {line:?}"))?;
    if !hs.ready {
        bail!("HMR worker failed to initialize: {}", hs.error);
    }
    let mut frames = Vec::new();
    let mut buf = vec![0u8; KP_RECORD_BYTES];
    let mut idx = 0usize;
    loop {
        match stdout.read_exact(&mut buf[..1]) {
            Ok(()) => {
                stdout.read_exact(&mut buf[1..])?;
                frames.push(parse_kp_record(&buf, rig, idx)?);
                idx += 1;
            }
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        }
    }
    let status = child.0.take().unwrap().wait()?;
    if !status.success() {
        bail!("Batch HMR worker exited with status {status}");
    }
    Ok(frames)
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
pub fn fetch_hmr_weights(model: HmrModel) -> Result<()> {
    let py = find_python_exe();
    let script = Path::new("tools/hmr_worker.py");
    if !script.exists() {
        bail!("HMR worker script missing at {:?}", script);
    }
    let status = Command::new(&py)
        .arg(script)
        .args(["--model", model.as_str(), "--fetch-hmr"])
        .status()
        .with_context(|| format!("Failed to invoke {py} for HMR asset download"))?;
    if !status.success() {
        bail!("HMR checkpoint download failed with status {status}");
    }
    Ok(())
}

fn find_python_exe() -> String {
    if let Ok(p) = std::env::var("KINARA_PYTHON") {
        if Path::new(&p).exists() {
            return p;
        }
    }
    for candidate in [
        "venv-base/Scripts/python.exe",
        "../venv-base/Scripts/python.exe",
        "../../venv-base/Scripts/python.exe",
        "venv-base/bin/python",
        "../venv-base/bin/python",
        "../../venv-base/bin/python",
    ] {
        if Path::new(candidate).exists() {
            return candidate.to_string();
        }
    }
    "python".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hmr_worker_ipc_binary_roundtrip() {
        let mut client = HmrIpcClient::spawn(HmrModel::Pear, "cpu", true)
            .expect("spawn hmr_worker.py self-test");
        let rig = MixamoRig::default();
        let img = RgbImage::new(64, 64);
        let frame = client.infer_frame(&img, &rig, 0, 1.0).unwrap();
        assert!((frame.timestamp - 1.0).abs() < 1e-6);
        assert!((frame.local_rotations[16].determinant() - 1.0).abs() < 1e-4);
        // Self-test rotates left upper arm (bone 16) by angle = 0.5 rad
        assert!(frame.local_rotations[16].x_axis.y.abs() > 0.4);
    }
}
