//! ONNX model registry, JIT downloader, ORT session initialization, and image/tensor helpers.

use anyhow::{bail, Context, Result};
use image::RgbImage;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use crate::network::{hex_encode, Sha256};
use crate::skeleton::{BoundingBox, Point};

static ORT_ENV: OnceLock<std::result::Result<ort::environment::Environment, String>> =
    OnceLock::new();

fn shared_ort_env() -> Result<&'static ort::environment::Environment> {
    match ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("kinara-inference")
            .build()
            .map_err(|e| e.to_string())
    }) {
        Ok(env) => Ok(env),
        Err(msg) => bail!("Failed to initialize ONNX Runtime environment: {msg}"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionBackend {
    Auto,
    Cpu,
    Cuda,
    DirectMl,
}

impl ExecutionBackend {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Self::Auto,
            "cuda" | "gpu" | "tensorrt" => Self::Cuda,
            "directml" | "dml" => Self::DirectMl,
            _ => Self::Cpu,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelId {
    YoloxTinyHumanArt,
    YoloxCoco,
    RtmposeBody,
    RtmposeHand,
    RtmposeWholebody,
    MpPersonDet,
    MpPoseLite,
    MpPoseFull,
    MpPoseHeavy,
    MpPalmDet,
    MpHand,
    MpFaceDet,
    MpFaceMesh,
}

pub struct ModelSpec {
    pub filename: &'static str,
    pub url: &'static str,
    pub min_bytes: u64,
    pub sha256: &'static str,
}

pub const ALL_MODELS: [ModelId; 13] = [
    ModelId::YoloxTinyHumanArt,
    ModelId::YoloxCoco,
    ModelId::RtmposeBody,
    ModelId::RtmposeHand,
    ModelId::RtmposeWholebody,
    ModelId::MpPersonDet,
    ModelId::MpPoseLite,
    ModelId::MpPoseFull,
    ModelId::MpPoseHeavy,
    ModelId::MpPalmDet,
    ModelId::MpHand,
    ModelId::MpFaceDet,
    ModelId::MpFaceMesh,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelStatus {
    Ready(u64),
    Incomplete(u64),
    Missing,
}

/// Checks whether a model file is cached, incomplete (below `min_bytes`), or missing.
pub fn model_status(model_dir: &Path, id: ModelId) -> ModelStatus {
    let spec = model_spec(id);
    let target = model_dir.join(spec.filename);
    match fs::metadata(&target) {
        Ok(meta) if meta.is_file() && meta.len() >= spec.min_bytes => {
            ModelStatus::Ready(meta.len())
        }
        Ok(meta) if meta.is_file() => ModelStatus::Incomplete(meta.len()),
        _ => ModelStatus::Missing,
    }
}

/// Reports cache status for all registered ONNX models in `model_dir`.
pub fn all_model_statuses(model_dir: &Path) -> Vec<(&'static str, ModelStatus)> {
    ALL_MODELS
        .iter()
        .map(|&id| (model_spec(id).filename, model_status(model_dir, id)))
        .collect()
}

pub fn model_spec(id: ModelId) -> ModelSpec {
    match id {
        ModelId::YoloxTinyHumanArt => ModelSpec {
            filename: "yolox_tiny_humanart.onnx",
            url: "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
            min_bytes: 15_000_000,
            sha256: "ceb11c07298f95c50d7c5abeb906d03340c85f23aa79e3e66966e7fb6c307250",
        },
        ModelId::YoloxCoco => ModelSpec {
            filename: "yolox_coco_cv.onnx",
            url: "https://huggingface.co/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov.onnx",
            min_bytes: 30_000_000,
            sha256: "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        },
        ModelId::RtmposeBody => ModelSpec {
            filename: "rtmpose_m_body.onnx",
            url: "https://huggingface.co/bukuroo/RTMPose-ONNX/resolve/main/rtmpose-m.onnx",
            min_bytes: 50_000_000,
            sha256: "8ed9cd4724582d00e7978c297472365946277185ecc448d4ad47f4f376ae3208",
        },
        ModelId::RtmposeHand => ModelSpec {
            filename: "rtmpose_m_hand.onnx",
            url: "https://huggingface.co/bukuroo/RTMPose-ONNX/resolve/main/rtmpose-m-hand.onnx",
            min_bytes: 50_000_000,
            sha256: "39e858936bca0f94c09847d4e70b68a51d6c0adac61f36b457fcadb54621cd29",
        },
        ModelId::RtmposeWholebody => ModelSpec {
            filename: "rtmpose_m_wholebody.onnx",
            url: "https://huggingface.co/bukuroo/RTMPose-ONNX/resolve/main/rtmpose-m-wholebody.onnx",
            min_bytes: 65_000_000,
            sha256: "465259a2e6c0f434ec5a5097640d6a439106c423e942ddbab7c6eaa02cc00c8a",
        },
        ModelId::MpPersonDet => ModelSpec {
            filename: "mp_person_det.onnx",
            url: "https://huggingface.co/opencv/person_detection_mediapipe/resolve/main/person_detection_mediapipe_2023mar.onnx",
            min_bytes: 10_000_000,
            sha256: "47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f",
        },
        ModelId::MpPoseLite => ModelSpec {
            filename: "blaze_pose_lite.onnx",
            url: "https://huggingface.co/unity/inference-engine-blaze-pose/resolve/main/models/pose_landmarks_detector_lite.onnx",
            min_bytes: 4_000_000,
            sha256: "c9661bfb07f5baf0638cd67263d16b71d6512ae94908a069be0ade7f529b7248",
        },
        ModelId::MpPoseFull => ModelSpec {
            filename: "blaze_pose_full.onnx",
            url: "https://huggingface.co/unity/inference-engine-blaze-pose/resolve/main/models/pose_landmarks_detector_full.onnx",
            min_bytes: 10_000_000,
            sha256: "ae17ee8f076a5bbc28f65b939f46139c10f10c51ec4392a011e56d06d3f76c5d",
        },
        ModelId::MpPoseHeavy => ModelSpec {
            filename: "blaze_pose_heavy.onnx",
            url: "https://huggingface.co/unity/inference-engine-blaze-pose/resolve/main/models/pose_landmarks_detector_heavy.onnx",
            min_bytes: 45_000_000,
            sha256: "717c32b11d95e214612e2ff0edf825c38a8dd24c9b7c99f34f52f89431c68453",
        },
        ModelId::MpPalmDet => ModelSpec {
            filename: "mp_palm_det.onnx",
            url: "https://huggingface.co/opencv/palm_detection_mediapipe/resolve/main/palm_detection_mediapipe_2023feb.onnx",
            min_bytes: 3_000_000,
            sha256: "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c",
        },
        ModelId::MpHand => ModelSpec {
            filename: "mp_hand_cv.onnx",
            url: "https://huggingface.co/opencv/handpose_estimation_mediapipe/resolve/main/handpose_estimation_mediapipe_2023feb.onnx",
            min_bytes: 3_500_000,
            sha256: "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c",
        },
        ModelId::MpFaceDet => ModelSpec {
            filename: "mp_face_det.onnx",
            url: "https://huggingface.co/unity/inference-engine-blaze-face/resolve/main/models/blaze_face_short_range.onnx",
            min_bytes: 300_000,
            sha256: "587fa34c93de9a523e691669d2405671d67faad86e595e9a63c6d3db401f18f4",
        },
        ModelId::MpFaceMesh => ModelSpec {
            filename: "mp_face_mesh.onnx",
            url: "https://huggingface.co/astaileyyoung/FaceMeshONNX/resolve/main/mesh.onnx",
            min_bytes: 4_500_000,
            sha256: "c334c26b128dfc709da0f353c6157ac340b785f5f25cdab5dbea12bbea243172",
        },
    }
}

fn find_onnx_in_dir(dir: &Path) -> Option<PathBuf> {
    let mut fallback = None;
    for entry in fs::read_dir(dir).ok()?.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let p = entry.path();
        if kind.is_dir() {
            if let Some(hit) = find_onnx_in_dir(&p) {
                if hit.file_name().and_then(|n| n.to_str()) == Some("end2end.onnx") {
                    return Some(hit);
                }
                fallback = fallback.or(Some(hit));
            }
        } else if kind.is_file() && p.extension().and_then(|e| e.to_str()) == Some("onnx") {
            if p.file_name().and_then(|n| n.to_str()) == Some("end2end.onnx") {
                return Some(p);
            }
            fallback = fallback.or(Some(p));
        }
    }
    fallback
}

fn configure_no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

struct DownloadDir(PathBuf);

impl DownloadDir {
    fn create(parent: &Path) -> Result<Self> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        loop {
            let path = parent.join(format!(
                ".kinara-download-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(e)
                        .with_context(|| format!("Cannot create model staging directory {path:?}"))
                }
            }
        }
    }
}

impl Drop for DownloadDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)
        .with_context(|| format!("Failed to open {path:?} for SHA-256 verification"))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_encode(&hasher.finalize()))
}

fn verify_model_integrity(
    path: &Path,
    filename: &str,
    min_bytes: u64,
    expected_sha256: &str,
) -> Result<()> {
    let len = fs::metadata(path)?.len();
    anyhow::ensure!(
        len >= min_bytes,
        "Model {filename} is truncated ({len} bytes < expected {min_bytes} bytes)"
    );
    let got = sha256_file(path)?;
    anyhow::ensure!(
        got == expected_sha256,
        "SHA-256 mismatch for {filename}: got {got}, expected {expected_sha256}"
    );
    Ok(())
}

/// Ensures the requested ONNX model exists in the local cache, fetching and verifying it if needed.
pub fn ensure_model(model_dir: &Path, id: ModelId) -> Result<PathBuf> {
    let spec = model_spec(id);
    fs::create_dir_all(model_dir)?;
    let target = model_dir.join(spec.filename);
    anyhow::ensure!(
        !target.is_dir(),
        "Expected a model file but found a directory: {target:?}"
    );
    if fs::metadata(&target).is_ok_and(|m| m.is_file() && m.len() >= spec.min_bytes) {
        match verify_model_integrity(&target, spec.filename, spec.min_bytes, spec.sha256) {
            Ok(()) => return Ok(target),
            Err(err) => {
                eprintln!(
                    "[Kinara] Cached {} failed verification ({err}); re-fetching.",
                    spec.filename
                );
            }
        }
    }

    eprintln!("[Kinara] Fetching model {} -> {:?}", spec.filename, target);
    let staging = DownloadDir::create(model_dir)?;
    let is_zip = spec.url.ends_with(".zip");
    let downloaded = staging
        .0
        .join(if is_zip { "model.zip" } else { "model.onnx" });
    let curl = if cfg!(windows) { "curl.exe" } else { "curl" };
    let mut cmd = Command::new(curl);
    cmd.args([
        "-sSfL",
        "--connect-timeout",
        "30",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "-o",
    ])
    .arg(&downloaded)
    .arg(spec.url);
    configure_no_window(&mut cmd);
    let status = cmd
        .status()
        .with_context(|| format!("Failed to launch {curl} for {}", spec.url))?;
    anyhow::ensure!(
        status.success(),
        "Download failed ({status}) for {}",
        spec.url
    );

    let onnx = if is_zip {
        let extract_dir = staging.0.join("extracted");
        fs::create_dir(&extract_dir)?;
        let status = if cfg!(windows) {
            let mut tar = Command::new("tar");
            tar.arg("-xf").arg(&downloaded).arg("-C").arg(&extract_dir);
            configure_no_window(&mut tar);
            tar.status()
                .context("Failed to launch tar to extract ONNX archive")?
        } else {
            match Command::new("unzip")
                .arg("-oq")
                .arg(&downloaded)
                .arg("-d")
                .arg(&extract_dir)
                .status()
            {
                Ok(status) => status,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Command::new("python3")
                    .args(["-I", "-m", "zipfile", "-e"])
                    .arg(&downloaded)
                    .arg(&extract_dir)
                    .status()
                    .context("Failed to launch unzip or python3 to extract ONNX archive")?,
                Err(e) => return Err(e).context("Failed to launch unzip to extract ONNX archive"),
            }
        };
        anyhow::ensure!(
            status.success(),
            "Failed to extract {} ({status})",
            spec.filename
        );
        find_onnx_in_dir(&extract_dir)
            .with_context(|| format!("No ONNX file in archive for {}", spec.filename))?
    } else {
        downloaded
    };
    verify_model_integrity(&onnx, spec.filename, spec.min_bytes, spec.sha256)?;
    fs::rename(&onnx, &target)
        .with_context(|| format!("Could not place model in cache at {target:?}"))?;
    Ok(target)
}

pub fn build_ort_session(path: &Path, backend: ExecutionBackend) -> Result<ort::session::Session> {
    if !path.exists() {
        bail!("ONNX model not found at {:?}", path);
    }
    let env = shared_ort_env()?;
    let mut builder =
        ort::session::Session::builder(env).context("Failed to create ONNX session builder")?;
    match backend {
        ExecutionBackend::Auto => {
            #[cfg(feature = "cuda")]
            {
                builder = match builder.with_execution_providers([ort::ep::CUDA::default().build()])
                {
                    Ok(b) => b,
                    Err(_) => ort::session::Session::builder(env)?,
                };
            }
            #[cfg(all(not(feature = "cuda"), feature = "directml"))]
            {
                builder = match builder
                    .with_execution_providers([ort::ep::DirectML::default().build()])
                {
                    Ok(b) => b,
                    Err(_) => ort::session::Session::builder(env)?,
                };
            }
        }
        ExecutionBackend::Cuda => {
            #[cfg(feature = "cuda")]
            {
                builder = match builder.with_execution_providers([ort::ep::CUDA::default().build()])
                {
                    Ok(b) => b,
                    Err(_) => {
                        eprintln!("Warning: CUDA EP unavailable; falling back to CPU.");
                        ort::session::Session::builder(env)?
                    }
                };
            }
            #[cfg(not(feature = "cuda"))]
            eprintln!("Warning: CUDA backend requested without 'cuda' feature enabled; using CPU.");
        }
        ExecutionBackend::DirectMl => {
            #[cfg(feature = "directml")]
            {
                builder = match builder
                    .with_execution_providers([ort::ep::DirectML::default().build()])
                {
                    Ok(b) => b,
                    Err(_) => {
                        eprintln!("Warning: DirectML EP unavailable; falling back to CPU.");
                        ort::session::Session::builder(env)?
                    }
                };
            }
            #[cfg(not(feature = "directml"))]
            eprintln!("Warning: DirectML backend requested without 'directml' feature enabled; using CPU.");
        }
        ExecutionBackend::Cpu => {}
    }
    builder
        .commit_from_file(path)
        .with_context(|| format!("Failed to load ONNX model {:?}", path))
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    let clamped = x.clamp(-60.0, 60.0);
    1.0 / (1.0 + (-clamped).exp())
}

/// Samples RGB pixel `(x, y)` bilinearly in `[0, 255.0]` with zero out-of-bounds clamping (zero pad outside).
#[inline]
pub fn sample_rgb_bilinear(img: &RgbImage, x: f32, y: f32) -> [f32; 3] {
    let w = img.width() as i32;
    let h = img.height() as i32;
    if w <= 0 || h <= 0 || x < -0.5 || y < -0.5 || x > (w as f32) - 0.5 || y > (h as f32) - 0.5 {
        return [0.0, 0.0, 0.0];
    }
    let x0 = (x.floor() as i32).clamp(0, w - 1);
    let y0 = (y.floor() as i32).clamp(0, h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (x - x0 as f32).clamp(0.0, 1.0);
    let fy = (y - y0 as f32).clamp(0.0, 1.0);
    let p00 = img.get_pixel(x0 as u32, y0 as u32).0;
    let p10 = img.get_pixel(x1 as u32, y0 as u32).0;
    let p01 = img.get_pixel(x0 as u32, y1 as u32).0;
    let p11 = img.get_pixel(x1 as u32, y1 as u32).0;
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    [
        p00[0] as f32 * w00 + p10[0] as f32 * w10 + p01[0] as f32 * w01 + p11[0] as f32 * w11,
        p00[1] as f32 * w00 + p10[1] as f32 * w10 + p01[1] as f32 * w01 + p11[1] as f32 * w11,
        p00[2] as f32 * w00 + p10[2] as f32 * w10 + p01[2] as f32 * w01 + p11[2] as f32 * w11,
    ]
}

/// Samples a rotated square crop centered at `(cx, cy)` of side `side_len` rotated by `angle_rad`
/// into an `dst_w x dst_h` RGB `[0..255]` buffer. Maps `(dx, dy)` in `[0, dst_w) x [0, dst_h)` back to image coords.
pub fn extract_rotated_crop_rgb(
    img: &RgbImage,
    center: [f32; 2],
    size: [f32; 2],
    angle_rad: f32,
    dst: [usize; 2],
) -> Vec<[f32; 3]> {
    let [cx, cy] = center;
    let [side_w, side_h] = size;
    let [dst_w, dst_h] = dst;
    let (s, c) = angle_rad.sin_cos();
    let mut out = Vec::with_capacity(dst_w * dst_h);
    let hw = dst_w as f32 * 0.5;
    let hh = dst_h as f32 * 0.5;
    let sx = side_w / dst_w as f32;
    let sy = side_h / dst_h as f32;
    for y in 0..dst_h {
        let ly = (y as f32 + 0.5 - hh) * sy;
        for x in 0..dst_w {
            let lx = (x as f32 + 0.5 - hw) * sx;
            let src_x = cx + c * lx - s * ly;
            let src_y = cy + s * lx + c * ly;
            out.push(sample_rgb_bilinear(img, src_x, src_y));
        }
    }
    out
}

/// Standard top-left letterbox resize matching OpenCV / MMPose detectors: returns `(rgb_hwc, pad_x, pad_y, scale)`.
pub fn letterbox_rgb_hwc(
    img: &RgbImage,
    target_w: usize,
    target_h: usize,
    pad_val: [f32; 3],
) -> (Vec<[f32; 3]>, f32, f32, f32) {
    let src_w = img.width() as f32;
    let src_h = img.height() as f32;
    if src_w <= 0.0 || src_h <= 0.0 || target_w == 0 || target_h == 0 {
        return (vec![pad_val; target_w * target_h], 0.0, 0.0, 1.0);
    }
    let scale = (target_w as f32 / src_w).min(target_h as f32 / src_h);
    let new_w = (src_w * scale).round().max(1.0);
    let new_h = (src_h * scale).round().max(1.0);
    let pad_x = (target_w as f32 - new_w) * 0.5;
    let pad_y = (target_h as f32 - new_h) * 0.5;

    let mut out = vec![pad_val; target_w * target_h];
    for ty in 0..target_h {
        let sy = (ty as f32 + 0.5 - pad_y) / scale - 0.5;
        if sy < -0.5 || sy > src_h - 0.5 {
            continue;
        }
        for tx in 0..target_w {
            let sx = (tx as f32 + 0.5 - pad_x) / scale - 0.5;
            if sx < -0.5 || sx > src_w - 0.5 {
                continue;
            }
            out[ty * target_w + tx] = sample_rgb_bilinear(img, sx, sy);
        }
    }
    (out, pad_x, pad_y, scale)
}

/// Top-left anchor letterbox (`pad_x = 0, pad_y = 0`) matching YOLOX preprocessing.
pub fn top_left_letterbox_rgb(
    img: &RgbImage,
    target_w: usize,
    target_h: usize,
    pad_val: [f32; 3],
) -> (Vec<[f32; 3]>, f32) {
    let src_w = img.width() as f32;
    let src_h = img.height() as f32;
    if src_w <= 0.0 || src_h <= 0.0 || target_w == 0 || target_h == 0 {
        return (vec![pad_val; target_w * target_h], 1.0);
    }
    let scale = (target_w as f32 / src_w).min(target_h as f32 / src_h);
    let mut out = vec![pad_val; target_w * target_h];
    for ty in 0..target_h {
        let sy = (ty as f32 + 0.5) / scale - 0.5;
        if sy < -0.5 || sy > src_h - 0.5 {
            continue;
        }
        for tx in 0..target_w {
            let sx = (tx as f32 + 0.5) / scale - 0.5;
            if sx < -0.5 || sx > src_w - 0.5 {
                continue;
            }
            out[ty * target_w + tx] = sample_rgb_bilinear(img, sx, sy);
        }
    }
    (out, scale)
}

/// Generates normalized `[0, 1]` MediaPipe SSD anchor centers `[(cx, cy), ...]` from `(feature_map_size, count)`.
pub fn generate_ssd_anchors(layers: &[(usize, usize)]) -> Vec<(f32, f32)> {
    let cap: usize = layers.iter().map(|&(fm, n)| fm * fm * n).sum();
    let mut out = Vec::with_capacity(cap);
    for &(fm, count) in layers {
        for y in 0..fm {
            let cy = (y as f32 + 0.5) / fm as f32;
            for x in 0..fm {
                let cx = (x as f32 + 0.5) / fm as f32;
                for _ in 0..count {
                    out.push((cx, cy));
                }
            }
        }
    }
    out
}

/// Greedy Non-Maximum Suppression over `BoundingBox`es sorted descending by `score`.
pub fn nms_boxes(boxes: &mut [BoundingBox], iou_thresh: f32) -> Vec<usize> {
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| boxes[b].score.total_cmp(&boxes[a].score));
    let mut keep = Vec::new();
    let mut suppressed = vec![false; boxes.len()];
    for &i in &order {
        if suppressed[i] {
            continue;
        }
        keep.push(i);
        let a = &boxes[i];
        let a_area = a.width * a.height;
        for &j in &order {
            if suppressed[j] || j == i {
                continue;
            }
            let b = &boxes[j];
            let ix1 = a.x.max(b.x);
            let iy1 = a.y.max(b.y);
            let ix2 = (a.x + a.width).min(b.x + b.width);
            let iy2 = (a.y + a.height).min(b.y + b.height);
            let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
            let union = a_area + b.width * b.height - inter;
            if union > 1e-6 && inter / union > iou_thresh {
                suppressed[j] = true;
            }
        }
    }
    keep
}

/// Generates a deterministic 32-byte actor ID (`64` hex chars) for Blender BoneStream.
pub fn actor_id_bytes(track_id: u64) -> [u8; 32] {
    let s = format!("KINARA_TRACK_{track_id:019}");
    let mut out = [b'0'; 32];
    let bytes = s.as_bytes();
    let n = bytes.len().min(32);
    out[..n].copy_from_slice(&bytes[..n]);
    out
}

/// Lightweight IoU multi-person track ID associator.
#[derive(Debug, Clone, Default)]
pub struct IoUTracker {
    next_id: u64,
    tracks: Vec<(u64, BoundingBox, usize)>, // (id, last_bbox, missed_frames)
}

impl IoUTracker {
    pub fn assign(&mut self, detections: &[BoundingBox]) -> Vec<u64> {
        let mut assigned = vec![0u64; detections.len()];
        let mut used_tracks = vec![false; self.tracks.len()];

        for (d_idx, det) in detections.iter().enumerate() {
            let mut best_t = None;
            let mut best_cost = f32::INFINITY;
            for (t_idx, (_, tb, _)) in self.tracks.iter().enumerate() {
                if used_tracks[t_idx] {
                    continue;
                }
                if let Some(cost) = association_cost(det, tb) {
                    if cost < best_cost {
                        best_cost = cost;
                        best_t = Some(t_idx);
                    }
                }
            }
            if let Some(t_idx) = best_t {
                used_tracks[t_idx] = true;
                self.tracks[t_idx].1 = *det;
                self.tracks[t_idx].2 = 0;
                assigned[d_idx] = self.tracks[t_idx].0;
            } else {
                self.next_id += 1;
                let id = self.next_id;
                self.tracks.push((id, *det, 0));
                used_tracks.push(true);
                assigned[d_idx] = id;
            }
        }

        for (t_idx, used) in used_tracks.iter().enumerate() {
            if !used {
                self.tracks[t_idx].2 += 1;
            }
        }
        self.tracks.retain(|t| t.2 <= 15);
        assigned
    }

    pub fn has_id(&self, id: u64) -> bool {
        self.tracks.iter().any(|t| t.0 == id)
    }
}

fn box_iou(a: &BoundingBox, b: &BoundingBox) -> f32 {
    let ix1 = a.x.max(b.x);
    let iy1 = a.y.max(b.y);
    let ix2 = (a.x + a.width).min(b.x + b.width);
    let iy2 = (a.y + a.height).min(b.y + b.height);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let union = a.width * a.height + b.width * b.height - inter;
    if union > 1e-6 {
        inter / union
    } else {
        0.0
    }
}

/// Association cost between a detection and a track (lower is better).
///
/// Pure IoU collapses when a subject raises an arm or turns (the bbox shape changes
/// drastically between frames), which used to spawn a new track and reset the pose
/// retargeter. Combining IoU with normalized center distance and area similarity keeps
/// the identity stable through those pose changes while still rejecting implausible jumps.
fn association_cost(a: &BoundingBox, b: &BoundingBox) -> Option<f32> {
    let iou = box_iou(a, b);
    let ca = (a.x + a.width * 0.5, a.y + a.height * 0.5);
    let cb = (b.x + b.width * 0.5, b.y + b.height * 0.5);
    let diag = ((a.width.hypot(a.height) + b.width.hypot(b.height)) * 0.5).max(1.0);
    let dist = ((ca.0 - cb.0).hypot(ca.1 - cb.1)) / diag;
    let area_a = (a.width * a.height).max(1.0);
    let area_b = (b.width * b.height).max(1.0);
    let size_ratio = area_a.min(area_b) / area_a.max(area_b);

    if size_ratio < 0.20 || (iou < 0.12 && dist > 0.85) {
        return None;
    }
    Some((1.0 - iou) + 0.5 * dist + 0.25 * (1.0 - size_ratio))
}

fn simcc_subpixel_peak(bins: &[f32]) -> (f32, f32) {
    let (idx, val) = bins
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, &v)| (i, v))
        .unwrap_or((0, 0.0));
    let mut refined = idx as f32;
    if idx > 0 && idx + 1 < bins.len() {
        let prev = bins[idx - 1];
        let next = bins[idx + 1];
        if prev.is_finite() && next.is_finite() {
            let denom = 2.0 * (prev - 2.0 * val + next);
            if denom.abs() > 1e-6 {
                refined += ((prev - next) / denom).clamp(-0.5, 0.5);
            }
        }
    }
    (refined, val)
}

fn score_to_conf(v: f32) -> f32 {
    if (0.0..=1.0).contains(&v) {
        v
    } else {
        1.0 / (1.0 + (-v).exp())
    }
}

/// Decodes SimCC (`simcc_x: [K, W_bins]`, `simcc_y: [K, H_bins]`) back to image pixel coordinates.
pub fn decode_simcc_2d(
    simcc_x: &[f32],
    simcc_y: &[f32],
    num_kpts: usize,
    bins: [usize; 2],
    crop_xywh: [f32; 4],
    input_wh: [usize; 2],
) -> Vec<Point> {
    let [bins_x, bins_y] = bins;
    let [input_w, input_h] = input_wh;
    if bins_x == 0
        || bins_y == 0
        || input_w == 0
        || input_h == 0
        || simcc_x.len() < num_kpts.saturating_mul(bins_x)
        || simcc_y.len() < num_kpts.saturating_mul(bins_y)
    {
        return vec![Point::zero(); num_kpts];
    }
    let [crop_x, crop_y, crop_w, crop_h] = crop_xywh;
    let crop_w = crop_w.max(1e-3);
    let crop_h = crop_h.max(1e-3);
    let split_x = ((bins_x as f32) / (input_w as f32)).max(1e-6);
    let split_y = ((bins_y as f32) / (input_h as f32)).max(1e-6);
    (0..num_kpts)
        .map(|k| {
            let sx = &simcc_x[k * bins_x..(k + 1) * bins_x];
            let sy = &simcc_y[k * bins_y..(k + 1) * bins_y];
            let (ix, vx) = simcc_subpixel_peak(sx);
            let (iy, vy) = simcc_subpixel_peak(sy);

            let px_crop = ix / split_x;
            let py_crop = iy / split_y;
            let orig_x = crop_x + (px_crop / input_w as f32) * crop_w;
            let orig_y = crop_y + (py_crop / input_h as f32) * crop_h;
            let conf = if !vx.is_finite() || !vy.is_finite() {
                0.0
            } else if (0.0..=1.0).contains(&vx) && (0.0..=1.0).contains(&vy) {
                vx.min(vy).clamp(0.0, 1.0)
            } else {
                score_to_conf(vx).min(score_to_conf(vy))
            };
            Point::new(orig_x, orig_y, 0.0, conf)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ssd_anchor_counts_match_mediapipe() {
        let person = generate_ssd_anchors(&[(28, 2), (14, 2), (7, 6)]);
        assert_eq!(person.len(), 2254);
        assert!((person[0].0 - 0.5 / 28.0).abs() < 1e-6);

        let palm = generate_ssd_anchors(&[(24, 2), (12, 6)]);
        assert_eq!(palm.len(), 2016);

        let face = generate_ssd_anchors(&[(16, 2), (8, 6)]);
        assert_eq!(face.len(), 896);
    }

    #[test]
    fn test_model_status_reports_missing_incomplete_and_ready() {
        let staging = DownloadDir::create(&std::env::temp_dir()).unwrap();
        let dir = staging.0.clone();

        assert_eq!(model_status(&dir, ModelId::MpFaceDet), ModelStatus::Missing);

        let spec = model_spec(ModelId::MpFaceDet);
        let path = dir.join(spec.filename);
        fs::write(&path, vec![0u8; 64]).unwrap();
        assert_eq!(
            model_status(&dir, ModelId::MpFaceDet),
            ModelStatus::Incomplete(64)
        );

        fs::write(&path, vec![0u8; spec.min_bytes as usize]).unwrap();
        assert_eq!(
            model_status(&dir, ModelId::MpFaceDet),
            ModelStatus::Ready(spec.min_bytes)
        );

        let statuses = all_model_statuses(&dir);
        assert_eq!(statuses.len(), ALL_MODELS.len());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_model_integrity_verification_rejects_corrupt_and_checks_sha256() {
        let staging = DownloadDir::create(&std::env::temp_dir()).unwrap();
        let path = staging.0.join("corrupt.onnx");
        let spec = model_spec(ModelId::MpFaceDet);
        fs::write(&path, vec![0u8; spec.min_bytes as usize]).unwrap();

        let err =
            verify_model_integrity(&path, spec.filename, spec.min_bytes, spec.sha256).unwrap_err();
        assert!(
            err.to_string().contains("SHA-256 mismatch"),
            "unexpected error: {err}"
        );

        let actual_sha = sha256_file(&path).unwrap();
        verify_model_integrity(&path, spec.filename, spec.min_bytes, &actual_sha).unwrap();
    }

    #[test]
    fn test_decode_simcc_2d_subpixel_and_logits() {
        // Asymmetric neighbors around bin 2 should shift sub-pixel peak toward bin 3 (> 2.0)
        let sx = [0.0_f32, 1.0, 4.0, 3.0, 0.0, 0.0];
        let sy = [0.0_f32, 1.0, 2.0, 1.0, 0.0, 0.0];
        let pts = decode_simcc_2d(&sx, &sy, 1, [6, 6], [0.0, 0.0, 6.0, 6.0], [6, 6]);
        assert!(pts[0].x > 2.0 && pts[0].x < 2.5);
        assert!((pts[0].y - 2.0).abs() < 1e-5);
        assert!(pts[0].confidence > 0.8 && pts[0].confidence < 1.0);
    }

    #[test]
    fn test_iou_tracker_keeps_id_when_bbox_expands_for_raised_arms() {
        let mut tracker = IoUTracker::default();
        let body = BoundingBox::from_xyxy(100.0, 100.0, 200.0, 400.0, 0.9);
        assert_eq!(tracker.assign(&[body]), vec![1]);

        // Arms raised greatly widen the bbox and collapse IoU with the previous frame,
        // but the subject is the same and must keep its track identity.
        let arms_out = BoundingBox::from_xyxy(40.0, 100.0, 260.0, 400.0, 0.9);
        assert_eq!(
            tracker.assign(&[arms_out]),
            vec![1],
            "identity fragmented when the bbox changed shape"
        );
    }

    #[test]
    fn test_extract_rotated_crop_aligns_up_dir_and_right_axis() {
        let mut img = RgbImage::new(101, 101);
        // Red marker at +X from center (50,50); Blue marker at +Y from center (50,50).
        for dy in -4i32..=4 {
            for dx in -4i32..=4 {
                img.put_pixel((80 + dx) as u32, (50 + dy) as u32, image::Rgb([255, 0, 0]));
                img.put_pixel((50 + dx) as u32, (80 + dy) as u32, image::Rgb([0, 0, 255]));
            }
        }
        // Hand/body pointing along +X (up_dir = (1, 0)): crop top (-y) must see Red, crop right (+x) must see Blue.
        let up_dir = glam::Vec2::new(1.0, 0.0);
        let angle_rad = std::f32::consts::FRAC_PI_2 - (-up_dir.y).atan2(up_dir.x);
        let crop =
            extract_rotated_crop_rgb(&img, [50.0, 50.0], [100.0, 100.0], angle_rad, [100, 100]);
        let top_px = crop[20 * 100 + 50]; // (lx=0, ly=-30) -> (80, 50) Red
        let right_px = crop[50 * 100 + 80]; // (lx=+30, ly=0) -> (50, 80) Blue
        assert!(
            top_px[0] > 200.0 && top_px[2] < 50.0,
            "expected red at crop top, got {top_px:?}"
        );
        assert!(
            right_px[2] > 200.0 && right_px[0] < 50.0,
            "expected blue at crop right, got {right_px:?}"
        );
    }
}
