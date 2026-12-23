# Kinara Function & Subsystem Technical Reference

Technical reference for the Rust engine (`src/`), PyTorch HMR IPC bridge (`tools/hmr_worker.py`), and Blender 4.0+/5.x live stream add-on (`blender_addon/kinara_stream/`).

---

## Subsystem Index

1. [Skeleton & Kinematics (`src/skeleton.rs`)](#1-skeleton--kinematics-srcskeletonrs)
2. [Video & Image Ingestion (`src/video.rs`)](#2-video--image-ingestion-srcvideors)
3. [Inference & JIT Model Provisioning (`src/inference/`)](#3-inference--jit-model-provisioning-srcinference)
4. [Kinematics Solvers, Filtering & Foot Lock (`src/solver/`)](#4-kinematics-solvers-filtering--foot-lock-srcsolver)
5. [Export & Coordinate Binding (`src/export/`)](#5-export--coordinate-binding-srcexport)
6. [Blender TCP BoneStream Server (`src/network/mod.rs`)](#6-blender-tcp-bonestream-server-srcnetworkmodrs)
7. [Blender Add-on (`blender_addon/kinara_stream/`)](#7-blender-add-on-blender_addonkinara_stream)
8. [CLI & Logging (`src/main.rs`, `src/logging.rs`)](#8-cli--logging-srcmainrs-srcloggingrs)

---

## 1. Skeleton & Kinematics (`src/skeleton.rs`)

- **`MixamoRig::from_rest_22(source_rest: &[Vec3; 24]) -> Self`**: Builds the 154-bone Auto-Rig Pro + Face hierarchy (`BODY_NAMES`, `BODY_PARENTS`, `FACE_BONE_DEFS`, `SPINE_PROFILE`, `HINGES`, `FINGER_PROFILE`, matching `assets/skeleton_dummy.fbx`), computing segment alignment matrices and torso scale.
- **`MixamoRig::fk(&self, root_pos: Vec3, local: &[Mat3; 154])`**: Computes world positions and world orientations for all 154 bones.
- **`PoseFrame`**: Stores `frame_index`, `timestamp`, `root_pos`, `local_rotations: [Mat3; 154]`, `world_rotations`, `world_positions`, `confidence`, and optional `face_landmarks` / `face_blendshapes`.
- **`Y_TO_Z: Mat3`**: Proper rotation mapping `(x, y, z) -> (x, -z, y)`.
- **`reference_frame(delta: DVec3) -> DMat3`**: Zero-roll `+Y` bone frame with deterministic `-Y` singularity handling.
- **`align_dmat3(a: DVec3, b: DVec3) -> DMat3`**: Shortest-arc proper rotation in `SO(3)`.
- **`fit_frame(reference: &[DVec3], desired: &[DVec3]) -> DMat3`**: Horn quaternion orthogonal Procrustes solver (25-sweep 4x4 Jacobi eigensolver).

---

## 2. Video & Image Ingestion (`src/video.rs`)

- **`VideoInputSource::open(src: &str, fps: Option<f64>) -> Result<Self>`**:
  - Supports `synthetic:N:WxH`, image directories (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.ppm`, `.webp`), single image files (native PNG/PPM decoder + FFmpeg fallback for compressed formats), video files via direct FFmpeg PPM pipe, and cameras (`camera:`, `webcam:`, `dshow:`, `/dev/video`).
  - Fails explicitly when a non-synthetic path does not exist or is unsupported.
- **`RgbImage` & `decode_png_rgba`**: Built-in RGB24 buffer and `flate2`-backed 8-bit PNG/PPM codec (zero `image`/`ffmpeg-sidecar` crate dependency).
- **`VideoInputSource::read_frame(&mut self) -> Result<Option<RgbImage>>`**: Sequential RGB24 frame reader.
- **`VideoInputSource::seek_frame(&mut self, index: usize) -> Result<()>`**: Frame seeking for offline/image sources.

---

## 3. Inference & JIT Model Provisioning (`src/inference/`)

### `src/inference/models.rs`
- **`ExecutionBackend`**: `Cpu`, `Cuda`, `DirectMl` (parsed via `ExecutionBackend::parse`).
- **`ensure_model(model_dir: &Path, id: ModelId) -> Result<PathBuf>`**: Resolves or atomically downloads `.onnx` weights (and extracts `end2end.onnx` for `.zip` archives) into `models/`.
- **`shared_ort_env` / `build_ort_session`**: Process-wide `OnceLock` ORT environment initialization and session builder.
- **Image & Tensor Helpers**: `extract_rotated_crop_rgb`, `letterbox_rgb_hwc`, `top_left_letterbox_rgb`, `generate_ssd_anchors`, `nms_boxes`, `decode_simcc_2d`, `sigmoid`.

### `src/inference/rtmpose.rs`
- **`YoloxDetector`**: Supports MMDeploy `yolox_tiny_humanart.onnx` (`416x416`, NMS-baked) and `yolox_coco_cv.onnx` (`640x640`, grid decode + NMS).
- **`RtmposePipeline`**: Runs `rtmpose_m_wholebody.onnx` (133 keypoints) or modular `rtmpose_m_body.onnx` + `rtmpose_m_hand.onnx`, feeding `PoseRetargeter::retarget_coco_2d` and `apply_hand_2d_lifted`.

### `src/inference/mediapipe.rs`
- **`MediaPipePoseVariant`**: `Lite`, `Full`, `Heavy`.
- **`MediaPipePipeline`**:
  - Pose: `mp_person_det.onnx` (`2254` anchors) -> rotated crop -> `blaze_pose_{lite,full,heavy}.onnx` (`33` metric 3D world + screen landmarks).
  - Hands: `mp_palm_det.onnx` (`2016` anchors) -> rotated crop -> `mp_hand_cv.onnx` (`21` 3D world landmarks + handedness + confidence).
  - Face: `mp_face_det.onnx` (`896` anchors, with BlazePose head-ROI fallback) -> `mp_face_mesh.onnx` (`478` 3D landmarks + geometric `jawOpen`, `mouthSmile`, `eyeBlinkLeft`, `eyeBlinkRight`, `browInnerUp`).

### `src/inference/hmr.rs` & `tools/hmr_worker.py`
- **`validate_hmr_model`**: Validates `pear` (external `Pixel-Talk/PEAR` CUDA checkout via `KINARA_PEAR_ENGINE_DIR`).
- **`setup_hmr_venv`**: Provisions `venv-base` using Python dependencies listed in `Cargo.toml` (`[package.metadata.hmr]`).
- **`HmrIpcClient`**: Spawns Python worker over binary stdin/stdout (`<IId` request + `KP` binary response containing `root_pos` and `52` local `3x3` rotations), piping worker `stderr` into `kinara::logging`.

### `src/inference/mod.rs`
- **`InferenceBackendKind`** & **`MotionInferenceSession`**: Unified open/infer interface across `Rtmpose`, `MediaPipe`, and `Hmr`.

---

## 4. Kinematics Solvers, Filtering & Foot Lock (`src/solver/`)

- **`HingeSolver::constrain_hinges`** (`src/solver/body_constraints.rs`): Planar 2-bone knee/elbow hinge solver with transported pole normals and `160°` knee extension clamp.
- **`PoseRetargeter`** (`src/solver/body_constraints.rs`): Converts 33-point MediaPipe world landmarks or 17/23-point COCO detections into `PoseFrame`s with weak-perspective root placement.
- **`apply_hand_landmarks`** (`src/solver/hand_constraints.rs`): Solves wrist orientation (`fit_frame`) and `15` finger segments (`align_dmat3`) per hand.
- **`PoseTemporalFilter`** (`src/solver/filter.rs`): Causal `SO(3)` geodesic 1-Euro rotation filter + `Vec3` root filter parameterized by `--filter-strength`.
- **`LiveFootLock`** (`src/solver/foot_lock.rs`): Meter-scale floor contact detector, `0.16s` Hermite transition, critically damped pelvis spring, and 2-bone analytical leg IK.

---

## 5. Export & Coordinate Binding (`src/export/`)

- **`ExportBinding::from_rig`** (`src/export/coords.rs`): Computes per-bone rest alignment bases, ground-origin offset (`min(toe_y) == 0`), `display` frames, and `tip_local` vectors.
- **`mat3_to_euler_xyz_rad` / `continuous_angles`** (`src/export/coords.rs`): Extrinsic `xyz` Euler extraction and branch-continuous unwrapping across frames.
- **`export_to_fbx`** (`src/export/fbx.rs`): Binary FBX 7.4 writer (`PreRotation`, `BindPose`, `_end` terminal `LimbNode`s, `root.x` translation + 154 bone rotation curves).
- **`CanonicalClip`** (`src/export/canonical.rs`): JSON v2 serialization/deserialization (`save_json`, `load_json`, `to_pose_frames`).

---

## 6. Blender TCP BoneStream Server (`src/network/mod.rs`)

- **`StreamRig::from_rig`**: Builds Z-up (`Y_TO_Z`) 3x4 rest bone transforms and pure-Rust SHA-256 rig hash (`rig_key`).
- **`BlenderStreamServer`** (default port `49168`):
  - Emits `'R'` (JSON rig schema with `bake: 1, selection: 1`) and `'S'` (latest Z-up snapshot), replaying the latest buffered frame to late-joining clients.
  - Buffers up to `36,000` frames and handles `'V'` (enable selection), `'B'` (stream `'H'`, `'D'` batches of 16 frames, `'Z'`, or `'F'` error), and `'A'` (detach actor).

---

## 7. Blender Add-on (`blender_addon/kinara_stream/`)

- **`constants.py`**: Protocol structs (`SNAPSHOT`, `ACTOR_FRAME`, `SELECTION_COUNT`) and custom property keys.
- **`rig.py`**: Creates/validates up to `MAX_BONES = 256` (154-bone Auto-Rig Pro + Face) armatures in `Kinara Stream` collection (`RigTarget.basis` / `apply`).
- **`bake.py`**: `BakeJob` supporting Blender 4.4+/5.0 slotted Actions (`action.slots` / `layers` / `channelbag`) and legacy `action.fcurves` fallback.
- **`stream.py` & `ui.py`**: `Receiver` TCP state machine + 3D Viewport **Kinara** panel (`Connect`, `Disconnect`, `Bake`, `Clean`).

---

## 8. CLI & Logging (`src/main.rs`, `src/logging.rs`)

Subcommands in `kinara`:
- `process --input <src> --output <out.fbx|out.bvh|out.json> [--face-input <src>] [flags]` (writes `<stem>_actor<id>.<ext>` per actor when >1 actor is tracked)
- `stream --input <src> [--port 49168] [--hold] [--output <optional>] [flags]`
- `export --input <clip.json> --output <out.fbx|out.bvh> [--fps N]`
- `fetch-models [--preset all|rtmpose|mediapipe|hmr] [--mediapipe-pose lite|full|heavy] [--hmr-model pear] [--model-dir models]`
- `setup-hmr [--venv venv-base] [--cuda cu121|cu124|cpu]` (creates `venv-base` and installs `[package.metadata.hmr]` Python deps from `Cargo.toml`)
- `ui` (requires `ui` feature, enabled by default; omit with `--no-default-features` for headless CLI builds)
- `info [--model-dir models]` (prints 152-bone rig summary and ONNX model cache status)

Global flags: `--log-file <path>` (defaults to `logs/kinara.log`; rotates any previous non-empty log to `logs/kinara-YYYYMMDD-HHMMSS.zip`), `-v`/`--verbose`, `-h`/`--help`, `-V`/`--version`.

Common flags: `--backend`, `--mediapipe-pose`, `--no-mediapipe-hand`, `--mediapipe-face`, `--hmr-model`, `--device`, `--model-dir`, `--filter-strength`, `--max-people`, `--no-body-ik`, `--no-hand-ik`, `--no-foot-lock`, `--rest-pose`, `--overwrite`, `--prepend-tpose`.

Error diagnostics (`src/logging.rs`): `describe_error` / `report_error` logs full error chains and attaches probable-cause hints (FFmpeg, camera, HMR, ONNX providers, downloads, file locks/overwrite, Blender TCP port) surfaced in CLI stderr and the UI `Error Details` dialog.
