<div align="center">

<img src="./assets/logo.png" alt="Kinara Logo" width="130" />

# KINARA
### Markerless Motion Capture & Biomechanical Inverse Kinematics Engine

[![Language](https://img.shields.io/badge/Language-Rust_%7C_Python-dea584?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org)
[![Inference](https://img.shields.io/badge/Inference-ONNX_%7C_MediaPipe_%7C_HMR_IPC-76b900?style=flat-square&logo=onnx&logoColor=white)](https://onnxruntime.ai)
[![Blender Ready](https://img.shields.io/badge/DCC_Target-Blender_4.0+-f5792a?style=flat-square&logo=blender&logoColor=white)](https://www.blender.org)
[![Rig Architecture](https://img.shields.io/badge/Skeleton-154--Bone_Auto--Rig_Pro_%2B_Face-6366f1?style=flat-square)](./docs/ik_and_skeleton.md)
[![License](https://img.shields.io/badge/License-Non--Commercial-3b82f6?style=flat-square)](./LICENSE.md)

<p align="center">
  <b>Kinara</b> is a native Rust markerless motion capture engine that extracts 3D skeletal, hand, and facial motion from video, image sequences, and live cameras.<br/>
  It outputs a 154-bone Auto-Rig Pro + Face rig in metric space matching <code>assets/skeleton_dummy.fbx</code>, with SO(3) adaptive smoothing, analytical foot-contact locking, Binary FBX 7.4 / BVH / JSON export, and live Blender TCP streaming with Action baking.
</p>

<p align="center">
  <a href="#-system-architecture">Architecture</a> •
  <a href="#-inference-backends">Backends</a> •
  <a href="#-kinematics--solvers">Solvers</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-blender-4x--5x-pipeline">Blender Pipeline</a> •
  <a href="./docs/">Documentation</a>
</p>

</div>

---

## ✦ System Architecture

Kinara processes frames through a deterministic, low-latency pipeline in **right-handed Y-up meters** before converting to Blender Z-up (`Y_TO_Z: (x, -z, y)`) or Binary FBX 7.4:

```mermaid
flowchart LR
    A["Input Video / Image / Webcam<br/>(FFmpeg / Image / synthetic:)"] --> B["MotionInferenceSession"]
    B -->|rtmpose| C["YOLOX + RTMPose<br/>(WholeBody-133 or Body+Hand)"]
    B -->|mediapipe| D["BlazePose 3D + Palm/Hand 3D<br/>+ BlazeFace / FaceMesh-478"]
    B -->|hmr| E["PyTorch HMR IPC Worker<br/>(tools/hmr_worker.py)"]
    C & D --> F["PoseRetargeter & HingeSolver<br/>(154-Bone Auto-Rig Pro + Hands + Face)"]
    E --> F
    F --> G["PoseTemporalFilter<br/>(Causal SO(3) + Root 1-Euro)"]
    G --> H["LiveFootLock<br/>(Hermite Pinning + 2-Bone Leg IK)"]
    H --> I["Export & Stream Targets<br/>(Binary FBX 7.4, JSON v2, Blender TCP 49168)"]

    classDef stage fill:#0f172a,stroke:#3b82f6,stroke-width:1.5px,color:#f8fafc;
    classDef highlight fill:#1e1b4b,stroke:#8b5cf6,stroke-width:2px,color:#f8fafc;
    classDef export fill:#064e3b,stroke:#10b981,stroke-width:2px,color:#f8fafc;
    class A,B,C,D,E stage;
    class F,G,H highlight;
    class I export;
```

---

## ◈ Inference Backends

| Backend | Flag | Models (JIT auto-fetched to `models/`) | Capabilities |
| :--- | :--- | :--- | :--- |
| **RTMPose WholeBody** (default) | `--backend rtmpose` | `yolox_tiny_humanart.onnx` + `rtmpose_m_wholebody.onnx` | Single-pass 133-keypoint body, feet & L/R hands with inferred 3D rotations from 2D observations |
| **RTMPose Modular** | `--backend rtmpose-body` | `yolox_tiny_humanart.onnx` + `rtmpose_m_body.onnx` + `rtmpose_m_hand.onnx` | 17-keypoint body + forearm-guided 21-keypoint hand crops |
| **MediaPipe ONNX** | `--backend mediapipe` | `mp_person_det.onnx` + `blaze_pose_{lite,full,heavy}.onnx` + `mp_palm_det.onnx` + `mp_hand_cv.onnx` + `mp_face_det.onnx` + `mp_face_mesh.onnx` | Direct 3D metric world landmarks (`33` body, `21` per hand) + optional 478-point FaceMesh & geometric blendshapes |
| **PyTorch HMR IPC** | `--backend hmr[:pear]` | Python worker (`tools/hmr_worker.py`) over binary stdin/stdout pipe | Optional PEAR CUDA backend; requires an external `Pixel-Talk/PEAR` checkout, Python dependencies (`kinara setup-hmr`), and weights. |

---

## ◈ Kinematics & Solvers

- **154-Bone Auto-Rig Pro + Face Hierarchy** (`src/skeleton.rs`): `24` body joints (`root.x` through `hand.r`, including `spine_01..05.x` from `assets/skeleton_dummy.fbx`) + `30` articulated finger phalanges (`{finger}1.{l,r}`, `c_{finger}2.{l,r}`, `c_{finger}3.{l,r}`) + `100` facial bones (`FACE_BONE_DEFS`), defined in right-handed Y-up meters (`scale = trunk_height / 0.5251`).
- **2-Bone Hinge & Anatomical Guard** (`src/solver/body_constraints.rs`): `HingeSolver::constrain_hinges` enforces planar bend normals with temporal pole transport and a `160°` knee extension clamp.
- **Causal SO(3) 1-Euro Filter** (`src/solver/filter.rs`): `PoseTemporalFilter` smooths bone-local rotations on the `SO(3)` geodesic manifold via axis-angle `log`/`exp` (`min_cutoff=1.2`, `beta=0.65`, `max_cutoff=8.0` scaled by `--filter-strength 1..100`) and root translation (`beta=4.0`).
- **Causal Live Foot Lock** (`src/solver/foot_lock.rs`): `LiveFootLock` detects low-velocity floor contacts in meters (`-0.06 < y < 0.045`, `speed < 0.18 m/s` for `0.075s`), blends anchors with `0.16s` cubic Hermite inertialization, applies critically damped pelvis drop (`-0.04m` cap), and solves 2-bone analytical leg IK.

---

## ✦ Quick Start

### Local setup and verification

See [Setup and verification](./docs/verification.md) for Windows, FFmpeg, optional HMR dependencies, and real-image inference tests. ONNX backends do not need Python.

### Pre-fetch ONNX Models
Models are downloaded automatically on first run into `models/`, or can be fetched ahead of time:
```bash
cargo run --release -- fetch-models --preset mediapipe --mediapipe-pose full
```

### Offline Video / Image to Binary FBX 7.4 or JSON
```bash
# Default RTMPose WholeBody -> Binary FBX 7.4
cargo run --release -- process --input path/to/video.mp4 --output out.fbx

# MediaPipe Heavy 3D Pose + Hands + 478-point FaceMesh -> Canonical JSON
cargo run --release -- process --input path/to/video.mp4 --output out.json \
  --backend mediapipe --mediapipe-pose heavy --mediapipe-face

# Convert Canonical JSON -> Binary FBX 7.4
cargo run --release -- export --input out.json --output converted.fbx --fps 30
```

CLI exports refuse existing output files unless `--overwrite` is passed. The desktop exporter asks you to choose a new path. Video capture uses the source's nominal FPS (resampling variable-rate footage to that timeline); `process --fps` is the fallback for sources without a probed rate. `export --fps` explicitly changes playback speed.

### Live Blender TCP Stream (`49168`)
```bash
cargo run --release -- stream --input camera:0 --port 49168 --backend mediapipe --hold
```

---

The TCP stream is a localhost Blender protocol. It does not replace the former Unreal-facing UDP JSON feed. An offline FBX can be imported into Unreal with an appropriate target skeleton/retargeter; live Unreal streaming is not implemented by this branch.

## ⬡ Blender 4.x / 5.x Pipeline

1. **Direct Binary FBX 7.4 Import**: `File` ▸ `Import` ▸ `FBX (.fbx)`. Exports write `PreRotation`, `BindPose`, `_end` terminal leaf markers, root-only `Lcl Translation`, `UnitScaleFactor=100.0`, and unwrapped XYZ `Lcl Rotation` curves.
2. **Live BoneStream + Action Baking**: Install [blender_addon/kinara_stream.zip](./blender_addon/kinara_stream.zip) in Blender (`Edit` ▸ `Preferences` ▸ `Add-ons`), open the **Kinara** N-panel in the 3D Viewport, click **Connect** (port `49168`), and click **Bake** to commit buffered stream frames into a Blender Action (`'R'/'S'/'V'/'B'/'A'/'H'/'D'/'Z'/'F'` protocol).

---

## ⬢ Directory Layout

```text
Kinara/
 ├── Cargo.toml                 # Rust manifest (glam, ort, flate2, serde, anyhow; optional eframe) + [package.metadata.hmr]
 ├── blender_addon/
 │    ├── kinara_stream/        # Blender 4.0+/5.x add-on (constants, rig, bake, stream, ui)
 │    └── kinara_stream.zip     # Packaged installable add-on archive
 ├── docs/
 │    ├── functions.md          # Subsystem and API technical reference
 │    ├── ik_and_skeleton.md    # 154-bone hierarchy, solver math & Binary FBX 7.4 spec
 │    ├── programflow.mmd       # End-to-end Mermaid pipeline diagram
 │    └── verification.md       # Setup, HMR preflight, and verification commands
 ├── src/
 │    ├── skeleton.rs           # 154-bone Auto-Rig Pro rig, PoseFrame, Y_TO_Z, FK & Procrustes math
 │    ├── inference/            # models.rs (JIT + ORT + cache status), rtmpose.rs, mediapipe.rs, hmr.rs
 │    ├── solver/               # body_constraints.rs, hand_constraints.rs, head_solver.rs, filter.rs, foot_lock.rs
 │    ├── export/               # coords.rs, fbx.rs (Binary FBX 7.4), bvh.rs, canonical.rs (JSON v2)
 │    ├── network/mod.rs        # BlenderStreamServer (TCP 49168, R/S/V/B/A/H/D/Z/F)
 │    ├── ui/                   # Optional native egui studio (`ui` feature), 3D mannequin, timeline
 │    ├── logging.rs            # Per-runtime logs (`logs/kinara.log` + `.zip` rotation) & error hints
 │    ├── video.rs              # VideoInputSource (direct FFmpeg PPM pipe, native PNG/PPM, camera, synthetic)
 │    └── main.rs               # CLI (process, stream, export, fetch-models, setup-hmr, ui, info)
 └── tools/
      └── hmr_worker.py         # PyTorch HMR IPC worker (binary stdin/stdout pipe)
```

---

## 📚 Documentation

- **[Setup & Verification Guide](./docs/verification.md)** — Native/headless builds, optional PEAR HMR setup, and test suite.
- **[Program Flow Diagram](./docs/programflow.mmd)** — End-to-end pipeline architecture in Mermaid.
- **[154-Bone Rig, Solvers & Binary FBX Spec](./docs/ik_and_skeleton.md)** — Coordinate frames, kinematics, foot lock, and FBX 7.4 layout.
- **[Subsystem & Function Reference](./docs/functions.md)** — Module-by-module API reference across Rust, Python IPC, and Blender add-on.

---

## 📄 License

Kinara is licensed under the [Kinara Non-Commercial License with Commercial Permission](./LICENSE.md).
