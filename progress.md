# Kinara Rust Rewrite: Status Ledger

All planned Rust rewrite subsystems, bug fixes, HMR tooling, error diagnostics, and per-runtime logging items have been completed and verified. Completed item histories were cleared per project maintenance.

## Current Subsystem Status

| Subsystem | Module Path | Status | Notes |
| :--- | :--- | :--- | :--- |
| **1. Video Ingestion & IO** | `src/video.rs` | Completed | FFmpeg, image/dir, webcam, synthetic sources, FFmpeg log capture |
| **2. Inference & JIT Models** | `src/inference/` | Completed | RTMPose, MediaPipe, HMR PEAR IPC + `setup-hmr` (deps in `Cargo.toml`), JIT downloader & SHA-256 |
| **3. Skeleton (152-Bone)** | `src/skeleton.rs` | Completed | 52 Mixamo/SMPL-X + 100 face bones, Y-up meters |
| **4. Biomechanical IK & Filters** | `src/solver/` | Completed | Body/hand/head IK, SO(3) 1-Euro, Live & Offline FootLock |
| **5. Export Engine (FBX/BVH/JSON)** | `src/export/` | Completed | Binary FBX 7.4, BVH, Canonical JSON v2, atomic writes |
| **6. Blender Live Stream & Addon** | `src/network/`, `blender_addon/` | Completed | TCP 49168, bounded bake streaming, Action baking |
| **7. Desktop Studio UI** | `src/ui/` | Completed | Native `egui` studio, 3D mannequin viewport, timeline, Logs & Error Details |
| **8. Diagnostics & Installer** | `src/logging.rs`, `install.cmd` | Completed | Per-runtime `logs/kinara.log` with previous-log ZIP rotation, error cause hints, Rust/Python fallbacks |
