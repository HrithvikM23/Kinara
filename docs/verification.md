# Setup and verification

## Native engine

- On Windows, use the stable MSVC Rust toolchain with Visual Studio C++ Build Tools and Windows SDK. Build from the checkout with `cargo build --locked` (default includes DirectML + Desktop UI; use `--no-default-features` for a minimal headless CLI build, or `--features cuda` for CUDA provider support).
- Install FFmpeg with `ffmpeg` on `PATH`, or place a working standalone FFmpeg next to `kinara.exe` (or set `KINARA_FFMPEG`). Verify with `ffmpeg -version`. FFmpeg is not needed for PNG/PPM image inputs or `synthetic:`. Kinara uses `ffprobe` when available for exact rational FPS and timeline media duration. On Windows, use `camera:0` for the first DirectShow video device or `dshow:<device name>` for a specific device. On Linux, use `camera:0` or `/dev/video0`.
- ONNX inference does not require Python, OpenCV, or HMR model weights. Use `kinara info --model-dir <directory>` to inspect the cache. Fetch only the backend you need with `kinara fetch-models --preset rtmpose` or `--preset mediapipe`; `--preset all` also requests HMR assets.
- Runtime logs default to `logs/kinara.log` (or `--log-file <path>`). On each startup, any non-empty previous log is zipped into `logs/kinara-YYYYMMDD-HHMMSS.zip` before opening a fresh log.

## Optional HMR backend

PEAR is the only integrated HMR model and is **not installed by the normal Kinara build**. Use a CUDA-capable NVIDIA GPU and an isolated Python environment with CUDA PyTorch, full PyTorch3D (including `pytorch3d.structures`), NumPy, OpenCV, OmegaConf, and the PEAR upstream requirements. `--device cpu` is not supported by upstream PEAR. Kinara resolves the interpreter from `KINARA_PYTHON`, an activated virtual environment, a local virtual environment, or `python` on `PATH`, in that order. Check the environment shown in a startup error: installing NumPy alone does not install PEAR or its other requirements.

1. Provision `venv-base` with `kinara setup-hmr` (installs Python dependencies declared under `[package.metadata.hmr]` in `Cargo.toml` with automatic NVIDIA CUDA wheel detection).
2. Get a complete trusted checkout of [Pixel-Talk/PEAR](https://github.com/Pixel-Talk/PEAR) in a separate directory. The Kinara adapter matches the upstream layout at `230fa1534367c9f357c1c192a328cdc87ab4491c`. Install upstream PEAR requirements in your selected Python environment; Windows CUDA/PyTorch3D compatibility must be checked for that environment.
3. Supply a trusted PEAR checkpoint with `KINARA_HMR_CHECKPOINT`, or use `kinara fetch-models --preset hmr --hmr-model pear` to place it in the model cache (~2.69 GB for the checkpoint). The optional local YOLO detector uses Ultralytics; fallback crops use the full frame.
4. In PowerShell, point Kinara to your checkout and run a real initialization check before opening the capture UI:

```powershell
$env:KINARA_PEAR_ENGINE_DIR = 'C:\path\to\complete\PEAR'
$env:KINARA_PYTHON = 'C:\path\to\.venv\Scripts\python.exe'
& $env:KINARA_PYTHON tools/hmr_worker.py --model pear --device auto --preflight
```

`ready: true` from preflight means PEAR loaded and completed a CUDA forward pass. It is not a motion-accuracy result. Then select **HMR → PEAR** in the UI or pass `--backend hmr:pear --device auto`. PEAR returns 52 body/hand rotations; this adapter does not provide calibrated root translation. ExMR, FlowHMR, GVHMR, GEM-X and PromptHMR are not available as Kinara inference backends.

The Rust IPC roundtrip uses the real worker in a standard-library-only protocol test mode. It verifies framing and rotation encoding, not model inference. `python -m unittest discover -s tools -v` covers the worker; the SMPL-X mapping test requires NumPy.

## Rust, real-video and Blender checks

```sh
cargo fmt --check
cargo check --locked
cargo check --no-default-features --locked
cargo test --locked
cargo test --no-default-features --locked
cargo clippy --all-targets --locked -- -D warnings
python -m unittest discover -s tools -v
python blender_addon/package.py --check
```

The real-image tests never download weights and do not depend on a private, untracked sample. Provide an image with a visible person and face and a populated model cache. In PowerShell:

```powershell
$env:KINARA_MEDIAPIPE_TEST_IMAGE = 'path/to/person.jpg'
$env:KINARA_MEDIAPIPE_TEST_MODELS = 'models'
$env:KINARA_RTMPOSE_TEST_IMAGE = $env:KINARA_MEDIAPIPE_TEST_IMAGE
$env:KINARA_RTMPOSE_TEST_MODELS = 'models'
cargo test --locked --lib -- --ignored
```

Use `kinara process --input path/to/video.mp4 --output new-take.json --backend mediapipe` to exercise file decoding, inference, solving and JSON serialization. Convert that output to `.fbx` and `.bvh` with `kinara export`. For DCC verification, import the resulting files and compare the first pose, pelvis height and action duration against the clip; for live verification, connect the Blender add-on to `kinara stream --input path/to/video.mp4 --hold` and bake. Rebuild the tracked ZIP after add-on changes with `python blender_addon/package.py`.

## Motion and synchronization limits

- RTMPose supplies 2D keypoints. Its 3D output uses body proportions, joint constraints and temporal cues; it is not measured depth. MediaPipe estimates a 3D pose, but monocular inference cannot guarantee metric camera translation, floor contact or occluded joint orientation. HMR's frame runners do not provide a calibrated root trajectory. No matching of motion accuracy to ground truth has been established for the bundled examples.
- A secondary face camera drives expression only. Its absolute orientation cannot be applied to the body without camera alignment. Sources are aligned by a common start and nominal frame timing; separate devices are not hardware synchronized.
- The video decoder resamples VFR footage to the nominal output timeline. Missing actor observations are not new measurements: FBX keeps sparse keys, BVH interpolates across gaps, and Blender bake holds across gaps. The first observed frame of each exported actor is the start of that actor's output.
- Live baking is a Blender TCP integration. The old Unreal UDP feed is not supported; use an offline FBX and retarget it in Unreal.
