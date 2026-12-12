"""Thin PyTorch HMR IPC worker for Kinara (`pear`, `exmr`, `flowhmr`, `gvhmr`, `gemx`, `prompthmr`).

Reads raw frames from stdin (`<IId` width, height, timestamp + RGB24 bytes) and emits binary
Mixamo 52-bone poses on stdout (`2s I d f 3f 468f` -> magic `KP`, status, timestamp, conf, root, local 3x3).
Also provides `--preflight` to initialize PEAR without producing a pose, and
`--model pear --fetch-hmr` to explicitly download its checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import subprocess
import struct
import sys
import traceback
from pathlib import Path
np = None  # Imported inside main() so missing numpy yields a structured JSON error.

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
DEFAULT_MODELS_DIR = ROOT / "models"
if not DEFAULT_MODELS_DIR.is_dir() and (ROOT.parent / "models").is_dir():
    DEFAULT_MODELS_DIR = ROOT.parent / "models"
MODELS_DIR = Path(os.environ.get("KINARA_HMR_MODEL_DIR", DEFAULT_MODELS_DIR)).resolve()

# SMPL-X hands are Index, Middle, Pinky, Ring, Thumb; Kinara's rig is
# Thumb, Index, Middle, Ring, Pinky. Each digit has three local rotations.
KINARA_HAND_FROM_SMPLX = [12, 13, 14, 0, 1, 2, 3, 4, 5, 9, 10, 11, 6, 7, 8]
POSE_HEADER = struct.Struct("<2sIdf3f")
SELF_TEST_ROTATIONS = struct.Struct("<468f")
IDENTITY_ROTATION = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

PEAR_UPSTREAM = "https://github.com/Pixel-Talk/PEAR"
PEAR_ENGINE_FILES = (
    "models/pipeline/ehm_pipeline.py",
    "models/smplx/smplx_head.py",
    "configs/infer.yaml",
    "assets/SMPLX/smpl_mean_params.npz",
)
PEAR_DOWNLOADS = (
    (
        "pear/pear_model.pt",
        "https://huggingface.co/BestWJH/PEAR_models/resolve/513a74e70a6b4bdecc90ac84ef989c17fe415a9e/pear_model.pt",
        "be82dfa06e7b0608c6440058dfa0794d9b2ceee69f6e5b09bf41bb0076abeb18",
    ),
    (
        "yolo/yolov8s.pt",
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt",
        "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a",
    ),
)


def require_supported_model(model: str) -> None:
    if model == "pear":
        return
    message = f"HMR inference for '{model}' is not implemented in Kinara. PEAR is the only integrated HMR model."
    if model == "exmr":
        message += " ExMR needs its upstream video pipeline; see https://github.com/twehrbein/ExMR."
    raise RuntimeError(message)


def resolve_pear_engine() -> Path:
    engine = Path(os.environ.get("KINARA_PEAR_ENGINE_DIR", TOOLS_DIR / "pear_engine")).resolve()
    missing = [name for name in PEAR_ENGINE_FILES if not (engine / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete PEAR engine at {engine}; missing {', '.join(missing)}. "
            f"Get the complete upstream source from {PEAR_UPSTREAM} in a separate directory "
            "and set KINARA_PEAR_ENGINE_DIR to that directory. "
            "The bundled PEAR files are not a complete engine."
        )
    return engine


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _no_window_kwargs() -> dict:
    if os.name == "nt":
        return {"creationflags": 0x08000000}
    return {}


def fetch_hmr_assets(model: str) -> None:
    require_supported_model(model)
    curl = "curl.exe" if os.name == "nt" else "curl"
    for rel, url, expected_sha in PEAR_DOWNLOADS:
        dst = MODELS_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file() and sha256_file(dst) == expected_sha:
            print(f"[Kinara] Verified cached {dst}", flush=True)
            continue
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        print(f"[Kinara] Fetching {rel} from {url} ...", flush=True)
        try:
            subprocess.run([curl, "-sSfL", "--retry", "2", "-o", str(tmp), url], check=True, **_no_window_kwargs())
            got = sha256_file(tmp)
            if got != expected_sha:
                raise RuntimeError(f"SHA-256 mismatch for {rel}: got {got}, expected {expected_sha}")
            tmp.replace(dst)
        finally:
            tmp.unlink(missing_ok=True)
        print(f"[Kinara] Ready: {dst}", flush=True)
    print(f"[Kinara] Checkpoints only. PEAR still requires the upstream engine: {PEAR_UPSTREAM}")


def resolve_pear_checkpoint() -> Path:
    env_ckpt = os.environ.get("KINARA_HMR_CHECKPOINT")
    path = Path(env_ckpt).resolve() if env_ckpt else MODELS_DIR / "pear" / "pear_model.pt"
    if not path.is_file():
        if env_ckpt:
            raise FileNotFoundError(f"KINARA_HMR_CHECKPOINT does not point to a file: {path}")
        raise FileNotFoundError(
            f"Missing PEAR checkpoint at {path}. Run `kinara fetch-models --preset hmr --hmr-model pear` "
            "(PEAR checkpoint is 2.69 GB), or set KINARA_HMR_CHECKPOINT to an existing pear_model.pt."
        )
    return path


def pack_pose(timestamp: float, conf: float, root: np.ndarray, local_52: np.ndarray) -> bytes:
    """Packs binary `KP` record: root [3], row-major local 3x3 rotations [52, 3, 3]."""
    root_f = np.asarray(root, dtype="<f4").reshape(3)
    rot_f = np.asarray(local_52, dtype="<f4").reshape(52 * 9)
    return POSE_HEADER.pack(b"KP", 1, timestamp, conf, *root_f) + rot_f.tobytes()


def pack_self_test_pose(timestamp: float) -> bytes:
    """A deterministic IPC fixture requiring only the Python standard library."""
    c, s = math.cos(timestamp * 0.5), math.sin(timestamp * 0.5)
    arm_rotation = (c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0)
    rotations = IDENTITY_ROTATION * 16 + arm_rotation + IDENTITY_ROTATION * (52 - 17)
    return (
        POSE_HEADER.pack(b"KP", 1, timestamp, 1.0, 0.0, 0.94, 0.0)
        + SELF_TEST_ROTATIONS.pack(*rotations)
    )


# OpenCV (+X right, +Y down, +Z into scene) -> Kinara Y-up (+X right, +Y up, +Z toward viewer).
def _opencv_to_yup():
    return np.diag([1.0, -1.0, -1.0]).astype(np.float32)


def smplx_dict_to_52(body: dict) -> np.ndarray:
    global_pose = _opencv_to_yup() @ np.asarray(body["global_pose"], dtype=np.float32).reshape(3, 3)
    return np.concatenate([
        global_pose.reshape(1, 3, 3),
        np.asarray(body["body_pose"], dtype=np.float32).reshape(21, 3, 3),
        np.asarray(body["left_hand_pose"], dtype=np.float32).reshape(15, 3, 3)[KINARA_HAND_FROM_SMPLX],
        np.asarray(body["right_hand_pose"], dtype=np.float32).reshape(15, 3, 3)[KINARA_HAND_FROM_SMPLX],
    ], axis=0)


def _crop_patch_256(rgb: np.ndarray, xyxy: np.ndarray, ratio: float = 1.25) -> np.ndarray:
    """Crops and warps an RGB image around [x1, y1, x2, y2] into a 256x256 square patch."""
    import cv2
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    half = 0.5 * max(x2 - x1, y2 - y1, 1.0) * ratio
    src = np.array([[cx - half, cy - half], [cx + half, cy - half], [cx - half, cy + half]], dtype=np.float32)
    dst = np.array([[0.0, 0.0], [256.0, 0.0], [0.0, 256.0]], dtype=np.float32)
    mat = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(rgb, mat, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def load_pear_weights(model, state) -> None:
    for key in ("backbone", "head"):
        if key not in state:
            raise RuntimeError(f"Invalid PEAR checkpoint: missing '{key}' state dictionary")
        module = getattr(model, key)
        # The upstream demo allows non-strict loading. Do not allow absent learned
        # weights (which would leave random parameters); default buffers are OK.
        missing = sorted(set(dict(module.named_parameters())) - state[key].keys())
        if missing:
            raise RuntimeError(f"PEAR checkpoint is missing {len(missing)} {key} parameters, including {missing[0]}")
        module.load_state_dict(state[key], strict=False)


class PearRunner:
    def __init__(self, engine_dir: Path, ckpt_path: Path, device: str):
        import torch
        from omegaconf import OmegaConf

        # PEAR loads its mean-pose asset relative to cwd. This worker is a
        # dedicated process; the checkpoint, detector and video paths are absolute.
        os.chdir(engine_dir)
        sys.path.insert(0, str(engine_dir))
        # PEAR imports pytorch3d.structures; the bundled transforms-only subset
        # cannot satisfy that import and must not shadow the real package.
        from models.pipeline.ehm_pipeline import Ehm_Pipeline

        cfg = OmegaConf.load(engine_dir / "configs" / "infer.yaml")
        cfg.TRAIN.batch_size = 1
        self.device = device
        self.model = Ehm_Pipeline(cfg)
        load_pear_weights(self.model, torch.load(ckpt_path, map_location="cpu", weights_only=True))
        self.model = self.model.to(device).eval()

        self.detector = None
        yolo_path = MODELS_DIR / "yolo" / "yolov8s.pt"
        if yolo_path.is_file():
            try:
                from ultralytics import YOLO
                self.detector = YOLO(str(yolo_path))
            except ImportError as exc:
                print(f"PEAR: optional YOLO detector unavailable ({exc}); using full-frame crops", file=sys.stderr)
        else:
            print(f"PEAR: no optional detector at {yolo_path}; using full-frame crops", file=sys.stderr)
        self.prev_box: np.ndarray | None = None

    def predict_rotations(self, patch: np.ndarray) -> np.ndarray:
        import torch

        inp = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
        with torch.inference_mode():
            out = self.model(inp)
        body = out["body_param"]
        poses = {key: body[key].detach().cpu().numpy() for key in (
            "global_pose", "body_pose", "left_hand_pose", "right_hand_pose",
        )}
        local_52 = smplx_dict_to_52(poses)
        if not np.isfinite(local_52).all():
            raise RuntimeError("PEAR returned non-finite joint rotations")
        return local_52

    def step(self, rgb: np.ndarray, timestamp: float) -> bytes:
        h, w = rgb.shape[:2]
        box = None
        if self.detector is not None:
            res = self.detector.predict(rgb[:, :, ::-1], device=self.device, classes=[0], conf=0.5, imgsz=640, verbose=False)[0]
            boxes = res.boxes.xyxy.detach().cpu().numpy()
            if len(boxes):
                box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                self.prev_box = box
        if box is None:
            if self.prev_box is not None:
                box = self.prev_box
            else:
                box = np.array([0.0, 0.0, float(w), float(h)], dtype=np.float32)

        local_52 = self.predict_rotations(_crop_patch_256(rgb, box))
        # Upstream provides crop-relative camera parameters, not world root motion.
        # Keep the avatar at its nominal height rather than inventing a trajectory.
        return pack_pose(timestamp, 1.0, np.array([0.0, 0.94, 0.0], dtype=np.float32), local_52)


def _run_batch_video(runner, video_path: str, stdout) -> int:
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not math.isfinite(fps) or fps <= 0.0:
        fps = 30.0
    try:
        idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            stdout.write(runner.step(rgb, idx / fps))
            idx += 1
        if idx == 0:
            raise RuntimeError(f"No frames decoded from video: {video_path}")
    finally:
        cap.release()
    stdout.flush()
    return 0


def prepare_pear(device: str) -> PearRunner:
    if device == "cpu":
        raise RuntimeError("The upstream PEAR engine requires CUDA; choose auto or cuda instead of cpu")
    engine_dir = resolve_pear_engine()
    checkpoint = resolve_pear_checkpoint()
    global np
    try:
        # Check packages before constructing the model; fail even if OpenCV
        # would otherwise only be imported after the first frame.
        np = importlib.import_module("numpy")
        importlib.import_module("cv2")
        torch = importlib.import_module("torch")
        if not torch.cuda.is_available():
            raise RuntimeError(
                "PEAR needs a CUDA-capable PyTorch installation and an NVIDIA GPU. "
                f"torch {torch.__version__} reports CUDA build {torch.version.cuda!r}, but no CUDA device is available."
            )
        runner = PearRunner(engine_dir, checkpoint, device="cuda")
        # Exercise the real graph before declaring readiness: upstream uses lazy
        # device-dependent operations even after the checkpoint is loaded.
        runner.predict_rotations(np.zeros((256, 256, 3), dtype=np.uint8))
        return runner
    except ImportError as exc:
        raise RuntimeError(
            f"PEAR dependency import failed in {sys.executable}: {exc}. "
            f"Install the upstream requirements (including full PyTorch3D) from {PEAR_UPSTREAM} "
            "in a dedicated environment and set KINARA_PYTHON to its interpreter."
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"PEAR startup failed using engine {engine_dir} and checkpoint {checkpoint}: {exc}") from exc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="pear")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--protocol-self-test", action="store_true")
    modes.add_argument("--preflight", action="store_true", help="load PEAR and run one warm-up without exporting a pose")
    modes.add_argument("--fetch-hmr", action="store_true")
    modes.add_argument("--batch-video", default=None)
    args = parser.parse_args()

    if args.fetch_hmr:
        try:
            fetch_hmr_assets(args.model)
        except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
            print(f"[Kinara] {exc}", file=sys.stderr)
            return 1
        return 0

    # Isolate IPC from both Python logging and libraries that write to fd 1.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as stdout:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.stderr
        return run_worker(args, stdout)


def run_worker(args, stdout) -> int:
    try:
        if args.protocol_self_test:
            device = "cpu"
            runner = None
        else:
            require_supported_model(args.model)
            video_path = str(Path(args.batch_video).resolve()) if args.batch_video else None
            runner = prepare_pear(args.device)
            device = runner.device
        status = {"ready": True, "model": args.model, "device": device}
    except Exception as exc:
        status = {"ready": False, "error": str(exc)}
    stdout.write((json.dumps(status) + "\n").encode("utf-8"))
    stdout.flush()
    if not status["ready"]:
        return 1
    if args.preflight:
        return 0
    try:
        if args.batch_video:
            return _run_batch_video(runner, video_path, stdout)
        return stream_frames(runner, stdout)
    except Exception:
        traceback.print_exc()
        return 1


def stream_frames(runner, stdout) -> int:
    stdin = sys.stdin.buffer
    hdr_struct = struct.Struct("<IId")

    while True:
        hdr = stdin.read(hdr_struct.size)
        if not hdr or len(hdr) < hdr_struct.size:
            break
        w, h, ts = hdr_struct.unpack(hdr)
        raw = stdin.read(w * h * 3)
        if len(raw) < w * h * 3:
            break
        if runner is None:
            pkt = pack_self_test_pose(ts)
        else:
            rgb = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            pkt = runner.step(rgb, ts)
        stdout.write(pkt)
        stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
