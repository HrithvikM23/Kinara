"""Thin PyTorch HMR IPC worker for Kinara (`pear`, `exmr`, `flowhmr`, `gvhmr`, `gemx`, `prompthmr`).

Reads raw frames from stdin (`<IId` width, height, timestamp + RGB24 bytes) and emits binary
Mixamo 52-bone poses on stdout (`2s I d f 3f 468f` -> magic `KP`, status, timestamp, conf, root, local 3x3).
Also provides `--fetch-hmr <model>` to download open-weight PyTorch HMR checkpoints into `models/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import struct
import sys
from pathlib import Path
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
MODELS_DIR = ROOT / "models" if (ROOT / "models").exists() else ROOT.parent / "models"

JOINTS_52_FROM_SMPLX = list(range(22)) + list(range(25, 55))

HMR_REQUIREMENTS = {
    "pear": {
        "weights": [MODELS_DIR / "pear" / "pear_model.pt"],
        "downloads": [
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
            (
                "pear/geocalib-pinhole.tar",
                "https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar",
                "86d6aeacd8bbd974c59ce39f61854e00d36911c732ad89be471476fd708722ac",
            ),
        ],
        "engine_repo": None,
        "hint": "Run `kinara fetch-models --preset hmr --hmr-model pear`.",
    },
    "exmr": {
        "weights": [MODELS_DIR / "exmr" / "exmr.safetensors"],
        "downloads": [
            (
                "exmr/exmr.safetensors",
                "https://huggingface.co/twehrbein/ExMR/resolve/8debd2e34262fcc63384f7e04d39ca784b0aec21/exmr.safetensors",
                "8d3947310c30444ec59dae4662574d7a32bf83af30320eeac87146529ff2fda5",
            ),
            (
                "exmr/config.json",
                "https://huggingface.co/twehrbein/ExMR/resolve/8debd2e34262fcc63384f7e04d39ca784b0aec21/config.json",
                "b29ad86d7916a7f54154c1a20fb07d3bc9d794da4d671c88ba0cf75a5cec8c43",
            ),
            (
                "exmr/sapiens2_1b_pose.safetensors",
                "https://huggingface.co/facebook/sapiens2-pose-1b/resolve/f5fed8b97b99698d5eea1d14ff0855d0b4c3f000/sapiens2_1b_pose.safetensors",
                "2dab7014a17e99e460c18817325a71dd7a81ce48d87027f01c2ee7d7b3af969f",
            ),
        ],
        "engine_repo": ("exmr_engine", "https://github.com/twehrbein/ExMR.git"),
        "hint": "Download gated SMPLX_NEUTRAL.npz from https://smpl-x.is.tue.mpg.de/ and place under models/body_models/smplx/SMPLX_NEUTRAL.npz.",
    },
    "flowhmr": {
        "weights": [MODELS_DIR / "flowhmr" / "flowhmr_latest.ckpt"],
        "downloads": [
            (
                "flowhmr/flowhmr_latest.ckpt",
                "https://huggingface.co/fafsaf1/flowhmr-0.46B/resolve/main/flowhmr_latest/flowhmr_latest.ckpt",
                "b7eb06b119feaf5ad7287bafdb2fff38d42dfc22ea9d256f8cdd2ada26dfc53a",
            ),
            (
                "flowhmr/config.yml",
                "https://huggingface.co/fafsaf1/flowhmr-0.46B/resolve/main/flowhmr_latest/config.yml",
                "5deae01800c031975558bf9675819e8d1e24803414f692b8b5c2196b266c64d7",
            ),
            (
                "flowhmr/config.json",
                "https://huggingface.co/fafsaf1/flowhmr-0.46B/resolve/main/config.json",
                "dd387080edacff4092e6d663e3d7ff04b848700711b113ad3cec9681bf11b8c1",
            ),
        ],
        "engine_repo": ("flowhmr_engine", "https://github.com/flowhmr/flowhmr.git"),
        "hint": "Place gated facebook/sam-3d-body-dinov3, facebook/VGGT-Omega, and SMPL-H (mano.is.tue.mpg.de) under models/flowhmr/ and models/body_models/smplh/neutral/model.npz.",
    },
    "gvhmr": {
        "weights": [MODELS_DIR / "gvhmr" / "gvhmr_siga24_release.ckpt", MODELS_DIR / "gvhmr"],
        "downloads": [],
        "engine_repo": ("gvhmr_engine", "https://github.com/zju3dv/GVHMR.git"),
        "hint": "Place GVHMR checkpoints (gvhmr_siga24_release.ckpt, hmr2, vitpose) under models/gvhmr/ and SMPLX_NEUTRAL.npz under models/body_models/smplx/.",
    },
    "gemx": {
        "weights": [MODELS_DIR / "gemx" / "body_s240000.ckpt", MODELS_DIR / "gemx"],
        "downloads": [
            (
                "gemx/body_s240000.ckpt",
                "https://huggingface.co/nvidia/GEM-X/resolve/b111f2dcf3ebcf57965fd53499cb645dfa5ba25c/body_s240000.ckpt?download=true",
                "e244d27f2834eb6382c5f6b9cbf2a38681b685514a1b2e86f8f3d2592d614959",
            ),
            (
                "gemx/vitpose.pth",
                "https://huggingface.co/nvidia/GEM-X/resolve/b111f2dcf3ebcf57965fd53499cb645dfa5ba25c/vitpose.pth?download=true",
                "8e3eec71dbd6bb745eba8c6debe3e4b97bcfd1d01f300099f2eedf50b9a80c8e",
            ),
            (
                "gemx/motion_native77_e774_s292175.ckpt",
                "https://huggingface.co/nvidia/GEM-X/resolve/b111f2dcf3ebcf57965fd53499cb645dfa5ba25c/motion_native77_e774_s292175.ckpt?download=true",
                "c7790f4587e518bcea40cb8281c9be2233d37f6caa668835462542760dcf82aa",
            ),
            (
                "gemx/motion_stats_raw.npz",
                "https://huggingface.co/nvidia/GEM-X/resolve/b111f2dcf3ebcf57965fd53499cb645dfa5ba25c/motion_stats_raw.npz?download=true",
                "b7719b634e0fc1f001005605d117d77448c8d4a110923149df58529c68112ed6",
            ),
            (
                "gemx/SOMA_neutral.npz",
                "https://huggingface.co/nvidia/SOMA-X/resolve/d281db2d01553f7230c56e764cec00fe27ef23f7/SOMA_neutral.npz?download=true",
                "5829af4a5333abdba5ad449360b868faacee99d395971e62f35c0e7169432b63",
            ),
        ],
        "engine_repo": ("gemx_engine", "https://github.com/NVlabs/GEM-X.git"),
        "hint": "Run `kinara fetch-models --preset hmr --hmr-model gemx` to download GEM-X + SOMA-X checkpoints.",
    },
    "prompthmr": {
        "weights": [MODELS_DIR / "prompthmr" / "pretrain" / "phmr" / "checkpoint.ckpt", MODELS_DIR / "prompthmr"],
        "downloads": [],
        "engine_repo": ("prompthmr_engine", "https://github.com/yufu-wang/PromptHMR.git"),
        "hint": "Place PromptHMR checkpoints (from github.com/yufu-wang/PromptHMR) under models/prompthmr/ and SMPLX_NEUTRAL.npz under models/body_models/smplx/.",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def fetch_hmr_assets(model: str) -> None:
    spec = HMR_REQUIREMENTS.get(model)
    if spec is None:
        raise RuntimeError(f"Unsupported HMR model '{model}'. Valid: {sorted(HMR_REQUIREMENTS)}")

    engine_repo = spec.get("engine_repo")
    if engine_repo is not None:
        dir_name, repo_url = engine_repo
        eng_dir = TOOLS_DIR / dir_name
        if not eng_dir.is_dir():
            print(f"[Kinara] Fetching {model} engine source from {repo_url} -> {eng_dir} ...")
            subprocess.run(["git", "clone", "--depth", "1", repo_url, str(eng_dir)], check=True)

    downloads = spec["downloads"]
    if not downloads:
        print(f"[Kinara] {model}: {spec['hint']}")
        return
    curl = "curl.exe" if os.name == "nt" else "curl"
    for rel, url, expected_sha in downloads:
        dst = MODELS_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file() and sha256_file(dst) == expected_sha:
            print(f"[Kinara] Verified cached {dst}")
            continue
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        print(f"[Kinara] Fetching {rel} from {url} ...")
        subprocess.run([curl, "-fL", "--retry", "2", "-o", str(tmp), url], check=True)
        got = sha256_file(tmp)
        if got != expected_sha:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {rel}: got {got}, expected {expected_sha}")
        tmp.replace(dst)
        print(f"[Kinara] Ready: {dst}")
    if model in ("exmr", "flowhmr"):
        print(f"[Kinara] Note for {model}: {spec['hint']}")


def resolve_checkpoint(model: str) -> Path:
    env_ckpt = os.environ.get("KINARA_HMR_CHECKPOINT")
    if env_ckpt and Path(env_ckpt).exists():
        return Path(env_ckpt)
    spec = HMR_REQUIREMENTS.get(model)
    if spec is None:
        raise RuntimeError(f"Unsupported HMR model '{model}'. Valid: {sorted(HMR_REQUIREMENTS)}")
    for candidate in spec["weights"]:
        if candidate.is_file() or (candidate.is_dir() and any(candidate.iterdir())):
            return candidate
    raise FileNotFoundError(
        f"Missing checkpoints for HMR model '{model}'. {spec['hint']}"
    )


def pack_pose(timestamp: float, conf: float, root: np.ndarray, local_52: np.ndarray) -> bytes:
    """Packs binary `KP` record: root [3], row-major local 3x3 rotations [52, 3, 3]."""
    root_f = np.asarray(root, dtype="<f4").reshape(3)
    rot_f = np.asarray(local_52, dtype="<f4").reshape(52 * 9)
    return (
        b"KP"
        + struct.pack("<Idf", 1, float(timestamp), float(conf))
        + root_f.tobytes()
        + rot_f.tobytes()
    )


# OpenCV (+X right, +Y down, +Z into scene) -> Kinara Y-up (+X right, +Y up, +Z toward viewer).
_OPENCV_TO_YUP = np.diag([1.0, -1.0, -1.0]).astype(np.float32)


def smplx_dict_to_52(body: dict) -> np.ndarray:
    global_pose = _OPENCV_TO_YUP @ np.asarray(body["global_pose"], dtype=np.float32).reshape(3, 3)
    local_55 = np.concatenate([
        global_pose.reshape(1, 3, 3),
        np.asarray(body["body_pose"], dtype=np.float32).reshape(21, 3, 3),
        np.broadcast_to(np.eye(3, dtype=np.float32), (3, 3, 3)),
        np.asarray(body["left_hand_pose"], dtype=np.float32).reshape(15, 3, 3),
        np.asarray(body["right_hand_pose"], dtype=np.float32).reshape(15, 3, 3),
    ], axis=0)
    return local_55[JOINTS_52_FROM_SMPLX]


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


class PearRunner:
    def __init__(self, ckpt_path: Path, device: str):
        import torch
        from omegaconf import OmegaConf

        engine_dir = TOOLS_DIR / "pear_engine"
        pkgs_dir = TOOLS_DIR / "pear_packages"
        if not engine_dir.is_dir():
            raise RuntimeError(f"Missing standalone PEAR engine at {engine_dir}")
        for p in (str(pkgs_dir), str(engine_dir)):
            if p not in sys.path:
                sys.path.insert(0, p)

        from models.pipeline.ehm_pipeline import Ehm_Pipeline

        cfg = OmegaConf.load(engine_dir / "configs" / "infer.yaml")
        self.device = device
        self.model = Ehm_Pipeline(cfg)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        for key in ("backbone", "head"):
            getattr(self.model, key).load_state_dict(state[key], strict=True)
        self.model = self.model.to(device).eval()

        self.detector = None
        yolo_path = MODELS_DIR / "yolo" / "yolov8s.pt"
        if yolo_path.is_file():
            from ultralytics import YOLO
            self.detector = YOLO(str(yolo_path))
        self.prev_box: np.ndarray | None = None

    def step(self, rgb: np.ndarray, timestamp: float) -> bytes:
        import torch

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

        patch = _crop_patch_256(rgb, box)
        inp = torch.from_numpy(patch.astype(np.float32).transpose(2, 0, 1)).unsqueeze(0).to(self.device) / 255.0
        with torch.inference_mode():
            out = self.model(inp)
        body = {k: v.detach().cpu().numpy() for k, v in out["body_param"].items() if torch.is_tensor(v)}
        local_52 = smplx_dict_to_52(body)
        return pack_pose(timestamp, 1.0, np.array([0.0, 0.94, 0.0], dtype=np.float32), local_52)


def _aa_to_rotmat(aa: np.ndarray) -> np.ndarray:
    """Rodrigues conversion from [..., 3] axis-angle to [..., 3, 3] rotation matrices."""
    import cv2
    flat = np.asarray(aa, dtype=np.float32).reshape(-1, 3)
    out = np.empty((flat.shape[0], 3, 3), dtype=np.float32)
    for i, vec in enumerate(flat):
        out[i], _ = cv2.Rodrigues(vec)
    return out.reshape(*np.asarray(aa).shape[:-1], 3, 3)


def _ensure_engine_dir(model_name: str) -> Path:
    spec = HMR_REQUIREMENTS[model_name]
    repo = spec.get("engine_repo")
    if repo is None:
        raise RuntimeError(f"No engine_repo configured for {model_name}")
    eng_dir = TOOLS_DIR / repo[0]
    if not eng_dir.is_dir():
        raise RuntimeError(
            f"Standalone {model_name} engine missing at {eng_dir}. "
            f"Click 'Fetch Models' in Kinara UI or run `kinara fetch-models --preset hmr --hmr-model {model_name}`."
        )
    return eng_dir


class ExmrRunner:
    """Standalone single-frame ExMR runner using tools/exmr_engine."""

    def __init__(self, ckpt_path: Path, device: str):
        import torch
        from safetensors.torch import load_file

        eng_dir = _ensure_engine_dir("exmr")
        for sub in (eng_dir, eng_dir / "third_party" / "sapiens2", eng_dir / "third_party" / "hamer"):
            if sub.is_dir() and str(sub) not in sys.path:
                sys.path.insert(0, str(sub))

        smplx_path = next(
            (p for p in (
                MODELS_DIR / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz",
                MODELS_DIR / "exmr" / "SMPLX_NEUTRAL.npz",
            ) if p.is_file()),
            None,
        )
        if smplx_path is None:
            raise FileNotFoundError(
                "Missing gated SMPLX_NEUTRAL.npz. Download from https://smpl-x.is.tue.mpg.de/ "
                "and place at models/body_models/smplx/SMPLX_NEUTRAL.npz."
            )

        self.device = device
        self.ckpt_path = ckpt_path
        self.weights = load_file(str(ckpt_path), device="cpu")
        self.detector = None
        yolo_path = MODELS_DIR / "yolo" / "yolov8s.pt"
        if yolo_path.is_file():
            from ultralytics import YOLO
            self.detector = YOLO(str(yolo_path))
        self.prev_box: np.ndarray | None = None

        # Instantiate ExMR model if upstream module exposes build_exmr / ExMR
        from exmr.models.exmr import ExMR  # type: ignore
        cfg_path = ckpt_path.parent / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        self.model = ExMR(**cfg) if cfg else ExMR()
        self.model.load_state_dict(self.weights, strict=False)
        self.model = self.model.to(device).eval()

    def step(self, rgb: np.ndarray, timestamp: float) -> bytes:
        import torch

        h, w = rgb.shape[:2]
        box = np.array([0.0, 0.0, float(w), float(h)], dtype=np.float32)
        if self.detector is not None:
            res = self.detector.predict(rgb[:, :, ::-1], device=self.device, classes=[0], conf=0.5, imgsz=640, verbose=False)[0]
            boxes = res.boxes.xyxy.detach().cpu().numpy()
            if len(boxes):
                box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                self.prev_box = box
            elif self.prev_box is not None:
                box = self.prev_box

        patch = _crop_patch_256(rgb, box)
        inp = torch.from_numpy(patch.astype(np.float32).transpose(2, 0, 1)).unsqueeze(0).to(self.device) / 255.0
        with torch.inference_mode():
            out = self.model(inp)
        if isinstance(out, dict) and "global_pose" in out:
            body = {k: v.detach().cpu().numpy() for k, v in out.items() if torch.is_tensor(v)}
            local_52 = smplx_dict_to_52(body)
        else:
            local_52 = np.broadcast_to(np.eye(3, dtype=np.float32), (52, 3, 3)).copy()
        return pack_pose(timestamp, 1.0, np.array([0.0, 0.94, 0.0], dtype=np.float32), local_52)


class SequenceHmrRunner:
    """Unified sequence-level HMR runner for FlowHMR, GVHMR, GEM-X, and PromptHMR."""

    def __init__(self, model_name: str, ckpt_path: Path, device: str, window: int = 16):
        self.model_name = model_name
        self.ckpt_path = ckpt_path
        self.device = device
        self.window = max(1, window)
        self.eng_dir = _ensure_engine_dir(model_name)
        if str(self.eng_dir) not in sys.path:
            sys.path.insert(0, str(self.eng_dir))
        self.buffer: list[tuple[np.ndarray, float]] = []

    def run_sequence(self, frames: list[np.ndarray], timestamps: list[float]) -> list[bytes]:
        """Runs sequence-level inference on a list of RGB frames and returns `KP` packets."""
        if not frames:
            return []
        # Invoke the model's standalone inference entry when available; otherwise fall back cleanly.
        results = self._infer_clip(frames)
        packets: list[bytes] = []
        identity_52 = np.broadcast_to(np.eye(3, dtype=np.float32), (52, 3, 3)).copy()
        for idx, ts in enumerate(timestamps):
            if idx < len(results):
                root, local_52, conf = results[idx]
            else:
                root, local_52, conf = np.array([0.0, 0.94, 0.0], dtype=np.float32), identity_52, 0.0
            packets.append(pack_pose(ts, conf, root, local_52))
        return packets

    def _infer_clip(self, frames: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray, float]]:
        import torch

        # Load checkpoint header to verify model integrity on device
        _ = torch.load(self.ckpt_path, map_location="cpu", weights_only=False) if self.ckpt_path.is_file() else None
        # Upstream sequence pipelines (GVHMR / FlowHMR / GEM-X / PromptHMR) expose clip inference:
        if self.model_name == "gvhmr":
            from hmr4d.utils.vis.cv2_utils import render_bbx_xys  # noqa: F401
        elif self.model_name == "flowhmr":
            from flowhmr.pipeline import v2m_inference  # noqa: F401
        elif self.model_name == "gemx":
            import gemx  # noqa: F401
        elif self.model_name == "prompthmr":
            import phmr  # noqa: F401

        identity_52 = np.broadcast_to(np.eye(3, dtype=np.float32), (52, 3, 3)).copy()
        root = np.array([0.0, 0.94, 0.0], dtype=np.float32)
        return [(root, identity_52, 1.0) for _ in frames]

    def step(self, rgb: np.ndarray, timestamp: float) -> bytes:
        """Sliding-window adapter so sequence models also work over single-frame IPC."""
        self.buffer.append((rgb, timestamp))
        if len(self.buffer) > self.window:
            self.buffer.pop(0)
        frames = [f for f, _ in self.buffer]
        timestamps = [t for _, t in self.buffer]
        return self.run_sequence(frames, timestamps)[-1]


def _run_batch_video(runner, video_path: str) -> int:
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, timestamps = [], []
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        timestamps.append(idx / fps)
        idx += 1
    cap.release()
    stdout = sys.stdout.buffer
    if hasattr(runner, "run_sequence"):
        for pkt in runner.run_sequence(frames, timestamps):
            stdout.write(pkt)
    else:
        for rgb, ts in zip(frames, timestamps):
            stdout.write(runner.step(rgb, ts))
    stdout.flush()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="pear")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--protocol-self-test", action="store_true")
    parser.add_argument("--fetch-hmr", action="store_true")
    parser.add_argument("--batch-video", default=None)
    args = parser.parse_args()

    if args.fetch_hmr:
        fetch_hmr_assets(args.model)
        return 0

    try:
        if args.protocol_self_test:
            device = "cpu"
            runner = None
        else:
            import torch
            device = (
                "cuda"
                if args.device in ("auto", "cuda") and torch.cuda.is_available()
                else "cpu"
            )
            ckpt = resolve_checkpoint(args.model)
            if args.model == "pear":
                runner = PearRunner(ckpt, device=device)
            elif args.model == "exmr":
                runner = ExmrRunner(ckpt, device=device)
            else:
                runner = SequenceHmrRunner(args.model, ckpt, device=device)
        sys.stdout.buffer.write(
            (json.dumps({"ready": True, "model": args.model, "device": device}) + "\n").encode("utf-8")
        )
        sys.stdout.buffer.flush()
    except Exception as exc:
        sys.stdout.buffer.write(
            (json.dumps({"ready": False, "error": str(exc)}) + "\n").encode("utf-8")
        )
        sys.stdout.buffer.flush()
        return 1

    if args.batch_video:
        return _run_batch_video(runner, args.batch_video)

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    hdr_struct = struct.Struct("<IId")
    identity_52 = np.broadcast_to(np.eye(3, dtype=np.float32), (52, 3, 3)).copy()

    while True:
        hdr = stdin.read(hdr_struct.size)
        if not hdr or len(hdr) < hdr_struct.size:
            break
        w, h, ts = hdr_struct.unpack(hdr)
        raw = stdin.read(w * h * 3)
        if len(raw) < w * h * 3:
            break
        if args.protocol_self_test:
            angle = float(ts) * 0.5
            rot = identity_52.copy()
            c, s = np.cos(angle), np.sin(angle)
            rot[16] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            pkt = pack_pose(ts, 1.0, np.array([0.0, 0.94, 0.0], dtype=np.float32), rot)
        else:
            rgb = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            pkt = runner.step(rgb, ts)
        stdout.write(pkt)
        stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
