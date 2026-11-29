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

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REF_DIR = ROOT / "ref"

JOINTS_52_FROM_SMPLX = list(range(22)) + list(range(25, 55))

HMR_REQUIREMENTS = {
    "pear": {
        "weights": [MODELS_DIR / "pear" / "pear_model.pt", REF_DIR / "models" / "pear" / "pear_model.pt"],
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
        "hint": "Run `kinara fetch-models --preset hmr --hmr-model pear` and place SMPL-X 2020 + FLAME geometry under models/pear/.",
    },
    "exmr": {
        "weights": [MODELS_DIR / "exmr" / "exmr.safetensors", REF_DIR / "models" / "exmr" / "exmr.safetensors"],
        "downloads": [],
        "hint": "Place ExMR checkpoints (`exmr.safetensors`, `sapiens2_1b_pose.safetensors`, `SMPLX_NEUTRAL.npz`) under models/exmr/.",
    },
    "flowhmr": {
        "weights": [MODELS_DIR / "flowhmr" / "flowhmr_latest.ckpt", REF_DIR / "models" / "flowhmr" / "flowhmr_latest.ckpt"],
        "downloads": [],
        "hint": "Place FlowHMR checkpoints (`flowhmr_latest.ckpt`, `sam-3d-body-dinov3`, `smplh`) under models/flowhmr/.",
    },
    "gvhmr": {
        "weights": [MODELS_DIR / "gvhmr", REF_DIR / "models" / "gvhmr"],
        "downloads": [],
        "hint": "Place GVHMR checkpoints under models/gvhmr/.",
    },
    "gemx": {
        "weights": [MODELS_DIR / "gemx", REF_DIR / "models" / "gemx"],
        "downloads": [],
        "hint": "Place GEM-X checkpoints under models/gemx/.",
    },
    "prompthmr": {
        "weights": [MODELS_DIR / "prompthmr", REF_DIR / "models" / "prompthmr"],
        "downloads": [],
        "hint": "Place PromptHMR checkpoints under models/prompthmr/.",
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


def smplx_dict_to_52(body: dict) -> np.ndarray:
    local_55 = np.concatenate([
        np.asarray(body["global_pose"]).reshape(1, 3, 3),
        np.asarray(body["body_pose"]).reshape(21, 3, 3),
        np.broadcast_to(np.eye(3), (3, 3, 3)),
        np.asarray(body["left_hand_pose"]).reshape(15, 3, 3),
        np.asarray(body["right_hand_pose"]).reshape(15, 3, 3),
    ], axis=0)
    return local_55[JOINTS_52_FROM_SMPLX]


class PearRunner:
    def __init__(self, device: str):
        sys.path.insert(0, str(REF_DIR))
        from mocap.pear.core import Pear
        self.engine = Pear(device=device)

    def step(self, rgb: np.ndarray, timestamp: float) -> bytes:
        import cv2
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        out = self.engine.track_frame(bgr, timestamp=timestamp)
        if not out:
            return pack_pose(timestamp, 0.0, np.array([0.0, 0.94, 0.0]), np.broadcast_to(np.eye(3), (52, 3, 3)).copy())
        actor = out[0]
        local_52 = smplx_dict_to_52(actor["body"])
        root = np.asarray(actor.get("root_pos", [0.0, 0.94, 0.0]), dtype=np.float32)
        return pack_pose(timestamp, 1.0, root, local_52)


class RefUpstreamRunner:
    """Adapter for ExMR, FlowHMR, GVHMR, GEM-X, and PromptHMR reference packages."""

    def __init__(self, model_name: str, ckpt_path: Path, device: str):
        self.model_name = model_name
        self.ckpt_path = ckpt_path
        self.device = device
        sys.path.insert(0, str(REF_DIR))
        if model_name == "exmr":
            upstream = REF_DIR / "third_party" / "ExMR"
            for sub in (upstream, upstream / "third_party" / "sapiens2", upstream / "third_party" / "hamer"):
                if sub.is_dir() and str(sub) not in sys.path:
                    sys.path.insert(0, str(sub))
            import mocap.exmr_backend as _exmr  # noqa: F401
        elif model_name == "flowhmr":
            upstream = REF_DIR / "third_party" / "FlowHMR"
            if upstream.is_dir() and str(upstream) not in sys.path:
                sys.path.insert(0, str(upstream))
            import mocap.flow_backend as _flow  # noqa: F401
        elif model_name == "gvhmr":
            upstream = REF_DIR / "third_party" / "GVHMR"
            if upstream.is_dir() and str(upstream) not in sys.path:
                sys.path.insert(0, str(upstream))
        elif model_name == "gemx":
            import mocap.gemx_pipeline as _gemx  # noqa: F401
        elif model_name == "prompthmr":
            import mocap.prompthmr_pipeline as _phmr  # noqa: F401
        raise RuntimeError(
            f"Loaded {model_name} runtime path ({ckpt_path}), but {model_name} requires sequence-level batch execution rather than single-frame live IPC."
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="pear")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--protocol-self-test", action="store_true")
    parser.add_argument("--fetch-hmr", action="store_true")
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
                runner = PearRunner(device=device)
            else:
                runner = RefUpstreamRunner(args.model, ckpt, device)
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
