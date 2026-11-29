"""Thin PyTorch HMR IPC worker for Kinara (`pear`, `exmr`, `flowhmr`, `gvhmr`, `gemx`, `prompthmr`).

Reads raw frames from stdin (`<II d` width, height, timestamp + RGB24 bytes) and emits binary
Mixamo 52-bone poses on stdout (`2s I d f 3f 468f` -> magic `KP`, status, timestamp, conf, root, local 3x3).
Fails explicitly on startup if the requested HMR PyTorch checkpoints are not installed.
"""
from __future__ import annotations

import argparse
import json
import os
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
        "hint": "Download pear_model.pt from BestWJH/PEAR_models and SMPL-X/FLAME geometry into models/pear/.",
    },
    "exmr": {
        "weights": [MODELS_DIR / "exmr", REF_DIR / "models" / "exmr"],
        "hint": "Place ExMR PyTorch checkpoints under models/exmr/.",
    },
    "flowhmr": {
        "weights": [MODELS_DIR / "flowhmr", REF_DIR / "models" / "flowhmr"],
        "hint": "Place FlowHMR PyTorch checkpoints under models/flowhmr/.",
    },
    "gvhmr": {
        "weights": [MODELS_DIR / "gvhmr", REF_DIR / "models" / "gvhmr"],
        "hint": "Place GVHMR PyTorch checkpoints under models/gvhmr/.",
    },
    "gemx": {
        "weights": [MODELS_DIR / "gemx", REF_DIR / "models" / "gemx"],
        "hint": "Place GEM-X PyTorch checkpoints under models/gemx/.",
    },
    "prompthmr": {
        "weights": [MODELS_DIR / "prompthmr", REF_DIR / "models" / "prompthmr"],
        "hint": "Place PromptHMR PyTorch checkpoints under models/prompthmr/.",
    },
}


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


class PearRunner:
    def __init__(self, device: str):
        sys.path.insert(0, str(REF_DIR))
        from mocap.pear.core import Pear
        self.engine = Pear(device=device)

    def step(self, rgb: np.ndarray, timestamp: float) -> bytes:
        import cv2
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        out = self.engine.track_frame(bgr, timestamp=timestamp)
        if not out:
            return pack_pose(timestamp, 0.0, np.array([0.0, 0.94, 0.0]), np.broadcast_to(np.eye(3), (52, 3, 3)).copy())
        actor = out[0]
        body = actor["body"]
        local_55 = np.concatenate([
            np.asarray(body["global_pose"]).reshape(1, 3, 3),
            np.asarray(body["body_pose"]).reshape(21, 3, 3),
            np.broadcast_to(np.eye(3), (3, 3, 3)),
            np.asarray(body["left_hand_pose"]).reshape(15, 3, 3),
            np.asarray(body["right_hand_pose"]).reshape(15, 3, 3),
        ], axis=0)
        local_52 = local_55[JOINTS_52_FROM_SMPLX]
        root = np.asarray(actor.get("root_pos", [0.0, 0.94, 0.0]), dtype=np.float32)
        return pack_pose(timestamp, 1.0, root, local_52)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="pear")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--protocol-self-test", action="store_true")
    args = parser.parse_args()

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
                raise RuntimeError(
                    f"Checkpoint found at {ckpt}, integrate {args.model} per-frame adapter from ref/mocap/ for live IPC."
                )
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
