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
import importlib.util
import json
import math
import os
import subprocess
import struct
import sys
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
else:
    np = None  # Imported inside prepare_pear() so missing numpy yields a structured JSON error.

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


def _smplx_array_to_52(raw_52: np.ndarray, opencv_yup: np.ndarray | None = None) -> np.ndarray:
    conv = _opencv_to_yup() if opencv_yup is None else opencv_yup
    arr = np.asarray(raw_52, dtype=np.float32).reshape(52, 3, 3)
    return np.concatenate([
        (conv @ arr[0]).reshape(1, 3, 3),
        arr[1:22],
        arr[22:37][KINARA_HAND_FROM_SMPLX],
        arr[37:52][KINARA_HAND_FROM_SMPLX],
    ], axis=0)


def smplx_dict_to_52(body: dict) -> np.ndarray:
    stacked = np.concatenate([
        np.asarray(body["global_pose"], dtype=np.float32).reshape(1, 3, 3),
        np.asarray(body["body_pose"], dtype=np.float32).reshape(21, 3, 3),
        np.asarray(body["left_hand_pose"], dtype=np.float32).reshape(15, 3, 3),
        np.asarray(body["right_hand_pose"], dtype=np.float32).reshape(15, 3, 3),
    ], axis=0)
    return _smplx_array_to_52(stacked)


def _crop_patch_256(
    rgb: np.ndarray,
    xyxy: np.ndarray,
    ratio: float = 1.25,
    dst: np.ndarray | None = None,
) -> np.ndarray:
    """Crops and warps an RGB image around [x1, y1, x2, y2] into a 256x256 square patch."""
    import cv2
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    half = 0.5 * max(x2 - x1, y2 - y1, 1.0) * ratio
    src = np.array([[cx - half, cy - half], [cx + half, cy - half], [cx - half, cy + half]], dtype=np.float32)
    dst_pts = np.array([[0.0, 0.0], [256.0, 0.0], [0.0, 256.0]], dtype=np.float32)
    mat = cv2.getAffineTransform(src, dst_pts)
    if dst is not None:
        cv2.warpAffine(rgb, mat, (256, 256), dst=dst, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return dst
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


_PATCHED_SDPA_CLASSES: set[type] = set()


def _patch_pear_sdpa() -> None:
    import torch.nn.functional as F
    from models.backbones.vit import Attention as VitAttention
    from models.smplx.pose_transformer import (
        Attention as TransformerAttention,
        CrossAttention as TransformerCrossAttention,
    )

    if VitAttention not in _PATCHED_SDPA_CLASSES:
        def _vit_sdpa(self, x):
            b, n, _ = x.shape
            qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            drop_p = self.attn_drop.p if self.training else 0.0
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, scale=self.scale)
            return self.proj_drop(self.proj(out.transpose(1, 2).reshape(b, n, -1)))

        VitAttention.forward = _vit_sdpa  # type: ignore[method-assign]
        _PATCHED_SDPA_CLASSES.add(VitAttention)

    if TransformerAttention not in _PATCHED_SDPA_CLASSES:
        def _tf_sdpa(self, x):
            b, n, _ = x.shape
            q, k, v = (
                t.reshape(b, n, self.heads, -1).transpose(1, 2)
                for t in self.to_qkv(x).chunk(3, dim=-1)
            )
            drop_p = self.dropout.p if self.training else 0.0
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, scale=self.scale)
            return self.to_out(out.transpose(1, 2).reshape(b, n, -1))

        TransformerAttention.forward = _tf_sdpa  # type: ignore[method-assign]
        _PATCHED_SDPA_CLASSES.add(TransformerAttention)

    if TransformerCrossAttention not in _PATCHED_SDPA_CLASSES:
        def _tf_cross_sdpa(self, x, context=None, idx=0):
            ctx = x if context is None else context
            b, nq, _ = x.shape
            nc = ctx.shape[1]
            q = self.to_q(x).reshape(b, nq, self.heads, -1).transpose(1, 2)
            k, v = (
                t.reshape(b, nc, self.heads, -1).transpose(1, 2)
                for t in self.to_kv(ctx).chunk(2, dim=-1)
            )
            drop_p = self.dropout.p if self.training else 0.0
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, scale=self.scale)
            return self.to_out(out.transpose(1, 2).reshape(b, nq, -1))

        TransformerCrossAttention.forward = _tf_cross_sdpa  # type: ignore[method-assign]
        _PATCHED_SDPA_CLASSES.add(TransformerCrossAttention)


def _configure_pear_cuda(model, device: str):
    import torch

    if not str(device).startswith("cuda"):
        return model, torch.float32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    _patch_pear_sdpa()
    if os.environ.get("KINARA_HMR_FP32") == "1":
        return model, torch.float32
    return model.half(), torch.float16


class PearRunner:
    def __init__(self, engine_dir: Path, ckpt_path: Path, device: str):
        import torch
        from omegaconf import OmegaConf

        # PEAR loads its mean-pose asset relative to cwd. This worker is a
        # dedicated process; the checkpoint, detector and video paths are absolute.
        os.chdir(engine_dir)
        sys.path.insert(0, str(engine_dir))
        # Fall back to the bundled pure-Python pytorch3d.transforms subset if full
        # pytorch3d is not installed in the active environment (never shadow real pytorch3d).
        if importlib.util.find_spec("pytorch3d") is None:
            pear_pkgs = TOOLS_DIR / "pear_packages"
            if pear_pkgs.is_dir():
                sys.path.append(str(pear_pkgs))
        from models.pipeline.ehm_pipeline import Ehm_Pipeline

        cfg = OmegaConf.load(engine_dir / "configs" / "infer.yaml")
        cfg.TRAIN.batch_size = 1
        self.device = device
        self.model = Ehm_Pipeline(cfg)
        load_pear_weights(self.model, torch.load(ckpt_path, map_location="cpu", weights_only=True))
        self.model = self.model.to(device).eval()
        self.model, self.model_dtype = _configure_pear_cuda(self.model, device)
        self._opencv_yup = _opencv_to_yup()
        self._nominal_root = np.array([0.0, 0.94, 0.0], dtype=np.float32)

        self._pear_graph = None
        self._pinned_patch_u8 = None
        self._pinned_patch_np: np.ndarray | None = None
        self._pear_static_u8 = None
        self._pear_static_out = None
        self._init_pear_graph()

        self.detector = None
        self._det_imgsz = 480
        self._det_conf = 0.35
        self._detect_kwargs = {
            "device": self.device,
            "classes": [0],
            "conf": self._det_conf,
            "imgsz": self._det_imgsz,
            "verbose": False,
        }
        self._yolo_graph = None
        self._yolo_static_u8 = None
        self._yolo_static_out = None
        self._pinned_yolo_u8 = None
        self._pinned_yolo_np: np.ndarray | None = None
        self._yolo_last_hw: tuple[int, int] | None = None
        self._yolo_letterbox: tuple[float, int, int, int, int] | None = None
        self._tv_nms = None

        yolo_path = MODELS_DIR / "yolo" / "yolov8s.pt"
        if yolo_path.is_file():
            try:
                from ultralytics import YOLO

                self.detector = YOLO(str(yolo_path))
                if str(self.device).startswith("cuda"):
                    self._init_yolo_graph()
            except ImportError as exc:
                print(f"PEAR: optional YOLO detector unavailable ({exc}); using full-frame crops", file=sys.stderr)
        else:
            print(f"PEAR: no optional detector at {yolo_path}; using full-frame crops", file=sys.stderr)
        self.prev_box: np.ndarray | None = None
        self.missed_frames: int = 0

    def _init_pear_graph(self) -> None:
        import torch

        if not str(self.device).startswith("cuda") or os.environ.get("KINARA_HMR_NO_CUDAGRAPH") == "1":
            return
        head = getattr(self.model, "head", None)
        if not (
            hasattr(self.model, "backbone")
            and head is not None
            and hasattr(head, "transformer")
            and hasattr(head, "smplx_poses_decoder")
            and hasattr(head, "init_body_pose")
            and hasattr(head, "rot6d_to_rotmat")
        ):
            return

        mean_255 = (
            torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=self.model_dtype).view(1, 3, 1, 1) * 255.0
        )
        inv_std_255 = (
            1.0 / torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=self.model_dtype).view(1, 3, 1, 1)
        ) / 255.0
        zero_tok = torch.zeros((1, 1, 1), device=self.device, dtype=self.model_dtype)
        init_body_132 = head.init_body_pose[:, :132].detach().to(device=self.device, dtype=self.model_dtype).clone()
        opencv_yup_gpu = torch.from_numpy(self._opencv_yup).to(self.device)
        hand_indices = [22 + i for i in KINARA_HAND_FROM_SMPLX] + [37 + i for i in KINARA_HAND_FROM_SMPLX]
        hand_idx_gpu = torch.tensor(hand_indices, device=self.device, dtype=torch.long)
        # Keep every GPU tensor captured by the CUDA graph alive on `self`.
        self._pear_constants = (
            mean_255,
            inv_std_255,
            zero_tok,
            init_body_132,
            opencv_yup_gpu,
            hand_idx_gpu,
        )

        def _forward_kinara_52(u8_hwc: torch.Tensor) -> torch.Tensor:
            inp = (u8_hwc[:, :, 32:-32, :].permute(0, 3, 1, 2).to(dtype=self.model_dtype) - mean_255) * inv_std_255
            feats = self.model.backbone(inp)
            xf = feats.flatten(2).transpose(1, 2)
            token_out = head.transformer(zero_tok, context=xf).squeeze(1)
            smplx_pose = head.smplx_poses_decoder(token_out)
            first_132 = smplx_pose[:, :132] + init_body_132
            all_6d = torch.cat((first_132, smplx_pose[:, 132:312]), dim=1).reshape(1, 52, 6)
            raw_52 = head.rot6d_to_rotmat(all_6d).squeeze(0).float()
            root = (opencv_yup_gpu @ raw_52[0]).unsqueeze(0)
            return torch.cat((root, raw_52[1:22], raw_52[hand_idx_gpu]), dim=0)

        pinned = torch.empty((1, 256, 256, 3), dtype=torch.uint8, pin_memory=True)
        static_in = torch.zeros((1, 256, 256, 3), device=self.device, dtype=torch.uint8)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(stream):
            for _ in range(3):
                _ = _forward_kinara_52(static_in)
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph):
            static_out = _forward_kinara_52(static_in)
        torch.cuda.synchronize()

        self._pinned_patch_u8 = pinned
        self._pinned_patch_np = pinned.numpy()[0]
        self._pear_static_u8 = static_in
        self._pear_static_out = static_out
        self._pear_graph = graph

    def _init_yolo_graph(self) -> None:
        import torch
        import torchvision.ops

        if os.environ.get("KINARA_HMR_NO_CUDAGRAPH") == "1":
            return
        det_model = getattr(self.detector, "model", None)
        if det_model is None:
            return
        try:
            det_model.to(self.device).eval()
            if hasattr(det_model, "fuse"):
                det_model.fuse()
            det_model.half()

            sz = self._det_imgsz
            pinned = torch.full((sz, sz, 3), 114, dtype=torch.uint8, pin_memory=True)
            static_in = torch.zeros((sz, sz, 3), device=self.device, dtype=torch.uint8)

            def _forward_yolo(u8_hwc: torch.Tensor) -> torch.Tensor:
                inp = u8_hwc.permute(2, 0, 1).unsqueeze(0).half() * (1.0 / 255.0)
                return det_model(inp)[0][0, :5, :]

            with torch.inference_mode():
                probe = det_model(torch.zeros((1, 3, sz, sz), device=self.device, dtype=torch.float16))
            if not (isinstance(probe, (tuple, list)) and torch.is_tensor(probe[0]) and probe[0].ndim == 3 and probe[0].shape[0] == 1 and probe[0].shape[1] >= 5):
                return

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.inference_mode(), torch.cuda.stream(stream):
                for _ in range(3):
                    _ = _forward_yolo(static_in)
            torch.cuda.current_stream().wait_stream(stream)

            graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(graph):
                static_out = _forward_yolo(static_in)
            torch.cuda.synchronize()

            self._tv_nms = torchvision.ops.nms
            self._pinned_yolo_u8 = pinned
            self._pinned_yolo_np = pinned.numpy()
            self._yolo_static_u8 = static_in
            self._yolo_static_out = static_out
            self._yolo_graph = graph
        except Exception as exc:
            print(f"PEAR: YOLO CUDA graph disabled ({exc}); falling back to ultralytics predict", file=sys.stderr)
            self._yolo_graph = None

    def _detect_boxes(self, rgb: np.ndarray) -> np.ndarray:
        import cv2

        yolo_graph = self._yolo_graph
        if yolo_graph is None:
            assert self.detector is not None
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            res = self.detector.predict(bgr, **self._detect_kwargs)[0]
            return res.boxes.xyxy.detach().cpu().numpy()

        import torch

        pinned_yolo_np = self._pinned_yolo_np
        pinned_yolo_u8 = self._pinned_yolo_u8
        yolo_static_u8 = self._yolo_static_u8
        yolo_static_out = self._yolo_static_out
        tv_nms = self._tv_nms
        assert (
            pinned_yolo_np is not None
            and pinned_yolo_u8 is not None
            and yolo_static_u8 is not None
            and yolo_static_out is not None
            and tv_nms is not None
        )

        h, w = rgb.shape[:2]
        sz = self._det_imgsz
        if self._yolo_last_hw != (h, w) or self._yolo_letterbox is None:
            scale = min(sz / w, sz / h)
            nw = min(max(int(round(w * scale)), 1), sz)
            nh = min(max(int(round(h * scale)), 1), sz)
            left = min(max(int(round((sz - nw) * 0.5 - 0.1)), 0), sz - nw)
            top = min(max(int(round((sz - nh) * 0.5 - 0.1)), 0), sz - nh)
            pinned_yolo_np.fill(114)
            self._yolo_letterbox = (scale, nw, nh, left, top)
            self._yolo_last_hw = (h, w)
        scale, nw, nh, left, top = self._yolo_letterbox

        cv2.resize(rgb, (nw, nh), dst=pinned_yolo_np[top:top + nh, left:left + nw], interpolation=cv2.INTER_LINEAR)
        with torch.inference_mode():
            yolo_static_u8.copy_(pinned_yolo_u8, non_blocking=True)
            yolo_graph.replay()
            pred = yolo_static_out
            scores = pred[4]
            keep = scores > self._det_conf
            if not keep.any().item():
                return np.empty((0, 4), dtype=np.float32)
            cand_scores = scores[keep].float()
            cand_xywh = pred[:4, keep].float().t()
            if cand_scores.numel() > 256:
                top_vals, top_idx = torch.topk(cand_scores, 256)
                cand_scores = top_vals
                cand_xywh = cand_xywh[top_idx]
            cx, cy, bw, bh = cand_xywh[:, 0], cand_xywh[:, 1], cand_xywh[:, 2], cand_xywh[:, 3]
            xyxy = torch.stack((cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh), dim=1)
            if cand_scores.numel() > 1:
                xyxy = xyxy[tv_nms(xyxy, cand_scores, 0.7)]
            boxes = xyxy.cpu().numpy()
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / scale, 0.0, float(w))
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / scale, 0.0, float(h))
        return boxes

    def _predict_pinned_rotations(self) -> np.ndarray:
        import torch

        pear_graph = self._pear_graph
        pear_static_u8 = self._pear_static_u8
        pinned_patch_u8 = self._pinned_patch_u8
        pear_static_out = self._pear_static_out
        assert (
            pear_graph is not None
            and pear_static_u8 is not None
            and pinned_patch_u8 is not None
            and pear_static_out is not None
        )

        with torch.inference_mode():
            pear_static_u8.copy_(pinned_patch_u8, non_blocking=True)
            pear_graph.replay()
            local_52 = pear_static_out.cpu().numpy()
        if not np.isfinite(local_52).all():
            raise RuntimeError("PEAR returned non-finite joint rotations")
        return local_52

    def predict_rotations(self, patch: np.ndarray) -> np.ndarray:
        if self._pear_graph is not None:
            pinned_patch_np = self._pinned_patch_np
            assert pinned_patch_np is not None
            if patch is not pinned_patch_np:
                np.copyto(pinned_patch_np, patch)
            return self._predict_pinned_rotations()

        import torch

        inp = (
            torch.from_numpy(patch)
            .to(self.device, non_blocking=True)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(dtype=self.model_dtype)
        ) * (1.0 / 255.0)
        with torch.inference_mode():
            out = self.model(inp)
            body = out["body_param"]
            raw_52 = torch.cat([
                body["global_pose"].reshape(1, 3, 3),
                body["body_pose"].reshape(21, 3, 3),
                body["left_hand_pose"].reshape(15, 3, 3),
                body["right_hand_pose"].reshape(15, 3, 3),
            ], dim=0).float().cpu().numpy()
        local_52 = _smplx_array_to_52(raw_52, self._opencv_yup)
        if not np.isfinite(local_52).all():
            raise RuntimeError("PEAR returned non-finite joint rotations")
        return local_52

    @staticmethod
    def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
        ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
        ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
        area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
        return inter / max(area_a + area_b - inter, 1e-6)

    def _select_box(self, boxes: np.ndarray) -> np.ndarray:
        prev = self.prev_box
        if prev is None:
            return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        # Prefer the box with strong temporal overlap while breaking ties by area.
        best = max(
            boxes,
            key=lambda b: self._box_iou(b, prev) * 4.0 + ((b[2] - b[0]) * (b[3] - b[1])) * 1e-6,
        )
        if self._box_iou(best, prev) > 0.30:
            return (0.65 * best + 0.35 * prev).astype(np.float32)
        return best

    def step(self, rgb: np.ndarray, timestamp: float) -> bytes:
        h, w = rgb.shape[:2]
        box = None
        conf = 1.0
        if self.detector is not None:
            boxes = self._detect_boxes(rgb)
            if len(boxes):
                box = self._select_box(boxes)
                self.prev_box = box
                self.missed_frames = 0
        if box is None:
            self.missed_frames += 1
            if self.prev_box is not None and self.missed_frames <= 15:
                box = self.prev_box
                conf = 0.5
            else:
                self.prev_box = None
                box = np.array([0.0, 0.0, float(w), float(h)], dtype=np.float32)
                conf = 0.0 if self.detector is not None else 1.0

        patch = _crop_patch_256(rgb, box, dst=self._pinned_patch_np)
        local_52 = self._predict_pinned_rotations() if self._pear_graph is not None else self.predict_rotations(patch)
        # Upstream provides crop-relative camera parameters, not world root motion.
        # Keep the avatar at its nominal height rather than inventing a trajectory.
        return pack_pose(timestamp, conf, self._nominal_root, local_52)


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
        if runner.detector is not None:
            runner._detect_boxes(np.zeros((480, 480, 3), dtype=np.uint8))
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
    video_path: str | None = None
    runner: PearRunner | None = None
    try:
        if args.protocol_self_test:
            device = "cpu"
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
            assert runner is not None and video_path is not None
            return _run_batch_video(runner, video_path, stdout)
        return stream_frames(runner, stdout)
    except Exception:
        traceback.print_exc()
        return 1


def _read_exact_into(stream, mv: memoryview) -> int:
    pos = 0
    n = len(mv)
    while pos < n:
        got = stream.readinto(mv[pos:])
        if not got:
            return pos
        pos += got
    return pos


def stream_frames(runner, stdout) -> int:
    stdin = sys.stdin.buffer
    hdr_struct = struct.Struct("<IId")
    frame_buf = bytearray()

    while True:
        hdr = stdin.read(hdr_struct.size)
        if not hdr or len(hdr) < hdr_struct.size:
            break
        w, h, ts = hdr_struct.unpack(hdr)
        nbytes = w * h * 3
        if len(frame_buf) != nbytes:
            frame_buf = bytearray(nbytes)
        if _read_exact_into(stdin, memoryview(frame_buf)) < nbytes:
            break
        if runner is None:
            pkt = pack_self_test_pose(ts)
        else:
            rgb = np.frombuffer(frame_buf, dtype=np.uint8).reshape(h, w, 3)
            pkt = runner.step(rgb, ts)
        stdout.write(pkt)
        stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
