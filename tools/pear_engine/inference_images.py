import argparse
import glob
import importlib
import importlib.util
import os
from pathlib import Path
import re
import sys

import cv2
from huggingface_hub import hf_hub_download
from lightning.fabric import seed_everything
import numpy as np
from omegaconf import OmegaConf
import torch
import torchvision.transforms as transforms
from ultralytics import YOLO
from ultralytics.engine.results import Results

ENGINE_DIR = Path(__file__).resolve().parent
TOOLS_DIR = ENGINE_DIR.parent
ROOT_DIR = TOOLS_DIR.parent

if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

# Fall back to the bundled pure-Python pytorch3d.transforms subset when full
# pytorch3d is not installed in the active environment.
if importlib.util.find_spec("pytorch3d") is None:
    _PEAR_PKGS = TOOLS_DIR / "pear_packages"
    if _PEAR_PKGS.is_dir() and str(_PEAR_PKGS) not in sys.path:
        sys.path.append(str(_PEAR_PKGS))

from models.pipeline.ehm_pipeline import Ehm_Pipeline


def _device_parser_fallback(str_device: str):
    def parser_dash(token: str):
        parts = token.split("-")
        return list(range(int(parts[0]), int(parts[-1]) + 1))

    if "cpu" in str_device:
        return ["cpu"]
    res = []
    for part in str_device.split(","):
        part = part.strip()
        if part:
            res.extend(parser_dash(part))
    return res


def _add_extra_cfgs_fallback(meta_cfg):
    OmegaConf.set_readonly(meta_cfg, False)
    if "with_smplx_gaussian" not in meta_cfg.MODEL:
        meta_cfg.MODEL["with_smplx_gaussian"] = True
    OmegaConf.set_readonly(meta_cfg, True)
    return meta_cfg


def _load_config_helpers():
    try:
        from utils.general_utils import ConfigDict, add_extra_cfgs, device_parser

        return ConfigDict, device_parser, add_extra_cfgs
    except ImportError:
        def _load_cfg(model_config_path=None):
            if not model_config_path or not os.path.exists(model_config_path):
                raise FileNotFoundError(f"{model_config_path} was not found.")
            return OmegaConf.load(model_config_path)

        return _load_cfg, _device_parser_fallback, _add_extra_cfgs_fallback


def _images_to_video(img_dir: str, output_path: str, fps: int = 30) -> None:
    try:
        from utils.get_video import images_to_video

        images_to_video(img_dir, output_path, fps=fps)
        return
    except ImportError:
        pass

    img_files = glob.glob(os.path.join(img_dir, "*.jpg")) + glob.glob(os.path.join(img_dir, "*.png"))
    img_files.sort(key=lambda p: int(nums[-1]) if (nums := re.findall(r"\d+", p)) else -1)
    if not img_files:
        raise ValueError(f"No output images found in {img_dir} to assemble video.")

    first = cv2.imread(img_files[0])
    if first is None:
        raise IOError(f"Fail to read {img_files[0]}")
    h, w = first.shape[:2]
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {output_path}")
    try:
        for path in img_files:
            frame = cv2.imread(path)
            if frame is None:
                continue
            if frame.shape[:2] != (h, w):
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
            writer.write(frame)
    finally:
        writer.release()
    print(f"Saved video to {output_path} ({len(img_files)} frames, fps={fps})")


def _load_rendering_deps():
    try:
        ehm_mod = importlib.import_module("models.modules.ehm")
        gfx_mod = importlib.import_module("utils.graphics_utils")
        renderer_mod = importlib.import_module("models.modules.renderer.body_renderer")
        p3d_renderer = importlib.import_module("pytorch3d.renderer")
    except ImportError as exc:
        raise RuntimeError(
            "Full PyTorch3D (including pytorch3d.structures, pytorch3d.renderer, and pytorch3d.io) "
            "and rendering dependencies (e.g. trimesh) are required to run inference_images.py. "
            f"Original import error: {exc}"
        ) from exc

    return (
        ehm_mod.EHM_v2,
        gfx_mod.GS_Camera,
        renderer_mod.Renderer2,
        p3d_renderer.PointLights,
    )


def calculate_iou(bbox1, bbox2):
    # Calculate the Intersection over Union (IoU) between two bounding boxes
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])

    intersection_area = max(0, x2 - x1 + 1) * max(0, y2 - y1 + 1)

    bbox1_area = max(0, bbox1[2] - bbox1[0] + 1) * max(0, bbox1[3] - bbox1[1] + 1)
    bbox2_area = max(0, bbox2[2] - bbox2[0] + 1) * max(0, bbox2[3] - bbox2[1] + 1)

    union_area = bbox1_area + bbox2_area - intersection_area
    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


def non_max_suppression(bboxes, iou_threshold):
    # Sort the bounding boxes by their confidence scores
    bboxes = sorted(bboxes, key=lambda x: x[4], reverse=True)
    selected_bboxes = []

    while len(bboxes) > 0:
        current_bbox = bboxes[0]
        selected_bboxes.append(current_bbox)
        bboxes = [bbox for bbox in bboxes[1:] if calculate_iou(current_bbox, bbox) < iou_threshold]

    return selected_bboxes


def pad_and_resize(img, target_size=512):
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid image shape: {img.shape}")

    scale = min(target_size / h, target_size / w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    padded_img = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    padded_img[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized_img

    return padded_img


def build_cameras_kwargs(batch_size: int, focal_length: float, device: str | torch.device = "cuda"):
    screen_size = torch.tensor([1024, 1024], dtype=torch.float32, device=device)[None].repeat(batch_size, 1)
    cameras_kwargs = {
        "principal_point": torch.zeros(batch_size, 2, dtype=torch.float32, device=device),
        "focal_length": focal_length,
        "image_size": screen_size,
        "device": device,
    }
    return cameras_kwargs


def load_img(path, order="RGB", scale=2):
    img = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if not isinstance(img, np.ndarray):
        raise IOError(f"Fail to read {path}")

    if order == "RGB":
        img = img[:, :, ::-1].copy()

    if scale != 1:
        h, w = img.shape[:2]
        img = cv2.resize(
            img,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_CUBIC,
        )

    return img.astype(np.float32)


def get_bbox(joint_img, joint_valid, extend_ratio=1.2):
    x_img, y_img = joint_img[:, 0], joint_img[:, 1]
    x_img = x_img[joint_valid == 1]
    y_img = y_img[joint_valid == 1]
    if x_img.size == 0 or y_img.size == 0:
        return None

    xmin = min(x_img)
    ymin = min(y_img)
    xmax = max(x_img)
    ymax = max(y_img)

    x_center = (xmin + xmax) / 2.0
    width = xmax - xmin
    xmin = x_center - 0.5 * width * extend_ratio
    xmax = x_center + 0.5 * width * extend_ratio

    y_center = (ymin + ymax) / 2.0
    height = ymax - ymin
    ymin = y_center - 0.5 * height * extend_ratio
    ymax = y_center + 0.5 * height * extend_ratio

    return np.array([xmin, ymin, xmax - xmin, ymax - ymin]).astype(np.float32)


def sanitize_bbox(bbox, img_width, img_height):
    x, y, w, h = bbox
    x1 = np.max((0, x))
    y1 = np.max((0, y))
    x2 = np.min((img_width - 1, x1 + np.max((0, w - 1))))
    y2 = np.min((img_height - 1, y1 + np.max((0, h - 1))))
    if w * h > 0 and x2 > x1 and y2 > y1:
        return np.array([x1, y1, x2 - x1, y2 - y1])
    return None


def process_bbox(bbox, img_width, img_height, input_img_shape, ratio=1.25):
    bbox = sanitize_bbox(bbox, img_width, img_height)
    if bbox is None:
        return None

    w = bbox[2]
    h = bbox[3]
    c_x = bbox[0] + w / 2.0
    c_y = bbox[1] + h / 2.0
    aspect_ratio = input_img_shape[1] / input_img_shape[0]
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    elif w < aspect_ratio * h:
        w = h * aspect_ratio
    bbox[2] = w * ratio
    bbox[3] = h * ratio
    bbox[0] = c_x - bbox[2] / 2.0
    bbox[1] = c_y - bbox[3] / 2.0

    return bbox.astype(np.float32)


def rotate_2d(pt_2d, rot_rad):
    x = pt_2d[0]
    y = pt_2d[1]
    sn, cs = np.sin(rot_rad), np.cos(rot_rad)
    xx = x * cs - y * sn
    yy = x * sn + y * cs
    return np.array([xx, yy], dtype=np.float32)


def gen_trans_from_patch_cv(c_x, c_y, src_width, src_height, dst_width, dst_height, scale, rot, inv=False):
    src_w = src_width * scale
    src_h = src_height * scale
    src_center = np.array([c_x, c_y], dtype=np.float32)

    rot_rad = np.pi * rot / 180
    src_downdir = rotate_2d(np.array([0, src_h * 0.5], dtype=np.float32), rot_rad)
    src_rightdir = rotate_2d(np.array([src_w * 0.5, 0], dtype=np.float32), rot_rad)

    dst_w = dst_width
    dst_h = dst_height
    dst_center = np.array([dst_w * 0.5, dst_h * 0.5], dtype=np.float32)
    dst_downdir = np.array([0, dst_h * 0.5], dtype=np.float32)
    dst_rightdir = np.array([dst_w * 0.5, 0], dtype=np.float32)

    src = np.zeros((3, 2), dtype=np.float32)
    src[0, :] = src_center
    src[1, :] = src_center + src_downdir
    src[2, :] = src_center + src_rightdir

    dst = np.zeros((3, 2), dtype=np.float32)
    dst[0, :] = dst_center
    dst[1, :] = dst_center + dst_downdir
    dst[2, :] = dst_center + dst_rightdir

    if inv:
        trans = cv2.getAffineTransform(dst.astype(np.float32), src.astype(np.float32))
    else:
        trans = cv2.getAffineTransform(src.astype(np.float32), dst.astype(np.float32))

    return trans.astype(np.float32)


def generate_patch_image(cvimg, bbox, scale, rot, do_flip, out_shape):
    img = cvimg.copy()
    _, img_width, _ = img.shape

    bb_c_x = float(bbox[0] + 0.5 * bbox[2])
    bb_c_y = float(bbox[1] + 0.5 * bbox[3])
    bb_width = float(bbox[2])
    bb_height = float(bbox[3])

    if do_flip:
        img = img[:, ::-1, :]
        bb_c_x = img_width - bb_c_x - 1

    trans = gen_trans_from_patch_cv(bb_c_x, bb_c_y, bb_width, bb_height, out_shape[1], out_shape[0], scale, rot)
    img_patch = cv2.warpAffine(img, trans, (int(out_shape[1]), int(out_shape[0])), flags=cv2.INTER_LINEAR)
    img_patch = img_patch.astype(np.float32)
    inv_trans = gen_trans_from_patch_cv(
        bb_c_x, bb_c_y, bb_width, bb_height, out_shape[1], out_shape[0], scale, rot, inv=True
    )

    return img_patch, trans, inv_trans


def _resolve_device(devices: str, device_parser) -> torch.device:
    target_devices = device_parser(devices)
    if not target_devices or target_devices[0] == "cpu" or not torch.cuda.is_available():
        if target_devices and target_devices[0] != "cpu" and not torch.cuda.is_available():
            print("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(f"cuda:{target_devices[0]}")


def _resolve_pear_checkpoint() -> str:
    env_ckpt = os.environ.get("KINARA_HMR_CHECKPOINT")
    if env_ckpt:
        ckpt_path = Path(env_ckpt).expanduser().resolve()
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"KINARA_HMR_CHECKPOINT does not point to a file: {ckpt_path}")
        return str(ckpt_path)

    for candidate in (
        ROOT_DIR / "models" / "pear" / "pear_model.pt",
        ROOT_DIR.parent / "models" / "pear" / "pear_model.pt",
        ENGINE_DIR / "model_zoo" / "pear_model.pt",
    ):
        if candidate.is_file():
            return str(candidate)

    return hf_hub_download(repo_id="BestWJH/PEAR_models", filename="pear_model.pt", repo_type="model")


def _resolve_yolo_model() -> str:
    for candidate in (
        ENGINE_DIR / "model_zoo" / "yolov8x.pt",
        ROOT_DIR / "models" / "yolo" / "yolov8s.pt",
        ROOT_DIR.parent / "models" / "yolo" / "yolov8s.pt",
    ):
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        "YOLO checkpoint not found. Expected ./model_zoo/yolov8x.pt under pear_engine or models/yolo/yolov8s.pt."
    )


def inference(config_name, devices, input_path=None, output_path=None):
    if not input_path:
        raise ValueError("input_path must be provided.")
    if not output_path:
        raise ValueError("output_path must be provided.")

    input_dir = Path(input_path).expanduser().resolve()
    output_dir = Path(output_path).expanduser().resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"input_path is not a directory: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    ConfigDict, device_parser, add_extra_cfgs = _load_config_helpers()
    EHM_v2, GS_Camera, BodyRenderer, PointLights = _load_rendering_deps()

    config_path = ENGINE_DIR / "configs" / f"{config_name}.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    smplx_dir = ENGINE_DIR / "assets" / "SMPLX"
    flame_dir = ENGINE_DIR / "assets" / "FLAME"
    if not (smplx_dir / "smplx_tex.obj").is_file() or not flame_dir.is_dir():
        raise FileNotFoundError(
            f"Incomplete PEAR rendering assets under {ENGINE_DIR / 'assets'}. "
            "Mesh rendering requires full SMPLX (including smplx_tex.obj) and FLAME assets."
        )

    # Ehm_Pipeline's SMPLX head loads assets/SMPLX/smpl_mean_params.npz relative to cwd.
    os.chdir(ENGINE_DIR)

    meta_cfg = ConfigDict(model_config_path=str(config_path))
    meta_cfg = add_extra_cfgs(meta_cfg)
    seed_everything(10)
    device = _resolve_device(devices, device_parser)
    print(str(meta_cfg))

    body_renderer = BodyRenderer(str(smplx_dir), 1024, device=str(device), focal_length=24.0).to(device)

    ehm_basemodel = _resolve_pear_checkpoint()
    ehm_model = Ehm_Pipeline(meta_cfg)
    _state = torch.load(ehm_basemodel, map_location="cpu", weights_only=True)
    ehm_model.backbone.load_state_dict(_state["backbone"], strict=False)
    ehm_model.head.load_state_dict(_state["head"], strict=False)
    ehm_model = ehm_model.to(device).eval()

    ehm = EHM_v2(str(flame_dir), str(smplx_dir)).to(device).eval()
    lights = PointLights(device=device, location=[[0.0, -1.0, -10.0]])

    detector = YOLO(_resolve_yolo_model())

    image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff")
    image_paths = sorted(
        str(input_dir / f)
        for f in os.listdir(input_dir)
        if f.lower().endswith(image_extensions)
    )
    if not image_paths:
        print(f"No input images found in {input_dir}")
        return

    transform = transforms.ToTensor()
    saved_images = 0

    with torch.no_grad():
        for img_path in image_paths:
            img_name = os.path.splitext(os.path.basename(img_path))[0]
            original_img = load_img(img_path)
            original_img_height, original_img_width = original_img.shape[:2]

            vis_img = cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR)
            yolo_input = np.clip(vis_img, 0, 255).astype(np.uint8)
            pred = next(
                iter(
                    detector.predict(
                        yolo_input,
                        device=str(device),
                        classes=0,
                        conf=0.5,
                        save=False,
                        verbose=False,
                    )
                ),
                None,
            )
            if not isinstance(pred, Results) or pred.boxes is None:
                continue
            xyxy = pred.boxes.xyxy
            yolo_bbox = xyxy.detach().cpu().numpy() if isinstance(xyxy, torch.Tensor) else np.asarray(xyxy)

            if len(yolo_bbox) < 1:
                continue

            rendered_count = 0
            for box in yolo_bbox:
                yolo_bbox_xywh = np.array(
                    [box[0], box[1], abs(box[2] - box[0]), abs(box[3] - box[1])],
                    dtype=np.float32,
                )

                bbox = process_bbox(
                    bbox=yolo_bbox_xywh,
                    img_width=original_img_width,
                    img_height=original_img_height,
                    input_img_shape=[256, 256],
                    ratio=1.25,
                )
                if bbox is None:
                    continue

                img_patch, _, inv_trans = generate_patch_image(
                    cvimg=original_img,
                    bbox=bbox,
                    scale=1.0,
                    rot=0.0,
                    do_flip=False,
                    out_shape=[256, 256],
                )

                img_patch = transform(img_patch.astype(np.float32)) / 255.0
                img_patch = img_patch.unsqueeze(0).to(device)

                outputs = ehm_model(img_patch)
                pd_smplx_dict = ehm(outputs["body_param"], outputs["flame_param"], pose_type="aa")

                pd_camera = GS_Camera(
                    **build_cameras_kwargs(1, 24, device=device),
                    R=outputs["pd_cam"][0:1, :3, :3],
                    T=outputs["pd_cam"][0:1, :3, 3],
                )

                pd_mesh_img = body_renderer.render_mesh(
                    pd_smplx_dict["vertices"][None, 0, ...], pd_camera, lights=lights
                )
                pd_mesh_img = (
                    (pd_mesh_img[:, :3].detach().cpu().numpy())
                    .clip(0, 255)
                    .astype(np.uint8)[0]
                    .transpose(1, 2, 0)
                )
                pd_mesh_img = cv2.cvtColor(pd_mesh_img.copy(), cv2.COLOR_RGB2BGR)
                pd_mesh_img = cv2.resize(pd_mesh_img, (256, 256), interpolation=cv2.INTER_AREA)

                h, w = original_img.shape[:2]
                mesh_on_orig = cv2.warpAffine(
                    pd_mesh_img,
                    inv_trans,
                    (w, h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )

                mask = np.any(mesh_on_orig > 0, axis=-1)
                vis_img[mask] = mesh_on_orig[mask]
                rendered_count += 1

            if rendered_count == 0:
                continue
            vis_out = np.clip(vis_img, 0, 255).astype(np.uint8)
            cv2.imwrite(str(output_dir / f"mesh_{img_name}.jpg"), vis_out)
            saved_images += 1

    if saved_images > 0:
        _images_to_video(str(output_dir), str(output_dir / "video.mp4"), fps=30)
    else:
        print("No detections were rendered; skipping video generation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_name", "-c", default="infer", type=str)
    parser.add_argument("--devices", "-d", default="0", type=str)
    parser.add_argument("--input_path", default="example/images", type=str)
    parser.add_argument("--output_path", default="example/images_output", type=str)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    print(f"Command Line Args: {args}")
    torch.set_float32_matmul_precision("high")
    inference(args.config_name, args.devices, args.input_path, args.output_path)
