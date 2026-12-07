"""Comfy device placement, checkpoint discovery and tensor-only depth inference."""

import json
import math
from pathlib import Path

import torch
import folder_paths
import comfy.model_management as mm
from comfy.model_patcher import ModelPatcher
from comfy.utils import ProgressBar
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from .scene_stats import scene_statistics
from .apple_backend.model import DepthPro2, IMAGENET_MEAN, IMAGENET_STD
from .apple_backend.network.fov import FOVEstimator

DEFAULT_ROOT = Path(folder_paths.models_dir) / "depth_models"
folder_paths.add_model_folder_path("depth_models", str(DEFAULT_ROOT))


def checkpoint(name, files):
    """Prefer complete local HF-layout checkpoints, including extra_model_paths.yaml."""
    for root in folder_paths.get_folder_paths("depth_models"):
        directory = Path(root) / name
        if all((directory / f).is_file() for f in files):
            return directory
    directory = DEFAULT_ROOT / name
    for filename in files:
        if not (directory / filename).is_file():
            hf_hub_download("apple/" + name, filename, local_dir=str(directory))
    return directory


def load_model(size, precision):
    """Keep weights in FP32, as upstream does. Precision selects backbone autocast."""
    device = torch.device(mm.get_torch_device())
    if precision == "auto":
        precision = "fp32" if device.type == "cpu" else "bf16"
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            precision = "fp16"
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[
        precision
    ]
    directory = checkpoint(
        "DepthPro2-" + size.rstrip("+"), ("config.json", "model.safetensors")
    )
    focal = checkpoint("DepthPro2-focal", ("model.safetensors",))
    config = json.loads((directory / "config.json").read_text())
    model = DepthPro2(**dict(config, fov=False, precision=dtype))
    model.load_state_dict(load_file(str(directory / "model.safetensors")), assign=True)
    model.fov = FOVEstimator(dtype)
    model.fov.load_state_dict(load_file(str(focal / "model.safetensors")), assign=True)
    return ModelPatcher(
        model.eval().requires_grad_(False),
        load_device=device,
        offload_device=torch.device("cpu"),
    )


@torch.inference_mode()
def estimate(handle, images, horizontal_fov_deg, video=None):
    """Transform one frame at a time; allocate a single scalar output plane per frame."""
    if images.ndim != 4 or images.shape[-1] != 3 or not images.is_floating_point():
        raise ValueError("Expected floating-point RGB IMAGE [B,H,W,3].")
    count, height, width, _ = images.shape
    if min(count, height, width) < 1:
        raise ValueError("Empty frame or batch.")
    if video is None and count != 1:
        raise ValueError(
            "Estimate Image expects exactly one frame. Use Estimate Video for a shot."
        )
    if video and video["mode"] == "buffered" and video["overlap"] >= video["window"]:
        raise ValueError("Overlap must be smaller than sliding window size.")

    if not 0 <= horizontal_fov_deg < 180:
        raise ValueError("Horizontal FOV must be zero (auto) or between 0 and 180 degrees.")
    # Convert the rectilinear horizontal angle at the actual input resolution.
    focal = width / (2 * math.tan(math.radians(horizontal_fov_deg) / 2)) if horizontal_fov_deg else None

    mm.load_models_gpu([handle], force_full_load=True)
    device = handle.load_device
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)

    def frames():
        for frame in images:
            mm.throw_exception_if_processing_interrupted()
            # permute is a view; subtraction owns its output so the input remains untouched.
            yield frame.permute(2, 0, 1).to(device, torch.float32).sub(mean).div_(std)

    if video is None:
        predictions = (handle.model.infer(next(frames()), f_px=focal),)
    else:
        predictions = handle.model.infer_video(frames(), f_px=focal, **video)
    output = torch.empty(
        (count, height, width), device=mm.intermediate_device(), dtype=torch.float32
    )
    progress = ProgressBar(count)
    written = 0
    used_focal = None
    for prediction in predictions:
        if written == 0:
            used_focal = prediction["focallength_px"]
        output[written].copy_(prediction["depth"])
        written += 1
        progress.update(1)
    if written != count:
        raise RuntimeError(f"Expected {count} depth frames, received {written}.")
    stats = scene_statistics(output, used_focal, manual=focal is not None)
    return output.unsqueeze(-1).expand(-1, -1, -1, 3), stats


def remap(depth, start, end, falloff, invert):
    """Clamp the directed meter interval, shape it, then optionally invert the image."""
    if start == end:
        raise ValueError("Mapping start and end must differ.")
    # All three channels from estimate() are the same plane; preserve that economy.
    t = ((depth[..., :1] - start) / (end - start)).clamp_(0, 1).nan_to_num_(nan=0)
    if falloff == "quadratic":
        t.square_()
    elif falloff == "square_root":
        t.sqrt_()
    if invert:
        t.neg_().add_(1)
    return t.expand(-1, -1, -1, 3)
