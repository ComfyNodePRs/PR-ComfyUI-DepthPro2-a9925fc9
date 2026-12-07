"""Four graph nodes for Apple's metric depth model."""

from .core import estimate, load_model, remap

SOCKET = "DEPTHPRO2_MODEL"
MODEL = (SOCKET, {"tooltip": "Depth Pro 2 model and shared focal-length estimator."})
HFOV = (
    "FLOAT",
    {
        "default": 0.0,
        "min": 0.0,
        "max": 179.99,
        "step": 0.01,
        "tooltip": "Horizontal field of view of the input in degrees. Zero estimates it automatically.",
    },
)


class Loader:
    CATEGORY = "depthPro2"
    FUNCTION = "load"
    RETURN_TYPES = (SOCKET,)
    RETURN_NAMES = ("model",)
    DESCRIPTION = (
        "Load local weights or download Apple safetensors into models/depth_models."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "size": (
                    ["H+", "L", "B", "S"],
                    {"tooltip": "H+ is the largest model, S the smallest."},
                ),
                "precision": (
                    ["auto", "fp16", "bf16", "fp32"],
                    {
                        "tooltip": "Backbone/decoder autocast. Depth heads and output use FP32."
                    },
                ),
            }
        }

    def load(self, size, precision):
        return (load_model(size, precision),)


class Image:
    CATEGORY = "depthPro2"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("depth_meters", "Scene Statistics")
    OUTPUT_TOOLTIPS = (
        "Native-resolution optical-axis depth in meters. Sky may be +infinity.",
        "Shot-wide camera and metric depth statistics. Pixel and frame indices start at zero.",
    )
    DESCRIPTION = "Estimate one RGB image. Output remains metric until remapped."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": MODEL,
                "image": (
                    "IMAGE",
                    {"tooltip": "One display-referred RGB frame in [0,1]."},
                ),
                "horizontal_fov_deg": HFOV,
            }
        }

    def run(self, model, image, horizontal_fov_deg):
        return estimate(model, image, horizontal_fov_deg)


class Video(Image):
    DESCRIPTION = "Treat the ordered IMAGE batch as one shot with one focal length."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": MODEL,
                "frames": (
                    "IMAGE",
                    {"tooltip": "One chronological RGB shot, BHWC in [0,1]."},
                ),
                "horizontal_fov_deg": HFOV,
                "sliding_window_size": (
                    "INT",
                    {
                        "default": 16,
                        "min": 1,
                        "max": 1024,
                        "tooltip": "Frames of temporal context. Shorten to reduce VRAM.",
                    },
                ),
                "overlap": (
                    "INT",
                    {
                        "default": 4,
                        "min": 0,
                        "max": 1023,
                        "tooltip": "Shared frames in buffered mode. Must be less than window size. Ignored in unbuffered mode.",
                    },
                ),
                "mode": (
                    ["buffered", "unbuffered"],
                    {
                        "tooltip": "Buffered uses neighboring frames on both sides. Unbuffered uses a causal attention cache."
                    },
                ),
            }
        }

    def run(self, model, frames, horizontal_fov_deg, sliding_window_size, overlap, mode):
        return estimate(model, frames, horizontal_fov_deg, dict(window=sliding_window_size, overlap=overlap, mode=mode))


class Remap:
    CATEGORY = "depthPro2"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    DESCRIPTION = (
        "Map metric depth to displayable RGB with fixed endpoints across the shot."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "depth": (
                    "IMAGE",
                    {"tooltip": "Metric depth IMAGE. Reads the first channel."},
                ),
                "mapping_start": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1e9,
                        "tooltip": "Distance in meters mapped to black before inversion.",
                    },
                ),
                "mapping_end": (
                    "FLOAT",
                    {
                        "default": 10.0,
                        "min": 0.0,
                        "max": 1e9,
                        "tooltip": "Distance in meters mapped to white before inversion.",
                    },
                ),
                "distance_falloff": (
                    ["linear", "quadratic", "square_root"],
                    {
                        "tooltip": "Apply t, t squared, or square root of t after clamping."
                    },
                ),
                "invert": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Swap black and white after applying falloff.",
                    },
                ),
            }
        }

    def run(self, depth, mapping_start, mapping_end, distance_falloff, invert):
        return (remap(depth, mapping_start, mapping_end, distance_falloff, invert),)


NODE_CLASS_MAPPINGS = {
    "DepthPro2Loader": Loader,
    "DepthPro2Image": Image,
    "DepthPro2Video": Video,
    "DepthPro2Remap": Remap,
}
NODE_DISPLAY_NAME_MAPPINGS = dict(
    zip(
        NODE_CLASS_MAPPINGS,
        (
            "Depth Pro 2 · Model Loader",
            "Depth Pro 2 · Estimate Image",
            "Depth Pro 2 · Estimate Video",
            "Depth Pro 2 · Remap",
        ),
    )
)
