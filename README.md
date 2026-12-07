# ComfyUI Depth Pro 2

Four custom nodes for [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) that estimate metric depth from an image or video, with an optional remapping node for previews, masks and conditioning.

## Installation

Extract the `ComfyUI-DepthPro2` folder into `ComfyUI/custom_nodes/`.

Install the dependencies in **ComfyUI's Python environment**. The package requires Python 3.11 or later and PyTorch 2.7 or later with a matching torchvision installation.

```bash
cd ComfyUI/custom_nodes/ComfyUI-DepthPro2
python -m pip install -r requirements.txt
```

For Windows Portable, run this from the portable installation's root directory:

```powershell
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-DepthPro2\requirements.txt
```

Restart ComfyUI. The nodes appear under **depthPro2**.

## Workflow

1. Connect **Depth Pro 2 · Model Loader** to either **Estimate Image** or **Estimate Video**.
2. Connect a single RGB image or a chronological video frame batch to the corresponding estimate node.
3. Connect `depth_meters` to **Remap** and then to a preview or downstream node.

To save the original metric depth, use an EXR writer that preserves floating-point values above 1 and infinity. Use the remapped output for standard image previews.

## Nodes

### Model Loader

Select model size **S**, **B**, **L** or **H+**, and choose `auto`, `fp16`, `bf16` or `fp32` precision. The loader also loads Apple's shared focal-length estimator.

As in Apple's implementation, the weights remain in FP32. The precision setting controls autocast for the backbone and decoder. The depth heads run in FP32. If FP16 produces numerical issues, try BF16 or FP32.

### Estimate Image and Estimate Video

**Estimate Image** accepts exactly one image. **Estimate Video** treats the entire IMAGE batch as one chronological shot.

The input should be display-referred floating-point RGB in the 0–1 range. For ACES plates, apply an appropriate display transform first.

Both nodes output native-resolution optical-axis Z depth in meters as an FP32 ComfyUI IMAGE tensor with shape `[B, H, W, 3]`. Sky can have a depth of `+Inf`. The three channels are views of the same depth plane. Clone the tensor before modifying it in place.

**horizontal_fov_deg** sets the horizontal field of view of the input in degrees. Set it to **0** for automatic estimation. A proportional resize without cropping preserves the field of view. Video uses one focal length for the shot, estimated from the first window by default. Process shots with different focal lengths separately.

#### Video settings

- **sliding_window_size** sets the number of frames in the temporal context.
- **overlap** sets the number of shared frames between buffered windows. It must be smaller than the window.
- **buffered** processes overlapping windows and blends their inverse-depth predictions.
- **unbuffered** uses a causal key-value cache. The overlap setting has no effect in this mode.

If GPU memory is limited, reduce the window size and adjust the overlap. ComfyUI keeps the input batch and complete output in memory; the inference core normalizes frames as they are needed.

### Scene Statistics

Both estimate nodes provide a multiline **Scene Statistics** STRING output containing:

- Image dimensions and frame count.
- Horizontal and vertical field of view, and focal length in pixels. The values are marked as estimated or manual.
- Closest and furthest positive finite Z-depth values across the entire shot, including frame and pixel coordinates.
- The percentage of valid positive finite depth values and counts for positive infinity and invalid pixels.

Frame, X and Y coordinates are zero-based, with the origin at the top left. For ties, the first occurrence is reported. The physical sensor size cannot be determined without additional camera metadata.

### Remap

Maps a fixed distance range in meters to 0–1 for the entire image or shot:

```text
t = clamp((Z - mapping_start) / (mapping_end - mapping_start), 0, 1)
```

- **linear** outputs `t`.
- **quadratic** outputs `t²`.
- **square_root** outputs `sqrt(t)`.
- **invert** swaps black and white after applying the selected falloff.

For example, with a range of 2–10 m, a depth of 6 m maps to 0.5 with linear falloff and 0.25 with quadratic falloff. Reversed endpoints are supported. Equal endpoints raise an error. NaN maps to black before inversion; positive infinity maps to the far end of the range.

## Model files

The loader searches all folders registered as **depth_models**, including paths configured through `extra_model_paths.yaml`. Complete local checkpoints do not require a connection to Hugging Face.

Missing files are downloaded into ComfyUI's `models/depth_models` directory:

```text
depth_models/
├── DepthPro2-H/
│   ├── config.json
│   └── model.safetensors
└── DepthPro2-focal/
    └── model.safetensors
```

Use the equivalent `DepthPro2-S`, `DepthPro2-B` or `DepthPro2-L` folder for other model sizes. The filenames match the official Hugging Face repositories, such as `apple/DepthPro2-H`.

Example `extra_model_paths.yaml`:

```yaml
shared:
  base_path: D:/AI/models
  depth_models: depth_models
```

## Implementation

`core.py` handles model management, checkpoint loading and the shared tensor-based inference path. The ComfyUI node interfaces are defined in `__init__.py`.

The model architecture and video windowing in `apple_backend/` are adapted from [Apple's reference implementation](https://github.com/apple-aiml-research/ml-depth-pro-2/tree/aa389cbb0b74341664ed663a0966c859905cd6c0). The model class has been reduced to inference, with file I/O and CLI code removed. Input RGB tensors are processed without quantization to uint8 or a round trip through PIL, PNG or NumPy.

## License and model use

This package contains components with separate license terms:

- **Apple backend code:** The code in `apple_backend/` includes code adapted from Apple Depth Pro 2 and remains subject to Apple's software license. See `apple_backend/LICENSE` and `apple_backend/ACKNOWLEDGEMENTS` for the license and third-party notices.
- **Model weights:** The weights are downloaded separately and are subject to Apple's [Machine Learning Research Model License](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL), included as `apple_backend/LICENSE_MODEL`. The license limits use to non-commercial scientific research and academic development. Commercial use is not granted under these terms.
- **ComfyUI integration:** The ComfyUI-specific code is separate from Apple's backend. Check the repository's license file for the terms applying to this code.
