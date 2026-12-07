"""Shot-wide summaries of scalar metric depth. Temporary storage is bounded by one frame."""
import math

import torch


def scene_statistics(depth, focal_px, manual):
    frames, height, width = depth.shape
    f = float(focal_px)
    source = "manual" if manual else "estimated"
    lines = ["Scene Statistics", f"Resolution: {width} x {height} | Frames: {frames}",
             f"Focal length ({source}): {f:.2f} px"]
    if math.isfinite(f) and f > 0:
        hfov, vfov = (math.degrees(2 * math.atan(side / (2 * f))) for side in (width, height))
        lines.append(f"Field of view ({source}, H x V): {hfov:.2f}° x {vfov:.2f}°")
    else:
        lines.append("Field of view: unavailable")
    lines.append("Physical sensor size: unknown (requires camera metadata)")
    near, far = math.inf, -math.inf
    near_pos = far_pos = None
    valid_total = infinity_total = 0
    for frame, plane in enumerate(depth.unbind()):
        valid = torch.isfinite(plane) & (plane > 0)
        flat = plane.flatten()
        lo = plane.masked_fill(~valid, math.inf).argmin()
        hi = plane.masked_fill(~valid, -math.inf).argmax()
        n, infs, i, j = torch.stack((valid.sum(), torch.isposinf(plane).sum(), lo, hi)).tolist()
        valid_total += n
        infinity_total += infs
        if n:
            low, high = torch.stack((flat[lo], flat[hi])).tolist()
            if low < near:
                near, near_pos = low, (frame, i % width, i // width)
            if high > far:
                far, far_pos = high, (frame, j % width, j // width)
    for label, z, pos in (("Closest finite point", near, near_pos), ("Furthest finite point", far, far_pos)):
        location = "unavailable" if pos is None else f"{z:.6g} m | frame {pos[0]}, x {pos[1]}, y {pos[2]}"
        lines.append(f"{label} (optical-axis Z): {location}")
    total = frames * height * width
    lines.append(f"Finite positive depth: {100 * valid_total / total:.2f}% | +Inf: {infinity_total} px | Invalid: {total-valid_total-infinity_total} px")
    return "\n".join(lines)
