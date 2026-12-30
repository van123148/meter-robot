"""Optional quality checks on a station's native-resolution BGR crop.

The limits depend on optics, framing and the type of display. Leave them
unset to collect metrics before calibration. No image is modified.
"""
import cv2
import numpy as np


# The four-neighbour Laplacian of a byte image is bounded by +/- 4 * 255.
_LIMITS = {"min_dynamic_range": 255, "max_white_clip_fraction": 1, "min_sharpness": (4 * 255) ** 2}


def validate_quality_config(cfg):
    """Return a station config copy. Null limits disable the respective tests."""
    out = dict(cfg)
    raw = cfg.get("capture_quality")
    if raw is None:
        return out
    if not isinstance(raw, dict):
        raise ValueError("capture_quality must be an object or null")
    unknown = raw.keys() - _LIMITS.keys() - {"enabled"}
    if unknown:
        raise ValueError(f"Unknown capture_quality option: {next(iter(unknown))}")
    enabled = raw.get("enabled", any(raw.get(key) is not None for key in _LIMITS))
    if not isinstance(enabled, bool):
        raise ValueError("capture_quality.enabled must be a boolean")
    options = {"enabled": enabled}
    for key, upper in _LIMITS.items():
        limit = raw.get(key)
        if limit is None:
            continue
        if type(limit) not in (int, float) or not 0 <= limit <= upper:
            raise ValueError(f"capture_quality.{key} must be finite and in [0, {upper}]")
        options[key] = float(limit)
    out["capture_quality"] = options
    return out


def inspect_capture(image, cfg):
    """Check the cropped frame before inference. A failed check requests a fresh frame."""
    opts = validate_quality_config(cfg).get("capture_quality")
    if not opts or not opts["enabled"]:
        return {"enabled": False, "ok": True, "reasons": []}
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
            or image.shape[2] != 3 or not image.size):
        return {"enabled": True, "ok": False, "reasons": ["invalid_capture"]}

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Robust range excludes small isolated extremes. Only exact uniformity is
    # rejected unconditionally, so sparse glowing segments can still be read.
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    lo, hi = np.searchsorted(hist.cumsum(dtype=np.float64), [0.01 * gray.size, 0.99 * gray.size])
    dynamic_range = int(hi - lo)
    # Saturation of a single channel is common on red/green LEDs.
    white = (255, 255, 255)
    clipped = cv2.countNonZero(cv2.inRange(image, white, white)) / gray.size
    _, std = cv2.meanStdDev(cv2.Laplacian(gray, cv2.CV_16S))
    sharpness = float(std[0, 0]) ** 2

    reasons = []
    if dynamic_range == 0 and np.all(image == image[0, 0]):
        reasons.append("uniform_capture")
    elif dynamic_range < opts.get("min_dynamic_range", 0):
        reasons.append("low_dynamic_range")
    if clipped > opts.get("max_white_clip_fraction", 1):
        reasons.append("white_clipping")
    if sharpness < opts.get("min_sharpness", 0):
        reasons.append("low_sharpness")
    return {"enabled": True, "ok": not reasons, "reasons": reasons,
            "dynamic_range": dynamic_range, "white_clip_fraction": clipped, "sharpness": sharpness}
