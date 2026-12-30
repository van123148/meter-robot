"""Normalized station ROI pre-cropping and reverse coordinate remapping."""
from copy import deepcopy
import math
from pathlib import Path

import cv2
import numpy as np

_BOX_KEYS = (
    "bbox",
    "screen_bbox",
    "primary_row_bbox",
    "reading_bbox",
    "unit_bbox",
)
_POINT_KEYS = (
    "pivot_xy_normalized",
    "tip_xy_normalized",
    "shaft_start_xy_normalized",
    "decimal_point",
    "needle_xy",
    "range_socket_xy",
)
_POINT_LIST_KEYS = (
    "local_anchor_xy_normalized",
    "anchor_xy_normalized",
)
_CHILD_LIST_KEYS = (
    "instruments",
    "channels",
    "measurements",
    "auxiliary_regions",
    "unresolved_windows",
    "pointers",
)


def parse_roi_bbox(raw):
    """Parse and validate a normalized [x1, y1, x2, y2] ROI bounding box."""
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) != 4:
            raise ValueError("roi_bbox must contain 4 comma-separated floats: x1,y1,x2,y2")
        vals = [float(p) for p in parts]
    elif isinstance(raw, (list, tuple, np.ndarray)):
        if len(raw) != 4:
            raise ValueError("roi_bbox must have exactly 4 coordinates [x1, y1, x2, y2]")
        vals = [float(v) for v in raw]
    else:
        raise ValueError("roi_bbox must be a 4-element list or comma-separated string")
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("roi_bbox coordinates must be finite")
    x1, y1, x2, y2 = vals
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError("roi_bbox must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1")
    return [x1, y1, x2, y2]


def crop_roi(frame, roi_bbox):
    """Crop BGR frame to normalized roi_bbox and return (crop, effective_norm_roi)."""
    roi = parse_roi_bbox(roi_bbox)
    if roi is None:
        return frame, None
    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(round(roi[0] * w))))
    y1 = max(0, min(h - 1, int(round(roi[1] * h))))
    x2 = max(x1 + 1, min(w, int(round(roi[2] * w))))
    y2 = max(y1 + 1, min(h, int(round(roi[3] * h))))
    if x2 - x1 < 16 or y2 - y1 < 16:
        raise ValueError(f"roi_bbox crop too small ({x2 - x1}x{y2 - y1}px; minimum 16x16)")
    eff = [x1 / w, y1 / h, x2 / w, y2 / h]
    return np.ascontiguousarray(frame[y1:y2, x1:x2]), eff


def validate_alignment(cfg):
    """A stationary landmark, separate from the changing digits, locates the crop."""
    ref = cfg.get("reference_image")
    anchor = cfg.get("anchor_bbox")
    score = cfg.get("alignment_min_score")
    if ref is None and anchor is None and score is None:
        return cfg
    if (not isinstance(ref, str) or not ref.strip() or anchor is None or cfg.get("roi_bbox") is None
            or type(score) not in (int, float) or not 0 < score <= 1):
        raise ValueError("Alignment requires reference_image, anchor_bbox, roi_bbox and alignment_min_score in (0,1]")
    return dict(cfg, anchor_bbox=parse_roi_bbox(anchor))


class StationAnchor:
    """Estimate translation only. Uncertain or incomplete crops must be retaken."""

    def __init__(self, cfg):
        ref = cv2.imdecode(np.frombuffer(Path(cfg["reference_image"]).read_bytes(), np.uint8),
                           cv2.IMREAD_GRAYSCALE)
        if ref is None:
            raise ValueError("Cannot decode station reference_image")
        h, w = ref.shape
        scale = min(1., 800 / max(h, w))
        self.size = (max(1, round(w * scale)), max(1, round(h * scale)))
        self.aspect = w / h
        small = cv2.resize(ref, self.size, interpolation=cv2.INTER_AREA)
        self.patch, self.anchor = crop_roi(small, cfg["anchor_bbox"])
        if not np.ptp(self.patch):
            raise ValueError("Station anchor has no texture")
        self.minimum = cfg["alignment_min_score"]
        self.roi = np.asarray(cfg["roi_bbox"])

    def locate(self, image):
        h, w = image.shape[:2]
        if abs(w - self.aspect * h) > 1:
            return None, {"reason": "aspect_changed"}
        small = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        scores = cv2.matchTemplate(gray, self.patch, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (x, y) = cv2.minMaxLoc(scores)
        info = {"score": round(peak, 5)}
        if peak < self.minimum:
            return None, dict(info, reason="anchor_not_found")
        # A second independent match could belong to a neighbouring instrument.
        ph, pw = self.patch.shape
        scores[max(0,y-ph//2):y+ph//2+1, max(0,x-pw//2):x+pw//2+1] = -1
        if scores.max() >= self.minimum:
            return None, dict(info, reason="ambiguous_anchor")
        shift = np.array([x,y]) / self.size - self.anchor[:2]
        roi = self.roi + np.tile(shift, 2)
        if roi.min() < -1e-9 or roi.max() > 1+1e-9:
            return None, dict(info, reason="roi_out_of_frame")
        return np.clip(roi, 0., 1.).tolist(), dict(info, shift=shift.tolist())


def _map_box(box, roi):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return box
    try:
        bx1, by1, bx2, by2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return box
    if not all(math.isfinite(v) for v in (bx1, by1, bx2, by2)):
        return box
    rx1, ry1, rx2, ry2 = roi
    rw, rh = rx2 - rx1, ry2 - ry1
    return [
        rx1 + bx1 * rw,
        ry1 + by1 * rh,
        rx1 + bx2 * rw,
        ry1 + by2 * rh,
    ]


def _map_pt(pt, roi):
    if not isinstance(pt, (list, tuple)) or len(pt) != 2:
        return pt
    try:
        px, py = float(pt[0]), float(pt[1])
    except (TypeError, ValueError):
        return pt
    if not (math.isfinite(px) and math.isfinite(py)):
        return pt
    rx1, ry1, rx2, ry2 = roi
    return [rx1 + px * (rx2 - rx1), ry1 + py * (ry2 - ry1)]


def _remap_dict(d, roi):
    for k in _BOX_KEYS:
        if k in d and d[k] is not None:
            d[k] = _map_box(d[k], roi)
    for k in _POINT_KEYS:
        if k in d and d[k] is not None:
            d[k] = _map_pt(d[k], roi)
    for k in _POINT_LIST_KEYS:
        if isinstance(d.get(k), list):
            d[k] = [_map_pt(pt, roi) for pt in d[k]]
    if isinstance(d.get("digit_boxes"), list):
        d["digit_boxes"] = [_map_box(b, roi) for b in d["digit_boxes"]]
    if isinstance(d.get("meniscus_y_normalized"), (int, float)) and math.isfinite(d["meniscus_y_normalized"]):
        d["meniscus_y_normalized"] = round(roi[1] + float(d["meniscus_y_normalized"]) * (roi[3] - roi[1]), 4)
    if isinstance(d.get("target_face"), dict) and d["target_face"].get("bbox") is not None:
        d["target_face"]["bbox"] = _map_box(d["target_face"]["bbox"], roi)
    if isinstance(d.get("classification"), dict) and d["classification"].get("bbox") is not None:
        d["classification"]["bbox"] = _map_box(d["classification"]["bbox"], roi)
    for k in _CHILD_LIST_KEYS:
        if isinstance(d.get(k), list):
            for item in d[k]:
                if isinstance(item, dict):
                    _remap_dict(item, roi)


def remap_result_boxes(result, roi_bbox):
    """Map crop-relative normalized coordinates back into full-frame normalized space."""
    roi = parse_roi_bbox(roi_bbox)
    if roi is None or not isinstance(result, dict):
        return result
    out = deepcopy(result)
    _remap_dict(out, roi)
    out["station_roi_bbox"] = list(roi)
    return out
