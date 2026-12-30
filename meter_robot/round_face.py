"""Circular dial proposals and estimates from the long end and counterweight."""

import numpy as np
import cv2
from . import moving_hand as mh
from .instrument_scene import valid_box

WEIGHT = "dial_points.torchscript"
POINTS = (
    "pivot",
    "crossing",
    "ink_end",
    "visible",
    "first",
    "last",
    "label_first",
    "label_last",
    "label_next",
    "major_next",
    "minor_next",
    "unit",
    "counter_end",
    "middle",
    "quarter",
    "three_quarters",
    "prev_tick",
    "prev_label",
    "up",
    "right",
    "down",
    "left",
    "zero",
    "set_mark",
)
FLAGS = (
    "valid",
    "setpoint",
    "start_zero",
    "end_zero",
    "centre_zero",
    "inner_labels",
    "colour",
    "dark",
    "luminous",
    "non_uniform",
    "unit_visible",
    "negative_values",
    "multiplier",
    "counterweight",
    "tangential",
    "dial",
    "both_ends",
    "short",
    "visible_zero",
)


def same_face(b, c):
    a, b = np.array(b[0:2]), np.array(b[2:4])
    x, y = np.array(c[:2]), np.array(c[2:])
    small = min(max(b - a), max(y - x))
    return (
        max(max(b - a), max(y - x)) < 1.34 * small and np.linalg.norm((a + b - x - y) * 0.5) < 0.118 * small
    )


def circles(image):
    """Only use fitting and edge detectors on a bounded resolution image."""
    wh = np.asarray(image.shape[1::-1])
    size = np.rint(wh * min(1.0, 704 / max(wh))).astype(int)
    if min(size) < 53:
        return []
    a = cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA) if max(wh) > 704 else image
    gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.15)
    gray = cv2.createCLAHE(clipLimit=1.65, tileGridSize=(9, 9)).apply(gray)
    minr = max(23, round(0.073 * min(size)))
    maxr = int(0.53 * min(size))
    result = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        1.28,
        max(17, int(0.61 * minr)),
        param1=102,
        param2=56,
        minRadius=minr,
        maxRadius=maxr,
    )
    if result is None:
        return []
    options = []
    for x, y, r in result[0, :42]:
        if not r * 0.82 < min(x, y, size[0] - x, size[1] - y):
            continue
        box = np.clip(np.r_[x - r, y - r, x + r, y + r] / np.tile(wh * size / wh, 2), 0.0, 1.0).tolist()
        if valid_box(box) and not any(same_face(b, box) for b in options):
            options.append(box)
    return options[:7]


def proposals(image, p, layout, allow_circle=True):
    wh = np.asarray(image.shape[1::-1])
    options = []

    def add(b):
        if not valid_box(b):
            return
        x, y = (np.asarray(b[2:]) - b[:2]) * wh
        if min(x, y) < 49 or not 0.51 < x / y < 1.96:
            return
        if any(same_face(c, b) for c in options):
            return
        options.append(b)

    if p.get("status") == "candidate":
        for key in ("bbox", "target_face", "proposal_bbox"):
            add(p.get(key))
    obs = [d for g in ("face", "cab") for d in layout.get(g, []) if d.get("score", 0) >= 0.355]
    for v in sorted(obs, key=lambda e: -e["score"])[:5]:
        add(v.get("bbox"))
    for q in ((p.get("channels") or []) + (p.get("instruments") or []))[:4]:
        for key in ("bbox", "target_face", "proposal_bbox"):
            add(q.get(key))
    if allow_circle:
        for box in circles(image):
            add(box)
    if not options:
        add([0.0, 0.0, 1.0, 1.0])
    return options[:10]


def assess(g):
    if not g:
        return -1.0
    q = g["signals"]
    xy = g["points"]
    h = g["support"]
    a = g["probs"]
    v = np.linalg.norm(xy[[1, 4, 5, 13]] - xy[0], axis=1) / g["side"]
    side = np.linalg.norm(xy[0] - g["center"]) / g["side"]
    if side > 0.24 or min(v) < 0.112 or max(v) > 0.661:
        return -1.0
    scores = [1, 0, 4, 5, 13]
    return float(
        q[0] ** 0.69
        * q[15] ** 0.31
        * np.mean(a[scores])
        * np.mean(h[scores])
        / g["count"]
        / (
            1.0
            + np.mean(g["spread"][scores]) * 51
            + max(0.0, side - 0.066) * 3.1
            + max(0.0, 0.254 - v.mean()) * 3.9
        )
    )


def gather(net, a, p, layout, expired, allow_circle=True):
    result = []
    for b in proposals(a, p, layout, allow_circle):
        if expired():
            return []
        g = mh.geometry(net, a, b, expired, count=len(POINTS))
        if g and assess(g) > 0:
            result.append(g)
    return sorted(result, key=lambda q: -assess(q))
