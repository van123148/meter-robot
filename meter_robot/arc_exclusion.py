"""Evidence beyond the visible run of closed graduation cells."""

import cv2
import numpy as np


def second_hand(plane, strip, hand):
    """A second hand may break the sequence of white cells at one end.
    Extend the polar inspection across the whole lower face before accepting
    a hand from a locally consistent sub-arc. Ignore isolated ticks and text.
    """
    arc = strip["arc"]
    radius = arc["radius"]
    cx, cy = arc["pivot"]
    scale = strip["scale"]
    h = strip["step"]
    limit = min(np.pi * 0.49, max(abs(np.asarray(arc["s"])[[0, -1]])) / radius + 0.54)
    n = int(min(2240, round(radius * limit * scale)))
    if n < 100:
        return True
    # Do not extend a clipped line along the edge of the source photo.
    phase = np.arange(-n, n) / (scale * radius)
    y = np.arange(-5 * h, h)
    r = radius + y[:, None] / scale
    new = cv2.remap(
        plane,
        np.float32(cx + r * np.sin(phase)),
        np.float32(cy + r * np.cos(phase)),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=248,
    )
    axis = n + strip["xx"][0] * scale + hand["at"]
    top = 5 * h
    gray = cv2.GaussianBlur(new, (3, 3), 0.7)
    from .second_stroke import conflicting_core

    if conflicting_core(gray, axis, h, top):
        return True
    edges = cv2.createLineSegmentDetector().detect(gray)[0]
    if edges is None:
        return False
    ridge = cv2.GaussianBlur(gray, (0, 0), h * 0.47).astype("f") - gray
    dx = np.arange(-15, 16)
    yp = np.arange(top - 3 * h, top - round(0.72 * h))
    for x0, y0, x1, y1 in edges[:, 0]:
        if y0 > y1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        if y0 > top - 2.7 * h or y1 < top - 1.68 * h or y1 - y0 < 1.54 * h:
            continue
        slope = (x1 - x0) / (y1 - y0)
        if abs(slope) > 0.36:
            continue
        x = x0 + (top - y0) * slope
        if abs(x - axis) < h * 0.72:
            continue
        xs = np.rint(x + (yp - top) * slope).astype(int)
        if min(xs) < h or max(xs) >= 2 * n - h:
            continue
        w = ridge[yp[:, None], xs[:, None] + dx]
        peak = w[:, 7:24].max(1)
        clear = np.maximum(w[:, :3].mean(1), w[:, -3:].mean(1))
        photo = gray[yp[:, None], xs[:, None] + dx].astype("f")
        side = np.minimum(photo[:, :4].mean(1), photo[:, -4:].mean(1))
        gap = side - photo[:, 7:24].min(1)
        good = (peak > 23) & (peak - clear > 22) & (gap > 29)
        if good.mean() < 0.77 or good[-14:].mean() < 0.64:
            continue
        # Only a line near a printed horizontal ruler is evidence for a
        # second contact. Exclude the shaft itself from that check.
        col = round(x)
        if min(col, 2 * n - 1 - col) < h:
            continue
        inds = np.r_[col - h : col - 8, col + 9 : col + h + 1]
        stroke = ridge[top - h : top - 4, inds].max(0)
        if (stroke > 21).mean() > 0.52:
            return True
    return False


def occluded_prefix(strip, proposals, box, hand):
    """Trace ink at the shoulder immediately to the left of a letter.
    Evidence of a preceding word or a shaft in that gap vetoes an unscaled
    suffix. It supplies no guess about the hidden prefix.
    """
    x, y, r, b = box
    h = b - y
    axis = hand["at"] + hand["slope"] * ((b + y) / 2 - strip["up"])
    if x - 1.34 * h < axis < x + 0.22 * h:
        return True
    for item in proposals:
        xx, yy, rr, bb = item["rect"]
        if min(bb, b) - max(yy, y) < 0.58 * h:
            continue
        if xx < x - 0.50 * h and x - 1.10 * h < rr <= x + 0.15 * h:
            return True
        if xx < x - 0.43 * h and rr >= r - 0.13 * h:
            return True
    return False
