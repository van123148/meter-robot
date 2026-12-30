"""Propose separate mechanical faces from closed bezels and existing panel boxes."""

import cv2
import numpy as np


def bezels(image):
    side = np.array(image.shape[1::-1])
    factor = min(1.0, 708.0 / max(side))
    a = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    tone = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    tone = cv2.GaussianBlur(tone, (5, 5), 1.22)
    h, w = tone.shape
    small = min(h, w)
    rmin = max(27, round(0.057 * small))
    if small < 98:
        return
    rim = cv2.HoughCircles(
        tone,
        cv2.HOUGH_GRADIENT,
        1.0,
        minDist=0.137 * small,
        param1=95,
        param2=42,
        minRadius=rmin,
        maxRadius=int(0.54 * small),
    )
    if rim is None:
        return
    angles = np.arange(96) * np.pi / 48
    unit = np.stack([np.cos(angles), np.sin(angles)], -1)
    winners = []
    for x, y, r in rim[0, :20]:
        c = np.asarray([x, y], float)
        if min(*c, w - x, h - y) < 0.76 * r:
            continue
        pts = c + unit[None, :, :] * (np.arange(0.82, 1.135, 0.012)[:, None, None] * r)
        rays = cv2.remap(tone, pts.astype("f"), None, cv2.INTER_LINEAR, borderMode=1).astype(float)
        grad = np.abs(rays[3:] - rays[:-3])
        response = np.maximum(0.0, (np.max(grad, axis=0) - 6.0) / 30.0).clip(max=1.0)
        if np.mean(response < 0.35) > 0.27:
            continue
        if np.min(response.reshape(4, -1).mean(1)) < 0.353:
            continue
        strong = np.max((grad > 17).mean(1))
        quality = 0.7 * response.mean() + 0.3 * strong
        rr = r * 1.078
        box = np.clip(np.r_[c - rr, c + rr] / np.tile([w, h], 2), 0, 1).tolist()
        winners.append((float(quality), box))
    yield from sorted(winners, key=lambda x: -x[0])[:8]


def intersection(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    shared = np.maximum(0.0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    return float(np.prod(shared) / max(1.0e-8, np.prod(a[2:] - a[:2]), np.prod(b[2:] - b[:2])))


def boxes(image, p, layout):
    rects = []
    for k in ["face", "cab"]:
        for item in (layout or {}).get(k, []):
            if item["score"] > 0.25:
                rects.append((item["score"] * 0.86 + 0.14 * bool(item.get("axis_hint")), item["bbox"]))
    for channel in p.get("channels") or []:
        if channel.get("bbox"):
            rects.append((0.66, channel["bbox"]))
    for box in (p.get("localization") or {}).get("face_boxes") or []:
        rects.append((0.67, box))
    rects.extend((0.86 * score, box) for score, box in bezels(image))
    if p.get("bbox"):
        rects.append((0.415, p["bbox"]))
    rects.append((0.23, [0.0, 0.0, 1.0, 1.0]))
    seen = []
    for score, rect in sorted(rects, key=lambda c: -c[0]):
        if len(seen) >= 7:
            break
        if any(intersection(rect, q) > 0.68 for q in seen):
            continue
        dx, dy = np.subtract(rect[2:], rect[:2]) * image.shape[1::-1]
        if min(dx, dy) < 76 or not 0.604 < dx / dy < 1.71:
            continue
        seen.append(rect)
        yield score, rect
