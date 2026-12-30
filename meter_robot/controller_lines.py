"""Grouping illuminated segments, including a single narrow digit in a row of dark cells."""

import math
import numpy as np
import cv2


def colour_masks(a):
    """Keep the bright core, not just the saturated halo. Yellow is its own band."""
    b, g, r = cv2.split(a)
    warm = cv2.subtract(r, g)
    cold = cv2.subtract(g, r)
    both = cv2.subtract(cv2.min(r, g), b)
    for k, a0, a1 in [("red", r, warm), ("green", g, cold), ("amber", cv2.min(r, g), both)]:
        for t, lo in [(45, 100), (82, 168)]:
            m = np.uint8((a1 >= t) & (a0 >= lo))
            key = (k, t)
            if cv2.countNonZero(m) < 25:
                continue
            # Saturated white stroke cores bordered by emission at this hue.
            white = np.uint8((a0 >= 212) & (b >= 171) & (cv2.absdiff(r, g) < 66))
            m = cv2.bitwise_or(m, cv2.bitwise_and(cv2.dilate(m, np.ones((13, 13), "u1")), white))
            if cv2.countNonZero(m) / m.size > 0.32:
                continue
            yield key, m, a0
    # Hot white cores of an overdriven LED can be disconnected by a
    # saturation-only mask. Require a red or green surround for each core.
    bright = cv2.min(cv2.min(r, g), b)
    for k, p in [("red", warm), ("green", cold)]:
        halo = np.uint8(p > 94)
        if cv2.countNonZero(halo) < 32:
            continue
        around = cv2.dilate(halo, np.ones((21, 21), "u1"))
        for threshold in (158, 208):
            m = (bright >= threshold).astype("u1") & around
            if 25 <= cv2.countNonZero(m) < m.size * 0.17:
                yield (k + "-hot", threshold), m, bright


def aligned(poly):
    return np.array([poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max()])


def region(a, mask, xx, yy, w, h, sz, ref):
    if h < 8 or not 0.60 * sz < h < 1.58 * sz or w < 0.43 * h or w > 5.1 * h:
        return
    if min(xx, yy, a.shape[0] - h - yy, a.shape[1] - w - xx) < 2:
        return
    tile = a[yy : yy + h, xx : xx + w]
    sl = mask[yy : yy + h, xx : xx + w].astype(bool)
    if not 0.054 < sl.mean() < 0.902:
        return
    med = np.percentile(tile[~sl], 42)
    peak = np.percentile(tile[sl], 94)
    if peak < 125 or peak - med < 45 or med > 167:
        return
    detail = sl & (tile > (med + 0.53 * (peak - med)))
    y, x = np.nonzero(detail)
    if len(x) < 19 or np.ptp(y) < 0.57 * h or np.ptp(x) < 0.55 * w:
        return
    pts = np.float32(np.column_stack([x, y]))
    (cx, cy), (width, height), angle = cv2.minAreaRect(pts)
    if angle > 45:
        width, height = height, width
        angle -= 90
    if angle < -45:
        width, height = height, width
        angle += 90
    if not 0.38 * height < width < 5.40 * height or height < 7 or abs(angle) > 27:
        return
    if abs(angle) > 13 and width < 1.16 * height:
        return
    den = len(pts) / max(1, width * height)
    if den < 0.078 or den > 0.80:
        return
    u = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    d = np.array([-u[1], u[0]])
    distances = (pts - [cx, cy]) @ np.array([u, d]).T
    pa = np.quantile(distances, [0.007, 0.993], axis=0)
    if (pa[1] - pa[0])[0] < 0.71 * width:
        return
    xhist = np.histogram(distances[:, 1], bins=8)[0]
    if xhist.min() == 0 or np.ptp(distances[:, 1]) < 0.71 * h:
        return
    c = np.array([cx + xx, cy + yy])
    q = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [0.5 * (width + 1), 0.5 * (height + 1)]
    corners = c + q @ np.stack([u, d])
    return dict(
        poly=corners,
        center=c,
        width=width + 1,
        height=height + 1,
        angle=angle,
        source=ref,
        density=round(den, 3),
        contrast=round(peak - med, 2),
    )


def close(x, y, thresh=0.22):
    s = min(x["height"], y["height"])
    if max(x["height"], y["height"]) > 1.58 * s:
        return False
    z = np.linalg.norm(x["center"] - y["center"])
    return z < s * thresh and abs(x["width"] - y["width"]) < 0.44 * s


def rows(image, expired):
    shape0 = np.array(image.shape[1::-1])
    scale = min(1.0, 900 / max(shape0))
    a = (
        image
        if scale == 1.0
        else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    )
    if expired():
        return []
    found = []
    for key, m, pix in colour_masks(a):
        if expired():
            return []
        for ht in (10, 17, 28, 46, 76, 124, 205, 332):
            if expired():
                return []
            kt = np.ones((round(ht * 0.14) * 2 + 1, round(ht * 0.31) * 2 + 1), "u1")
            closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kt)
            contours = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:32]:
                x, y, w, h = cv2.boundingRect(cnt)
                q = region(pix, m, x, y, w, h, ht, key)
                if not q:
                    continue
                scale_xy = shape0 / a.shape[1::-1]
                q.update(
                    poly=q["poly"] * scale_xy,
                    center=q["center"] * scale_xy,
                    width=q["width"] / scale,
                    height=q["height"] / scale,
                    bands={key},
                )
                hit = next((p for p in found if close(p, q)), None)
                if hit:
                    hit["bands"].add(key)
                    if q["contrast"] > hit["contrast"]:
                        q["bands"] = hit["bands"]
                        hit.update(q)
                elif len(found) < 46:
                    found.append(q)
    return sorted(
        found, key=lambda t: -(t["contrast"] * math.sqrt(t["height"]) * (1.0 + 0.27 * len(t["bands"])))
    )[:20]


def rowdict(d, shape):
    return dict(
        bbox=(aligned(d["poly"]) / np.tile(shape, 2)).tolist(),
        display_corners=(d["poly"] / shape).tolist(),
        kind="digital",
    )


def vertical(a, b):
    if a["height"] < 0.42 * b["height"] or b["height"] < 0.42 * a["height"]:
        return
    if abs(a["angle"] - b["angle"]) > 19:
        return
    dx, dy = b["center"] - a["center"]
    h = max(a["height"], b["height"])
    if abs(dx) > 0.54 * max(a["width"], b["width"]) + 0.26 * h or not 0.77 * h < dy < 3.08 * h:
        return
    xr = abs(dx + 0.5 * (b["width"] - a["width"]))
    xm = abs(dx)
    if min(xr, xm) > 1.2 * h:
        return
    return True


def pairs(regions):
    for i, a in enumerate(regions):
        for j, b in enumerate(regions):
            if vertical(a, b):
                yield i, j
