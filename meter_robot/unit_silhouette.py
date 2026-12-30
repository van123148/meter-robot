"""Check the aperture of a printed electrical A or V in the camera plane."""

import cv2
import numpy as np


def letter(tile):
    """Upright binary silhouette. Require opposite width ratios and the bridge of A."""
    if min(tile.shape) < 7:
        return
    h, w = tile.shape
    if not 0.37 <= w / h <= 1.29:
        return
    ys, xs = np.where(tile)
    if len(xs) < 0.134 * h * w or len(xs) > 0.64 * h * w:
        return
    rows = []
    for stripe in np.array_split(tile, 9, axis=0):
        cols = np.flatnonzero(stripe.mean(0) > 0.36)
        if len(cols) < 1:
            return
        rows.append(
            (
                (cols[-1] - cols[0] + 1) / w,
                (cols[-1] + cols[0] + 1) / (2 * w),
                1.0 - len(cols) / (cols[-1] - cols[0] + 1),
            )
        )
    widths, center, space = np.array(rows).T
    if np.ptp(center) > 0.26:
        return
    change = np.median(widths[-2:]) - np.median(widths[:2])
    if change < -0.33 and min(space[:2]) > 0.19 and max(space[4:]) < 0.36 and space[7] < 0.16:
        return "V"
    if change > 0.30 and np.max(space[2:6]) > 0.095 and np.min(space[4:8]) < 0.11 and space[8] > 0.19:
        return "A"


def contours(image, box):
    x, y, r, b = np.array(box) * np.tile(image.shape[1::-1], 2)
    H, W = b - y, r - x
    if min(H, W) < 5 or not 0.32 < W / H < 1.65:
        return []
    u, v = np.meshgrid(
        np.linspace(x - 0.55 * W, r + 0.55 * W, 112), np.linspace(y - 0.57 * H, b + 0.57 * H, 116)
    )
    patch = cv2.remap(
        image, np.float32(u), np.float32(v), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(g, [4.0, 94.0])
    if hi - lo < 37:
        return []
    if np.median(g) < 0.5 * (lo + hi):
        g = 255 - g
        lo, hi = 255 - hi, 255 - lo
    found = []
    for weight in (0.34, 0.46, 0.57, 0.66):
        mask = np.uint8(g < hi - (hi - lo) * weight)
        _, cc, stats, _ = cv2.connectedComponentsWithStats(mask)
        near = []
        for i, (l, t, w, h, area) in enumerate(stats[1:], 1):
            if min(l, t) < 2 or l + w >= 110 or t + h >= 114 or area < 225:
                continue
            if not 0.54 < w / 53 < 1.67 or not 0.57 < h / 54 < 1.6:
                continue
            if abs(l + w * 0.5 - 56) > 18 or abs(t + h * 0.5 - 58) > 16:
                continue
            a = cv2.resize(
                np.uint8(cc[t : t + h, l : l + w] == i),
                (max(8, round(54 * w * W / (h * H))), 54),
                interpolation=cv2.INTER_NEAREST,
            )
            name = letter(a)
            if not name:
                continue
            bounds = np.array([u[0, l], v[t, 0], u[0, l + w], v[t + h, 0]])
            near.append((name, bounds))
        if len(near) == 1:
            found.extend(near)
    return found


def upright(image, prior, unit, box, folder, expired):
    # An upside-down, mirrored or unregistered face must not be corrected
    # from the photographic top alone. Verify upright numerals as well.
    if unit not in ("A", "V") or expired():
        return
    g = prior.get("graduation_evidence") or {}
    anchors = g.get("anchors") or []
    if (
        len(anchors) < 3
        or g.get("glyph_rotation")
        or g.get("inverted_print")
        or abs(g.get("rotation_deg", 0)) > 32
        or g.get("sweep_deg", 190) > 143
    ):
        return
    found = contours(image, box)
    if len(found) < 2 or len({k for k, b in found}) != 1 or found[0][0] == unit:
        return
    from . import panel_lettering as pl

    if expired():
        return
    dims = np.tile(image.shape[1::-1], 2)
    name = found[0][0]
    rect = np.median([b for k, b in found], 0)
    if np.min(rect) < 0 or np.max(rect / dims) > 1:
        return
    checks = [pl.inspect(image, pl.pose(rect), folder, expired, e) for e in (False, True)]
    if any(not q or q["word"] != name or q["hits"] < 6 or q["score"] < 0.78 for q in checks):
        return
    pivot = prior.get("pivot_xy_normalized")
    # Conventional electrical sectors have a pivot below a scale that
    # sweeps toward the right. Require this orientation independently.
    if pivot is None or not all(t.get("numeral") for t in anchors):
        return
    xy = np.array([t["numeral"] for t in anchors]) * image.shape[1::-1]
    ctr = np.asarray(pivot) * image.shape[1::-1]
    if np.median(xy[:, 1]) > ctr[1] - 0.21 * np.ptp(xy[:, 0]) or (xy[-1, 0] - xy[0, 0]) < 0.65 * np.ptp(
        xy[:, 0]
    ):
        return
    return (
        name,
        (rect / dims).tolist(),
        dict(
            previous_candidate=unit,
            contour_views=len(found),
            separate_ocr=checks,
            position="upright_sector",
            tests="opening_and_bridge",
        ),
    )
