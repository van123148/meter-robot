"""Find both portrait and landscape displays. Work on actual source pixels after localization."""

import cv2
import numpy as np


def box(a):
    return np.float32([[a[0], a[1]], [a[2], a[1]], [a[2], a[3]], [a[0], a[3]]])


def order(pts):
    q = np.float32(pts).reshape(4, 2)
    q = q[np.argsort(np.arctan2(*(q - q.mean(0)).T[::-1]))]
    return np.roll(q, -np.argmin(q.sum(1)), axis=0)


def display_quads(gray):
    h, w = gray.shape
    f = min(1.0, 1060 / max(h, w))
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(small, (5, 5), 1.4)
    height, width = g.shape
    pool = []
    for t in [None, *range(29, 242, 21)]:
        mask = cv2.Canny(g, 27, 69) if t is None else np.uint8(g >= t)
        if t is None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        for a in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, l, b = cv2.boundingRect(a)
            if (
                l < 0.067 * width
                or b < 0.056 * height
                or min(b, l) < 46
                or not 0.24 < l / b < 5.2
                or not 0.006 < l * b / g.size < 0.985
            ):
                continue
            area = cv2.contourArea(a)
            if area < 0.55 * l * b:
                continue
            poly = cv2.approxPolyDP(a, 0.026 * cv2.arcLength(a, True), True)
            if len(poly) != 4 or not cv2.isContourConvex(poly):
                continue
            q = order(poly)
            sides = np.roll(q, -1, axis=0) - q
            lengths = np.linalg.norm(sides, axis=1)
            if np.min(lengths / np.roll(lengths, 2)) < 0.52:
                continue
            unit = sides / lengths[:, None]
            if np.max(abs((unit * np.roll(unit, -1, 0)).sum(1))) > 0.57:
                continue
            fill = area / abs(cv2.contourArea(q))
            if not 0.87 < fill < 1.18:
                continue
            pool.append(
                (
                    min(fill, 1 / float(fill)) + 0.15 * min(1, area / (0.13 * g.size)),
                    q / f,
                )
            )
    keep = []
    for _, q in sorted(pool, key=lambda x: -x[0]):
        size = np.min(np.linalg.norm(q - np.roll(q, 1, 0), axis=1))
        if any(np.mean(np.linalg.norm(q - p, axis=1)) < size * 0.12 for p in keep):
            continue
        keep.append(q)
        if len(keep) >= 10:
            break
    return keep


def rectify(gray, q):
    a, b, c, d = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)
    w, h = max(b, d), max(a, c)
    scale = min(2.0, 930 / max(w, h))
    w, h = round(w * scale), round(h * scale)
    target = box([0, 0, w - 1, h - 1])
    mat = cv2.getPerspectiveTransform(q, target)
    panel = cv2.warpPerspective(
        gray, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return panel, np.linalg.inv(mat)


def masks(tile):
    h, w = tile.shape
    rim = max(2, round(min(h, w) * 0.021))
    g = cv2.GaussianBlur(tile, (5, 5), max(0.72, min(1.65, min(h, w) / 450)))
    core = g[rim:-rim, rim:-rim]
    lo, md, hi = np.percentile(core, (2, 50, 98))
    if hi - lo < 19:
        return
    if md - lo < hi - md:
        g = 255 - g
    t, _ = cv2.threshold(g[rim:-rim, rim:-rim], 0, 255, cv2.THRESH_OTSU)
    sigma = np.clip(min(h, w) * 0.038, 6, 32)
    k = int(round(sigma * 2)) | 1
    dark = cv2.subtract(cv2.blur(g, (k, k)), g)
    for i, mask in enumerate(
        [
            g <= t,
            dark > max(8, np.percentile(dark, 98) * 0.46),
            g <= t - 0.085 * (hi - lo),
        ]
    ):
        a = np.uint8(mask) * 255
        a[:rim] = a[-rim:] = 0
        a[:, :rim] = a[:, -rim:] = 0
        if not 0.006 < a.mean() / 255 < 0.43:
            continue
        if i == 1:
            a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((3, 2), np.uint8))
        yield a
