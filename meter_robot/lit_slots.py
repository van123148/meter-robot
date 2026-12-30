"""Read a bank of 7-segment figures independently of any OCR or controller label."""

import cv2, numpy as np
from collections import Counter


def unproject(image, d):
    q = np.float32(d["poly"])
    h = 84
    w = round(h * d["width"] / d["height"])
    if not 24 <= w <= h * 6:
        return
    target = np.float32([[h, h], [h + w, h], [h + w, 2 * h], [h, 2 * h]])
    p = cv2.getPerspectiveTransform(q, target)
    a = cv2.warpPerspective(image, p, (w + 2 * h, 3 * h), flags=1, borderMode=1)
    return a, w, h, p


def lights(image, d):
    r = unproject(image, d)
    if not r:
        return
    a, w, h, p = r
    b, g, red = cv2.split(np.float32(a))
    white = np.minimum(np.minimum(b, g), red)
    v = np.maximum(np.maximum(g, b), red)
    c = d["source"][0].split("-")[0]
    m = (
        red - g * 0.64 - b * 0.36
        if c == "red"
        else g - 0.45 * red - 0.55 * b
        if c == "green"
        else np.minimum(g, red) - b
    )
    for k, q in [("core", white), ("level", v), ("chroma", m), ("hot", v + 0.58 * white + 0.21 * m)]:
        crop = q[h : 2 * h, h : h + w]
        low, high = np.percentile(crop, [19, 93])
        if high - low < 65 or high < 110:
            continue
        sig = np.clip((q - low) / (high - low), 0.0, 1.0)
        for t in (0.47, 0.68):
            mask = np.uint8(sig >= t)
            if not 0.051 < mask[h : 2 * h, h : h + w].mean() < 0.539:
                continue
            yield k, t, mask, sig, (a, w, h, p)


from .led_rows import SEGMENT_PATTERNS


def decode_cell(tile):
    y, x = np.nonzero(tile)
    if len(y) < 53:
        return
    l, r = x.min(), x.max() + 1
    t, b = y.min(), y.max() + 1
    w, h = r - l, b - t
    if not 48 < h < 93:
        return
    body = tile[t:b, l:r]
    if w < 0.224 * h:
        ycount = body.sum(1) > 1
        if np.mean(ycount) < 0.76 or np.mean(body) < 0.33:
            return
        if min(body[: h // 2].sum(), body[h // 2 :].sum()) < 0.19 * body.size:
            return
        return "1", 0.91
    if not 0.306 < w / h < 0.89:
        return
    view = cv2.resize(body.astype("f"), (48, 76), interpolation=1)
    levels = []
    for i, (x, y) in enumerate(((24, 4), (5, 20), (42, 20), (24, 38), (5, 55), (42, 55), (24, 71))):
        if i in (0, 3, 6):
            part = view[max(0, y - 7) : min(76, y + 8), 14:34].mean(1)
        else:
            part = view[y - 8 : y + 8, max(0, x - 6) : min(48, x + 7)].mean(0)
        levels.append(float(np.mean(np.sort(part)[-3:])))
    on = np.asarray(levels)
    sig = "".join("1" if u > 0.5 else "0" for u in on)
    sym = {"1110010": "7", "1111010": "9", "0101111": "6"}.get(sig)
    if sig in SEGMENT_PATTERNS:
        sym = str(SEGMENT_PATTERNS.index(sig))
    if not sym or sym == "1":
        return
    active = on[on > 0.5]
    dark = on[on <= 0.5]
    gap = min(active) - max(dark, default=0.0)
    if min(active) < 0.61 or max(dark, default=0.0) > 0.34 or np.mean(active) < 0.806:
        return
    return sym, float(gap)


def blocks(peak):
    """Return half-open digit intervals. One-pixel gaps inside a bar may close."""
    delta = np.diff(np.r_[0, peak.astype(int), 0])
    spans = []
    for k, e in zip(np.where(delta == 1)[0], np.where(delta == -1)[0]):
        if spans and k - spans[-1][1] <= 2:
            spans[-1] = (spans[-1][0], e)
        else:
            spans.append((k, e))
    return spans


def segmentation(mask, w, h, debug=False):
    nr, lab, stats, centers = cv2.connectedComponentsWithStats(mask)
    keep = np.zeros(len(stats), "u1")
    dots = []
    sign = None
    for i, (x, y, l, t, n) in enumerate(stats[1:], 1):
        u, v = centers[i]
        if n < 12 or x + l < h - 0.32 * h or x > h + w + 0.32 * h:
            continue
        if (
            0.776 * h < v < 1.141 * h
            and 0.034 * h < min(l, t)
            and max(l, t) < 0.199 * h
            and 0.50 < l / t < 1.9
            and n > 0.3 * l * t
            and n > 17
        ):
            if h - 4 <= u <= h + w + 6:
                dots.append((u, v, l, t, n))
        elif (
            0.32 * h < v < 0.67 * h
            and l > 1.94 * t
            and l > 0.17 * h
            and l < 0.57 * h
            and t < 0.21 * h
            and x + l < h + 0.41 * h
        ):
            within = (stats[1:, 0] < x + l + 0.06 * h) & (stats[1:, 0] + stats[1:, 2] > x - 0.06 * h)
            if np.any(within & (stats[1:, 3] > 0.23 * h)):
                keep[i] = 1
            else:
                if sign is not None:
                    return
                sign = (x, x + l, n)
        elif n >= 26 and t > 0.153 * h or l > 0.20 * h and n >= 25:
            if u < h - 0.14 * h or u > h + w + 0.14 * h:
                # A small round pilot lamp can sit beside the display.
                if (t > 0.33 * h or l > 0.33 * h) and min(x + l - h, h + w - x) > -0.19 * h:
                    return
                continue
            if (
                t < 0.32 * h
                and l < 0.31 * h
                and min(x - h, h + w - x - l) < 1
                and min(u - h, h + w - u) < 0.079 * h
            ):
                return
            keep[i] = 1
    clean = keep[lab]
    runs = blocks(np.sum(clean, axis=0) >= 3)
    if not 1 <= len(runs) <= 6:
        return
    if min(runs[0][0] - h, h + w - runs[-1][1]) < -0.24 * h:
        return
    removed = False
    if len(runs) > 1:
        l, r = runs[0]
        # A round status lamp entirely above the sign and dot baselines.
        if l < h + 0.09 * h and 0.123 * h < r - l < 0.333 * h:
            y, x = np.where(clean[:, l:r])
            if (
                len(y) > 39
                and max(y) < 0.487 * h
                and min(y) < 0.27 * h
                and 0.50 < (r - l) / max(1, np.ptp(y)) < 1.62
                and runs[1][0] - r > 0.113 * h
            ):
                runs = runs[1:]
                removed = True
    if runs[0][0] - h > (0.63 if removed else 0.26) * h and not sign or h + w - runs[-1][1] > 0.24 * h:
        return
    cells = []
    certainty = 1.0
    for l, r in runs:
        s = decode_cell(clean[:, l:r])
        if not s:
            return
        sym, weight = s
        cells.append(sym)
        certainty = min(certainty, weight)
    # Plausible centre-to-centre pitch on both sides, allowing narrow "1".
    pitch = np.diff([r for l, r in runs])
    if len(pitch):
        if min(pitch) < 0.436 * h or max(pitch) > 1.23 * h:
            return
        if max(pitch) / min(pitch) > 1.52:
            return
    if len(dots) > 1:
        return
    if dots:
        xx, yy, dw, dh, n = dots[0]
        j = int(np.searchsorted([r for l, r in runs], xx + 0.023 * h))
        if not 1 <= j < len(runs) or not -0.03 * h <= xx - runs[j - 1][1] < 0.298 * h:
            return
        if runs[j][0] < xx - 0.06 * h or n > 0.026 * h * h:
            return
        cells.insert(j, ".")
    if sign:
        if not -0.03 * h < runs[0][0] - sign[1] < 0.78 * h:
            return
        cells.insert(0, "-")
    return "".join(cells), certainty


def optical(image, d):
    out = []
    for label, t, mask, sig, (tile, w, h, p) in lights(image, d):
        # Deskew before slicing cells. All hypotheses use the same raw mask.
        for shear in (-0.075, 0.00, 0.08, 0.16, 0.235, 0.312):
            mat = np.float32([[1.0, shear, -1.5 * h * shear], [0.0, 1.0, 0.0]])
            view = cv2.warpAffine(mask, mat, mask.shape[1::-1], flags=cv2.INTER_NEAREST)[
                h - 3 : 2 * h + 4
            ]
            item = segmentation(view, w, h)
            if item:
                out.append((item[0], label, t, shear, round(float(item[1]), 4)))
    return out


def group(votes):
    counter = Counter(w for w, *_ in votes)
    if not counter:
        return
    word, count = counter.most_common(1)[0]
    grouped = [r for r in votes if r[0] == word]
    if count < 2:
        return
    if count < 0.8 * len(votes):
        if count < 7 or count < 0.7 * len(votes) or len({v[1] for v in grouped}) < 2:
            return
        if (
            any(k == "core" and s != word for s, k, *_ in votes)
            or sum(v[1] == "core" for v in grouped) < 4
        ):
            return
    colours = sorted({r[1] for r in grouped})
    if len({(r[1], r[2]) for r in grouped}) < 2 or max(r[-1] for r in grouped) < 0.60:
        return
    return dict(
        text=word,
        planes=colours,
        count=count,
        min_gap=min(r[-1] for r in grouped),
        thresholds=sorted({r[2] for r in grouped}),
        skews=sorted({r[3] for r in grouped}),
    )
