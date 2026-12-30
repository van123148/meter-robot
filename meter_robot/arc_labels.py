"""Read printed marks on a rectified dial, in page and tangential coordinates."""

import re
from collections import defaultdict

import cv2
import numpy as np

from .dial_labels import printed_unit

_NUM = re.compile(r"[-+]?(?:\d{1,5}(?:[.,]\d{1,3})?|[.,]\d{1,3})")


def unwrap(gray):
    # One extra strip at the seam keeps text near the left edge of the dial whole.
    theta = np.deg2rad(np.arange(-198.0, 198.0, 0.25, dtype=np.float32))
    r = np.arange(310, 84, -1, dtype=np.float32)[:, None]
    return cv2.remap(
        gray, 320 + r * np.cos(theta), 320 + r * np.sin(theta), cv2.INTER_LINEAR
    )


def _box_groups(gray):
    """Locate same-height runs, retaining small punctuation beside their baseline."""
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 39, 9
    )
    stats = cv2.connectedComponentsWithStats(ink, 8)[2][1:].astype(float)
    if len(stats) == 0:
        return []
    x, y, w, h, area = stats.T
    glyph = (
        (h >= 9)
        & (h < 65)
        & (w >= 2)
        & (w < 1.38 * h)
        & (area > 0.12 * w * h)
        & (area < 0.94 * w * h)
    )
    cx = x + w / 2
    cy = y + h / 2

    def bounds(idx):
        return (
            x[idx].min(),
            y[idx].min(),
            (x[idx] + w[idx]).max(),
            (y[idx] + h[idx]).max(),
        )

    groups = set()
    for i in np.where(glyph)[0]:
        if w[i] < 0.16 * h[i]:
            continue
        idx = np.where(
            glyph
            & (abs(cy - cy[i]) < 0.29 * h[i])
            & (h > 0.61 * h[i])
            & (h < 1.49 * h[i])
            & (abs(cx - cx[i]) < 3 * h[i])
        )[0]
        idx = idx[x[idx].argsort()]
        split = np.flatnonzero(x[idx[1:]] - x[idx[:-1]] - w[idx[:-1]] > 0.48 * h[i]) + 1
        line = next(q for q in np.split(idx, split) if i in q)
        l, t, r, b = bounds(line)
        height = b - t
        if not 0.18 * height < r - l < 4.4 * height:
            continue
        sign = (
            (x + w <= l + 1)
            & (x + w > l - 0.46 * height)
            & (w > 0.22 * height)
            & (w < 0.8 * height)
            & (w > 1.65 * h)
            & (abs(cy - (t + b) * 0.5) < 0.24 * height)
        )
        if sign.any():
            l = min(l, x[sign].max())
        groups.add(tuple(map(int, (l, t, r, b))))
    return sorted(groups, key=lambda b: -(b[3] - b[1]))[:84]


def _locate(x, y, mode):
    if mode == "arc":
        return (x * 0.25 - 198) % 360, 310 - y
    if mode == "inward":
        return (198 - x * 0.25) % 360, 85 + y
    dx = x - 320
    dy = y - 320
    return (np.degrees(np.arctan2(dy, dx)) + 90 * mode) % 360, np.hypot(dx, dy)


def _numeric(t):
    s = t.strip(" '\"()|_").replace("−", "-").replace("–", "-").replace("~", "-")
    if re.search(r"\d", s):
        s = s.replace("O", "0").replace("o", "0")
    if _NUM.fullmatch(s) is None or re.match(r"[+-]?0\d", s):
        return
    return float(s.replace(",", "."))


def _legend(text):
    direct = printed_unit(text)
    if direct:
        return direct
    word = text.strip("() ").casefold().replace(" ", "")
    if word in ("c", "°c", "℃", "'c", "ºc", "oc", "0c", "8c"):
        return "°C"
    if word in ("f", "°f", "℉", "'f", "ºf", "of", "0f"):
        return "°F"
    if word in ("%", "%rh", "rh%") or "hygro" in word:
        return "%"
    return None


def observe(gray, mode, ocr, numeral, *, detect_text=True):
    """Return angular label evidence and unit votes, without a range prior."""
    labels = []
    units = defaultdict(float)

    def add(x, y, w, h, word, conf, source):
        angle, radius = _locate(x, y, mode)
        if source == "ocr" and radius < 301:
            u = _legend(word)
            if u:
                units[u] += max(0.1, conf) * (1 if radius < 180 else 0.45)
        val = _numeric(word)
        if val is None or not 88 < radius < 304 or not 7 < h < 102 or conf < 0.08:
            return
        labels.append(
            {
                "angle": float(angle),
                "r": float(radius),
                "value": val,
                "score": round(float(conf), 4),
                "explicit_plus": word.strip().startswith("+"),
                "width": float(w),
                "height": float(h),
                "source": source,
                "mode": mode,
            }
        )

    crops = []
    boxes = []
    if detect_text:
        for poly, word, conf in ocr.readtext(
            gray,
            detail=1,
            paragraph=False,
            text_threshold=0.38,
            low_text=0.18,
            width_ths=0.08,
            min_size=5,
            mag_ratio=1.25,
            batch_size=24,
            canvas_size=1900,
        ):
            corners = np.asarray(poly)
            x, y = corners.mean(0)
            w, h = np.ptp(corners, axis=0)
            add(x, y, w, h, word, float(conf), "ocr")
    for view in (gray, 255 - gray):
        for l, t, r, b in _box_groups(view):
            x, y = (l + r) * 0.5, (t + b) * 0.5
            _, rad = _locate(x, y, mode)
            if not 90 < rad < 300:
                continue
            margin = max(1, round((b - t) * 0.10))
            patch = view[
                max(t - margin, 0) : b + margin, max(l - margin, 0) : r + margin
            ]
            if patch.std() < 11:
                continue
            boxes.append((x, y, r - l, b - t))
            crops.append(patch)
    for bounds, result in zip(boxes, numeral.read(crops)):
        if result and result[1] > 0.52:
            add(*bounds, *result, "ctc")
    return labels, dict(units)
