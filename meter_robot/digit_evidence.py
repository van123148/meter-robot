"""A second optical check for dim segments and dot-matrix lettering."""

import re
from collections import Counter

import cv2
import numpy as np


def closed_loop(image, z, p):
    # Only adjudicate a 0/1 dispute at the trailing edge. A 0 has two distinct
    # vertical pairs linked by top and bottom strokes but no middle stroke.
    text = z["text"]
    prior = p.get("text") or ""
    if (
        not prior.endswith("1")
        or text != prior[:-1] + "0"
        or len(text) < 4
        or "." not in text
        or p.get("kind") != "digital"
        or not p.get("primary_row_bbox")
        or abs(z["angle"]) > 8
        or z["count"] < 8
        or z["marks"] < 0.8 * z["count"]
        or z["quality"] < 0.72
        or z["bottom"] < 0.55
        or len(z["alternatives"]) < 2
        or z["alternatives"][1][0] != prior
        or z["dominance"] < 0.41
    ):
        return False
    left, top, right, bottom = np.array(z["box"]) * np.tile(image.shape[1::-1], 2)
    height = z["height"]
    if height < 20 or not 0.8 * height < bottom - top < 1.32 * height:
        return False
    axis = np.deg2rad(z["angle"])
    c = np.array([right - 0.31 * height, (top + bottom) * 0.5 + (right - left) * np.tan(axis) * 0.5])
    mat = cv2.getRotationMatrix2D(tuple(c), z["angle"], 80.0 / height)
    mat[:, 2] += [46 - c[0], 56 - c[1]]
    patch = cv2.warpAffine(image, mat, (92, 112), flags=2, borderMode=1)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype("f")
    lo, hi = np.percentile(gray, [4, 86])
    if hi - lo < 29:
        return False
    contrast = (hi - gray) / (hi - lo)

    # Search short bands to tolerate a slanted digit without crossing its neighbours.
    def strength(a, b, x, y, horizontal=False):
        cell = contrast[a:b, x:y]
        return float(np.percentile(cell, 89, axis=0 if horizontal else 1).mean())

    edges = [
        strength(29, 46, 20, 44),
        strength(65, 82, 12, 40),
        strength(29, 46, 51, 75),
        strength(65, 82, 49, 73),
        strength(9, 33, 40, 56, True),
        strength(81, 103, 31, 49, True),
    ]
    interior = [
        np.median(contrast[31:46, 43:54]),
        np.median(contrast[60:80, 38:48]),
        np.median(contrast[49:61, 36:53]),
    ]
    return bool(
        min(edges) > 0.31
        and min(edges) > 0.37 * max(edges)
        and np.mean(edges) > 0.49
        and max(interior) < 0.20
        and max(interior) < 0.45 * min(edges)
    )


def read_line(image, views, boxes, get_ocr, expired):
    # A single complete line is needed before trying character OCR; never add a digit
    # just because a shorter reading fits a common meter format.
    pool = [
        v
        for v in views
        if len(v["body"]) >= 4
        and v["point"] > 0.48
        and 1 <= v["marks"] <= 3
        and abs(v["angle"]) < 9
        and v["height"] >= 13
        and v["mean"] > 0.4
    ]
    if not pool or len(pool) > 16:
        return
    best = max(pool, key=lambda q: (len(q["body"]), q["mean"]))
    text = best["text"]
    if not re.fullmatch(r"-?\d+\.\d+", text):
        return
    repeats = [v for v in pool if v["text"] == text]
    if len(repeats) < 2 or len(text.replace(".", "")) < 5:
        return
    scale = np.tile(image.shape[1::-1], 2)
    x, y, r, h = np.rint(np.array(best["bbox"]) * scale).astype(int)
    match = [
        (b, c)
        for b, c, pane in boxes
        if pane and c > 0.27 and b[0] <= x + 1 and r < b[2] and b[1] < y < h < b[3]
    ]
    if len(match) != 1 or expired():
        return
    rect, confidence = match[0]
    l, t, w, b = rect.astype(int)
    if (
        w - r < 0.62 * (h - y)
        or x - l > 1.4 * (h - y)
        or (w - l) > 1200
        or min(h - y, r - x) < 12
        or not 1.6 < (r - x) / (h - y) < 6.0
    ):
        return
    i = min(5.0, max(1.0, round(560 / (w - l))))
    num = []
    units = []
    raw = []
    eng = get_ocr()

    def recog(area):
        if expired() or min(area.shape) < 8:
            return "", 0.0
        got = eng.recognize(area, detail=1, paragraph=False)
        return (got[0][1].strip(), float(got[0][2])) if len(got) == 1 else ("", 0.0)

    trim = lambda s: s.strip(" |'\".,:;")
    for channel in (None, 2, 0):
        if expired():
            return
        gray = (
            cv2.cvtColor(image[t:b, l:w], cv2.COLOR_BGR2GRAY)
            if channel is None
            else image[t:b, l:w, channel]
        )
        low, high = np.percentile(gray, [2, 94])
        if high - low < 22:
            continue
        for p in (0.13, 0.24, 0.32):
            if expired():
                return
            top = max(t, int(y - (h - y) * p))
            bot = min(b, int(h + (h - y) * 0.1))
            a = gray[top - t : bot - t]
            f = np.uint8(np.clip((a.astype("f") - low) * 238 / max(18, high - low), 0, 255))
            f = cv2.resize(f, None, fx=i, fy=i, interpolation=2)
            n, conf = recog(f[:, : int(i * (r - l + 1))])
            num.append((n, conf))
            if n != text or conf < 0.65:
                continue
            word, prob = recog(f[:, int(i * (r - l)) :])
            word = trim(word)
            if prob > 0.11:
                units.append(word)
            if p == 0.13 or p == 0.24:
                whole, prob = recog(f)
                if prob > 0.24 and whole.startswith(text):
                    raw.append(trim(whole[len(text) :]))
    if expired() or sum(x == text and c > 0.84 for x, c in num) < 4 or sum(x == text for x, c in num) < 6:
        return
    if any(n != text and c > 0.67 and re.fullmatch(r"-?\d+\.\d+", n) for n, c in num):
        return

    def symbol(u):
        # Retain case for the SI prefix. DC and AC describe mode, not magnitude.
        m = re.fullmatch(r"(m|k|µ|u)?([aAvV])(?:[dDaA][cC])", u)
        if m:
            return (m.group(1) or "").replace("u", "µ") + m.group(2).upper()

    votes = Counter(symbol(w) for w in units if symbol(w))
    joint = Counter(symbol(w) for w in raw if symbol(w))
    if len(votes) != 1 or set(votes) != set(joint):
        return
    label, hits = votes.most_common()[0]
    if (
        hits < 3
        or hits < 0.60 * len(units)
        or any(w.startswith(("m", "µ", "k", "M")) for w in units + raw if symbol(w) != label)
    ):
        return
    from .measurement_units import UNIT_QUANTITY

    if label not in UNIT_QUANTITY:
        return
    return dict(
        text=text,
        unit=label,
        screen_bbox=(rect / scale).tolist(),
        screen_confidence=confidence,
        bbox=best["bbox"],
        unit_bbox=([r, y, w, h] / scale).tolist(),
        angle=best["angle"],
        words=units,
        agree=hits,
        ocr=sum(n == text for n, c in num),
        views=len(num),
    )


def reflective_leading_stroke(image, views, z, prior, unit):
    """Confirm a split leading 1. The row locator, longer OCR readings, and ink on both sides of the glare must agree."""
    txt = z["text"]
    h = z["height"]
    row = prior.get("primary_row_bbox")
    if (
        not row
        or not prior.get("screen_bbox")
        or not unit
        or unit["matches"] < 8
        or unit["prob"] < 0.9
        or prior.get("unit") != unit["recognized_unit"]
        or prior.get("text") != txt
        or abs(z["angle"]) > 10
        or h < 25
        or not re.fullmatch(r"\d+\.\d+", txt)
        or z["count"] < 10
        or z["dominance"] < 0.6
        or z["quality"] < 0.7
        or z["marks"] < 0.7 * z["count"]
    ):
        return
    size = np.tile(image.shape[1::-1], 2)
    x, y, r, b = np.asarray(z["box"]) * size
    u, t, w, d = np.asarray(row) * size
    if not (
        0.10 * h < x - u < 0.55 * h
        and abs(w - r) < 0.12 * h
        and abs(t - y) < 0.2 * h
        and abs(b - d) < 0.18 * h
    ):
        return
    group = []
    for v in views:
        if (
            v.get("checked_text") != "1" + txt
            or v["marks"] != 1
            or v["point"] < 0.53
            or abs(v["angle"] - z["angle"]) > 10
        ):
            continue
        l, top, right, bot = np.asarray(v["bbox"]) * size
        if (
            0.35 * h < x - l < 0.97 * h
            and abs(r - right) < 0.12 * h
            and abs(b - bot) < 0.19 * h
            and abs(top - y) < 0.32 * h
        ):
            group.append(v)
    if len(group) < 4 or max(v["minimum"] for v in group) < 0.40:
        return
    # Check that the contrasting vertical strokes are flanked on BOTH sides by
    # lighter glass. A continuous LCD bezel edge cannot satisfy this test.
    levels = np.linspace(0.10, 0.90, 17)
    ys = np.rint(y + h * levels).astype(int)
    if x < 0.6 * h or x + 0.5 * h >= image.shape[1] or min(ys) < 0 or max(ys) >= image.shape[0]:
        return
    for shift in np.linspace(-0.08, 0.08, 5):
        for shear in (0.12, 0.18, 0.25, 0.31):
            xx = x + h * (shift + (0.15 - levels) * shear)
            xs = np.rint(xx[:, None] + np.arange(-7, 8) * h / 44.0).astype(int)
            bands = cv2.cvtColor(image[ys[:, None], xs], cv2.COLOR_BGR2GRAY)
            middle = bands[:, 6:9].mean(1)
            diff = np.minimum(bands[:, :4].mean(1), bands[:, -4:].mean(1)) - middle
            if (
                np.sum(diff[1:7] > 13) < 3
                or np.sum(diff[12:] > 21) < 3
                or max(middle[7:12]) < 210
                or max(middle[7:12]) - max(min(middle[1:7]), min(middle[12:])) < 35
            ):
                continue
            box = np.median([v["bbox"] for v in group], 0).tolist()
            return dict(
                z,
                text=group[0]["checked_text"],
                box=box,
                count=len(group),
                marks=len(group),
                leading_evidence=dict(
                    short_votes=z["count"],
                    full_votes=len(group),
                    two_segments=True,
                    glare_peak=float(max(middle[7:12])),
                ),
            )
