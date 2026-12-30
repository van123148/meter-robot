"""Read whole spelled-out units, retaining the prefix even when the first crop cut it off."""

import re
from collections import Counter

import cv2
import numpy as np

from .upright_legend import groups

FILLED = {
    "VOLTS": "V",
    "VOLT": "V",
    "MILLIVOLTS": "mV",
    "MICROVOLTS": "µV",
    "KILOVOLTS": "kV",
    "AMPERE": "A",
    "AMPERES": "A",
    "AMPS": "A",
    "MILLIAMPERES": "mA",
    "MILLIAMPS": "mA",
    "MICROAMPERES": "µA",
    "MICROAMPS": "µA",
    "KILOAMPERES": "kA",
}

FILLED.update({s[:-1]: unit for s, unit in list(FILLED.items()) if len(s) >= 9 and s.endswith("S")})


def unit_word(text):
    if text in FILLED:
        return FILLED[text]
    if len(text) < 9:
        return None

    def single_edit(a, b):
        if len(a) == len(b):
            return sum(x != y for x, y in zip(a, b)) == 1
        if len(a) < len(b):
            a, b = b, a
        return len(a) == len(b) + 1 and any(a[:i] + a[i + 1 :] == b for i in range(len(a)))

    matches = {unit for word, unit in FILLED.items() if len(word) >= 9 and single_edit(word, text)}
    if len(matches) == 1:
        return next(iter(matches))


def windows(image, tiles, expired, limit=6):
    props = []
    for views in tiles:
        if expired():
            return
        for p, axes, ev in groups(views):
            w, h = np.linalg.norm(axes, axis=1)
            u, v = axes
            if h < 9 or not 2.1 < w / h < 14.5 or u[0] * v[1] - u[1] * v[0] < 0.65 * w * h:
                continue
            if ev["strength"] < 0.19 or ev["views"] < 2:
                continue
            if max(w, h) > 0.78 * max(image.shape):
                continue
            props.append((ev["strength"] * min(1, w / h / 6.5), p, u / w, v / h, h, w / h))
    chosen = []
    for score, p, u, v, h, ratio in sorted(props, key=lambda row: -row[0]):
        if any(
            np.linalg.norm(p - q) < 0.29 * h and abs(np.dot(dir0, u)) > 0.996 and abs(h / h0 - 1.0) < 0.18
            for q, dir0, h0 in chosen
        ):
            continue
        if len(chosen) >= limit or expired():
            return
        chosen.append((p, u, h))
        shift = np.column_stack([u, v]) * (h / 33.0)
        # Intentionally include several characters BEFORE the landmark. AMPERES may be a suffix.
        mat = np.column_stack([shift, p - shift @ [267.0, 41.0]])
        chip = cv2.warpAffine(
            image, mat, (520, 82), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=1
        )
        g = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY)
        if np.median(g) < 110:
            g = 255 - g
        lo, hi = np.percentile(g[18:64, 142:393], [5, 91])
        if hi - lo < 24:
            continue
        g = np.uint8(np.clip(10 + (g.astype("f") - lo) * (236 / (hi - lo)), 0, 255))
        # Find the continuous baseline of capital letters, no shaft or disconnected numerals.
        binary = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
        _, _, stats, centers = cv2.connectedComponentsWithStats(binary)
        parts = []
        for j, (x, y, d, e, size) in enumerate(stats):
            if (
                j
                and 13 < e < 56
                and 2 <= d <= 84
                and size > 35
                and 23 < y + e / 2 < 59
                and y > 1
                and y + e < 81
            ):
                parts.append((x, y, d, e))
        parts = sorted(parts)
        if len(parts) < 3:
            continue
        height = float(np.median([r[3] for r in parts]))
        mid = float(np.median([y + e / 2 for x, y, d, e in parts]))
        row = [
            b
            for b in parts
            if 0.60 * height < b[3] < 1.65 * height and abs((b[1] + b[3] / 2) - mid) < 0.40 * height
        ]
        if len(row) < 3:
            continue
        chunks = []
        for b in row:
            if not chunks or b[0] - (chunks[-1][-1][0] + chunks[-1][-1][2]) > 0.60 * height:
                chunks.append([])
            chunks[-1].append(b)
        for ch in chunks:
            if len(ch) < 3:
                continue
            x0 = min(x for x, y, d, e in ch)
            x1 = max(x + d for x, y, d, e in ch)
            y0 = min(y for x, y, d, e in ch)
            y1 = max(y + e for x, y, d, e in ch)
            if not x0 - 12 < 267 < x1 + 12 or (x1 - x0) / height < 2.45:
                continue
            left = max(0, x0 - 6)
            right = min(520, x1 + 6)
            top = max(0, y0 - 6)
            bottom = min(82, y1 + 6)
            rect = (
                np.array([[x, y, 1] for x in (left, right) for y in (top, bottom)])
                @ mat.T
                / image.shape[1::-1]
            )
            if np.any(rect < -0.015) or np.any(rect > 1.015):
                continue
            box = np.clip(np.r_[rect.min(0), rect.max(0)], 0, 1).tolist()
            yield g[top:bottom, left:right], box, len(ch), float(score)


def read(get_ocr, image, tiles, expired=lambda: False, actual=None):
    seen = []
    printed = []
    for patch, box, count, det in windows(image, tiles, expired):
        if expired():
            return
        ratio = patch.shape[1] / patch.shape[0]
        if ratio < 2.1:
            continue
        got = get_ocr().recognize(patch, detail=1, paragraph=False)
        if len(got) != 1:
            continue
        text = re.sub("[^A-Z]", "", got[0][1].upper())
        conf = float(got[0][2])
        if actual is not None:
            actual.append((text + " %.2f" % conf, patch))
        text = re.sub(r"^(?:AC|DC)", "", text)
        printed.append(text)
        matched = unit_word(text)
        if not matched or conf < 0.33:
            continue
        if abs(len(text) - count) > 3:
            continue
        seen.append(dict(text=text, label=matched, box=box, conf=det, spelling=conf))
    if not seen:
        return
    tally = Counter(q["label"] for q in seen)
    win, n = tally.most_common(1)[0]
    group = [q for q in seen if q["label"] == win]
    best = max(group, key=lambda e: e["spelling"])
    if win in ("A", "V") and any(("MILLI" in t or "MICRO" in t or "KILO" in t) for t in printed):
        return
    if n < 2 or len(tally) > 1 or best["spelling"] < 0.67:
        return
    return dict(
        best,
        agree=n,
        support=len(printed),
        rank=0.90,
        landmark=True,
        transcription=[e["text"] for e in group],
    )


def tick_suffix(image, result, get_ocr, expired):
    """Read a whole unit printed directly next to an observed top graduation."""
    proof = result.get("graduation_evidence") or {}
    if (
        result.get("unit")
        or result.get("observed_unit")
        or proof.get("agreement", 0) < 3
        or proof.get("sweep_deg", 0) < 155
        or proof.get("shaft_support", 0) < 0.78
        or abs(proof.get("rotation_deg", 180)) > 9
        or len(proof.get("anchors", [])) < 4
    ):
        return
    wh = np.array(image.shape[1::-1])
    pivot = wh * result["pivot_xy_normalized"]
    radius = np.linalg.norm(wh * result["tip_xy_normalized"] - pivot)
    if radius < 78 or expired():
        return
    choices = []
    for mark in proof["anchors"]:
        if mark.get("ocr_votes", 0) < 3 or not mark.get("numeral"):
            continue
        x, y = wh * mark["numeral"]
        if abs(x - pivot[0]) < 0.18 * radius and 0.48 * radius < pivot[1] - y < 1.22 * radius:
            choices.append((x, y, mark["value"]))
    if len(choices) != 1:
        return
    x, y, v = choices[0]
    props = []
    for dl, dr, dh in ((0.19, 0.52, 0.095), (0.21, 0.56, 0.11), (0.18, 0.50, 0.10)):
        if expired():
            return
        l, t, r, b = np.rint([x - dl * radius, y - dh * radius, x + dr * radius, y + dh * radius]).astype(
            int
        )
        if min(l, t) < 0 or r > wh[0] or b > wh[1]:
            return
        tile = image[t:b, l:r]
        g = tile.max(2)
        if np.median(g) > 140 or np.ptp(np.percentile(g, [5, 96])) < 72:
            return
        eng = get_ocr()
        for gray in (255 - g, 255 - cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)):
            if expired():
                return
            chip = cv2.resize(
                gray, None, fx=80 / len(gray), fy=80 / len(gray), interpolation=cv2.INTER_CUBIC
            )
            found = eng.recognize(chip, detail=1, paragraph=False)
            if len(found) != 1:
                continue
            _, txt, prob = found[0]
            m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([A-Z]{4,})", txt.strip().upper())
            if not m or float(m[1]) != v or prob < 0.39:
                continue
            u = FILLED.get(m[2])
            if not u:
                return
            props.append((u, txt, float(prob), [l, t, r, b]))
    if (
        len(props) >= 3
        and len(set(o[0] for o in props)) == 1
        and max(o[2] for o in props) > 0.63
        and len(set(o[3][0] for o in props)) >= 2
    ):
        box = props[0][3] / np.tile(wh, 2)
        return (
            props[0][0],
            box.tolist(),
            dict(visible_words=[v[1] for v in props], matching_crops=len(props), views=6),
        )
