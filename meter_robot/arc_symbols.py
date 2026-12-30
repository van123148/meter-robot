"""Local character verification for signed optical scales. No global range priors."""

from . import arc_text as arc
import cv2
import numpy as np
import math
from collections import Counter

WEIGHT = "relief_label.torchscript"
CAP = [
    "?",
    "#",
    "A",
    "V",
    "mA",
    "mV",
    "µA",
    "µV",
    "kA",
    "kV",
    "W",
    "kW",
    "AMP",
    "AMPS",
    "AMPERES",
    "VOLTS",
    "MILLIAMPERES",
    "VOLTMETER",
    "AMMETER",
    "uA",
    "CHARGE",
    "DISCHARGE",
    "-",
    "+",
    "CHARGING",
    "DISCHARGING",
    "CHG",
    "DIS",
    "D",
    "C",
    "RPM",
    "km/h",
    "mph",
    "psi",
    "bar",
    "MPa",
    "mbar",
]
WORDS = {
    "AMPERES": "A",
    "AMP": "A",
    "AMPS": "A",
    "AMMETER": "A",
    "MILLIAMPERES": "mA",
    "VOLTS": "V",
    "VOLTMETER": "V",
}


def votes(folder, a, point, u, w, scales, expired, angles=(-7.0, 0.0, 7.0)):
    if not (folder / WEIGHT).is_file():
        return []
    if min(point) < 2 or min(a.shape[1::-1] - point) < 2:
        return []
    theta = math.degrees(math.atan2(*u[::-1]))
    pairs = []
    for scale in scales:
        if expired():
            return []
        for angle in angles:
            for dx in (0.0, 0.015, -0.015):
                pt = point + dx * w * u
                pairs.append((scale, dx, angle, arc.tile(a, pt, w * scale, theta + angle)))
    obs = arc.read(arc.load_variant(folder / WEIGHT), [q[-1] for q in pairs], CAP)
    return [(s, p, *row[:3]) for row, (s, p) in zip(pairs, obs)]


def axis(g):
    l, r = g["xy"][2:4]
    u = (r - l) / g["w"]
    if u[0] < 0:
        u = -u
    return u


def caption(folder, a, g, expired):
    u = axis(g)
    w = g["w"]
    ca = g["xy"][7]
    ops = votes(folder, a, ca, u, w, (0.328, 0.43, 0.56, 0.68, 0.87, 1.13, 1.38), expired)
    names = [(WORDS[s], q, d, e, t) for s, q, d, e, t in ops if q > 0.946 and s in WORDS]
    if len(names) < 11 or len({z[0] for z in names}) != 1:
        return
    unit = names[0][0]
    if len({q[2] for q in names}) < 2 or len({q[4] for q in names}) < 2:
        return
    if any(
        p > 0.99 and (s in ("mA", "µA", "A", "V", "µV", "mV", "kA", "kV")) and unit != s
        for s, p, *_ in ops
    ):
        return
    width = w * float(np.median([d for s, p, d, *_ in names]))
    quality = float(np.median([p for s, p, *_ in names]))
    if quality < 0.978:
        return
    return (unit, quality, len(names), width)


def marks(image, g, folder, expired):
    u = axis(g)
    w = g["w"]
    pts = g["xy"][9:11]
    z = g["xy"][4]
    if min(g["conf"][9:11]) < 0.31 or max(g["mad"][9:11]) > 0.064:
        return
    if (
        abs((pts.mean(0) - z) @ u) > 0.122 * w
        or not 0.62 * w < np.linalg.norm(pts[0] - pts[1]) < 1.83 * w
    ):
        return
    signs = []
    for pt in pts:
        views = votes(folder, image, pt, u, w, (0.18, 0.245, 0.30, 0.34, 0.42, 0.51, 0.66), expired)
        matches = [(s, q, d) for s, q, d, *_ in views if q > 0.956 and s in ("+", "-")]
        if len(matches) < 31 or len(set(s for s, q, d in matches)) != 1:
            return
        if len({v[2] for v in matches}) < 4 or np.median([q for s, q, d in matches]) < 0.991:
            return
        signs.append(matches[0][0])
    if signs[0] == signs[1]:
        return
    return dict(left=signs[0], right=signs[1], xy=pts, views=len(views), source="opposite_printed_signs")


def hanging_pairs(a, g, folder, expired):
    u = axis(g)
    w = g["w"]
    digits = []
    for pt in g["xy"][5:7]:
        votes1 = votes(
            folder,
            a,
            pt,
            u,
            w,
            (0.258, 0.32, 0.39, 0.46, 0.52, 0.62, 0.73),
            expired,
            angles=(-4.0, 0.0, 4.0),
        )
        texts = [(s, q, scale) for s, q, scale, *_ in votes1 if q > 0.88 and arc.NUMBER.fullmatch(s)]
        if len(texts) < 15 or len({d for s, q, d in texts}) < 3:
            return
        if len({s for s, q, d in texts if q > 0.958}) != 1:
            return
        word = Counter(s for s, q, d in texts).most_common(1)[0][0]
        if min(float(word), len(texts)) <= 0 or np.median([p for s, p, d in texts]) < 0.955:
            return
        digits.append(word)
    if digits[0] == digits[1]:
        return digits[0]


def tick_pairs(a, g, d):
    """Find pairs of discrete minor strokes adjacent to a hanging pointer.

    Take a cross-section in the plane of the visible shaft. Matched
    strokes must occur on both sides at the same depth on the arc.
    """
    tip, base = d["tip"], d["origin"]
    e = (tip - base) / np.linalg.norm(tip - base)
    u = np.array([-e[1], e[0]])
    step = g["w"] / 300.0
    mat = np.c_[step * u, -step * e, tip - 200 * step * u + 135 * step * e]
    rect = cv2.warpAffine(a, mat, (400, 260), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=1)
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    if g["qual"][5] < 0.5:
        gray = 255 - gray
    base_tone, bright = np.percentile(gray, [36, 99.5])
    if bright < base_tone + 23:
        return
    candidates = []
    for threshold in (0.135, 0.215, 0.32, 0.42, 0.52, 0.65):
        _, cc, stats, centers = cv2.connectedComponentsWithStats(
            np.uint8(gray > base_tone + threshold * (bright - base_tone))
        )
        parts = []
        for j, ((x, y, w, h, n), (xc, yc)) in enumerate(zip(stats[1:], centers[1:]), 1):
            xp = xc - 200
            yp = yc - 135
            if not (
                24 < abs(xp) < 141
                and -13 < yp < 54
                and 4 <= w <= 39
                and 13 <= h <= 53
                and 0.12 < w / h < 1.55
                and n > 0.253 * w * h
            ):
                continue
            parts.append((xp, yp, w, h, n))
        for x, y, wi, hi, ni in parts:
            if x >= 0:
                continue
            for s, t, wj, hj, nj in parts:
                if s <= 0 or abs(x + s) > 48 or abs(y - t) > 17:
                    continue
                if (
                    min(wi, wj) < 0.41 * max(wi, wj)
                    or min(hi, hj) < 0.51 * max(hi, hj)
                    or min(ni, nj) < 0.29 * max(ni, nj)
                ):
                    continue
                # Estimate the displacement relative to this local pair.
                offset = (x + s) * 0.5
                width = (s - x) * 0.5
                if width > 125:
                    continue
                candidates.append([threshold, offset, width, float(np.mean([y, t]))])
    if len(candidates) < 3 or len({k[0] for k in candidates}) < 3:
        return
    data = np.asarray(candidates)
    local = data[data[:, 2] < data[:, 2].min() + 15.0]
    if len(local) < 3 or np.ptp(local[:, 1]) > 10:
        return
    off = float(np.median(local[:, 1]))
    half = float(np.median(local[:, 2]))
    # Resolve whether these are 1/2 or 1/3 steps from the printed centre.
    n = round(150.0 / half)
    if not 2 <= n <= 7 or abs(half * n - 150) > 24:
        return
    if abs(off) > half * 0.635:
        return
    estimate = -off / (half * n)
    return dict(
        pairs=len(local),
        offset=round(off, 3),
        step=round(half, 3),
        steps_per_side=n,
        travel=round(estimate, 6),
    )


def confirmed_symbol(a, folder, g, d, expired):
    """Read a standalone symbol on a signed arc, including beside the battery emblem."""
    o, t, l, r, z, le, ri, ca = g["xy"][:8]
    w = g["w"]
    u = axis(g)
    positions = []
    if g["conf"][7] > 0.39 and g["mad"][7] < 0.061:
        positions.append(ca)
    # A sign or battery icon alone never supplies the unit. The offset
    # crops must independently contain a high-confidence complete letter.
    for side in (-1.0, 1.0):
        positions.append(o + (z - o) * 0.22 + 0.53 * side * (r - l))
        positions.append(o + (z - o) * 0.25 + 0.44 * side * (r - l))
    rows = []
    for pt in positions:
        if expired():
            return
        checks = votes(
            folder,
            a,
            pt,
            u,
            w,
            (0.32, 0.39, 0.41, 0.46, 0.52, 0.58, 0.62, 0.73),
            expired,
            (-5.0, 0.0, 5.0),
        )
        good = [
            item
            for item in checks
            if item[1] > 0.977 and item[0] in ("A", "V", "mA", "mV", "µA", "µV", "kA", "kV")
        ]
        if len(good) < 18 or len(set(z[0] for z in good)) != 1 or len({z[2] for z in good}) < 3:
            continue
        s = good[0][0]
        if any(key != s and key != "?" and pr > 0.961 for key, pr, *_ in checks):
            continue
        if np.median([q for _, q, *_ in good]) < 0.99:
            continue
        width = float(np.median([q[2] for q in good])) * w
        angle = math.degrees(math.atan2(*u[::-1]))
        crops = [
            arc.tile(a, pt, width * scale, angle + turn)
            for scale in (0.885, 1.0, 1.12, 1.24)
            for turn in (-6.0, 0.0, 6.0)
        ]
        if expired():
            return
        aux = arc.read(arc.load(folder / arc.WEIGHT), crops)
        agree = sum(t == s and p > 0.84 for t, p in aux)
        if agree < 5 or any(t != s and t not in ("?", "-", "+") and p > 0.94 for t, p in aux):
            continue
        edge = width * np.array([0.262, 0.287])
        box = np.r_[pt - edge, pt + edge] / np.tile(a.shape[1::-1], 2)
        if min(box) < 0 or max(box) > 1:
            continue
        rows.append(
            (
                s,
                box.tolist(),
                "signed_face_isolated_symbol",
                dict(hits=len(good), auxiliary_hits=agree, models=2),
            )
        )
    if len({v[0] for v in rows}) == 1:
        return max(rows, key=lambda q: (q[-1]["hits"], q[-1]["auxiliary_hits"]))


def signed_numbers(a, folder, g, labels, expired):
    """Both signs, two same tangent numeral readings and one independent
    native OCR corroboration. Used on faces where a unit occupies zero."""
    if g["hanging"] or g["qual"][2] < 0.87 or not marks(a, g, folder, expired):
        return
    w = g["w"]
    o, _, l, r, z, le, ri = g["xy"][:7]
    if max(g["mad"][1:7]) > 0.024:
        return
    if not 0.61 < min(g["conf"][1:7]) or not 0.55 < min(g["angular"]):
        return
    ends = []
    matched = 0
    for pos in (le, ri):
        e = pos - o
        u = np.array([-e[1], e[0]]) / np.linalg.norm(e)
        sample = votes(
            folder,
            a,
            pos,
            u,
            w,
            (0.32, 0.39, 0.41, 0.46, 0.52, 0.58, 0.62, 0.73),
            expired,
            (-5.0, 0.0, 5.0),
        )
        good = [z for z in sample if z[1] > 0.907 and arc.NUMBER.fullmatch(z[0])]
        if (
            len(good) < 17
            or len({z[0] for z in good}) != 1
            or len({z[2] for z in good if z[1] > 0.989}) < 3
        ):
            return
        word = good[0][0]
        for txt, n, c in labels:
            if np.linalg.norm(c - pos) > 0.076 * w:
                continue
            if abs(float(txt)) != float(word):
                return
            if n >= 5:
                matched += 1
        ends.append((word, len(good), pos))
    if not matched or ends[0][0] != ends[1][0] or float(ends[0][0]) <= 0:
        return
    return ends, None
