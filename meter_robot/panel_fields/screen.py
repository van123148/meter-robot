"""Image-only reading of a column of live measurements on an LCD.
No device ID, external scale, fixed layout or trainable parameters.
"""

import re
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from meter_robot.measurement_units import UNIT_QUANTITY, screen_unit
from meter_robot.passive_glass import glass_candidates, inspect_glass

from .punctuation import joined_dot, line_view, point

EXTRA = {
    "Wh": "energy",
    "MWh": "energy",
    "GWh": "energy",
    "mWh": "energy",
    "MW": "power",
    "kVA": "apparent_power",
    "VA": "apparent_power",
    "kvar": "reactive_power",
    "var": "reactive_power",
    "kvarh": "reactive_energy",
    "Ah": "charge",
    "mAh": "charge",
    "ppm": "concentration",
    "dB": "level",
    "°C": "temperature",
    "%": "percentage",
}


def unit(word):
    word = word.strip(" :;|").replace(" ", "")
    for u in EXTRA:
        if word == u or (word[0:1] == u[0:1] and word[1:].lower() == u[1:].lower()):
            return u
    return screen_unit(word)


NUM = re.compile(
    r"([+-]?(?:[0-9]{1,10}(?:[.][0-9]{1,8})?|[.][0-9]{1,8}))([a-zA-Z%°µΩ]*)"
)
BLOCK = re.compile(
    r"(?:SET(?:TING|POINT)?|HOLD|PEAK|MAX|MIN|AVG|CAL|TEST|LIMIT|ERR|MEM|TIME|RANGE|MODEL|CAT|RATED|DEMO|HIST(?:ORY)?|ALARM|REF|SV|DATE|LOW|HIGH|PRESET|SAVED|TIMER|OL)",
    re.I,
)


@dataclass
class Token:
    q: np.ndarray
    v: int
    p: float
    text: str = ""
    suffix: str = ""
    up: float = 0.0
    uq: object = None

    def __post_init__(self):
        self.x, self.y = self.q.mean(axis=0)
        self.l, self.r = self.q[:, 0].min(), self.q[:, 0].max()
        self.h = max(1.0, np.linalg.norm(self.q[3] - self.q[0]))
        self.w = self.r - self.l

    @property
    def digits(self):
        return self.text.strip("+-").replace(".", "")


def parse(views):
    nums, suffixes, blocks = [], [], []
    for vi, view in enumerate(views):
        for q, raw, p in view:
            word = raw.strip(" :;|").replace("−", "-").replace(",", ".")
            q = np.array(q, dtype=float)
            if BLOCK.fullmatch(word) and p > 0.36:
                blocks.append(Token(q, vi, p, word))
                continue
            u = unit(word)
            if u and p > 0.10:
                suffixes.append(Token(q, vi, p, u))
                continue
            if re.search(r"\d\s+\d", word) and len(re.findall(r"\s+", word)) > 1:
                continue
            word = word.replace(" ", "")
            m = NUM.fullmatch(word)
            if not m or p < 0.025:
                continue
            val, s = m.groups()
            u = unit(s) if s else ""
            if s and not u:
                continue
            uq = None
            if u:
                t = (len(val) + 0.20) / (len(word) + 0.3)
                uq = q.copy()
                q[[1, 2]] = uq[[0, 3]] * (1 - t) + uq[[1, 2]] * t
                uq[[0, 3]] = q[[1, 2]]
            a = Token(q, vi, p, val, u, p if u else 0, uq)
            if a.h >= 6 and a.w >= a.h * 0.18 * len(a.digits):
                nums.append(a)
    # One-to-one association on each view. A distant range legend cannot
    # borrow a number across another measurement.
    for b in suffixes:
        links = []
        for i, a in enumerate(nums):
            if a.v != b.v or a.suffix:
                continue
            dy = abs(a.y - b.y) / a.h
            gap = (b.l - a.r) / a.h
            if not (-0.36 < gap < 3.45 and dy < 0.62 and 0.27 < b.h / a.h < 1.66):
                continue
            links.append((dy * 2 + max(gap, 0) * 0.36, i))
        if links:
            _, i = min(links)
            a = nums[i]
            a.suffix, a.up, a.uq = b.text, b.p, b.q
    return nums, blocks


def same(a, b):
    return (
        abs(a.y - b.y) < 0.47 * max(a.h, b.h)
        and min(a.r, b.r) - max(a.l, b.l) > 0.53 * min(a.w, b.w)
        and abs(a.x - b.x) < 0.39 * max(a.w, b.w)
    )


def aligned(a, b):
    h = max(a.h, b.h)
    return (
        min(a.h, b.h) > 0.42 * h
        and 0.69 * h < abs(a.y - b.y) < 3.8 * h
        and min(abs(a.x - b.x), abs(a.r - b.r), abs(a.l - b.l)) < 1.14 * h
        and min(a.r, b.r) - max(a.l, b.l) > 0.38 * min(a.w, b.w)
    )


def clusters(nums):
    groups = []
    for a in sorted(nums, key=lambda z: -z.w):
        for group in groups:
            if same(a, group[0]):
                group.append(a)
                break
        else:
            groups.append([a])
    return groups


def stacks(rows):
    rows = list(rows)
    while rows:
        stack = [rows.pop()]
        for a in stack:
            remaining = []
            for b in rows:
                (stack if aligned(a, b) else remaining).append(b)
            rows = remaining
        if len(stack) > 1:
            yield sorted(stack, key=lambda a: a.y)


def windows(gray, views):
    h, w = gray.shape
    nums, _ = parse(views)
    rows = [
        max(g, key=lambda a: a.p + 0.2 * bool(a.suffix))
        for g in clusters(nums)
        if len(g[0].digits) > 1
    ]
    boxes = []
    for group in stacks(rows):
        hh = np.median([a.h for a in group])
        # Allow missed outer lines and units. Width is in text heights.
        box = (
            min(a.l for a in group) - 3 * hh,
            min(a.y for a in group) - 3.25 * hh,
            max(a.r for a in group) + 5.6 * hh,
            max(a.y for a in group) + 3.25 * hh,
        )
        rank = len(group) + sum(bool(a.suffix) + ("." in a.text) for a in group)
        boxes.append((rank, box, hh))
    if not boxes:
        for q in glass_candidates(gray):
            x, y, b, t = cv2.boundingRect(q.astype("float32"))
            if t < 0.075 * h or b * t < 0.02 * w * h or b * t > 0.88 * w * h or b < t:
                continue
            score = 2 * sum(x < a.x < x + b and y < a.y < y + t for a in rows) + min(
                0.55, b * t / (w * h)
            )
            boxes.append((score, (x - 5, y - 5, x + b + 5, y + t + 5), t / 7))
    keep = []
    for _, (l, t, r, b), hh in sorted(boxes, reverse=True):
        l, t, r, b = max(0, int(l)), max(0, int(t)), min(w, int(r)), min(h, int(b))
        if min(b - t, r - l) < 25:
            continue
        area = (r - l) * (b - t)
        if any(
            max(0, min(r, x2) - max(l, x)) * max(0, min(b, y2) - max(t, y))
            > 0.56 * min(area, (y2 - y) * (x2 - x))
            for x, y, x2, y2 in keep
        ):
            continue
        yield (l, t, r, b), hh
        keep.append((l, t, r, b))
        if len(keep) == 2:
            break


def detect(ocr, v, mag, width, canvas):
    return ocr.readtext(
        v,
        detail=1,
        paragraph=False,
        canvas_size=canvas,
        mag_ratio=mag,
        width_ths=width,
        min_size=8,
        low_text=0.32,
        text_threshold=0.55,
        link_threshold=0.35,
        add_margin=0.08,
        batch_size=10,
    )


def full(ocr, g):
    finest = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(9, 9)).apply(g)
    return [
        [
            [np.round(b, 2).tolist(), w, float(p)]
            for b, w, p in detect(ocr, v, mag, width, 1664)
        ]
        for v, mag, width in ((g, 1.4, 0.25), (finest, 2.0, 0.13))
    ]


def enlarged(ocr, g, native, views):
    h, w = g.shape
    sy, sx = native.shape[0] / h, native.shape[1] / w
    for (x, y, r, b), ht in windows(g, views):
        left, top, right, bot = (
            round(x * sx),
            round(y * sy),
            round(r * sx),
            round(b * sy),
        )
        crop = native[top:bot, left:right]
        z = min(1280 / max(b - y, r - x), max(1.36, min(5.0, 64 / ht)))
        chip = cv2.resize(
            crop,
            (round((r - x) * z), round((b - y) * z)),
            interpolation=cv2.INTER_CUBIC,
        )
        lo, hi = np.percentile(chip, (2, 98))
        if hi - lo < 10:
            continue
        enhanced = np.uint8(
            np.clip((chip.astype(float) - lo) * 255 / (hi - lo), 0, 255)
        )
        enhanced = cv2.addWeighted(
            enhanced, 1.48, cv2.GaussianBlur(enhanced, (0, 0), 1.5), -0.48, 0
        )
        if np.median(enhanced) < 100:
            enhanced = 255 - enhanced
        for src, width in ((chip, 0.14), (enhanced, 0.39)):
            transform = np.array(
                [(right - left) / sx / src.shape[1], (bot - top) / sy / src.shape[0]]
            )
            yield [
                [
                    (np.float64(q) * transform + [left / sx, top / sy])
                    .round(2)
                    .tolist(),
                    v,
                    float(p),
                ]
                for q, v, p in detect(ocr, src, 1.0, width, 1280)
            ]


def vote(g, group):
    # Group by digits *before* selecting punctuation. Keep a real sign;
    # do not use magnitudes, other rows or expected ranges to place dots.
    digits = Counter()
    for a in group:
        digits[a.digits] += (0.32 + 0.68 * a.p) * (1 + 0.08 * min(6, len(a.digits)))
    best = digits.most_common(1)[0][0]
    agrees = [a for a in group if a.digits == best]
    a = max(agrees, key=lambda a: a.p + 0.08 * bool(a.suffix))
    minus = sum(x.text.startswith("-") for x in agrees)
    sign = "-" if minus and minus * 2 >= len(agrees) else ""
    dots = Counter()
    physical = Counter()
    for x in agrees:
        if "." in x.text:
            dots[x.text.lstrip("+-").index(".")] += 0.5 + x.p
        m = point(g, x.q, len(best))
        if m:
            physical[m] += 1
    method = "integer"
    if physical and (not dots or physical.most_common(1)[0][1] >= 2):
        pos = physical.most_common(1)[0][0]
        method = "pixels"
    elif dots:
        pos = dots.most_common(1)[0][0]
        method = "ocr"
    else:
        pos = None
    val = sign + (best if pos is None else best[:pos] + "." + best[pos:])
    units = Counter()
    for b in group:
        if b.suffix:
            units[b.suffix] += (0.15 + b.up) * (0.86 + 0.14 * len(b.suffix))
    u = units.most_common(1)[0][0] if units else ""
    b = max((x for x in group if x.suffix == u), key=lambda x: x.up)
    r = Token(a.q, a.v, a.p, val, u, b.up, b.uq)
    r.support = len(set(x.v for x in agrees))
    r.method = method
    return r


def blocked(a, markers):
    for b in markers:
        if b.p < 0.42:
            continue
        if abs(a.y - b.y) < 0.62 * a.h and a.l - 5 * a.h < b.x < a.r + 0.64 * a.h:
            return True
        if (
            b.text.upper() in ("HOLD", "DEMO", "HISTORY", "TEST")
            and 0 < a.y - b.y < 5 * a.h
            and a.l - 3 * a.h < b.x < a.r + 3 * a.h
        ):
            return True
    return False


SAFE = dict(
    alarm=None,
    measurements=[],
    acceptance_passed=False,
    review_required=True,
    optical_only=True,
    estimate_only=True,
)


def segmented(native, a, scale):
    if "." in a.text or len(a.digits) < 3:
        return
    chip = line_view(native, a.q * scale)
    if chip is None:
        return
    if np.median(chip) < 112:
        chip = 255 - chip
    # Reuse the existing seven-segment decoder on an automatically
    # located line. Require a full-width string and a visible dot.
    alternatives = set()
    for val, cells, strength in inspect_glass(chip):
        if strength < 3 or not re.fullmatch(r"\d+\.\d+", val):
            continue
        text = val.replace(".", "")
        if abs(len(text) - len(a.digits)) > 1:
            continue
        if (
            cells[0][0] > 0.24 * chip.shape[1]
            or cells[-1][0] + cells[-1][2] < 0.76 * chip.shape[1]
        ):
            continue
        if len(text) < len(a.digits) and a.digits[0] != text[0]:
            continue
        alternatives.add(val)
    if len(alternatives) == 1:
        a.text = ("-" if a.text.startswith("-") else "") + alternatives.pop()
        a.method = "segment_geometry"
    elif not alternatives:
        pos = joined_dot(chip, len(a.digits))
        if pos:
            a.text = (
                ("-" if a.text.startswith("-") else "")
                + a.digits[:pos]
                + "."
                + a.digits[pos:]
            )
            a.method = "touching_dot"


def rows(gray, views, native=None):
    nums, markers = parse(views)
    h, w = gray.shape

    def rect(q):
        return (
            np.clip(np.hstack((q.min(0), q.max(0))) / [w, h, w, h], 0.0, 1.0)
            .round(6)
            .tolist()
        )

    def emit(a):
        return dict(
            kind="digital",
            status="candidate",
            read_path="multirow_lcd",
            text=a.text,
            unit=a.suffix or None,
            value=float(a.text),
            quantity=UNIT_QUANTITY.get(a.suffix, EXTRA.get(a.suffix)),
            bbox=rect(a.q),
            unit_bbox=rect(a.uq) if a.suffix else None,
            views=a.support,
            decimal_method=a.method,
            **SAFE,
        )

    gs = clusters(nums)
    if native is None:
        native = gray
    scale = [native.shape[1] / w, native.shape[0] / h]
    for a in nums:
        a.q *= scale
    voted = [vote(native, group) for group in gs]
    for a in voted:
        a.q = a.q / scale
        a.__post_init__()
    fields = [
        a
        for a in voted
        if (len(a.digits) > 1 or a.suffix)
        and (a.support > 1 or a.p > 0.32 or (a.suffix and a.p > 0.12))
        and not blocked(a, markers)
    ]
    result = []
    for col in stacks(fields):
        typical = max(a.h for a in col)
        col = [a for a in col if a.h >= 0.42 * typical]
        if len(col) < 2:
            continue
        for a in col:
            segmented(native, a, scale)
        cues = sum(bool(a.suffix) for a in col)
        decimals = sum("." in a.text for a in col)
        # Exclude scales, clock labels and numeric legends. Missing units
        # stay unknown instead of propagating an adjacent row's unit.
        if not (
            cues >= 2
            or (cues and decimals)
            or (decimals >= 3 and all(a.support > 1 for a in col))
        ):
            continue
        if not any(len(a.digits) >= 3 or "." in a.text for a in col):
            continue
        for a in col:
            if not a.suffix and (a.support < 2 and a.p < 0.6 or len(a.digits) < 3):
                continue
            result.append(emit(a))
    return sorted(result, key=lambda r: (r["bbox"][1], r["bbox"][0]))
