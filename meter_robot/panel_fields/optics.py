"""Recognize numeric rows and SI suffixes from glyphs on a rectified screen."""

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from .glyphs import ALPH, predict
from .rectify import box, display_quads, masks, rectify
from .screen import unit


@dataclass
class Ink:
    x: int
    y: int
    w: int
    h: int
    area: int
    symbol: str = ""
    prob: float = 0.0

    def __post_init__(self):
        self.r = self.x + self.w
        self.b = self.y + self.h
        self.cx = self.x + 0.5 * self.w
        self.cy = self.y + 0.5 * self.h


def parts(mask):
    h, w = mask.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if len(stats) > 1000:
        return []
    items = []
    patches = []
    for i, (x, y, a, b, n) in enumerate(stats[1:], 1):
        if (
            b < 2
            or a < 2
            or n < 4
            or b > 0.85 * h
            or a > 0.78 * w
            or a > 3 * b
            or b > 18 * a
        ):
            continue
        items.append(Ink(*map(int, (x, y, a, b, n))))
        patches.append(np.uint8(labels[y : y + b, x : x + a] == i) * 255)
    for t, p in zip(items, predict(patches)):
        t.symbol = ALPH[int(p.argmax())]
        t.prob = float(p.max())
        if t.w / t.h < 0.245 and t.area / (t.w * t.h) > 0.54:
            t.symbol = "1"
            t.prob = max(0.76, t.prob)
    return items


def percent(ink, H, mask):
    if not ink:
        return False
    if ink[0].symbol == "%" and ink[0].prob > 0.38:
        return True
    a = ink[0]
    inside = [z for z in ink if z.r <= a.x + 1.3 * H]
    if len(inside) < 2:
        return False
    r = max(e.r for e in inside)
    y = min(e.y for e in inside)
    b = max(e.b for e in inside)
    if not 0.48 * H < b - y < 1.45 * H:
        return False
    roi = mask[y:b, a.x : r]
    p = predict([roi])[0]
    return p[ALPH.index("%")] > 0.56


def suffix(ink, H, baseline, mask):
    if not ink:
        return None, None, 0.0
    u = ink[0]
    getbox = lambda els: [
        min(z.x for z in els),
        min(z.y for z in els),
        max(z.r for z in els),
        max(z.b for z in els),
    ]
    # Degree is a separate small upper component. Never append it as zero.
    if (
        u.cy < baseline - 0.38 * H
        and 0.075 * H < u.h < 0.47 * H
        and 0.3 < u.w / u.h < 1.8
        and len(ink) > 1
    ):
        letter = ink[1]
        if (
            letter.symbol in "CF"
            and letter.h >= 1.3 * u.h
            and letter.x - u.r < 0.42 * H
        ):
            return "°" + letter.symbol, getbox(ink[:2]), letter.prob
    if percent(ink, H, mask):
        return "%", getbox([z for z in ink if z.r <= u.x + 1.3 * H] or [u]), 0.87
    letters = []
    for z in ink[:4]:
        if (
            not 0.25 * H < z.h < 1.5 * H
            or z.prob < 0.34
            or z.symbol.isdigit()
            or z.symbol == "?"
            or letters
            and z.x - letters[-1].r > 0.49 * H
        ):
            break
        letters.append(z)
    while letters:
        raw = "".join(t.symbol for t in letters)
        us = unit(raw)
        if us and raw != "C":
            return us, getbox(letters), min(t.prob for t in letters)
        letters.pop()
    return None, None, 0.0


def from_start(t, items, mask):
    H = t.h
    left = [
        k
        for k in items
        if k.r <= t.x + 0.04 * H
        and t.x - k.r < 0.43 * H
        and abs(t.b - k.b) < 0.21 * H
        and 0.68 * H < k.h < 1.38 * H
    ]
    if any(k.symbol.isdigit() and k.prob > 0.45 for k in left):
        return
    right = sorted(
        (
            k
            for k in items
            if k is not t
            and k.x >= t.r - 0.10 * H
            and t.y - 0.20 * H < k.cy < t.b + 0.16 * H
            and k.h < 1.5 * H
            and k.h > 0.045 * H
        ),
        key=lambda k: k.x,
    )
    num = [t]
    s = t.symbol
    dot = False
    remainder = []
    for i, z in enumerate(right):
        gap = z.x - num[-1].r
        if gap > 1.05 * H or len(s) > 11:
            break
        if z.area < 0.0019 * H * H:
            continue
        if (
            0.055 * H < z.h < 0.34 * H
            and z.w < 0.35 * H
            and t.b - 0.28 * H < z.cy < t.b + 0.12 * H
            and z.w > 0.035 * H
            and not dot
            and gap < 0.41 * H
        ):
            s += "."
            num.append(z)
            dot = True
            continue
        if z.h < 0.38 * H and z.cy < t.b - 0.38 * H:
            remainder = right[i:]
            break
        if z.h < 0.24 * H:
            continue
        if (
            z.symbol.isdigit()
            and z.prob >= 0.32
            and (0.40 if dot else 0.69) * H < z.h < 1.38 * H
            and abs(z.b - t.b) < 0.21 * H
            and gap < 0.56 * H
        ):
            s += z.symbol
            num.append(z)
            continue
        remainder = right[i:]
        break
    if len(s.replace(".", "")) < 2 or s[-1] == "." or len(s) > 11:
        return
    if not remainder:
        remainder = [
            z
            for z in right
            if z.x >= num[-1].r - 0.035 * H
            and z.h > 0.09 * H
            and z.x - num[-1].r < 5 * H
        ]
    if remainder and remainder[0].x - num[-1].r > 3.3 * H:
        remainder = []
    # A cluster on the left at mid-height can represent a minus, never a baseline dot.
    neg = [
        z
        for z in items
        if -0.02 * H < t.x - z.r < 0.39 * H
        and abs(z.cy - t.cy) < 0.17 * H
        and 0.12 * H < z.w < 0.62 * H
        and z.w > 1.65 * z.h
    ]
    if neg:
        s = "-" + s
    u, uq, up = suffix(remainder, H, t.b, mask)
    if not u and "." not in s and len(s) < 3:
        return
    scores = [v.prob for v in num if v.h > 0.36 * H]
    if min(scores) < 0.31 or np.mean(scores) < 0.68:
        return
    bounds = [
        min([t.x] + [v.x for v in neg]),
        min(v.y for v in num),
        max(v.r for v in num),
        max(v.b for v in num),
    ]
    return s, u, bounds, uq, float(np.mean(scores)), float(up)


def packed(mask):
    items = parts(mask)
    fields = []
    for t in sorted(items, key=lambda z: z.x):
        if not (
            t.symbol.isdigit()
            and t.prob > 0.43
            and t.h >= max(9, mask.shape[0] * 0.025)
        ):
            continue
        if any(x < t.cx < r and y < t.cy < b for _, _, (x, y, r, b), *_ in fields):
            continue
        q = from_start(t, items, mask)
        if q:
            fields.append(q)
    return fields


def intersect(a, b):
    aa = np.array(a)
    bb = np.array(b)
    sizea = aa[2:] - aa[:2]
    sizeb = bb[2:] - bb[:2]
    area = np.prod(
        np.maximum(0, np.minimum(aa[2:], bb[2:]) - np.maximum(aa[:2], bb[:2]))
    )
    return area / max(1.0e-10, min(np.prod(sizea), np.prod(sizeb)))


def consensus(raw):
    groups = []
    for t in raw:
        for group in groups:
            if intersect(t["bbox"], group[0]["bbox"]) > 0.63:
                group.append(t)
                break
        else:
            groups.append([t])
    for g in groups:
        votes = Counter()
        for v in g:
            votes[v["text"]] += (
                v["prob"] + 0.25 * bool(v["unit"]) + 0.14 * ("." in v["text"])
            )
        best = votes.most_common(1)[0][0]
        vals = [v for v in g if v["text"] == best]
        a = dict(max(vals, key=lambda v: v["prob"] + 0.3 * v["unit_score"]))
        us = Counter()
        for v in vals:
            if v["unit"]:
                us[v["unit"]] += v["unit_score"] + 0.18 * len(v["unit"])
        if us:
            u = us.most_common(1)[0][0]
            q = max((v for v in vals if v["unit"] == u), key=lambda v: v["unit_score"])
            a.update(unit=u, unit_bbox=q["unit_bbox"], unit_score=q["unit_score"])
        a["votes"] = len(vals)
        yield a


def window_rows(g, q):
    tile, back = rectify(g, q)
    h, w = g.shape

    def dest(bounds):
        if bounds is None:
            return
        a = cv2.perspectiveTransform(box(bounds)[None], back)[0]
        return np.clip(np.r_[a.min(0), a.max(0)] / [w, h, w, h], 0, 1).round(7).tolist()

    raw = []
    for m in masks(tile):
        for s, u, b, uq, p, up in packed(m):
            raw.append(
                dict(
                    text=s,
                    unit=u,
                    bbox=dest(b),
                    unit_bbox=dest(uq),
                    prob=p,
                    unit_score=up,
                )
            )
    return list(consensus(raw))


def optical_rows(g):
    found = []
    for q in display_quads(g):
        fields = window_rows(g, q)
        for a in fields:
            a["group_size"] = sum(bool(b["unit"]) for b in fields)
        found.extend(fields)
    return list(consensus([z for v in found for z in [v] * min(3, v["votes"])]))
