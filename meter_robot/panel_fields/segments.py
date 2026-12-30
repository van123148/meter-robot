"""Scale-space seven-segment reading from native image pixels; no label or catalog input."""

import copy
from collections import Counter

import cv2
import numpy as np

from .fusion import (
    SAFE,
    available,
    intersect,
    live_reading,
    location,
    plain,
    prior_readings,
    recalibrate,
    same,
    set_unit,
    supplement,
    valid_box,
)
from .rectify import box, display_quads, rectify
from .seven import infer


class Glyph:
    def __init__(self, c, p, q, b):
        self.c = c
        self.p = p
        self.q = q
        self.b = b
        self.l, self.t, self.r, self.d = b
        self.h = self.d - self.t
        self.w = self.r - self.l
        self.x = (self.l + self.r) / 2
        self.y = (self.d + self.t) / 2
        self.score = (self.p * self.q) ** 0.5


def decimal_link(a, b, tokens):
    # A detached reduced fraction must follow a visible low dot and continue on the same baseline.
    if not (
        0.26 * a.h < b.h < 0.9 * a.h
        and 0.12 * a.h < b.x - a.x < 1.2 * a.h
        and -0.08 * a.h < b.l - a.r < 0.65 * a.h
    ):
        return False
    if abs(a.d - b.d) > 0.2 * a.h:
        return False
    return any(
        t.c == "."
        and a.r - 0.15 * a.h < t.x < b.l + 0.10 * a.h
        and a.x < t.x < b.x
        and -0.25 * a.h < t.y - a.d < 0.09 * a.h
        and t.h < 0.31 * a.h
        for t in tokens
    )


def join(a, b):
    d = max(a.h, b.h)
    if b.x - a.x < 0.21 * d or b.l - a.r < -0.22 * d:
        return False
    if b.l - a.r > (0.97 if b.c == "1" else 0.51) * d:
        return False
    if abs(a.y - b.y) < 0.21 * d and min(a.h, b.h) > 0.7 * d:
        return True
    return (
        0.48 * a.h < b.h < 0.9 * a.h and min(abs(a.d - b.d), abs(a.t - b.t)) < 0.18 * d
    )


def union(g):
    return np.array(
        [
            min(a.l for a in g),
            min(a.t for a in g),
            max(a.r for a in g),
            max(a.d for a in g),
        ]
    )


def lines(tokens):
    marks = [a for a in tokens if not a.c.isdigit()]
    nums = []
    for a in sorted(tokens, key=lambda a: -a.score):
        if not a.c.isdigit() or a.h < 14 or a.w > 0.96 * a.h or a.q < 0.58:
            continue
        if any(
            abs(a.x - b.x) < 0.23 * max(a.h, b.h)
            and abs(a.y - b.y) < 0.37 * max(a.h, b.h)
            for b in nums
        ):
            continue
        nums.append(a)
    groups = []
    for a in sorted(nums, key=lambda a: a.x):
        g = min(
            (g for g in groups if join(g[-1], a) or decimal_link(g[-1], a, marks)),
            key=lambda g: abs(g[-1].y - a.y) + 0.36 * (a.x - g[-1].x),
            default=None,
        )
        if g is None:
            groups.append([a])
        else:
            g.append(a)
    for g in groups:
        if len(g) > 10:
            continue
        start, end = g[0], g[-1]
        h = max(a.h for a in g)
        points = []
        for i, (a, b) in enumerate(zip(g, g[1:]), 1):
            for t in marks:
                if (
                    t.c == "."
                    and a.r - 0.17 * h < t.x < b.l + 0.08 * h
                    and a.x < t.x < b.x
                    and -0.27 * h < t.y - a.d < 0.12 * h
                    and t.h < 0.31 * h
                ):
                    points.append((t.score, i))
        pos = max(points, default=(0.0, None))[1]
        neg = max(
            (
                t
                for t in marks
                if t.c == "-"
                and -0.08 * h < start.l - t.r < (0.84 if start.c == "1" else 0.38) * h
                and abs(start.y - t.y) < 0.23 * h
            ),
            key=lambda t: t.score,
            default=None,
        )
        letters = []
        for t in marks:
            if t.c not in "CF%VAW" or t.q < 0.60 or t.h > 1.04 * h:
                continue
            gap = t.l - end.r
            over = (
                pos is not None
                and end.h < 0.82 * h
                and abs(t.x - end.x) < 0.41 * h
                and t.d < end.t + 0.13 * h
                and min(a.t for a in g) - 0.19 * h < t.y < end.t
                and t.c in "CF%"
            )
            if over:
                letters.append((t.score, t))
                continue
            if (
                not -0.2 * h < gap < 0.88 * h
                or not min(a.t for a in g) - 0.22 * h
                < t.y
                < max(a.d for a in g) + 0.26 * h
            ):
                continue
            if t.x < end.x + 0.13 * h:
                continue
            if t.c in "VAW" and gap > 0.34 * h:
                continue
            letters.append((t.score - 0.23 * abs(gap) / h, t))
        letter = max(letters, key=lambda a: a[0], default=(None, None))[1]
        if len(g) == 1 and letter is None:
            continue
        text = ("-" if neg else "") + "".join(
            ("." if i == pos else "") + a.c for i, a in enumerate(g)
        )
        unit = None
        if letter:
            unit = ("°" if letter.c in "CF" else "") + letter.c
        yield dict(
            text=text,
            unit=unit,
            bbox=union(g + ([neg] if neg else [])),
            unit_bbox=letter.b if letter else None,
            unit_score=letter.score if letter else 0.0,
            prob=sum(a.score for a in g) / len(g),
            digits=len(g),
            min_prob=min(a.score for a in g),
        )


def view(gray, mat, shape, width):
    H, W = shape
    scale = width / max(gray.shape)
    tile = cv2.resize(
        gray,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )
    tokens = [Glyph(*v) for v in infer(tile)]

    def cvt(coords):
        if coords is None:
            return None
        q = cv2.perspectiveTransform(box(coords / scale)[None], mat)[0]
        return (np.r_[q.min(0), q.max(0)] / [W, H, W, H]).clip(0, 1).tolist()

    for g in lines(tokens):
        g.update(bbox=cvt(g["bbox"]), unit_bbox=cvt(g["unit_bbox"]))
        if valid_box(g["bbox"]):
            yield g


def perspectives(g):
    yield g, np.eye(3), (192, 260, 360, 510, 730)
    for q in display_quads(g)[:5]:
        patch, mat = rectify(g, q)
        yield patch, mat, (156, 223, 310, 440)


def collect(g):
    obs = []
    for k, (chip, m, sizes) in enumerate(perspectives(g)):
        for width in sizes:
            for a in view(chip, m, g.shape, width):
                a.update(projection=k, width=width)
                obs.append(a)
    return obs


def vote(obs):
    bins = []

    def confidence(a):
        return a["prob"] * 0.72 + a["min_prob"] * 0.28

    for a in sorted(obs, key=lambda a: -(a["digits"] ** 0.6 * confidence(a))):
        x, y, r, b = a["bbox"]
        if b - y < 0.014:
            continue
        k = next(
            (
                k
                for k in bins
                if same(k[0], a) and intersect(k[0]["bbox"], a["bbox"]) > 0.52
            ),
            None,
        )
        if k is None:
            bins.append([a])
        else:
            k.append(a)
    for group in bins:

        def weight(a):
            return max(0.05, confidence(a) - 0.42) * (
                1
                + 0.15 * a["digits"]
                + 0.27 * ("." in a["text"])
                + 0.15 * bool(a["unit"])
            )

        v = Counter()
        for a in group:
            v[a["text"]] += weight(a)
        text, score = v.most_common(1)[0]
        matching = [a for a in group if a["text"] == text]
        lead = dict(max(matching, key=confidence))
        # Estimate units independently at the right edge of the selected field.
        x, y, r, b = lead["bbox"]
        choices = [
            a
            for a in group
            if a["unit"]
            and abs(a["bbox"][2] - r) < 0.19 * (r - x)
            and a["unit_score"] > 0.69
        ]
        u = Counter()
        for a in choices:
            u[a["unit"]] += a["unit_score"] ** 2
        best = u.most_common(1)[0][0] if u else None
        options = [a for a in choices if a["unit"] == best]
        unit = max(options, key=lambda a: a["unit_score"], default=None)
        if unit and (len(options) >= 2 or unit["unit_score"] > 0.88):
            lead.update(
                unit=best, unit_score=unit["unit_score"], unit_bbox=unit["unit_bbox"]
            )
        else:
            lead.update(unit=None, unit_score=0.0, unit_bbox=None)
        lead.update(
            votes=len(matching),
            unit_votes=len(options),
            strength=score / max(0.01, sum(v.values())),
        )
        yield lead


def plausible(z):
    if z["digits"] < 2 or set(plain(z)) == {"1"}:
        return False
    strong = z["prob"] > 0.82 and z["min_prob"] > 0.68
    return strong and (
        z["votes"] >= 2
        and z["strength"] > 0.32
        or (z["unit"] and z["votes"] == 1 and z["strength"] > 0.77 and z["prob"] > 0.92)
    )


def basic(candidates):
    good = [z for z in candidates if plausible(z)]

    def height(z):
        return z["bbox"][3] - z["bbox"][1]

    for a in good:
        near = [
            q
            for q in good
            if abs((q["bbox"][0] + q["bbox"][2]) - (a["bbox"][0] + a["bbox"][2]))
            < 1.4 * (a["bbox"][2] - a["bbox"][0])
            and abs(q["bbox"][1] - a["bbox"][1]) < 3.6 * max(height(a), height(q))
        ]
        if height(a) < 0.47 * max(map(height, near)):
            continue
        if (
            a["unit"]
            or (len(near) >= 2 and a["votes"] >= 2 and any(q["unit"] for q in near))
            or (
                a["votes"] >= 3
                and a["digits"] >= 3
                and "." in a["text"]
                and a["strength"] > 0.6
            )
        ):
            yield a


def aligned(a, b):
    if a is b:
        return False
    x, y, r, v = a["bbox"]
    l, t, u, h = b["bbox"]
    height = max(v - y, h - t)
    width = max(r - x, u - l)
    return (
        0.56 * height < min(v - y, h - t)
        and 0.81 * height < abs(v + y - h - t) / 2 < 3.1 * height
        and min(abs(r - u), abs(x - l), abs(r + x - u - l) * 0.5) < 0.22 * width
        and min(r - x, u - l) > 0.38 * width
    )


def corroborated(z, others):
    # Repeated numeric rows give independent layout evidence even when one field lacks a unit.
    # Never copy a nearby unit. Require a visible measurement marker somewhere in that stack.
    return any(
        aligned(z, q)
        and (q.get("unit") or "." in q["text"] or "." in z["text"])
        and q["votes"] >= 2
        and q["digits"] >= 2
        for q in others
    )


def select(candidates, optical):
    known = list(basic(candidates))
    yield from known
    good = [z for z in candidates if plausible(z)]
    for z in good:
        if z in known:
            continue
        if z["votes"] >= 3 and z["strength"] > 0.56 and corroborated(z, good):
            yield z
    # Independent component-classifier observations, cross-checked on raw segment geometry.
    rows = [
        dict(z, digits=len(plain(z)))
        for z in optical
        if z["votes"] >= 2 and z["prob"] > 0.78 and len(plain(z)) >= 2
    ]
    for z in rows:
        if not corroborated(z, rows):
            continue
        if any(
            same(z, a) and plain(a) == plain(z) and a["votes"] >= 2 for a in candidates
        ):
            yield z


def upgrade(img, p, optical=()):
    if not available(p):
        return p, []
    base = copy.deepcopy(p)
    existing = [dict(a) for a in prior_readings(base)]
    if live_reading(base) and not existing:
        return p, []
    if any(
        not valid_box(location(z)) or not live_reading(z) or not available(z)
        for z in existing
    ):
        return p, []
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    proposals = list(vote(collect(g)))
    added = []
    changed = False
    for z in select(proposals, optical):
        overlaps = [b for b in existing if same(b, z)]
        if not overlaps:
            if any(same(b, z) for b in added):
                continue
            a = supplement(z)
            a["read_path"] = "segment_centers"
            added.append(a)
            continue
        if len(overlaps) != 1:
            continue
        a = overlaps[0]
        if a.get("kind") != "digital" or z["votes"] < 2 or plain(a) != plain(z):
            continue
        before = {k: a.get(k) for k in ("value", "text", "unit")}
        if (
            "." in z["text"]
            and "." not in a["text"]
            and z["strength"] > 0.54
            and z["votes"] >= 3
        ):
            recalibrate(
                a,
                ("-" if a["text"].startswith("-") else "") + z["text"].lstrip("-"),
                "segment_point",
            )
        if not a.get("unit") and z["unit"] and z["unit_votes"] >= 2:
            set_unit(a, z)
        if any(a.get(k) != val for k, val in before.items()):
            a["before_segment_check"] = before
            changed = True
            if (
                live_reading(base)
                and base.get("text") == before["text"]
                and same(base, a)
            ):
                base.update(
                    {
                        k: v
                        for k, v in a.items()
                        if k
                        in (
                            "text",
                            "value",
                            "quantity",
                            "unit",
                            "unit_bbox",
                            "unit_evidence",
                            "normalized_text",
                            "decimal_method",
                            "digit_string",
                            "before_segment_check",
                        )
                    }
                )
    if not changed and not added:
        return p, proposals
    fields = existing + added
    if not existing and len(fields) == 1:
        return fields[0], proposals
    if live_reading(base):
        result = dict(base, **SAFE)
        if "instruments" not in base and len(fields) == 1:
            return result, proposals
    else:
        result = dict(
            kind="digital" if all(q["kind"] == "digital" for q in fields) else "mixed",
            status="multi_display",
            value=None,
            text=None,
            unit=None,
            read_path="segment_centers",
            reason="multiple_instruments",
            **SAFE,
        )
    result.update(instruments=fields, instrument_count=len(fields))
    return result, proposals
