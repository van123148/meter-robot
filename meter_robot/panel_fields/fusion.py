"""Combine raw pixel evidence with the pre-existing scene reader, keeping original fields."""

import copy
import re

import cv2
import numpy as np

from meter_robot.instrument_scene import location, prior_readings, valid_box
from meter_robot.measurement_units import live_reading
from meter_robot.scene_validation import protected

from .dots import decimal_evidence
from .optics import consensus, intersect, masks, optical_rows, packed
from .rectify import box
from .screen import EXTRA, SAFE, UNIT_QUANTITY, parse

thermal = {"°C", "°F", "%"}


def plain(a):
    return str(a.get("text") or "").strip("+-").replace(".", "")


def dimensions(a):
    x, y, r, b = location(a)
    return r - x, b - y


def same(a, b):
    if intersect(location(a), location(b)) < 0.43:
        return False
    x, y, r, d = location(a)
    l, t, u, v = location(b)
    return abs(y + d - t - v) < 0.85 * max(d - y, v - t)


def recalibrate(a, txt, how):
    a.update(text=txt, value=float(txt), decimal_method=how, **SAFE)
    if "normalized_text" in a:
        a["normalized_text"] = txt
    if "digit_string" in a:
        a["digit_string"] = txt.strip("+-").replace(".", "")


def set_unit(a, z):
    u = z["unit"]
    a.update(
        unit=u,
        unit_bbox=z.get("unit_bbox"),
        quantity=UNIT_QUANTITY.get(u, EXTRA.get(u)),
        unit_evidence="separate_optical_glyphs",
        **SAFE,
    )


def scan_band(g, a):
    """Re-segment an automatically located reading with its margins and possible suffix."""
    h, w = g.shape
    x, y, r, b = np.float64(location(a)) * [w, h, w, h]
    ht = b - y
    if ht < 10 or (r - x) > 13 * ht or ht > 0.42 * h:
        return []
    x0, y0, x1, y1 = (
        max(0, int(x - 0.65 * ht)),
        max(0, int(y - 0.13 * ht)),
        min(w, int(r + 3.5 * ht)),
        min(h, int(b + 0.13 * ht)),
    )
    chip = g[y0:y1, x0:x1]
    if min(chip.shape) < 10:
        return []
    sc = max(0.23, min(3.0, 110 / ht))
    tile = cv2.resize(chip, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)

    def rect(t):
        if t is not None:
            return (
                ((np.float64(t) / sc + [x0, y0, x0, y0]) / [w, h, w, h])
                .clip(0, 1)
                .tolist()
            )

    records = []
    for mask in masks(tile):
        for s, u, q, uq, p, up in packed(mask):
            record = dict(
                text=s,
                unit=u,
                bbox=rect(q),
                unit_bbox=rect(uq),
                prob=p,
                unit_score=up,
                group_size=0,
            )
            if same(a, record):
                records.append(record)
    return records


def revise(g, a, near):
    """An alternate cannot remove an output. Every correction carries prior evidence."""
    old = a.get("text") or ""
    if (
        not re.fullmatch(r"[+-]?\d{1,10}(?:\.\d{1,9})?", old)
        or a.get("kind") != "digital"
    ):
        return
    before = (a.get("text"), a.get("value"), a.get("unit"))
    local = scan_band(g, a)
    all_hyp = [v for v in near for i in range(min(v["votes"], 3))] + local
    z = max(
        consensus(all_hyp), key=lambda v: v["votes"] + 0.5 * v["prob"], default=None
    )
    digits = plain(a)
    if z and z["votes"] >= 2:
        s = z["text"]
        bare = plain(z)
        power_match = a.get("unit") and z.get("unit") and z["unit"].endswith(a["unit"])
        # A short, separately recognized glyph can be appended to the OCR
        # number. Only remove the duplicate when the entire prefix agrees.
        if (
            len(digits) >= 4
            and digits[:-1] == bare
            and z.get("unit")
            and z["unit_score"] > 0.58
            and z["prob"] > 0.76
            and (not a.get("unit") or power_match)
            and z.get("unit_bbox")
            and z["unit_bbox"][0] - z["bbox"][2] < 0.28 * dimensions(z)[0]
        ):
            recalibrate(
                a,
                ("-" if old.startswith("-") else "") + s.lstrip("+-"),
                "numeric_suffix_split",
            )
        if plain(a) == bare and z["prob"] > 0.73:
            if "." in s and ("." not in old or (z["votes"] >= 3 and z["prob"] > 0.88)):
                recalibrate(
                    a,
                    ("-" if old.startswith("-") else "") + s.lstrip("+-"),
                    "baseline_point",
                )
            u = a.get("unit")
            opt = z["unit"]
            if (
                opt
                and z["unit_score"] > 0.53
                and (not u or (opt != u and opt.endswith(u) and len(opt) > len(u)))
            ):
                set_unit(a, z)
    if "." not in str(a.get("text")):
        h, w = g.shape
        for q in [a, z] if z and plain(a) == plain(z) else [a]:
            e = decimal_evidence(g, box(location(q)) * [w, h], a["text"])
            if not e or e["confidence"] < 0.78 or e["count"] != len(plain(a)):
                continue
            chars = plain(a)
            pos = e["pos"]
            recalibrate(
                a,
                ("-" if old.startswith("-") else "") + chars[:pos] + "." + chars[pos:],
                "dot_in_gap",
            )
            break
    if before != (a.get("text"), a.get("value"), a.get("unit")):
        a["before_optical_check"] = dict(zip(("text", "value", "unit"), before))
        return True


def available(base):
    return not protected(base) and not any(
        base.get(k) for k in ("stale", "rejection_evidence", "non_live", "held")
    )


def live_area(z, markers, shape):
    h, w = shape
    x, y, r, b = np.array(z["bbox"]) * [w, h, w, h]
    for t in markers:
        if x - 4 * (b - y) < t.x < r + 0.5 * (b - y) and abs(
            t.y - (b + y) / 2
        ) < 0.62 * (b - y):
            return False
        if (
            t.text.upper() in ("HOLD", "DEMO", "HISTORY", "TEST")
            and x - 3 * (b - y) < t.x < r + 3 * (b - y)
            and 0 < y - t.y < 5 * (b - y)
        ):
            return False
    return True


def supplement(z):
    u = z.get("unit")
    return dict(
        text=z["text"],
        value=float(z["text"]),
        unit=u,
        kind="digital",
        status="candidate",
        read_path="screen_glyphs",
        quantity=UNIT_QUANTITY.get(u, EXTRA.get(u)),
        bbox=z["bbox"],
        unit_bbox=z.get("unit_bbox"),
        unit_evidence="separate_optical_glyphs" if u else None,
        view_count=z["votes"],
        **SAFE,
    )


def refine(native, small_shape, views, base):
    if not available(base):
        return base, []
    original = copy.deepcopy(base)
    existing = [dict(z) for z in prior_readings(original)]
    if live_reading(original) and not existing:
        return base, []
    if any(
        not valid_box(location(z)) or not live_reading(z) or not available(z)
        for z in existing
    ):
        return base, []
    g = cv2.cvtColor(native, cv2.COLOR_BGR2GRAY)
    _, flags = parse(views)
    proposals = optical_rows(g)
    additions = []
    changed = False
    for z in existing:
        old = dict(z)
        if revise(g, z, [r for r in proposals if same(r, z)]):
            changed = True
            if (
                live_reading(original)
                and original.get("text") == old.get("text")
                and original.get("value") == old.get("value")
                and same(original, z)
            ):
                original.update(
                    {
                        k: v
                        for k, v in z.items()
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
                            "before_optical_check",
                        )
                    }
                )
    for z in proposals:
        if not live_area(z, flags, small_shape):
            continue
        u = z["unit"]
        if not (
            z["votes"] >= 2
            and z["prob"] > 0.73
            and (
                u in thermal
                or (u and z["group_size"] >= 2)
                or (
                    u
                    and "." in z["text"]
                    and z["votes"] >= 3
                    and z["unit_score"] > 0.70
                )
            )
        ):
            continue
        if any(same(z, b) for b in existing + additions):
            continue
        additions.append(supplement(z))
    if not additions and not changed:
        return base, proposals
    fields = existing + additions
    if not existing and len(fields) == 1:
        return fields[0], proposals
    if live_reading(original):
        result = dict(original, **SAFE)
        if "instruments" not in original and len(fields) == 1:
            return result, proposals
    else:
        result = dict(
            kind="digital" if all(q["kind"] == "digital" for q in fields) else "mixed",
            status="multi_display",
            value=None,
            text=None,
            unit=None,
            read_path="screen_glyphs",
            reason="multiple_instruments",
            **SAFE,
        )
    result.update(instruments=fields, instrument_count=len(fields))
    return result, proposals
