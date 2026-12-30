"""Read a missing annunciator on the same LCD without changing a numeric result.

The original row may have clipped both the selector and the unit. Consider
two different *wider* proposals; do not move a unit across screens. Keep
sign conflicts as optical observations for review, never as measurements.
"""

import numpy as np
from . import register_context as reg, display_symbols as glyph, field_review
from .measurement_units import live_reading

VALID = frozenset(("A", "mA", "µA", "V", "mV", "µV", "°C", "°F", "Hz", "kHz", "Ω", "kΩ", "MΩ"))


def valid(item):
    if not (
        item.get("kind") == "digital"
        and item.get("read_path") == "control_window"
        and not item.get("unit")
        and live_reading(item)
        and reg.permitted(item)
    ):
        return False
    if any(
        item.get(key)
        for key in (
            "unit_conflict",
            "wiring_conflict",
            "observed_unit",
            "unit_source",
            "unit_bbox",
            "ambiguous_target",
            "selector_setting",
            "active_range",
            "requested_quantity",
            "station_id",
        )
    ):
        return False
    checks = item.get("sequence_checks") or {}
    return bool(
        item.get("display_corners")
        and item.get("text")
        and sum(c.isdigit() for c in item["text"]) >= 3
        and not item.get("channels")
        and checks.get("light", 0) < max(4, checks.get("ink", 0) + checks.get("segments", 0))
    )


def boxes(image, item, others, panes):
    wh = np.tile(image.shape[1::-1], 2)
    box = item["bbox"]
    x, y, r, t = box
    height = (t - y) * image.shape[0]
    if height < 15 or not 1.03 * height < (r - x) * image.shape[1] < 5.4 * height:
        return
    screens = [g for g in panes if reg.within(box, g["rect"]) and g["panescore"] >= 0.47]
    if len(screens) > 1:
        return
    # Do not seek a symbol outside an independently detected pane.
    pane = screens[0]["rect"] if screens else [0.0, 0.0, 1.0, 1.0]
    for sx, sy in ((1.29, 1.56), (1.60, 2.14)):
        ex = 0.5 * (sx - 1) * (r - x)
        ey = 0.5 * (sy - 1) * (t - y)
        b = np.maximum([x - ex, y - ey], 0.0)
        e = np.minimum([r + ex, t + ey], 1.0)
        outer = np.r_[b, e]
        if not reg.within(box, outer):
            continue
        if any(reg.coverage(a, outer) > 0.10 for a in others):
            continue
        # Preserve image context for the detector, but the caption itself must
        # fit inside the independently observed screen as well as this crop.
        yield outer, [(outer * wh, 0.78, True)] + glyph.scenes(image, item), pane


def symbol(item, z, outer, others):
    """No replacement text. A signed disagreement can only support a review."""
    word = item["text"]
    if not z or z["count"] < 9 or z["dominance"] < 0.52 or not reg.within(z["box"], outer):
        return
    if z["text"] != word and not (
        item.get("optical_only")
        and item.get("review_required")
        and word.startswith("-")
        and z["text"] == word[1:]
    ):
        return
    if not glyph.same_row(z["box"], item["bbox"]):
        return
    u = glyph.unit_evidence(z, item)
    if not u or u["recognized_unit"] not in VALID or not reg.within(u["box"], outer):
        return
    if (
        u["matches"] < 6
        or u["matches"] < 0.84 * u["n"]
        or u["verify"] < 0.91
        or u["prob"] < 0.87
        or u["peak"] < 0.32
        or u["rank"] < 3.3
        or abs(u["dy"]) > 0.91
        or not -0.93 < u["edge"] < 1.18
    ):
        return
    if z["dominance"] < 0.68 and (u["matches"] < 10 or u["verify"] < 0.96 or u["prob"] < 0.92):
        return
    if any(
        p["recognized_unit"] != u["recognized_unit"]
        and (p["matches"] >= 2 or p["prob"] > 0.56 and p["n"] >= 3)
        for p in z["units"]
    ):
        return
    if any(reg.coverage(u["box"], p) > 0.05 for p in others):
        return
    return u


def attach(reader, image, rows, panes):
    if reader._over_budget():
        return
    nets = None
    for idx, item in enumerate(rows):
        if not valid(item):
            continue
        others = [
            r.get("screen_bbox") or r.get("bbox")
            for i, r in enumerate(rows)
            if i != idx and (r.get("screen_bbox") or r.get("bbox"))
        ]
        observed = []
        for outer, targets, pane in boxes(image, item, others, panes):
            if reader._over_budget():
                return
            if observed and np.max(np.abs(outer - observed[0][0]) * np.tile(image.shape[1::-1], 2)) < 2:
                break
            if nets is None:
                nets = reg.networks(reader)
            if not nets:
                return
            views = glyph.read_views(nets[0], image, reader.device, targets, reader._over_budget)
            if reader._over_budget():
                return
            if not views:
                break
            glyph.verify(nets[1], image, views, reader.device, reader._over_budget)
            if reader._over_budget():
                return
            z = glyph.summarize(views)
            unit = symbol(item, z, outer, others)
            if not unit or not reg.within(unit["box"], pane):
                break
            observed.append((outer, unit, z["text"]))
        if len(observed) != 2:
            continue
        (_, u, word), (_, v, peer) = observed
        if u["recognized_unit"] != v["recognized_unit"] or word != peer:
            continue
        if min(reg.coverage(u["box"], v["box"]), reg.coverage(v["box"], u["box"])) < 0.64:
            continue
        meta = dict(
            matched_crops=min(u["matches"], v["matches"]),
            views=min(u["n"], v["n"]),
            prefix_quality=round(min(u["prob"], v["prob"]), 4),
            expanded_areas=[b.round(7).tolist() for b, s, k in observed],
            supporting_transcript=word,
        )
        rows[idx] = field_review.publish_unit(
            item, u["recognized_unit"], "same_row_annunciator", u["box"], meta
        )
