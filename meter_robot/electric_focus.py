"""Recover a uniquely enclosed electric instrument if other proposals are partial or duplicate."""

import numpy as np

from .dial_search import overlap
from .measurement_units import UNIT_QUANTITY


def feature(p):
    ch = p.get("channels") or []
    if len(ch) < 2 or len(ch) > 5 or p.get("reason") != "multiple_dials" or p.get("status") != "unreadable":
        return
    if (
        p.get("selected_channel") is not None
        or p.get("kind") != "pointer"
        or p.get("value") is not None
        or any(
            p.get(k)
            for k in (
                "alarm",
                "state",
                "requested_quantity",
                "requested_quantities",
                "station_id",
                "value_bounds",
                "display_state",
                "ambiguous_target",
                "scale_selection_uncertain",
                "configured_range",
                "active_range",
                "ambiguous_scale",
                "unit_conflict",
                "acceptance_passed",
            )
        )
    ):
        return
    for row in ch:
        if (
            row.get("role") != "instrument"
            or row.get("status") != "unreadable"
            or row.get("value") is not None
        ):
            return
        if row.get("reason") != "unverified_shaft_or_scale" or len(row.get("bbox") or []) != 4:
            return
        b = row["bbox"]
        if not np.all(np.isfinite(b)) or min(b) < 0 or max(b) > 1 or b[2] <= b[0] or b[3] <= b[1]:
            return
    electric = [e for e in ch if UNIT_QUANTITY.get(e.get("unit")) in ("current", "voltage")]
    if not electric:
        known = [r for r in ch if r.get("unit")]
        if (
            len(ch) != 2
            or len(known) != 1
            or p.get("observed_unit") != known[0]["unit"]
            or UNIT_QUANTITY.get(known[0]["unit"]) != "pressure"
        ):
            return
        boxes = [r["bbox"] for r in ch]
        shared, ratio = overlap(*boxes)
        if shared < 0.52 or ratio < 0.65:
            return
        bounds = np.asarray(boxes)
        union = np.r_[bounds[:, :2].min(0), bounds[:, 2:].max(0)].tolist()
        return dict(bbox=union, unit=known[0]["unit"], pressure_pair=boxes)

    def area(e):
        a, b, c, d = e["bbox"]
        return (c - a) * (d - b)

    selected = min(electric, key=area)
    b = selected["bbox"]
    if area(selected) < 0.024:
        return
    for e in ch:
        if e is selected:
            continue
        f = e["bbox"]
        containment, size = overlap(f, b)
        if e.get("unit"):
            if not (
                e["unit"] == selected["unit"]
                and containment > 0.89
                and (size > 0.65 or area(e) > area(selected) * 3.0)
            ):
                return
        elif containment > 0.53 or (min(f[:2]) > 0.005 and max(f[2:]) < 0.995):
            return
    return selected


def contains_hypothesis(record, box):
    def valid(pt):
        a, b, c, d = box
        return a - 0.012 < pt[0] < c + 0.012 and b - 0.012 < pt[1] < d + 0.012

    if not valid(record["tip_xy_normalized"]):
        return False
    ev = record.get("graduation_evidence") or {}
    return valid(ev["visible_shaft_start"]) and all(valid(e["tick"]) for e in ev["anchors"])
