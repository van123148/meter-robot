"""Resolve a rotary selector mistaken for a pointer. Pixels and geometry only."""

import numpy as np
from . import stacked_readouts as lines, panel_roles, field_rows, scene_route
from .measurement_units import inspection_result
from .instrument_scene import valid_box, same
from .field_review import publish_unit


def safe_state(item):
    if not isinstance(item, dict):
        return False
    if item.get("selected_channel") is not None or item.get("selected_instrument") is not None:
        return False
    if any(
        item.get(k)
        for k in (
            "unit_multiplier",
            "frozen_value",
            "alarm",
            "wiring_conflict",
            "active_range",
            "display_state",
            "target_face",
            "active_terminal",
            "station_id",
            "unresolved_windows",
            "reacquire_recommended",
            "unit_conflict",
            "configured_range",
            "selector_evidence",
            "requested_quantity",
            "requested_quantities",
            "primary_instrument",
            "lead_evidence",
            "input_ports",
            "accepted",
            "acceptance_passed",
            "optical_only",
            "review_required",
            "ambiguous_target",
            "multirange_evidence",
            "scene_incomplete",
        )
    ):
        return False
    return item.get("status") in ("unreadable", "candidate")


def aligned(upper, knob):
    """Similar width, vertically aligned screen and switch. Neither encloses the other."""
    if not valid_box(upper) or not valid_box(knob):
        return False
    x, y, w, h = upper
    l, t, r, b = knob
    dy = b - t
    return (
        0.42 < (w - x) / (r - l) < 1.56
        and abs(0.5 * (l + r - x - w)) < 0.43 * (r - l)
        and 0.01 < (t - h) / dy < 1.5
        and 0.20 < (h - y) / dy < 1.06
    )


def candidates(layout):
    """Only accept a display observed by two independent proposal networks."""
    if not layout:
        return
    for d in layout.get("raw", []):
        rect = d["rect"]
        if (
            not valid_box(rect)
            or d["conf"] < 0.724
            or d["height"] < 18
            or not 1.08 < d["width"] / d["height"] < 4.88
        ):
            continue
        views = any(z["conf"] > 0.51 and same(z["rect"], rect) for z in layout.get("micro", []))
        pane = any(c == 1 and score > 0.49 and same(b, rect) for c, score, b in layout.get("panes", []))
        if pane or views:
            yield rect


def suspicious(p):
    family = p.get("classification") or {}
    if not safe_state(p) or p.get("kind") != "pointer" or not valid_box(family.get("bbox")):
        return False
    if family.get("frame_family") not in ("unknown", "digital", "other"):
        return False
    if p.get("status") == "unreadable":
        if p.get("reason") != "multiple_dials" or family.get("frame_family") != "digital":
            return False
        # No resolved dial is being replaced. All channels must be unresolved
        # proposals for a single face, with no station or wiring evidence.
        channels = p.get("channels") or []
        return (
            len(channels) >= 2
            and all(
                c.get("status") == "unreadable"
                and c.get("value") is None
                and c.get("reason") == "unverified_shaft_or_scale"
                and valid_box(c.get("bbox"))
                and c.get("unit") in ("Hz", "kHz", None)
                and not any(
                    c.get(l)
                    for l in (
                        "input_ports",
                        "wiring_conflict",
                        "review_required",
                        "station_id",
                        "active_range",
                        "display_state",
                    )
                )
                for c in channels
            )
            and all(scene_route.inside(c["bbox"], channels[0]["bbox"]) > 0.92 for c in channels)
        )
    if p.get("read_path") != "local_angular_bracket" or p.get("channels") or p.get("multiplier", 1) != 1:
        return False
    if p.get("polarity") is not None:
        return False
    if p.get("unit") not in ("A", "V", "mA", "mV", None):
        # Both alleged printed numerals must be visibly inside the same
        # electronic display. Its unit legend is checked separately below.
        xy = p.get("bracket_numerals_xy")
        if family.get("frame_family") != "digital" or np.shape(xy) != (2, 2):
            return False
        if any(pt[1] >= family["bbox"][1] for pt in xy):
            return False
    anchors = p.get("anchor_values") or []
    if len(anchors) != 2 or not np.all(np.isfinite(anchors)):
        return False
    if len(set(p.get("anchor_text") or [])) != 2:
        return False
    # Both nominal calibration labels lie outside the gauge detector or
    # the axis itself has left the switch box. Do not disturb a coherent dial.
    shaft = [p.get("pivot_xy_normalized"), p.get("tip_xy_normalized")]
    rect = family["bbox"]
    if np.shape(shaft) != (2, 2):
        return False
    in_box = lambda pt: rect[0] <= pt[0] <= rect[2] and rect[1] <= pt[1] <= rect[3]
    return (
        not all(map(in_box, shaft))
        and max(len(s.replace(".", "").strip("-")) for s in p["anchor_text"]) >= 3
    )


def screen_in_place_of_knob(reader, a, p, layout):
    """Use the actual LCD, not the range legend around a rotary index."""
    if not suspicious(p) or not layout or reader._over_budget():
        return p
    knob = p["classification"]["bbox"]
    options = [row for row in candidates(layout) if aligned(row, knob)]
    if not options or any(not same(options[0], box) for box in options):
        return p
    if any(
        d["conf"] > 0.81
        and d["height"] > 20
        and not same(d["rect"], options[0])
        and d["width"] > 0.70 * (options[0][2] - options[0][0]) * a.shape[1]
        for d in layout.get("raw", ())
    ):
        return p
    if p.get("unit") not in ("A", "V", "mA", "mV", None):
        l, t, r, b = options[0]
        xy = p.get("bracket_numerals_xy")
        if np.shape(xy) != (2, 2):
            return p
        if not all(
            l - 0.05 * (r - l) < x < r + 0.05 * (r - l) and t - (b - t) / 3 < y < b + (b - t) / 3
            for x, y in xy
        ):
            return p
    opt = field_rows.search(reader, a)
    if len(opt) != 1 or reader._over_budget():
        return p
    d = opt[0]
    if not lines.typed(d) or not same(d["bbox"], options[0]) or abs(d["bbox"][1] - options[0][1]) > 0.08:
        return p
    checks = d.get("sequence_checks") or {}
    if min(checks.get("agree", 0), checks.get("high", 0)) < 4 or checks.get("median", 0) < 0.91:
        return p
    if sum(c.isdigit() for c in d.get("text", "")) < 3:
        return p
    if not d.get("unit") and not d.get("unit_bbox"):
        q = lines.repeated_letter(reader, a, d, "below")
        if q:
            y, z = q
            d = publish_unit(d, y["token"], "adjacent_isolated_letter", y["bbox"], z)
    if d.get("unit") not in ("V", "mV", "µV", "mA", "A", "µA", "°C", "°F") or not valid_box(
        d.get("unit_bbox")
    ):
        return p
    if p.get("status") == "candidate" and not (d.get("unit_checks") or {}).get("models", 0) >= 2:
        return p
    if d.get("unit_bbox")[3] >= knob[1]:
        return p
    from . import input_ports
    from .measurement_units import UNIT_QUANTITY

    d = inspection_result(
        dict(
            d,
            quantity=UNIT_QUANTITY.get(d["unit"]),
            classification=dict(
                family="digital",
                source="verified_row_above_selector",
                previous_family="pointer",
                selector_box=knob,
                screen_observation=options[0],
            ),
        )
    )
    if not reader._over_budget():
        d = input_ports.attach(reader, a, d)
    if reader._over_budget():
        return p
    # Do not drop a warning returned by the lead audit.
    if "instruments" in p:
        return dict(d, instruments=[d], instrument_count=1)
    return d


def unit_position(reader, image, p, layout):
    """A small upper row and its suffix cannot label a larger lower row."""
    if not layout or not safe_state(p) or reader._over_budget():
        return p
    group = p.get("instruments") or [p]
    if len(group) != 1 or not lines.typed(group[0]):
        return p
    r = group[0]
    if r.get("unit") != "Hz" or r.get("unit_evidence") != "same_row_print":
        return p
    if not valid_box(r.get("unit_bbox")) or not valid_box(r.get("screen_bbox")):
        return p
    f = r["unit_bbox"]
    x, y, u, b = r["bbox"]
    # The small Hz marker should be immediately to the right of a
    # separately detected, smaller numeric row on the same physical screen.
    if f[3] >= y or not y - 0.95 * (b - y) < f[1] or len(r.get("text") or "") < 3:
        return p
    candidate = []
    for z in layout.get("raw", []) + layout.get("micro", []):
        if z["conf"] < 0.46 or not valid_box(z.get("rect")):
            continue
        l, t, v, h = z["rect"]
        if not (0.1 < (v - l) / (u - x) < 0.79 and 0.16 < (h - t) / (b - y) < 0.74):
            continue
        if not -0.24 * (v - l) < f[0] - v < 0.65 * (v - l) or abs((h + t - f[1] - f[3]) * 0.5) > 0.59 * (
            h - t
        ):
            continue
        if scene_route.inside(z["rect"], r["screen_bbox"]) < 0.86:
            continue
        if not (y - 0.16 * (b - y) > t and h < y + 0.11 * (b - y)):
            continue
        candidate.append(z)
    if not candidate:
        return p
    mark = lines.local_symbol(reader, image, r, "above")
    if not mark:
        mark = lines.local_symbol(reader, image, r, "above", monochrome=True)
    if not mark:
        mark = lines.local_symbol(reader, image, r, "above", monochrome="peak")
    if not mark or reader._over_budget():
        return p
    q, proof = mark
    if not (
        q.get("mean", 0) > 0.96
        and q["bbox"][1] > f[1]
        and q["bbox"][3] > f[3]
        and q["bbox"][0] < f[0]
        and q["bbox"][3] < y + 0.124 * (b - y)
        and scene_route.inside(q["bbox"], r["screen_bbox"]) > 0.96
    ):
        return p
    if any(scene_route.inside(q["bbox"], c["rect"]) > 0.27 for c in candidate):
        return p
    info = {**proof, "separate_annunciator": dict(unit=r["unit"], bbox=f, row=candidate[0]["rect"])}
    row = {
        k: v
        for k, v in r.items()
        if k
        not in (
            "instruments",
            "instrument_count",
            "unit",
            "unit_evidence",
            "unit_bbox",
            "unit_checks",
            "unit_confidence",
            "unit_source",
            "quantity",
            "measurements",
        )
    }
    result = publish_unit(row, q["token"], "isolated_primary_letter", q["bbox"], info)
    return panel_roles.result_pack(p, [result], [])
