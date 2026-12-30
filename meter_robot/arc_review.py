"""Merge the independently detected hands and numbered marks with a full-frame reading.

All decisions below operate in image coordinates. A collar, a selector, and an
electrical connection can change the multiplier of the printed scale. Never
erase such evidence when an optical interpretation differs from a live result.
"""

import numpy as np
from . import numbered_arc as arc
from .measurement_units import UNIT_QUANTITY, live_reading, needs_review


def eligible(p):
    if p.get("status") not in ("candidate", "unreadable", "multi_display"):
        return False
    if any(p.get(k) is not None for k in ("selected_channel", "selected_instrument")):
        return False
    if any(
        p.get(k)
        for k in (
            "requested_quantity",
            "requested_quantities",
            "alarm",
            "acceptance_passed",
            "scene_incomplete",
            "unresolved_windows",
            "reacquire_recommended",
            "display_state",
            "ambiguous_target",
            "unit_conflict",
            "wiring_conflict",
            "input_ports",
            "selector_evidence",
            "multirange_evidence",
            "frozen_value",
            "active_terminal",
            "terminal_range",
            "terminal_scale_factor",
            "configured_range",
            "station_id",
            "lead_evidence",
            "unit_inferred",
            "range_override",
            "target_roi",
            "scale_selection_uncertain",
        )
    ):
        return False
    if needs_review(p) and not (
        p.get("kind") == "pointer" and p.get("estimated_polarity_only") and p.get("optical_only")
    ):
        return False
    for v in p.get("channels") or []:
        if (
            p["status"] != "unreadable"
            or v.get("role") != "instrument"
            or v.get("value") is not None
            or not eligible(v)
        ):
            return False
    return True


def npt(x, wh):
    return np.clip(np.asarray(x) / wh, 0.0, 1.0).round(7).tolist()


def rectangle(c, r, wh):
    return npt(c - r, wh) + npt(c + r, wh)


def footprint(q, wh):
    s = q["s"]
    r = s["radius"]
    g = q["g"]
    c = s["pivot"]
    if s["face"]:
        extents = np.array([abs(z["position"] - c) for z in q["b"]["bounds"]])
        return rectangle(c, np.clip(extents.max(0) + 0.28 * r, 0.97 * r, 1.59 * r), wh)
    return list(map(float, g["box"]))


def correspondence(v, q, wh):
    from .instrument_scene import location, valid_box, marker

    if v.get("kind") not in (None, "pointer"):
        return 0.0
    old = location(v)
    p = v.get("pivot_xy_normalized")
    tip = v.get("tip_xy_normalized")
    s = q["s"]
    r = s["radius"]
    c = s["pivot"]
    m = s["line"]["mid"]
    box = footprint(q, wh)
    if p and len(p) == 2 and np.isfinite(p).all():
        radius = arc.dist(np.array(p) * wh, c) / r
        if radius < 0.455:
            return 2.45 - radius
        if tip and len(tip) == 2 and arc.dist(np.array(tip) * wh, s["tip"]) < 0.31 * r and radius < 1.09:
            return 1.69
        if radius > 1.36 and not marker(box, p, 0.01):
            return 0.0
    if not valid_box(old):
        return 0.0
    a, b = np.array(old), np.array(box)
    areas = [np.prod(x[2:] - x[:2]) for x in (a, b)]
    overlap = np.prod(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))) / min(areas)
    offset = max(abs((a[2:] + a[:2] - b[2:] - b[:2]) * 0.5) / np.maximum(a[2:] - a[:2], b[2:] - b[:2]))
    if (
        overlap < 0.49
        or offset > 0.45
        or min(areas) < 0.098 * max(areas)
        or not marker(old, npt(m, wh), 0.055)
    ):
        return 0.0
    return float(overlap + 0.45 - offset)


def strong_enough(q, new):
    s = q["s"]
    b = q["b"]
    u = q["unit"]
    if q["disagree"] or q["units_conflict"]:
        return False
    if s.get("broken"):
        return bool(
            new
            and u
            and s["tight"]
            and b["contact"]
            and not b["inferred"]
            and len(b["bounds"]) >= 3
            and q["weight"] >= 9
        )
    if s.get("dim"):
        return bool(
            new
            and s["tight"]
            and not b["contact"]
            and not b["nonuniform"]
            and len(b["bounds"]) >= 4
            and q["weight"] >= 9
            and s["aligned"] > 0.76
            and min(v["grade"] for v in b["local"]) >= 2
        )
    if not (s["verified"] or s["short"] or s["tight"] and q["weight"] >= 13 and s["aligned"] > 0.58):
        return False
    if b["inferred"] and not (s["face"] and s["verified"] and q["weight"] >= 10):
        return False
    if not new:
        return True
    if s["face"] and s["strength"] < 0.27:
        return False
    if not s["face"] and (s["strength"] < 0.23 or not s["agree"]):
        return False
    if not u and not (q["weight"] >= 9 and q["quality"] > 1.3):
        # Sideways round dials: a continuous line crossing three regularly
        # spaced printed values is evidence only for an optical number.
        ticks = b["bounds"]
        regular = bool(
            s["face"]
            and s["verified"]
            and not b["contact"]
            and q["g"]["proposal_score"] > 0.66
            and len(b["local"]) == 2
            and min(z["grade"] for z in b["local"]) >= 2
            and len([z for z in ticks if z["grade"] >= 2]) >= 3
            and q["weight"] >= 6
        )
        if not regular:
            return False
    if not b["contact"] and not s["verified"] and not (s["tight"] and u and q["weight"] >= 13):
        return False
    return True


def optical_label(q, old):
    u = q["unit"]
    if u:
        return u["unit"], float(u["scale"])
    if old and old.get("unit") in UNIT_QUANTITY and old.get("multiplier", 1) == 1:
        if (
            q["s"]["face"]
            and UNIT_QUANTITY[old["unit"]] == "pressure"
            or not q["s"]["face"]
            and UNIT_QUANTITY[old["unit"]] in ("current", "voltage")
            or q["b"]["mode"] in ("printed_centre_zero", "aligned_printed_end")
        ):
            return old["unit"], 1.0
    return None, 1.0


def evidence(q, wh):
    s = q["s"]
    b = q["b"]
    u = q["unit"]
    g = q["g"]
    marks = [
        dict(
            value=float(z["value"]),
            grade=z["grade"],
            xy=npt(z["position"], wh),
            label_xy=npt(z["src"]["xy"], wh),
            angle=round(float(z["x"]), 3),
        )
        for z in b["bounds"]
    ]
    result = dict(
        method=b["mode"],
        line_color=s["ink"],
        line_support=round(s["aligned"], 4),
        verified=bool(s["verified"]),
        two_heads=bool(s["agree"]),
        shape="round" if s["face"] else "sector",
        projected_crossing=npt(s["tip"], wh),
        visible_shaft=npt(s["line"]["mid"], wh),
        pivot=npt(s["pivot"], wh),
        marks=marks,
        local_values=[z["value"] for z in b.get("local", [])],
        local_fraction=b.get("fraction"),
        nonuniform=bool(b["nonuniform"]),
        hidden_endpoint=bool(b["inferred"]),
        agreeing_views=q["repeat"] + 1,
        origin=g["proposed"],
    )
    if u:
        result.update(
            label=dict(
                text=u["unit"],
                multiplier=u["scale"],
                centroid=npt(u["centroid"], wh),
                votes=u["support"],
                crop_votes=u["optical"],
                confirmed_by_locator=u["at_unit"],
            )
        )
    return result


def action(q, old, wh):
    s = q["s"]
    b = q["b"]
    u = q["unit"]
    if not strong_enough(q, old is None):
        return
    if not old:
        return "read"
    if not eligible(old) or old.get("kind") != "pointer" or old.get("multiplier", 1) not in (1, None):
        return
    if needs_review(old) and b["mode"] != "printed_centre_zero":
        return
    original = old.get("unit")
    label, power = optical_label(q, old)
    val = b["value"] * power
    span = b["span"] * power
    delta = abs(val - old["value"]) / span
    # Never reassign a prefix when the scale engraving and the terminal label
    # may refer to two distinct electrical ranges.
    conflict = original and label and original != label
    if conflict and (
        not s["face"]
        or UNIT_QUANTITY[label] != "pressure"
        or not s["verified"]
        or q["weight"] < 13
        or not s["agree"]
    ):
        return
    if (
        u
        and power != 1
        and not (
            s["verified"]
            and s["tight"]
            and s["face"]
            and q["weight"] >= 12
            and (u["at_unit"] or u["strong"] >= 5)
        )
    ):
        return
    if (
        not b["contact"]
        and delta > 0.011
        and not s["face"]
        and s["ink"] in ("red", "blue")
        and u
        and s["verified"]
        and s["tight"]
        and s["aligned"] > 0.79
        and q["weight"] >= 18
        and len(b["bounds"]) >= 5
        and not b["nonuniform"]
        and b["bounds"][0] is b["local"][0]
        and b["local"][0]["value"] == 0
        and b["fraction"] > 0.19
        and b["fraction"] < 0.81
        and s["line"]["angular_change"] < 1.95
        and s["relative_offset"] < 0.006
        and abs(val - old["value"]) < 0.19 * abs(b["local"][1]["value"]) * power
    ):
        return "read"
    if delta < 0.027 and power == 1:
        if not original and u and u["strong"] >= 3 and s["verified"] and s["tight"] and not b["inferred"]:
            return "label"
        return
    if not s["verified"] and not (s["short"] and b["contact"] and u and s["tight"]):
        return
    if not s["tight"] and b["mode"] != "physical_stop_progression":
        return
    if not (q["weight"] >= 10 or b["mode"] == "printed_centre_zero"):
        return
    if b["contact"]:
        if (
            b["value"] == 0
            and s["agree"]
            and not u
            and label
            and not s["face"]
            and not b["inferred"]
            and q["weight"] >= 14
            and b["minimum"]
            and len(b["bounds"]) >= 4
            and b["bounds"][0]["grade"] >= 3
            and s["edges"][0] is not None
            and abs(s["edges"][0]) < 1.4
            and s["strength"] > 0.41
            and delta > 0.22
        ):
            return "read"
        if b["value"] == 0 and s["agree"] and (u or (b["mode"] == "printed_centre_zero" and original)):
            return "read"
        if (
            b["inferred"]
            and s["face"]
            and original
            and label == original
            and b["mode"]
            in ("occluded_end_consistency", "physical_stop_progression", "aligned_printed_end")
        ):
            return "read"
        if delta > 0.125 and u and q["weight"] >= 13 and not b["inferred"]:
            return "read"
    elif u and q["weight"] >= 13 and s["agree"]:
        if s["face"] and (power != 1 or delta > 0.16) and not b["inferred"]:
            return "read"
        if not s["face"] and not conflict and len(b["bounds"]) >= 4:
            # Correct a misplaced hand, a compressed interval, or an
            # incompatible value. Keep minor-tick readings for small shifts.
            if delta > 0.088 or (
                b["nonuniform"]
                and delta > 0.043
                and min(z["grade"] for z in b["local"]) >= 3
                and q["weight"] >= 18
            ):
                return "read"


def present(q, old, wh, how):
    b = q["b"]
    s = q["s"]
    u = q["unit"]
    unit, power = optical_label(q, old)
    qty = UNIT_QUANTITY.get(unit)
    kind = {"pressure": "pressure_gauge", "voltage": "voltmeter", "current": "ammeter"}.get(
        qty, "pointer_unspecified"
    )
    proof = evidence(q, wh)
    if old:
        proof.update(
            previous_path=old.get("read_path"),
            previous_value=old.get("value"),
            previous_unit=old.get("unit"),
        )
    if how == "label":
        result = dict(old)
    else:
        ticks = [float(z["value"]) for z in b["bounds"]]
        lo = min(ticks + [b["value"]])
        hi = max(ticks + [b["value"]])
        result = dict(
            kind="pointer",
            status="candidate",
            value=float(b["value"] * power),
            printed_value=float(b["value"]),
            multiplier=power,
            read_path="shaft_and_numbered_ticks",
            geometry_method=b["mode"],
            bbox=footprint(q, wh),
            pivot_xy_normalized=npt(s["pivot"], wh),
            tip_xy_normalized=npt(s["tip"], wh),
            anchor_values=ticks,
            observed_scale_interval=[lo, hi],
        )
        if old and (old.get("classification") or {}).get("family") == "pointer":
            result["classification"] = old["classification"]
    result.update(
        unit=unit,
        quantity=qty,
        instrument_type=kind,
        instrument_type_source="printed_unit" if unit else "visible_shaft",
        reading_basis="with_unit" if unit else "number_only",
        arc_evidence=proof,
        estimate_only=True,
        alarm=None,
        confidence=None,
        confidence_calibrated=False,
        experimental=True,
        acceptance_passed=False,
    )
    if u:
        result.update(
            unit_evidence="paired_scale_and_legend",
            unit_bbox=rectangle(u["centroid"], np.array([u["w"], u["h"]]) * 0.5, wh),
        )
    elif old and unit:
        for k in ("unit_bbox", "unit_evidence", "unit_checks"):
            if k in old:
                result[k] = old[k]
    if old and unit and old.get("unit") and old["unit"] != unit:
        result.update(unit_conflict=True)
    # An alternative with a different unit, inferred endpoint or large
    # disagreement is useful to an inspector but cannot be used as an alarm.
    if (
        not u
        or not s["verified"]
        or not s["tight"]
        or b["inferred"]
        or u["strong"] < 4
        or power != 1
        or old
        and (
            needs_review(old)
            or result.get("unit_conflict")
            or abs(result["value"] - old["value"]) > 0.035 * b["span"] * power
        )
    ):
        result.update(review_required=True, optical_only=True)
    return result


def merge(image, p, options):
    from .instrument_scene import prior_readings, location, same, marker
    from .panel_roles import result_pack

    if not options or not eligible(p):
        return p
    rows = list(prior_readings(p))
    if not rows and live_reading(p):
        rows = [p]
    if not rows and p.get("status") != "unreadable":
        return p
    if any(v.get("kind") != "pointer" or not eligible(v) or not live_reading(v) for v in rows):
        return p
    wh = np.array(image.shape[1::-1])
    applied = set()
    used = set()
    result = list(rows)
    scores = [
        (correspondence(v, q, wh), q["quality"], j, i)
        for i, v in enumerate(rows)
        for j, q in enumerate(options)
    ]
    for score, quality, j, i in sorted(scores, reverse=True):
        if score <= 0 or i in applied or j in used:
            continue
        applied.add(i)
        used.add(j)
        how = action(options[j], rows[i], wh)
        if how:
            result[i] = present(options[j], rows[i], wh, how)
    for j, q in enumerate(options):
        if j in used:
            continue
        if len(rows) == 1 and location(rows[0]) is None:
            continue
        if not action(q, None, wh):
            continue
        box = footprint(q, wh)
        mid = npt(q["s"]["line"]["mid"], wh)
        if rows and (q["quality"] < 1.31 or q["g"]["proposed"] == "frame"):
            # A faint dial can be corroborated by a separate dial using
            # the same printed scale. No reading or unit is copied across.
            if not q["s"].get("dim") or not any(
                v is not q
                and v["s"]["face"]
                and v["s"]["verified"]
                and v["quality"] > 1.36
                and len({x["value"] for x in v["b"]["bounds"]} & {x["value"] for x in q["b"]["bounds"]})
                >= 3
                and 0.55 < q["s"]["radius"] / v["s"]["radius"] < 1.78
                for v in options
            ):
                continue
        if rows and q["unit"] is None:
            # A cut-off subsidiary face may be an unrelated circuit, or
            # a multi-range scale. A fragment cannot displace a primary.
            if q["s"]["strength"] < 0.31 and not q["s"].get("dim"):
                continue
            if (min(box[:2]) < 0.002 or max(box[2:]) > 0.998) and not q["s"]["face"]:
                continue
        # Newly found dials on panels need a separate physical enclosure.
        if result and q["g"]["proposed"] == "circle" and not q["s"]["face"]:
            continue
        revised = [separate_face(v, q, wh, options) for v in result]
        if any(same(box, location(v)) or marker(location(v), mid, 0.0) for v in revised):
            continue
        result = revised + [present(q, None, wh, "read")]
    if len(result) == len(rows) and all(a is b for a, b in zip(rows, result)):
        return p
    if len(result) > 1 and any(location(z) is None for z in result):
        return p
    merged = result_pack(p, result, [])
    if p.get("channels"):
        pending = [
            v
            for v in p["channels"]
            if not any(
                correspondence(dict(v, kind="pointer"), q, wh) > 0
                and any(same(footprint(q, wh), location(out)) for out in result)
                for q in options
            )
        ]
        if pending:
            merged = dict(
                merged,
                unresolved_windows=[v.get("bbox") for v in pending],
                scene_incomplete=True,
                estimate_only=True,
                acceptance_passed=False,
                alarm=None,
                optical_only=True,
                review_required=True,
                measurements=[],
            )
    return merged


def review(reader, image, p, layout, folder):
    from . import axis_evidence as ax

    expired = reader._over_budget
    if not eligible(p) or not ax.allowed(p, layout) or expired():
        return p
    evidence = ax.descriptors(image, p, layout, folder, expired)
    if expired() or not evidence:
        return p
    proposals = arc.read(image, evidence)
    return p if expired() else merge(image, p, proposals)


def separate_face(v, q, wh, options):
    """A crop covering a whole panel need not be an instrument's footprint."""
    from .instrument_scene import location, marker, valid_box

    if (
        not q["s"]["face"]
        or not q["s"]["verified"]
        or q["quality"] < 1.45
        or not q["unit"]
        or not q["s"]["tight"]
        or q["g"]["proposed"] == "frame"
    ):
        return v
    p = v.get("pivot_xy_normalized")
    tip = v.get("tip_xy_normalized")
    old = location(v)
    if old is None or not marker(old, p, 0.0) or not marker(old, tip, 0.0):
        return v
    c = np.array(p) * wh
    r = arc.dist(c, np.array(tip) * wh)
    s = q["s"]
    other = s["radius"]
    if not 0.63 * other < r < 1.48 * other or r < 29.0:
        return v
    if not (2.15 < arc.dist(c, s["pivot"]) / max(r, other) < 5.7):
        return v
    if not marker(old, npt(s["pivot"], wh), 0.0):
        return v
    if min(np.subtract(old[2:], old[:2]) * wh) < 3.6 * r:
        return v
    companions = [
        t["s"]
        for t in options
        if t["s"]["face"]
        and t["s"]["verified"]
        and t["quality"] > 1.35
        and 0.66 < r / t["s"]["radius"] < 1.48
        and t["s"]["tight"]
        and arc.dist(t["s"]["pivot"], c) > 2.0 * r
    ]
    if len(companions) < 2:
        return v
    diff = s["pivot"] - c
    if min(abs(diff)) > 0.7 * max(r, other):
        return v
    b = rectangle(c, 1.32 * r, wh)
    if marker(b, npt(s["pivot"], wh), 0.065):
        return v
    item = dict(
        v,
        bbox=b,
        original_panel_bbox=old,
        optical_only=True,
        review_required=True,
        estimate_only=True,
        alarm=None,
        acceptance_passed=False,
    )
    if valid_box(v.get("unit_bbox")):
        box = np.asarray(v["unit_bbox"])
        if not marker(b, (box[:2] + box[2:]) * 0.5, 0.065):
            item.update(
                displaced_legend=dict(bbox=box.tolist(), unit=item.get("unit")),
                unit=None,
                quantity=None,
                reading_basis="number_only",
                instrument_type="pointer_unspecified",
                instrument_type_source="visible_shaft",
            )
            for k in ("unit_evidence", "unit_bbox", "unit_checks"):
                item.pop(k, None)
    return item
