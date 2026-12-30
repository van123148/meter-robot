"""Cross-check the two ends of a rotary control. Read both adjacent printed
decades and their SI factors; a plausible decimal alone cannot choose an end.
A conflicting previous rotary interpretation is retained for optical review.
"""

import math
import numpy as np
import cv2
from . import selector_readout as sl, selector_visibility as vis, rotary_index as ri
from . import panel_roles as roles, selector_conflict as conflict, field_review as fr
from . import dense_selector as dense
from .instrument_scene import valid_box
from .measurement_units import inspection_result


def eligible(p):
    if not p or not (
        p.get("status") == "candidate"
        and p.get("kind") == "digital"
        and p.get("text")
        and valid_box(p.get("screen_bbox"))
        and valid_box(p.get("bbox"))
    ):
        return False
    if not roles.valid_input(p) or not conflict.safe_state(p) or p.get("observed_unit"):
        return False
    if p.get("unit") and (
        p.get("unit_evidence") != "visible_selector_and_decimal"
        and p.get("unit_source") != "rotary_selector_scale"
    ):
        return False
    if p.get("unit_source") not in (None, "rotary_selector_scale") or p.get("unit_evidence") not in (
        None,
        "visible_selector_and_decimal",
    ):
        return False
    children = p.get("instruments") or []
    if len(children) > 1:
        return False
    for q in children:
        if (
            q.get("instruments")
            or not eligible(q)
            or not all(
                q.get(k) == p.get(k)
                for k in ("kind", "text", "unit", "value", "unit_source", "unit_evidence")
            )
            or not np.array_equal(p["bbox"], q["bbox"])
        ):
            return False
    return True


def direction(pose, g, angle, f):
    bottom, down, w, theta = pose
    R = g["r"]
    center = np.array(g["mid"])
    d = (center - bottom) / w
    if (
        w < 85
        or abs(theta) > 41
        or g["support"] < 4
        or g["weight"] < 2.5
        or R < 30
        or not 0.165 < R / w < 0.555
        or not 0.26 < d @ down < 1.27
        or abs(d @ sl.orient(down)) > 0.29
        or any(h["weight"] > 0.49 * g["weight"] for h in g["hubs"][1:])
    ):
        return
    votes = g["paired"]["votes"]
    forward = max(votes[1:])
    reverse = min(votes[1:])
    if (
        forward < 0.70
        or reverse > 0.036
        or max(g["paired"]["support"][1:]) < 4
        or not f
        or f["margin"] < 1.0
        or f["reversed"] > 0.065
    ):
        return
    labels = [
        v for v in g["marks"] if 0.82 <= v["radial"] <= 1.09 and v["support"] >= 5 and v["weight"] >= 1.30
    ]
    if not labels:
        return
    tip = max(labels, key=lambda d: d["weight"])
    if sl.distance(tip["angle"], angle) > 4.35 or tip["support"] < 6 or tip["weight"] < 3.9:
        return
    if any(
        v["weight"] > 0.61 * tip["weight"] and sl.distance(v["angle"], angle) > 9
        for v in labels
        if v is not tip
    ):
        return
    bar = g["bar"]
    agrees = bool(
        bar and bar[1] > 1.023 and bar[2] > 5.2 and sl.distance(math.degrees(bar[0]), angle) < 5.6
    )
    marks = [
        z for z in g.get("ink", []) if 0.79 < z["radial"] < 1.13 and sl.distance(z["angle"], angle) < 6.0
    ]
    spot = max((v["score"] for v in marks if v["kind"] == "spot"), default=0.0)
    stripe = max((v["score"] for v in marks if v["kind"] == "stripe"), default=0.0)
    other = max(
        (v["score"] for v in g.get("ink", []) if sl.distance(v["angle"], angle + 180.0) < 13.0), default=0.0
    )
    if not agrees and not (
        forward > 0.96
        and f["support"] == 5
        and f["forward"] > 0.73
        and (not bar or bar[1] < 1.12 or bar[2] < 3.0 or spot > max(49.0, other * 2.2) and stripe > 26.0)
    ):
        return
    return dict(
        bearing=angle,
        point=tip["xy"],
        weight=tip["weight"],
        views=tip["support"],
        pair=forward,
        reverse=reverse,
        fine=f,
        handle=agrees,
        index_spot=spot,
        index_stripe=stripe,
    )


def caption(t):
    if t is None or not t["number_text"].isdigit():
        return
    raw = t["prefix_text"]
    letter = t["symbol_text"]
    number = t["number_text"]
    if raw not in ("-", "µ", "m", "k", "M") or letter not in ("V", "A", "Ω"):
        return
    unit = raw.strip("-") + letter
    if unit not in ("V", "mV", "A", "mA", "µA", "Ω", "kΩ", "MΩ"):
        return
    scale = {"-": 1.0, "µ": 1.0e-6, "m": 0.001, "k": 1.0e3, "M": 1.0e6}[raw]
    return (unit, number, scale * int(number), letter)


def convincing(q, low=0.83):
    return (
        q["support"] >= 5
        and q["heat"] > 0.40
        and min(q["prefix_conf"], q["symbol_conf"]) >= 0.87
        and q["number_conf"] >= low
    )


def bracket(words, t, p=0.76):
    ref = caption(t)
    if not ref:
        return
    near = []
    for turn in (1.0, -1.0):
        steps = [
            (turn * ((u["angle"] - t["angle"] + 180.0) % 360.0 - 180.0), u)
            for u in words
            if u is not t and abs(t["radial"] - u["radial"]) < 0.217
        ]
        opts = [(r, q) for r, q in steps if 6.0 < r < 25.0]
        if not opts:
            return
        a, b = min(opts, key=lambda e: e[0])
        ni = caption(b)
        if not ni or ni[-1] != ref[-1] or not convincing(b, p):
            return
        near.append((a, ni))
    if max(v[0] for v in near) > 1.53 * min(v[0] for v in near):
        return
    low, hi = sorted(b[2] for _, b in near)
    if abs(low * 10.0 - ref[2]) > 0.0000001 or abs(ref[2] * 10.0 - hi) > 0.0000001:
        return
    return [dict(value=num, unit=u, angle_step=round(step, 2)) for step, (u, num, _, _) in near]


def descriptors(witness, angle, r):
    mid = np.asarray(witness["mid"])
    if not 0.80 < witness["r"] / r < 1.19 or len(witness["words"]) < 10:
        return []
    return [
        q
        for q in witness["words"]
        if sl.distance(q["angle"], angle) < 5.6 and q["support"] >= 5 and q["number_text"].isdigit()
    ]


def infer(p, s):
    g = s["found"]
    angle = s["angle"]
    r = g["r"]
    f = s["fine"]
    evidence = direction(s["pose"], g, angle, f)
    if not evidence or len(s["details"]) != 2:
        return
    primary, secondary = s["details"]
    if any(np.linalg.norm(np.subtract(v["mid"], g["mid"])) > 0.146 * r for v in (primary, secondary)):
        return
    old = descriptors(primary, angle, r)
    new = descriptors(secondary, angle, r)
    if len(new) != 1:
        return
    t = new[0]
    c = caption(t)
    if not c:
        return
    unit, num, limit, symbol = c
    if unit == p.get("unit"):
        return
    bar = evidence["handle"]
    sig = evidence["pair"]
    near = [
        q
        for q in g["words"]
        if q["support"] >= 5 and sl.distance(q["angle"], angle) < 5.75 and q["number"].isdigit()
    ]
    if len(near) != 1:
        return
    seen = near[0]
    same = seen["units"] == unit and seen["number"] == num
    legends = any(
        v["units"] == symbol
        and v["support"] >= 5
        and v["units_confidence"] > 0.9
        and sl.distance(v["angle"], angle) < 47
        for v in g["legends"]
    )
    accord = [q for q in old if caption(q) == c and convincing(q)]
    paired = bracket(secondary["words"], t, 0.50)
    if not sl.compatible(p, num, t["prefix_text"].strip("-"), symbol):
        return
    against = []
    for e in (primary, secondary):
        for q in e["words"]:
            if (
                sl.distance(q["angle"], angle + 180) < 8
                and q["support"] > 4
                and caption(q)
                and sl.compatible(p, q["number_text"], q["prefix_text"].strip("-"), q["symbol_text"])
            ):
                against.append(q)
    if p.get("unit_evidence"):
        d = p.get("unit_checks") or {}
        if np.shape(d.get("center")) != (2,) or np.shape(d.get("range_center")) != (2,):
            return
        wh = np.array(g["source_shape"][::-1])
        if np.linalg.norm(d["center"] * wh - g["mid"]) > 0.18 * r:
            return
        prior = sl.angle((np.asarray(d["range_center"]) - d["center"]) * wh)
        if sl.distance(prior, angle + 180.0) > 9.0:
            return
        evidence.update(previous_bearing=prior)
    proof = None
    if (
        unit in ("V", "mV")
        and not p.get("unit")
        and same
        and legends
        and convincing(t, 0.78)
        and seen["support"] >= 7
        and seen["number_confidence"] > 0.69
        and seen["units_confidence"] > 0.84
        and f["support"] == 5
        and f["forward"] > 0.75
        and sig > 0.95
        and paired
        and (
            bar and accord or seen["explicit"] > 0.87 and evidence["weight"] > 6.3 and f["inactive"] < 0.238
        )
    ):
        proof = "printed_voltage_decades"
    elif (
        unit.endswith("Ω")
        and legends
        and same
        and not against
        and bar
        and paired
        and accord
        and convincing(t, 0.939)
        and min(seen["units_confidence"], seen["number_confidence"]) > 0.94
        and seen["explicit"] > 0.86
        and evidence["weight"] > 5.8
        and bracket(primary["words"], accord[0], 0.88)
        and bracket(secondary["words"], t, 0.88)
    ):
        proof = "two_resistance_brackets"
    elif (
        unit.endswith("A")
        and same
        and convincing(t, 0.90)
        and bar
        and sig > 0.967
        and f["support"] >= 3
        and f["forward"] > 0.60
        and sl.distance(t["angle"], angle) < 2.5
        and seen["support"] >= 8
        and seen["explicit"] > 0.61
        and min(seen["units_confidence"], seen["number_confidence"]) > 0.43
        and any(
            q["units"] == symbol
            and q["support"] >= 3
            and q["units_confidence"] > 0.88
            and sl.distance(q["angle"], angle) < 54
            for q in g["legends"]
        )
    ):
        other = [
            q
            for q in secondary["words"]
            if 7.0 < sl.distance(t["angle"], q["angle"]) < 22
            and convincing(q, 0.898)
            and caption(q)
            and q["symbol_text"] == symbol
            and caption(q)[0] != unit
        ]
        if len(other) == 1 and any(
            q["support"] >= 4
            and q["units"] == caption(other[0])[0]
            and q["number"] == other[0]["number_text"]
            and sl.distance(q["angle"], other[0]["angle"]) < 4.2
            for q in g["words"]
        ):
            proof = "handle_and_two_current_prefixes"
    if not proof:
        return
    return (
        unit,
        t,
        dict(
            evidence,
            range_number=num,
            checks=proof,
            surrounding=paired,
            label_views=t["support"],
            reverse_compatible=len(against),
            previous_unit=p.get("unit"),
        ),
    )


def observe(reader, image, p):
    from .dmm_rotary_unit import _detect_bar_and_tip

    folder = reader.root / "models"
    expired = reader._over_budget
    pose = sl.pose(image, p)
    if not pose:
        return
    _, _, w, theta = pose
    if abs(theta) > 41 or w < 85:
        return
    fn = folder / ri.WEIGHT
    if not fn.is_file() or expired():
        return
    g = ri.geometry(ri.observe(fr.landmarks.load(fn, "cpu"), image, pose, expired), w)
    if not g or g["r"] < 30 or expired():
        return
    g["source_shape"] = image.shape[:2]
    g["ink"] = ri.terminal_ink(image, g)
    fn = folder / ri.PAIRED
    if not fn.is_file() or expired():
        return
    g["paired"] = ri.compare(fr.landmarks.load(fn, "cpu"), cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), g)
    if not g["paired"] or expired():
        return
    g["bar"] = _detect_bar_and_tip(image, *g["mid"], g["r"] / 0.92)
    angle = sl.angle(g["axis"] * (1 if g["paired"]["votes"][1] > g["paired"]["votes"][2] else -1))
    fn = folder / vis.WEIGHT
    if not fn.is_file() or expired():
        return
    f = vis.visibility(image, g, angle, vis.load(fn))
    if expired() or not direction(pose, g, angle, f):
        return
    details = []
    for wgt in (fr.SELECT, dense.WEIGHT):
        fn = folder / wgt
        if not fn.is_file() or expired():
            return
        z = sl.locate(fr.landmarks.load(fn, "cpu"), image, p, expired)
        if not z:
            return
        details.append(dict(words=dense.labels(z), axis=z["axis"], r=z["r"], mid=z["mid"]))
    return dict(pose=pose, found=g, fine=f, angle=angle, details=details)


def resolution(p, s, choice, shape):
    if not choice:
        return p
    unit, t, d = choice
    wh = np.array(shape[1::-1])
    R = s["found"]["r"]
    xy = np.asarray(t["xy"])
    spot = np.asarray(d["point"])
    if np.any(spot < 0) or np.any(spot >= wh) or np.any(xy < 0) or np.any(xy >= wh):
        return p
    half = np.array([0.226, 0.13]) * R
    b = np.clip(np.r_[xy - half, xy + half] / np.tile(wh, 2), 0, 1).tolist()
    proof = dict(
        d,
        point=(spot / wh).tolist(),
        center=(s["found"]["mid"] / wh).tolist(),
        range_center=(xy / wh).tolist(),
    )
    q = {
        k: v
        for k, v in p.items()
        if k
        not in (
            "instruments",
            "instrument_count",
            "unit",
            "unit_bbox",
            "unit_checks",
            "measurements",
            "quantity",
            "unit_evidence",
            "unit_source",
            "rotary_knob_bbox",
        )
    }
    q.update(unit_source="manual_switch_and_print")
    changed = fr.publish_unit(q, unit, "switch_end_and_ranges", b, proof)
    if changed is q:
        return p
    if d.get("previous_unit") or not d["handle"] or d.get("reverse_compatible"):
        # The photograph supports a transcription. A second selector interpretation
        # or an unseen terminal still calls for an operator to verify the circuit.
        changed = inspection_result(dict(changed, review_required=True, optical_only=True))
    return changed


def opposing_index(p, s):
    """Withhold a unit inferred from the unmarked end of a switch.

    A clear recessed dot, the handle and both directional models must
    contradict the old bearing. A sector identifies a quantity but cannot
    distinguish Ω from kΩ on its own. Keep the displayed number unscaled.
    """
    if p.get("unit_evidence") != "visible_selector_and_decimal" or not p.get("unit"):
        return p
    from .measurement_units import UNIT_QUANTITY

    old = p.get("unit_checks") or {}
    if any(np.shape(old.get(k)) != (2,) for k in ("center", "range_center")):
        return p
    g = s["found"]
    angle = s["angle"]
    proof = direction(s["pose"], g, angle, s["fine"])
    if not proof or not proof["handle"] or proof["views"] < 7 or proof["pair"] < 0.985:
        return p
    if proof["fine"]["forward"] < 0.97 or proof["fine"]["support"] != 5:
        return p
    away = max(
        (m["score"] for m in g.get("ink", ()) if sl.distance(m["angle"], angle + 180) < 14), default=0.0
    )
    if proof["index_spot"] < max(45.0, 2.5 * away):
        return p
    wh = np.array(g["source_shape"][::-1])
    mid = np.asarray(old["center"]) * wh
    ray = np.asarray(old["range_center"]) * wh - mid
    if np.linalg.norm(mid - g["mid"]) > 0.14 * g["r"] or np.linalg.norm(ray) < g["r"]:
        return p
    previous = sl.angle(ray)
    if sl.distance(previous, angle + 180) > 6:
        return p

    # Only act on an independent, nearby printed sector of a different
    # quantity. Don't choose a prefix from the LCD's number of digits.
    def nearby(v):
        return v["support"] >= 6 and sl.distance(v["angle"], angle) < 5 and 1.04 < v["radial"] < 1.9

    if len(s["details"]) != 2:
        return p
    symbols = []
    for panel in s["details"]:
        if np.linalg.norm(np.subtract(panel["mid"], g["mid"])) > 0.14 * g["r"]:
            return p
        aligned = [q for q in panel["words"] if nearby(q)]
        if len(aligned) != 1 or aligned[0]["symbol_conf"] < 0.5:
            return p
        symbols.append(aligned[0]["symbol_text"])
    symbol = symbols[0]
    if (
        symbol not in ("A", "V", "Ω")
        or symbols[1] != symbol
        or UNIT_QUANTITY[symbol] == UNIT_QUANTITY.get(p["unit"])
    ):
        return p
    if not any(
        q["units"] == symbol
        and q["units_confidence"] > 0.94
        and q["support"] >= 6
        and sl.distance(q["angle"], angle) < 48
        for q in g["legends"]
    ):
        return p
    if not any(nearby(q) and UNIT_QUANTITY.get(q["units"]) == UNIT_QUANTITY[symbol] for q in g["words"]):
        return p
    saved = {
        k: p[k] for k in ("unit", "unit_evidence", "unit_source", "unit_bbox", "unit_checks") if k in p
    }
    out = {
        k: v
        for k, v in p.items()
        if k not in saved
        and k not in ("measurements", "instruments", "instrument_count", "rotary_knob_bbox", "reading_unit")
    }
    return inspection_result(
        dict(
            out,
            unit=None,
            quantity=None,
            reading_basis="numeric_only",
            selector_conflict=dict(
                reason="opposite_index",
                previous=saved,
                previous_bearing=previous,
                index_bearing=angle,
                sector_quantity=UNIT_QUANTITY[symbol],
            point=(np.asarray(proof["point"]) / wh).tolist(),
            ),
            unit_conflict=True,
            review_required=True,
            optical_only=True,
            estimate_only=True,
            alarm=None,
            acceptance_passed=False,
            confidence_calibrated=False,
            confidence=None,
        )
    )


def review(reader, image, p):
    if not eligible(p) or reader._over_budget():
        return p
    s = observe(reader, image, p)
    if not s or reader._over_budget():
        return p
    out = resolution(p, s, infer(p, s), image.shape)
    if out is p:
        out = opposing_index(p, s)
    if out is p:
        return p
    if out.get("unit") in ("µA", "mA", "A") and not out.get("optical_only"):
        from .input_ports import attach

        out = attach(reader, image, out)
    if reader._over_budget():
        return p
    return roles.result_pack(p, [out], []) if p.get("instruments") else out
