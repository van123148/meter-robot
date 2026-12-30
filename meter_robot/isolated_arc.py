"""Recover an unambiguous centre-zero instrument in a cluttered panel.

A bezel is only a search region. A measured shaft, symmetric printed
numbers and a separate unit/sign check are required inside the same region.
All inferred displacements stay out of unattended measurements.
"""

import math
from collections import Counter
import numpy as np
import cv2
from . import balance_landmarks as bl, arc_text as arc, curved_words as words
from . import dial_landmarks as dl, numeral_check as nc, field_review as fr
from . import panel_bezels as rims, arc_symbols as letters
from .instrument_scene import valid_box
from .measurement_units import inspection_result, UNIT_QUANTITY

WEIGHT = "rail_face.torchscript"
DRIVE = ("km/h", "rpm", "mph", "m/s", "r/min")
ELECTRIC = ("A", "V", "mA", "mV", "µA", "µV", "kA", "kV")


def compatible(p):
    if p.get("kind") != "pointer" or p.get("status") not in ("unreadable", "candidate"):
        return False
    if (
        p.get("alarm") is not None
        or p.get("selected_channel") is not None
        or p.get("selected_instrument") is not None
    ):
        return False
    if p.get("multiplier", 1) != 1 or len(p.get("instruments") or []) > 1:
        return False
    if any(
        p.get(j)
        for j in (
            "station_id",
            "requested_quantity",
            "requested_quantities",
            "active_range",
            "configured_range",
            "lead_evidence",
            "wiring_conflict",
            "polarity_verified",
            "input_ports",
            "verified_measurement",
            "value_bounds",
            "multirange_evidence",
            "scale_selection_uncertain",
            "selector_evidence",
            "ambiguous_scale",
            "display_state",
            "frozen_value",
            "ambiguous_target",
            "polarity",
            "accepted",
            "acceptance_passed",
            "scene_incomplete",
            "unresolved_windows",
            "unit_multiplier",
            "observed_multiplier",
            "active_terminal",
            "reacquire_recommended",
        )
    ):
        return False
    if any(p.get(k) for k in ("optical_only", "review_required", "unit_conflict")):
        if not (
            p.get("unit_conflict")
            and p.get("observed_unit") in DRIVE
            and not p.get("unit")
            and p.get("competing_unit")
            and p.get("optical_only")
            and p.get("review_required")
        ):
            return False
    if p.get("channels"):
        if p.get("reason") != "multiple_dials":
            return False
        if not all(
            z.get("reason") == "unverified_shaft_or_scale"
            and z.get("status") == "unreadable"
            and z.get("value") is None
            and z.get("unit") in (None, *ELECTRIC)
            and valid_box(z.get("bbox"))
            and not any(
                z.get(t)
                for t in (
                    "wiring_conflict",
                    "review_required",
                    "lead_evidence",
                    "alarm",
                    "input_ports",
                    "station_id",
                    "active_range",
                )
            )
            for z in p["channels"]
        ):
            return False
    if p.get("target_face"):
        t = p["target_face"]
        if (
            t.get("detector_class") not in (None, "tachometer", "speedometer")
            or t.get("visible_rpm")
            or t.get("visible_multiplier")
        ):
            return False
        if not t.get("nearby_speed_scale"):
            return False
    if p["status"] == "unreadable":
        return (
            p.get("value") is None
            and not p.get("measurements")
            and p.get("reason")
            in (
                "multiple_dials",
                "need at least three visible scale labels",
                "non-monotonic scale",
                "unverified_shaft_or_scale",
                "Need one isolated dial",
            )
        )
    if p.get("observed_unit") in DRIVE:
        return bool(p.get("unit_conflict"))
    if p.get("unit") not in (*ELECTRIC, None) or p.get("observed_unit") not in (*ELECTRIC, None):
        return False
    if p.get("read_path") == "local_angular_bracket":
        return bool(p.get("anchor_text") and p.get("anchor_values") and not p.get("channels"))
    if p.get("read_path") in ("joint_shaft_scale", "measured_minor_graduations") and not p.get("unit"):
        g = p.get("graduation_evidence") or {}
        return len(g.get("anchors") or []) >= 2 and 20 < g.get("sweep_deg", 0) < 290
    return False


def solved(image, rect, net, turn=False):
    pairs = bl.inputs(image, rect)
    if turn:
        pairs = [(np.c_[-m[:, :2], 159 - m[:, 2]], cv2.rotate(y, cv2.ROTATE_180)) for m, y in pairs]
    raw = bl.find(net, pairs)
    if not raw:
        return
    xy, q, s = raw
    # Double only the coordinate units for tiny dials. Keep the
    # physical pixel checks below at native resolution.
    x = -xy if turn else xy
    g = bl.solution((x * 2.0, q, s))
    if not g:
        return
    g["xy"] = g["xy"] * (-0.5 if turn else 0.5)
    g["r"] *= 0.5
    g["w"] *= 0.5
    g["hanging"] = turn
    return g


def body(a, g):
    if (
        not g
        or g["w"] < 46
        or g["r"] < 34
        or g["stable"] < 6
        or g["scatter"] > 0.042
        or abs(g["f"]) > 1.035
    ):
        return
    if (
        min(g["conf"][1], g["conf"][4]) < 0.52
        or min(g["conf"][2:4]) < 0.334
        or min(g["conf"][5:7]) < 0.32
    ):
        return
    if min(g["angular"]) < 0.277 or max(g["angular"]) > 1.21 or abs(g["angle"]) > 0.88:
        return
    if min(g["angular"]) < 0.699 * max(g["angular"]) or (g["qual"][7] > 0.37 and g["w"] > 78):
        return
    if g["mad"][0] > 0.174 or max(g["mad"][1:7]) > 0.078 or max(g["mad"][[1, 4]]) > 0.029:
        return
    if np.any(g["xy"][:7] < 2) or np.any(g["xy"][:7] > np.asarray(a.shape[1::-1]) - 2):
        return
    o, t, l, r, z, le, ri = g["xy"][:7]
    if min(np.linalg.norm(u - o) for u in [t, l, r]) < 0.707 * g["r"]:
        return
    if max(np.linalg.norm(u - o) for u in [t, l, r]) > 1.35 * g["r"]:
        return
    if np.linalg.norm(le - ri) < 0.58 * g["w"] or np.linalg.norm(le - ri) > 1.58 * g["w"]:
        return
    chord = (r - l) / g["w"]
    if abs(((le + ri) * 0.5 - z) @ chord) > 0.113 * g["w"]:
        return
    if abs((le - ri) @ [-chord[1], chord[0]]) > 0.21 * g["w"]:
        return
    d = bl.radial_profiles(a, g)
    if not d or d["near"] < 12 or d["far"] < 8 or d["support"] < 36 or d["span"] < 0.498:
        return
    if (
        d["median_error"] > 0.012
        or d["contrast"] < 36
        or abs(d["adjustment"]) > 0.038
        or abs(d["base_shift"]) > 0.056
    ):
        return
    return d


def read_labels(folder, a, b, expired):
    views = dl.predict(dl.load(folder / fr.DIAL), "cpu", a, b, expired=expired)
    labels = nc.inspect_numbers(dl.load(folder / fr.NUMBER), a, views, expired=expired)
    out = []
    for d in labels:
        ops = d["opinions"]
        c = Counter(s for s, q in ops if q > 0.71)
        if not c:
            continue
        t, n = c.most_common(1)[0]
        if n < 4 or n < 0.64 * len(ops) or any(v >= 2 for s, v in c.items() if s != t):
            continue
        out.append((t, n, np.asarray(d["center"])))
    return out


def pair(g, labels, a, folder, expired):
    o, t, l, r, z, le, ri = g["xy"][:7]
    w = g["w"]
    u = (r - l) / w
    v = np.array([-u[1], u[0]])
    sides = [[], []]
    zeros = []
    for txt, n, pt in labels:
        val = float(txt)
        if (
            val == 0
            and np.linalg.norm(z - pt) < 0.36 * w
            and abs((pt - z) @ u) < 0.091 * w
            and abs((pt - z) @ v) > 0.034 * w
        ):
            zeros.append(pt)
        d = np.linalg.norm([pt - le, pt - ri], axis=1) / w
        j = int(d.argmin())
        if d[j] < 0.079:
            sides[j].append((txt, n, pt))
    if g["hanging"]:
        # On suspended arcs the digits are upright with the photo;
        # a general dial OCR often returns 0.0 for the upside-down 20.
        # Re-read with a baseline set by the pair of extrema.
        theta = math.degrees(math.atan2((le - ri)[1], (le - ri)[0]))
        chips = [
            arc.tile(a, pt, w * scale, theta + d)
            for pt in (le, ri)
            for scale in (0.322, 0.41, 0.51, 0.61, 0.73)
            for d in (-9.0, 0.0, 9.0)
        ]
        if expired():
            return
        results = arc.read(arc.load(folder / arc.WEIGHT), chips)
        ends = []
        for i in (0, 1):
            z0 = results[i * 15 : (i + 1) * 15]
            counts = Counter(tx for tx, q in z0 if q > 0.88 and arc.NUMBER.fullmatch(tx))
            if not counts:
                return
            tx, n = counts.most_common(1)[0]
            if n < 9 or any(tx != t and q > 0.925 and arc.NUMBER.fullmatch(t) for t, q in z0):
                return
            if any(float(v) != float(tx) and votes >= 5 for v, votes, _ in sides[i]):
                return
            ends.append((tx, n, [le, ri][i]))
        if ends[0][0] != ends[1][0] or float(ends[0][0]) <= 0:
            return
        return ends, None
    if not zeros or list(map(len, sides)) != [1, 1]:
        if zeros:
            return
        return letters.signed_numbers(a, folder, g, labels, expired)
    ends = [s[0] for s in sides]
    if abs(float(ends[0][0])) != float(ends[1][0]) or float(ends[1][0]) <= 0:
        return
    if len(zeros) > 1 and np.ptp(np.array(zeros) @ u) > 0.033 * w:
        return
    origin = np.median(zeros, axis=0)
    # A unit written at the centre does not by itself identify zero.
    if abs((origin - (ends[0][2] + ends[1][2]) * 0.5) @ u) > 0.101 * w:
        return
    for pt, d in zip((le, ri), (l, r)):
        fraction = np.linalg.norm(pt - o) / max(np.linalg.norm(d - o), 1.0)
        if not 0.54 < fraction < 1.62:
            return
    return ends, origin


def travel(g, d, ends, printed_zero):
    """Project the observed shaft and the printed zero into a local angular coordinate.

    The face rim is not assumed to be centred on the pivot. An independent
    transcription of zero can refine the central tick, but must agree with it.
    """
    o, b = d["origin"], d["tip"]
    l, r, z = g["xy"][2:5]
    u = (r - l) / g["w"]
    v = np.array([-u[1], u[0]])

    def angle(p):
        return math.atan2(float((p - o) @ u), float((o - p) @ v))

    def fraction(p, low, high):
        start, zero, stop = map(angle, (low, p, high))
        if not start + 0.196 < zero < stop - 0.196 or stop - start > 2.59:
            return
        th = angle(b) - zero
        return th / ((stop - zero) if th >= 0 else (zero - start))

    point = fraction(z, l, r)
    if point is None or abs(point - g["f"]) > 0.063:
        return
    if printed_zero is not None:
        if abs(angle(printed_zero) - angle(z)) > 0.065:
            return
        ref = fraction(printed_zero, ends[0][2], ends[1][2])
        local = fraction(printed_zero, l, r)
        if ref is None or local is None or max(abs(v - point) for v in (ref, local)) > 0.081:
            return
        # The printed zero is often clearer than the partly occluded tick.
        # Still require the tick-intersection estimate to corroborate it.
        result = float(np.median([point, ref, local]))
    elif not g["hanging"]:
        # Plus and minus flank a central printed unit. Unlike a
        # normal zero, its exact position is not a calibration mark.
        if abs(g["f"] - point) > 0.057:
            return
        result = float(point)
    else:
        # Most suspended arcs have the zero hidden behind a broad
        # central pointer. Use the midline of the symmetric numbers as
        # a third constraint and account for perspective.
        low, high = [e[2] for e in ends]
        mid = 0.5 * (low + high)
        alt = fraction(mid, low, high)
        if alt is None or abs(alt - point) > 0.11:
            return
        result = float(np.median([point, g["f"], alt]))
    if abs(result) > 1.01:
        return
    return result


def visible_word(a, g, folder, expired):
    if g["conf"][7] < 0.282 or g["mad"][7] > 0.076 or g["qual"][1] < 0.35:
        return
    l, r = g["xy"][2:4]
    theta = math.atan2(*(r - l)[::-1])
    if g["hanging"]:
        theta -= math.copysign(math.pi, theta)
    pt = g["xy"][7]
    if min(pt) < 1 or min(a.shape[1::-1] - pt) < 1:
        return
    word = words.confirm(a, pt, theta, g["w"], folder, expired)
    if word:
        return word
    # Require the complete observed word on a second network when
    # glare makes agreement across all widths impossible.
    alt = letters.caption(folder, a, g, expired)
    if not alt or expired():
        return
    unit, confidence, count, width = alt
    op = words.legends(a, pt, theta, g["w"], folder, expired)
    matches = [t for t in op if t[-1] > 0.956 and t[-2] == unit]
    if len(matches) < 8 or len({t[2] for t in matches}) < 2 or len({t[1] for t in matches}) < 2:
        return
    if any(d[-1] > 0.9 and d[-2] not in (unit, "?") for d in op):
        return
    u = letters.axis(g)
    ex = 0.52 * width * abs(u) + 0.179 * width * abs(np.array([-u[1], u[0]]))
    box = np.r_[pt - ex, pt + ex] / np.tile(a.shape[1::-1], 2)
    if np.min(box) < 0 or max(box) > 1:
        return
    return (
        unit,
        box.tolist(),
        "independent_arc_inscriptions",
        dict(primary=len(matches), secondary=count, score=round(confidence, 5), models=2),
    )


def within(rect, pad, point):
    if not valid_box(rect) or np.shape(point) != (2,):
        return False
    delta = pad * np.subtract(rect[2:], rect[:2])
    return bool(
        np.all(point >= np.array(rect[:2]) - delta) and np.all(point <= np.array(rect[2:]) + delta)
    )


def confirm(a, rect, g, d, labels, folder, expired):
    evidence = pair(g, labels, a, folder, expired)
    if not evidence or expired():
        return
    ends, zero = evidence
    f = travel(g, d, ends, zero)
    if f is None:
        return
    cert = None
    if not g["hanging"]:
        cert = bl.marks(a, g)
    if not cert and g["qual"][2] > 0.15:
        cert = letters.marks(a, g, folder, expired)
    ticks = None
    if g["hanging"]:
        number = letters.hanging_pairs(a, g, folder, expired)
        if not number or number != ends[1][0]:
            return
        ticks = letters.tick_pairs(a, g, d)
        if ticks and abs(ticks["travel"] - f) < 0.054:
            f = 0.46 * f + 0.54 * ticks["travel"]
    word = visible_word(a, g, folder, expired)
    if not word and cert and not g["hanging"] and not expired():
        word = letters.confirmed_symbol(a, folder, g, d, expired)
    if expired():
        return
    if not word and not cert and not (g["stable"] == 8 and d["support"] >= 65):
        return
    if zero is None:
        if not word:
            return
        if not g["hanging"]:
            if not cert or not word[2] == "signed_face_isolated_symbol":
                return
            ticks = letters.tick_pairs(a, g, d)
            if not ticks or abs(ticks["travel"] - f) > 0.07:
                return
            f = ticks["travel"]
    if word and word[0] not in ELECTRIC:
        return
    if word and not within(rect, 0.01, np.mean(np.array(word[1]).reshape(2, 2), 0)):
        return
    if not word and not cert:
        # Both signed extrema and an independently located central zero
        # permit *optical* travel only. Do not infer a current unit from
        # a pictogram.
        if zero is None or min(v[1] for v in ends) < 6 or g["qual"][2] < 0.75 or g["qual"][7] > 0.1:
            return
        if min(g["conf"][5:7]) < 0.7:
            return
        info = arc.observe(a, dict(g, corrected=g["xy"]), folder)
        if not info:
            return
        checks = [arc.consensus(info[j]) for j in (5, 6)]
        if not all(q and q["text"] == ends[1][0] and q["hits"] >= 10 for q in checks):
            return
    # A low separate validity score needs legible print in addition to
    # both direct observations. Reject weak centre-zero shapes on a
    # unidirectional scale, e.g. a single 0 and only one 50.
    if g["qual"][7] > 0.37 or (not g["hanging"] and not cert and g["qual"][0] < 0.11):
        # Tiny arcs can be flagged as clipped. Require a completely
        # supported single shaft, exact zero and consistent endpoints.
        if (
            g["w"] > 78
            or not word
            or zero is None
            or g["stable"] != 8
            or d["support"] < 76
            or min(g["conf"][:7]) < 0.55
            or abs(d["adjustment"]) > 0.012
            or d["median_error"] > 0.004
            or min(q[1] for q in ends) < 6
            or g["mad"][0] > 0.055
            or abs(f) > 0.96
        ):
            return
    if g["hanging"] and (min(t[1] for t in ends) < 9 or g["stable"] < 6):
        return
    return dict(g=g, d=d, word=word, signs=cert, ends=ends, zero=zero, box=rect, f=f, ticks=ticks)


def repeated(image, rect, g, d, labels, folder, expired):
    """Repeat label detection at two margins when one extremum is missing.

    Never fill in a value by symmetry. Both repeated detections need
    independent readings of the two extrema and of zero. Contradictory
    numerals in the original observation preclude substitution.
    """
    if (
        g["hanging"]
        or g["stable"] < 7
        or g["scatter"] > 0.024
        or d["support"] < 45
        or g["qual"][7] > 0.15
        or min(g["conf"][1:7]) < 0.54
        or g["w"] < 80
        or len(labels) < 3
    ):
        return
    w = g["w"]
    pts = g["xy"][[5, 6]]
    near = [[q for q in labels if np.linalg.norm(q[2] - pt) < 0.083 * w] for pt in pts]
    if sorted(len(s) for s in near) != [0, 1]:
        return
    ref = (near[0] or near[1])[0]
    if ref[1] < 5 or float(ref[0]) <= 0:
        return
    box = np.asarray(rect)
    mid = (box[:2] + box[2:]) * 0.5
    info = []
    for scale in (0.982, 1.021):
        if expired():
            return
        half = (box[2:] - box[:2]) * 0.5 * scale
        crop = np.clip(np.r_[mid - half, mid + half], 0, 1).tolist()
        if np.max(np.abs((box - crop) * np.tile(image.shape[1::-1], 2))) < 1.0:
            return
        more = read_labels(folder, image, crop, expired)
        pair0 = pair(g, more, image, folder, expired)
        if not pair0 or pair0[1] is None:
            return
        ends = pair0[0]
        if any(m[0] != ref[0] or m[1] < 5 for m in ends):
            return
        row = confirm(image, rect, g, d, more, folder, expired)
        if row is None or not row["word"]:
            return
        info.append(row)
    a, b = info
    if abs(a["f"] - b["f"]) > 0.018 or a["word"][0] != b["word"][0]:
        return
    if max(np.linalg.norm(u[2] - v[2]) for u, v in zip(a["ends"], b["ends"])) > 0.021 * w:
        return
    return dict(a, f=0.5 * (a["f"] + b["f"]), margin_readings=2)


def weight(fit):
    return (
        fit["word"] is not None,
        fit["signs"] is not None,
        min(item[1] for item in fit["ends"]),
        fit["g"]["stable"],
        fit["g"]["qual"][0],
        -fit["g"]["scatter"],
    )


def evidence_rows(image, rect, folder, expired, net):
    wh = image.shape[1::-1]
    labels = None
    for turn in (False, True):
        if expired():
            return
        g = solved(image, rect, net, turn)
        d = body(image, g)
        if not d:
            continue
        if not all(within(rect, 0.025, pt / wh) for pt in g["xy"][:7]):
            continue
        if expired():
            return
        if labels is None:
            labels = read_labels(folder, image, rect, expired)
        if expired():
            return
        fit = confirm(image, rect, g, d, labels, folder, expired)
        if not fit and not expired():
            fit = repeated(image, rect, g, d, labels, folder, expired)
        if fit:
            yield fit


def discover(image, p, layout, folder, expired):
    net = bl.model(folder / WEIGHT)
    fits = []
    for _, rect in rims.boxes(image, p, layout):
        if expired():
            return
        for fit in evidence_rows(image, rect, folder, expired, net):
            fits.append(fit)
    if expired() or not fits:
        return
    primary = max(fits, key=weight)
    h = primary["g"]
    for fit in fits:
        g = fit["g"]
        if np.linalg.norm(g["xy"][1] - h["xy"][1]) > 0.135 * min(h["w"], g["w"]):
            return
        if (
            float(fit["ends"][1][0]) != float(primary["ends"][1][0])
            or abs(primary["f"] - fit["f"]) > 0.076
        ):
            return
        if g["hanging"] != h["hanging"]:
            return
        if fit["word"] and primary["word"] and fit["word"][0] != primary["word"][0]:
            return
    return primary


def present(image, p, fit):
    wh = np.asarray(image.shape[1::-1])

    def pos(pt):
        return np.round(np.asarray(pt) / wh, 7).tolist()

    g = fit["g"]
    d = fit["d"]
    rect = fit["box"]
    cert = fit["signs"]
    ends = fit["ends"]
    end = float(ends[1][0])
    word = fit["word"]
    unit, box, method, checks = word or (None, None, None, None)
    # A prior single glyph cannot travel across bezels. Reuse only
    # when its location is present and consistent with this face.
    if (
        p.get("unit") in ELECTRIC
        and valid_box(p.get("unit_bbox"))
        and not p.get("unit_conflict")
        and not p.get("unit_inferred")
        and not p.get("target_face")
        and not p.get("channels")
        and within(rect, 0.065, p.get("pivot_xy_normalized"))
        and within(rect, 0.05, p.get("tip_xy_normalized"))
    ):
        center = np.asarray(p["unit_bbox"]).reshape(2, 2).mean(0)
        if within(rect, 0, center):
            if unit and unit != p["unit"]:
                return
            if not unit:
                unit, box, method, checks = (
                    p["unit"],
                    p["unit_bbox"],
                    p.get("unit_evidence"),
                    p.get("unit_checks"),
                )
    movement = fit["f"]
    value = round(movement * end * (-1 if cert and cert["right"] == "-" else 1), 6)
    direction = "clockwise" if movement > 0 else "counterclockwise" if movement < 0 else "center"
    polarity = (
        ("visible_clockwise_positive" if cert["right"] == "+" else "visible_clockwise_negative")
        if cert
        else "clockwise_positive_optical_only"
    )
    anchors = [dict(text=s, n=n, xy=pos(pt)) for s, n, pt in ends]
    ev = dict(
        anchors=anchors,
        printed_zero=pos(fit["zero"]) if fit["zero"] is not None else None,
        zero_tick=pos(g["xy"][4]),
        endpoints=pos(g["xy"][2:4]),
        shaft={k: v for k, v in d.items() if k not in ("origin", "tip")},
        median_travel=round(float(g["f"]), 6),
        angular_travel=round(fit["f"], 6),
        views=g["stable"],
        mad=round(g["scatter"], 6),
        hanging=bool(g["hanging"]),
        signs=dict(cert, xy=pos(cert["xy"])) if cert else None,
        margin_readings=fit.get("margin_readings", 0),
        direction=direction,
        adjacent_ticks=fit.get("ticks"),
        previous_path=p.get("read_path") or p.get("reason"),
    )
    quantity = UNIT_QUANTITY.get(unit)
    out = dict(
        kind="pointer",
        status="candidate",
        bbox=rect,
        value=value,
        unit=unit,
        classification=dict(family="pointer", source="symmetric_endpoints_and_visible_shaft"),
        pivot_xy_normalized=pos(d["origin"]),
        tip_xy_normalized=pos(d["tip"]),
        observed_scale_interval=[-end, end],
        quantity=quantity,
        instrument_type=fr.INSTRUMENTS.get(quantity, "pointer_unspecified"),
        text=None,
        printed_value=value,
        printed_magnitude=abs(value),
        read_path="isolated_centre_zero",
        multiplier=1,
        reading_basis="with_unit" if unit else "numeric_only",
        reading_semantics="signed_pointer_deflection",
        unit_bbox=box,
        unit_evidence=method,
        unit_checks=checks,
        polarity=polarity,
        polarity_verified=False,
        estimated_polarity_only=not bool(cert),
        graduation_evidence=ev,
        acceptance_passed=False,
        alarm=None,
        measurements=[],
        optical_only=True,
        review_required=True,
        confidence_calibrated=False,
        estimate_only=True,
        experimental=True,
        confidence=None,
    )
    if (
        p.get("target_face")
        or p.get("channels")
        or (valid_box(p.get("bbox")) and rims.intersection(p["bbox"], rect) < 0.25)
    ):
        out["other_faces_unresolved"] = True
    return inspection_result(out)


def review(image, p, layout, folder, expired):
    if expired() or not compatible(p):
        return p
    if any(not (folder / f).is_file() for f in (WEIGHT, fr.DIAL, fr.NUMBER, arc.WEIGHT)):
        return p
    if p.get("instruments"):
        inner = p["instruments"][0]
        if (
            inner.get("value") != p.get("value")
            or inner.get("unit") != p.get("unit")
            or not compatible(inner)
        ):
            return p
    fit = discover(image, p, layout, folder, expired)
    if not fit or expired():
        return p
    if p.get("status") == "candidate":
        overlap = within(fit["box"], 0.03, p.get("pivot_xy_normalized"))
        # A candidate on another face needs a readable alternative
        # which is independently identified by its own *unit*.
        if not overlap and not fit["word"]:
            return p
        if p.get("unit") and p["unit"] not in ELECTRIC:
            return p
        if p.get("unit") and p["read_path"] != "local_angular_bracket":
            return p
        if p.get("read_path") != "local_angular_bracket" and not overlap:
            if not (p.get("unit_conflict") or max(p.get("bbox") or [0]) >= 0.997):
                return p
        if overlap and p.get("read_path") == "joint_shaft_scale" and p.get("unit") is None:
            # An already localized scale whose value agrees needs only
            # its inscription. Never replace its geometry by this one.
            if abs(fit["f"] * float(fit["ends"][1][0]) - p["value"]) > 0.059 * float(fit["ends"][1][0]):
                return p
    q = present(image, p, fit)
    if not q:
        return p
    if p.get("unit_conflict"):
        q = dict(
            q,
            superseded_conflict=dict(
                previous_face=p.get("bbox"),
                observed=p.get("observed_unit"),
                other=p.get("competing_unit"),
            ),
            other_faces_unresolved=True,
        )
    if "instruments" in p:
        q = dict(q, instruments=[q], instrument_count=1)
    return q
