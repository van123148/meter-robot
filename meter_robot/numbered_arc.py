"""Infer a reading from the physical tick next to each printed label.

The dial can start above zero, have an unlabelled first interval, run backwards
or cross a zero in the middle. No limit or value is chosen from the meter type.
An individual measurement consists of a shaft, one local bracket (possibly a
direct contact), and separately verifiable unit and multiplier evidence.
"""

import math
import numpy as np
from . import graduations as text, shaft_line, fine_ticks
from .measurement_units import UNIT_QUANTITY


def angle(v):
    return math.degrees(math.atan2(v[1], v[0]))


def diff(x):
    return (x + 180.0) % 360.0 - 180.0


def dist(a, b):
    return float(np.linalg.norm(np.subtract(a, b)))


def printed(z):
    if z.get("unit") or z["support"] < 3 or z["verified"] < 2 or z["spread"] > 0.032 or z["score"] < 0.352:
        return
    opt = z.get("optical") or {}
    native = opt.get("text", "")
    low = z.get("text", "")
    a = float(low) if text.NUM.fullmatch(low or "") else None
    b = float(native) if text.NUM.fullmatch(native or "") else None
    if b is not None and (not math.isfinite(b) or abs(b) > 1.0e6):
        return
    if a is not None and (not math.isfinite(a) or abs(a) > 1.0e6):
        return
    ca = z["confidence"]
    cb = opt.get("confidence", 0.0)
    decisive = opt.get("strong", 0)
    seen = opt.get("support", 0)
    consistent = opt.get("weight", 0) > max(1.5, 2.65 * opt.get("rival", 0))
    matched = a is not None and a == b
    ink = bool(b is not None and consistent and seen >= 4 and (decisive >= 3 or cb >= 0.86))
    whole = bool(a is not None and z["n"] >= 4 and ca >= 0.51)
    if a == 0 and whole and ca > 0.59 and not matched and decisive == 0 and not native.isdigit():
        return dict(value=a, grade=1, agree=False, position=z["tick"], src=z, hidden=False)
    if matched and (whole or ink or z["n"] >= 2 and seen >= 4 and ca + cb >= 1.15):
        v = b
        grade = 4 if whole and ink else 3
    elif ink and (not whole or decisive >= 5 and seen >= 6):
        v = b
        grade = 2 if decisive >= 5 else 1
    elif whole and (not ink and (decisive == 0 or seen <= 3) and (z["n"] >= 5 or ca > 0.71)):
        v = a
        grade = 2 if z["n"] >= 6 and ca > 0.72 else 1
    elif b is not None and seen >= 4 and cb > 0.60 and consistent and decisive >= 1:
        v = b
        grade = 1
    elif a is not None and z["n"] >= 3 and ca > 0.46 and not ink:
        v = a
        grade = 1
    else:
        return
    if v == 0 and (native.lstrip("-") in ("00", "000", "0000") and not matched):
        return
    return dict(value=v, grade=grade, agree=matched, position=z["tick"], src=z, hidden=False)


def unit_evidence(g, d, radius):
    center = g["points"][0]
    opts = []
    for z in d["rows"]:
        if not z["unit"] or z["support"] < 3 or z["n"] < 3:
            continue
        v = z["text"]
        aux = z.get("optical") or {}
        if v not in UNIT_QUANTITY or v != aux.get("text") or aux.get("support", 0) < 4:
            continue
        delta = dist(z["xy"], center) / radius
        if delta > (0.88 if g["round"] and UNIT_QUANTITY[v] == "pressure" else 1.67):
            continue
        power = z["multiplier"]
        # The unit heatmap is independent from the text decoder. A logo
        # whose letters resemble "bar" may lie opposite the unit on the face.
        pinned = g["support"][11] >= 3 and g["spread"][11] < 0.032 and g["probs"][11] > 0.36
        distance = dist(g["points"][11], z["xy"]) / radius
        nearby = bool(pinned and distance < 0.144)
        if pinned and distance > 0.38 and g["round"]:
            # The locator may lock on a graphic instead of a unit. Allow a
            # second fully agreed word only in the absence of a rival reading.
            if any(
                t["unit"]
                and t["n"] >= 2
                and dist(t["xy"], g["points"][11]) < 0.21 * radius
                and t["text"] == (t.get("optical") or {}).get("text")
                for t in d["rows"]
            ):
                continue
            if aux["strong"] < 6 or z["n"] < 5:
                continue
        if not g["round"] and len(v) == 1:
            if (
                z["w"] > 4 * z["h"]
                or (not nearby and aux["strong"] < 5)
                or z["w"] > 2.25 * z["h"]
                and aux["strong"] < 5
            ):
                continue
        if power != aux["multiplier"] or z["power"] < 0.53 or aux["weight"] < 2.3 * aux["rival"]:
            continue
        if not (aux["strong"] >= 2 or (aux["support"] >= 6 and aux["confidence"] > 0.675 and z["n"] >= 5)):
            continue
        if power != 1 and (aux["strong"] < 4 or z["power"] < 0.63 or z["n"] < 3):
            if not (
                nearby
                and aux["confidence"] > 0.79
                and aux["support"] >= 6
                and z["n"] >= 4
                and z["power"] > 0.565
                and z["confidence"] > 0.46
            ):
                continue
        if z["confidence"] < 0.46 and aux["strong"] < 5:
            continue
        score = z["n"] + aux["strong"] * 0.85 + 2.0 * z["confidence"] + aux["confidence"]
        opts.append(
            dict(
                unit=v,
                scale=power,
                rank=score,
                centroid=z["xy"],
                h=z["h"],
                w=z["w"],
                support=z["n"],
                optical=aux["support"],
                strong=aux["strong"],
                confidence=aux["confidence"],
                at_unit=nearby,
                power_strength=z["power"],
            )
        )
    if not opts:
        return
    best = max(opts, key=lambda e: e["rank"])
    if any(
        (z["unit"], z["scale"]) != (best["unit"], best["scale"]) and z["rank"] > 0.55 * best["rank"]
        for z in opts
    ):
        return
    return best


def signals(g, d, f):
    z = g["points"]
    o = z[0]
    R = dist(o, z[1])
    if R < 22.0 or g["strength"] < 0.163 or g["spread"][1] > 0.038:
        return
    m = d["marks"]
    alt = m[1]
    # A coloured measurement hand may emerge from underneath a label.
    short = bool(
        f
        and f["ink"] == "red"
        and g["signals"][6] > 0.78
        and f["aligned"] > 0.47
        and f["support"] > 0.51
        and min(f["coverage"][-2:]) > 0.84
        and f["contrast"] > 10
        and f["offset"] < 0.014
        and f["angular_change"] < 4.0
    )
    broken = bool(f and f.get("broken"))
    if not (broken or shaft_line.supported(f) or short):
        return
    if not (g["support"][1] >= 3 or g["spread"][1] < 0.01 and g["probs"][1] > 0.24):
        return
    if f["offset"] > 0.018 and f["ink"] in ("red", "blue") and g["signals"][6] < 0.33 and not g["round"]:
        return
    aim = z[1].copy()
    if not broken and f["angular_change"] < 4.9 and f["offset"] < 0.015:
        aim = 0.29 * aim + 0.71 * f["crossing"]
    dim = bool(
        not broken
        and g["round"]
        and not shaft_line.strong(f)
        and g["strength"] > 0.43
        and g["signals"][7] > 0.65
        and f["ink"] == "black"
        and f["aligned"] > 0.76
        and f["contrast"] > 15
        and f["angular_change"] < 2.6
        and f["spread"] < 0.0029
        and f["offset"] < 0.009
        and alt
        and alt["support"] >= 5
        and alt["spread"] < 0.038
        and dist(alt["xy"], aim) < 0.038 * R
        and g["spread"][1] < 0.013
        and g["probs"][1] > 0.6
    )
    secondary = bool(
        dim or alt and alt["support"] >= 3 and alt["spread"] < 0.027 and dist(alt["xy"], aim) < 0.089 * R
    )
    tight = bool(secondary and dist(alt["xy"], aim) < 0.053 * R)
    if not secondary and not (
        g["round"] and g["strength"] > 0.305 and g["probs"][0] > 0.62 and shaft_line.strong(f)
    ):
        return
    if f["offset"] > 0.021 and not tight:
        return
    if g["round"] and g["spread"][0] > 0.03:
        return
    if dist(z[1], z[3]) < 0.16 * R:
        return
    direction = angle(aim - o)

    # Treat common principal points only as arithmetic pivots. The observed
    # crossing is used directly for contact when the hub is ambiguous.
    def coord(v):
        return diff(angle(v - o) - direction)

    edges = [None, None]
    for i in (0, 1):
        p = m[2 + i]
        if p and p["support"] >= 3 and p["spread"] < 0.032 and 0.51 < dist(o, p["xy"]) / R < 1.94:
            edges[i] = coord(p["xy"])
        elif g["probs"][4 + i] > 0.51 and g["spread"][4 + i] < 0.023:
            edges[i] = coord(z[4 + i])
    # An occluded zero may still have a separately detected zero tick.
    # Do not promote it to an endpoint without a second edge observation.
    if g["round"] and g["probs"][22] > 0.31 and g["spread"][22] < 0.012 and dist(aim, z[22]) < 0.047 * R:
        for i in (0, 1):
            if edges[i] is None and dist(z[4 + i], z[22]) < 0.048 * R and g["probs"][4 + i] > 0.19:
                edges[i] = coord(z[22])
    return dict(
        radius=R,
        side=g["side"],
        pivot=o,
        tip=aim,
        direction=direction,
        edges=edges,
        agree=secondary,
        tight=tight,
        short=short,
        verified=not broken and shaft_line.strong(f),
        broken=broken,
        dim=dim,
        face=g["round"],
        strength=g["strength"],
        ink=f["ink"],
        relative_offset=f["offset"],
        contrast=f["contrast"],
        aligned=f["aligned"],
        line=f,
    )


def ring(g, d, s):
    R = s["radius"]
    c = s["pivot"]
    nodes = []
    weak = []
    for z in d["rows"]:
        if z["unit"] or z["verified"] < 2 or z["support"] < 3 or z["spread"] > 0.032:
            continue
        rad = dist(c, z["tick"]) / R
        if not 0.633 < rad < 1.504:
            continue
        deg = diff(angle(z["tick"] - c) - s["direction"])
        transfer = dist(z["xy"], z["tick"]) / R
        if transfer > 0.77 or transfer < 0.015:
            continue
        p = printed(z)
        weak.append(dict(x=deg, r=rad, src=z))
        if not p:
            continue
        p.update(x=deg, r=rad)
        nodes.append(p)
    result = []
    for node in sorted(nodes, key=lambda z: (-z["grade"], -z["src"]["verified"], -z["src"]["score"])):
        close = [
            p for p in result if abs(diff(node["x"] - p["x"])) < 2.36 and abs(p["r"] - node["r"]) < 0.145
        ]
        if not close:
            result.append(node)
        elif close[0]["value"] == node["value"]:
            if dist(close[0]["src"]["xy"], node["src"]["xy"]) > 0.06 * R:
                close[0]["repeated"] = True
        elif close[0]["grade"] >= 3 and node["grade"] >= 3:
            close[0]["ambiguous"] = True
    return [z for z in result if not z.get("ambiguous")], weak


def ordered(nodes, s):
    # Unwrap about the *printed* start. With no reliable start, consider
    # only local observations around the moving hand and never close the gap.
    a, b = s["edges"]
    if a is not None and b is not None and 32.0 < (b - a) % 360.0 < 332.0:
        sweep = (b - a) % 360.0
        left = -((-a) % 360.0)
        if left < -350.0:
            left += 360.0
        if left + sweep >= -8.0 and left < 8.0:

            def to_x(x):
                return left - 6.0 + (x - left + 6.0) % 360.0

            return sorted(
                (
                    dict(z, x=to_x(z["x"]))
                    for z in nodes
                    if left - 6.0 <= to_x(z["x"]) <= left + sweep + 6.0
                ),
                key=lambda z: z["x"],
            )
    return sorted([z for z in nodes if abs(z["x"]) < 164.0], key=lambda v: v["x"])


def monotone(nodes):
    # Longest well-supported monotone sequence; allow unequal tick spacing,
    # a missing major label and a final compressed over-range band.
    best = []
    vote = 0
    for direction in (-1, 1):
        stack = []
        for j, v in enumerate(nodes):
            w = v["grade"] + 0.6 + 0.26 * (v["src"]["verified"] >= 5)
            items = [(w, [v])]
            for score, chain in stack:
                u = chain[-1]
                dx = v["x"] - u["x"]
                dy = (v["value"] - u["value"]) * direction
                if dx < 2.65 or dy <= 0 or not 0.57 < u["r"] / v["r"] < 1.76:
                    continue
                if len(chain) > 1:
                    old = chain[-2]
                    ratio = (dy / dx) / ((u["value"] - old["value"]) * direction / (u["x"] - old["x"]))
                    if not 0.067 < ratio < 15.0:
                        continue
                    pen = min(2.2, 0.73 * abs(math.log(ratio)))
                else:
                    pen = 0.0
                if dx > 137:
                    pen += 2.4
                items.append((score + w - pen, chain + [v]))
            row = max(items, key=lambda z: z[0])
            stack.append(row)
            if row[0] > vote:
                vote, best = row
    return best


def axis_contact(s, g, d, nodes, weak):
    # A scale with paired equal magnitudes on both sides can be centre-zero.
    # This does not determine which side is positive. Read the centre only
    # when a printed zero or a zero mark is confirmed at the crossing.
    left = [b for b in nodes if b["x"] < -8 and b["grade"] >= 2 and b["value"] != 0]
    right = [b for b in nodes if b["x"] > 8 and b["grade"] >= 2 and b["value"] != 0]
    near = [
        z
        for z in weak
        if abs(z["x"]) < 3.9
        and 0.8 < z["r"] < 1.2
        and (z["src"]["text"] in ("0", "0.0") or z["src"].get("optical", {}).get("text") in ("0", "0.0"))
    ]
    if not near or not s["verified"] or not s["agree"] or not (left and right):
        return
    a = max(left, key=lambda q: q["x"])
    b = min(right, key=lambda q: q["x"])
    if (
        a["value"] != b["value"]
        or not 0.64 < abs(a["x"] / b["x"]) < 1.58
        or min(a["grade"], b["grade"]) < 2
    ):
        return
    middle = min(near, key=lambda v: abs(v["x"]))
    if abs(middle["x"]) > min(2.65, 0.081 * min(-a["x"], b["x"])):
        return
    return dict(
        value=0.0,
        mode="printed_centre_zero",
        bounds=[a, b],
        span=2 * abs(a["value"]),
        contact=True,
        gap=abs(middle["x"]),
        inferred=False,
        nonuniform=False,
        minimum=False,
    )


def covered_endpoint(g, d, s, nodes, weak):
    # A continuous, near-regular printed series, a physically observed edge,
    # and agreement with the shaft are required. Never invent an initial zero
    # just because the first readable label is positive.
    if not s["verified"] or s["strength"] < 0.32:
        return
    for idx, turn in enumerate((1, -1)):
        edge = s["edges"][idx]
        if edge is None or abs(edge) > 5.45:
            continue
        if not s["agree"] and not (
            s["face"]
            and g["signals"][1] > 0.84
            and s["ink"] == "black"
            and abs(edge) < 2.0
            and dist(g["points"][4 + idx], s["tip"]) / s["radius"] < 0.035
        ):
            continue
        seq = sorted(
            (
                dict(z, x=((z["x"] - edge) * turn) % 360.0)
                for z in nodes
                if z["grade"] >= 2 and 7.0 < ((z["x"] - edge) * turn) % 360.0 < 299.0
            ),
            key=lambda t: t["x"],
        )
        if len(seq) < 3:
            continue
        # Require a consistent step even when some indices are multiples.
        best = None
        for i, a in enumerate(seq[:-2]):
            if a["x"] > 114 or not a["value"]:
                continue
            for j in range(i + 1, min(i + 4, len(seq) - 1)):
                b = seq[j]
                if b["x"] - a["x"] < 7 or a["value"] * b["value"] <= 0:
                    continue
                factor = (b["value"] - a["value"]) / (b["x"] - a["x"])
                if factor * a["value"] <= 0:
                    continue
                slope = a["value"] / a["x"]
                if not 0.54 < factor / slope < 1.67:
                    continue
                keep = [
                    z
                    for z in seq
                    if z["value"] * slope > 0
                    and abs(z["x"] - z["value"] / slope) < max(5.0, 0.092 * z["x"])
                ]
                if len(keep) < 3:
                    continue
                sec = np.median([z["value"] / z["x"] for z in keep])
                keep = [
                    z
                    for z in seq
                    if z["value"] * sec > 0 and abs(z["x"] - z["value"] / sec) < max(4.8, 0.09 * z["x"])
                ]
                if len(keep) < 3:
                    continue
                if any(v["value"] * sec <= u["value"] * sec for u, v in zip(keep, keep[1:])):
                    continue
                err = np.array([t["x"] - t["value"] / sec for t in keep])
                if np.max(abs(err)) > 11.0 or np.mean(abs(err)) > 5.2:
                    continue
                stop = keep[-1]["x"]
                if stop < 61 or len(keep) < 4 and stop < 135:
                    continue
                if any(
                    v["grade"] >= 3
                    and 6.0 < v["x"] < stop - 3
                    and all(abs(v["x"] - u["x"]) > 4.4 for u in keep)
                    for v in seq
                ):
                    continue
                if best is None or len(keep) > len(best[0]):
                    best = (keep, sec)
        if best is None:
            continue
        good, rate = best
        at = [q for q in weak if abs(q["x"]) < 5.0 and 0.87 < q["r"] < 1.15]
        cue = any(
            q["src"]["text"] in ("0", "0.0", "-0", "-0.0") or q["src"].get("optical", {}).get("text") == "0"
            for q in at
        )
        centerline = (
            s["face"] and g["probs"][22] > 0.3 and dist(g["points"][22], s["tip"]) / s["radius"] < 0.083
        )
        if not (
            cue
            or centerline
            or (len(good) >= 4 and len(at) > 0 and abs(edge) < 2.0 and idx == 1 and rate < 0)
        ):
            continue
        if any(
            abs(v["x"]) < 5
            and v["grade"] >= 3
            and v["value"] != 0
            and abs(v["value"]) < 1.3 * max(abs(q["value"]) for q in good)
            for v in nodes
        ):
            continue
        if abs(edge) > max(1.8, 0.021 * good[-1]["x"]):
            continue
        return dict(
            value=0.0,
            mode="occluded_end_consistency",
            bounds=good,
            contact=True,
            span=max(abs(z["value"]) for z in good),
            gap=abs(edge),
            inferred=True,
            nonuniform=False,
            minimum=idx == 0,
        )


def between(chain, s):
    if len(chain) < 3:
        return
    step = np.diff([p["value"] for p in chain])
    gaps = np.diff([p["x"] for p in chain])
    slope = abs(step / gaps)
    nonuniform = max(slope) > 1.55 * min(slope)
    reliable = [z for z in chain if z["grade"] >= 2]
    regular = len(reliable) >= 3 and max(slope) < 1.36 * min(slope) and s["tight"] and s["verified"]
    if len(reliable) < 2 or len(chain) < 4 and sum(z["grade"] for z in chain) < 8 and not regular:
        return
    span = abs(chain[-1]["value"] - chain[0]["value"])
    j = min(range(len(chain)), key=lambda i: abs(chain[i]["x"]))
    point = chain[j]
    gap = abs(point["x"])
    left = chain[j - 1] if j else None
    right = chain[j + 1] if j + 1 < len(chain) else None
    edge = s["edges"][0 if j == 0 else 1]
    pitch = min(abs(b["x"] - point["x"]) for b in (left, right) if b is not None)
    end = j == 0 or j == len(chain) - 1
    edge_ok = bool(end and edge is not None and abs(diff(edge - point["x"])) < min(6.0, pitch * 0.32))
    if not s["agree"] and not (s["face"] and len(chain) >= 3 and s["verified"]):
        return
    if (
        not s["verified"]
        and not s["short"]
        and not (len(reliable) >= 4 and s["tight"] and s["strength"] > 0.37)
    ):
        return
    if s.get("dim") and (nonuniform or max(slope) > 1.35 * min(slope)):
        return
    # Snap only if the line and the printed mark coincide within localization
    # uncertainty. A nearby printed zero alone never nulls a visible deflection.
    tolerance = min(2.1, 0.113 * pitch)
    if end and edge_ok and point["grade"] >= 3 and s["tight"] and s["verified"] and not s["face"]:
        # Overlap between the measured ink strip and the end graduation.
        # Perpendicular uncertainty includes the width of both strokes.
        stroke = math.degrees(s["line"]["width"] * s["side"] / s["radius"])
        tolerance = max(tolerance, min(3.12, 0.211 * pitch, stroke * 0.61 + 1.3))
    if edge_ok and point["grade"] >= 3 and (point["x"] >= 0 if j == 0 else point["x"] <= 0):
        tolerance = min(4.4, 0.25 * pitch)
    if s["face"] and edge_ok and point["grade"] >= 3 and len(chain) >= 4:
        tolerance = max(tolerance, min(3.65, 0.092 * pitch))
    assume = bool(
        point["grade"] == 1
        and end
        and len(chain) >= 4
        and np.max(slope) / np.min(slope) < 1.49
        and point["src"]["optical"].get("support", 0) >= 4
        and gap < 1.9
    )
    if gap <= tolerance and (point["grade"] >= 2 or assume) and 0.815 < point["r"] < 1.197:
        if end and not edge_ok and (not s["tight"] or not s["verified"] or gap > 1.52):
            return
        if end and s["face"] and edge is not None and abs(diff(edge - point["x"])) > 6.0:
            return
        if assume and s["face"]:
            return
        if end and point["value"] == 0 and point["grade"] < 3 and not edge_ok:
            return
        if (
            not end
            and abs(point["value"]) > 0
            and point["grade"] < 3
            and not (len(reliable) > 2 and not nonuniform)
        ):
            return
        return dict(
            value=point["value"],
            bounds=chain,
            span=span,
            gap=gap,
            nonuniform=bool(nonuniform),
            mode="printed_tick_contact",
            inferred=assume,
            contact=True,
            minimum=bool(j == 0),
            near=j,
        )
    a, b = (point, right) if point["x"] < 0 else (left, point)
    if a is None or b is None or a["x"] > 0 or b["x"] < 0:
        return
    if any(not 0.69 < t["r"] < 1.38 for t in (a, b)):
        return
    if not s["agree"] and (len(chain) < 3 or nonuniform or s["strength"] < 0.30):
        return
    width = b["x"] - a["x"]
    if not 4.1 < width < 126:
        return
    if not s["tight"] and len(reliable) < 3:
        return
    if min(a["grade"], b["grade"]) < 2:
        if not (len(chain) >= 4 and len(reliable) >= 3 and np.max(slope) / np.min(slope) < 1.65):
            return
    boundaries = (a["value"], b["value"])
    if abs(boundaries[1] - boundaries[0]) > 0.69 * span and len(chain) > 3:
        return
    ratio = -a["x"] / width
    if s["strength"] < 0.29 and not (a["grade"] >= 3 and b["grade"] >= 3):
        return
    v = boundaries[0] + ratio * (boundaries[1] - boundaries[0])
    return dict(
        value=float(v),
        bounds=chain,
        span=span,
        gap=gap,
        nonuniform=bool(nonuniform),
        mode="adjacent_numbered_ticks",
        inferred=False,
        contact=False,
        minimum=False,
        local=[a, b],
        fraction=float(ratio),
    )


def evaluate(image, obj):
    g, d = obj["g"], obj["d"]
    f = shaft_line.fit(image, g)
    s = signals(g, d, f)
    if not s:
        tr = fine_ticks.interrupted(image, g, d)
        if tr:
            s = signals(g, d, tr)
    if not s:
        return
    nodes, weak = ring(g, d, s)
    u = unit_evidence(g, d, s["radius"])
    b = confirmed_contact(g, d, s, nodes, weak, u)
    if not b and s["broken"]:
        return
    if not b:
        b = axis_contact(s, g, d, nodes, weak)
    if not b:
        b = covered_endpoint(g, d, s, nodes, weak)
    if not b:
        b = stop_check(g, d, s, nodes, weak)
    if not b:
        b = between(monotone(ordered(nodes, s)), s)
    if not b:
        b = wrap_contact(s, nodes)
    if not b and s.get("dim"):
        b = faint_bracket(s, nodes)
    if not b:
        return
    seq = b["bounds"]
    val = b["value"]
    if not math.isfinite(val) or not math.isfinite(b["span"]) or b["span"] <= 0.0:
        return
    # A decimal/sign error can put a label orders of magnitude outside an
    # otherwise coherent scale. Do not use an anomalous interval as a bracket.
    if len(seq) > 2 and not b["inferred"]:
        step = np.diff([p["value"] for p in seq])
        span = np.diff([p["x"] for p in seq])
        slopes = abs(step / span)
        if not b["contact"]:
            n = seq.index(b["local"][0])
            other = np.delete(slopes, n)
            ratio = slopes[n] / np.median(other)
            if ratio > 4.9 or ratio < 0.19:
                return
            if max(slopes) > 6.35 * min(slopes) and (not u or min(t["grade"] for t in b["local"]) < 3):
                return
        elif b["value"] != 0 and max(slopes) > 6.35 * min(slopes):
            return
    weight = sum(n["grade"] for n in seq)
    rank = (
        0.83 * s["strength"]
        + 0.26 * s["tight"]
        + 0.16 * s["agree"]
        + 0.34 * s["verified"]
        + 0.19 * bool(u)
        + 0.032 * min(weight, 20)
        + 0.13 * b["contact"]
        - 0.16 * b["inferred"]
    )
    return dict(s=s, g=g, b=b, unit=u, weight=weight, quality=float(rank))


def same_face(a, b):
    x, y = a["s"], b["s"]
    r = max(x["radius"], y["radius"])
    if min(x["radius"], y["radius"]) < 0.45 * r:
        return False
    if dist(x["pivot"], y["pivot"]) < 0.335 * r:
        return True
    return dist(x["tip"], y["tip"]) < 0.206 * r and dist(x["line"]["mid"], y["line"]["mid"]) < 0.25 * r


def read(image, objects):
    options = [z for obj in objects if (z := evaluate(image, obj))]
    final = []
    for q in sorted(options, key=lambda z: -z["quality"]):
        if any(same_face(q, other) for other in final):
            continue
        alts = [v for v in options if q is not v and same_face(q, v) and v["quality"] > q["quality"] - 0.45]
        q["disagree"] = any(
            abs(q["b"]["value"] - v["b"]["value"]) > 0.07 * min(q["b"]["span"], v["b"]["span"])
            for v in alts
        )
        q["units_conflict"] = bool(
            q["unit"]
            and any(
                v["unit"] and any(v["unit"][k] != q["unit"][k] for k in ("unit", "scale")) for v in alts
            )
        )
        q["repeat"] = len(alts)
        final.append(q)
    return final


def stop_check(g, d, s, nodes, weak):
    """Full round scales with a visible stop and a partially occluded end.

    Three independent tests cover a faint zero, a covered regular progression
    and a separate red index with the actual hand at the opposite stop.
    """
    if not s["face"] or not s["verified"] or s["strength"] < 0.41:
        return
    c = s["pivot"]
    R = s["radius"]
    for idx, sign in enumerate((1, -1)):
        edge = s["edges"][idx]
        stop = d["marks"][2 + idx]
        if edge is None or abs(edge) > 4.5 or not stop or stop["support"] < 4 or stop["spread"] > 0.014:
            continue
        if dist(stop["xy"], s["tip"]) / R > 0.095:
            continue
        seq = monotone(ordered(nodes, s))
        if idx:
            seq = seq[::-1]
        seq = [z for z in seq if 8.0 < sign * z["x"] < 309.0 and z["grade"] >= 2]
        if len(seq) < 4 or seq[-1]["x"] * sign < 184.0 or seq[0]["x"] * sign > 112.0:
            continue
        x = np.array([z["x"] * sign for z in seq])
        v = np.array([z["value"] for z in seq])
        if not (np.all(np.diff(x) > 6) and np.all(v * v[0] > 0) and np.all(np.diff(abs(v)) > 0)):
            continue
        if any(abs(z["x"]) < 6 and z["grade"] >= 2 and z["value"] != 0 for z in nodes):
            continue
        slope = np.diff(v) / np.diff(x)
        near = any(
            abs(z["x"]) < 2.8
            and 0.9 < z["r"] < 1.1
            and z["src"]["verified"] >= 4
            and z["src"]["text"] in ("0", "0.0", "0.00", "-0", "-0.0")
            for z in weak
        )
        if not 0.52 < (v[0] / x[0]) / slope[0] < 1.86 or max(abs(slope)) > 1.8 * min(abs(slope)):
            continue
        confirmed = bool(
            s["tight"] and near and abs(edge) < 2.25 and x[0] < 82.0 and g["signals"][2 + idx] > 0.45
        )
        # A missing numeral by itself cannot establish a zero. Check that
        # the observed progression extrapolates to the physical stop.
        if not confirmed and s["tight"] and g["signals"][2 + idx] > 0.35:
            a, b = np.polyfit(v, x, 1)
            confirmed = bool(
                abs(b) < 1.54
                and np.max(abs(x - v * a - b)) < 1.77
                and x[-1] > 221.0
                and sum(z["grade"] >= 3 for z in seq) >= 3
                and np.mean(abs(v * a - x)) < 1.22
            )
        if not confirmed and not s["agree"] and s["ink"] == "black" and g["signals"][1] > 0.86:
            # Secondary mark is a preset, independently located as such.
            tip = d["marks"][1]
            confirmed = bool(
                tip
                and g["support"][23] >= 3
                and dist(tip["xy"], g["points"][23]) < 0.067 * R
                and dist(tip["xy"], s["tip"]) > 0.29 * R
                and dist(tip["xy"], seq[0]["position"]) < 0.074 * R
                and abs(edge) < 1.55
                and dist(g["points"][4 + idx], s["tip"]) / R < 0.034
                and x[0] < 48.0
                and abs(v[0]) <= 0.23 * abs(v[-1])
                and abs(v[0] / (v[1] - v[0]) - 1) < 0.1
                and any(abs(z["x"]) < 1.8 and z["src"]["verified"] >= 5 for z in weak)
            )
        if confirmed:
            return dict(
                value=0.0,
                mode="physical_stop_progression",
                bounds=seq,
                contact=True,
                gap=abs(edge),
                span=abs(float(v[-1])),
                inferred=True,
                nonuniform=False,
                minimum=idx == 0,
            )


def wrap_contact(s, nodes):
    """A scale wrapping through the negative x axis can lose one of its stops.

    Unwrap at the *visible* far end and ask whether a partially covered numeral
    at the crossing is supported by several independently read graduations.
    Do not assign the value of an extrapolated but unseen label.
    """
    if not (s["face"] and s["verified"] and s["tight"] and s["strength"] > 0.39):
        return
    near = [z for z in nodes if abs(z["x"]) < 1.75 and 0.89 < z["r"] < 1.12 and z["src"]["verified"] >= 5]
    if len(near) != 1:
        return
    end = near[0]
    optical = end["src"].get("optical") or {}
    if not (
        optical.get("strong", 0) >= 3 and optical.get("support", 0) >= 5 and optical["confidence"] > 0.8
    ):
        return
    if not text.NUM.fullmatch(optical.get("text", "")) or float(optical["text"]) != end["value"]:
        return
    for idx, turn in enumerate((1, -1)):
        far = s["edges"][idx]
        if far is None or not 180.0 < (-turn * far) % 360.0 < 319.0:
            continue
        other = s["edges"][1 - idx]
        if other is not None and abs(diff(other - far)) > 5.0 and abs(other) > 5.0:
            continue
        length = (-turn * far) % 360.0
        seq = [
            dict(z, x=(turn * (z["x"] - far) + 5.0) % 360.0 - 5.0)
            for z in nodes
            if z is not end and z["grade"] >= 2 and 0.77 < z["r"] < 1.27
        ]
        seq = monotone(sorted([z for z in seq if z["x"] < length - 8.0], key=lambda z: z["x"]))
        if len(seq) < 4 or abs(seq[0]["x"]) > 4 or seq[-1]["x"] < 0.66 * length:
            continue
        if sum(z["grade"] >= 3 for z in seq) < 3:
            continue
        xs = np.array([z["x"] for z in seq])
        vals = np.array([z["value"] for z in seq])
        m, b = np.polyfit(vals, xs, 1)
        if np.max(abs(vals * m + b - xs)) > 4.0 or abs(end["value"] * m + b - length) > 4.0:
            continue
        steps = np.diff(vals)
        if abs(end["value"] - vals[-1]) > 1.26 * np.median(abs(steps)):
            continue
        if (end["value"] - vals[-1]) * steps[0] <= 0:
            continue
        chain = [dict(z, x=turn * (z["x"] - length)) for z in seq] + [end]
        if idx:
            chain = chain[::-1]
        return dict(
            value=end["value"],
            bounds=chain,
            span=abs(end["value"] - vals[0]),
            gap=abs(end["x"]),
            nonuniform=False,
            mode="wrap_observed_contact",
            contact=True,
            inferred=True,
            minimum=bool(idx),
        )


def faint_bracket(s, nodes):
    """A dark face may have a faint shaft and a poorly located far endpoint.

    Permit only a direct interpolation inside a regularly spaced local arc.
    Every numeric endpoint must also appear in the enlarged local view.
    """
    seq = monotone(
        sorted(
            [
                z
                for z in nodes
                if z["grade"] >= 2
                and abs(z["x"]) <= 148.0
                and 0.69 < z["r"] < 1.32
                and z["src"]["optical"].get("strong", 0) >= 4
                and text.NUM.fullmatch(z["src"]["optical"].get("text", ""))
                and float(z["src"]["optical"]["text"]) == z["value"]
            ],
            key=lambda v: v["x"],
        )
    )
    if len(seq) < 4 or not seq[1]["x"] < 0 < seq[-2]["x"]:
        return
    if max(z["r"] for z in seq) > 1.2 * min(z["r"] for z in seq):
        return
    b = between(seq, s)
    if b and not b["contact"] and not b["nonuniform"]:
        return b


def confirmed_contact(g, d, s, nodes, weak, u):
    """Resolve a covered first tick using overlapping shaft and end landmarks.

    A compressed first interval is not suitable for backwards extrapolation.
    Even at a physical end we need the printed value. When the line is
    interrupted accept only dual OCR and a separate unit read.
    """
    if not (s["tight"] and (s["verified"] or s["broken"])):
        return
    if s["strength"] < 0.308 or g["probs"][1] < 0.525:
        return
    r = s["radius"]
    p = g["points"]
    tip = p[1]
    m = d["marks"]
    if not all(
        v and v["support"] >= 4 and v["spread"] < 0.019 and dist(v["xy"], tip) < 0.038 * r for v in m[1:3]
    ):
        return
    if g["probs"][4] < 0.42 or g["support"][4] < 3 or dist(p[4], tip) > 0.021 * r:
        return
    if dist(m[2]["xy"], m[1]["xy"]) > 0.033 * r:
        return
    if dist(s["tip"], tip) > 0.023 * r:
        return
    if s["edges"][0] is None or abs(s["edges"][0]) > 1.7:
        return
    chain = monotone(ordered(nodes, s))
    if len(chain) < 3:
        return
    first = chain[0]
    if abs(first["x"]) > 2.16 or abs(first["r"] - 1) > 0.065 or not (4.65 < chain[1]["x"] < 64.0):
        return
    if first["grade"] >= 3 and first["src"]["verified"] >= 4:
        if not s["broken"] and abs(first["x"]) < 1.1:
            return
        if s["broken"] and not (u and u["strong"] >= 4 and first["grade"] == 4):
            return
        if not s["broken"] and (
            len(chain) < 4
            or not u
            or first["x"] < 0
            or abs(s["edges"][0]) > 1.14
            or abs(first["x"]) > 0.37 * chain[1]["x"]
        ):
            return
        minimum = first["value"] == min(t["value"] for t in chain)
    elif (
        first["value"] == 0
        and s["verified"]
        and s["face"]
        and g["signals"][2] > 0.6
        and abs(first["x"]) < 1.45
        and g["probs"][22] > 0.45
        and g["support"][22] >= 4
        and dist(p[22], tip) < 0.037 * r
        and first["src"]["n"] >= 4
        and first["src"]["text"] == "0"
        and first["src"]["verified"] >= 5
        and len(chain) >= 5
        and chain[-1]["x"] > 151.0
    ):
        minimum = True
    else:
        return
    sound = [x for x in chain[1:] if x["grade"] >= 2]
    if len(sound) < 2:
        if not (
            s["broken"]
            and len(sound) == 1
            and len(chain) == 3
            and u
            and u["strong"] >= 5
            and first["grade"] == 4
            and sound[0]["grade"] == 4
            and abs(first["x"]) < 1.0
            and abs(2 * chain[1]["value"] - first["value"] - chain[2]["value"]) < 1e-6
            and 0.38 < (chain[1]["x"] - first["x"]) / (chain[2]["x"] - first["x"]) < 0.62
        ):
            return
    if any(abs(z["x"]) < 3.4 and z["grade"] >= 2 and z["value"] != first["value"] for z in nodes):
        return
    slopes = np.diff([x["value"] for x in chain]) / np.diff([x["x"] for x in chain])
    span = abs(chain[-1]["value"] - first["value"])
    return dict(
        value=first["value"],
        mode="interrupted_hand_at_printed_end" if s["broken"] else "aligned_printed_end",
        bounds=chain,
        span=span,
        gap=abs(first["x"]),
        contact=True,
        minimum=minimum,
        nonuniform=bool(max(abs(slopes)) > 1.55 * min(abs(slopes))),
        near=0,
        inferred=first["grade"] < 2,
    )
