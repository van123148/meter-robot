"""Optical recovery from a directed needle, physical ticks and printed words.
Each proposal is self-contained. Do not share a reading, unit or pose between dials.
"""

from collections import Counter
from itertools import combinations
from math import isfinite
import numpy as np
from . import numbered_arc as arc, shaft_line as line, arc_review as ar
from .instrument_scene import marker, location, valid_box, same, prior_readings
from .measurement_units import UNIT_QUANTITY, needs_review
from .panel_roles import result_pack
from . import imprint, radial_strokes

norm = np.linalg.norm


def numeric(text):
    if not isinstance(text, str) or not imprint.NUMBER.fullmatch(text):
        return
    v = float(text)
    if isfinite(v) and abs(v) <= 1.0e6:
        return v


def clean_axis(g):
    return (
        g["support"][1] >= 4
        and g["spread"][1] < 0.024
        and g["confidence"][1] > 0.61
        and g["strength"] > 2.7
        and g["peak"][1] > 0.023
        and g["elongation"][0] < 0.09
    )


def axis(image, g, d):
    if not clean_axis(g):
        return
    o, h, first, last, mid = g["points"]
    size = g["side"]
    R = norm(h - o)
    if not 0.164 * size < R < 0.966 * size or R < 19:
        return
    if g["support"][0] < 3 or g["spread"][0] > 0.088 or g["confidence"][0] < 0.51:
        return
    if g["support"][4] < 3 or g["spread"][4] > 0.054:
        return
    if not 0.17 < norm(h - mid) / R < 0.79 or not 0.15 < norm(mid - o) / R < 0.86:
        return
    dot = lambda v: float(v @ (h - o) / (max(1.0e-6, norm(v)) * R))
    if norm(g["field"]) < 0.78 or dot(g["field"]) < 0.943 or dot(h - mid) < 0.963:
        return
    if dot(g["axis"]) < 0.875 or norm(g["axis"]) < 0.66:
        return
    wh = np.array(image.shape[1::-1])
    if not marker(g["box"], ar.npt(mid, wh), 0.20) or not marker(g["box"], ar.npt(h, wh), 0.163):
        return
    active = d["marks"][1]
    if (
        not active
        or active["support"] < 3
        or active["spread"] > 0.029
        or norm(h - active["xy"]) > 0.115 * R
    ):
        return
    f = line.fit(image, dict(points=[o, h, h, mid], side=size, round=False, signals=[0.5] * 10))
    if not line.supported(f):
        return
    if not line.strong(f) and (
        dot(g["field"]) < 0.98 or f["aligned"] < 0.5 or f["contrast"] < 16 or f["angular_change"] > 4.3
    ):
        return
    if norm(h - active["xy"]) > 0.062 * R and not line.strong(f):
        return
    tip = 0.39 * h + 0.18 * active["xy"] + 0.43 * f["crossing"]
    v = tip - o

    def rel(point):
        return float(arc.diff(arc.angle(point - o) - arc.angle(v)))

    def xy(p):
        return float(norm(p - o) / R)

    edges = []
    for i, x in enumerate((first, last)):
        a = d["marks"][i + 2]
        ok = g["spread"][i + 2] < 0.035 and g["support"][i + 2] >= 3 and 0.58 < xy(x) < 1.63
        ok2 = a and a["support"] >= 3 and a["spread"] < 0.031 and 0.57 < xy(a["xy"]) < 1.63
        agree = ok and ok2 and norm(a["xy"] - x) < 0.137 * R
        if ok or ok2:
            point = (x + a["xy"]) / 2 if agree else (x if ok else a["xy"])
            edges.append(dict(x=rel(point), xy=point, paired=bool(agree), forward=bool(ok)))
    return dict(
        pivot=o,
        tip=tip,
        radius=R,
        rel=rel,
        radial=xy,
        f=f,
        edges=edges,
        strong=line.strong(f),
        axis=float(dot(g["field"])),
        heading=arc.angle(v),
        width=size,
    )


def unit(g, s, d):
    labels = []
    for t in d["rows"]:
        if not t["unit"] or t["support"] < 3 or t["score"] < 0.356 or t["n"] < 2:
            continue
        if s["radial"](t["xy"]) > 1.61 or t["w"] > 1.16 * s["radius"]:
            continue
        ip = t.get("imprint") or {}
        op = t.get("optical") or {}
        if t["multiplier"] != 1 or op.get("multiplier", 1) != 1 or t["power"] < 0.48:
            continue
        votes = Counter()
        if t["n"] >= 3 and t["confidence"] > 0.56:
            votes[t["text"]] += 1
        if op.get("strong", 0) >= 2 and op.get("support", 0) >= 4:
            votes[op["text"]] += 1
        if ip.get("unit_strong", 0) >= 4 and ip.get("unit_share", 0) > 0.75:
            votes[ip["unit"]] += 1
        if not votes:
            continue
        k, j = votes.most_common(1)[0]
        if j < 2 or UNIT_QUANTITY.get(k) not in ("current", "voltage", "pressure"):
            continue
        if (
            t["text"] != k
            and t["confidence"] > 0.9
            and UNIT_QUANTITY.get(t["text"]) == UNIT_QUANTITY.get(k)
        ):
            continue
        if j < 3 and t["n"] < 4 and ip.get("unit_strong", 0) < 6:
            continue
        labels.append((j, k, t))
    if not labels:
        return
    n, k, t = max(labels, key=lambda y: y[0])
    if any(u != k for m, u, r in labels):
        return
    return dict(unit=k, xy=t["xy"], w=t["w"], h=t["h"], votes=n)


def votes(t):
    ip = t.get("imprint") or {}
    op = t.get("optical") or {}
    a = numeric(t["text"])
    b = numeric(op.get("text"))
    c = numeric(ip.get("text")) if ip.get("kind") == "#" else None
    scores = Counter()
    seen = Counter()
    if a is not None and t["n"] >= 1 and t["confidence"] > 0.34:
        scores[a] += 0.4 + min(t["n"], 6) * 0.21 + 1.54 * t["confidence"]
        seen[a] += 1
    if b is not None and op.get("support", 0) >= 3:
        scores[b] += 0.5 + 0.18 * op.get("strong", 0) + 0.91 * op.get("confidence", 0.0)
        seen[b] += 1
    if c is not None and ip.get("support", 0) >= 2:
        scores[c] += 0.54 + 0.23 * ip["support"] + 0.36 * ip["share"]
        seen[c] += 1
    return scores, seen


def nodes(g, s, d):
    cand = []
    for t in d["rows"]:
        if t["unit"] or t["support"] < 3 or t["verified"] < 2 or t["score"] < 0.34 or t["spread"] > 0.026:
            continue
        p = t["tick"]
        if not 0.6 < s["radial"](p) < 1.58 or norm(p - t["xy"]) > 0.417 * s["radius"]:
            continue
        scores, seen = votes(t)
        if not scores:
            continue
        x = s["rel"](p)
        cand.append(dict(x=x, tick=p, scores=scores, seen=seen, t=t))
    result = []
    for v in sorted(cand, key=lambda z: -max(z["scores"].values())):
        if any(abs(arc.diff(v["x"] - q["x"])) < 3.55 for q in result):
            continue
        result.append(v)
    return sorted(result, key=lambda z: z["x"])


def peak(t):
    return t["scores"].most_common(1)[0]


def credible(t):
    x, v = peak(t)
    return v >= 3.95 and t["seen"][x] >= 2


def marker_value(t, value=None):
    if value is None:
        value = peak(t)[0]
    return dict(
        x=t["x"],
        value=float(value),
        position=t["tick"],
        support=t["seen"][value],
        score=round(t["scores"][value], 2),
        text=t["t"]["text"],
    )


def output(method, value, used, inferred=False, **kwargs):
    if not used or not isfinite(value):
        return
    return dict(value=float(value), used=used, inferred=inferred, method=method, **kwargs)


def regular(pts):
    if len(pts) < 3:
        return False
    v = np.array([p["value"] for p in pts])
    x = np.array([p["x"] for p in pts])
    dv = np.diff(v)
    da = np.abs(np.diff(x))
    if (dv <= 0.0).any() or min(da) < 5.0:
        return False
    return bool(max(dv) < 1.12 * min(dv) and max(da) < 2.34 * min(da))


def endpoint(s, marks, u):
    """Confirm physical contact before interpreting the first visible tick.
    A reliable nonzero caption has precedence over every inferred sequence.
    """
    if not marks or len(s["edges"]) != 2:
        return
    e, other = sorted(s["edges"], key=lambda p: abs(p["x"]))
    if abs(e["x"]) > 3.33 or abs(other["x"]) < 48.0 or not e["forward"]:
        return
    if not e["paired"] and abs(e["x"]) > 1.33:
        return
    near = [z for z in marks if abs(z["x"]) < 4.8 and norm(z["tick"] - e["xy"]) < 0.122 * s["radius"]]
    target = min(near, key=lambda z: abs(z["x"] - e["x"]), default=None)
    side = np.sign(other["x"])
    following = sorted(
        [
            t
            for t in marks
            if 6.2 < side * t["x"] < abs(other["x"]) + 6.2
            and t["t"]["support"] >= 4
            and (
                t["t"]["verified"] >= 3
                or t["t"]["verified"] >= 2
                and credible(t)
                and peak(t)[1] > 6.0
                and t["t"]["spread"] < 0.021
            )
        ],
        key=lambda z: abs(z["x"]),
    )
    trusted = [marker_value(t) for t in following if credible(t) and peak(t)[0] > 0]
    if any(credible(t) and peak(t)[0] <= 0 for t in following):
        return
    if target:
        v, strength = peak(target)
        if v != 0 and (credible(target) or strength >= 3.12 and target["t"]["confidence"] > 0.63):
            return
        printed = target["scores"][0.0] > 0.95 and target["t"]["n"] >= 2
        if (
            printed
            and u
            and len(trusted) >= 2
            and trusted[1]["value"] > trusted[0]["value"]
            and (s["strong"] or len(trusted) >= 4)
        ):
            return output(
                "visible_end_contact", 0.0, [marker_value(target, 0.0)] + trusted, False, end_offset=e["x"]
            )
        if (
            printed
            and s["strong"]
            and target["seen"][0.0] >= 2
            and len(following) >= 4
            and abs(target["x"]) < 1.8
        ):
            vals = [numeric(t["t"]["text"]) for t in following]
            if (
                all(v is not None for v in vals)
                and np.min(np.diff(vals)) > 0
                and max(np.diff(vals)) < 1.18 * min(np.diff(vals))
            ):
                if all(not credible(t) or peak(t)[0] == v for t, v in zip(following, vals)):
                    return output(
                        "monotone_end_mark",
                        0.0,
                        [marker_value(target, 0.0)] + [marker_value(t, v) for t, v in zip(following, vals)],
                    )
        if abs(target["x"]) > 2.09 or target["t"]["confidence"] > 0.73:
            return
    if not u or not s["strong"] or not e["paired"] or abs(e["x"]) > 2.77:
        return
    if not other["paired"] or len(following) < (3 if target else 4):
        return
    if len(trusted) < max(2, len(following) - 1):
        return
    pts = [marker_value(t) for t in following]
    if min(v["score"] for v in pts) < 2.34 or abs(pts[-1]["x"] - other["x"]) > 3.4:
        return
    if abs(e["x"]) > 0.145 * abs(pts[0]["x"]) or abs(pts[0]["x"]) > 36.0:
        return
    if not regular([dict(x=e["x"], value=0.0)] + pts):
        return
    return output("covered_tick_progression", 0.0, pts, True, end_offset=e["x"], step=pts[0]["value"])


def graticule(s, marks, u):
    """Solve step and intercept from actual printed candidates for a regular run.
    Local interpolation can use two confirmed anchors. Extrapolating to a
    missing end needs two geometric confirmations plus a verified progression.
    """
    if not u or len(marks) < 4:
        return
    m = [q for q in marks if q["t"]["support"] >= 4 and q["t"]["verified"] >= 3]
    if len(m) < 4 or len(m) > 12:
        return
    options = {}
    for length in range(4, len(m) + 1):
        for off in range(len(m) + 1 - length):
            pts = m[off : off + length]
            xs = np.array([q["x"] for q in pts])
            spacing = np.diff(xs)
            if min(spacing) < 6.5 or max(spacing) > 1.35 * min(spacing):
                continue
            if xs[0] > 0.115 * min(spacing) or xs[-1] < -0.115 * min(spacing):
                continue
            if max(abs(xs - np.linspace(xs[0], xs[-1], len(xs)))) > 0.20 * np.mean(spacing):
                continue
            for i, j in combinations(range(length), 2):
                if j - i < 2:
                    continue
                for va, sa in pts[i]["scores"].items():
                    if sa < 1.16:
                        continue
                    for vb, sb in pts[j]["scores"].items():
                        if sb < 1.16 or va == vb:
                            continue
                        slope = round((vb - va) / (j - i), 9)
                        values = np.round(va + (np.arange(length) - i) * slope, 8)
                        if slope == 0 or min(values) < 0:
                            continue
                        matches = [
                            marker_value(k, v)
                            for k, v in zip(pts, values)
                            if k["scores"].get(v, 0.0) >= 1.13
                        ]
                        if len(matches) < 3 or len(matches) < length * 0.42:
                            continue
                        if any(
                            credible(t) and peak(t)[0] != v and t["scores"].get(v, 0) < 3.4
                            for t, v in zip(pts, values)
                        ):
                            continue
                        if matches[-1]["x"] - matches[0]["x"] < 1.85 * np.mean(spacing):
                            continue
                        if not any(z["score"] > 2.46 for z in matches):
                            continue
                        if sum(z["score"] for z in matches) < 6.04:
                            continue
                        if min(q["t"]["verified"] for q in pts) < 4 and not all(
                            z["support"] >= 2 for z in matches
                        ):
                            continue
                        k = int(np.argmin(abs(xs)))
                        pred = values[k]
                        if abs(xs[k]) > 0.107 * min(spacing):
                            if not xs[0] < 0 < xs[-1]:
                                continue
                            pred = float(np.interp(0.0, xs, values))
                        maximum = max(abs(slope), max(values) - min(values))
                        inside = (
                            min(v["value"] for v in matches) <= pred <= max(v["value"] for v in matches)
                        )
                        edges = s["edges"]
                        if not inside:
                            if len(edges) != 2 or not s["strong"] or not all(p["paired"] for p in edges):
                                continue
                            if not (
                                abs(xs[k]) < 1.1
                                and k in (0, length - 1)
                                and min(abs(v["x"]) for v in edges) < 1.1
                                and pred == 0
                                and len(matches) >= 3
                            ):
                                continue
                            if (
                                max(
                                    abs(min(xs) - min(v["x"] for v in edges)),
                                    abs(max(xs) - max(v["x"] for v in edges)),
                                )
                                > 3.0
                            ):
                                continue
                            if credible(pts[k]) or max(z["score"] for z in matches) < 2.5:
                                continue
                        if not s["strong"] and not (
                            min(q["t"]["verified"] for q in pts) >= 6
                            and len(pts) >= 6
                            and max(spacing) < 1.11 * min(spacing)
                            and len(edges) == 2
                            and all(p["paired"] for p in edges)
                        ):
                            continue
                        strength = sum(min(z["score"], 5.0) + 0.7 for z in matches)
                        options[off, length, slope, float(values[0])] = (
                            strength,
                            pred,
                            matches,
                            not inside,
                            maximum,
                            slope,
                        )
    if not options:
        return
    order = sorted(options.values(), key=lambda z: -z[0])
    strength, pred, matches, out, span, step = order[0]
    if any(b > 0.74 * strength and abs(pred - a) > 0.042 * span for b, a, *_ in order[1:]):
        return
    return output("spaced_printed_run", pred, matches, True, step=float(step), stop=bool(out))


def contact_or_between(s, marks, u):
    if not s["strong"] or len(marks) < 2:
        return
    pts = [
        t
        for t in marks
        if t["t"]["support"] >= 4
        and t["t"]["verified"] >= 3
        and (
            t["t"]["spread"] < 0.018
            or t["t"]["verified"] >= 4
            and peak(t)[1] > 7.5
            and any(e["paired"] and norm(e["xy"] - t["tick"]) < 0.055 * s["radius"] for e in s["edges"])
        )
        and abs(t["x"]) < 152.0
    ]
    if not pts:
        return
    center = min(pts, key=lambda t: abs(t["x"]))
    if abs(center["x"]) <= 2.04:
        left = sorted([z for z in pts if z["x"] < center["x"] - 6], key=lambda v: -v["x"])
        right = sorted([z for z in pts if z["x"] > center["x"] + 6], key=lambda v: v["x"])
        if left and right and min(center["x"] - left[0]["x"], right[0]["x"] - center["x"]) >= 16.0:
            a = left[0]
            b = right[0]
            if credible(a) and credible(b):
                v = (peak(a)[0] + peak(b)[0]) * 0.5
                if v > 0 and center["scores"].get(v, 0) >= 2.63 and peak(a)[0] != peak(b)[0] and u:
                    if not credible(center) or peak(center)[0] == v:
                        return output(
                            "supported_local_numeral",
                            v,
                            [marker_value(a), marker_value(center, v), marker_value(b)],
                        )
        if credible(center) and abs(center["x"]) < 1.02 and peak(center)[0] != 0 and len(pts) >= 4:
            for side in (left, right):
                if len(side) < 2:
                    continue
                h, k = side[:2]
                if abs(abs((center["x"] - h["x"]) / (h["x"] - k["x"])) - 1.0) > 0.15:
                    continue
                v = peak(center)[0]
                for z in h["scores"]:
                    nxt = round(2 * z - v, 8)
                    if (
                        z <= 0
                        or nxt <= 0
                        or z == v
                        or h["scores"][z] < 1.6
                        or k["scores"].get(nxt, 0) < 2.7
                    ):
                        continue
                    if credible(k) and peak(k)[0] != nxt:
                        continue
                    if credible(h) and peak(h)[0] != z:
                        continue
                    return output(
                        "aligned_mark_contact",
                        v,
                        [marker_value(center, v), marker_value(h, z), marker_value(k, nxt)],
                    )
    if not u or u["votes"] < 3 or len(s["edges"]) < 2:
        return
    seq = [z for z in pts if credible(z) and peak(z)[1] >= 6.41]
    if len(seq) < 2 or not all(e["paired"] for e in s["edges"]):
        return
    # A narrow pair bracketing the pointer on a long sweep can be enough.
    for a, b in zip(seq, seq[1:]):
        span = b["x"] - a["x"]
        if not a["x"] < 0 < b["x"] or not 15.0 < span < 98.0:
            continue
        if any(a["x"] < t["x"] < b["x"] for t in pts):
            continue
        x, y = peak(a)[0], peak(b)[0]
        if min(x, y) <= 0 or max(x, y) > 2.67 * min(x, y) or x == y:
            continue
        full = abs(s["edges"][1]["x"] - s["edges"][0]["x"])
        if full < 1.86 * span or full < 120 or full > 302:
            continue
        if abs(s["radial"](a["tick"]) - s["radial"](b["tick"])) > 0.335:
            continue
        if max(abs(q["x"]) for q in s["edges"]) < span:
            continue
        if (
            min(abs(a["x"] - e["x"]) for e in s["edges"]) > 3.4
            and min(abs(b["x"] - e["x"]) for e in s["edges"]) > 3.4
        ):
            continue
        fraction = -a["x"] / span
        if not 0.035 < fraction < 0.965:
            continue
        return output(
            "two_verified_graduations",
            x + (y - x) * fraction,
            [marker_value(a), marker_value(b)],
            fraction=float(fraction),
        )


def same_print(g, s, others, expected):
    """Another crop of the identical shaft can corroborate a curved caption."""
    if not expected:
        return
    for z in others:
        h = z["g"]
        if not clean_axis(h) or norm(h["points"][1] - s["tip"]) > 0.061 * s["radius"]:
            continue
        if norm(h["points"][0] - s["pivot"]) > 0.39 * s["radius"]:
            continue
        if np.dot(g["field"], h["field"]) < 0.91:
            continue
        u = unit(h, s, z["d"])
        if u and u["unit"] == expected and s["radial"](u["xy"]) < 1.45:
            return u


def off_face(v, s, wh, box):
    xy = v.get("bracket_numerals_xy")
    pivot = v.get("pivot_xy_normalized")
    if not xy or len(xy) != 2 or not pivot:
        return False
    if np.asarray(xy).shape != (2, 2) or not np.isfinite(xy).all():
        return False
    near, far = sorted(s["radial"](wh * t) for t in xy)
    # One word on the bounded dial, the other well outside it, and a
    # legacy pivot inconsistent with the visible shaft and its two flanks.
    return bool(
        near < 1.22
        and far > 1.51
        and s["radial"](wh * pivot) > 0.79
        and valid_box(box)
        and sum(marker(box, t, 0.065) for t in xy) == 1
        and not marker(box, pivot, 0.025)
        and np.linalg.norm(np.subtract(*xy) * wh) > 1.85 * s["radius"]
    )


def proposal(image, g, d, old=None, others=(), folder=None, expired=lambda: False):
    s = axis(image, g, d)
    if not s:
        return
    u = unit(g, s, d)
    a = nodes(g, s, d)
    ans = endpoint(s, a, u) or contact_or_between(s, a, u) or graticule(s, a, u)
    prior = old or {}
    if not ans and prior.get("read_path") == "local_angular_bracket" and u and s["strong"]:
        ans = radial_strokes.wrapped_endpoint(image, s, [marker_value(t) for t in a], u)
    if (
        not u
        and folder is not None
        and s["strong"]
        and s["f"]["ink"] in ("red", "white")
        and prior.get("status") == "unreadable"
        and sum(credible(v) for v in a) >= 3
    ):
        text = radial_strokes.red_units(image, s, folder, expired)
        if text:
            cap, *band = text
            guess = graticule(s, a, cap)
            if not guess:
                marks = [marker_value(t) for t in a if t["t"]["support"] >= 4 and t["t"]["verified"] >= 3]
                guess = radial_strokes.minor_stop(s, marks, *band)
            if guess:
                u = cap
                ans = guess
    if prior and (not ans or prior.get("value") is not None):
        result = radial_strokes.inspect(image, g, s, prior, folder, expired)
        if result:
            fit, suffix = result
            if fit["method"] == "signed_endpoints_and_central_tick":
                suffix = u or same_print(g, s, others, prior.get("observed_unit"))
            if u and suffix and u["unit"] != suffix["unit"]:
                return
            if fit["method"] == "recount_visible_subdivisions" or suffix:
                ans = fit
                u = suffix or u
    if not ans:
        return
    if not u and ans["method"] not in (
        "aligned_mark_contact",
        "monotone_end_mark",
        "recount_visible_subdivisions",
    ):
        return
    quality = (
        1.75 * s["strong"]
        + 0.75 * bool(u)
        + 0.20 * (u or {}).get("votes", 0)
        + 0.33 * sum(v["paired"] for v in s["edges"])
    )
    quality += 0.20 * min(4, len(ans["used"])) + 0.20 * g["proposal_score"] - 0.58 * ans["inferred"]
    return dict(s=s, g=g, b=ans, unit=u, quality=float(quality))


def pack(q, wh, prior=None):
    g = q["g"]
    s = q["s"]
    b = q["b"]
    u = q["unit"]
    quantity = UNIT_QUANTITY.get(u["unit"]) if u else None
    kind = {"current": "ammeter", "voltage": "voltmeter", "pressure": "pressure_gauge"}.get(
        quantity, "pointer_unspecified"
    )
    coords = b["used"]
    v = b["value"]
    raw = [m["value"] for m in coords]
    ev = dict(
        method=b["method"],
        contact_inferred=bool(b["inferred"]),
        shaft_ink=s["f"]["ink"],
        aligned=round(float(s["f"]["aligned"]), 3),
        axis_cosine=round(s["axis"], 4),
        mid=ar.npt(s["f"]["mid"], wh),
        views=int(g["support"][1]),
        observed_ends=[
            dict(xy=ar.npt(e["xy"], wh), angle=round(e["x"], 2), paired=e["paired"]) for e in s["edges"]
        ],
        marks=[
            dict(
                tick=ar.npt(t["position"], wh),
                angle=round(t["x"], 2),
                value=t["value"],
                votes=int(t["support"]),
                text=t["text"],
            )
            for t in coords
        ],
    )
    if b.get("bracket"):
        ev["closest_strokes"] = [dict(xy=ar.npt(m["position"], wh), value=m["value"]) for m in b["bracket"]]
        for a, t in zip(ev["marks"], coords):
            if t.get("numeral") is not None:
                a["numeral"] = ar.npt(t["numeral"], wh)
    for field in ("step", "fraction", "end_offset", "stop"):
        if field in b:
            ev[field] = b[field]
    if prior:
        ev.update(
            previous_path=prior.get("read_path"),
            previous_value=prior.get("value"),
            previous_unit=prior.get("unit"),
        )
    box = g["box"]
    if g["proposed"] in ("circle", "frame") or g["side"] > 3.2 * s["radius"] and s["radius"] > 110:
        pts = np.vstack([s["pivot"], s["tip"]] + [m["position"] for m in coords])
        lo = pts.min(0)
        hi = pts.max(0)
        box = ar.rectangle((lo + hi) * 0.5, (hi - lo) * 0.5 + 0.33 * s["radius"], wh)
    result = dict(
        kind="pointer",
        status="candidate",
        read_path="directed_shaft_and_ticks",
        geometry_method=b["method"],
        bbox=box,
        printed_value=v,
        value=v,
        unit=u["unit"] if u else None,
        quantity=quantity,
        instrument_type=kind,
        alarm=None,
        multiplier=1.0,
        anchor_values=raw,
        observed_scale_interval=[min(raw + [v]), max(raw + [v])],
        pivot_xy_normalized=ar.npt(s["pivot"], wh),
        tip_xy_normalized=ar.npt(s["tip"], wh),
        shaft_evidence=ev,
        reading_basis="with_unit" if u else "numeric_only",
        acceptance_passed=False,
        review_required=True,
        optical_only=True,
        estimate_only=True,
        confidence=None,
        confidence_calibrated=False,
        measurements=[],
        experimental=True,
    )
    if u:
        result.update(
            unit_evidence=u.get("source", "paired_printed_word"),
            unit_bbox=ar.rectangle(u["xy"], 0.5 * np.array([u["w"], u["h"]]), wh),
        )
    return result


def possible(p):
    """Respect a configuration, terminal evidence, target selection or previous warning."""
    if p.get("kind") not in ("pointer", "unknown", "digital", "mixed"):
        return False
    if p.get("status") == "unreadable" and p.get("unresolved_windows"):
        todo = p["unresolved_windows"]
        if not all(isinstance(x, dict) and x.get("reason") == "covered_terminal_numeral" for x in todo):
            return False
        p = {
            k: v
            for k, v in p.items()
            if k
            not in (
                "unresolved_windows",
                "reacquire_recommended",
                "scene_incomplete",
                "review_required",
                "optical_only",
            )
        }
    if not ar.eligible(p):
        return False
    if p.get("kind") in ("unknown", "digital"):
        return p.get("status") == "unreadable" and p.get("value") is None
    return not any(x.get("kind") != "pointer" or not ar.eligible(x) for x in p.get("instruments") or [])


def merge(image, p, objects, folder=None, expired=lambda: False):
    if not possible(p):
        return p
    wh = np.array(image.shape[1::-1])
    raw = [
        v
        for z in objects
        if not expired() and (v := proposal(image, z["g"], z["d"], p, objects, folder, expired))
    ]
    if expired():
        return p
    rows = list(prior_readings(p))
    if not rows and p.get("kind") == "pointer" and p.get("value") is not None:
        rows = [p]
    if not rows and p.get("status") != "unreadable":
        return p
    if any(v.get("kind") != "pointer" or not ar.eligible(v) or v.get("multiplier", 1) != 1 for v in rows):
        return p
    candidates = []
    for q in sorted(raw, key=lambda z: -z["quality"]):
        overlaps = [
            v for v in raw if q is not v and arc.same_face(v, q) and v["quality"] >= q["quality"] - 0.62
        ]

        def tolerance(v):
            if q["b"]["method"] == v["b"]["method"] == "recount_visible_subdivisions":
                return 0.131 * min(abs(q["b"]["step"]), abs(v["b"]["step"]))
            return 0.019 * max(0.001, abs(q["b"]["value"]))

        if any(
            abs(v["b"]["value"] - q["b"]["value"]) > tolerance(v)
            or (v["unit"] and q["unit"] and v["unit"]["unit"] != q["unit"]["unit"])
            for v in overlaps
        ):
            continue
        if any(arc.same_face(v, q) for v in candidates):
            continue
        candidates.append(q)
    result = list(rows)
    for q in candidates:
        b = q["b"]
        s = q["s"]
        u = q["unit"]
        v = pack(q, wh)
        win = p.get("unresolved_windows") or []
        if win and not any(
            same(location(v), r.get("bbox"))
            and u
            and u["unit"] == r.get("observed_unit")
            and b["method"] == "visible_end_contact"
            for r in win
        ):
            continue
        pairs = [
            i
            for i, t in enumerate(result)
            if same(location(v), location(t))
            or marker(location(t), ar.npt(s["f"]["mid"], wh), 0)
            or (
                t.get("pivot_xy_normalized")
                and norm(t["pivot_xy_normalized"] * wh - s["pivot"]) < 0.31 * s["radius"]
            )
        ]
        if not pairs:
            if rows and not u:
                continue
            if rows and any(not valid_box(location(t)) for t in rows):
                continue
            if result and any(same(location(v), location(z)) for z in result):
                continue
            if p.get("channels") and not any(same(location(v), r.get("bbox")) for r in p["channels"]):
                continue
            if p.get("kind") in ("unknown", "digital") and not (u and u["votes"] >= 2 and s["strong"]):
                continue
            result.append(v)
            continue
        if len(pairs) != 1 or needs_review(result[pairs[0]]):
            continue
        i = pairs[0]
        r = result[i]
        if not u and (r.get("unit") or b["method"] != "recount_visible_subdivisions"):
            continue
        if r.get("unit") and r["unit"] != v["unit"]:
            continue
        if r.get("kind") != "pointer" or not s["strong"] or r.get("value") is None:
            continue
        if r.get("read_path") == "local_angular_bracket" and b["method"] == "continuous_long_sweep":
            if (
                not r.get("pivot_xy_normalized")
                or norm(wh * r["pivot_xy_normalized"] - s["pivot"]) > 0.12 * s["radius"]
            ):
                continue
            if (
                not r.get("tip_xy_normalized")
                or norm(wh * r["tip_xy_normalized"] - s["tip"]) > 0.15 * s["radius"]
            ):
                continue
            if len(r.get("anchor_values") or []) != 2 or abs(
                np.diff(r["anchor_values"])[0]
            ) < 0.71 * np.ptp(v["anchor_values"]):
                continue
        elif r.get("read_path") == "local_angular_bracket" and b["method"] == "coincident_scale_letters":
            if not off_face(r, s, wh, q["g"]["box"]) or r.get("unit") or len(b["used"]) < 3:
                continue
        elif b["method"] == "recount_visible_subdivisions" and r.get("read_path") in (
            "measured_minor_graduations",
            "joint_shaft_scale",
        ):
            if abs(r["value"] - v["value"]) < 0.19 * abs(b["step"]):
                continue
            if r.get("unit") != v.get("unit"):
                continue
        elif r.get("read_path") == "verified_isolated_dial" and b["method"] == "supported_local_numeral":
            if abs(r["value"] - v["value"]) > 0.19 * abs(v["value"]):
                continue
        elif (
            b["method"] == "visible_end_contact"
            and not r.get("unit")
            and r.get("read_path") in ("joint_shaft_scale", "measured_minor_graduations")
            and s["axis"] > 0.975
        ):
            if abs(r["value"]) > 0.16 * max(abs(x) for x in v["anchor_values"]):
                continue
            if not all(e["paired"] for e in s["edges"]):
                continue
        else:
            continue
        result[i] = pack(q, wh, r)
    if len(rows) == len(result) and all(x is y for x, y in zip(rows, result)):
        return p
    q = result_pack(p, result, [])
    pending = [
        x
        for x in (p.get("unresolved_windows") or p.get("channels") or [])
        if not any(same(x.get("bbox"), location(v)) for v in result)
    ]
    if pending:
        q.update(
            unresolved_windows=pending,
            scene_incomplete=True,
            reacquire_recommended=True,
            estimate_only=True,
            review_required=True,
            optical_only=True,
            measurements=[],
            alarm=None,
        )
    if p.get("reacquire_recommended"):
        q.update(
            reacquire_recommended=True,
            review_required=True,
            optical_only=True,
            acceptance_passed=False,
            measurements=[],
            alarm=None,
        )
    return q
