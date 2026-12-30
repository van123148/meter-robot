"""Rerank alternative physical readings using shaft visibility, printed marks and geometry."""

import numpy as np

from . import dial_landmarks as d
from .dial_search import overlap


def shaft_colors(image, q):
    # Check a narrow strip and both flanking backgrounds all the way along the visible ray.
    u = d.direction(q["tip"] - q["start_of_visible"])
    r = d._norm(q["tip"] - q["start_of_visible"])
    xy = q["tip"] - r * np.linspace(0.06, 0.91, 54)[:, None] * u
    radius = max(1.0, r / 88.0)
    v = np.linspace(-8.0, 8.0, 49)
    loc = xy[:, None, :] + d.ortho(u) * radius * v[None, :, None]
    rgb = d.sample(image, loc).astype(float)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < image.shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < image.shape[0])
    gray = np.mean(rgb, axis=2)
    sides = abs(v) > 5.2
    base = np.median(gray[:, sides], axis=1)
    delta = gray - base[:, None]
    center = abs(v) <= 2.8
    weight = np.exp(-0.5 * (v[center] / 2.3) ** 2)
    idx = np.argmax(abs(delta[:, center]) * weight[None], axis=1)
    idx = np.flatnonzero(center)[idx]
    sel = np.arange(len(idx))
    contrast = abs(delta[sel, idx])
    b, g, red = rgb[sel, idx].T
    threshold = np.maximum(13.0, np.std(gray[:, sides], axis=1) * 1.2)
    on = (contrast > threshold) & inside
    neutral = on & (delta[sel, idx] < 0) & (red - np.minimum(b, g) < 39)
    color = on & (red - np.maximum(b, g) > 33) & (red > 1.27 * g)
    # A bezel is also a long connected line. Compare the material on its two
    # sides, clear of the possible stroke. Disregard brief crossings of text.
    left = np.median(rgb[:,v < -5.2], axis=1)
    right = np.median(rgb[:,v > 5.2], axis=1)
    difference = left-right
    material_step = float(np.linalg.norm(np.median(difference, axis=0)))
    separation = np.linalg.norm(difference, axis=1)
    q["ink"] = dict(
        connected=float(on.mean()),
        colored=float(color.mean()),
        dark=float(neutral.mean()),
        visible=float(inside.mean()),
        reach=float(d._norm(q["tip"] - q["origin"])),
        background_step=round(material_step,2),
        separated_fraction=round(float((separation > 64.).mean()),3),
    )


def related(a, b):
    r = max(a["ink"]["reach"], b["ink"]["reach"])
    return (
        d._norm(a["origin"] - b["origin"]) < 0.42 * r
        and overlap(a["box"], b["box"])[0] > 0.34
        or d._norm(a["tip"] - b["tip"]) < 0.22 * r
        and overlap(a["box"], b["box"])[0] > 0.68
    )


def sane(q):
    t = q["diagnostics"]
    s = q["ink"]
    visible_length = d._norm(q["tip"] - q["start_of_visible"])
    if visible_length < 0.33 * s["reach"]:
        chain=q.get('graduations')or{}
        if not (chain.get("method")=="complete_tick_sequence" and chain.get("near_stop")
                and chain.get("stop_checks",0)>=1 and q.get("direct",0)>=4
                and visible_length>=max(20.,.25*s['reach']) and s.get("colored",0)>.30
                and s['connected']>.67 and t['shaft']>.81 and t['contrast']>40):
            return False
    if s["connected"] < 0.26 or s["visible"] < 0.58:
        return False
    if q.get("terminal") and not q["terminal"]["visible_start"]:
        return (
            t["shaft"] >= 0.45
            and t["cross_support"] >= 0.20
            and t["runner"] < 0.4
            and q["support"] >= 5
            and s["connected"] > 0.67
            and t["contrast"] >= 42
            and q["direct"] >= 4
        )
    if not q["passed"] and (q["alpha"] <= 0.005 or q["alpha"] > 0.995):
        m = q["near"][0 if q["alpha"] <= 0.005 else 1]
        if (
            m["score"] > 0.87
            and m["votes"] >= 3
            and len(q["anchors"]) >= 4
            and q["support"] >= 3
            and q["direct"] >= 1
            and t["contrast"] >= 38
            and t["shaft"] > 0.75
            and t["cross_support"] > 0.48
            and t["runner"] < 0.44
            and q["dispersion"] < 0.23
            and s["connected"] > 0.83
        ):
            return True
    return q["passed"]


def score(q):
    d0 = q["diagnostics"]
    return (
        q["quality"] * (0.65 + 0.35 * q["ink"]["connected"]) * (0.91 + 0.09 * min(1.0, d0["contrast"] / 50))
    )


def select(results, prior):
    good = [q for q in results if sane(q)]
    if not good:
        return
    for q in good:
        q["strength"] = score(q)
        q["marker_conflict"] = False
        ink = q["ink"]
        # A red target can coexist with a long, neutral shaft. Never suppress a red pointer by hue alone.
        if ink["colored"] > 0.38:
            for other in good:
                if other is q:
                    continue
                o = other["ink"]
                if (
                    o["dark"] > 0.74
                    and o["connected"] > 0.76
                    and o["reach"] > 0.85 * ink["reach"]
                    and score(other) > 0.68 * q["strength"]
                    and other["diagnostics"]["shaft"] > 0.81
                    and related(q, other)
                    and d._norm(other["tip"] - q["tip"]) > 0.16 * ink["reach"]
                ):
                    q["marker_conflict"] = True
                    break
    filtered = [q for q in good if not q["marker_conflict"]]
    if not filtered:
        return
    for q in filtered:
        neighbors = [
            e
            for e in filtered
            if e is not q
            and related(q, e)
            and abs(e["value"] - q["value"]) < 0.033 * max(q["span"], e["span"])
            and d._norm(q["tip"] - e["tip"]) < 0.19 * max(q["ink"]["reach"], e["ink"]["reach"])
        ]
        q["corroboration"] = len(neighbors)
        q["consensus"] = q["strength"] + 0.40 * sum(
            sorted([min(q["strength"], c["strength"]) for c in neighbors], reverse=True)[:3]
        )
        q["other_visible_shaft"] = any(
            related(q, o) and o["ink"]["colored"] > 0.35 and o["marker_conflict"] for o in good
        )
    filtered.sort(key=lambda q: -q["consensus"])
    leading = filtered[0]
    mates = [
        e
        for e in filtered
        if related(leading, e)
        and abs(e["value"] - leading["value"]) < 0.042 * leading["span"]
        and e["strength"] > 0.69 * leading["strength"]
    ]
    if len(mates) >= 3:
        median = float(np.median([q["value"] for q in mates]))
        # Select an actual reading near the centre of the agreement group. Never average several scales.
        leading = max(
            mates, key=lambda e: e["consensus"] / (1 + 14.0 * abs(e["value"] - median) / leading["span"])
        )
    for other in filtered:
        if other is leading:
            continue
        if other["consensus"] > 0.73 * leading["consensus"] and abs(
            other["value"] - leading["value"]
        ) > 0.055 * min(leading["span"], other["span"]):
            return
        if prior.get("reason") == "multiple_dials" and not related(other, leading):
            return
    if prior.get("reason") == "multiple_dials":
        locs = (prior.get("localization") or {}).get("face_boxes") or []
        if len(locs) < 2 or leading["corroboration"] < 1 or leading["strength"] < 6.0:
            return
        matches = [b for b in locs if overlap(b, leading["box"])[0] > 0.71]
        if len(matches) != 1:
            return
    return leading


def changeable(p):
    return (
        p.get("kind") == "pointer"
        and p.get("value") is not None
        and not p.get("acceptance_passed")
        and p.get("multiplier") in (None, 1)
        and not p.get("confidence_calibrated")
        and not p.get("alarm")
        and not p.get("graduation_evidence")
        and not p.get("active_range")
        and not p.get("scale_selection_uncertain")
        and (p.get("scale_origin") or {}).get("status") != "printed_zero"
        and not p.get("crossing_support")
        and not p.get("local_scale_interpolation")
        and not p.get("visible_tick_pair")
        and p.get("tip_xy_normalized") is not None
        and len(p.get("anchor_values") or []) >= 2
    )


def justified(p, q):
    if not q or not q.get("consensus"):
        return False
    if q.get("packed") and (not q["corroboration"] or q["ink"]["connected"] < 0.72):
        return False
    if q.get("opposite"):
        return (
            p.get("value") is None
            and q["corroboration"] >= 1
            and q["ink"]["connected"] > 0.63
            and q["diagnostics"]["shaft"] > 0.72
            and q["diagnostics"]["cross_support"] > 0.48
        )
    if p.get("value") is None:
        if p.get("kind") == "digital":
            return q["strength"] > 5.0 and q["corroboration"] >= 1 and q["direct"] >= 3
        return True
    if not changeable(p):
        return False
    delta = abs(q["value"] - p["value"]) / q["span"]
    if delta < 0.018:
        return False
    dbg = q["diagnostics"]
    count = q["corroboration"]
    # A hard material boundary at a very end of the scale can attract all
    # crops of one keypoint detector. Preserve an independently traced line on
    # the same print if it crosses inside the numbered sector.
    if (delta > .08 and p.get("pivot_kind") == "visible_needle_base"
            and p.get("evidence_count", 0) >= 10 and p.get("line_signal", 0) > 9
            and p.get("numeral_agreement", 0) > .55
            and abs(q.get("span", 0) - np.ptp(p["anchor_values"])) < .03 * q["span"]
            and min(abs(dbg["position"]), abs(1.-dbg["position"])) < .05
            and q["ink"].get("background_step", 0) > 65.
            and q["ink"].get("separated_fraction", 0) > .59
            and q["ink"].get("colored", 0) < .2 and dbg["shaft"] < .87):
        return False
    if q["ink"]["connected"] < 0.53 or q["direct"] < 3:
        return False
    if q.get("terminal"):
        return q["strength"] > 5.0 and (count >= 1 or q["direct"] >= 5)
    if q["strength"] < 4.85 or dbg["shaft"] < 0.6 or dbg["cross_support"] < 0.37 or dbg["runner"] > 0.69:
        return False
    if dbg["contrast"] < 18:
        return False
    # On a compressed overload scale the main arc can end in an almost vertical step.
    # Its distortion does not change an origin where a visible needle and printed tick coincide.
    if (
        q["alpha"] < 0.025
        and q["near"][0]["value"] == 0
        and abs(dbg["position"]) < 0.023
        and q["near"][0]["votes"] >= 2
        and q["direct"] >= 4
        and q["ink"]["dark"] > 0.78
        and dbg["shaft"] > 0.88
        and (
            dbg["cross_support"] > 0.57
            or (count >= 1 and dbg["cross_support"] > 0.45 and q["ink"]["connected"] > 0.83)
        )
    ):
        return True
    if q["dispersion"] > 0.265:
        return False
    if q["ink"]["connected"] < 0.69 and dbg["runner"] < 0.05:
        return False
    if (
        count >= 1
        and q["support"] >= 3
        and q["direct"] >= 3
        and q["consensus"] > 8.0
        and q["dispersion"] < 0.16
    ):
        return True
    if count >= 1 and q["support"] >= 4 and q["consensus"] > 8.0:
        return True
    # A single crop can fit a bezel or a misread numeral. A minor change needs corroboration.
    if not count and (delta < 0.06 or dbg["shaft"] < 0.92 or q["ink"]["connected"] < 0.8):
        return False
    if (
        q["support"] >= 4
        and q["direct"] >= 4
        and q["strength"] > 5.0
        and dbg["shaft"] > 0.8
        and dbg["runner"] < 0.38
    ):
        return True
    return False
