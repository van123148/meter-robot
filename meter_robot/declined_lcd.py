"""Verify a declined observation with wide-context sequence and spatial models.

A recovery must already exist in the raw observations. Neither this code nor
the punctuation model generates digits. In particular, an integer needs
positive evidence for an empty decimal channel, not just a weak point.
"""

import numpy as np
from . import decimal_check as dc
from . import electrode_map as marks
from . import reflective_lcd as seq
from . import competing_cells as rival
from . import sign_window as prefix


def options(group, rank, prior):
    if prior or len(group) < 3 or not rank:
        return []
    d = group[0]
    if d.get("category") != 1 or d["conf"] < 0.66 or d["height"] < 13 or d["width"] < 27:
        return []
    if not 1.02 < d["width"] / d["height"] < 5.68:
        return []
    picks = []
    for s, w, j, c in rank[:7]:
        if not seq.numeric(w) or len(seq.digits(w)) < 3 or w.lstrip("-").startswith("."):
            continue
        if c.get("raw", 0) < 3 or c.get("raw_poses", 0) < 2 or c.get("median", 0) < 0.84:
            continue
        if c.get("light", 0) >= max(4, c.get("ink", 0) + c.get("segments", 0)):
            continue
        # A stronger competing raw numeral can reveal an interior stroke
        # that both extended views lose to low contrast. Truncated ends
        # are checked separately by verifying their centres.
        competitor = False
        for _, other, _, o in rank:
            if w == other or not seq.numeric(other):
                continue
            diff = other.lstrip("-").replace(".", "")
            if diff == seq.digits(w):
                continue
            raw = o.get("raw", 0)
            if raw >= max(5, c["raw"]) and o.get("raw_poses", 0) >= 2:
                if len(diff) == len(seq.digits(w)) or diff not in seq.digits(w):
                    competitor = True
                    break
        if not competitor:
            picks.append((s, w, j, c))
    return picks


def recover(image, group, choices, structure, readings, points, net):
    if not choices or not readings or not points or structure is None:
        return
    h = float(np.median([d["height"] for d in group[:7]]))
    if h <= 14:
        return
    tone, mass = marks.tone(image, group)
    if tone <= 13 or mass <= 0.47:
        return
    accepted = []
    for score, w, j, c in choices:
        same = [(i, v) for i, t, v, _ in readings if t == w and v >= 0.77]
        distinct = len({i for i, v in same})
        if len(same) < 0.66 * len(readings) or distinct < 3 or np.median([v for i, v in same]) < 0.865:
            continue
        m = marks.consensus(points, w)
        if not m or m["detections"] < 0.66 * len(points) or m["poses"] < 3:
            continue
        if m["minimum"] < 0.505 or max(m["stability"]) > 0.065 * h or not rival.geometry(image, w, m, h):
            continue
        xy = m["xy"] / image.shape[1::-1]
        if xy.max() >= 1 or xy.min() < 0 or not np.isfinite(xy).all():
            continue
        p = prefix.inspect(net, image, m, w, h)
        if not p:
            continue
        if w.startswith("-"):
            if p["minus"] < 0.875 or p["support"] < 4 or p["low"] < 0.63:
                continue
        elif p["minus"] > 0.14 or p["null"] < 0.725:
            continue
        proof = dc.support(structure, w)
        if not proof:
            continue
        dot = None
        if "." in w:
            dot = marks.visible_dot(image, w, m, h)
            if not dot or dot["depth"] < max(8.0, tone * 0.14) or dot["sectors"] < 9:
                continue
        else:
            if (
                not proof["majority"]
                or proof["point"] < 0.955
                or proof["count"] < 0.90
                or proof["sign"] < 0.91
                or proof["coherent"] < 2
                or m["minimum"] < 0.57
                or m["detections"] < 0.91 * len(points)
                or len(same) < 0.91 * len(readings)
            ):
                continue
            if any(t.replace(".", "") == w and t != w and v > 0.85 for i, t, v, a in readings):
                continue
            if any(
                "." in marks.localized_text(t) and marks.localized_text(t).replace(".", "") == w
                for i, t in points
            ):
                continue
        evidence = dict(
            c,
            corroboration="independent_extended_row",
            observed_centers=xy.round(7).tolist(),
            structure=proof,
            sign_verification=p,
            sequence_votes=len(same),
            sequence_poses=distinct,
            pose_checks=len(points),
            landmark_votes=m["detections"],
            landmark_poses=m["poses"],
            consensus_score=round(float(score), 5),
            edge_consensus_only=True,
        )
        if dot:
            dot["xy_normalized"] = (np.asarray(dot.pop("xy")) / image.shape[1::-1]).round(7).tolist()
            evidence["observed_point"] = dot
        accepted.append((w, group[j], evidence))
    if len(accepted) == 1:
        return accepted[0]
