"""Verify a previously truncated reading with independent sign and cell evidence."""

import numpy as np
from . import decimal_check as dc
from . import sign_window as prefix
from . import electrode_map as marks
from . import reflective_lcd as seq


def change(old, new):
    """Only a missing end cell, decimal, or sign. Never replace interior numerals."""
    if not old or old == new or not (seq.numeric(old) and seq.numeric(new)):
        return
    if not 3 <= len(seq.digits(new)) <= 6:
        return
    if new == "-" + old:
        return "minus"
    if old.startswith("-") != new.startswith("-"):
        return
    if new.replace(".", "") == old and not new.lstrip("-").startswith("."):
        return "point"
    a = old.lstrip("-")
    b = new.lstrip("-")
    if b.count(".") != a.count("."):
        return
    if b[1:] == a and b[0].isdigit():
        return "first"
    if b[:-1] == a and b[-1].isdigit():
        return "last"


def hypotheses(group, rank, prior):
    if not prior or len(group) < 3 or not rank:
        return []
    d = group[0]
    if d["height"] < 13 or d["width"] < 26 or d["conf"] < 0.70 or d["category"] != 1:
        return []
    if not 1.04 < d["width"] / d["height"] < 5.68:
        return []
    out = []
    for score, w, k, c in rank[:7]:
        mode = change(prior[0], w)
        if not mode or c["median"] < 0.80 or c["raw"] < 2 or c["raw_poses"] < 2:
            continue
        if c["light"] >= max(4, c["ink"] + c["segments"]):
            continue
        if mode in ("first", "last") and (
            c["raw"] < 6 or c["median"] < 0.875 or c["second_raw"] + c["luminous"] < 5
        ):
            continue
        if mode == "point" and (
            c["raw"] < 5 or c["raw_poses"] < 3 or c["second_raw"] + c["luminous"] < 5
        ):
            continue
        out.append((score, w, k, c, mode))
    return out


def orient(net, image, mapping, w, h):
    p = prefix.inspect(net, image, mapping, w, h)
    if not p:
        return
    if w.startswith("-"):
        if p["minus"] < 0.84 or p["support"] < 4 or p["low"] < 0.588:
            return
    elif p["minus"] > 0.33 or p["support"] > 1:
        return
    elif p["null"] < 0.5 and p["plus"] < 0.94:
        # A weak crossing and a vacant pre-digit column are not interchangeable.
        # Do not add an unsigned result on an unresolved polarity region.
        return
    return p


def geometry(image, w, m, h):
    cells = np.array([xy for c, xy in zip(w, m["xy"]) if c.isdigit()])
    axis = cells[-1] - cells[0]
    length = np.linalg.norm(axis)
    if length < 0.70 * h:
        return
    axis /= length
    normal = np.array([-axis[1], axis[0]])
    span = np.diff(cells @ axis) / h
    if min(span) < 0.16 or max(span) > 1.34 or np.ptp(cells @ normal) > 0.157 * h:
        return
    if w.startswith("-"):
        dx = (cells[0] - m["xy"][0]) @ axis / h
        dy = (cells[0] - m["xy"][0]) @ normal / h
        if not 0.172 < dx < 1.386 or abs(dy) > 0.256:
            return
    return True


def supported_end(group, m, mode, h):
    """Check contrast-free containment against the original set of observed quads."""
    i = 0 if mode == "first" else -1
    point = m["xy"][i]
    overlap = []
    for d in group[:7]:
        poly = np.asarray(d["poly"])
        left = (poly[0] + poly[3]) * 0.5
        right = (poly[1] + poly[2]) * 0.5
        delta = right - left
        w = np.linalg.norm(delta)
        if w < 0.70 * h:
            continue
        dx = float((point - left) @ delta / w)
        perp = abs((point - left) @ np.array([-delta[1], delta[0]]) / w)
        if perp < 0.25 * h:
            overlap.append(dx / h if i == 0 else (w - dx) / h)
    if not overlap or max(overlap) < -0.034 or max(overlap) > 0.84:
        return
    return dict(
        views=len(overlap),
        overlapping=sum(z >= 0 for z in overlap),
        outside=sum(z < 0 for z in overlap),
        nearest_edge_distance=round(max(overlap), 4),
    )


def recover(image, group, choices, prior, structure, readings, points, net):
    if not choices or structure is None or not readings or not points:
        return
    h = float(np.median([d["height"] for d in group[:7]]))
    if h < 13:
        return
    tone, mass = marks.tone(image, group)
    if tone < 14.0 or mass < 0.48:
        return
    accepted = {}
    for score, w, index, c, mode in choices:
        exact = [(i, s) for i, t, s, _ in readings if t == w and s > 0.805]
        poses = len(set(i for i, s in exact))
        if len(exact) < 0.578 * len(readings) or poses < 2 or np.median([s for i, s in exact]) < 0.886:
            continue
        m = marks.consensus(points, w)
        if not m or m["detections"] < 0.57 * len(points) or m["poses"] < 2 or m["minimum"] < 0.531:
            continue
        if max(m["stability"]) > max(1.18, 0.062 * h) or not geometry(image, w, m, h):
            continue
        dot = None
        end = None
        sign = orient(net, image, m, w, h)
        if not sign:
            continue
        if mode == "minus":
            if sign["minus"] < 0.931 or sign["low"] < 0.82 or m["median"][0] < 0.585:
                continue
            if min(len(exact) / len(readings), m["detections"] / len(points)) < 0.78:
                continue
            if c["raw"] < 4 and (c["median"] < 0.879 or sign["minus"] < 0.954):
                continue
        if mode == "point":
            if (
                c["median"] < 0.814
                or min(m["detections"] / len(points), len(exact) / len(readings)) < 0.85
            ):
                continue
            if m["median"][w.index(".")] < 0.613:
                continue
            dot = marks.visible_dot(image, w, m, h)
            if not dot or dot["sectors"] < 10 or dot["depth"] < max(12.5, 0.16 * tone):
                continue
            if not 0.345 <= dot["below"] <= 0.61:
                continue
        if mode in ("first", "last"):
            if c["raw_poses"] < 3 or c["second_raw"] + c["luminous"] < 12:
                continue
            if m["median"][0 if mode == "first" else -1] < 0.571:
                continue
            end = supported_end(group, m, mode, h)
            if not end:
                continue
        dimensions = np.asarray(image.shape[1::-1])
        xy = m["xy"] / dimensions
        if xy.max() >= 1.0 or xy.min() < 0.0:
            continue
        proof = dc.support(structure, w)
        if not proof:
            continue
        evidence = dict(
            c,
            structure=proof,
            sign_verification=sign,
            observed_centers=xy.round(7).tolist(),
            corroboration="recovered_" + mode,
            landmark_votes=m["detections"],
            landmark_poses=m["poses"],
            pose_checks=len(points),
            sequence_votes=len(exact),
            sequence_poses=poses,
            superseded_text=prior[0],
            consensus_score=round(float(score), 5),
        )
        if dot:
            dot["xy_normalized"] = (np.asarray(dot.pop("xy")) / dimensions).round(7).tolist()
            evidence["observed_point"] = dot
        if end:
            evidence["end_cell"] = end
        if not proof["majority"] or mode == "minus":
            evidence["edge_consensus_only"] = True
        accepted[w] = (w, group[index], evidence)
    if len(accepted) == 1:
        return next(iter(accepted.values()))
