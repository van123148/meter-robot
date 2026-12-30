"""Recheck clipped endpoints on the original reflective screen.

No endpoint may be inferred from an expected number of digits or unit.
The wide crop must independently localize the candidate's marks, and a
sequence reader must transcribe the candidate before any correction.
"""

from collections import Counter
import numpy as np
from . import decimal_check as dc
from . import reflective_lcd as seq
from . import electrode_map as marks
from . import competing_cells as rival
from . import edge_glyphs as lens
from . import sign_window as sign_context
from .edge_sign import horizontal_bar

EXTRA_WINDOWS = ((0.95, 0.75, 0.063, 0.121, 2), (0.62, 1.13, 0.19, 0.25, 1), (1.0, 0.54, 0.21, 0.2, 2))


def probes(group, prior):
    if not prior or len(group) < 3:
        return False
    old = prior[0]
    d = group[0]
    return (
        seq.numeric(old)
        and not old.lstrip("-").startswith(".")
        and d.get("category") == 1
        and d["height"] >= 13
        and d["width"] >= 24
        and d["conf"] >= 0.67
        and 1.0 < d["width"] / d["height"] < 5.7
    )


def candidates(prior, readings):
    if not prior or not readings:
        return []
    z = Counter(word for _, word, conf, _ in readings if conf > 0.71 and word)
    return [
        (word, rival.change(prior[0], word))
        for word, n in z.items()
        if n >= 0.5 * len(readings)
        and rival.change(prior[0], word)
        and not word.lstrip("-").startswith(".")
    ]


def unresolved_edge(word, readings, points):
    """A tight band may drop an outside cell. Veto only when both
    independently expanded views and corresponding spatial peaks see it.
    """
    if not readings or not points:
        return False
    core = seq.digits(word)
    if len(core) >= 6:
        return False
    votes = Counter(seq.digits(t) for _, t, v, _ in readings if t and v >= 0.46)
    for alt, n in votes.items():
        if (
            len(alt) != len(core) + 1
            or core not in (alt[1:], alt[:-1])
            or n < max(2, 0.11 * len(readings))
        ):
            continue
        supports = [j for j, p in points if seq.digits(marks.localized_text(p, 0.27)) == alt]
        if len(set(supports)) >= 2 and len(supports) >= max(3, 0.094 * len(points)):
            return True
    return False


def agree(image, group, rank, prior, structure, readings, points, wide, net, verifier):
    if not probes(group, prior) or structure is None or not (readings and points and wide):
        return
    h = float(np.median([d["height"] for d in group[:7]]))
    tone, mass = marks.tone(image, group)
    if not (h >= 13.0 and tone > 14.0 and mass > 0.472):
        return
    found = []
    for word, mode in candidates(prior, readings):
        votes = [(i, v) for i, w, v, _ in readings if w == word and v > 0.735]
        if (
            len(votes) < 0.53 * len(readings)
            or len(set(i for i, v in votes)) < 3
            or np.median([v for i, v in votes]) < 0.863
        ):
            continue
        m = marks.consensus(points, word)
        w = marks.consensus(wide, word)
        if not m or not w or min(m["poses"], w["poses"]) < 2:
            continue
        if m["detections"] < 0.44 * len(points) or w["detections"] < 0.29 * len(wide):
            continue
        if min(m["minimum"], w["minimum"]) < 0.511:
            continue
        if max(m["stability"]) > max(0.98, 0.06 * h) or np.max(
            np.linalg.norm(m["xy"] - w["xy"], axis=1)
        ) > max(0.94, 0.077 * h):
            continue
        if not rival.geometry(image, word, m, h) or unresolved_edge(word, readings, points + wide):
            continue
        ix = 0 if mode in ("first", "minus") else -1 if mode == "last" else word.index(".")
        digits = np.asarray([v for symbol, v in zip(word, m["xy"]) if symbol.isdigit()])
        axis = digits[-1] - digits[0]
        axis /= np.linalg.norm(axis)
        proof = lens.verify(verifier, image, m["xy"][ix], axis, h, word[ix])
        if not proof or proof["support"] < 4 or proof["score"] < 0.80:
            continue
        sign = sign_context.inspect(net, image, m, word, h)
        if not sign:
            continue
        if mode != "minus":
            if word.startswith("-"):
                if sign["plus"] > 0.66 or sign["support"] < 3:
                    continue
            elif sign["minus"] > 0.46 or sign["support"] > 2:
                continue
        uv = m["xy"] / image.shape[1::-1]
        if not (np.isfinite(uv).all() and uv.min() >= 0 and uv.max() < 1):
            continue
        proofs = dc.support(structure, word)
        if not proofs:
            continue
        token = next(((s, j, c) for s, t, j, c in rank if t == word), None)
        if not token:
            token = next(((s, j, c) for s, t, j, c in rank if t == prior[0]), None)
            if not token:
                continue
            s, j, c = token
            base = prior[0]
        else:
            s, j, c = token
            base = word
        if c["median"] < 0.76 or c["light"] >= max(5, c["ink"] + c["segments"]):
            continue
        resolved = base == word and c["raw"] >= 2 and c["raw_poses"] >= 2
        if not resolved and (
            min(len(votes) / len(readings), m["detections"] / len(points)) < 0.74
            or w["detections"] < 0.57 * len(wide)
        ):
            continue
        dot = bar = end = None
        if mode == "minus":
            bar = horizontal_bar(image, dict(xy=m["xy"][1:]), word[1:], points + wide, tone)
            if (
                sign["plus"] > 0.10
                or sign["minus"] < 0.58
                or sign["support"] < 3
                or m["median"][0] < 0.54
            ):
                continue
            if not bar and (
                sign["minus"] < 0.86
                or sign["low"] < 0.57
                or proof["score"] < 0.949
                or proof["minimum"] < 0.84
            ):
                continue
            if not resolved and not bar and sign["minus"] < 0.964:
                continue
        elif mode == "point":
            if m["median"][word.index(".")] < 0.59:
                continue
            dot = marks.visible_dot(image, word, m, h)
            if not dot or dot["sectors"] < 8 or dot["depth"] < max(8.0, 0.13 * tone):
                continue
            if dot["sectors"] < 10 and (
                proof["score"] < 0.978 or proof["minimum"] < 0.917 or not resolved
            ):
                continue
            if not 0.327 < dot["below"] < 0.612:
                continue
        else:
            ix = 0 if mode == "first" else -1
            if m["median"][ix] < 0.54 or w["median"][ix] < 0.52:
                continue
            end = rival.supported_end(group, m, mode, h)
            if not end:
                # The centre can lie just beyond every tight quad. Require a
                # local read on the source frame, a coherent continuation
                # of the row, and a matching end in two wider observations.
                end = outside(group, m, word, mode, h, axis, proof)
                if not end or not resolved:
                    continue
            if not resolved and not proofs["majority"]:
                continue
        q = dict(
            c,
            corroboration="expanded_edge_" + mode,
            superseded_text=prior[0],
            sequence_votes=len(votes),
            sequence_poses=len(set(i for i, v in votes)),
            landmark_votes=m["detections"],
            landmark_poses=m["poses"],
            pose_checks=len(points),
            wide_landmark_votes=w["detections"],
            wide_pose_checks=len(wide),
            observed_centers=uv.round(7).tolist(),
            sign_verification=sign,
            structure=proofs,
            supporting_raw_text=base,
            independent_symbol=proof,
            consensus_score=round(float(s), 5),
            edge_consensus_only=True,
        )
        if dot:
            dot["xy_normalized"] = (np.asarray(dot.pop("xy")) / image.shape[1::-1]).round(7).tolist()
            q["observed_point"] = dot
        if bar:
            q["detected_sign"] = bar
        if end:
            q["end_cell"] = end
        found.append((word, group[j], q))
    if len(found) == 1:
        return found[0]


def outside(group, marks_map, word, mode, h, axis, proof):
    if proof["score"] < 0.943 or proof["minimum"] < 0.81 or proof["support"] < 5:
        return
    cells = np.array([p for ch, p in zip(word, marks_map["xy"]) if ch.isdigit()])
    first = mode == "first"
    i = 0 if first else -1
    if len(cells) < 3:
        return
    direction = -axis if first else axis
    perpendicular = np.array([-axis[1], axis[0]])
    delta = np.diff(cells @ axis)[i]
    if not 0.195 * h < delta < 1.17 * h:
        return
    if abs((cells[i] - cells[1 if first else -2]) @ perpendicular) > 0.081 * h:
        return
    q = []
    for d in group[:7]:
        coords = np.asarray(d["poly"])
        edge = coords[[0, 3] if first else [1, 2]].mean(0)
        if abs((edge - cells[i]) @ perpendicular) > 0.208 * h:
            continue
        q.append(float((cells[i] - edge) @ direction / h))
    if len(q) < 3 or min(q) < -0.08 or min(q) > 0.46 or np.median(q) > 0.53:
        return
    return dict(
        views=len(q),
        nearest_edge_distance=round(-min(q), 4),
        wide_views_required=True,
        centre_beyond_box=True,
        cell_step=round(float(delta / h), 4),
    )
