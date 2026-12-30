"""Confirm punctuation on a declined LCD row without introducing digits.

Light-on-dark and reflective panels share a rectified coordinate system.
Inversion is limited to the numeral neighbourhood. No reading with an
established sign is overridden. Conflicts stay visible for manual review.
"""

import cv2
import numpy as np
from . import reflective_lcd as seq, electrode_map as marks, decimal_check as dc
from . import competing_cells as other, sign_window as prefix, edge_glyphs as lens


def double_point(image, word, obs, h, span):
    """Reject a stroke instead of a dot unless two concentric searches agree."""
    if h < 28 or word.count(".") != 1:
        return
    # Step the radius instead of depending on a single rounded shoulder pixel.
    # Require several conclusive scales separated by at least 8% of digit height.
    scans = []
    for size in (0.71, 0.75, 0.8, 0.85, 0.9, 0.95):
        p = marks.visible_dot(image, word, obs, h * size)
        if p and p["depth"] >= max(10.0, 0.18 * span) and p["sectors"] >= 9:
            scans.append((size, p))
    if len(scans) < 3 or scans[-1][0] - scans[0][0] < 0.08:
        return
    xy_all = np.array([p["xy"] for s, p in scans])
    if np.linalg.norm(xy_all - np.median(xy_all, axis=0), axis=1).max() > max(1.0, 0.035 * h):
        return
    x, y = scans[0][1], scans[-1][1]
    tolerance = max(0.8, 0.031 * h)
    if np.linalg.norm(np.subtract(x["xy"], y["xy"])) > tolerance or x["after"] != y["after"]:
        return
    q = obs["xy"][word.index(".")]
    xy = np.mean([x["xy"], y["xy"]], axis=0)
    if np.linalg.norm(q - xy) > 0.05 * h:
        return
    return dict(
        x,
        xy=xy.tolist(),
        depth=min(x["depth"], y["depth"]),
        sectors=min(x["sectors"], y["sectors"]),
        radii=[s for s, p in scans],
        baseline_depths=[p["depth"] for s, p in scans],
    )


def reverse(image, group, h):
    coords = np.vstack([d["poly"] for d in group])
    pad = np.ceil(2.12 * h)
    l, t = np.maximum(0, np.floor(coords.min(0) - pad).astype(int))
    r, b = np.minimum(image.shape[1::-1], np.ceil(coords.max(0) + pad).astype(int))
    if min(r - l, b - t) < 16 or (r - l) * (b - t) > 3500000:
        return
    offset = np.float32([l, t])
    crop = cv2.bitwise_not(image[t:b, l:r])
    updated = [dict(d, poly=np.asarray(d["poly"]) - offset) for d in group]
    return crop, updated, offset


def stable_glyphs(net, im, m, word, h, expired):
    cells = np.array([p for p, c in zip(m["xy"], word) if c.isdigit()])
    axis = cells[-1] - cells[0]
    if np.linalg.norm(axis) < 0.7 * h:
        return
    axis = axis / np.linalg.norm(axis)
    scores = []
    for pos, c in zip(cells, seq.digits(word)):
        if expired():
            return
        q = lens.verify(net, im, pos, axis, h, c)
        if not q or q["support"] < 5 or q["minimum"] < 0.83 or q["score"] < 0.954:
            return
        scores.append(q["score"])
    return scores


def options(group, rank):
    if len(group) < 3 or not rank:
        return []
    d = group[0]
    if (
        d["height"] < 19
        or d["width"] < 41
        or d["conf"] < 0.723
        or not 1.18 < d["width"] / d["height"] < 5.33
    ):
        return []
    a = []
    for score, s, i, c in rank[:3]:
        if (
            not seq.numeric(s)
            or len(seq.digits(s)) < 3
            or s.lstrip("-").startswith(".")
            or score < 0.43
            or min(c.get(k, 0) for k in ("agree", "raw_poses", "high")) < 3
            or c.get("median", 0) < 0.9
            or min(c.get(k, 0) for k in ("raw", "luminous", "second_raw")) < 9
        ):
            continue
        if any(x > score and t.lstrip("-") != s.lstrip("-") for x, t, _, _ in rank):
            continue
        a.append((score, s, i, c))
    return a


def check(reader, image, group, rank, signals, models, expired):
    opts = options(group, rank)
    if not opts or expired():
        return
    folder = reader.root / "models"
    if not all((folder / v).is_file() for v in (seq.WEIGHT, marks.LANDMARKS, prefix.WEIGHT, lens.WEIGHT)):
        return
    h = float(np.median([d["height"] for d in group[:7]]))
    span, mass = marks.tone(image, group)
    invert = mass < 0.365
    if span < 20 or not invert and (mass < 0.58 or not any("." in w for _, w, j, c in opts)):
        return
    if signals is None:
        signals = dc.infer(models[1], image, group, expired)
    if expired() or signals is None:
        return
    offset = np.zeros(2)
    frame, pairs = image, group
    if invert:
        cleaned = reverse(image, group, h)
        if not cleaned:
            return
        frame, pairs, offset = cleaned
        contrast, bg = marks.tone(frame, pairs)
        if bg < 0.58 or contrast < 23:
            return
    readings = seq.votes(seq.load(folder / seq.WEIGHT), frame, pairs, expired)
    if expired() or not readings:
        return
    marks_by_pose = marks.locate(seq.load(folder / marks.LANDMARKS), frame, pairs, expired)
    if expired() or not marks_by_pose:
        return
    accepted = []
    for score, w, j, c in opts:
        proof = dc.support(signals, w)
        if (
            not proof
            or not proof["majority"]
            or proof["joint"] < 3
            or proof["coherent"] < 2
            or proof["sign"] < 0.85
            or proof["count"] < 0.62
            or proof["point"] < 0.784
        ):
            continue
        votes = [(i, v) for i, t, v, _ in readings if t == w and v >= 0.76]
        positions = len({i for i, _ in votes})
        if positions < 3:
            continue
        m = marks.consensus(marks_by_pose, w)
        if (
            not m
            or m["detections"] < 0.65 * len(marks_by_pose)
            or m["poses"] < 3
            or m["minimum"] < 0.59
            or max(m["stability"]) > 0.055 * h
            or not other.geometry(frame, w, m, h)
        ):
            continue
        p = prefix.inspect(prefix.load(folder / prefix.WEIGHT), frame, m, w, h)
        if not p:
            continue
        if w.startswith("-"):
            if p["minus"] < 0.9 or p["support"] < 4 or p["low"] < 0.7 or proof["sign"] < 0.923:
                continue
        elif p["null"] < 0.81 or p["minus"] > 0.131 or p["support"] > 0:
            continue
        disputed = any(t.lstrip("-") == w.lstrip("-") and t != w and v > 0.64 for i, t, v, _ in readings)
        glyphs = None
        if not disputed:
            if (
                score < 0.845
                or len(votes) < 0.744 * len(readings)
                or np.median([v for i, v in votes]) < 0.875
            ):
                continue
            if proof["count"] < 0.86 or proof["sign"] < 0.91:
                continue
        else:
            # Preserve both signs, and only propose one when the non-sign
            # cells, missing bar classifier and decimal channel agree.
            if not invert or w.startswith("-") or "." not in w or p["support"] or p["high"] > 0.43:
                continue
            if c["raw"] < 2 * max([d.get("raw", 0) for _, t, _, d in rank if t == "-" + w] + [1]):
                continue
            stable = sum(1 for i, t, v, _ in readings if t.lstrip("-") == w and v >= 0.69)
            if (
                stable < 0.735 * len(readings)
                or len(votes) < 0.288 * len(readings)
                or m["detections"] < 0.715 * len(marks_by_pose)
                or proof["point"] < 0.88
            ):
                continue
        dot = None
        if "." in w:
            if invert:
                dot = marks.visible_dot(frame, w, m, h)
                if not dot or dot["depth"] < 0.24 * span or dot["sectors"] < 10:
                    continue
            else:
                dot = double_point(frame, w, m, h, span)
                if not dot:
                    continue
        else:
            if (
                not invert
                or mass > 0.25
                or proof["point"] < 0.908
                or proof["count"] < 0.935
                or m["detections"] < 0.925 * len(marks_by_pose)
                or len(votes) < 0.925 * len(readings)
                or any("." in t and t.replace(".", "") == w and v >= 0.58 for i, t, v, _ in readings)
                or any("." in marks.localized_text(t, 0.34) for i, t in marks_by_pose)
            ):
                continue
        if invert:
            glyphs = stable_glyphs(lens.load(folder / lens.WEIGHT), frame, m, w, h, expired)
            if not glyphs:
                continue
        xy = (m["xy"] + offset) / image.shape[1::-1]
        if xy.max() >= 1 or xy.min() < 0 or not np.isfinite(xy).all():
            continue
        evidence = dict(
            c,
            structure=proof,
            observed_centers=xy.round(7).tolist(),
            corroboration=("inverted_cell_check" if invert else "concentric_point_check"),
            sequence_votes=len(votes),
            sequence_poses=positions,
            pose_checks=len(marks_by_pose),
            landmark_votes=m["detections"],
            landmark_poses=m["poses"],
            consensus_score=round(float(score), 5),
            sign_verification=p,
            edge_consensus_only=True,
            conflicting_sign=disputed,
        )
        if disputed:
            evidence["alternative_signed_text"] = "-" + w
        if glyphs:
            evidence["glyphs"] = glyphs
        if dot:
            dot["xy_normalized"] = (
                ((np.asarray(dot.pop("xy")) + offset) / image.shape[1::-1]).round(7).tolist()
            )
            evidence["observed_point"] = dot
        accepted.append((w, group[j], evidence))
    if len(accepted) == 1 and not expired():
        return accepted[0]
