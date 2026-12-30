"""Resolve edge and dot omissions. Each additional character must occupy a physical location."""

import numpy as np, cv2
from collections import Counter
from .wide_check import vote, WEIGHT as WEIGHT
from .lit_slots import lights, decode_cell, unproject


def trace(image, d):
    # Independent hue, luminance, and hot core representations. Object coordinates
    # are in digit-height units and relative to the left border of the initial crop.
    groups = []
    for mode, threshold, mask, _, (_, w, h, p) in lights(image, d):
        count, lab, stats, centres = cv2.connectedComponentsWithStats(mask)
        for i, (x, y, l, t, n) in enumerate(stats[1:], 1):
            u, v = centres[i] / h - 1.0
            a = x / h - 1
            b = y / h - 1
            c = a + l / h
            f = b + t / h
            if n < 0.0029 * h * h or a < -0.986 or c > w / h + 0.986 or b < -0.17 or f > 1.168:
                continue
            side = "l" if u < -0.032 else "r" if u > w / h + 0.032 else "inner"
            if side == "inner":
                continue
            if (
                0.783 < v < 1.064
                and 0.044 < min(l, t) / h
                and max(l, t) / h < 0.212
                and 0.41 < l / t < 2.04
                and n > 0.36 * l * t
                and n < 0.030 * h * h
            ):
                typ = "."
            elif (
                side == "l"
                and 0.324 < v < 0.666
                and l > 1.91 * t
                and 0.172 < l / h < 0.587
                and t / h < 0.202
                and c < 0.034
                and n > l * t * 0.42
            ):
                typ = "-"
            elif 0.708 < t / h < 1.161 and l / t < 0.24 and n >= 0.025 * h * h and 0.307 < v < 0.668:
                cell = decode_cell(np.uint8(lab == i))
                if cell is None or cell[0] != "1":
                    continue
                typ = "1"
            else:
                continue
            # A dot or minus sign cannot also have a digit-height component in its column.
            if typ in "-.":
                strip = mask[h + round(h * 0.1) : h + round(h * 0.714), x : x + l]
                if np.sum(strip.max(1)) > 0.34 * h:
                    continue
            groups.append(
                dict(
                    kind=typ,
                    side=side,
                    cx=float(u),
                    cy=float(v),
                    width=float(l / h),
                    height=float(t / h),
                    left=a,
                    right=c,
                    mode=mode,
                    threshold=threshold,
                    span=w / h,
                    projection=p,
                )
            )
    return groups


def consistent(groups, side, symbol, unanimous):
    top = None
    for m in groups:
        if m["kind"] != symbol or m["side"] != side:
            continue
        same = [
            q
            for q in groups
            if q["kind"] == symbol
            and q["side"] == side
            and abs(q["cx"] - m["cx"]) < 0.08
            and abs(q["cy"] - m["cy"]) < 0.092
            and abs(q["height"] - m["height"]) < 0.171
        ]
        # white cores and contrast are correlated. Require two distinct planes.
        if len(same) < (2 if unanimous and symbol == "1" else 3) or len(set(q["mode"] for q in same)) < 2:
            continue
        if top is not None and abs(top["centre"] - m["cx"]) > 0.19:
            return
        centre = float(np.median([q["cx"] for q in same]))
        top = dict(
            symbol=symbol,
            views=len(same),
            planes=sorted(set(q["mode"] for q in same)),
            centre=round(centre, 4),
            left=round(float(np.median([q["left"] for q in same])), 4),
            right=round(float(np.median([q["right"] for q in same])), 4),
        )
    return top


def widen(image, d, proof):
    shape = unproject(image, d)
    if not shape:
        return
    a, w, h, mat = shape
    left = min(0.0, proof["left"] - 0.013)
    right = max(w / h, proof["right"] + 0.013)
    vertices = np.float32([[left, 0], [right, 0], [right, 1], [left, 1]]) * h + h
    q = cv2.perspectiveTransform(vertices[None], np.linalg.inv(mat))[0]
    if not np.isfinite(q).all() or np.any(q < 0.0) or np.any(q >= image.shape[1::-1]):
        return
    return dict(d, poly=q, width=d["height"] * (right - left), center=q.mean(0))


def reconcile(image, d, q, folder, expired):
    if expired() or q is None:
        return d, None
    if q.get("planes") and "core" in q["planes"] and q.get("count", 0) >= 7 and "." in q["text"]:
        return d, q
    votes = vote(image, d, folder, expired)
    if expired():
        return d, None
    if not votes:
        return d, q
    text = q["text"]
    if all(t == text for t, p in votes):
        return d, q
    support = [p for t, p in votes if t == text]
    ranks = Counter(t for t, p in votes if t and p > 0.46)
    competing = [(t, n) for t, n in ranks.items() if t != text]
    if not competing:
        return d, q
    rival, n = max(competing, key=lambda x: x[1])
    if n <= 1 and len(support) >= 3:
        return d, q
    if rival != "" and n >= 4 and rival in ("1" + text, text + "1", "-" + text, "." + text):
        sign = rival[0] if rival[1:] == text else "1"
        side = "r" if rival[:-1] == text else "l"
        unanimous = all(t == rival and p > 0.975 for t, p in votes)
        match = consistent(trace(image, d), side, sign, unanimous)
        if match and sum(p >= 0.85 and t == rival for t, p in votes) >= 4:
            expanded = widen(image, d, match)
            if expanded is not None:
                return expanded, dict(
                    q, text=rival, tight_text=text, physical_extension=match, context_views=n
                )
        return d, None
    if n >= 4 and len(support) <= 2:
        return d, None
    if n >= 2 and "." not in text and rival.replace(".", "") == text and len(support) < 5:
        return d, None
    return d, q
