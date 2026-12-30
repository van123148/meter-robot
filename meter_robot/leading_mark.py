"""Verify leading point marks on crowded fractional scales from native rectangular crops."""

import cv2
import numpy as np

from .dial_landmarks import blend, group


def dot_on_left(frame, position, axes, inspect=None):
    u, v = axes
    w, h = map(np.linalg.norm, axes)
    if h < 6.5 or not 0.18 < w / h < 2 or u[0] * v[1] - u[1] * v[0] < 0.67 * w * h:
        return False
    mat = np.column_stack([u * h / w, v]) / 36.0
    tile = cv2.warpAffine(
        frame,
        np.column_stack([mat, position - mat @ [65.0, 35.0]]),
        (113, 70),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    if inspect is not None:
        inspect.append(gray)
    lo, hi = np.percentile(gray, [3, 97])
    contrast = hi - lo
    if contrast < 27:
        return False
    if np.median(gray) < 0.5 * (lo + hi):
        gray = 255 - gray
    # Compute robust contrast bounds ONCE per crop (identical across all threshold q values)
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    n_px = gray.size
    a = float(min(255, int(np.searchsorted(cdf, 0.04 * n_px))))
    b = float(min(255, int(np.searchsorted(cdf, 0.94 * n_px))))
    count = 0
    for q in (0.32, 0.38, 0.43, 0.50, 0.55, 0.62) if h < 15 else (0.40, 0.55, 0.66):
        mask = np.uint8(gray < (a + (b - a) * q))
        _, _, stats, cents = cv2.connectedComponentsWithStats(mask)
        choices = [
            i
            for i, (x, y, d, e, z) in enumerate(stats)
            if i
            and 15 <= e <= 56
            and 5 <= d <= 42
            and 65 <= z
            and abs(cents[i, 0] - 65) < 14
            and abs(cents[i, 1] - 35) < 12
        ]
        if len(choices) != 1:
            continue
        j = choices[0]
        left, top, width, height, pixels = stats[j]
        for i, (x, y, d, e, z) in enumerate(stats):
            if not i or j == i or y + e >= 69 or x < 2:
                continue
            gap = (left - x - d) / height
            offset = (cents[i, 1] - top) / height
            # A one-pixel mark on a small slanted typeface can sit directly below
            # the left overhang. Require a separate compact component, still near
            # the baseline, in at least two contrast masks and at three labels.
            if (
                h < 15
                and -0.16 < gap < 0.37
                and 0.55 < offset < 1.12
                and 0.043 < d / height < 0.26
                and 0.05 < e / height < 0.25
                and 0.45 < d / e < 1.9
                and z / (d * e) > 0.41
                and 0.007 < z / pixels < 0.22
                and cents[i, 0] < left + 0.15 * width
                and not (x + d > left and offset < 0.78)
            ):
                count += 1
                break
            if (
                0 < gap < 0.415
                and 0.68 < offset < 1.11
                and 0.077 < d / height < 0.298
                and 0.07 < e / height < 0.299
                and 0.55 < d / e < 1.67
                and z / (d * e) > 0.44
                and 0.014 < z / pixels < 0.295
            ):
                count += 1
                break
    return count >= 2


def leading_decimals(image, views, marks):
    if len(marks) < 3:
        return marks
    candidates = [
        m for m in marks if len(m["word"]) == 1 and m["word"] in "123456789" and m["score"] > 0.47
    ]
    if len({v["i"] for v in candidates}) < 3:
        return marks
    gs = group(views, "numeral", 0.042, 0.225)
    support = {}
    for item in candidates:
        i = item["i"]
        if i in support or i >= len(gs):
            continue
        g = gs[i]
        if len(g) < 2:
            continue
        positions = [(blend(g, "xy"), blend(g, "axes"))] + [(p["xy"], p["axes"]) for p in g[:4]]
        observed = sum(dot_on_left(image, pos, ax) for pos, ax in positions)
        if observed >= max(2, 0.58 * len(positions)):
            support[i] = observed
    if len(support) < 3:
        return marks
    by_index = {}
    for m in candidates:
        if m["i"] in support and m["score"] > by_index.get(m["i"], {}).get("score", 0):
            by_index[m["i"]] = m
    ordered = sorted(by_index.values(), key=lambda v: v["at"])
    d = np.diff([m["value"] for m in ordered])
    dt = np.diff([m["at"] for m in ordered])
    if min(dt) < 0.035 or min(abs(d)) == 0 or min(d) * max(d) <= 0:
        return marks
    slopes = abs(d) / dt
    if max(slopes) > 1.95 * min(slopes) or np.ptp([m["at"] for m in ordered]) < 0.235:
        return marks
    # Each leading point is visible on its own glyph, across multiple sizes. Never divide by
    # ten based on the value of a single terminal or on a presumed electrical range.
    return [
        dict(m, value=m["value"] * 0.1, word="." + m["word"], point_views=support[m["i"]])
        if m["i"] in support and len(m["word"]) == 1 and m["word"] in "123456789"
        else m
        for m in marks
    ]
