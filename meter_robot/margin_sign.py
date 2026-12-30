"""Recover a detached minus independently of blank leading digit positions."""

import numpy as np
import cv2
from . import row_letters as ink


def shape(image, q, xy):
    """Require a compact active bar at the predicted location, on clear glass.

    Thin outlines of inactive electrodes and the DC icon (bar with dashes)
    are dangerous. Require a solid fill at several relative thresholds.
    """
    h = q["h"]
    axis = q["axes"] / 100.0
    if h < 18 or min(xy) < 0.13 * h:
        return
    if min(q["wh"] - xy) < 0.13 * h:
        return

    def scan(at, w, h):
        m = np.column_stack((axis, at - axis @ np.array([w, h]) * 0.5))
        a = cv2.warpAffine(
            image, m, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
        )
        return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)

    band = scan(q["center"], int(np.clip(q["aspect"] * 90.0, 70, 420)), 86)
    low, bg = np.percentile(band, [14, 72])
    span = bg - low
    if span < 22:
        return
    region = scan(xy, 104, 68)
    pads = [np.percentile(a, 64) for a in [region[10:20, 44:60], region[48:58, 44:60]]]
    base = min(pads)
    contrast = base - np.percentile(region[28:40, 46:58], 19)
    if contrast < max(21.0, 0.56 * span):
        return
    checks = []
    for f in (0.30, 0.42, 0.53, 0.63, 0.72):
        mask = np.uint8(region < base - span * f)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        for x, y, w, h, pixels in stats[1:]:
            if not (12 <= w <= 60 and 3 <= h <= 18 and 1.56 < w / h < 9.4 and x > 0 and x + w < 104):
                continue
            if abs((x + 0.5 * w) - 52) > 8 or abs((y + 0.5 * h) - 34) > 6 or pixels < 0.74 * w * h:
                continue
            if mask[y - 9 : y - 1, x : x + w].mean() > 0.175:
                continue
            below = mask[y + h + 1 : y + h + 13, x : x + w]
            if below.mean() > 0.095 or below.mean(1).max() > 0.33:
                continue
            checks.append([int(w), int(h)])
            break
    if len(checks) >= 3:
        return dict(
            bar_dimensions=checks[len(checks) // 2],
            checks=len(checks),
            contrast_ratio=round(float(contrast / span), 3),
        )


def add(image, q, rows):
    if not q["agree"] or q["text"].startswith("-") or q["h"] < 20 or q["present"] < 0.8:
        return
    if not q["unit"] or q["g"][0]["lit"] > 0.2 or q["pane"] < 0.35:
        return
    for row in rows:
        if q["index"] == row["index"]:
            continue
        b = row["e"].get("verified") or {}
        a = row["e"].get("read") or {}
        sign = b.get("labels", {}).get("sign", {})
        if sign.get("score", 0.0) < 0.97 or sign.get("stable", 0) < 4:
            continue
        if a.get("text") != "-" + q["text"] or a.get("votes", 0) < 3 or a["share"] < 0.48:
            continue
        if not b.get("text", "").startswith("-") or (
            a["text"] != b["text"] and not any(v[0] == a["text"] for v in b["second"])
        ):
            continue
        if len(row["g"]) < 2:
            continue
        origin = np.asarray(sign["center"])
        x, y = ink.inside(q, origin)
        distance = -q["aspect"] * 0.5 - x
        if not 0.12 < distance < 2.36 or abs(y) > 0.155:
            continue
        view = ink.describe(row["g"], q["wh"])
        if not view or not 0.72 < view["h"] / q["h"] < 1.3 or q["dir"] @ view["dir"] < 0.96:
            continue
        right = ink.inside(q, np.mean(view["quad"][[1, 2]], 0))
        if abs(right[0] - q["aspect"] * 0.5) > 0.28 or abs(right[1]) > 0.17:
            continue
        # A decimal point must remain in place when the margin is added.
        if "." in q["text"]:
            dot = b["labels"].get("dot", {}).get("center")
            d = q["e"]["verified"]["labels"].get("dot", {}).get("center")
            if d is None or dot is None or np.linalg.norm(np.array(d) - dot) > 0.18 * q["h"]:
                continue
        bar = shape(image, q, origin)
        if bar:
            q.update(
                text=a["text"],
                basis="detached_sign",
                sign=dict(
                    bar,
                    center=(origin / q["wh"]).tolist(),
                    alternate=a["text"],
                    extra_margin_heights=round(float(distance), 3),
                ),
            )
            return


def near_frame(image, v):
    """A minus can touch the dark laminate. Measure the ink relative to
    the same columns above and below the midline, rather than requiring
    an isolated connected component. Exclude DC and dashed icons."""
    e = v["e"]
    a = e.get("read") or {}
    b = e.get("verified") or {}
    if not a or not b or a["text"].startswith("-") or b["text"] != "-" + a["text"]:
        return
    if not e.get("stable") or min(a["share"], b["share"]) < 0.84 or min(a["support"], b["support"]) < 4:
        return
    if min(a["strong"], b["strong"]) < 10 or min(v["context"]["median"], v["reality"]["median"]) < 0.78:
        return
    if v["h"] < 32 or v["g"][0]["lit"] > 0.16:
        return
    sign = b.get("labels", {}).get("sign", {})
    if sign.get("stable", 0) < 0.72 * b["votes"] or sign.get("score", 0) < 0.965:
        return
    xy = np.array(sign["center"])
    x, y = ink.inside(v, xy)
    if abs(y) > 0.088 or abs(x + 0.5 * v["aspect"]) > 0.35:
        return
    px = v["axes"] / 100.0
    m = np.column_stack([px, xy - px @ [46, 34]])
    z = cv2.warpAffine(
        image, m, (94, 69), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )
    g = cv2.cvtColor(z, cv2.COLOR_BGR2GRAY).astype("f")
    span = np.percentile(g, 93) - np.percentile(g, 7)
    if span < 42:
        return
    upper = np.median(g[13:24], 0)
    lower = np.median(g[44:55], 0)
    core = np.median(g[31:37], 0)
    diff = np.minimum(upper, lower) - core
    hits = 0
    proof = None
    for k in [0.28, 0.37, 0.46, 0.55]:
        runs = np.where(np.diff(np.r_[0, (diff > k * span).astype(int), 0]))[0].reshape(-1, 2)
        for l, r in runs:
            if not 9 <= r - l <= 42 or abs(0.5 * (l + r) - 46) > 7.5:
                continue
            if min(upper[l:r].mean(), lower[l:r].mean()) < core[l:r].mean() + 0.39 * span:
                continue
            # A continuous border must lie to the left, followed by a
            # short unlit gap on the right before the number starts.
            profile = np.median(g[:, l:r], 1)
            if not np.any(np.median(g[7:60, max(0, l - 16) : l], 0) < profile[34] + 0.18 * span):
                continue
            if np.percentile(g[31:37, r : r + 7], 65) < profile[34] + 0.33 * span:
                continue
            threshold = np.median(profile[30:37]) + 0.41 * span
            center = np.where(np.diff(np.r_[0, (profile < threshold).astype(int), 0]))[0].reshape(-1, 2)
            ranges = [(a1, b1) for a1, b1 in center if a1 <= 34 < b1]
            if not ranges:
                continue
            t, u = ranges[0]
            if not (4 <= u - t <= 16 and 1.0 <= (r - l) / (u - t) <= 6.4 and abs(0.5 * (t + u) - 34) < 4.7):
                continue
            if np.any(profile[u + 4 : u + 13] < threshold) or np.any(profile[t - 11 : t - 4] < threshold):
                continue
            proof = dict(
                center=(xy / v["wh"]).tolist(), type="edge_bar", width=int(r - l), height=int(u - t)
            )
            hits += 1
            break
    if (
        proof
        and hits >= 3
        and (
            proof["width"] >= 1.26 * proof["height"]
            or b["support"] >= 5
            and sign["stable"] >= 0.91 * b["votes"]
            and span >= 50
        )
    ):
        v.update(
            text=b["text"],
            basis="frame_touching_minus",
            grade=3,
            agree=True,
            present=float(0.72 * v["reality"]["median"] + 0.28 * v["context"]["median"]),
            support=a["strong"] + b["strong"],
            approved=False,
            sign=dict(proof, checks=hits),
        )
