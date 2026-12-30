"""Locate a degree sign and C/F separately from numeric-dot and ordinary letters."""

import cv2
import numpy as np
from collections import Counter
from . import control_readout as cr


def degree_boxes(view, h, w):
    """Candidate degree next to a printed or luminous C or F, touching neither digit."""
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(view)
    strength = cv2.max(cv2.subtract(r, g), cv2.subtract(g, r))
    peak = cv2.max(g, r)
    k = max(2, int(h * 0.14)) * 2 + 1
    base = cv2.GaussianBlur(gray, (k, k), k / 3)
    for channel, limits in (
        (cv2.subtract(gray, base), (9, 15, 22, 35, 49)),
        (gray, (69, 96, 129)),
        (cv2.subtract(base, gray), (20, 38)),
        (strength, (70, 110, 153)),
        (peak, (75, 131, 170)),
    ):
        for limit in limits:
            mask = np.uint8(channel >= limit)
            Y, X = np.asarray(view.shape[:2]) * 0.5
            x0 = int(X + 0.5 * w)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
            for x, y, ww, hh, n in stats[1:]:
                if not x0 - 0.48 * h <= x <= x0 + 1.22 * h or not Y - 1.02 * h <= y <= Y - 0.082 * h:
                    continue
                if not 0.034 * h <= min(ww, hh) or max(ww, hh) > 0.25 * h or n < 6:
                    continue
                if not 0.56 < ww / hh < 1.72 or n < 0.28 * ww * hh:
                    continue
                # Locate illuminated segments, even if the F is four pieces.
                l = x + ww
                u = x + min(round(ww * 5.45 + 0.08 * h), round(0.86 * h))
                left = max(0, l - round(0.01 * h))
                v0 = y - int(hh * 0.68)
                z = y + min(round(hh * 6.4 + 0.08 * h), round(0.85 * h))
                if v0 < 1 or z > Y * 2 - 1 or u > X * 2 - 1:
                    continue
                part = mask[v0:z, left:u]
                if part.size == 0:
                    continue
                # Keep consecutive components in the F region only.
                occ = np.nonzero(part.sum(0) >= 2)[0]
                if len(occ) < 3 or occ[0] > 0.164 * h:
                    continue
                right = next(
                    (a + 1 for a, b in zip(occ, occ[1:]) if b - a > max(0.042 * h, 0.58 * ww)),
                    occ[-1] + 1,
                )
                yy, xx = np.where(part[:, :right])
                if len(yy) < 18:
                    continue
                xt = left + int(xx.min())
                xr = left + int(xx.max()) + 1
                yt = v0 + int(yy.min())
                yr = v0 + int(yy.max()) + 1
                if abs(yt - y) > 0.124 * h or yr == z or xr == u:
                    continue
                if not 0.16 * h <= yr - yt <= 0.71 * h or not 0.36 < (xr - xt) / (yr - yt) < 1.16:
                    continue
                if not 1.88 < (yr - yt) / hh < 6.52 or (xt - l) > 0.57 * (yr - yt):
                    continue
                if not 0.65 < (xr - x) / (yr - yt) < 1.84:
                    continue
                box = (int(x), int(min(y, yt)), xr, yr)
                yield mask[yt:yr, xt:xr], box


def stroke(mask):
    a = cv2.resize(mask.astype("f"), (32, 44), interpolation=1)
    left = float(np.mean(a[7:38, :16].max(1)))
    right = float(np.mean(a[15:29, 21:].max(1)))
    top = float(np.mean(a[:13, 10:26].max(0)))
    mid = float(np.mean(a[15:30, 12:28].max(0)))
    bot = float(np.mean(a[33:, 10:26].max(0)))
    if left < 0.46 or right > 0.48 or top < 0.59:
        return
    if bot > 0.56 and mid < 0.32:
        return "°C"
    if mid > 0.53 and bot < 0.36:
        return "°F"


def read(image, row, net, expired, verbose=False, confirm=None):
    ref = cr.reference_basis(image, row)
    if not ref or expired():
        return
    view, m, h, w = cr.around(image, ref)
    items = []
    votes = {}
    for mask, box in degree_boxes(view, h, w):
        u = stroke(mask)
        if not u:
            continue
        x, y, r, b = box
        margin = max(1, round((b - y) * 0.081))
        for edge in (box, (max(0, x - margin), y, r, b)):
            if edge not in votes:
                items.append((edge, 2))
                votes[edge] = Counter()
            votes[edge][u] += 1
        if len(items) >= 28:
            break
    verified = []
    if confirm:
        from . import side_proof as second

        observations = second.check(view, items, confirm, expired)
    else:
        observations = cr.inspect_isolated(view, items, net, expired)
    for label, avg, low, box, _ in observations:
        if label not in cr.TEMPERATURE or avg < 0.895 or low < 0.47 or not votes[box][label]:
            continue
        n = votes[box][label]
        if n < 2 and (avg < 0.975 or low < 0.9):
            continue
        x, t, r, b = box
        a = np.array([[x, t], [x, b], [r, t], [r, b]]) @ m[:, :2].T + m[:, 2]
        if (a < 0).any() or (a >= image.shape[1::-1]).any():
            continue
        bbox = np.r_[a.min(0), a.max(0)] / np.tile(image.shape[1::-1], 2)
        verified.append(
            dict(
                token=label,
                bbox=bbox.tolist(),
                score=round(avg, 5),
                floor=round(low, 5),
                count=n,
                parts=2,
                proof="degree_mark_and_letter",
            )
        )
    if verified and len({e["token"] for e in verified}) == 1:
        return max(verified, key=lambda z: (z["count"], z["score"]))


def verified_shapes(image, row, expired):
    ref = cr.reference_basis(image, row)
    if not ref or expired():
        return
    view, m, h, w = cr.around(image, ref)
    counts = Counter()
    found = []
    for mask, box in degree_boxes(view, h, w):
        t = stroke(mask)
        if not t:
            continue
        x, y, r, b = box
        dx = (x - 0.5 * (view.shape[1] + w)) / h
        dy = (y - 0.5 * view.shape[0]) / h
        if not (-0.14 < dx < 0.46 and -0.93 < dy < -0.125 and 0.21 < (b - y) / h < 0.72):
            continue
        patch = view[y:b, x:r]
        # An emitting suffix must also be visible in colour. A passive C/F
        # next to an adjustment button cannot pass the paired-segment test.
        sat = cv2.subtract(cv2.max(patch[:, :, 1], patch[:, :, 2]), patch[:, :, 0])
        if (sat > 81).mean() < 0.08:
            continue
        found.append((t, box, dx, dy))
        counts[t] += 1
    if not found:
        return
    k, n = counts.most_common(1)[0]
    if n < 3 or n < 0.75 * len(found):
        return
    support = [o for o in found if o[0] == k]
    box = np.median([v[1] for v in support], axis=0)
    x, y, r, b = box
    if np.std([v[2] for v in support]) > 0.039 or np.std([v[3] for v in support]) > 0.039:
        return
    corners = np.array([[x, y], [x, b], [r, y], [r, b]]) @ m[:, :2].T + m[:, 2]
    bbox = np.r_[corners.min(0), corners.max(0)] / np.tile(image.shape[1::-1], 2)
    if np.min(bbox) < 0 or np.max(bbox) > 1:
        return
    return dict(
        token=k,
        bbox=bbox.tolist(),
        count=n,
        dx=float(np.mean([v[2] for v in support])),
        dy=float(np.mean([v[3] for v in support])),
        height=(b - y) / h,
        parts=2,
    )


def matched(image, one, two, expired):
    a = verified_shapes(image, one, expired)
    if not a:
        return
    b = verified_shapes(image, two, expired)
    if not b or a["token"] != b["token"]:
        return
    if abs(a["dx"] - b["dx"]) > 0.27 or abs(a["dy"] - b["dy"]) > 0.265:
        return
    if min(a["height"], b["height"]) < 0.67 * max(a["height"], b["height"]):
        return
    dx = abs(a["bbox"][2] - b["bbox"][2])
    if dx > 1.55 * max(q["bbox"][2] - q["bbox"][0] for q in (a, b)):
        return
    return dict(a, other=b, proof="corresponding_segment_letters")
