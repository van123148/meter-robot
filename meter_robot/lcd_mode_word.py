"""Read an explicit VAC/VDC/ADC/etc. label adjacent to the main LCD row."""

import cv2, numpy as np
from . import mode_legend as ml


def straighten(image, p):
    dims = np.asarray(image.shape[1::-1])
    box = p.get("screen_bbox")
    row = p.get("primary_row_bbox") or p.get("reading_bbox") or p.get("bbox")
    if row is None or box is None or len(box) != 4 or len(row) != 4:
        return
    r = np.asarray(row, float).reshape(2, 2) * dims
    b = np.asarray(box, float).reshape(2, 2) * dims
    if not np.isfinite([*b, *r]).all() or np.any(r[0] >= r[1]) or np.any(b[0] >= b[1]):
        return
    angle = float(p.get("rotation_deg") or 0)
    if not np.isfinite(angle):
        return
    tilt = abs(angle) % 180
    if min(abs(tilt - 90), tilt, abs(180 - tilt)) > 6:
        return
    span = np.maximum(np.rint(b[1] - b[0]).astype(int), 0)
    if tilt > 45 and tilt < 135:
        span = span[::-1]
    if min(span) < 39 or max(span) > 1780 or np.prod(span) > 1_200_000:
        return
    center = b.mean(0)
    m = cv2.getRotationMatrix2D(tuple(center), angle, 1.0)
    m[:, 2] += span * 0.5 - center
    strip = cv2.warpAffine(image, m, tuple(map(int, span)), flags=cv2.INTER_LINEAR, borderMode=1)
    v = np.float64([r[0], r[1], [r[0, 0], r[1, 1]], [r[1, 0], r[0, 1]]]) @ m[:, :2].T + m[:, 2]
    left, top = v.min(0)
    right, bottom = v.max(0)
    height = bottom - top
    if (
        height < 24
        or height > 0.87 * span[1]
        or right - left < 1.1 * height
        or left < -0.1 * height
        or right > span[0] + 0.1 * height
    ):
        return
    return strip, (left, top, right, bottom), cv2.invertAffineTransform(m)


def clusters(image, row):
    """Propose whole words. Scan connected components across several thresholds.
    Include a potential prefix on the left, never shorten the word to a suffix."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    left, top, right, bottom = row
    h = bottom - top
    pad = max(5, round(0.29 * h)) | 1
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.62)
    options = [
        cv2.morphologyEx(smooth, op, cv2.getStructuringElement(cv2.MORPH_RECT, (pad, pad)))
        for op in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT)
    ]
    for side, ink in enumerate(options):
        for level in (6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 29, 34, 42, 52, 66, 83, 105, 132, 164):
            mask = np.uint8(ink >= level)
            n, ids, stats, centers = cv2.connectedComponentsWithStats(mask)
            if n > 10000:
                continue
            items = []
            for x, y, w, d, count in stats[1:].tolist():
                if (
                    count < 6
                    or d < max(0.097 * h, 4)
                    or d > 0.55 * h
                    or w < 2
                    or w > 1.8 * h
                    or min(x, y) < 1
                    or x + w >= gray.shape[1] - 1
                    or y + d >= gray.shape[0] - 1
                ):
                    continue
                cx = x + w / 2
                cy = y + d / 2
                if (
                    not left - 0.85 * h < cx < right + 1.52 * h
                    or not top - 0.82 * h < cy < bottom + 0.48 * h
                ):
                    continue
                if cy > top + 0.125 * h and cx < right - 0.23 * h and cy < bottom - 0.035 * h:
                    continue
                items.append((x, y, w, d, count))
            candidates = []
            for x, y, w, d, n in items:
                if d < max(0.16 * h, 7) or d > 0.48 * h:
                    continue
                lane = [
                    i
                    for i in items
                    if abs((i[1] + i[3] / 2) - (y + d / 2)) < 0.29 * d and 0.44 * d < i[3] < 1.45 * d
                ]
                u, l = x, x + w
                prev = None
                while prev != (u, l):
                    prev = u, l
                    for a, b, c, e, z in lane:
                        if a <= l + 0.58 * d and a + c >= u - 0.58 * d:
                            u = min(u, a)
                            l = max(l, a + c)
                sub = [i for i in lane if u <= i[0] < l]
                if not sub or len(sub) > 6:
                    continue
                v = min(i[1] for i in sub)
                j = max(i[1] + i[3] for i in sub)
                dy = j - v
                dx = l - u
                if not (
                    1.82 < dx / dy < 4.65
                    and max(0.165 * h, 7) <= dy < 0.54 * h
                    and 0.142 < sum(i[4] for i in sub) / (dx * dy) < 0.695
                ):
                    continue
                region = (u, v, l, j)
                if region in candidates:
                    continue
                candidates.append(region)
                yield dict(
                    xy=np.array([u + l, v + j]) * 0.5,
                    axes=np.diag([dx, dy]),
                    region=region,
                    threshold=level,
                    side=side,
                    parts=len(sub),
                )


LIVE_MODES = frozenset(("VAC", "VDC", "ADC", "AAC", "mVAC", "mVDC", "mADC", "mAAC"))


def prefix_clear(image, row, tag):
    """Check for actual foreground in the extra letter cell. An empty cell
    may shift a centred word classifier even though no prefix is printed."""
    x, y, r, b = tag["region"]
    d = b - y
    width = round(1.28 * d)
    if x <= width:
        return False
    k = max(5, round(0.29 * (row[3] - row[1]))) | 1
    op = cv2.MORPH_TOPHAT if tag["side"] else cv2.MORPH_BLACKHAT
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink = cv2.morphologyEx(cv2.GaussianBlur(gray, (3, 3), 0.62), op, np.ones((k, k), np.uint8))
    # Ignore a thin border at the very top. A lower-case prefix is aligned
    # on the same baseline, whereas the upper row may graze the crop.
    context = ink[y + int(0.18 * d) : b, x - width : x - 1]
    # Glare can reduce the contrast of the smaller letter independently.
    # Check aligned foreground over a range of levels, including the much
    # fainter outlines that the main caption threshold would miss.
    weak = context >= np.clip(0.51 * tag["threshold"], 7.0, 11.0)
    strong = context >= max(6.0, 0.70 * tag["threshold"])
    stroke = np.max(np.mean(weak, 0))
    return bool(
        strong.mean() < 0.044
        and np.max(strong.sum(0)) < 0.31 * d
        and stroke < 0.66
        and weak.mean() < 0.19
    )


def select(image, row, folder, expired):
    if expired():
        return
    tags = list(clusters(image, row))
    if len(tags) > 125 or not tags or expired():
        return
    words = ml.read(image, tags, folder, expired)
    top = [
        (q, t)
        for q, t in zip(tags, words)
        if t
        and t["unit"]
        and t["word"] in LIVE_MODES
        and t["score"] >= 0.88
        and t["hits"] >= 7
        and q["parts"] >= 2
    ]
    if len(top) < 3 or expired():
        return
    mode = top[0][1]["word"]
    if any(t["word"] != mode or q["side"] != top[0][0]["side"] for q, t in top):
        return
    if len(set(q["threshold"] for q, t in top)) < 3:
        return
    if max(t["score"] for q, t in top) < 0.966 or np.median([t["score"] for q, t in top]) < 0.94:
        return
    whole = [q for q, t in top if q["parts"] >= len(mode)]
    if len(whole) < 2:
        return
    best = max(whole, key=lambda q: q["axes"][0, 0])
    h = best["axes"][1, 1]
    u = best["region"][0]
    if (
        u < 0.83 * h
        or best["region"][2] + 0.25 * h > image.shape[1]
        or not 0.64 < best["axes"][0, 0] / (h * len(mode)) < 1.38
    ):
        return
    if any(np.linalg.norm(q["xy"] - best["xy"]) > 0.38 * h for q, t in top):
        return
    # No second live indication or strong prefix on a wider crop.
    for t in words:
        if (
            t
            and t["score"] > 0.73
            and t["hits"] >= 6
            and (
                t["word"] in ("HOLD", "MAX", "MIN", "REL")
                or (t["unit"] and t["unit"] != top[0][1]["unit"])
            )
        ):
            return
    wide = [
        dict(xy=best["xy"] - [0.5 * pad * h, 0], axes=best["axes"] + np.diag([pad * h, 0]))
        for pad in (0.17, 0.34, 0.60, 0.93)
    ]
    other = ml.read(image, wide, folder, expired)
    if not other or expired():
        return
    if any(t and t["unit"] and t["word"] != mode and t["score"] > 0.71 for t in other):
        return
    if not mode.startswith("m") and not prefix_clear(image, row, best):
        return
    if sum(1 for t in other if t and t["word"] == mode and t["score"] > 0.67) < 2:
        return
    from . import screen_mode

    context = screen_mode.compare(folder, image, best, mode)
    if not context or expired():
        return
    return best, dict(
        method="screen_mode_word",
        mode=mode,
        support=len(top),
        context=context,
        word_score=max(t["score"] for q, t in top),
        extended_views=len(other),
    )


def supplement(reader, image, p):
    from .field_review import publish_unit

    if not p.get("screen_bbox") or p.get("unit") or reader._over_budget():
        return p
    aligned = straighten(image, p)
    if aligned is None:
        return p
    frame, row, rev = aligned
    out = select(frame, row, reader.root / "models", reader._over_budget)
    if not out or reader._over_budget():
        return p
    tag, proof = out
    l, t, r, b = tag["region"]
    coords = np.float64([[l, t], [l, b], [r, t], [r, b]]) @ rev[:, :2].T + rev[:, 2]
    box = (np.r_[coords.min(0), coords.max(0)] / np.tile(image.shape[1::-1], 2)).clip(0, 1).tolist()
    return publish_unit(p, ml.UNITS[proof["mode"]], "displayed_mode_legend", box, proof)
