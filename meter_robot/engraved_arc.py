"""Electrical instruments with a lower, box-divided scale.

Use rows of closed cells as optical observations only. The numerical
intervals and the active unit have to be seen separately.
"""

from collections import Counter
import cv2
import numpy as np


def arc_candidates(plane, sigma, cut):
    smooth = cv2.GaussianBlur(plane, (0, 0), sigma)
    fg = (smooth.astype("f") - plane) > cut
    n, lab, st, center = cv2.connectedComponentsWithStats(np.uint8(~fg))
    if n > 3000:
        return []
    h, w = plane.shape
    good = (st[:, 0] > 1) & (st[:, 1] > 1) & (st[:, 0] + st[:, 2] < w - 1) & (st[:, 1] + st[:, 3] < h - 1)
    good &= (st[:, 4] >= max(12, w * w * 0.000102)) & (st[:, 4] < w * w * 0.0069)
    good &= (st[:, 2] > np.maximum(2, 0.135 * st[:, 3])) & (st[:, 2] < 2.52 * st[:, 3])
    good &= (st[:, 3] > max(4, w * 0.013)) & (st[:, 3] < min(w * 0.105, h * 0.284))
    good &= st[:, 4] > 0.26 * st[:, 2] * st[:, 3]
    good &= (center[:, 1] > 0.17 * h) & (center[:, 1] < 0.88 * h)
    ids = np.where(good)[0]
    if not 12 <= len(ids) <= 150:
        return []
    ids = ids[np.argsort(center[ids, 0])]
    xy = center[ids]
    ht = st[ids, 3].astype("f")
    distances = xy[None, :, :] - xy[:, None, :]
    dx, dy = np.moveaxis(distances, -1, 0)
    match = (dx > 0.182 * np.minimum(ht[None, :], ht[:, None])) & (
        dx < 2.33 * np.maximum(ht[None, :], ht[:, None])
    )
    match &= (abs(dy) < 0.84 * dx + 1.0) & (
        np.minimum(ht[None, :], ht[:, None]) > 0.52 * np.maximum(ht[None, :], ht[:, None])
    )
    score = [1] * len(ids)
    links = [-1] * len(ids)
    for i in range(len(ids)):
        for j in np.flatnonzero(match[:, i]):
            if score[j] + 1 <= score[i]:
                continue
            t = links[j]
            if t >= 0:
                if abs(dy[j, i] / dx[j, i] - dy[t, j] / dx[t, j]) > 0.38:
                    continue
                if min(dx[t, j], dx[j, i]) < 0.41 * max(dx[t, j], dx[j, i]):
                    continue
            score[i] = score[j] + 1
            links[i] = int(j)
    paths = []
    consumed = set()
    for i in np.argsort(-np.array(score)):
        if score[i] < 12:
            break
        seq = []
        while i >= 0:
            seq.append(i)
            i = links[i]
        if any(j in consumed for j in seq):
            continue
        seq = seq[::-1]
        pts = xy[seq]
        width = float(np.ptp(pts[:, 0]))
        if width < 0.42 * w:
            continue
        h0 = float(np.median(ht[seq]))
        if np.ptp(ht[seq]) > 0.85 * h0:
            continue
        # Weighted algebraic circle fit, followed by an actual distance check.
        mat = np.column_stack([2 * pts, np.ones(len(pts))])
        u, v, d = np.linalg.lstsq(mat, (pts**2).sum(1), rcond=None)[0]
        if d + u * u + v * v <= 0:
            continue
        r = np.sqrt(d + u * u + v * v)
        if not 0.613 * width < r < 2.2 * width or v > pts[:, 1].min():
            continue
        if not pts[0, 0] + 0.18 * width < u < pts[-1, 0] - 0.18 * width:
            continue
        dif = np.linalg.norm(pts - [u, v], axis=1) - r
        if np.max(abs(dif)) > 0.21 * h0 or np.std(dif) > 0.099 * h0:
            continue
        x = np.arctan2(pts[:, 0] - u, pts[:, 1] - v) * r
        if np.max(np.diff(x)) > 2.14 * h0 or min(np.diff(x)) < 0.17 * h0:
            continue
        if abs(x[0] + x[-1]) > 0.39 * width:
            continue
        consumed.update(seq)
        paths.append(
            dict(
                pivot=np.array([u, v]),
                radius=float(r),
                centers=pts,
                step=h0,
                s=x,
                residual=float(np.std(dif)),
                height=ht[seq],
                level=cut,
            )
        )
    return paths


def locate(plane):
    width = plane.shape[1]
    sigma = float(np.clip(width / 62.0, 2.35, 10.5))
    bright = np.percentile(plane, 82.0)
    if bright < 122:
        return
    items = []
    for level in (0.043, 0.062, 0.078, 0.094):
        paths = arc_candidates(plane, sigma, float(level * bright))
        if len(paths) > 1:
            return
        items.extend(paths)
    if len(items) < 2:
        return
    best = max(items, key=lambda m: len(m["s"]) - 0.5 * m["residual"] / m["step"])
    scale = best["step"]
    for v in items:
        difference = np.linalg.norm(v["pivot"] - best["pivot"])
        if difference > 2.12 * scale or abs(v["radius"] - best["radius"]) > 2.1 * scale:
            return
        if max(abs(v["s"][0] - best["s"][0]), abs(v["s"][-1] - best["s"][-1])) > 1.93 * scale:
            return
    best["arc_votes"] = len(items)
    return best


def grid_to_xy(track, s, d):
    r = track["radius"]
    theta = s / r
    return track["pivot"] + np.stack([(r + d) * np.sin(theta), (r + d) * np.cos(theta)], axis=-1)


def unwrap(plane, track):
    """Rectify the local ruler and its printed legends at native-pixel offsets."""
    height = track["step"]
    s0 = track["s"][0] - 2.95 * height
    s1 = track["s"][-1] + 2.95 * height
    scale = 24.0 / height
    up = 172
    down = 115
    x = np.arange(round((s1 - s0) * scale)) / scale + s0
    y = (np.arange(up + down) - up) / scale
    pts = grid_to_xy(track, x[None, :], y[:, None])
    gray = cv2.remap(
        plane, pts[:, :, 0].astype("f"), pts[:, :, 1].astype("f"), cv2.INTER_CUBIC, borderMode=1
    )
    return dict(
        gray=gray, xx=x, yy=y, step=24, up=up, scale=scale, bins=(track["s"] - s0) * scale, arc=track
    )


def find_marks(strip):
    gray = strip["gray"]
    y = strip["up"]
    h = strip["step"]
    c = strip["bins"]
    norm = cv2.GaussianBlur(gray, (0, 0), 0.31 * h).astype("f") - gray
    field = norm[y - 8 : y + 8]
    score = field.mean(0)
    # Midpoints of open cells give ordered non-overlapping search windows
    # for all strokes, including the two ends. A hole alone is not a tick.
    points = []
    for i in range(len(c) + 1):
        l0 = c[i - 1] if i else c[0] - 1.27 * (c[1] - c[0])
        r0 = c[i] if i < len(c) else c[-1] + 1.3 * (c[-1] - c[-2])
        l, r = round(l0 + 0.12 * (r0 - l0)), round(r0 - 0.12 * (r0 - l0)) + 1
        if not 4 < l < r - 1 < gray.shape[1] - 5:
            return
        x = int(np.argmax(score[l:r])) + l
        if score[x] < 16 or (field[:, x - 1 : x + 2].max(1) > 13).mean() < 0.7:
            return
        if score[x] < max(score[l - 2], score[r + 1]) + 9:
            return
        points.append(x)
    pts = np.array(points)
    if np.min(np.diff(pts)) < 0.265 * h:
        return
    extensions = norm[y + round(0.79 * h) : y + round(1.53 * h)]
    base = extensions.mean(0)
    long = []
    for i, x in enumerate(points):
        z = int(np.argmax(base[x - 4 : x + 5])) + x - 4
        coverage = np.mean(extensions[:, z - 1 : z + 2].max(1) > 16.0)
        if coverage > 0.74 and base[z] > max(18.0, score[x] * 0.36):
            long.append(i)
    if len(long) < 4:
        return
    return pts, long


def group_print(gray, below, up, h):
    """Independent connected letter runs before binding a unit or value."""
    ink = cv2.GaussianBlur(gray, (0, 0), h * 0.52).astype("f") - gray
    for cut in (19.0, 34.0, 48.0):
        n, ids, st, centers = cv2.connectedComponentsWithStats(np.uint8(ink > cut))
        glyphs = []
        dots = []
        for i, (x, y, b, d, p) in enumerate(st[1:].tolist(), 1):
            if x <= 1 or x + b >= gray.shape[1] - 1 or d < 3 or b < 2 or p < 7:
                continue
            if below:
                if not up + 0.93 * h < y < up + 3.52 * h:
                    continue
                if d < 0.705 * h:
                    if p < 0.7 * h * h:
                        dots.append((x, y, b, d))
                    continue
                if d > 2.81 * h or not 0.102 * d < b < 1.31 * d:
                    continue
            else:
                if y + d > up - 1.04 * h or y < 0.5 * h or not 0.44 * h <= d <= 1.86 * h:
                    continue
                if not 0.1 * d < b < 1.86 * d:
                    continue
            if p < 0.12 * b * d or p > 0.924 * b * d:
                continue
            glyphs.append([x, y, x + b, y + d])
        groups = []
        for x, y, r, b in sorted(glyphs):
            for group in groups:
                x0, y0, r0, b0 = group[-1]
                z = min(b - y, b0 - y0)
                if z < 0.65 * max(b - y, b0 - y0) or abs(b + y - b0 - y0) > 0.39 * z:
                    continue
                gap = 0.49 * z if below else 0.935 * z
                if not -0.17 * z <= x - r0 <= gap:
                    continue
                group.append([x, y, r, b])
                break
            else:
                groups.append([[x, y, r, b]])
        for g in groups:
            x, y = np.min(g, axis=0)[:2]
            r, b = np.max(g, axis=0)[2:]
            if below and not 1 <= len(g) <= 4:
                continue
            if not below and not 1 <= len(g) <= 14:
                continue
            if below and any(
                (
                    x - 0.285 * (b - y) < u + 0.5 * w < r + 0.258 * (b - y)
                    and y + 0.29 * (b - y) < t + 0.5 * d < b + 0.20 * (b - y)
                    and 0.088 * (b - y) < max(w, d) < 0.48 * (b - y)
                    and min(w, d) > 1
                )
                for u, t, w, d in dots
            ):
                continue
            yield dict(rect=list(map(int, [x, y, r, b])), count=len(g), cut=cut)


def numbers(strip, net, expired):
    gray = strip["gray"]
    ranges = []
    tiles = []
    props = list(group_print(gray, True, strip["up"], strip["step"]))
    if not 5 <= len(props) <= 50 or expired():
        return []
    for q in props:
        x, y, r, b = q["rect"]
        if min(x, y) < 5 or r + 5 > gray.shape[1] or b + 4 > gray.shape[0]:
            continue
        for scale in (1.0, 1.245, 1.47):
            for pad in (2, 4):
                z = gray[y - pad : b + pad, x - pad : r + pad]
                tiles.append(cv2.resize(z, None, fx=scale, fy=1.0, interpolation=cv2.INTER_CUBIC))
        ranges.append(q)
    ocr = []
    for k in range(0, len(tiles), 60):
        if expired():
            return []
        ocr.extend(net.read(tiles[k : k + 60]))
    words = []
    for ix, z in enumerate(ranges):
        x, y, r, b = z["rect"]
        h = b - y
        res = ocr[6 * ix : 6 * ix + 6]
        c = Counter(k[0] for k in res if k and k[1] > 0.82 and k[0].isdigit() and len(k[0]) == z["count"])
        if not c:
            continue
        text, weight = c.most_common(1)[0]
        if weight < 3 or (len(text) > 1 and text.startswith("0")):
            continue
        if any(k and k[1] > 0.959 and k[0] != text for k in res):
            continue
        center = (x + r) * 0.5
        g = next((v for v in words if abs(center - v["x"]) < 0.34 * h), None)
        if g and g["word"] != text:
            return []
        if g is None:
            g = dict(x=float(center), value=float(text), word=text, box=z["rect"], cuts=set(), votes=0)
            words.append(g)
        g["votes"] += weight
        g["cuts"].add(z["cut"])
    return sorted([v for v in words if len(v["cuts"]) >= 2 and v["votes"] >= 7], key=lambda v: v["x"])


def unit_word(strip, folder, expired, hand):
    from .arc_exclusion import occluded_prefix
    from . import face_units as fu, inscriptions as ii
    from .measurement_units import UNIT_QUANTITY

    gray = strip["gray"]
    center = gray.shape[1] * 0.5
    props = list(group_print(gray, False, strip["up"], strip["step"]))
    tags = []
    regions = []
    for z in props:
        l, t, r, b = z["rect"]
        h = b - t
        if not 0.53 < (r - l) / h < 12.5 or abs((l + r) * 0.5 - center) > 0.18 * gray.shape[1]:
            continue
        if h < 0.605 * strip["step"] or z["count"] == 2 and (r - l) > 4 * h:
            continue
        if min(l, gray.shape[1] - r) < 0.12 * gray.shape[1]:
            continue
        tags.append(dict(xy=np.float64([0.5 * (l + r), 0.5 * (t + b)]), axes=np.diag([r - l, b - t])))
        regions.append(z)
    if not 2 <= len(tags) <= 36 or expired():
        return
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    direct = fu.words(image, tags, folder, expired)
    alternate = ii.read(image, tags, folder, expired)
    found = []
    for z, a, b in zip(regions, direct, alternate):
        if not a or not b or not a.get("unit") or a["unit"] != b["unit"]:
            continue
        if min(a["score"], b["score"]) < 0.942 or min(a["hits"], b["hits"]) < 7:
            continue
        if UNIT_QUANTITY.get(a["unit"]) not in ("current", "voltage"):
            continue
        # Do not accept the last letter of a possible unrecognized SI prefix.
        size = z["count"]
        if size <= 3 and size != len(a["unit"]):
            continue
        found.append((z, a, b))
    if len({a["unit"] for z, a, b in found}) != 1:
        return
    for z, a, b in sorted(found, key=lambda t: -(t[0]["rect"][2] - t[0]["rect"][0])):
        if any(
            t["cut"] != z["cut"] and np.max(np.abs(np.subtract(t["rect"], z["rect"]))) < 5
            for t, _, _ in found
        ):
            masked = a["unit"] in ("A", "V") and occluded_prefix(strip, props, z["rect"], hand)
            return dict(
                unit=None if masked else a["unit"],
                masked_prefix=masked,
                box=z["rect"],
                recognition=a,
                check=b,
                cuts=len({t["cut"] for t, u, w in found}),
            )


def conflict(lines, delta, marks, y, h, hand):
    """A partial competing hand is evidence of ambiguity even with a broken
    edge. Check for a second long, contrast-supported trace towards the scale."""
    for x0, y0, x1, y1 in lines[:, 0]:
        if y0 > y1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        if y0 > y - 2.56 * h or y1 - y0 < 1.61 * h or y1 < y - 2.14 * h:
            continue
        slope = (x1 - x0) / (y1 - y0)
        if abs(slope) > 0.45:
            continue
        hit = x0 + slope * (y - y0)
        if not marks[0] - 0.26 * h < hit < marks[-1] + 0.26 * h:
            continue
        if abs(hit - hand["at"]) < 0.74 * h:
            continue
        yy = np.arange(max(y - 5 * h, int(y0)), y - round(0.78 * h))
        xx = hit + slope * (yy - y)
        if xx.min() < h or xx.max() >= delta.shape[1] - h:
            continue
        vals = delta[yy[:, None], np.rint(xx).astype(int)[:, None] + np.arange(-16, 17)]
        peak = vals[:, 8:25].max(1)
        clear = np.median(vals[:, [0, 1, 2, -1, -2, -3]], axis=1)
        good = (peak > 20) & (peak - clear > 23)
        if good.mean() > 0.72 and good[-h:].mean() > 0.64:
            return True
    return False


def ink_plane(gray):
    # Fit light and dark modes per instrument instead of removing dark ink
    # by global histogram equalization. Lift a pale shadow but keep the ruler.
    fg, bg = np.percentile(gray, [3.0, 86.0])
    space = bg - fg
    if space < 64 or bg < 130:
        return
    tone = (np.arange(256) - fg) / space
    curve = np.clip((tone - 0.20) / 0.44, 0.0, 1.0)
    return cv2.LUT(gray, np.uint8(np.rint(30.0 + 200.0 * curve)))


def continuous_track(strip, marks):
    """Trace the dark core even when the outer edges merge with a shadow.
    A qualifying core extends across three separated sections and terminates
    within the ruler. Long lines extending below the ruler remain ineligible."""
    gray = strip["gray"]
    y = strip["up"]
    h = strip["step"]
    sg = cv2.GaussianBlur(gray, (3, 3), 0.75)
    ridge = cv2.GaussianBlur(sg, (0, 0), 0.50 * h).astype("f") - sg
    # Enter a candidate from either edge. Refit its center on rows at half
    # maximum contrast and require actual support on both sides of the line.
    lines = cv2.createLineSegmentDetector().detect(sg)[0]
    if lines is None or len(lines) > 760:
        return
    yy = np.arange(y - 3 * h, y - round(0.68 * h))
    dx = np.arange(-18, 19)
    traces = []
    for x0, y0, x1, y1 in lines[:, 0].astype(float):
        if y0 > y1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        if y1 - y0 < 1.63 * h or y1 < y - 2.5 * h or y0 > y - 2.35 * h:
            continue
        slope = (x1 - x0) / (y1 - y0)
        if abs(slope) > 0.26:
            continue
        hit = x0 + slope * (y - y0)
        if not marks[0] - 0.12 * h < hit < marks[-1] + 0.12 * h:
            continue
        for stage in range(2):
            x = np.rint(hit + slope * (yy - y)).astype(int)
            if x.min() < h or x.max() >= gray.shape[1] - h:
                break
            field = ridge[yy[:, None], x[:, None] + dx]
            zone = field[:, 10:27]
            peak = zone.max(1)
            floor = np.maximum(field[:, :4].mean(1), field[:, -4:].mean(1))
            good = (peak > 46.0) & (peak - floor > 40.0)
            weights = np.maximum(zone - 0.68 * peak[:, None], 0.0)
            z = x + (weights @ dx[10:27]) / np.maximum(weights.sum(1), 0.01)
            if good.sum() < 1.68 * h:
                break
            m, b = np.polyfit(yy[good] - y, z[good], 1)
            slope, hit = m, b
        else:
            err = np.abs(z - (hit + slope * (yy - y)))
            good &= err < 2.1
            if np.mean(good) < 0.84 or min(np.mean(v) for v in np.array_split(good, 3)) < 0.67:
                continue
            if not marks[0] + 0.34 * h < hit < marks[-1] - 0.34 * h:
                continue
            if abs(slope) > 0.24:
                continue
            resid = float(np.percentile(err[good], 91))
            if resid > 1.44:
                continue
            yy1 = np.arange(y - 3 * h, y - round(0.68 * h))
            center = np.rint(hit + slope * (yy1 - y)).astype(int)
            profile = sg[yy1[:, None], center[:, None] + dx]
            inner = profile[:, 17:20].mean(1)
            left = profile[:, 5:9].mean(1) - inner
            right = profile[:, 28:32].mean(1) - inner
            ok = (left > 52) & (right > 52)
            if np.mean(ok) < 0.76 or np.mean(ok[-12:]) < 0.67:
                continue
            edge_y = np.arange(y - round(0.84 * h), y - round(0.56 * h))
            edge_x = np.rint(hit + slope * (edge_y - y)).astype(int)
            if (ridge[edge_y[:, None], edge_x[:, None] + np.arange(-2, 3)].max(1) > 32).mean() < 0.7:
                continue
            below = np.arange(y + round(0.87 * h), y + round(2.4 * h))
            below_x = np.rint(hit + slope * (below - y)).astype(int)
            if (ridge[below[:, None], below_x[:, None] + np.arange(-3, 4)].max(1) > 28).mean() > 0.8:
                continue
            # Any competing core with similar support makes the result ambiguous.
            traces.append(
                dict(
                    at=float(hit),
                    origin=[float(hit - 3 * h * slope), float(y - 3 * h)],
                    slope=float(slope),
                    coverage=round(float(ok.mean()), 4),
                    residual=round(resid, 3),
                    contrast=round(float(np.median(peak[good])), 3),
                    edges=1,
                    method="lateral_contrast",
                )
            )
    if not traces or np.ptp([m["at"] for m in traces]) > 0.275 * h:
        return
    best = min(traces, key=lambda t: t["residual"])
    if conflict(lines, ridge, marks, y, h, best):
        return
    best["edges"] = len(traces)
    return best


def shaft(strip, marks):
    """Track the ridge of a dark hand up to its actual contact with the ruler.
    Work in the unwrapped frame to distinguish a one-cell tick from a long shaft."""
    gray = strip["gray"]
    y = strip["up"]
    h = strip["step"]
    if gray.shape[1] < 6 * h:
        return
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None or len(lines) > 960:
        return
    gg = gray.astype("f")
    delta = cv2.GaussianBlur(gg, (0, 0), 0.45 * h) - gg
    results = []
    for line in lines[:, 0]:
        x0, y0, x1, y1 = map(float, line)
        if y0 > y1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        if not y0 < y - 2.87 * h or y1 - y0 < 2.12 * h or not y - 0.94 * h < y1 <= y + 0.65 * h:
            continue
        slope = (x1 - x0) / (y1 - y0)
        if abs(slope) > 0.32:
            continue
        hit = x0 + slope * (y - y0)
        if not marks[0] + h * 0.32 < hit < marks[-1] - h * 0.32:
            continue
        yy = np.arange(max(y - 5 * h, int(y0)), y - round(0.61 * h))
        xx = hit + slope * (yy - y)
        if xx.min() < h or xx.max() >= gray.shape[1] - h:
            continue
        dx = np.arange(-16, 17)
        q = delta[yy[:, None], np.rint(xx).astype(int)[:, None] + dx]
        peak = q[:, 9:24].max(1)
        clear = np.median(q[:, [0, 1, 2, -1, -2, -3]], axis=1)
        high = (peak > 23) & (peak - clear > 24)
        if np.mean(high) < 0.83 or min(np.mean(g) for g in np.array_split(high, 3)) < 0.72:
            continue
        weight = np.maximum(0, q[:, 9:24] - peak[:, None] * 0.53)
        x = np.rint(xx) + (weight @ dx[9:24]) / np.maximum(weight.sum(1), 0.01)
        valid = (weight.sum(1) > 9) & high
        if valid.sum() < 2 * h:
            continue
        m, b = np.polyfit(yy[valid] - y, x[valid], 1)
        err = np.percentile(abs(x[valid] - b - m * (yy[valid] - y)), 91)
        if abs(m) > 0.31 or err > 1.68:
            continue
        ref = np.percentile(peak[valid], 33) - np.median(clear[valid])
        results.append(
            dict(
                at=float(b),
                origin=[float(b + m * (min(yy) - y)), float(min(yy))],
                slope=float(m),
                coverage=round(float(np.mean(high)), 4),
                residual=round(float(err), 3),
                contrast=round(float(ref), 3),
            )
        )
    if not results or np.ptp([z["at"] for z in results]) > 0.25 * h:
        return
    best = min(results, key=lambda v: v["residual"])
    best["edges"] = len(results)
    if best["edges"] < 2 or conflict(lines, delta, marks, y, h, best):
        return
    return best


def anchored_value(strip, ticks, major, numbers, hand):
    """Bind each printed word to one long stroke. Work only between two
    consecutive visible major marks. Neither endpoint is assumed to be zero."""
    if len(numbers) < 3 or not hand:
        return
    baseline = np.median([q["box"][3] - q["box"][1] for q in numbers])
    center = np.median([q["box"][3] for q in numbers])
    targets = []
    for q in numbers:
        l, t, r, b = q["box"]
        if abs(b - center) > 0.23 * baseline or abs((b - t) / baseline - 1.0) > 0.23:
            return
        dist = np.abs(ticks[major] - q["x"])
        i = int(np.argmin(dist))
        if dist[i] > 0.69 * baseline:
            continue
        if len(dist) > 1 and min(np.delete(dist, i)) < max(0.28 * baseline, dist[i] * 1.44):
            return
        if targets and targets[-1][0] >= i:
            return
        targets.append((i, major[i], q))
    if len(targets) < 3:
        return
    nums = np.array([q["value"] for i, j, q in targets])
    if not (np.all(np.diff(nums) > 0.0) or np.all(np.diff(nums) < 0.0)):
        return
    xs = [ticks[j] for i, j, q in targets]
    hit = hand["at"]
    j = int(np.searchsorted(xs, hit))
    if j <= 0 or j >= len(targets):
        return
    i = j - 1
    a, m, left = targets[i]
    b, n, right = targets[j]
    if b != a + 1 or not 2 <= n - m <= 25:
        return
    nearby = np.diff(ticks[m : n + 1])
    if min(nearby) < 0.56 * max(nearby):
        return
    # Require a second equal-sized subdivision of the same printed step
    # immediately before or after the interval containing the pointer.
    count = n - m
    step = (right["value"] - left["value"]) / count

    def witness(q, r):
        u0, v0, w0 = targets[q]
        u1, v1, w1 = targets[r]
        return (
            u0 + 1 == u1
            and count == v1 - v0
            and np.isclose((w1["value"] - w0["value"]) / (v1 - v0), step, rtol=0.001)
        )

    equal_step = (i > 0 and witness(i - 1, i)) or (j + 1 < len(targets) and witness(j, j + 1))
    if not equal_step:
        # A distinct end section can have a different step or a different
        # number of minor divisions. It must be printed and fully visible.
        if i == 0 and a == 0 and m == 0:
            panel = targets[:4]
        elif j == len(targets) - 1 and n == len(ticks) - 1:
            panel = targets[-4:][::-1]
        else:
            return
        if len(panel) < 4 or count < 3 or np.ptp(nearby) > 0.27 * np.mean(nearby):
            return
        if any(v["votes"] < 9 for _, _, v in panel[:2]):
            return
        if any(abs(v["x"] - ticks[edge]) > 0.42 * baseline for _, edge, v in panel[:2]):
            return
        sections = np.abs(np.diff([a for a, _, _ in panel]))
        divisions = np.abs(np.diff([b for _, b, _ in panel]))
        increments = np.diff([v["value"] for _, _, v in panel])
        if max(sections) != 1 or divisions[1] != divisions[2] or divisions[1] < 3:
            return
        if not np.isclose(increments[1], increments[2], rtol=0.001):
            return
        relative = increments[0] / increments[1]
        if not 0.2 <= relative <= 5.0:
            return
        if not np.isclose(
            max(relative, 1.0 / relative), round(max(relative, 1.0 / relative)), rtol=0.001
        ):
            return

    if hand["contrast"] < 26.0 or hand["residual"] > 0.12 * min(nearby):
        return
    k = int(np.clip(np.searchsorted(ticks, hit) - 1, m, n - 1))
    frac = float((hit - ticks[k]) / (ticks[k + 1] - ticks[k]))
    value = left["value"] + (k - m + frac) * step
    return dict(
        value=float(value),
        lower_index=int(i),
        upper_index=int(j),
        labels=targets,
        step=float(step),
        subdivisions=int(count),
        fraction=float(frac),
        index=k,
        step_proof="adjacent_equal_step" if equal_step else "marked_end_section",
        bounds=[float(left["value"] + (k - m) * step), float(left["value"] + (k - m + 1) * step)],
        interval=[float(left["value"]), float(right["value"])],
        positions=[int(ticks[k]), int(ticks[k + 1])],
    )


def single_lower_scale(plane, folder, expired, numeral):
    if expired() or numeral is None or min(plane.shape) < 67 or plane.shape[1] < 160:
        return
    if not 0.756 < plane.shape[1] / plane.shape[0] < 4.9:
        return
    track = locate(plane)
    alt = None
    if not track and not expired():
        alt = ink_plane(plane)
        if alt is not None:
            track = locate(alt)
    if not track or expired():
        return
    strip = unwrap(plane, track)
    marks = find_marks(strip)
    if not marks and alt is not None:
        marks = find_marks(unwrap(alt, track))
    if marks is None:
        return
    ticks, major = marks
    hand = shaft(strip, ticks) or continuous_track(strip, ticks)
    if not hand or expired():
        return
    values = numbers(strip, numeral, expired)
    proposal = anchored_value(strip, ticks, major, values, hand)
    if proposal is None or expired():
        return
    from .arc_exclusion import second_hand
    from .shaft_continuation import through_line

    if through_line(plane, strip, hand) or second_hand(plane, strip, hand) or expired():
        return
    unit = unit_word(strip, folder, expired, hand)
    if not unit or expired():
        return
    return dict(strip=strip, hand=hand, estimate=proposal, unit=unit, ticks=ticks)


def output(res, prior, proposal, xy, wh):
    from .measurement_units import UNIT_QUANTITY, inspection_result

    d = res["strip"]
    hand = res["hand"]
    unit = res["unit"]
    estimate = res["estimate"]
    track = d["arc"]

    def point(x, y):
        s = d["xx"][0] + x / d["scale"]
        r = (y - d["up"]) / d["scale"]
        return ((xy + grid_to_xy(track, s, r)) / wh).tolist()

    def box(b):
        l, t, r, u = b
        pts = np.asarray([point(x, y) for x in (l, 0.5 * (l + r), r) for y in (t, u)])
        return np.clip(np.r_[pts.min(0), pts.max(0)], 0.0, 1.0).tolist()

    labels = []
    for i, j, s in estimate["labels"]:
        labels.append(
            dict(
                value=s["value"],
                word=s["word"],
                votes=s["votes"],
                views=len(s["cuts"]),
                index=int(j),
                bbox=box(s["box"]),
                tick=point(res["ticks"][j], d["up"]),
            )
        )
    at = hand["at"]
    shaft = dict(
        origin=point(*hand["origin"]),
        hit=point(at, d["up"]),
        coverage=hand["coverage"],
        residual=hand["residual"],
        contrast=hand["contrast"],
        matched_edges=hand["edges"],
        tracing=hand.get("method", "edge_pair"),
    )
    detail = {k: v for k, v in estimate.items() if k not in ("labels", "positions", "value")}
    detail.update(
        observed_ticks=len(res["ticks"]),
        anchors=labels,
        axis=shaft,
        arc_detections=track["arc_votes"],
        fit_residual=round(track["residual"], 3),
        adjacent_ticks=[point(x, d["up"]) for x in estimate["positions"]],
    )
    label = unit["unit"]
    quantity = UNIT_QUANTITY.get(label)
    origin = (track["pivot"] + xy) / wh
    # The center of the printed arc may lie outside a crop. A scale's center
    # of curvature is not necessarily the mechanical pivot of the hand.
    if min(origin) >= 0 and max(origin) <= 1:
        detail["arc_center_xy_normalized"] = origin.tolist()
    if not all(0 <= v <= 1 for v in shaft["hit"] + shaft["origin"]):
        return prior
    result = dict(
        kind="pointer",
        status="candidate",
        read_path="lower_engraved_scale",
        geometry_method="unwrapped_cell_interpolation",
        value=estimate["value"],
        printed_value=estimate["value"],
        unit=label,
        quantity=quantity,
        instrument_type="ammeter" if quantity == "current" else "voltmeter",
        instrument_type_source="printed_legend",
        unit_evidence="paired_engraved_inscription",
        unit_checks={k: v for k, v in unit.items() if k != "box"},
        unit_bbox=box(unit["box"]),
        multiplier=1.0,
        bbox=proposal["bbox"],
        tip_xy_normalized=shaft["hit"],
        shaft_start_xy_normalized=shaft["origin"],
        local_anchor_xy_normalized=[
            labels[k]["tick"] for k in (estimate["lower_index"], estimate["upper_index"])
        ],
        local_anchor_values=estimate["interval"],
        anchor_values=[x["value"] for x in labels],
        graduation_evidence=detail,
        observed_scale_interval=sorted(estimate["interval"]),
        reading_basis="with_unit",
        alarm=None,
        confidence=None,
        confidence_calibrated=False,
        estimate_only=True,
        experimental=True,
        acceptance_passed=False,
        proposal_confidence=float(proposal["score"]),
    )
    if unit.get("masked_prefix"):
        result.update(
            unit_evidence="unit_prefix_obscured",
            reading_basis="scale_only",
            unit_prefix_uncertain=True,
            review_required=True,
            optical_only=True,
            instrument_type="electrical_meter",
            multiplier=None,
        )
    for key in ("scene_route", "classification", "localization"):
        if key in prior:
            result[key] = prior[key]
    return inspection_result(result)


def review(image, prior, folder, expired, numeral):
    from .panel_roles import valid_input
    from .instrument_scene import valid_box

    if (
        expired()
        or not valid_input(prior)
        or prior.get("kind") != "pointer"
        or prior.get("status") != "unreadable"
        or prior.get("value") is not None
        or prior.get("unit")
        or prior.get("instruments")
        or prior.get("station_id")
        or prior.get("measurements")
        or prior.get("target_face")
        or prior.get("alarm") is not None
        or prior.get("scale_selection_uncertain")
        or prior.get("configured_range")
        or prior.get("active_range")
    ):
        return prior
    faces = prior.get("electrical_face_proposals") or []
    if len(faces) != 1 or not valid_box(faces[0].get("bbox")):
        return prior
    prop = faces[0]
    if prop.get("score", 0.0) < 0.36:
        return prior
    wh = np.asarray(image.shape[1::-1])
    x, y, l, b = np.rint(np.tile(wh, 2) * prop["bbox"]).astype(int)
    if min(x, y) < 0 or l > wh[0] or b > wh[1] or min(l - x, b - y) < 67:
        return prior
    if l - x > 1300 or b - y > 1400:
        return prior
    plane = cv2.cvtColor(image[y:b, x:l], cv2.COLOR_BGR2GRAY)
    # A scaled view can separate adjacently printed short strokes. Never
    # compare the enlarged image to reference values or change the true scale.
    scales = (1.0, 1.36, 1.72, 2.08) if plane.shape[1] < 480 else (1.0, 0.77)
    for factor in scales:
        if expired():
            return prior
        sample_plane = (
            plane
            if factor == 1.0
            else cv2.resize(
                plane,
                None,
                fx=factor,
                fy=factor,
                interpolation=cv2.INTER_CUBIC if factor > 1 else cv2.INTER_AREA,
            )
        )
        sample = single_lower_scale(sample_plane, folder, expired, numeral)
        if sample and not expired():
            ratio = np.array(sample_plane.shape[1::-1]) / np.array(plane.shape[1::-1])
            # Remap measured coordinates without assuming an exact resize ratio.
            item = output(sample, prior, prop, np.array([x, y]) * ratio, wh * ratio)
            if item is not prior:
                item["graduation_evidence"]["resample_factor"] = factor
                return item
    return prior
