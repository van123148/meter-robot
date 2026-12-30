"""Physical validation of a dark single scale. Test for the gap between terminal ticks."""

import cv2, math
import numpy as np
from collections import Counter
from itertools import combinations


def point(b):
    x, y, w, h = b
    return np.array([x + 0.5 * w, y + 0.5 * h])


def diff(theta, angle):
    return (theta - angle + np.pi) % (2 * np.pi) - np.pi


def aligned(image, row):
    """Use original image coordinates to distinguish a real printed arc from an unprinted gap."""
    x = row.get("pivot_xy_normalized")
    y = row.get("tip_xy_normalized")
    if np.shape(x) != (2,) or np.shape(y) != (2,):
        return
    wh = np.array(image.shape[1::-1])
    c = wh * x
    t = wh * y
    scale = float(np.linalg.norm(t - c))
    if scale < 40 or not np.isfinite(scale):
        return
    side = 302.0
    k = side / scale
    ax = np.float64([[k, 0, 448.0 - k * c[0]], [0, k, 448.0 - k * c[1]]])
    result = cv2.warpAffine(image, ax, (896, 896), flags=1, borderMode=0)
    return result, cv2.invertAffineTransform(ax), np.arctan2(*(t - c)[::-1]) % (2 * np.pi)


def dark(view):
    z = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    mask = np.zeros((896, 896), "u1")
    cv2.circle(mask, (448, 448), 334, 255, -1)
    cv2.circle(mask, (448, 448), 137, 0, -1)
    arr = z[mask > 0]
    return np.median(arr) < 95 and np.percentile(arr, 96) - np.median(arr) > 83


def make_masks(view):
    b, g, r = cv2.split(view)
    value = cv2.max(cv2.max(g, r), b)
    grey = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    channel = cv2.max(grey, cv2.subtract(g, cv2.min(r, b)))
    for a in (channel, grey, value):
        obj = a[141:755, 141:755]
        low, high = np.percentile(obj, (43, 99.65))
        if high - low < 86:
            continue
        for k in (0.41, 0.68):
            yield np.uint8(a >= low + k * (high - low))


def marks(mask, wide=False):
    """Find long or short radial strokes. Return measured ends, not a scale assumption."""
    n, lab, stats, centres = cv2.connectedComponentsWithStats(mask)
    out = []
    center = np.array([448, 448])
    for j, (l, u, w, h, a) in enumerate(stats[1:], 1):
        if a < 24 or max(w, h) > 142 or min(w, h) < 2:
            continue
        if not 11 <= np.hypot(w, h) < 137:
            continue
        ray = centres[j] - center
        radius = np.linalg.norm(ray)
        if not 215 < radius < 404:
            continue
        yh, xw = np.where(lab[u : u + h, l : l + w] == j)
        z = np.column_stack((xw + l, yh + u)) - center
        axis = ray / radius
        normal = np.array([-axis[1], axis[0]])
        q = z @ axis
        y = z @ normal
        width = np.ptp(y) + 1
        length = np.ptp(q) + 1
        if length < 11 or width > max(37, 24 + length * 0.25):
            continue
        if length < 1.42 * width or a < 0.415 * length * width:
            continue
        if width > len(y) * 0.13:
            continue
        x0, x1 = np.percentile(q, (18, 82))
        a1 = z[q >= x1].mean(0)
        a0 = z[q <= x0].mean(0)
        line = a1 - a0
        if line @ axis < 0.89 * np.linalg.norm(line):
            continue
        out.append(
            dict(
                angle=np.arctan2(*ray[::-1]) % (2 * np.pi),
                d=float(length),
                t=float(width),
                size=float(a),
                r=float(radius),
                axis=axis,
                inner=float(q.min()),
                outer=float(q.max()),
                center=centres[j],
                end=a1,
                origin=a0,
                coord=(l, u, w, h),
            )
        )
    return sorted(out, key=lambda x: x["angle"])


def largest_hole(items):
    theta = np.array([q["angle"] for q in items])
    gaps = np.diff(np.r_[theta, theta[0] + 2 * np.pi])
    j = int(gaps.argmax())
    return gaps[j], items[j + 1 :] + items[: j + 1]


def split_visible(row, tip):
    if len(row) < 16:
        return
    gap, seq = largest_hole(row)
    if not math.radians(24) < gap < math.radians(161):
        return
    theta = np.unwrap([q["angle"] for q in seq])
    pitch = np.diff(theta)
    if not 0.022 < np.median(pitch) < 0.36:
        return
    if min(pitch) < 0.39 * np.median(pitch) or max(pitch) > 2.5 * np.median(pitch):
        return
    if abs(diff(tip, theta[0])) < abs(diff(tip, theta[-1])):
        side = "start"
        den = np.median(pitch[:5])
        offset = diff(tip, theta[0]) / den
    else:
        side = "end"
        den = np.median(pitch[-5:])
        offset = diff(theta[-1], tip) / den
    return dict(seq=seq, gap=float(gap), side=side, offset=float(offset), pitch=float(den))


def connected_run(items):
    """An uninterrupted arc with one gap. Letter strokes are not angular samples."""
    if len(items) < 15:
        return
    med = np.median([q["r"] for q in items])
    chain = [r for r in items if abs(r["r"] - med) < 0.145 * med]
    if len(chain) < 15:
        return
    angles = np.float64([r["angle"] for r in chain])
    angles = np.r_[angles, angles[0] + 2 * np.pi]
    delta = np.diff(angles)
    pitch = np.median(delta)
    if not 0.022 < pitch < 0.293:
        return
    breaks = np.flatnonzero((delta < 0.49 * pitch) | (delta > 1.58 * pitch))
    if not len(breaks):
        return
    lengths = np.diff(np.r_[breaks, breaks[0] + len(chain)])
    k = lengths.argmax()
    if lengths[k] < len(chain) * 0.89 or len(chain) - lengths[k] > 4:
        return
    seq = [chain[j % len(chain)] for j in range(breaks[k] + 1, breaks[k] + int(lengths[k]) + 1)]
    theta = np.unwrap([q["angle"] for q in seq])
    if not np.radians(185) < theta[-1] - theta[0] < np.radians(329):
        return
    # Width and pitch must repeat along the arc. Any missing internal
    # segment, including a partly exposed first or last block, breaks the fit.
    lens = np.float64([q["d"] for q in seq])
    spans = np.diff(theta)
    m = np.median(lens)
    if not 0.26 * m < lens.min() or lens.max() < 1.5 * m:
        return
    long = np.where(lens >= m * 1.52)[0]
    if len(long) < 5:
        return
    jump = np.diff(long)
    rep = int(round(float(np.median(jump))))
    if not 2 <= rep <= 20:
        return
    if np.count_nonzero(jump == rep) < max(4, len(jump) - 1) or min(jump) < rep - 1 or max(jump) > rep:
        return
    if long[0] != 0 or long[-1] != len(seq) - 1:
        return
    short_first = jump[0] == rep - 1
    short_last = jump[-1] == rep - 1
    if short_first and short_last:
        return
    if not np.all(jump[int(short_first) : len(jump) - int(short_last)] == rep):
        return
    if not 0.75 < min(spans[1:-1]) / pitch and len(spans) > 4:
        return
    if np.ptp(spans[1:-1]) > 0.36 * pitch:
        return
    if abs(spans[0] / pitch - 1.0) > 0.39 and not short_first:
        return
    if abs(spans[-1] / pitch - 1.0) > 0.39 and not short_last:
        return
    # A needle touching a stop may cover the first / last tick. An adjacent
    # regular series must still reach the same visible stroke. Do not infer
    # any numerical value here (particularly not a presumed zero).
    locs = np.arange(len(seq), dtype=float)
    if short_first:
        locs[0] -= 1.0
    if short_last:
        locs[-1] += 1.0
    return dict(
        seq=seq,
        angles=theta,
        order=locs,
        majors=long,
        step=rep,
        pitch=float(pitch),
        gap=2 * np.pi - theta[-1] + theta[0],
    )


def rank_mask(v, needle):
    opts = []
    for i, m in enumerate(make_masks(v)):
        result = connected_run(marks(m))
        if result:
            theta = result["angles"]
            raw = needle + 2 * np.pi * round((np.mean(theta) - needle) / (2 * np.pi))
            delta = min(abs(theta[0] - raw), abs(theta[-1] - raw)) / result["pitch"]
            if delta > 1.12:
                continue
            result.update(mask_id=i, delta=float(delta), tip=raw)
            opts.append(result)
    return opts


def regions(mask):
    """Recover grouped horizontal printed legends for numeric confirmation."""
    n, lab, st, ct = cv2.connectedComponentsWithStats(mask)
    tags = []
    for j, (l, t, w, h, a) in enumerate(st[1:], 1):
        if a < 41 or w < 4 or h < 14 or h > 87 or w > 184 or not 0.116 < w / h < 4.67:
            continue
        if not 136 < np.linalg.norm(ct[j] - 448) < 304:
            continue
        if min(l, t) < 5:
            continue
        tags.append([int(l), int(t), int(l + w), int(t + h)])
    tags.sort()
    groups = []
    for j, b in enumerate(tags):
        x, y, r, t = b
        ht = t - y
        for g in groups:
            x0, y0, r0, t0 = g[-1]
            if (
                abs((t + y) - (t0 + y0)) < 0.50 * ht
                and 0.66 * ht < t0 - y0 < 1.46 * ht
                and -0.17 * ht < x - r0 < 0.41 * ht
                and r - g[0][0] < 4.1 * ht
            ):
                g.append(b)
                break
        else:
            groups.append([b])
    for g in groups:
        x = min(b[0] for b in g)
        y = min(b[1] for b in g)
        r = max(b[2] for b in g)
        t = max(b[3] for b in g)
        d = t - y
        if 15 <= d <= 79 and 0.23 < (r - x) / d < 3.9:
            yield np.int32([x, y, r, t])


def words(view, numeral):
    regions_by = []
    tiles = []
    for i, m in enumerate(make_masks(view)):
        if i > 3:
            break
        for rect in regions(m):
            x, y, r, b = rect
            h = b - y
            if min(x, y) < 12 or max(r, b) > 883:
                continue
            index = len(tiles)
            for a in (
                255 - 255 * m,
                255 - cv2.cvtColor(view[y - 13 : b + 13, x - 13 : r + 13], cv2.COLOR_BGR2GRAY),
            ):
                for margin in (2, min(10, round(h * 0.15))):
                    tile = (
                        a[y - margin : b + margin, x - margin : r + margin]
                        if a.shape == m.shape
                        else a[13 - margin : -13 + margin, 13 - margin : -13 + margin]
                    )
                    tiles.append(tile)
            regions_by.append((index, rect))
    if not tiles:
        return []
    results = numeral.read(tiles)
    seen = []
    for i, rect in regions_by:
        options = Counter()
        for r in results[i : i + 4]:
            if not r or r[1] < 0.72:
                continue
            text = r[0]
            if len(text) > 1 and text[0] == "0" and text[1].isdigit():
                continue
            if not text.isdigit() and (text.count(".") != 1 or not text.replace(".", "").isdigit()):
                continue
            options[text] += 1
        if not options:
            continue
        x, y, r, b = rect
        theta = np.arctan2(0.5 * (y + b) - 448, 0.5 * (x + r) - 448) % (2 * np.pi)
        pt = 0.5 * (rect[:2] + rect[2:])
        g = next((v for v in seen if np.linalg.norm(v["p"] - pt) < 0.34 * (b - y)), None)
        if g is None:
            g = dict(choices=Counter(), angle=theta, p=pt, rect=rect)
            seen.append(g)
        g["choices"].update(options)
    return seen


def transcribe(view, net, expired, limit=60, confirmed=()):
    """A broad merging stroke may close the counters in 30/80. Thin by a small fraction
    of the measured cap height, on original and horizontally resampled views."""
    groups = []
    vot = []
    for i, mask in enumerate(make_masks(view)):
        if i > 3:
            break
        if expired():
            return []
        for box in regions(mask):
            x, y, r, b = box
            h = b - y
            if min(x, y) < 13 or max(r, b) > 882:
                continue
            radius = np.linalg.norm([0.5 * (x + r) - 448, 0.5 * (y + b) - 448])
            if not 0.42 < (r - x) / h < 4.31 or not 17 < h < 74 or not 147 < radius < 288:
                continue
            # Tick lines are narrow, and the actual numbers have meaningful internal ink structure.
            if mask[y:b, x:r].mean() > 0.913:
                continue
            match = next((v for v in groups if max(abs(v["box"] - box)) < 0.21 * h), None)
            if match is None:
                if len(groups) >= limit:
                    continue
                match = dict(box=box, chosen=set(), chips=[], hits=Counter(), sources=set())
                groups.append(match)
            if i % 2 in match["chosen"]:
                continue
            match["chosen"].add(i % 2)
            tile = 255 - 255 * mask[y - 10 : b + 10, x - 10 : r + 10]
            for rad in (0, round(0.03 * h), round(0.055 * h), round(0.088 * h), round(0.111 * h)):
                size = 2 * rad + 1
                ink = tile if not rad else cv2.dilate(tile, cv2.getStructuringElement(2, (size, size)))
                if np.count_nonzero(ink == 0) < (r - x) * h * 0.108:
                    continue
                for scale in (0.63, 0.80, 1.0, 1.14):
                    vot.append(
                        (match, cv2.resize(ink, None, fx=scale, fy=1.0, interpolation=3), rad, scale)
                    )
    for i in range(0, len(vot), 60):
        if expired():
            return []
        block = vot[i : i + 60]
        predicted = net.read([tile for m, tile, rad, k in block])
        for p, (m, tile, rad, k) in zip(predicted, block):
            if not p or p[1] < 0.72:
                continue
            text = p[0]
            if len(text) > 1 and text[0] == "0" and text[1].isdigit():
                continue
            if not text.isdigit():
                continue
            m["hits"][text] += 1
            m["sources"].add((text, rad, k))
    printed = []
    for m in groups:
        if not m["hits"]:
            continue
        key, weight = m["hits"].most_common(1)[0]
        n = sum(m["hits"].values())
        supported = False
        if (
            weight < 4
            or weight < 0.484 * n
            or any(v >= 0.65 * weight for w, v in m["hits"].items() if w != key)
        ):
            # A confident original OCR reading may settle an unresolved vote but
            # only with local ink support at more than one width and thickness.
            tied = [
                (w, c)
                for w, c in m["hits"].items()
                if float(w) in confirmed
                and c >= max(3, weight * 0.75, n * 0.19)
                and len({k for t, r, k in m["sources"] if t == w}) >= 2
            ]
            if len(tied) != 1:
                continue
            key, weight = tied[0]
            supported = True
        if len({r for w, r, s in m["sources"] if w == key}) < 2:
            continue
        box = m["box"]
        xy = 0.5 * (box[:2] + box[2:]) - 448
        theta = np.arctan2(*xy[::-1]) % (2 * np.pi)
        printed.append(
            dict(
                text=key,
                value=float(key),
                box=box.tolist(),
                angle=theta,
                votes=weight,
                purity=weight / n,
                paired=supported,
            )
        )
    return printed


def assign(caption, run, confirmed=()):
    """Associate printed numbers to the nearest *long* mark. A displaced endpoint label
    can sit just inside a wide terminal mark. Only an observed regular progression can heal it."""
    majors = run["majors"]
    theta = run["angles"][majors]
    pitch = np.median(np.diff(theta))
    result = {}
    for cap in caption:
        distances = np.abs(diff(theta, cap["angle"]))
        idx = int(np.argmin(distances))
        # An end caption may be inset to fit the rim. Associate only unambiguous
        # OCR values and retain the actual angular residual in the evidence.
        if cap["value"] in confirmed and len(theta) > 6:
            if idx == 1 and distances[0] < 0.68 * pitch:
                idx = 0
            if idx == len(theta) - 2 and distances[-1] < 0.68 * pitch:
                idx = len(theta) - 1
        delta = distances[idx] / pitch
        limit = (0.68 if cap["value"] in confirmed else 0.45) if idx in (0, len(theta) - 1) else 0.365
        if delta > limit:
            continue
        k = cap["value"]
        if k > 1.0e6:
            continue
        vote = cap["votes"] * cap["purity"] / (1 + delta * 2.0)
        if idx in result:
            if result[idx]["value"] != k and min(result[idx]["score"], vote) > 0.54 * max(
                result[idx]["score"], vote
            ):
                return
            if vote <= result[idx]["score"]:
                continue
        result[idx] = dict(cap, score=vote, offset=delta)
    return result


def regular_fit(run, caption, old):
    anchors = assign(caption, run, old.get("anchor_values") or [])
    if not anchors or len(anchors) < 3:
        return
    high = len(run["majors"]) - 1
    orig = old.get("anchor_values") or []
    if len(orig) != 2 or any(not np.isfinite(w) for w in orig):
        return
    possible = {}
    for i, j in combinations(sorted(anchors), 2):
        if j - i < 2:
            continue
        a = anchors[i]["value"]
        b = anchors[j]["value"]
        step = (b - a) / (j - i)
        if abs(step) < 1.0e-8:
            continue
        start = a - i * step
        stop = start + high * step
        if min(start, stop) < -1.0e-6:
            continue
        matched = sorted(k for k, m in anchors.items() if np.isclose(start + k * step, m["value"]))
        if len(matched) < 3 or len(matched) < 0.72 * len(anchors):
            continue
        pitch = np.diff(matched)
        if len(set(pitch)) != 1 or pitch[0] > 5:
            continue
        if matched[-1] - matched[0] < 0.52 * high:
            continue
        if sum(anchors[k]["votes"] >= 6 for k in matched) < 3:
            continue
        # Require the original OCR pair to lie in the observed progression. When a number
        # under the needle is lost we allow one unlabelled interval only.
        verified = [float(anchors[j]["value"]) for j in matched]
        if not all(any(np.isclose(x, v) for v in verified) for x in orig):
            continue
        if matched[0] and matched[-1] < high:
            continue
        if matched[0] > pitch[0] or high - matched[-1] > pitch[0]:
            continue
        if high % pitch[0] != 0:
            continue
        if max(m["votes"] for m in anchors.values()) < 8:
            return
        if len(matched) == 3 and max(matched) - min(matched) < 0.66 * high:
            continue
        if (b - a) * (orig[1] - orig[0]) >= 0:
            continue
        # Most captions must be independently legible and a displaced legend cannot
        # be the basis for the period. Inconsistent visible numbers veto a repair.
        if sum(not anchors[k].get("paired") and anchors[k]["offset"] < 0.30 for k in matched) < 3:
            continue
        if sum(anchors[k].get("paired", False) for k in matched) > 1:
            continue
        occluded = 0 if abs(run["tip"] - run["angles"][0]) < abs(run["tip"] - run["angles"][-1]) else high
        ht = float(np.median([anchors[k]["box"][3] - anchors[k]["box"][1] for k in matched]))
        conflict = False
        for k, a in anchors.items():
            if k in matched:
                continue
            glyph_h = a["box"][3] - a["box"][1]
            clipped = (
                k == occluded
                and glyph_h < 0.74 * ht
                and len(matched) >= 4
                and abs(diff(a["angle"], run["tip"])) < 0.12
            )
            if not clipped:
                conflict = True
        if conflict:
            continue
        if (matched[0] or matched[-1] < high) and (len(matched) < 4 or occluded in matched):
            continue
        closest = min(matched, key=lambda k: abs(run["angles"][run["majors"][k]] - run["tip"]))
        distance = abs(run["angles"][run["majors"][closest]] - run["tip"]) / run["pitch"]
        if distance > pitch[0] * run["step"] * 1.35:
            continue
        # Do not use a scale inferred solely from a zero label. The model must have read
        # two nonzero anchors, including one close to the end.
        if sum(abs(z) > 1.0e-6 for z in verified) < 2:
            continue
        if len(matched) <= 3 and pitch[0] * run["step"] > 18:
            continue
        possible[(round(start, 6), round(step, 6))] = (matched, int(pitch[0]))
    if len(possible) != 1:
        return
    (base, step), (matched, interval) = next(iter(possible.items()))
    stop = base + step * high
    if not 0.365 < abs(orig[0] - orig[1]) / max(1.0e-7, abs(stop - base)) < 1.055:
        return
    u = run["majors"]
    seq = run["angles"][u]
    at = np.interp(run["tip"], seq, np.arange(high + 1))
    if min(at, high - at) > 0.268:
        return
    edge = 0 if at < high * 0.5 else high
    # The entire intervening arc must carry the same number of minor marks.
    value = base + step * at
    return dict(
        value=float(value),
        base=float(base),
        terminal=float(stop),
        major_step=float(step),
        subdivision=int(run["step"]),
        numeral_interval=interval,
        edge="first" if edge == 0 else "last",
        contacts=[
            dict(
                index=int(k),
                word=anchors[k]["text"],
                votes=anchors[k]["votes"],
                box=anchors[k]["box"],
                tolerance=round(float(anchors[k]["offset"]), 4),
            )
            for k in matched
        ],
        angle_deg=round(float(np.degrees(run["tip"])), 3),
        nearest_distance_ticks=round(float(run["delta"]), 3),
        anchor_values=[anchors[j]["value"] for j in matched],
        extrapolated=bool(edge not in matched),
        tick_count=int(len(run["seq"])),
        missing_terminal_mark=bool(len(run["seq"]) != high * run["step"] + 1),
        arc_gap_deg=round(float(np.degrees(run["gap"])), 3),
    )


def deskewed(v, inv, angle):
    """Rotate locally, mapping each evidence rectangle back to original pixels."""
    if not angle:
        return v, inv
    m = cv2.getRotationMatrix2D((448.0, 448.0), angle, 1.0)
    u = cv2.warpAffine(v, m, (896, 896), flags=cv2.INTER_LINEAR, borderMode=0)
    back = cv2.invertAffineTransform(m)
    return u, inv @ np.vstack((back, [0.0, 0.0, 1.0]))
