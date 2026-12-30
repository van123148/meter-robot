"""Multi-view localization of dial landmarks and scale imprints, learned without hardware identities."""

import math
import re
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

DIM = 320
WORDS = (
    "V",
    "mV",
    "kV",
    "A",
    "mA",
    "µA",
    "kA",
    "bar",
    "MPa",
    "kPa",
    "psi",
    "Pa",
    "mbar",
    "kg/cm²",
    "°C",
    "Hz",
)
ALPHABET = "_0123456789.-"
KPT = ("hub", "cross", "inner", "start", "end", "numeral", "unit")


@lru_cache(maxsize=6)
def load(path, device="cpu"):
    import torch

    with Path(path).open("rb") as handle:
        mod = torch.jit.load(handle, map_location=device).eval()
    return mod


def transform(aff, xy):
    return np.asarray(xy) @ aff[:, :2].T + aff[:, 2]


def roi_tiles(image, box, tweaks):
    h, w = image.shape[:2]
    l, t, r, b = np.rint(np.clip(box, 0, 1) * [w, h, w, h]).astype(int)
    if min(r - l, b - t) < 45:
        return
    xy = np.array([l + r, t + b], float) / 2.0
    extent = max(b - t, r - l)
    for zoom, rot, letter, enhance in tweaks:
        scale = DIM / extent * zoom
        aff = cv2.getRotationMatrix2D(tuple(xy), float(rot), scale)
        if letter:
            aff[:, :2] = aff[:, :2] @ np.diag((extent / np.array([r - l, b - t])) ** letter)
        aff[:, 2] = DIM / 2 - aff[:, :2] @ xy
        inv = cv2.invertAffineTransform(aff)
        patch = cv2.warpAffine(
            image, aff, (DIM, DIM), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        if enhance:
            lab = cv2.cvtColor(patch, cv2.COLOR_BGR2Lab)
            lab[:, :, 0] = cv2.createCLAHE(2.0, (5, 5)).apply(lab[:, :, 0])
            patch = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)
        yield patch, inv


def locate(mod, device, pairs):
    import torch
    import torch.nn.functional as F

    if not pairs:
        return []
    with torch.inference_mode():
        inp = (
            torch.from_numpy(np.stack([a for a, _ in pairs]))
            .to(device, non_blocking=True)
            .permute(0, 3, 1, 2)
            .float()
            / 255
        )
        raw, features = mod(inp)
        hm = raw[:, :7].sigmoid()
        b, k, yy, xx = torch.where((hm == F.max_pool2d(hm, 5, 1, 2)) & (hm > 0.09))
        masks = raw[:, 21:].sigmoid().cpu().numpy()
        score = hm[b, k, yy, xx]
        x = (xx + 0.5 + raw[b, 7 + k * 2, yy, xx]) * 4
        y = (yy + 0.5 + raw[b, 8 + k * 2, yy, xx]) * 4
        if not len(x):
            return [([], p) for p in masks]
        dec = mod.unpack(features[b, :, yy, xx])
        digits = dec[:, 7:72].reshape(-1, 5, 13).softmax(-1)
        conf, words = digits.max(2)
        uc, ui = dec[:, 72:].softmax(1).max(1)
        points = (
            torch.cat([torch.stack([b, k, x, y, score, uc, ui], 1), dec[:, :7], conf, words], 1)
            .cpu()
            .numpy()
        )
    result = [([], m) for m in masks]
    for p in points:
        ix = int(p[0])
        kind = int(p[1])
        hit = float(p[4])
        q = np.array(p[2:4], float)
        inv = pairs[ix][1]
        row = dict(kind=KPT[kind], xy=transform(inv, q), heat=hit, local=q)
        if kind in (5, 6):
            row.update(
                tick=transform(inv, q + 20 * p[7:9]),
                axes=p[9:13].reshape(2, 2) * 25 @ inv[:, :2].T,
                fraction=float(p[13]),
            )
            if kind == 5:
                text = "".join(ALPHABET[int(z)] for z in p[19:24]).rstrip("_")
                if not re.fullmatch(r"-?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)", text):
                    text = ""
                row.update(text=text, conf=float(min(p[14 : 14 + min(len(text) + 1, 5)])) if text else 0.0)
            else:
                row.update(text=WORDS[int(p[6])], conf=float(p[5]))
        result[ix][0].append(row)
    for a, _ in result:
        a.sort(key=lambda p: -p["heat"])
    return result


TILES = ((1.0, 0.0, 0.0, False), (0.89, 0.0, 0.5, True), (1.05, 4.0, 0.78, False), (0.91, -5.0, 0.0, False))


def predict(mod, device, image, box, tweaks=TILES, expired=lambda: False):
    tiles = list(roi_tiles(image, box, tweaks))
    if not tiles:
        return []
    views = []
    for j in range(0, len(tiles), 4):
        if expired():
            break
        views.extend(locate(mod, device, tiles[j : j + 4]))
    return [dict(items=a, mask=m, inv=inv, patch=patch) for ((a, m), (patch, inv)) in zip(views, tiles)]


def choose_boxes(prior):
    target = (prior.get("target_face") or {}).get("bbox")
    loc = prior.get("localization") or {}
    boxes = loc.get("face_boxes") or []
    direct = prior.get("bbox") or (prior.get("classification") or {}).get("bbox")
    roi = target or direct or (boxes[0] if len(boxes) == 1 else None)
    proposals = prior.get("electrical_face_proposals") or []
    if roi is not None:
        yield roi
    if len(proposals) == 1 and proposals[0].get("score", 0) > 0.40:
        other = proposals[0]["bbox"]
        if roi is None:
            yield other
        else:

            def area(a):
                return max(0, a[2] - a[0]) * max(0, a[3] - a[1])

            shared = area(
                [max(roi[0], other[0]), max(roi[1], other[1]), min(roi[2], other[2]), min(roi[3], other[3])]
            )
            if shared > 0.75 * min(area(roi), area(other)) and shared < 0.68 * max(area(roi), area(other)):
                yield other
    if roi is None and not boxes and not proposals:
        yield [0.0, 0.0, 1.0, 1.0]


def axes_read(image, p, margin=(1.17, 1.26)):
    """Sample the physical word in its own predicted orientation without resampling the entire frame."""
    cx, cy = p["xy"]
    u, v = p["axes"]
    w, h = np.linalg.norm(u), np.linalg.norm(v)
    if min(w, h) < 3.0 or max(w, h) > max(image.shape[:2]) * 0.48 or not 0.12 < w / h < 6:
        return
    if u[0] * v[1] - u[1] * v[0] < 0.55 * w * h:
        return
    mat = np.column_stack([u * margin[0], v * margin[1]])
    ratio = w / h * margin[0] / margin[1]
    dx, dy = round(np.clip(40 * ratio, 12, 208)), 40
    inv = np.column_stack([mat / [dx, dy], [cx, cy] - mat @ [0.5, 0.5]])
    return cv2.warpAffine(
        image, inv, (dx, dy), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )


def word_views(image, p):
    a = axes_read(image, p, (1.26, 1.32))
    if a is None or not a.size:
        return []
    gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    from .fast_match import byte_percentiles
    lo, background, hi = byte_percentiles(gray, (7, 86, 93))
    if hi - lo < 10:
        return []
    border = np.median(np.r_[gray[1, :], gray[-2, :], gray[:, 1], gray[:, -2]])
    polarity = border < (lo + hi) / 2
    if polarity:
        gray = 255 - gray
        background = byte_percentiles(gray, [86])[0]
    # A crop edge may cross a tick or finger. Remove components cut entirely by the outermost margin.
    cut = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    n, labs, stats, cent = cv2.connectedComponentsWithStats(cut)
    w = gray.shape[1]
    clean = gray.copy()
    for j in range(1, n):
        x, y, r, b, size = stats[j]
        if (
            y + b < 8
            or y > 33
            or x + r < 0.103 * w
            or x > 0.892 * w
            or ((x == 0 or x + r == w) and r < 0.13 * w)
            or (size < 6)
        ):
            clean[labs == j] = int(background)
    margin = max(1, round(w * 0.075))
    items = [clean[3:-3, margin:-margin], gray[2:-2, 1:-1]]
    if np.max(abs(border - (lo + hi) / 2)) < 0.19 * (hi - lo):
        items.append(255 - gray[2:-2, margin:-margin])
    return items


def read_tokens(image, views, numeral):
    if numeral is None:
        return
    owners = []
    tiles = []
    for v in views:
        for p in v["items"]:
            if p["kind"] != "numeral" or p["heat"] < 0.24:
                continue
            for t in word_views(image, p):
                owners.append(p)
                tiles.append(t)
    if not tiles:
        return
    for p, result in zip(owners, numeral.read(tiles)):
        if result is not None:
            text, confidence = result
            if confidence >= 0.6:
                p.setdefault("direct", []).append((text, confidence))


def best(view, name, minscore=0.15):
    return next((v for v in view["items"] if v["kind"] == name and v["heat"] >= minscore), None)


def extent(view):
    inv = view["inv"]
    return math.sqrt(abs(np.linalg.det(inv[:, :2]))) * DIM


def blend(rows, key, wt="heat"):
    out = np.stack([p[key] for p in rows])
    weights = np.array([p[wt] for p in rows])
    if len(rows) < 3:
        return np.average(out, axis=0, weights=weights)
    mid = np.median(out, axis=0)
    err = np.linalg.norm((out - mid).reshape(len(out), -1), axis=1)
    return np.average(out, axis=0, weights=weights**2 / (1 + (err / (np.median(err) + 1e-4)) ** 2))


def cluster_points(observations, maxdev):
    clusters = []
    for p in sorted(observations, key=lambda r: -r["heat"]):
        for g in clusters:
            if np.linalg.norm(g[0]["xy"] - p["xy"]) < maxdev:
                if not any(r["view"] == p["view"] for r in g):
                    g.append(p)
                break
        else:
            clusters.append([p])
    return sorted(clusters, key=lambda g: -sum(p["heat"] for p in g))


def group(views, name, maxdev=0.045, minimum=0.18):
    width = float(np.median([extent(v) for v in views]))
    return cluster_points(
        [
            dict(p, view=i)
            for i, v in enumerate(views)
            for p in v["items"]
            if p["kind"] == name and p["heat"] >= minimum
        ],
        width * maxdev,
    )


def summarize(g):
    a = Counter()
    d = Counter()
    tot = 0.0
    for p in g:
        h = p["heat"]
        tot += h
        if p.get("text"):
            a[p["text"]] += h * p["conf"]
        z = p.get("direct", [])
        for t, c in z:
            d[t] += h * c / max(len(z), 2)
    mix = Counter({t: a[t] + 0.89 * d[t] for t in sorted(set(a) | set(d))})
    return a, d, mix, tot


def arc_rotation(views):
    a = group(views, "start", 0.062, 0.24)
    b = group(views, "end", 0.062, 0.24)
    if not (a and b):
        return
    if min(len(a[0]), len(b[0])) < min(2, len(views)):
        return
    v = blend(b[0], "xy") - blend(a[0], "xy")
    if np.linalg.norm(v) < 0.19 * extent(views[0]):
        return
    return float(np.degrees(np.arctan2(v[1], v[0])))


def measure_views(mod, device, image, box, numeral, expired=lambda: False):
    views = predict(mod, device, image, box, expired=expired)
    if not views or expired():
        return []
    theta = arc_rotation(views)
    if theta is not None and abs(theta) > 19:
        extra = (
            (0.90, theta, 0.0, False),
            (0.96, theta - 7.0, 0.24, True),
            (0.88, theta + 4.0, 0.5, False),
        )
        more = predict(mod, device, image, box, extra, expired)
        if expired():
            return []
        views.extend(more)
    read_tokens(image, views, numeral)
    return views


def sample(a, xy):
    xy = np.float32(xy)
    sh = xy.shape[:-1]
    if xy.ndim == 2:
        xy = xy[None]
    return cv2.remap(
        a, xy[:, :, 0], xy[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).reshape(sh + a.shape[2:])


def _norm(x):
    return float(np.linalg.norm(x))


def direction(v):
    return v / max(_norm(v), 1.0e-7)


def ortho(u):
    return np.array([-u[1], u[0]])


def field(views):
    base = views[0]
    A = cv2.invertAffineTransform(base["inv"])
    stack = []
    for v in views:
        m = A @ np.vstack([v["inv"], [0, 0, 1]])
        m[:, 2] += m[:, :2] @ [1.5, 1.5]
        m[:, :2] *= 4
        stack.append(cv2.warpAffine(v["mask"].transpose(1, 2, 0), m, (DIM, DIM)))
    return np.mean(stack, axis=0).transpose(2, 0, 1)


def geometry(views):
    base = views[0]
    aff = cv2.invertAffineTransform(base["inv"])

    def pt(q):
        return transform(aff, q)

    known = {}
    names = ["hub", "inner", "cross", "start", "end"]
    for k in names:
        components = group(views, k, 0.061, 0.17)
        entries = []
        for g in components[:4]:
            if len(g) < min(2, len(views)):
                continue
            pos = pt(blend(g, "xy"))
            support = sum(p["heat"] for p in g) / len(views)
            entries.append((pos, support, len(g)))
        known[k] = entries
    return known


def _shaft_axis(patch, mask, arc, known, debug):
    y, x = np.where(mask > 0.22)
    if len(y) < 75 or not known["cross"]:
        return
    xy = np.column_stack([x, y])
    w = mask[y, x] ** 2
    mean = np.average(xy, axis=0, weights=w)
    cov = ((xy - mean).T * w) @ (xy - mean) / w.sum()
    vals, vec = np.linalg.eigh(cov)
    options = []
    for cross, support, count in known["cross"]:
        for origin, confidence, _ in known["hub"][:1] + known["inner"][:1] + [(mean, 0.1, 1)]:
            length = _norm(cross - origin)
            if length < 22:
                continue
            u = direction(cross - origin)
            lateral = (xy - origin) @ ortho(u)
            radial = (xy - origin) @ u
            use = (abs(lateral) < 12) & (radial > -length * 0.16) & (radial < length + 8)
            if np.count_nonzero(use) < 40:
                continue
            pts = xy[use].astype(np.float32)
            vx, vy, px, py = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
            ray = np.array([vx, vy], float) * np.sign(vx * u[0] + vy * u[1])
            if ray @ u < 0.945:
                continue
            z = np.array([px, py])
            axis = z + ray * ((cross - z) @ ray)
            if _norm(axis - cross) > 15.0:
                continue
            dist = (pts - axis) @ ray
            long = float(-np.percentile(dist, 6))
            if long < 24:
                continue
            sam = axis - ray * np.linspace(0.045, 0.97, 64)[:, None] * long
            shaft_score = float(np.mean(sample(mask, sam)))
            ring_score = float(np.max(sample(arc, axis + np.arange(-5, 6)[:, None] * ray)))
            strength = (
                support
                + 0.16 * confidence
                + 0.43 * shaft_score
                + 0.17 * ring_score
                + 0.10 * min(1.0, long / 100.0)
            )
            options.append((strength, axis, ray, long, cross, support, shaft_score, ring_score, count))
    if not options:
        return
    options.sort(key=lambda row: -row[0])
    s, axis, ray, length, cross, support, shaft_score, ring_score, count = options[0]
    competing = max([v[0] for v in options if _norm(v[4] - cross) > 35] + [0.0])
    debug.update(
        shaft=round(shaft_score, 3),
        cross_support=round(support, 3),
        tip_votes=count,
        runner=round(competing / s, 3),
        ring_score=round(ring_score, 3),
        length=round(length, 2),
    )
    if shaft_score < 0.36 or ring_score < 0.15 or support < 0.18 or competing > 0.95 * s:
        return
    # Fit a thin transverse intensity ridge on the portion indicated by the segmentation.
    loc = axis - np.linspace(0.115, 0.86, 58)[:, None] * length * ray
    delta = np.linspace(-13, 13, 53)
    normal = ortho(ray)
    raw = sample(patch.astype(np.float32), loc[:, None] + delta[None, :, None] * normal)
    back = (raw[:, :4].mean(1) + raw[:, -4:].mean(1)) / 2
    c = np.abs(raw - back[:, None]).max(2)
    c[:, abs(delta) > 11.7] = 0.0
    strength = c * np.exp(-0.5 * (delta / 4.5) ** 2)
    top = strength.max(1)
    ridge = np.maximum(0, c - top[:, None] * 0.52) * np.exp(-0.5 * (delta / 5.8) ** 2)
    use = (top > max(7.0, 0.32 * np.median(top))) & (ridge.sum(1) > 6)
    adjust = (ridge @ delta) / (ridge.sum(1) + 1.0e-5)
    pts = loc + normal * adjust[:, None]
    contrast = float(np.median(top))
    if np.count_nonzero(use) >= 31:
        dx, dy, px, py = cv2.fitLine(pts[use].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        fitted = np.array([dx, dy], float)
        fitted *= np.sign(fitted @ ray)
        center = np.array([px, py])
        candidate = center + fitted * ((axis - center) @ fitted)
        if fitted @ ray > 0.992 and _norm(axis - candidate) < 6:
            axis = candidate
            ray = fitted
    # Intersect the fitted ray with the centre of the inferred annulus.
    t = np.linspace(-11.0, 11.0, 67)
    loc = axis + ray * t[:, None]
    response = sample(arc, loc)
    weight = response**2 * np.exp(-0.5 * (t / 8) ** 2)
    cross = axis + ray * (t @ weight / (weight.sum() + 1e-5))
    debug["contrast"] = round(contrast, 2)
    if contrast < 7.0:
        return
    return cross, ray, length


def _arc_system(arc, known, tip, ray, length, debug):
    y, x = np.where(arc > 0.36)
    if len(y) < 120:
        return
    samples = np.column_stack([x, y]).astype(float)
    # Weighted algebraic circle for a fan with an off-screen pivot.
    design = np.c_[2 * samples, np.ones(len(y))]
    z = np.linalg.lstsq(design * arc[y, x, None], np.sum(samples**2, 1) * arc[y, x], rcond=None)[0]
    circle = z[:2]
    p0 = known["start"][0][0] if known["start"] else None
    p1 = known["end"][0][0] if known["end"] else None
    centers = [(q, s, "hub") for q, s, _ in known["hub"] if s > 0.17]
    ell = None
    try:
        (cx, cy), (d1, d2), angle = cv2.fitEllipse(np.float32(samples[::3]))
        c = np.array([cx, cy])
        if min(d1, d2) > 92 and max(d1, d2) < 410 and 0.47 < d1 / d2 < 2.13:
            t = math.radians(angle)
            a = np.array([math.cos(t), math.sin(t)])
            m = np.stack([a, ortho(a)]) * np.array([2 / d1, 2 / d2])[:, None]
            err = abs(np.linalg.norm((samples - c) @ m.T, axis=1) - 1)
            if np.median(err) < 0.051:
                ell = (c, m)
                centers.append((c, 0.21, "ellipse"))
    except cv2.error:
        pass
    centers.append((circle, 0.16, "circle"))
    winner = None
    for ctr, s, key in centers:
        r = _norm(tip - ctr)
        if not 36 < r < 1000 or (tip - ctr) @ ray < 0.65 * r:
            continue
        off = abs((tip - ctr) @ ortho(ray))
        if key == "hub" and off > max(16.0, 0.14 * r):
            continue
        if key != "hub" and off > max(22.0, 0.44 * r):
            continue
        adjusted = s - 0.27 * off / r
        if winner is None or adjusted > winner[0]:
            winner = (adjusted, ctr, key)
    if winner is None:
        ctr = tip - ray * max(length * 1.18, 105.0)
        key = "shaft"
    else:
        _, ctr, key = winner
    metric = np.eye(2)
    if ell is not None and _norm(ctr - ell[0]) < max(13.0, 0.12 * _norm(tip - ctr)):
        metric = ell[1]
        key += "_rectified"
    # Minimize the shift between the optically fitted ray and the projected pivot.
    if abs((tip - ctr) @ ortho(ray)) < 10.0:
        ctr = ctr + 0.74 * ortho(ray) * ((tip - ctr) @ ortho(ray))

    def arg(p):
        v = (np.asarray(p) - ctr) @ metric.T
        return np.degrees(np.arctan2(v[..., 1], v[..., 0]))

    if p0 is None or p1 is None:
        aa = np.sort(arg(samples) % 360.0)
        gaps = np.diff(np.r_[aa, aa[0] + 360])
        start = aa[(np.argmax(gaps) + 1) % len(aa)]
        sweep = 360 - float(max(gaps))
        if sweep > 339:
            # A few segmented pixels near screws can fill the physical gap.
            # Integrate evidence in one-degree bins, then use the longest weak arc.
            bins = np.floor(arg(samples) % 360).astype(int) % 360
            power = np.bincount(bins, weights=arc[y, x] ** 2, minlength=360)
            weak = power < max(0.55, 0.28 * np.percentile(power, 66))
            support = np.flatnonzero(~weak)
            if len(support) > 86:
                breaks = np.diff(np.r_[support, support[0] + 360])
                i = int(breaks.argmax())
                if breaks[i] > 18:
                    start = support[(i + 1) % len(support)] + 0.5
                    sweep = 360.0 - breaks[i]
    else:
        start = arg(p0)
        sweep = float((arg(p1) - start) % 360)
    if (sweep >= 339 or sweep < 32) and p0 is not None and p1 is None:
        # An almost closed ring can have a physical origin and no end keypoint.
        # Retain the angular ordering. Do not calibrate the scale from the cut.
        # We only use this case for a ray passing through the observed start.
        if (
            abs((arg(tip) - arg(p0) + 180) % 360 - 180) < 5.0
            and _norm(tip - p0) < 0.12 * _norm(tip - ctr)
            and known["hub"]
        ):
            start = arg(p0)
            sweep = 338.0
            debug["open_end"] = True
    if not 32 < sweep < 344:
        return

    def coord(p):
        margin = (360.0 - sweep) / 2
        return ((arg(p) - start + margin) % 360.0 - margin) / sweep

    def rays(s):
        t = np.deg2rad(start + np.asarray(s) * sweep)
        v = np.stack([np.cos(t), np.sin(t)], -1) @ np.linalg.inv(metric).T
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-7)

    coord.rays = rays
    position = float(coord(tip))
    debug.update(
        method=key, position=round(position, 4), sweep=round(sweep, 1), origin=np.round(ctr, 2).tolist()
    )
    if not -0.085 < position < 1.085:
        return
    return ctr, coord, position, sweep


def make_anchors(views, arc, coord, sweep):
    aff = cv2.invertAffineTransform(views[0]["inv"])
    marks = []
    for i, g in enumerate(group(views, "numeral", 0.042, 0.225)):
        if len(g) < max(2, 0.42 * len(views)):
            continue
        a, d, mix, total = summarize(g)
        if total < 0.27 * len(views) or not mix:
            continue
        center = transform(aff, blend(g, "xy"))
        tick = transform(aff, blend(g, "tick"))
        y, x = np.rint(tick[::-1]).astype(int)
        if min(x, y) < 1 or max(x, y) > 318:
            continue
        arc_quality = float(arc[max(0, y - 4) : y + 5, max(0, x - 4) : x + 5].max())
        if arc_quality < 0.095:
            continue
        at = float(coord(tick))
        delta = float(coord(center)) - at
        if not -0.08 < at < 1.08 or abs(delta) * sweep > 19:
            continue
        # Word centre is a second, distinct radial observation. A displaced label does not drag a tick.
        s = at + 0.30 * delta * math.exp(-0.5 * (delta * sweep / 5.0) ** 2)
        for word, weight in mix.most_common(4):
            if weight < 0.24 * total:
                continue
            try:
                v = float(word)
            except ValueError:
                continue
            if not math.isfinite(v):
                continue
            q = weight / total
            if len(word) >= 2 and word[0] == "0" and word[1].isdigit():
                q *= 0.6
            votes = sum(p.get("text") == word for p in g)
            direct = sum(any(t == word for t, c in p.get("direct", []) if c > 0.80) for p in g)
            rank = q * min(1, total / (0.57 * len(views))) * (0.76 + 0.24 * arc_quality)
            marks.append(
                dict(
                    i=i,
                    at=s,
                    value=v,
                    score=rank,
                    word=word,
                    xy=center,
                    tick=tick,
                    votes=votes,
                    direct=direct,
                    views=len(g),
                    weight=q,
                    confidence=total / len(views),
                )
            )
    return sorted(marks, key=lambda v: v["at"])


def resolve_ambiguous_letters(seq, marks):
    """Use repeated printed increments to break a near tie (e.g. obscured 0 vs 4).
    No extrapolation. A replacement glyph has to be present in the crop.
    """
    if len(seq) < 4:
        return seq
    out = list(seq)
    for j, m in enumerate(seq):
        others = [(a, b) for a, b in zip(seq, seq[1:]) if a is not m and b is not m]
        if len(others) < 2:
            continue
        increments = [b["value"] - a["value"] for a, b in others]
        steps = Counter(round(d, 8) for d in increments)
        pitch, count = steps.most_common(1)[0]
        if count < 2 or not pitch:
            continue
        rivals = [
            e
            for e in marks
            if e is not m
            and abs(e["at"] - m["at"]) < 0.016
            and e["score"] >= 0.69 * m["score"]
            and e["score"] >= 0.42
            and (e["direct"] >= 2 or e["votes"] >= 3)
        ]

        def fits(e):
            for index, sign in ((j - 1, -1), (j + 1, 1)):
                if not 0 <= index < len(seq):
                    continue
                neighbor = seq[index]
                if abs((neighbor["value"] - e["value"]) / pitch - sign) > 1.0e-4:
                    return False
                ratios = [
                    (b["at"] - a["at"])
                    for a, b in others
                    if abs((b["value"] - a["value"]) / pitch - 1) < 0.02
                ]
                delta = (neighbor["at"] - e["at"]) * sign
                if not ratios or not 0.65 * min(ratios) < delta < 1.4 * max(ratios):
                    return False
            return True

        if not rivals or fits(m):
            continue
        valid = [e for e in rivals if fits(e)]
        if valid:
            out[j] = max(valid, key=lambda e: e["score"])
    return out


def hypotheses(marks, target):
    # Select a monotone printed scale under modest perspective or unequal tick spacings.
    # A linear vote only discards inconsistent strings. The final reading always uses adjacent anchors.
    saved = {}

    def key(ents):
        return tuple((m["i"], m["value"]) for m in ents)

    for l, r in combinations(marks, 2):
        ds = r["at"] - l["at"]
        if ds < 0.23 or l["value"] == r["value"] or min(l["score"], r["score"]) < 0.25:
            continue
        slope = (r["value"] - l["value"]) / ds
        options = []
        for m in marks:
            if m["score"] < 0.23:
                continue
            if m["i"] in (l["i"], r["i"]) and m is not l and m is not r:
                continue
            error = abs(l["at"] + (m["value"] - l["value"]) / slope - m["at"])
            if error > 0.122:
                continue
            priority = m["score"] / (1 + (error / 0.086) ** 2)
            if priority < 0.20:
                continue
            options.append((priority, m))
        selected = []
        for _, m in sorted(options, key=lambda t: -t[0]):
            if any(
                abs(x["at"] - m["at"]) < 0.031
                or x["i"] == m["i"]
                or (x["value"] - m["value"]) * slope * (x["at"] - m["at"]) <= 0
                for x in selected
            ):
                continue
            selected.append(m)
        selected.sort(key=lambda v: v["at"])
        selected = resolve_ambiguous_letters(selected, marks)
        if len(selected) < 3 or key(selected) in saved:
            continue
        t = np.array([x["at"] for x in selected])
        values = np.array([x["value"] for x in selected])
        if np.ptp(t) < 0.36:
            continue
        if not t[0] - 0.055 <= target <= t[-1] + 0.055:
            continue
        slopes = np.diff(values) / np.diff(t)
        frac = abs(slopes / slope)
        if min(frac) < 0.31 or max(frac) > 2.27:
            continue
        # Physical support for both ends of the selected local interval.
        j = min(max(1, int(np.searchsorted(t, target))), len(t) - 1)
        left, right = selected[j - 1 : j + 1]
        scale = right["at"] - left["at"]
        # A three-label scale can extend just outside the inferred arc. Bound the
        # interval relative to its two measured endpoints, not the cropped window.
        if scale > 0.53 and not (
            len(selected) == 3
            and min(m["score"] for m in selected) > 0.87
            and all(m["direct"] >= 2 for m in selected)
            and np.ptp(t) > 0.95
            and scale < 0.558 * np.ptp(t)
        ):
            continue
        alpha = (target - left["at"]) / scale
        nearest = left if alpha < 0.5 else right
        if (alpha < -0.27 or alpha > 1.27) and abs(target - nearest["at"]) > 0.021:
            continue
        if target < t[0] - 0.023 or target > t[-1] + 0.023:
            continue
        alpha = float(np.clip(alpha, 0, 1))
        value = left["value"] + (right["value"] - left["value"]) * alpha
        weights = np.array([m["score"] for m in selected])
        direct = sum(m["votes"] >= 2 and m["direct"] >= 1 for m in selected)
        convincing = sum(m["score"] > 0.54 and m["confidence"] > 0.34 for m in selected)
        confident = sum(m["score"] > 0.8 for m in selected)
        if convincing < 3 or (direct == 0 and confident < 3):
            continue
        reliability = sum(np.minimum(weights, 1.6) ** 0.6) + 0.28 * direct + np.ptp(t) * 0.65
        dispersion = np.mean(abs(np.log(frac)))
        if dispersion > 0.48:
            continue
        quality = float(reliability / (1.0 + 0.68 * dispersion))
        saved[key(selected)] = dict(
            value=float(value),
            anchors=selected,
            score=quality,
            alpha=alpha,
            support=convincing,
            near=(left, right),
            direct=direct,
            span=float(np.ptp(values)),
            dispersion=round(float(dispersion), 4),
        )
    return sorted(saved.values(), key=lambda q: -q["score"])


def covered_terminal(marks, target, debug, known):
    """Use a single step at an observed stop. No extrapolation from label count or range hints."""
    if (
        abs(target) > 0.025
        or debug.get("sweep", 0.0) < 140
        or debug.get("length", 0) < 53
        or debug.get("ring_score", 0) < 0.47
        or debug.get("contrast", 0) < 24
        or not known.get("hub")
    ):
        return
    if not known["start"] and not (
        debug.get("sweep", 0) > 221 and debug["tip_votes"] >= 2 and debug["ring_score"] > 0.48
    ):
        return
    if known["start"] and (not known["cross"] or _norm(known["start"][0][0] - known["cross"][0][0]) > 12):
        return
    valid = [
        m for m in marks if m["at"] > 0.048 and m["score"] > 0.55 and m["direct"] >= 1 and m["votes"] >= 1
    ]
    if len(valid) < 4:
        return
    best = None
    for a, b in combinations(valid, 2):
        step = b["value"] - a["value"]
        distance = b["at"] - a["at"]
        if step == 0 or not 0.066 < distance < 0.288 or not 0.56 < a["at"] / distance < 1.43:
            continue
        chain = [a, b]
        ds = distance
        for idx in range(2, 16):
            expected = a["value"] + idx * step
            goal = chain[-1]["at"] + ds
            peers = [
                m
                for m in valid
                if abs(m["value"] - expected) < 1.0e-5 * abs(step) and abs(m["at"] - goal) < 0.27 * ds
            ]
            if not peers:
                break
            m = max(peers, key=lambda m: m["score"])
            chain.append(m)
            ds = (m["at"] - a["at"]) / idx
        if len(chain) < 4 or chain[-1]["at"] - a["at"] < 0.49:
            continue
        slopes = np.diff([m["at"] for m in chain])
        dt = float(np.median(slopes))
        if max(abs(slopes - dt)) > 0.208 * dt or not 0.68 < a["at"] / dt < 1.235:
            continue
        start = a["value"] - step
        # A contradictory, actually read marking always wins over continuation.
        if any(
            m["at"] < a["at"] - 0.46 * dt
            and abs(m["value"] - start) > 1.0e-5 * abs(step)
            and m["score"] > 0.69
            and m["votes"] >= 2
            and m["direct"] >= 2
            for m in marks
        ):
            continue
        solid = sum(m["direct"] >= 2 and m["votes"] >= 2 for m in chain)
        if solid < 3 or sum(m["score"] > 1.0 for m in chain) < 3:
            continue
        # An omitted leading interval must not be "filled" if the spacing does not reach the stop.
        # In particular, do not extend a positive sequence to negative without observed negative labels.
        if start * step < 0 and min(m["value"] * step for m in chain) >= 0:
            continue
        lo = min(m["at"] for m in chain)
        near = (chain[0], chain[1])
        score = float(sum(min(1.6, m["score"]) ** 0.6 for m in chain) + 0.29 * solid - 0.10)
        alpha = float(np.clip(target / max(0.01, lo), 0, 0.25))
        if best and score <= best["score"]:
            continue
        best = dict(
            value=float(start + alpha * step),
            alpha=alpha,
            anchors=chain,
            score=score,
            support=len(chain),
            near=near,
            direct=solid,
            span=abs(step * len(chain)),
            dispersion=float(np.std(slopes) / dt),
            terminal=dict(
                value=float(start),
                measured_gap=float(lo),
                other_gaps=slopes.tolist(),
                first_printed_value=a["value"],
                step=float(step),
                visible_start=bool(known["start"]),
                evidence="regular_intervals_at_observed_stop",
            ),
        )
    return best


def center_zero(marks, target):
    """A symmetric centre-zero scale can repeat numbers without printing minus signs.
    Read only the indicated positive half or an observed zero. Never infer left-hand polarity.
    """
    if not 0.44 < target < 1.025:
        return
    seeds = [m for m in marks if m["value"] == 0 and 0.448 < m["at"] < 0.552 and m["score"] > 0.45]
    if not seeds:
        return
    z = max(seeds, key=lambda m: m["score"])
    pairs = []
    for r in marks:
        if r["at"] < z["at"] + 0.06 or r["value"] <= 0 or r["score"] < 0.58:
            continue
        left = [
            l
            for l in marks
            if l["at"] < z["at"] - 0.06
            and abs(l["value"]) == r["value"]
            and abs(l["at"] + r["at"] - 2 * z["at"]) < 0.083
            and l["score"] > 0.55
        ]
        if not left:
            continue
        pairs.append((max(left, key=lambda m: m["score"]), r))
    if len(pairs) == 1:
        # Sparse bidirectional dial. The pair alone says nothing about the polarity away from zero.
        # Require direct OCR of all three labels and a shaft incident on the central tick.
        a, b = pairs[0]
        if (
            a["at"] > 0.10
            or b["at"] < 0.90
            or abs(z["at"] - 0.5) > 0.029
            or abs(target - z["at"]) > 0.018
            or abs(a["at"] + b["at"] - 2 * z["at"]) > 0.041
            or not all(m["votes"] >= 2 and m["direct"] >= 2 and m["score"] >= 0.93 for m in (a, z, b))
        ):
            return
        if any(
            0.13 < m["at"] < 0.87 and abs(m["at"] - z["at"]) > 0.055 and m["score"] > 0.72 for m in marks
        ):
            return
        return dict(
            value=z["value"],
            alpha=0.0,
            near=(z, b),
            anchors=[z, b],
            span=b["value"] * 2,
            centre_zero=True,
            mirrored=[a["value"]],
            opposite=a,
            support=3,
            direct=3,
            dispersion=0.0,
            score=float(sum(min(1.6, m["score"]) ** 0.6 for m in (a, z, b)) + 0.84),
        )
    if len(pairs) < 2:
        return
    pairs.sort(key=lambda lr: lr[1]["at"])
    left, right = zip(*pairs)
    if (
        np.min(np.diff([m["value"] for m in right])) <= 0
        or right[-1]["at"] < 0.82
        or target < z["at"] - 0.006
        or target > right[-1]["at"] + 0.018
    ):
        return
    pos = [z, *right]
    slopes = np.diff([p["value"] for p in pos]) / np.diff([p["at"] for p in pos])
    if min(slopes) < 0.52 * max(slopes):
        return
    chain = [*left[::-1], *pos]
    direct = sum(m["direct"] >= 1 and m["votes"] >= 2 for m in chain)
    if direct < 3 or sum(m["score"] > 1.0 for m in chain) < 3:
        return
    j = min(max(1, int(np.searchsorted([m["at"] for m in pos], target))), len(pos) - 1)
    a, b = pos[j - 1 : j + 1]
    alpha = float(np.clip((target - a["at"]) / (b["at"] - a["at"]), 0.0, 1.0))
    val = a["value"] + (b["value"] - a["value"]) * alpha
    return dict(
        value=float(val),
        alpha=alpha,
        near=(a, b),
        anchors=pos,
        span=right[-1]["value"] * 2,
        centre_zero=True,
        mirrored=[m["value"] for m in left],
        support=len(chain),
        direct=direct,
        dispersion=float(np.std(slopes) / np.mean(slopes)),
        score=float(sum(min(1.6, m["score"]) ** 0.6 for m in chain) + 0.28 * direct),
    )


def terminal_alignment(q, known, target, sweep):
    # A covered first or last numeral can pull the estimated tick into the dial.
    # A visible arc endpoint and at least three other printed linear anchors must agree.
    if sweep < 173 or len(q["anchors"]) < 4 or q.get("terminal") or q.get("centre_zero"):
        return
    reverse = target > 0.5
    near = q["near"][1 if reverse else 0]
    seq = q["anchors"][::-1] if reverse else q["anchors"]
    if near is not seq[0] or not known["end" if reverse else "start"]:
        return
    v = np.array([m["value"] for m in seq], float)
    v = (v - v[0]) / (v[-1] - v[0])
    x = np.array([m["at"] for m in seq])
    if reverse:
        x = 1 - x
        target = 1 - target
    if not 0.011 < x[0] < 0.061 or not 0.008 < target < 0.46 * x[1]:
        return
    slopes = np.diff(x[1:]) / np.diff(v[1:])
    if np.max(abs(slopes - 1)) > 0.165 or abs(x[-1] - 1) > 0.043:
        return
    # Conditional fit is checked against the endpoint landmark, independent of the numeral.
    c = np.polyfit(v[1:], x[1:], 1)
    err = np.max(abs(np.polyval(c, v[1:]) - x[1:]))
    if err > 0.024 or abs(c[1]) > 0.044 or c[1] > x[0] * 0.54 or abs(c[0] - 1) > 0.092:
        return
    alpha = float(np.clip(target / x[1], 0.0, 1.0))
    result = seq[0]["value"] + alpha * (seq[1]["value"] - seq[0]["value"])
    if abs(result - q["value"]) > 0.05 * q["span"]:
        return
    q.update(
        unaligned_value=q["value"],
        alpha=1 - alpha if reverse else alpha,
        value=result,
        endpoint_alignment=dict(
            side="end" if reverse else "start",
            prior_offset=float(x[0]),
            validation_error=float(err),
            printed_positions=len(seq) - 1,
        ),
    )


def solve(views, debug, image=None, observations=None):
    if not views:
        return
    known = geometry(views)
    arc, mask = field(views)
    axis = _shaft_axis(views[0]["patch"], mask, arc, known, debug)
    if not axis:
        debug["fail"] = "shaft"
        return
    geo = _arc_system(arc, known, *axis, debug)
    if not geo:
        debug["fail"] = "arc"
        return
    origin, coord, target, sweep = geo
    marks = make_anchors(views, arc, coord, sweep)
    if image is not None:
        from .leading_mark import leading_decimals

        marks = leading_decimals(image, views, marks)
    if observations is not None:
        tip, ray, length = axis
        inv = views[0]["inv"]
        observations.update(
            origin=transform(inv, origin),
            tip=transform(inv, tip),
            start_of_visible=transform(inv, tip - ray * length * 0.88),
            marks=marks,
            angle=float(target),
            inv=inv,
            stops=bool(known["start"] and known["end"]),
        )
    label_options = marks
    debug["marks"] = [(m["word"], round(m["at"], 3), round(m["score"], 2)) for m in marks]
    # A small zero crowded against the next numeral is often joined, e.g. 0 and 2 become "02".
    # Do not use a lone padded token as an endpoint. Require a consistent printed convention
    # over multiple positions. An independently observed zero remains eligible on its own.
    if len(marks) >= 4:

        def padded(m):
            w = m["word"]
            return len(w) > 1 and w[0] == "0" and w[1].isdigit()

        if len({m["i"] for m in marks if padded(m)}) == 1:
            marks = [m for m in marks if not padded(m) or (m["at"] > 0.08 and m["at"] < 0.92)]
    votes = hypotheses(marks, target)
    endpoint = covered_terminal(marks, target, debug, known)
    if endpoint is not None and (not votes or votes[0]["anchors"][0]["score"] < 0.64):
        votes = [endpoint]
    if debug.get("open_end") and not endpoint:
        debug["fail"] = "end"
        return
    bilateral = center_zero(marks, target)
    if bilateral:
        votes = [bilateral]
    if not votes:
        debug["fail"] = "labels"
        return
    q = votes[0]
    for rival in votes[1:]:
        if rival["score"] < 0.849 * q["score"]:
            break
        if abs(rival["value"] - q["value"]) > 0.044 * q["span"]:
            debug["fail"] = "conflicting"
            return
    tip, unit, length = axis
    inv = views[0]["inv"]
    q.update(
        origin=transform(inv, origin),
        tip=transform(inv, tip),
        start_of_visible=transform(inv, tip - unit * length * 0.88),
        axis_confidence=debug["cross_support"],
        views=len(views),
        method=debug["method"],
    )
    q["quality"] = (
        q["score"]
        * (0.42 + q["axis_confidence"])
        * (0.72 + 0.28 * debug["shaft"])
        * (1 - 0.27 * debug["runner"])
    )
    terminal_alignment(q, known, target, sweep)
    if (
        image is not None
        and not q.get("terminal")
        and not q.get("centre_zero")
        and not q.get("endpoint_alignment")
    ):
        from .minor_graduations import profile, propose, separated_labels

        marks = profile(views[0], image, arc, origin, coord, sweep, q["anchors"])
        split = separated_labels(marks, q["anchors"], label_options, target, origin, coord)
        if split:
            q.update(angular_value=q["value"], value=split["result"], alpha=split["alpha"], packed=split)
            return q
        z = propose(marks, q["anchors"], target)
        if (
            z is not None
            and z["rank"] >= 0.80
            and (z["support"] >= 2 or z["padded"] or (z["rank"] >= 0.94 and z["support"] == 1))
            and abs(z["result"] - q["value"]) <= q["span"] * 0.025
        ):
            q.update(angular_value=q["value"], value=z["result"], graduations=z)
            q["quality"] *= 1.0 + 0.16 * min(1.0, z["rank"])
    return q
