"""Detect landmarks on a signed arc. No label values come from the landmark network."""

from functools import lru_cache
import io
import numpy as np
import cv2

WEIGHT = "balance_face.torchscript"
POINTS = (
    "hub",
    "contact",
    "start",
    "end",
    "zero",
    "left",
    "right",
    "caption",
    "visible",
    "left_sign",
    "right_sign",
)


@lru_cache(maxsize=1)
def model(path):
    import torch

    return torch.jit.load(io.BytesIO(path.read_bytes()), map_location="cpu").eval()


def transform(box, dims, scale, turn, vertical):
    rect = np.array(box).reshape(2, 2) * dims
    w, h = rect[1] - rect[0]
    d = max(w, h)
    if min(w, h) < 55 or not 0.52 < w / h < 2.1:
        return
    center = rect.mean(0) + [0.0, vertical * d]
    m = cv2.getRotationMatrix2D((0, 0), turn, 160.0 / (d * scale))
    m[:, 2] = [79.5, 79.5] - m[:, :2] @ center
    return m


def inputs(a, box, fast=False):
    pairs = []
    views = [
        (1.0, 0, 0, 0),
        (0.81, 0, -0.042, 0),
        (0.70, -6, -0.075, 1),
        (1.10, 5, 0.05, 1),
        (0.885, 9, 0, 1),
        (0.764, 6, -0.029, 0),
        (1.235, -9, 0.05, 0),
        (0.944, -7, 0.012, 0),
    ]
    for scale, turn, vertical, normalize in views[:2] if fast else views:
        m = transform(box, a.shape[1::-1], scale, turn, vertical)
        if m is None:
            return []
        x = cv2.warpAffine(a, m, (160, 160), flags=cv2.INTER_LINEAR, borderMode=1)
        y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
        if normalize:
            v, t = np.percentile(y, [2, 98])
            if t > v + 8:
                y = np.clip((y.astype(np.float32) - v) * 255.0 / (t - v), 0.0, 255.0).astype("u1")
        pairs.append((m, y))
    return pairs


def find(net, pairs):
    import torch

    n = len(POINTS)
    if not pairs:
        return
    with torch.inference_mode():
        x = np.stack([a for m, a in pairs])
        z, score = net(torch.from_numpy(x[:, None]).float() / 255.0)
        prob, idx = z[:, :n].sigmoid().flatten(2).max(-1)
        offset = (
            z[:, n:]
            .reshape(len(x), n, 2, -1)
            .gather(3, idx[:, :, None, None].expand(-1, -1, 2, -1))[:, :, :, 0]
        )
        pts = ((torch.stack([idx % 40, idx // 40], -1) + offset + 0.5) * 4.0).numpy()
    xy = []
    for (m, _), p in zip(pairs, pts):
        im = cv2.invertAffineTransform(m)
        xy.append(p @ im[:, :2].T + im[:, 2])
    return np.stack(xy), score.sigmoid().numpy().astype(float), prob.numpy().astype(float)


def ratio(xy):
    o, t, l, r, b = np.moveaxis(xy[..., :5, :], -2, 0)

    def angle(pt):
        return np.arctan2((pt - o)[..., 0], (o - pt)[..., 1])

    g = angle(b)
    return (angle(t) - g) / np.maximum(0.15, np.where(angle(t) < g, g - angle(l), angle(r) - g))


def patches(a, rect, limit):
    """Include a wider view for truncated dial proposals. No view leaves the camera frame."""
    wh = np.array(a.shape[1::-1])
    r = np.asarray(rect, dtype=float)
    if r.shape != (4,) or not np.isfinite(r).all() or min(r) < 0 or max(r) > 1:
        return
    size = (r[2:] - r[:2]) * wh
    if min(size) < 64 or not 0.44 < size[0] / size[1] < 2.26:
        return
    yield list(r)
    if not limit:
        return
    if (
        size.min() > 0.365 * min(wh)
        and max(wh) / min(wh) < 1.54
        and max(abs((r[:2] + r[2:]) * 0.5 - 0.5)) < 0.21
        and size.min() < 0.86 * min(wh)
    ):
        yield [0.0, 0.0, 1.0, 1.0]
    extent = max(size)
    for d in (1.38,):
        c = (r[:2] + r[2:]) / 2
        m = np.clip(np.r_[c - d * 0.5 * extent / wh, c + d * 0.5 * extent / wh], 0.0, 1.0)
        if np.max(abs(m - r)) > 0.035 and m[0] + m[1] + 2 - m[2] - m[3] > 0.10:
            yield m.tolist()


def solution(found):
    if found is None:
        return
    xy, flags, sc = found
    pts = np.median(xy, axis=0)
    conf = np.median(sc, axis=0)
    qual = np.median(flags, axis=0)
    o, t, l, r, z = pts[:5]
    width = float(np.linalg.norm(r - l))
    radius = float(np.linalg.norm(z - o))
    if radius < 26 or width < 56:
        return

    def angle(p):
        return float(np.arctan2(p[0] - o[0], o[1] - p[1]))

    al, ac, ar = map(angle, (l, z, r))
    angular = np.array([ac - al, ar - ac])
    v = ratio(xy)
    f = float(np.median(v))
    scatter = float(np.median(abs(v - f)))
    mad = np.median(np.linalg.norm(xy - pts, axis=2), axis=0) / width
    return dict(
        xy=pts,
        conf=conf,
        qual=qual,
        w=width,
        r=radius,
        angle=ac,
        angular=angular,
        f=f,
        scatter=scatter,
        mad=mad,
        stable=int(np.sum(abs(v - f) < 0.075)),
        quality_spread=np.percentile(flags, [25, 75], axis=0),
    )


def radial_profiles(a, g):
    """At original resolution follow the *shaft*, never an isolated tick."""
    o, t, l, r, z = g["xy"][:5]
    e = t - o
    length = float(np.linalg.norm(e))
    if length < 27:
        return
    e = e / length
    v = np.array([-e[1], e[0]])
    u = np.linspace(0.13, 0.906, 84)
    x = np.linspace(-0.16, 0.16, 129)
    xy = o + length * (e * u[:, None, None] + v * x[None, :, None])
    margin = np.minimum(xy, np.asarray(a.shape[1::-1]) - 1.0 - xy)
    if (margin < 0).mean() > 0.03:
        return
    ink = cv2.remap(a, np.float32(xy), None, cv2.INTER_LINEAR, borderMode=1)
    gray = cv2.cvtColor(ink, cv2.COLOR_BGR2GRAY).astype("f")
    if g["qual"][5] < 0.5:
        gray = 255 - gray
    # Trace connected regions near the predicted ray, measuring actual
    # widths on each transverse scan. Discard over-wide counterweights.
    bg = np.maximum(np.percentile(gray[:, :22], 39, axis=1), np.percentile(gray[:, -22:], 39, axis=1))
    middle = np.max(gray[:, 49:80], axis=1)
    contrast = middle - bg
    cut = bg + 0.54 * contrast
    signal = gray > cut[:, None]
    pts = []
    for j, row in enumerate(signal):
        if contrast[j] < 22:
            continue
        ends = np.diff(np.r_[0, row.astype(int), 0])
        options = []
        for h, k in zip(np.flatnonzero(ends == 1), np.flatnonzero(ends == -1)):
            w = (k - h) / 400.0
            if h < 3 or k > 126 or w < 0.0024 or w > 0.135:
                continue
            d = x[h:k].mean()
            if abs(d) > 0.042:
                continue
            options.append((abs(d), d, w))
        if len(options) == 1:
            pts.append((u[j], *options[0][1:], float(contrast[j])))
    if len(pts) < 19:
        return
    pos, offset, thick, depth = np.array(pts).T
    b = np.c_[np.ones(len(pos)), pos]
    mask = np.ones(len(pos), bool)
    for i in range(3):
        if mask.sum() < 14:
            return
        fit = np.linalg.lstsq(b[mask], offset[mask], rcond=None)[0]
        gap = abs(offset - b @ fit)
        width = float(np.median(thick[mask]))
        mask = (gap < min(0.019, max(0.008, width * 0.343, 1.0 / length))) & (
            abs(thick - width) < max(0.015, width * 0.89)
        )
    if mask.sum() < 14:
        return
    f = fit.sum()
    a1 = t + v * length * f
    a0 = o + v * length * fit[0]
    return dict(
        origin=a0,
        tip=a1,
        adjustment=float(f),
        base_shift=float(fit[0]),
        near=int((mask & (pos < 0.48)).sum()),
        far=int((mask & (pos > 0.65)).sum()),
        support=int(mask.sum()),
        contrast=round(float(np.median(depth[mask])), 2),
        median_width=round(width, 4),
        median_error=round(float(np.median(gap[mask])), 5),
        span=round(float(np.ptp(pos[mask])), 4),
    )


def fit_visible(geom):
    if not geom:
        return False
    f = geom["qual"]
    if f[0] < 0.61 or f[2] < 0.68 or f[5] < 0.74 or f[6] > 0.13 or f[7] > 0.13:
        return False
    if geom["stable"] < 6 or geom["scatter"] > 0.048:
        return False
    weights = geom["conf"]
    if (
        min(weights[1], weights[4]) < 0.61
        or weights[0] < 0.39
        or min(weights[2:4]) < 0.265
        or min(weights[5:7]) < 0.36
    ):
        return False
    if np.max(geom["mad"][:5]) > 0.072 or np.max(geom["mad"][[1, 4]]) > 0.025:
        return False
    al = geom["angular"]
    if min(al) < 0.29 or max(al) > 1.09 or min(al) < 0.748 * max(al):
        return False
    if abs(geom["f"]) > 1.025 or abs(geom["angle"]) > 0.42:
        return False
    o, t, l, r, z = geom["xy"][:5]
    radii = np.linalg.norm(np.stack([t, l, r]) - o, axis=1) / geom["r"]
    if min(radii) < 0.74 or max(radii) > 1.32:
        return False
    if not 0.854 < radii[0] < 1.14:
        return False
    return True


def cross_shape(m):
    """Two perpendicular strokes with no filled diagonals or enclosing box."""
    a = cv2.resize(m.astype("f"), (25, 25))
    if np.min(a[10:15, 10:15].mean()) < 0.52:
        return False
    if max(a[:6, :6].mean(), a[:6, -6:].mean(), a[-6:, :6].mean(), a[-6:, -6:].mean()) > 0.32:
        return False
    if max(a[:, 8:17].mean(0)) < 0.62 or max(a[8:17].mean(1)) < 0.62:
        return False
    return (
        min(a[1:6, 7:18].mean(), a[-6:-1, 7:18].mean(), a[7:18, 1:6].mean(), a[7:18, -6:-1].mean())
        > 0.116
    )


def marks(image, g):
    """Seek both actual signs in the plane of the chord. A mark in the
    battery icon alone is insufficient and can have the opposite polarity.
    """
    l, r, z = g["xy"][2:5]
    u = (r - l) / 256.0
    v = np.array([-u[1], u[0]])
    mat = np.column_stack([u, v, z - 228 * u - 78 * v])
    rect = cv2.warpAffine(
        image, mat, (456, 304), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=1
    )
    tone = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    bg, fg = np.percentile(tone, [32, 99.1])
    if fg < bg + 21:
        return
    expected = 78 + ((r + l) * 0.5 - z) @ v / (v @ v)
    winners = []
    for cut in (0.24, 0.38, 0.56, 0.72):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(tone > bg + cut * (fg - bg)))
        symbols = []
        for i, (x, y, w, h, n) in enumerate(stats[1:], 1):
            a = x + w / 2
            b = y + h / 2
            if (
                not 8 <= w <= 61
                or not 2 <= h <= 61
                or x < 2
                or x + w > 454
                or y < 2
                or y + h > 302
                or not 72 < abs(a - 228) < 214
                or not -66 < b - expected < 158
            ):
                continue
            frac = n / (w * h)
            if 1.93 < w / h < 12.8 and h < 23 and frac > 0.48 and h < 0.53 * w:
                sm = labels[y : y + h, x : x + w] == i
                if not sm.any(0).all() or (sm.sum(0) > h * 0.4).mean() < 0.57:
                    continue
                sign = -1
            elif (
                0.69 < w / h < 1.52
                and 0.115 < frac < 0.69
                and cross_shape(labels[y : y + h, x : x + w] == i)
            ):
                sign = 1
            else:
                continue
            symbols.append((sign, np.array([a, b]), float(w)))
        for sign, p, width in symbols:
            if p[0] >= 228:
                continue
            for right, q, vw in symbols:
                if q[0] <= 228 or sign == right or min(width, vw) < 0.54 * max(width, vw):
                    continue
                m = abs(q[0] + p[0] - 456)
                if m > 49 or abs(p[1] - q[1]) > max(19.0, 0.86 * max(width, vw)):
                    continue
                xy = np.stack([p, q]) @ mat[:, :2].T + mat[:, 2]
                if (
                    np.min(np.linalg.norm(xy - g["xy"][[9, 10]], axis=1)) > 0.097 * g["w"]
                    or np.max(np.linalg.norm(xy - g["xy"][[9, 10]], axis=1)) > 0.66 * g["w"]
                ):
                    continue
                winners.append((int(sign), cut, xy))
    if len(set(s for s, k, p in winners)) != 1:
        return
    if len({k for s, k, p in winners}) < 2 or winners[0][0] != -1:
        return
    pos = np.stack([xy for s, k, xy in winners])
    if np.linalg.norm(pos - np.median(pos, axis=0), axis=2).max() > 0.039 * g["w"]:
        return
    return dict(left="-", right="+", views=len({k for s, k, p in winners}), xy=np.median(pos, axis=0))


def physical_solution(a, g):
    """Intersection at the actual scale, in the frame plane, with evidence."""
    if not fit_visible(g):
        return
    shaft = radial_profiles(a, g)
    if not shaft or (
        shaft["near"] < 9
        or shaft["far"] < 8
        or shaft["support"] < 31
        or shaft["contrast"] < 38
        or shaft["span"] < 0.46
        or abs(shaft["adjustment"]) > 0.033
        or abs(shaft["base_shift"]) > 0.047
    ):
        return
    pol = marks(a, g)
    if not pol:
        return
    pts = g["xy"].copy()
    pts[:2] = [shaft["origin"], shaft["tip"]]
    f = float(ratio(pts))
    if abs(f - g["f"]) > 0.047 or abs(f) > 1.01:
        return
    return dict(g, visible=shaft, marks=pol, corrected=pts, travel=f)
