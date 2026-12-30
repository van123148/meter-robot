"""Associate each scale caption with its *own* major mark. Independent crop OCR
uses original pixels, never a super-resolved reading or the expected sequence.
All coordinates below are source pixels in the frame, including for rotated dials.
"""

import cv2
import numpy as np
from collections import Counter
import re

WEIGHT = "tick_pairs.torchscript"
LOCAL = "dial_legend.torchscript"
TOKEN = "0123456789.-"
UNITS = (
    "?",
    "bar",
    "MPa",
    "kPa",
    "psi",
    "inHg",
    "kg/cm²",
    "Pa",
    "mbar",
    "A",
    "V",
    "mA",
    "°C",
    "rpm",
    "kgf/cm²",
    "km/h",
    "mV",
    "kA",
    "kV",
    "W",
    "Hz",
    "%",
    "µA",
)
LEGENDS = UNITS + (
    "#",
    "µV",
    "Ω",
    "kΩ",
    "MΩ",
    "°F",
    "kW",
    "lb/in²",
    "mmHg",
    "mbar/cm",
    "kg",
    "mW",
    "m/s",
    "m",
    "hPa",
    "N",
    "mH",
    "mF",
    "kHz",
    "GPa",
    "VA",
)
NUM = re.compile(r"-?(?:\d+(?:\.\d+)?|\.\d+)\Z")


def number(arr):
    indices = arr.argmax(-1)
    n = next((i for i, v in enumerate(indices) if not v), 7)
    if n == 0 or any(indices[n:]):
        return "", 0.0
    s = "".join(TOKEN[k - 1] for k in indices[:n])
    if not NUM.fullmatch(s):
        return "", 0.0
    return s, float(arr[: n + 1].max(1).min())


def post(x):
    x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def view(m, loc, words, idx, thr=0.263):
    # The tick head is a second source of information: reject casual nearest matches.
    heat = 1.0 / (1.0 + np.exp(-np.clip(loc[:7], -39, 39)))

    def collect(j, n=1):
        a = heat[j]
        y, x = np.where((a >= thr) & (a >= cv2.dilate(a, np.ones((3, 3), "u1"))))
        order = np.argsort(-a[y, x])[:n]
        y, x = y[order], x[order]
        pts = (np.column_stack([x, y]) + 0.5 + loc[7 + 2 * j : 9 + 2 * j, y, x].T) * 4.0
        xy = pts @ m[:, :2].T + m[:, 2]
        return xy, a[y, x], y, x

    ticks, score, _, _ = collect(1, 20)
    marks = []
    for j in (3, 4, 5, 6):
        xy, prob, _, _ = collect(j)
        marks.append((xy[0], float(prob[0])) if len(xy) else None)
    scale = np.linalg.norm(m[:, :2], axis=0).mean() * 32.0
    rows = []
    for j, num in [(0, 19), (2, 4)]:
        pts, conf, y, x = collect(j, num)
        for position, (xy, c, b, a) in enumerate(zip(pts, conf, y, x)):
            # label geometry in the displayed image, not the bounding proposal
            dt, dx, dy = loc[21:, b, a].reshape(3, 2) @ (m[:, :2].T * 32.0)
            w, h = np.linalg.norm(dx), np.linalg.norm(dy)
            if min(w, h) < 0.041 * scale or not 0.065 < w / h < 13.0 or w > 4.5 * scale or h > 2.7 * scale:
                continue
            unit = bool(j)
            v = words[:, b, a]
            k = len(UNITS)
            row = dict(xy=xy, dx=dx, dy=dy, w=w, h=h, unit=unit, score=float(c), idx=idx)
            if unit:
                label = post(v[91 : 91 + k])
                power = post(v[91 + k :])
                row.update(
                    text=UNITS[label.argmax()],
                    confidence=float(label.max()),
                    multiplier=10 ** int(power.argmax()),
                    power=float(power.max()),
                )
            else:
                ss, cf = number(post(v[:91].reshape(7, 13)))
                point = xy + dt
                gap = np.linalg.norm(ticks - point, axis=1)
                vote = 0.0
                precision = 1.0
                if len(gap) > 0:
                    best = gap.argmin()
                    precision = float(gap[best] / scale)
                    if gap[best] < min(0.156 * scale, 0.49 * h + 0.039 * scale):
                        point = 0.86 * ticks[best] + 0.14 * point
                        vote = float(score[best])
                row.update(text=ss, confidence=cf, tick=point, tick_score=vote, pair_delta=precision)
            rows.append(row)
    return dict(rows=rows, marks=marks)


def projections(net, image, g, expired, extended=False):
    import torch

    size = g["side"]
    center = np.array(g["center"])
    if size < 58:
        return []
    views = [
        (1.095, 0.0, 0.0, 0.0),
        (0.99, -2.85, -0.019, 0.013),
        (1.25, 2.66, 0.018, -0.013),
        (0.907, 1.77, -0.009, -0.009),
    ]
    if extended:
        views += [(1.164, -4.3, 0.034, -0.021), (1.36, 5.05, -0.047, 0.024), (0.833, -0.97, 0.011, 0.025)]
    mats = []
    batch = []
    for j, (zoom, deg, x, y) in enumerate(views):
        if expired():
            return []
        m = cv2.getRotationMatrix2D((0.0, 0.0), deg, size * zoom / 256.0)
        m[:, 2] = center + np.array([x, y]) * size - m[:, :2] @ [128.0, 128.0]
        v = cv2.warpAffine(
            image,
            m,
            (256, 256),
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if j in (2, 5):
            lab = cv2.cvtColor(v, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.16, tileGridSize=(6, 6)).apply(lab[:, :, 0])
            v = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        mats.append(m)
        batch.append(v)
    with torch.inference_mode():
        b = torch.from_numpy(np.asarray(batch)).permute(0, 3, 1, 2).float().div_(255.0)
        a, c = net(b)
        t = a.numpy()
        w = c.numpy()
    return [view(m, loc, v, j) for j, (m, loc, v) in enumerate(zip(mats, t, w))]


def group(words, size):
    # Allow at most one label observation per view at each position.
    bins = []
    for row in sorted(words, key=lambda d: -d["score"]):
        best = None
        val = 1.0e5
        for siblings in bins:
            a = siblings[0]
            if a["unit"] != row["unit"] or any(d["idx"] == row["idx"] for d in siblings):
                continue
            limit = min(
                (0.048 if a["unit"] else 0.033) * size, max(0.016 * size, 0.43 * (row["h"] + a["h"]))
            )
            dist = np.linalg.norm(row["xy"] - a["xy"])
            if dist > limit or dist > val:
                continue
            if not a["unit"] and np.linalg.norm(a["tick"] - row["tick"]) > max(0.034 * size, limit * 1.31):
                continue
            best = siblings
            val = dist
        if best is None:
            bins.append([row])
        else:
            best.append(row)
    return sorted(
        [d for d in bins if len(d) >= 2 and d[0]["score"] >= 0.356],
        key=lambda g: -sum(t["score"] for t in g),
    )


def orient(siblings, size):
    a = siblings[0]

    def combine(key, sel):
        return np.median([t[key] for t in sel], axis=0)

    xy = combine("xy", siblings)
    axes = []
    for key in ("dx", "dy"):
        p = np.asarray([t[key] for t in siblings])
        cand = np.argmax(((p @ p.T) > 0).sum(1))
        v = np.median(p[(p @ p[cand]) > 0], axis=0)
        axes.append(v)
    dx, dy = axes
    s = dict(
        xy=xy,
        dx=dx,
        dy=dy,
        unit=a["unit"],
        score=float(np.mean([v["score"] for v in siblings])),
        h=float(np.linalg.norm(dy)),
        w=float(np.linalg.norm(dx)),
        support=len(siblings),
    )
    keys = [(t["text"], t.get("multiplier", 1)) for t in siblings if t["confidence"] > 0.35 and t["text"]]
    if keys:
        (text, mul), count = Counter(keys).most_common(1)[0]
        rows = [v for v in siblings if v["text"] == text and v.get("multiplier", 1) == mul]
        s.update(
            text=text,
            n=count,
            confidence=float(np.median([v["confidence"] for v in rows])),
            power=float(np.median([v.get("power", 1.0) for v in rows])),
            multiplier=mul,
        )
    else:
        s.update(text="", n=0, confidence=0.0, power=0.0, multiplier=1)
    if not s["unit"]:
        admitted = [v for v in siblings if v.get("tick_score", 0) >= 0.314]
        tick = combine("tick", admitted or siblings)
        d = [np.linalg.norm(v["tick"] - tick) / size for v in siblings]
        s.update(
            tick=tick,
            verified=len(admitted),
            spread=float(np.quantile(d, 0.72)),
            joint=float(np.median([v["tick_score"] for v in siblings])),
        )
    return s


def decode(net, image, g, expired, extended=False):
    q = projections(net, image, g, expired, extended)
    if not q or expired():
        return
    rows = [orient(z, g["side"]) for z in group([r for s in q for r in s["rows"]], g["side"])[:22]]
    marks = []
    for i in range(4):
        p = [s["marks"][i] for s in q if s["marks"][i]]
        if len(p) < 2:
            marks.append(None)
            continue
        xy = np.median([v[0] for v in p], 0)
        marks.append(
            dict(
                xy=xy,
                score=float(np.mean([v[1] for v in p])),
                support=len(p),
                spread=float(np.median([np.linalg.norm(z[0] - xy) for z in p]) / g["side"]),
            )
        )
    return dict(rows=rows, marks=marks, views=len(q))


def rectify(a, xy, dx, dy, scale=(1.0, 1.0), channel=0):
    center = np.asarray(xy)
    A = np.column_stack(
        [np.asarray(dx) * (1.83 * scale[0] / 144.0), np.asarray(dy) * (1.88 * scale[1] / 56.0)]
    )
    mat = np.column_stack([A, center - A @ [72.0, 28.0]])
    patch = cv2.warpAffine(
        a, mat, (144, 56), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )
    if patch.ndim == 2:
        return patch
    if channel == 1:
        return patch.max(axis=2)
    if channel == 2:
        return patch.min(axis=2)
    return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)


def chips(a, r, extended=False):
    dx, dy, xy = map(np.asarray, (r["dx"], r["dy"], r["xy"]))
    w, h = np.linalg.norm(dx), np.linalg.norm(dy)
    if h < 3.6 or w < 1.82 or (dx[0] * dy[1] - dx[1] * dy[0]) < 0.4 * w * h:
        return []
    frames = []
    for x, y, c in [(1.0, 1.0, 0), (0.91, 0.92, 0), (1.15, 1.09, 0), (1.0, 0.97, 1), (1.02, 1.0, 2)] + (
        [(0.84, 0.97, 0), (1.25, 0.91, 0), (0.93, 1.2, 1)] if extended else []
    ):
        frames.append(rectify(a, xy, dx, dy, (x, y), c))
    return frames


def recognize(net, frames, expired):
    import torch

    if not frames or expired():
        return []
    out = []
    for i in range(0, len(frames), 48):
        if expired():
            return []
        with torch.inference_mode():
            b = torch.from_numpy(np.asarray(frames[i : i + 48])).float().div_(255.0)[:, None]
            kind, powr, word = [v.softmax(-1).numpy() for v in net(b)]
        for typ, mul, t in zip(kind, powr, word):
            s = LEGENDS[typ.argmax()]
            p = float(typ.max())
            if s == "#":
                w, c = number(t)
                out.append((w, 1, min(p, c)))
            else:
                out.append((s, 10 ** int(mul.argmax()), min(p, float(mul.max()))))
    return out


def combine(responses):
    votes = {}
    for text, mul, cf in responses:
        if cf < 0.30 or not text:
            continue
        votes.setdefault((text, mul), []).append(cf)
    if not votes:
        return {}
    key = max(votes, key=lambda p: sum(votes[p]))
    good = votes[key]
    return dict(
        text=key[0],
        multiplier=key[1],
        support=len(good),
        strong=sum(z >= 0.935 for z in good),
        confidence=float(np.median(good)),
        weight=float(sum(good)),
        rival=float(max([sum(v) for k, v in votes.items() if k != key] or [0.0])),
        total=len(responses),
    )


def recheck(net, image, d, expired, extended=False):
    samples = []
    indices = []
    for q in d["rows"]:
        f = chips(image, q, extended)
        indices.append((len(samples), len(samples) + len(f)))
        samples.extend(f)
    if expired():
        return
    values = recognize(net, samples, expired)
    if expired():
        return
    for z, (a, b) in zip(d["rows"], indices):
        z["optical"] = combine(values[a:b])
    return d
