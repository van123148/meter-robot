"""Read an indicated selector label adjoining the same meter display.

No angle-to-range table. Project landmarks from overlapping camera crops
back onto the original image and compare the label to the physical index.
"""

import math
import re
import numpy as np
import cv2
from . import selector_readout as sl

WEIGHT = "selector_index.torchscript"
PAIRED = "index_pair.torchscript"
GLYPH = "index_glyph.torchscript"
CONTEXT = "legend_context.torchscript"
LABELS = (
    "_",
    "V",
    "mV",
    "A",
    "mA",
    "µA",
    "Ω",
    "kΩ",
    "MΩ",
    "°C",
    "Hz",
    "F",
    "off",
    "other",
    "ambiguous",
)
KINDS = ("hub", "head", "range", "label", "index")


def evaluate(model, tiles):
    import torch
    from torch.nn.functional import max_pool2d

    ans = [[] for _ in tiles]
    with torch.inference_mode():
        x = torch.from_numpy(np.stack([z[0] for z in tiles])).float()[:, None] / 255.0
        output, grid = model(x)
        scores = output[:, :5].sigmoid()
        i, k, y, x = torch.where((scores > 0.206) & (scores == max_pool2d(scores, 3, 1, 1)))
        if len(x) == 0:
            return ans
        corners = torch.stack(
            [
                (x + 0.5 + output[i, 5 + 2 * k, y, x]) * 4,
                (y + 0.5 + output[i, 6 + 2 * k, y, x]) * 4,
                scores[i, k, y, x],
            ],
            1,
        )
        z = model.unpack(grid[i, :, y, x])
        parts = [p.softmax(1) for p in z.split([len(LABELS), 14, 2], dim=1)]
        rows = torch.cat([corners, *parts], 1).cpu().numpy()
    for view, key, vec in zip(i.tolist(), k.tolist(), rows):
        v = tiles[view][1] @ np.r_[vec[:2], 1.0]
        item = dict(kind=KINDS[key], xy=v, heat=float(vec[2]), view=view)
        if key in (2, 3):
            item.update(units=vec[3 : 3 + len(LABELS)], number=vec[-16:-2], explicit=float(vec[-1]))
        ans[view].append(item)
    return ans


def group(rows, kind, span, minimum=0.245):
    bags = []
    for p in sorted(
        (v for v in rows if v["kind"] == kind and v["heat"] > minimum), key=lambda z: -z["heat"]
    ):
        found = next((g for g in bags if sl.norm(g[0]["xy"] - p["xy"]) < span), None)
        if found is None:
            bags.append([p])
        elif not any(v["view"] == p["view"] for v in found):
            found.append(p)
    result = []
    for g in bags:
        weights = np.asarray([p["heat"] for p in g])
        z = dict(
            kind=kind,
            xy=np.average([p["xy"] for p in g], 0, weights=weights**2),
            heat=float(weights.mean()),
            support=len(g),
            weight=float(weights.sum()),
        )
        if kind in ("range", "label"):
            for field, tokens in (("units", LABELS), ("number", sl.SIZE_CLASSES)):
                votes = np.stack([a[field] for a in g])
                avg = np.average(votes, 0, weights=weights)
                winner = int(np.argmax(avg))
                z[field] = tokens[winner]
                z[field + "_confidence"] = float(avg[winner])
                z[field + "_agreement"] = int((votes.argmax(1) == winner).sum())
                z[field + "_alternative"] = tokens[int(np.argsort(-avg)[1])]
            z["explicit"] = float(np.average([q["explicit"] for q in g], weights=weights))
        result.append(z)
    return sorted(result, key=lambda z: -z["weight"])


def crop(image, geo, shift, lateral, width, turn, eq):
    bottom, down, w, theta = geo
    x = bottom + w * shift * down + w * lateral * sl.orient(down)
    mat = cv2.getRotationMatrix2D(tuple(x), theta + turn, 256.0 / (w * width))
    mat[:, 2] += [128.0 - x[0], 128.0 - x[1]]
    tile = cv2.warpAffine(image, mat, (256, 256), flags=cv2.INTER_LINEAR, borderValue=(119, 119, 119))
    v = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    if eq:
        v = cv2.createCLAHE(2.0, (6, 6)).apply(v)
    return v, cv2.invertAffineTransform(mat)


def observe(model, image, pose, expired):
    bottom, down, w, theta = pose
    overall = []

    def run(params):
        if expired():
            return
        pieces = [crop(image, pose, *p) for p in params]
        head = max((v["view"] for v in overall), default=-1) + 1
        for batch in evaluate(model, pieces):
            for item in batch:
                item["view"] += head
                overall.append(item)

    run(
        [
            (0.52, 0.0, 1.51, 0.0, False),
            (0.75, 0.0, 1.86, 3.0, True),
            (0.42, -0.115, 1.59, -6.0, True),
            (0.51, 0.12, 1.64, 5.0, False),
            (0.66, 0.0, 1.31, -2.0, True),
        ]
    )
    hubs = group(overall, "hub", 0.091 * w, 0.32)
    if not hubs or hubs[0]["support"] < 2 or expired():
        return overall
    ctr = hubs[0]["xy"]
    delta = (ctr - bottom) / w
    pos = float(delta @ down)
    off = float(delta @ sl.orient(down))
    if not (0.18 < pos < 1.48 and abs(off) < 0.47):
        return overall
    span = [sl.norm(q["xy"] - ctr) / w for q in overall if q["kind"] == "head" and q["heat"] > 0.42]
    rad = float(np.median(span)) if span else 0.33
    scale = float(np.clip(rad * 4.35, 0.98, 2.15))
    run(
        [
            (pos, off, scale, 0.0, False),
            (pos, off, scale * 0.89, -4.0, True),
            (pos, off, scale * 0.93, 6.0, False),
            (pos, off, scale * 1.09, 1.0, True),
            (pos, off, scale * 0.80, -2.0, False),
        ]
    )
    return overall


def geometry(rows, w):
    hubs = group(rows, "hub", 0.088 * w, 0.30)
    heads = group(rows, "head", 0.070 * w, 0.28)
    marks = group(rows, "index", 0.058 * w, 0.24)
    if not hubs:
        return
    center = hubs[0]["xy"]
    tips = [q for q in heads if 0.103 * w < sl.norm(q["xy"] - center) < 0.75 * w and q["support"] >= 2]
    if not tips:
        return
    pair = []
    for a in tips[:5]:
        for b in tips[:5]:
            if a is b:
                continue
            t = a["xy"] - center
            u = b["xy"] - center
            if sl.unitless(t) @ sl.unitless(u) > -0.9 or not 0.58 < sl.norm(t) / sl.norm(u) < 1.69:
                continue
            pair.append((a["weight"] + b["weight"], a, b))
    if pair:
        _, a, b = max(pair, key=lambda q: q[0])
        radius = 0.5 * sl.norm(a["xy"] - b["xy"])
        center = 0.68 * center + 0.16 * (a["xy"] + b["xy"])
        axis = sl.unitless(a["xy"] - b["xy"])
        support = min(a["support"], b["support"])
    else:
        radius = sl.norm(tips[0]["xy"] - center)
        axis = sl.unitless(tips[0]["xy"] - center)
        support = 0
    words = group(rows, "range", 0.154 * radius, 0.24)
    legends = group(rows, "label", 0.18 * radius, 0.28)
    for v in words + legends + marks + tips:
        v["angle"] = sl.angle(v["xy"] - center)
        v["radial"] = sl.norm(v["xy"] - center) / radius
        v["error"] = min(sl.distance(v["angle"], sl.angle(axis) + d) for d in (0.0, 180.0))
    return dict(
        mid=center,
        axis=axis,
        r=radius,
        weight=hubs[0]["weight"],
        hubs=hubs,
        heads=tips,
        support=support,
        marks=marks,
        words=words,
        legends=legends,
    )


def terminal_ink(image, found):
    """Find a contrasting recessed dot or a bright line on just one end.

    Compare local contrast against the surrounding moulded plastic.
    The round outer bezel, highlights on an edge and symmetric ridges
    are unreliable orientation evidence.
    """
    r = found["r"]
    if r < 26:
        return []
    v = found["axis"]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    out = []
    for side in [1, -1]:
        f = side * v
        up = np.array([-f[1], f[0]])
        matrix = np.column_stack([f * r / 105, up * r / 105, found["mid"] - up * r * 0.42])
        tile = cv2.warpAffine(
            gray,
            matrix,
            (137, 89),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        pic = cv2.GaussianBlur(tile, (3, 3), 0.63)
        # Symmetric ring samples detect an isolated spot rather than an
        # edge between the knob and the printed scale.
        x = np.arange(61, 115)
        y = np.arange(25, 64)
        cx, cy = np.meshgrid(x, y)
        active = pic[cy, cx].astype("f")
        best = [0.0, None]
        stripe = [0.0, None]
        for k in (4, 6, 8, 11, 14):
            samples = []
            for ang in np.arange(0.0, 2 * np.pi, np.pi / 6):
                samples.append(
                    pic[cy + round(math.sin(ang) * k), cx + round(math.cos(ang) * k)].astype("f")
                )
            lower = np.sort(np.stack(samples), axis=0)
            score = np.maximum(lower[2] - active, active - lower[-3])
            score = cv2.blur(score, (3, 3))
            j, i = np.unravel_index(np.argmax(score), score.shape)
            if score[j, i] > best[0]:
                best = [float(score[j, i]), (int(x[i]), int(y[j]), k)]
        z = pic.astype("f")
        for w in (4, 6, 8):
            a = z[20:70]
            contrast = a - np.maximum(z[20 - w : 70 - w], z[20 + w : 70 + w])
            score = cv2.blur(contrast, (15, 2))[12:-12, 74:116]
            j, i = np.unravel_index(score.argmax(), score.shape)
            if score[j, i] > stripe[0]:
                stripe = [float(score[j, i]), (int(i) + 74, int(j) + 32, w)]
        for name, (s, coords) in zip(("spot", "stripe"), [best, stripe]):
            if not coords or s < 11:
                continue
            x, y, k = coords
            pt = matrix @ np.r_[x, y, 1.0]
            if min(pt) < 1 or np.max((pt + 1) / image.shape[1::-1]) >= 1:
                continue
            direction = sl.angle(pt - found["mid"])
            out.append(
                dict(
                    kind=name,
                    score=round(s, 2),
                    angle=round(direction, 2),
                    xy=pt,
                    side=side,
                    radial=round(x / 105.0, 2),
                    offset=round((y - 44) / 105.0, 3),
                )
            )
    return out


def visible_region(point, frame, pad):
    return frame is None or (
        np.all(np.asarray(point) >= pad)
        and np.all(np.asarray(point) + pad < np.asarray(frame[:2][::-1]))
    )


def compare(model, gray, found):
    """Classify the two handle ends as a pair. An unmarked or
    symmetrically marked grip has its own class, independent of mode.
    """
    import torch

    r = found["r"]
    if model is None or r < 25:
        return
    origin = found["mid"]
    fx = found["axis"] * r
    fy = np.array([-fx[1], fx[0]])
    tiles = []
    for zoom, yaw, off in (
        (1.0, 0.0, 0.0),
        (0.96, 0.032, 0.01),
        (1.04, -0.031, -0.01),
        (1.02, 0.011, -0.024),
        (0.98, -0.008, 0.022),
    ):
        u = zoom * fx + yaw * fy
        v = zoom * fy - yaw * fx
        mid = origin + fy * off
        pair = []
        for sign in (1.0, -1.0):
            center = mid + sign * 0.75 * u
            anchor = center - (31.5 / 64) * (sign * u + v)
            m = np.column_stack([sign * u / 64.0, v / 64.0, anchor])
            pair.append(
                cv2.warpAffine(
                    gray,
                    m,
                    (64, 64),
                    flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            )
        tiles.append(pair)
    with torch.inference_mode():
        scores = model(torch.from_numpy(np.array(tiles)).float() / 255.0).softmax(1).numpy()
    return dict(
        votes=scores.mean(0).astype(float).tolist(),
        support=np.bincount(scores.argmax(1), minlength=3).tolist(),
    )


def active_side(found):
    """Resolve the direction with an observed mark, not the reading."""
    if found["r"] < 27 or found["weight"] < 2.05 or found["support"] < 2:
        return
    # A lead crossing the knob can supply two perfectly opposed endpoints.
    # When a stronger moulded tip lies well away from that axis, the two
    # ends alone do not establish that we have found the handle.
    heads = [v for v in found.get("heads", ()) if 0.65 < v["radial"] < 1.3]
    aligned = max((v["weight"] for v in heads if v["error"] < 15.0), default=0.0)
    if any(v["error"] > 25.0 and v["support"] >= 6 and v["weight"] > 1.2 * aligned for v in heads):
        return
    # If the other end is cut off we cannot tell an asymmetric marker
    # from two moulded dots. Evaluate at the original sensor boundary.
    shape = found.get("source_shape")
    if any(
        not visible_region(found["mid"] + d * found["axis"] * found["r"], shape, 0.047 * found["r"])
        for d in (-1.0, 1.0)
    ):
        return
    paired = found.get("paired")
    headings = [sl.angle(found["axis"] * k) for k in (1, -1)]
    candidates = []
    bar = found.get("bar")
    groove = found.get("groove")
    for n, deg in enumerate(headings):
        signal = paired["votes"][n + 1] if paired else None
        support = paired["support"][n + 1] if paired else 0
        if paired and (signal < 0.64 or support < 4):
            continue
        certain = bool(paired and signal > 0.985 and support == 5)
        marks = [
            v
            for v in found["marks"]
            if v["support"] >= 3 and sl.distance(v["angle"], deg) < 11.0 and 0.64 < v["radial"] < 1.13
        ]
        if not marks:
            continue
        best = max(marks, key=lambda obj: obj["weight"])
        reverse = max(
            [
                v["weight"]
                for v in found["marks"]
                if 0.64 < v["radial"] < 1.13 and sl.distance(v["angle"], deg + 180.0) < 10.0
            ]
            + [0.0]
        )
        score = best["weight"]
        aimed = bool(bar and sl.distance(math.degrees(bar[0]), deg) < 8.5 and bar[2] > 2.25)
        valley = bool(groove and sl.distance(groove["bearing"], deg) < 7.0)
        direct = bar and aimed and bar[1] > 1.32
        other = max(
            [
                v["score"]
                for v in found["ink"]
                if v["radial"] > 0.69 and sl.distance(v["angle"], deg + 180.0) < 9.0
            ]
            + [8.0]
        )
        stamps = [
            v for v in found["ink"] if sl.distance(v["angle"], deg) < 9.5 and 0.70 < v["radial"] < 1.11
        ]
        strongest = max(stamps, key=lambda v: v["score"], default=None)
        explicit = (
            strongest
            and strongest["score"] >= max(21.0, 1.48 * other)
            and sl.distance(strongest["angle"], best["angle"]) < 9.5
        )
        if valley and best["support"] >= 5 and score >= 2.3:
            method = "incised_index"
        elif explicit and direct and score >= 1.52 and best["support"] >= 4:
            method = "mark_and_handle"
        elif (
            score > 3.7
            and best["support"] >= 7
            and score > 2.7 * reverse
            and explicit
            and (strongest["score"] >= 32 or certain)
        ):
            method = "contrasting_mark"
        elif (
            explicit
            and aimed
            and score > 3.7
            and score > reverse
            and best["support"] >= 8
            and bar[2] > 6.0
            and bar[1] > 1.0
            and other < 0.63 * strongest["score"]
        ):
            # An oblique view can foreshorten a tapered handle. Keep
            # this direction provisional until we see a complete sector.
            method = "foreshortened_handle"
        elif (
            certain
            and best["support"] >= 6
            and score >= 2.85
            and score > 2.25 * reverse
            and strongest
            and strongest["score"] > max(14.0, 1.22 * other)
            and sl.distance(strongest["angle"], best["angle"]) < 7.5
        ):
            method = "paired_end_mark"
        else:
            continue
        if (score < reverse * 0.71 and not valley) or (
            not direct
            and method not in ("foreshortened_handle", "paired_end_mark")
            and score < reverse * 1.8
        ):
            continue
        vec = sl.unitless(best["xy"] - found["mid"])
        axis = sl.unitless(found["axis"] * (1 if n == 0 else -1))
        vector = vec * 0.39 + axis * 0.61
        if valley:
            theta = math.radians(groove["bearing"])
            vector = 0.66 * vector + 0.34 * np.array([math.cos(theta), math.sin(theta)])
        candidates.append(
            dict(
                angle=sl.angle(vector),
                method=method,
                point=best["xy"],
                support=best["support"],
                paired_score=round(signal, 5) if paired else None,
                paired_views=support,
                index_strength=round(score, 3),
                opposite=round(reverse, 3),
                index_ink=round(strongest["score"], 2) if strongest else None,
            )
        )
    if len(candidates) == 1:
        return candidates[0]


def legible_labels(g):
    return [
        v for v in g["words"] if v["heat"] > 0.36 and v["support"] >= 4 and 1.06 < v["radial"] < 2.19
    ]


def compatible_text(label, p):
    """Check a known manual range, but do not use decimal positions to assign units."""
    s = label["number"]
    unit = label["units"]
    if s.isdigit():
        if not p:
            return True
        return sl.compatible(p, s, unit[:-1], unit[-1])
    if unit == "°C" and p:
        return bool(re.fullmatch(r"[+-]?\d{1,4}(?:\.\d)?", str(p.get("text"))))
    return s == "other"


def letter_boxes(image, origin, rad, theta):
    """Collect close glyphs at the printed setting. Include a raised
    degree mark, retaining the original pixels and image orientation.
    """
    mat = cv2.getRotationMatrix2D(tuple(origin), theta, 93.0 / rad)
    mat[:, 2] += np.array([89.0, 60.0]) - origin
    a = cv2.warpAffine(image, mat, (179, 121), flags=cv2.INTER_LINEAR)
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    masks = [
        cv2.morphologyEx(g, k, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        for k in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT)
    ]
    inv = cv2.invertAffineTransform(mat)
    proposals = []
    for mode, signal in enumerate(masks):
        scale = np.percentile(signal[40:80, 50:130], 97)
        if scale < 13:
            continue
        for frac in [0.49, 0.66]:
            mask = np.uint8(signal > max(11, scale * frac))
            chunks = []
            for x, y, b, h, n in cv2.connectedComponentsWithStats(mask)[2][1:]:
                if abs(x + b * 0.5 - 89) > 39 or abs(y + h * 0.5 - 60) > 29:
                    continue
                if not (6 < n < 575 and h >= 3 and b >= 2 and h < 37 and b < 51):
                    continue
                chunks.append((int(x), int(y), int(b), int(h)))
            for x, y, w, h in chunks:
                if h < 7 or not 0.13 < w / h < 2.23:
                    continue
                if abs(x + w * 0.5 - 89) > 18 or abs(y + h * 0.5 - 60) > 16:
                    continue
                choices = [(x, y, x + w, y + h)]
                for i, j, b, c in chunks:
                    if (
                        abs(j + 0.5 * c - y - 0.5 * h) < 0.53 * h
                        and (0 <= x - i - b < 0.55 * h or 0 <= i - x - w < 0.55 * h)
                        and 0.46 < c / h < 1.6
                    ) or (
                        -0.24 * h <= x - i - b <= 0.62 * h
                        and 0.23 < c / h < 0.78
                        and 0.12 * h > j - y > -0.69 * h
                        and 0.53 < b / c < 1.7
                    ):
                        choices.append((min(i, x), min(y, j), max(x + w, i + b), max(y + h, j + c)))
                for l, t, r, d in choices:
                    xx = (l + r) * 0.5
                    yy = (t + d) * 0.5
                    dist = math.hypot(xx - 89, yy - 60)
                    if dist > 15 or not 0.3 < (r - l) / (d - t) < 3.8:
                        continue
                    tag = dict(
                        xy=inv @ np.r_[xx, yy, 1.0],
                        axes=np.array([inv[:, :2] @ [r - l, 0.0], inv[:, :2] @ [0.0, d - t]]),
                    )
                    if any(
                        np.max(np.abs([l - i, t - j, r - b, d - c])) < 1.3
                        for _, (i, j, b, c), _ in proposals
                    ):
                        continue
                    proposals.append((dist, (l, t, r, d), tag))
    return sorted(proposals, key=lambda e: e[0])[:12]


def secondary_letter(image, origin, radius, tilt, folder, expired, unit):
    from . import mode_legend

    samples = letter_boxes(image, origin, radius, tilt)
    if not samples or expired():
        return
    reads = mode_legend.read(image, [e[2] for e in samples], folder, expired)
    scores = []
    for (distance, box, _), token in zip(samples, reads):
        if not token or token["score"] < 0.74 or token["hits"] < 0.66 * token["views"]:
            continue
        if token["unit"] and token["unit"] != unit:
            return
        if token["word"] == unit and distance < 12.5:
            scores.append(token["score"])
    if scores and (max(scores) >= 0.94 or (len(scores) >= 2 and max(scores) >= 0.83)):
        return max(scores)


def clipped_word(image, xy, r):
    """A dark display backdrop may completely erase a unit prefix."""
    x, y = np.rint(xy).astype(int)
    dx = max(5, round(0.22 * r))
    dy = max(4, round(0.13 * r))
    row = image[max(0, y - dy) : y + dy + 1, max(0, x - dx) : x + dx + 1]
    if not row.size:
        return True
    gray = cv2.cvtColor(row, cv2.COLOR_BGR2GRAY) if row.ndim == 3 else row
    return (
        max((gray < 5).mean(), (gray > 250).mean()) > 0.71
        or np.ptp(np.percentile(gray, [4.0, 96.0])) < 14
    )


def read_glyph(model, image, point, radius, theta):
    """Read an unnumbered setting in a small window. The network sees
    neither the angle of the handle nor the value on the LCD.
    """
    import torch

    if model is None or radius < 24:
        return
    patches = []
    for scale, turn in (
        (1.0, 0.0),
        (0.93, 4.0),
        (1.11, -3.0),
        (0.86, -3.0),
        (1.04, 3.0),
        (0.96, -6.0),
        (1.08, 6.0),
    ):
        mat = cv2.getRotationMatrix2D(tuple(point), theta + turn, 64.0 / (0.82 * 0.84 * radius * scale))
        mat[:, 2] += np.array([31.5, 23.5]) - point
        a = cv2.warpAffine(
            image, mat, (64, 48), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        patches.append(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a)
    with torch.inference_mode():
        x = torch.from_numpy(np.stack(patches)).float()[:, None] / 255.0
        z = model(x).softmax(1).cpu().numpy()
    means = z.mean(0)
    i, j = np.argsort(-means)[:2]
    return dict(
        word=LABELS[i],
        score=round(float(means[i]), 5),
        support=int((z.argmax(1) == i).sum()),
        views=len(z),
        alternative=LABELS[j],
        runner=round(float(means[j]), 5),
    )


def current_symbol(image, tag, radius, theta):
    """Check for a short solid bar above a broken bar next to a DC legend."""
    center = tag["xy"]
    affine = cv2.getRotationMatrix2D(tuple(center), theta, 185.0 / radius)
    affine[:, 2] += np.array([108.0, 64.0]) - center
    tile = cv2.warpAffine(image, affine, (217, 129), flags=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY) if tile.ndim == 3 else tile
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
    for op in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):
        intensity = cv2.morphologyEx(gray, op, se)
        contrast = np.percentile(intensity[44:84, 62:159], 96)
        if contrast < 19.0:
            continue
        stats = cv2.connectedComponentsWithStats(np.uint8(intensity > max(12.0, 0.52 * contrast)))[2][
            1:
        ]
        for x, y, w, h, area in stats:
            if not (
                15 <= w <= 38
                and 2 <= h <= 8
                and w >= 3.5 * h
                and area > 0.61 * w * h
                and abs(x + 0.5 * w - 108) < 34
                and abs(y + 0.5 * h - 64) < 24
            ):
                continue
            dots = [
                (i + 0.5 * b, j + 0.5 * c)
                for i, j, b, c, n in stats
                if 0.52 * h <= c <= 1.6 * h
                and 0.11 * w < b < 0.35 * w
                and x < i + 0.5 * b < x + w + 1
                and y + h < j + 0.5 * c < y + 3.6 * h
                and n > 0.5 * b * c
            ]
            if (
                len(dots) == 3
                and np.ptp(dots, axis=0)[0] > 0.54 * w
                and np.ptp(dots, axis=0)[1] < 0.63 * h
            ):
                return True
    return False


def shared_mark(model, image, tag, radius, theta):
    """Check beyond a correct-looking suffix for combined settings such as A/mA.
    Align the surrounding text with the LCD, not with the handle direction.
    """
    import torch

    if model is None or radius < 24:
        return
    xy = tag["xy"]
    axis = np.array([np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))])
    patches = []
    for delta in (-0.15, -0.06, 0.0, 0.06, 0.15):
        center = xy + axis * delta * radius
        for scale in (0.89, 1.0, 1.13, 1.24):
            m = cv2.getRotationMatrix2D(tuple(center), theta, 80.0 / (radius * scale))
            m[:, 2] += np.array([39.5, 23.5]) - center
            a = cv2.warpAffine(image, m, (80, 48), borderMode=cv2.BORDER_REPLICATE)
            patches.append(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a)
    with torch.inference_mode():
        x = torch.from_numpy(np.stack(patches)).float()[:, None] / 255.0
        scores = model(x).softmax(1)[:, 1].reshape(5, 4).cpu().numpy()
    # A displaced crop alone often lands on an adjacent mode.
    # For a weak single letter, look at that flank only when the
    # main detector independently assigns weight to a compound legend.
    wide = float(scores[1:4, 2:].mean(1).max())
    side = float(scores[[0, -1]].mean(1).max())
    competing = (
        tag["units"] in ("A", "V", "Ω")
        and tag["units_alternative"] == "other"
        and tag["units_confidence"] < 0.93
    )
    compound = bool(wide > 0.87 or (competing and side > 0.94))
    dc = bool(compound and not wide > 0.87 and current_symbol(image, tag, radius, theta))
    return dict(compound=compound and not dc, dc_symbol=dc, wide=round(wide, 4), edge=round(side, 4))


def indicated(found, p=None, *, letter_check=None, image=None, glyph_reader=None, context_reader=None):
    side = active_side(found)
    if not side:
        return
    angle = side["angle"]
    pool = sorted(legible_labels(found), key=lambda v: sl.distance(v["angle"], angle))
    if len(pool) < 5:
        return
    # Glare or a severely compressed dial may leave a single convincing
    # suffix while most of the other settings disappear. Require some
    # readable context before using an otherwise isolated symbol.
    close = pool[0]
    # If a sector caption (e.g. "ACV") and a numbered position sit on
    # the same ray, the inner number is the dial setting. The outer word
    # may corroborate its dimension, but cannot take its place.
    if not close["number"].isdigit():
        inner = [
            v
            for v in pool[1:]
            if v["number"].isdigit()
            and v["support"] >= 5
            and v["radial"] < 0.86 * close["radial"]
            and v["number_confidence"] > 0.73
            and sl.distance(v["angle"], close["angle"]) < 3.5
        ]
        if inner:
            if len(inner) != 1 or inner[0]["units"][-1:] != close["units"][-1:]:
                return
            close = inner[0]
            pool = [close] + [v for v in pool if v is not close]
    reliable = [v for v in pool if v["support"] >= 5 and v["units_confidence"] > 0.8]
    sparse = len(reliable) < 3
    if sparse and not (
        len(reliable) >= 2
        and not close["number"].isdigit()
        and close["explicit"] > 0.94
        and close["support"] >= 8
        and (side.get("paired_score") or 0.0) > 0.98
        and side["method"] in ("mark_and_handle", "incised_index")
        and any(
            v["units"] == close["units"]
            and v is not close
            and v["units_confidence"] > 0.94
            and 9 < sl.distance(v["angle"], angle) < 48
            for v in reliable
        )
    ):
        return
    if side["method"] == "paired_end_mark":
        # Visible corners of both grip ends are required when the mark
        # itself is faint. Extrapolating the opposite patch by replication
        # can turn a symmetric grip into an apparent arrow.
        r = found["r"]
        shape = found.get("source_shape")
        if any(
            not visible_region(found["mid"] + sign * found["axis"] * 0.92 * r, shape, 0.33 * r)
            for sign in (-1.0, 1.0)
        ):
            return
    if not visible_region(close["xy"], found.get("source_shape"), 0.21 * found["r"]):
        return
    if image is not None and clipped_word(image, close["xy"], found["r"]):
        return
    error = sl.distance(close["angle"], angle)
    if (
        error > 7.5
        or close["support"] < 6
        or close["units_confidence"] < 0.74
        or close["units_agreement"] < 0.76 * close["support"]
        or close["units"] not in ("V", "mV", "A", "mA", "µA", "°C", "Ω", "kΩ", "MΩ")
        or not compatible_text(close, p)
    ):
        return
    if any(
        sl.distance(v["angle"], angle) < max(7.0, error + 4.0)
        and v["units"] != close["units"]
        and v["units_confidence"] > 0.4
        for v in pool[1:]
    ):
        return
    if close["number"].isdigit():
        if (
            close["number_confidence"] < 0.64
            or close["number_agreement"] < 0.66 * close["support"]
            or close["units_confidence"] < 0.78
        ):
            return
        # E.g. 2 MΩ and 2000 kΩ are equivalent limits, but the displayed
        # number would differ by 1000. Do not infer a prefix from the
        # limit alone when a competing unit has the same base symbol.
        competitor = close["units_alternative"]
        if competitor[-1:] == close["units"][-1:] and (
            close["units_confidence"] < 0.93
            or close["number_confidence"] < 0.77
            or (close["explicit"] < 0.88 and close["number_confidence"] < 0.9)
        ):
            return
        neighbours = [
            v
            for v in pool[1:]
            if v["units"] == close["units"]
            and v["units_confidence"] > 0.74
            and v["number"].isdigit()
            and v["number"] != close["number"]
            and v["number_confidence"] > 0.63
            and 5.3 < sl.distance(v["angle"], close["angle"]) < 33
        ]
        if not neighbours:
            return
        # '20' in a resistance sector is easily confused with 20 V.
        # Verify the actual printed suffix or a clear sector legend.
        labels = [
            v
            for v in found["legends"]
            if v["units"] == close["units"][-1]
            and v["units_confidence"] > 0.92
            and v["support"] >= 4
            and sl.distance(v["angle"], angle) < 42.0
        ]
        separation = min(sl.norm(close["xy"] - v["xy"]) for v in pool[1:])
        if separation < 9.0:
            return
        # A foreshortened range ring can look like another coherent
        # sector (both may say 2,20,200). Check spacing and unit text
        # separately; proximity to a decoded number is not a suffix.
        lo, hi = np.percentile([v["radial"] for v in pool], [15, 85])
        clear = close["explicit"] > 0.81 and (found["r"] >= 35 or close["units_confidence"] > 0.97)
        sector = (
            len(labels) > 0
            and close["units_confidence"] > 0.9
            and (min(separation, found["r"] * 0.35) >= 12 or close["units_confidence"] > 0.97)
        )
        surrounding = (
            len(neighbours) > 1
            and hi < 1.38 * lo
            and close["units_confidence"] > 0.975
            and all(n["units_confidence"] > 0.89 for n in neighbours)
        )
        if not (clear or sector or surrounding):
            return
        # A partly occluded number in an adjacent sector may supply
        # the wrong suffix. Without a matching caption, do not transfer
        # a single neighbour's unit to an uncertain number.
        if not (sector or surrounding) and close["number_confidence"] < 0.85:
            return
        if (
            side["method"] == "paired_end_mark"
            and not clear
            and (not surrounding or not sector or error > 3.5)
        ):
            return
        side = dict(
            side,
            printed_suffix=bool(clear),
            sector_legend=bool(sector),
            adjacent_legends=len(neighbours),
            spacing_px=round(separation, 2),
        )
        if side["method"] == "foreshortened_handle":
            if (
                len(neighbours) < 2
                or close["explicit"] < 0.88
                or error > 4.5
                or close["units_confidence"] < 0.9
                or not any(float(v["number"]) < float(close["number"]) for v in neighbours)
                or not any(float(v["number"]) > float(close["number"]) for v in neighbours)
            ):
                return
    else:
        if side["method"] == "foreshortened_handle" or close["number_confidence"] < 0.7 or error > 6.0:
            return
        # An insulated probe can look like a stripe on a symmetrical grip.
        # The opposite end is an explicit negative check, unless there
        # is independent evidence of an incision in the handle.
        if (
            side["method"] != "incised_index"
            and side["opposite"] >= 0.80 * side["index_strength"]
            and (side.get("paired_score") or 0.0) < 0.98
        ):
            return
        if glyph_reader is None:
            return
        glyph = glyph_reader(close)
        if (
            not glyph
            or glyph["word"] != close["units"]
            or glyph["support"] < 0.8 * glyph["views"]
            or glyph["score"] < 0.92
        ):
            return
        if close["units"] in ("Ω", "°C") and glyph.get("alternative") in ("Ω", "°C"):
            if glyph["score"] < 0.97 and close["units_confidence"] < 0.96:
                return
        if sparse:
            if (
                glyph["score"] < 0.975
                or glyph["support"] != glyph["views"]
                or not letter_check
                or (letter_check(close) or 0.0) < 0.83
            ):
                return
        side = dict(side, local_word=glyph)
        if context_reader is not None:
            context = context_reader(close)
            if not context:
                return
            if (
                close["units"] in ("A", "V", "Ω")
                and close["units_confidence"] < 0.97
                and close["units_alternative"] != "other"
                and context["edge"] > 0.91
                and not context["dc_symbol"]
            ):
                return
            # A visible V on the side of a chip may have a cropped m.
            # Check the edge and the angular offset of the word, even
            # if all narrow views agree on that final letter.
            if (
                close["units"] in ("V", "A", "Ω")
                and close["units_alternative"][1:] == close["units"]
                and error > 4.0
                and context["edge"] > 0.9
                and not context["dc_symbol"]
            ):
                return
            if context["compound"]:
                # A small raised degree sign next to C can look like a
                # second word. Require confirmation of the complete °C
                # glyph before making this exception to the context check.
                if close["units"] != "°C" or not letter_check or (letter_check(close) or 0.0) < 0.97:
                    return
            side = dict(side, word_context=context)
        if (
            close["explicit"] < 0.75
            or close["units_confidence"] < 0.88
            or (
                close["units"] in ("V", "A", "Ω")
                and close["units_confidence"] < 0.98
                and close["units_alternative"][1:] == close["units"]
            )
        ):
            if (
                not letter_check
                or found["r"] < 40
                or close["support"] < 8
                or error > 4
                or close["number_confidence"] < 0.87
                or close["explicit"] < 0.5
            ):
                return
            if (
                close["units"] != "°C"
                and close["units_confidence"] < 0.88
                and not any(
                    v["units"] == close["units"]
                    and v["units_confidence"] > 0.90
                    and v["explicit"] > 0.8
                    and 7 < sl.distance(v["angle"], angle) < 44
                    for v in pool[1:]
                )
            ):
                return
            score = letter_check(close)
            if not score:
                return
            side = dict(side, confirmed_glyph=close["units"], glyph_score=score)
    return close, dict(side, angular_error=round(error, 2), ring_marks=len(pool))


def attach(reader, image, p):
    """Only supplement a single live LCD value; never replace the value,
    an existing unit, a measurement mode, a selected range or an alarm.
    """
    from . import field_rows as ff, field_review as fr, selector_index as si
    from .dmm_rotary_unit import _detect_bar_and_tip
    from .measurement_units import live_reading
    from .instrument_scene import valid_box

    if (
        not isinstance(p, dict)
        or p.get("kind") != "digital"
        or p.get("status") != "candidate"
        or not live_reading(p)
        or ff.protected(p)
        or p.get("terminal_range")
        or p.get("unit_source")
        or p.get("conflicting_measurements")
        or p.get("range_conflict")
        or p.get("alarm")
        or reader.target_quantity is not None
        or reader._over_budget()
    ):
        return p
    if (
        not re.fullmatch(r"[+-]?(?:\d{1,7}(?:\.\d{1,6})?|\.\d{1,6})", str(p.get("text")))
        or abs(float(p["text"]) - p["value"]) > 1e-6
    ):
        return p
    method = p.get("read_path") or ""
    if any(
        word in method for word in ("led_", "_led", "emitting", "backlit", "emissive", "control_window")
    ):
        return p
    box = p.get("screen_bbox") or p.get("primary_row_bbox") or p.get("bbox")
    if not valid_box(box):
        return p
    from .lcd_mode_word import supplement

    explicit = supplement(reader, image, p)
    if explicit is not p or reader._over_budget():
        return explicit
    file = reader.root / "models" / WEIGHT
    if not file.is_file():
        return p
    pose = sl.pose(image, p)
    if not pose:
        return p
    bottom, down, w, theta = pose
    if w < 86:
        return p
    model = fr.landmarks.load(file, "cpu")
    v = observe(model, image, pose, reader._over_budget)
    if reader._over_budget():
        return p
    g = geometry(v, w)
    if not g or not 0.12 < g["r"] / w < 0.60:
        return p
    wh = image.shape[1::-1]
    d = (g["mid"] - bottom) / w
    if abs(d @ sl.orient(down)) >= 0.38:
        from .oblique_switch import review

        return review(reader, image, p, pose, g, model)
    if g["support"] < 2:
        return p
    if not (0.22 < d @ down < 1.30 and abs(d @ sl.orient(down)) < 0.38):
        return p
    if np.any(g["mid"] < 0) or np.any(g["mid"] >= wh):
        return p
    if any(h["weight"] > 0.57 * g["weight"] for h in g["hubs"][1:]):
        return p
    g["ink"] = terminal_ink(image, g)
    g["source_shape"] = image.shape[:2]
    pair = reader.root / "models" / PAIRED
    if not pair.is_file() or reader._over_budget():
        return p
    g["paired"] = compare(fr.landmarks.load(pair, "cpu"), cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), g)
    if not g["paired"]:
        return p
    bar = _detect_bar_and_tip(image, *g["mid"], g["r"] / 0.92)
    g["bar"] = bar
    g["groove"] = si.groove(image, g, bar)

    def read_setting(tag):
        file = reader.root / "models" / GLYPH
        if not file.is_file() or reader._over_budget():
            return
        return read_glyph(fr.landmarks.load(file, "cpu"), image, tag["xy"], g["r"], theta)

    def surrounding(tag):
        file = reader.root / "models" / CONTEXT
        if not file.is_file() or reader._over_budget():
            return
        return shared_mark(fr.landmarks.load(file, "cpu"), image, tag, g["r"], theta)

    pick = indicated(
        g,
        p,
        image=image,
        glyph_reader=read_setting,
        context_reader=surrounding,
        letter_check=lambda tag: secondary_letter(
            image, tag["xy"], g["r"], theta, reader.root / "models", reader._over_budget, tag["units"]
        ),
    )
    if not pick or reader._over_budget():
        return p
    legend, proof = pick
    from . import selector_visibility as vis, shared_selector

    if vis.uncertain_prefix(legend, proof) or shared_selector.conflicting_legend(legend, proof):
        return p
    peer = vis.reciprocal(g, proof)
    if peer:
        file = reader.root / "models" / vis.WEIGHT
        if not file.is_file() or reader._over_budget():
            return p
        fine = vis.visibility(image, g, proof["angle"], vis.load(file))
        if not fine or vis.risk(fine, proof, peer) or reader._over_budget():
            return p
        proof = dict(proof, opposite_mark=peer, end_visibility=fine)
    pos = legend["xy"]
    span = g["r"] * np.array([0.25, 0.15])
    sign = proof.pop("point")
    if np.any(pos < 0) or np.any(pos >= wh) or np.any(sign < 0) or np.any(sign >= wh):
        return p
    caption = np.clip(np.r_[pos - span, pos + span] / np.tile(wh, 2), 0, 1).tolist()
    proof.update(
        visible_marker=(sign / wh).tolist(),
        hub=(g["mid"] / wh).tolist(),
        printed_limit=legend["number"] if legend["number"].isdigit() else None,
        word_score=round(legend["units_confidence"], 4),
        views=legend["support"],
        label_center=(pos / wh).tolist(),
        opposite_endpoint_checked=True,
    )
    return fr.publish_unit(p, legend["units"], "rotary_index_and_caption", caption, proof)
