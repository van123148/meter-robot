"""Local active words. Keep the state of a display separate from its unit."""

import cv2
import numpy as np
from .electrode_strip import load

WEIGHT = "annunciator_word.torchscript"
WORDS = (
    "?",
    "V",
    "mV",
    "µV",
    "kV",
    "A",
    "mA",
    "µA",
    "kA",
    "Ω",
    "kΩ",
    "MΩ",
    "Hz",
    "kHz",
    "F",
    "nF",
    "µF",
    "mF",
    "pF",
    "°C",
    "°F",
    "%",
    "W",
    "kW",
    "VA",
    "bar",
    "mbar",
    "psi",
    "kPa",
    "MPa",
    "Pa",
    "x10",
    "x100",
    "x1000",
    "x0.1",
    "x0.01",
    "x0.001",
    "HOLD",
    "MAX",
    "MIN",
    "PEAK",
    "AVG",
    "REL",
    "SET",
    "DC",
    "AC",
    "AUTO",
)
STATES = frozenset(("HOLD", "MAX", "MIN", "PEAK", "AVG", "REL", "SET"))


def predict(model, img, boxes, expired, tiles=None):
    import torch

    if not boxes or expired():
        return []
    transforms = tiles or [
        (87, 49, 0.0, 0.0),
        (74, 47, 0.0, 0.0),
        (97, 53, 0.0, 0.0),
        (83, 57, 0.0, 0.0),
        (72, 52, -0.09, 0.0),
        (93, 45, 0.06, 0.0),
    ]
    batch = []
    for x, y, r, b in boxes:
        w = r - x
        h = b - y
        for tw, th, dx, dy in transforms:
            mat = np.array(
                [
                    [w * 2.0 / tw, 0.0, (x + r) * 0.5 + (dx - 108.0 / tw) * w],
                    [0.0, h * 2.0 / th, (b + y) * 0.5 + (dy - 48.0 / th) * h],
                ],
                dtype="f",
            )
            batch.append(
                cv2.warpAffine(
                    img,
                    mat,
                    (108, 48),
                    flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            )
    scores = []
    with torch.inference_mode():
        for k in range(0, len(batch), 88):
            if expired():
                return []
            x = torch.from_numpy(np.stack(batch[k : k + 88])[:, None]).float() / 255.0
            scores.extend(model(x).softmax(-1).numpy())
    prob = np.array(scores).reshape(len(boxes), len(transforms), len(WORDS))
    result = []
    for i, row in enumerate(prob):
        score = row.mean(0)
        key = int(score.argmax())
        result.append(
            dict(
                word=WORDS[key],
                score=round(float(score[key]), 4),
                hits=int(np.sum(np.argmax(row, 1) == key)),
                strong=int(np.sum(row[:, key] > 0.88)),
                n=len(row),
                alt=WORDS[int(np.argsort(score)[-2])],
                next=round(float(np.partition(score, -2)[-2]), 4),
            )
        )
    return result


def fields(gray, w, polarity):
    """Propose letters in free space near a rectified 100-pixel high row."""
    u = gray if polarity > 0 else 255 - gray
    primary = u[98:193, 119 : 110 + w]
    light = float(np.percentile(primary, 90))
    dim = float(np.percentile(primary, 22))
    contrast = light - dim
    if contrast < 13:
        return
    center = np.array([115 + w * 0.5, 145])
    rad = np.ones((21, 21), "u1")
    hat = cv2.morphologyEx(u, cv2.MORPH_TOPHAT, rad)
    for level in (0.195, 0.325, 0.472, 0.612):
        mask = np.uint8(hat > max(7.0, level * contrast))
        _, ids, stats, centers = cv2.connectedComponentsWithStats(mask)
        parts = []
        for j, (x, y, b, h, n) in enumerate(stats[1:], 1):
            if (
                x < 8
                or y < 2
                or x + b >= gray.shape[1] - 2
                or y + h >= gray.shape[0] - 2
                or b < 2
                or h < 3
                or n < 6
                or h > 40
                or b > 113
                or n < 0.104 * b * h
            ):
                continue
            mid = centers[j]
            a, b1 = mid - center
            if a < -0.5 * w - 53 or a > 0.5 * w + 93:
                continue
            if abs(b1) < 50 and a < 0.5 * w + 1 and not (-w * 0.5 - 53 < a < -w * 0.5 + 8):
                continue
            patch = hat[y : y + h, x : x + b]
            gain = np.percentile(patch[ids[y : y + h, x : x + b] == j], 66) / contrast
            parts.append((int(x), int(y), int(x + b), int(y + h), int(n), float(gain)))
        if len(parts) > 106:
            continue
        parts.sort()
        for j, q in enumerate(parts):
            x, y, r, b, n, d = q
            if y + 1 >= b or b - y < 4:
                continue
            if any(
                (
                    xx < x
                    and x - xx1 < 0.39 * max(b - y, h - v)
                    and 0 < xx1 - x + 0.46 * (b - y)
                    and abs(b - h) < 0.27 * (b - y)
                    and h - v > 0.39 * (b - y)
                )
                for xx, v, xx1, h, _, _ in parts[:j]
            ):
                continue
            gains = [d]
            count = 1
            for v in parts[j + 1 :]:
                l, t, x1, y1, n1, g = v
                h = max(b - y, y1 - t)
                if l - r > max(11, h * 0.94):
                    break
                if l < x + (r - x) * 0.18 or min(y1, b) - max(t, y) < 0.2 * min(b - y, y1 - t):
                    continue
                if max(b - y, y1 - t) > 3.45 * min(b - y, y1 - t) and n1 > n:
                    continue
                if abs(y1 - b) > 0.46 * h and abs(t - y) > 0.46 * h:
                    continue
                if l - r > 0.73 * h and not (count == 1 and l - r < 1.12 * h and r - x < h * 1.3):
                    break
                x, y, r, b, n = min(x, l), min(y, t), max(r, x1), max(b, y1), n + n1
                gains.append(g)
                count += 1
                if count >= 6:
                    break
            h = b - y
            if h < 8 or h > 36 or not 0.29 <= (r - x) / h <= 5.85 or not 0.11 <= n / (h * (r - x)) <= 0.819:
                continue
            cx = (x + r) * 0.5
            cy = (y + b) * 0.5
            if cy < 96:
                where = "above"
            elif cy > 194:
                where = "below"
            elif cx > 115 + w:
                where = "right"
            else:
                where = "left"
            if cx < 85 or cx > w + 203 or cy < 20 or cy > 250:
                continue
            yield dict(
                bbox=(x, y, r, b),
                height=h,
                count=count,
                gain=round(float(np.median(gains)), 3),
                level=level,
                part=where,
            )


def scan(model, image, obs, expired):
    from .strip_review import rectify

    patch = rectify(image, obs)
    if patch is None:
        return []
    chip, width, m = patch
    gray = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY)
    inv = np.linalg.inv(m)
    planes = [gray]
    colour = np.max(chip, axis=2)
    if np.mean((colour - gray)[99:190, 115 : 115 + width]) > 12:
        planes.append(colour)
    results = []
    for i, g in enumerate(planes):
        tags = {}
        for polarity in (1, -1):
            for q in fields(g, width, polarity):
                if q["gain"] < 0.26:
                    continue
                x, y, r, b = q["bbox"]
                idx = tuple(round(v / 2.7) for v in (x, y, r, b)) + (polarity,)
                if idx in tags:
                    tags[idx]["levels"] += 1
                    continue
                tags[idx] = dict(q, polarity=polarity, levels=1)
        items = sorted(tags.values(), key=lambda t: -(t["levels"] + min(0.9, t["gain"])))[:72]
        verified = predict(model, g, [z["bbox"] for z in items], expired)
        for d, v in zip(items, verified):
            if v["word"] == "?" or v["score"] < 0.43:
                continue
            x, y, r, b = d["bbox"]
            quad = cv2.perspectiveTransform(np.float32([[[x, y], [r, y], [r, b], [x, b]]]), inv)[0]
            if not np.isfinite(quad).all():
                continue
            clip = np.clip(np.r_[quad.min(0), quad.max(0)] / np.tile(image.shape[1::-1], 2), 0.0, 1.0)
            results.append(dict(d, **v, source_box=clip.tolist(), plane=i, span=width))
    return results


def token_groups(details):
    from .instrument_scene import same, valid_box

    pool = []
    for j, probes in enumerate(details):
        for x in probes:
            a, b, r, t = x["bbox"]
            s = x["span"]
            txt = x["word"]
            if (
                x["gain"] < 0.46
                or x["gain"] > 1.84
                or x["hits"] < 3
                or x["score"] < 0.50
                or not valid_box(x["source_box"])
            ):
                continue
            if x["part"] == "left" and txt not in ("DC", "AC", "AUTO") and txt not in STATES:
                continue
            if txt in STATES:
                # Buttons below the glass are not active indicators.
                if x["part"] not in ("above", "right", "left") or t < 34 or t - b > 32 or a > 141 + s:
                    continue
            elif txt in ("DC", "AC", "AUTO"):
                pass
            else:
                if a < 113 + 0.41 * s or a > 115 + s + 52:
                    continue
                if x["part"] == "below" and (b > 226 or r > 162 + s or b < 181):
                    continue
                if x["part"] == "above" and (t < 46 or r > 173 + s):
                    continue
                if not 0.27 < (r - a) / (t - b) < 4.1:
                    continue
            for g in pool:
                if txt != g["word"] or not same(x["source_box"], g["box"]):
                    continue
                break
            else:
                g = dict(word=txt, box=x["source_box"], items={})
                pool.append(g)
            if j not in g["items"] or x["score"] > g["items"][j]["score"]:
                g["items"][j] = x
    best = []
    for g in pool:
        obs = list(g["items"].values())
        if len(obs) < 2:
            continue
        score = float(np.median([p["score"] for p in obs]))
        coords = np.median([p["source_box"] for p in obs], axis=0).tolist()
        best.append(
            dict(
                word=g["word"],
                unit_bbox=coords,
                views=len(obs),
                score=round(score, 4),
                hits=sum(p["hits"] for p in obs),
                strong=sum(p["strong"] for p in obs),
                objects=[(k, p["bbox"]) for k, p in g["items"].items()],
            )
        )
    return sorted(best, key=lambda z: -(z["views"] + 0.5 * z["score"]))


def v_shape(image, group, obj):
    """Check a pair of converging strokes, their contrast, and the absence of a prefix."""
    from .strip_review import rectify

    hits = 0
    for j, b in obj["objects"]:
        out = rectify(image, group[j])
        if out is None:
            continue
        chip, w, _ = out
        l, t, r, u = b
        if t < 181 or l - 20 < 115 + 0.42 * w or u - t < 9 or not 0.36 <= (r - l) / (u - t) <= 1.3:
            continue
        g = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY)
        h = u - t
        x = g[t:u, l:r]
        n = g[t:u, l - int(0.84 * h) : l - 1]
        if n.size == 0:
            continue
        z = cv2.resize(x, (19, 25), interpolation=cv2.INTER_CUBIC)
        low, high = np.percentile(z, [12, 82])
        if high - low < 12 or (n < low + 0.28 * (high - low)).mean() > 0.142:
            continue
        mask = z < low + 0.55 * (high - low)
        left = mask[:12, :7].mean()
        right = mask[:12, -7:].mean()
        foot = mask[-7:, 6:14].mean()
        top = mask[:9, 7:12].mean()
        outside = max(mask[-6:, :4].mean(), mask[-6:, -4:].mean())
        if (
            min(left, right) > 0.225
            and 0.5 * (left + right) > 0.30
            and foot > 0.54
            and top < 0.20
            and outside < 0.34
        ):
            hits += 1
    return hits


def inspect(image, group, folder, expired):
    path = folder / WEIGHT
    if expired() or not path.is_file():
        return [], None
    net = load(path)
    out = []
    for d in group[:6]:
        if expired():
            return [], None
        out.append(scan(net, image, d, expired))
    return judge(image, group, out)


def judge(image, group, raw):
    v = token_groups(raw)
    state = next(
        (
            d
            for d in v
            if d["word"] in STATES and d["views"] >= 3 and d["score"] >= 0.87 and d["strong"] >= 8
        ),
        None,
    )
    notices = []
    for d in v:
        code = d["word"]
        if code not in (
            "V",
            "mV",
            "A",
            "mA",
            "µA",
            "µV",
            "°C",
            "°F",
            "nF",
            "µF",
            "kΩ",
            "MΩ",
            "Hz",
            "kHz",
            "pF",
        ):
            continue
        if code == "V" and d["views"] >= 4 and d["score"] > 0.53 and d["hits"] >= 15:
            checks = v_shape(image, group, d)
            if checks >= 3:
                d["v_strokes"] = checks
        if d["score"] < 0.645 and "v_strokes" not in d:
            continue
        key = {k: y for k, y in d.items() if k != "objects"}
        notices.append(key)
    if state:
        state = {k: y for k, y in state.items() if k != "objects"}
    return notices, state
