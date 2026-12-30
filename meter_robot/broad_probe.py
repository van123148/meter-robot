"""Independent readings of luminous wide numerals on a dark dial."""

from pathlib import Path
from collections import Counter
import cv2, re
import numpy as np
from . import dial_gap as rg
from . import dial_landmarks as dl

WEIGHT = "broad_numerals.torchscript"
ALPHA = "_0123456789.-"


def glyph_regions(view, expired):
    """Find comparable bounding boxes across multiple physical contrast thresholds.
    Report minus signs and decimal dots separately. A weak mark must not be
    converted to an integer by merging it into the surrounding frame."""
    groups = []
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    sharp = cv2.addWeighted(gray, 1.54, cv2.GaussianBlur(gray, (0, 0), 2.3), -0.54, 0)
    best = cv2.max(cv2.max(*cv2.split(view)[:2]), view[:, :, 2])
    masks = []
    for plane in (gray, sharp, best):
        lo, hi = np.percentile(plane[148:748, 148:748], (43, 99.65))
        if hi - lo < 66:
            continue
        for k in (0.335, 0.557, 0.745):
            masks.append(np.uint8(plane >= lo + k * (hi - lo)))
    for j, mask in enumerate(masks):
        if expired():
            return []
        for rect in rg.regions(mask):
            x, y, r, b = map(int, rect)
            h = b - y
            distance = np.linalg.norm([0.5 * (x + r) - 448, 0.5 * (y + b) - 448])
            if not 0.366 < (r - x) / h < 4.25 or not 18 < h < 73 or not 147 < distance < 289:
                continue
            if mask[y:b, x:r].mean() > 0.91:
                continue
            g = next((m for m in groups if max(abs(m["box"] - rect)) < 0.21 * h), None)
            if g is None:
                if len(groups) >= 50:
                    continue
                g = dict(box=rect, observed=[], ids=set())
                groups.append(g)
            if j not in g["ids"]:
                g["observed"].append(rect)
                g["ids"].add(j)
    chosen = []
    for g in groups:
        if len(g["observed"]) < 3 or len({v % 3 for v in g["ids"]}) < 2:
            continue
        rect = np.rint(np.median(g["observed"], axis=0)).astype(int)
        dots = sum(int(punctuation(mask, rect)) for mask in masks)
        chosen.append((rect, len(g["observed"]), dots))
    return chosen


def punctuation(mask, box):
    l, t, r, b = map(int, box)
    h = b - t
    gap = round(0.84 * h)
    win = mask[t - gap : b + gap, l - gap : r + gap]
    _, _, stats, ct = cv2.connectedComponentsWithStats(win)
    for j, (x, y, w, d, a) in enumerate(stats[1:], 1):
        if min(x, y) < 1 or x + w >= win.shape[1] or y + d >= win.shape[0]:
            continue
        x -= gap
        y -= gap
        u, v = ct[j] - [gap, gap]
        if a < 0.0024 * h * h:
            continue
        if (
            w > 1.7 * d
            and 0.21 * h < w < 0.75 * h
            and 0.23 * h < v < 0.74 * h
            and -0.41 * h < x + w < 0.06 * h
        ):
            return True
        if (
            0.71 * h < v < 1.2 * h
            and 0.029 * h < min(w, d)
            and max(w, d) < 0.292 * h
            and 0.27 < w / d < 2.43
            and a > 0.30 * w * d
            and -0.409 * h < u < r - l + 0.415 * h
        ):
            return True
    return False


def chips(planes, rect):
    l, t, b, d = map(float, rect)
    h0 = d - t
    w0 = b - l
    for i, plane in enumerate(planes):
        for sx, sy, j in (
            (1.00, 1.34, 0.0),
            (1.113, 1.43, 0.0),
            (0.97, 1.25, 0.0),
            (1.06, 1.36, 0.065),
            (1.06, 1.36, -0.065),
        ):
            w = (w0 + 0.31 * h0) * sx
            h = h0 * sy
            m = np.float32(
                [
                    [w / 80.0, -j * h / 32.0, (b + l - w + j * h) * 0.5],
                    [j * w / 80.0, h / 32.0, (t + d - h - j * w) * 0.5],
                ]
            )
            yield (
                cv2.warpAffine(plane, m, (80, 32), flags=cv2.WARP_INVERSE_MAP + 1, borderMode=1),
                w0 / h0,
            )


def detect(view, folder, expired):
    import torch

    file = Path(folder) / WEIGHT
    if not file.is_file() or expired():
        return []
    groups = glyph_regions(view, expired)
    if not groups or expired():
        return []
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    hi = cv2.max(cv2.max(view[:, :, 0], view[:, :, 1]), view[:, :, 2])
    sharp = cv2.addWeighted(gray, 1.68, cv2.GaussianBlur(gray, (0, 0), 2.1), -0.68, 0)
    planes = [gray, sharp, hi]
    net = dl.load(file, "cpu")
    if net is None:
        return []
    inputs = [pair for rect, _, _ in groups for pair in chips(planes, rect)]
    scores = []
    with torch.inference_mode():
        for i in range(0, len(inputs), 68):
            if expired():
                return []
            tiles, features = zip(*inputs[i : i + 68])
            pix = torch.from_numpy(np.asarray(tiles))[:, None].float().div_(255.0)
            aspect = torch.from_numpy(np.float32(features))[:, None]
            n, l, sgn = net(pix, aspect)
            scores.append((n.softmax(-1).numpy(), l.softmax(-1).numpy(), sgn.sigmoid().numpy()))
    probs, length, aux = (np.concatenate(arr) for arr in zip(*scores))
    result = []
    for i, (rect, n, dots) in enumerate(groups):
        block = slice(i * 15, (i + 1) * 15)
        p = probs[block]
        size = length[block]
        s = aux[block]
        keys = p.argmax(-1)
        votes = Counter()
        for b, ids in enumerate(keys):
            word = "".join(ALPHA[k] for k in ids).rstrip("_")
            if not re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?", word):
                continue
            if size[b].argmax() != len(word):
                continue
            if min(size[b, len(word)], float(p[b].max(-1).min())) < 0.52:
                continue
            votes[word] += 1
        if not votes:
            continue
        text, hits = votes.most_common(1)[0]
        score = float(min(p.mean(0)[i, ALPHA.index(k)] for i, k in enumerate(text.ljust(4, "_"))))
        x, y, r, b = rect
        xy = 0.5 * (rect[:2] + rect[2:]) - 448.0
        result.append(
            dict(
                text=text,
                value=float(text),
                angle=float(np.arctan2(*xy[::-1]) % (2 * np.pi)),
                votes=hits,
                box=rect.tolist(),
                purity=round(score, 5),
                paired=False,
                point=round(float(s[:, 0].mean()), 5),
                minus=round(float(s[:, 1].mean()), 5),
                suspicious=dots,
                contrast_views=n,
                method="broad_numeral",
            )
        )
    return result


def checked(view, folder, expired, prior):
    """Multiple views of the glyphs must agree. Never coerce a decimal to an integer."""
    angles = prior.get("anchor_values") or []
    previous = prior.get("anchor_text") or []
    if len(angles) != 2 or len(previous) != 2:
        return []
    for value, text in zip(angles, previous):
        if not isinstance(text, str) or not text.isdigit() or float(text) != value:
            return []
    observed = detect(view, folder, expired)
    output = []
    for o in observed:
        if o["contrast_views"] < 4:
            continue
        if o["votes"] >= 10 and (o["minus"] > 0.48 or o["point"] > 0.52 or not o["text"].isdigit()):
            return []
        if o["votes"] < 10 or not o["text"].isdigit():
            continue
        if o["suspicious"] >= 3 or max(o["minus"], o["point"]) > 0.22:
            return []
        weak = o["purity"] < 0.80 or o["votes"] < 13
        if weak and (o["value"] not in angles or o["purity"] < 0.49):
            continue
        output.append(dict(o, paired=weak))
    if len(output) < 4 or sum(o["purity"] > 0.90 and o["votes"] >= 13 for o in output) < 3:
        return []
    return output
