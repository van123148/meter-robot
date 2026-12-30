"""Re-read an occluded or oblique scale label on the native image, preserving sign and decimal point."""

import re
from collections import defaultdict

import cv2
import numpy as np

from .dial_landmarks import blend, group

SYMS = "_0123456789.-"
LAYOUT = re.compile(r"-?(?:[1-9][0-9]*|0)(?:\.[0-9]+)?\Z")


def chip(a, c, axes, height, width):
    u, v = axes
    w, h = map(np.linalg.norm, axes)
    if min(w, h) < 2.9 or h < 4.0 or max(w, h) > 0.46 * max(a.shape[:2]) or not 0.17 < w / h < 6.6:
        return
    if u[0] * v[1] - u[1] * v[0] < 0.44 * w * h:
        return
    mat = np.column_stack([u * h / w, v]) * max(1.0 / height, w / h / width)
    data = cv2.warpAffine(
        a,
        np.column_stack([mat, c - mat @ [51.5, 23.5]]),
        (104, 48),
        flags=1 | cv2.WARP_INVERSE_MAP,
        borderMode=1,
    )
    return cv2.cvtColor(data, cv2.COLOR_BGR2GRAY)


def inspect_numbers(net, a, views, device="cpu", expired=lambda: False, visual=None):
    import torch

    if expired() or not views:
        return []
    labels = []
    chips = []
    indices = []
    for g in group(views, "numeral", 0.042, 0.165)[:16]:
        if len(g) < 2 or sum(p["heat"] for p in g) < len(views) * 0.18:
            continue
        center = blend(g, "xy")
        axes = blend(g, "axes")
        j = len(labels)
        labels.append(dict(group=g, center=center, axes=axes, opinions=[]))
        for point, span, _ in [
            (center, axes, 0),
            *[(e["xy"], e["axes"], i + 1) for i, e in enumerate(g[:5])],
        ]:
            if expired():
                return []
            for h, w in ((27.0, 74.0), (23.0, 66.0), (31.0, 84.0)) if point is center else ((27.0, 74.0),):
                tile = chip(a, point, span, h, w)
                if tile is None:
                    continue
                if visual is not None and point is center and h == 27.0:
                    visual.append((labels[-1], tile))
                chips.append(tile)
                indices.append(j)
    with torch.inference_mode():
        for k in range(0, len(chips), 64):
            if expired():
                return []
            x = torch.from_numpy(np.stack(chips[k : k + 64]))[:, None].to(device).float() / 255
            logits = net(x)
            scores, ids = logits.softmax(2).max(2)
            for idx, token, p in zip(indices[k : k + 64], ids.cpu().numpy(), scores.cpu().numpy()):
                text = "".join(SYMS[int(t)] for t in token).rstrip("_")
                if not LAYOUT.fullmatch(text):
                    continue
                conf = float(p.min())
                if conf >= 0.48:
                    labels[idx]["opinions"].append((text, conf))
    return labels


def opposite_text(views):
    return [
        dict(v, items=[dict(p, axes=-np.asarray(p["axes"])) if "axes" in p else p for p in v["items"]])
        for v in views
    ]


def validated(net, image, views, device="cpu", expired=lambda: False, visual=None):
    labels = inspect_numbers(net, image, views, device, expired, visual)
    out = [dict(v, items=[dict(x) for x in v["items"]]) for v in views]
    confirmed = []
    for item in labels:
        scores = defaultdict(list)
        for text, confidence in item["opinions"]:
            scores[text].append(confidence)
        if not scores:
            continue
        votes = sorted(scores.items(), key=lambda p: -sum(p[1]))
        value, all_scores = votes[0]
        if len(all_scores) < 3 or np.mean(all_scores) < 0.72 or max(all_scores) < 0.84:
            continue
        if len(votes) > 1 and sum(votes[1][1]) > sum(all_scores) * 0.44:
            continue
        g = item["group"]
        agrees = sum(p.get("text") == value or any(t == value for t, c in p.get("direct", [])) for p in g)
        if not agrees and (len(all_scores) < 5 or np.mean(all_scores) < 0.88):
            continue
        if len(all_scores) < 4 and agrees < 2:
            continue
        conf = float(np.mean(all_scores))
        confirmed.append(
            dict(text=value, votes=len(all_scores), confidence=round(conf, 4), original_votes=agrees)
        )
        for p in g:
            original = next(x for x in out[p["view"]]["items"] if x["xy"] is p["xy"])
            independent = list(p.get("direct", []))
            if any(t != value and c > 0.85 for t, c in independent) and not agrees:
                continue
            if original.get("text") != value and (agrees >= 2 or p["conf"] < conf or len(all_scores) >= 5):
                original.update(text=value, conf=conf)
            if value == original.get("text"):
                original["conf"] = max(conf, float(original["conf"]))
            original["direct"] = [(value, conf), *(independent if len(all_scores) < 4 else independent[:1])]
    return out, confirmed
