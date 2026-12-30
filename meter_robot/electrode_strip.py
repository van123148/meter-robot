"""Read the whole visible digit strip with margins for signs and narrow characters.
The model sees the original image only. A disconnected sign or isolated point is
localized on its own three-channel stroke map before changing an existing row."""

from collections import Counter
import re
import cv2
import numpy as np

WEIGHT = "active_electrodes.torchscript"
WIDTH, HEIGHT = 248, 64
TOKENS = "0123456789.-"
NUMBER = re.compile(r"-?(?:\d+(?:\.\d+)?|\.\d+)")

from .optical_inference import load as load


def gray_tile(image, obs, l, r, t=0.0, b=0.0, plane="gray"):
    quad = np.float32(obs["poly"])
    w = float(obs["width"] / obs["height"])
    rect = np.float32([[l, 0.344 + t], [l + w, 0.344 + t], [l + w, 1.344 + t], [l, 1.344 + t]])
    rect *= np.array([WIDTH / (l + w + r), HEIGHT / (1.688 + t + b)])
    proj = cv2.getPerspectiveTransform(rect, quad)
    patch = cv2.warpPerspective(
        image,
        proj,
        (WIDTH, HEIGHT),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if plane == "gray":
        x = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    elif plane == "max":
        x = np.max(patch, axis=2).astype("u1")
    elif plane == "stretch":
        x = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        black, white = np.percentile(x[12:54, 47:-36], [4, 94])
        x = np.uint8(np.clip((x.astype("f") - black) * 193.0 / max(26.0, white - black) + 31.0, 0, 255))
    else:
        e = np.ptp(patch, axis=2).astype("f")
        x = np.uint8(np.minimum(255.0, e + 0.19 * np.max(patch, axis=2)))
    return x, proj


def parse(pred, metas):
    z, attributes, ink = pred
    logits, tok = z.softmax(-1).max(-1)
    prob = attributes[:, :5].sigmoid().numpy()
    conf, num = attributes[:, 5:12].softmax(1).max(1)
    state = attributes[:, 12:].softmax(1).numpy()
    loc = ink.sigmoid().numpy()
    inds = tok.numpy()
    valid = (inds != np.roll(inds, 1, 1)) & (inds > 0)
    valid[:, 0] = inds[:, 0] > 0
    scores = logits.numpy()
    rows = []
    for j, (k, proj, plane, view) in enumerate(metas):
        pos = np.flatnonzero(valid[j])
        if not len(pos) or len(pos) > 9:
            continue
        text = "".join(TOKENS[t - 1] for t in inds[j, pos])
        if not NUMBER.fullmatch(text):
            continue
        digits = text.lstrip("-").replace(".", "")
        if not 2 <= len(digits) <= 7:
            continue
        v, s, d, one, tail = prob[j]
        m = min(
            s if text.startswith("-") else 1.0 - s,
            d if "." in text else 1.0 - d,
            tail if text.endswith("1") else 1.0 - tail,
        )
        agree = bool(int(num[j]) + 1 == len(digits))
        if not agree and conf[j] > 0.93:
            continue
        parts = []
        for ch in range(3):
            q = loc[j, ch]
            mx = float(q.max())
            mask = q > max(0.39, 0.62 * mx)
            if not mask.any():
                parts.append(dict(p=round(mx, 4)))
                continue
            y, x = np.where(mask)
            center = np.average(np.array([x, y]).T, axis=0, weights=q[mask])
            coords = np.float32([[*center], [min(x) - 0.5, min(y) - 0.5], [max(x) + 0.5, max(y) + 0.5]])
            orig = cv2.perspectiveTransform(((coords + 0.5) * 4.0)[None], proj)[0]
            parts.append(
                dict(
                    p=round(mx, 4),
                    mass=len(x),
                    xy=orig[0].round(3).tolist(),
                    extent=orig[1:].round(3).tolist(),
                )
            )
        rows.append(
            dict(
                source=k,
                view=view,
                plane=plane,
                text=text,
                low=round(float(scores[j, pos].min()), 4),
                level=round(float(scores[j, pos].mean()), 4),
                valid=round(float(v), 4),
                check=round(float(m), 4),
                len_ok=agree,
                length=round(float(conf[j]), 4),
                first=round(float(one), 4),
                annunciators=state[j].round(3).tolist(),
                marks=parts,
            )
        )
    return rows


def scan(net, image, group, expired, *, rich=True):
    """Decode several crops per proposal, count distinct quadrilaterals separately."""
    import torch

    tiles = []
    meta = []
    out = []
    for k, d in enumerate(group[:7]):
        if expired():
            return []
        specs = [
            (0.84, 0.49, 0.0, 0.0, "gray"),
            (0.69, 0.37, -0.006, -0.048, "stretch"),
            (0.97, 0.58, 0.084, 0.041, "gray"),
            (0.75, 0.57, -0.056, 0.046, "gray"),
            (0.90, 0.42, 0.035, -0.05, "max"),
        ]
        if rich:
            specs += [
                (1.085, 0.37, 0.015, -0.018, "stretch"),
                (0.825, 0.67, 0.051, 0.057, "stretch"),
                (0.728, 0.36, 0.059, -0.012, "gray"),
                (0.86, 0.451, 0.038, 0.0, "chroma"),
            ]
        for i, (l, r, t, b, plane) in enumerate(specs):
            q, proj = gray_tile(image, d, l, r, t, b, plane)
            tiles.append(q)
            meta.append((k, proj, plane, i))
    with torch.inference_mode():
        for j in range(0, len(tiles), 48):
            if expired():
                return []
            batch = torch.from_numpy(np.stack(tiles[j : j + 48])[:, None]).float().div_(255.0)
            out.extend(parse(net(batch), meta[j : j + 48]))
    return out


def summary(group, rows, strict=True):
    pool = [
        q
        for q in rows
        if q["valid"] > 0.9 and q["len_ok"] and q["check"] > 0.68 and q["low"] > 0.61 and q["level"] > 0.84
    ]
    if not pool:
        return
    votes = Counter(q["text"] for q in pool)
    top, n = votes.most_common(1)[0]
    chosen = [q for q in pool if q["text"] == top]
    strong = [
        q
        for q in chosen
        if q["low"] > 0.93 and q["check"] > 0.91 and q["length"] > 0.86 and q["valid"] > 0.978
    ]
    which = {q["source"] for q in strong}
    ratio = n / max(len(pool), 1)
    opacity = np.median([q["annunciators"] for q in chosen], axis=0)
    out = dict(
        text=top,
        votes=n,
        share=round(ratio, 3),
        strong=len(strong),
        support=len(which),
        panes=len(group),
        credible=len(pool),
        examined=len(rows),
        states=opacity.round(3).tolist(),
        second=votes.most_common(2)[1:],
        labels={},
    )
    for j, name in enumerate(("strokes", "sign", "dot")):
        pts = [z["marks"][j] for z in chosen if z["marks"][j]["p"] > 0.71 and z["marks"][j].get("mass")]
        if not pts:
            continue
        xy = np.array([p["xy"] for p in pts])
        center = np.median(xy, axis=0)
        tol = max(1.65, 0.092 * group[0]["height"])
        spread = np.linalg.norm(xy - center, axis=1)
        out["labels"][name] = dict(
            center=center.round(2).tolist(),
            count=len(pts),
            stable=int(np.sum(spread < tol)),
            mass=float(np.median([p["mass"] for p in pts])),
            edge=np.median([p["extent"] for p in pts], axis=0).round(3).tolist(),
            score=round(float(np.median([q["p"] for q in pts])), 4),
        )
    if strict:
        if len(which) < 2 or n < 7 or len(strong) < 5 or ratio < 0.78:
            return
        if len(pool) < 3.1 * len(group) or opacity[0] < 0.63:
            return
        for symbol, name in (("-", "sign"), (".", "dot")):
            q = out["labels"].get(name, {})
            if symbol in top and (q.get("stable", 0) < 0.50 * n or q["score"] < 0.85):
                return
            if symbol not in top and q.get("stable", 0) > 0.44 * n:
                return
    return out
