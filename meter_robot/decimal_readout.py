"""Signed decimal recognition from a deskewed line with a visible right margin.

The line locator predicts a number box, a separate label and segment attributes.
A second network sees the number and attached suffix together. Agreement about
the number does not imply agreement about the unit, or about the operating mode.
"""

from collections import Counter
import cv2
import numpy as np
from . import screen_channels as sc, electrode_strip as es

WEIGHT = "decimal_readout.torchscript"
WORDS = sc.LABELS + ["mF", "dBm", "MHz", "kVA", "g", "cm", "kW·h"]
W, H = 216, 48


def patch(image, d, l, r, t, b, style):
    p = np.float32(d["poly"])
    ratio = d["width"] / d["height"]
    ref = np.float32([[l, t], [l + ratio, t], [l + ratio, t + 1], [l, t + 1]])
    ref *= np.array([W / (l + ratio + r), H / (t + 1.0 + b)])
    trans = cv2.getPerspectiveTransform(ref, p)
    tile = cv2.warpPerspective(
        image, trans, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )
    src = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    if style == "white":
        src = np.max(tile, axis=2)
    elif style == "color":
        src = np.uint8(np.minimum(255.0, np.ptp(tile, axis=2) + 0.21 * np.max(tile, axis=2)))
    elif style == "contrast":
        # Do not expand isolated punctuation into an adjacent whole digit.
        lo, hi = np.percentile(src[12:36, 38:-48], [8, 93])
        src = np.uint8(np.clip((src.astype("f") - lo) * 181.0 / max(24.0, hi - lo) + 34.0, 0, 255))
    elif style == "sharp":
        src = cv2.addWeighted(src, 1.59, cv2.GaussianBlur(src, (7, 7), 1.42), -0.59, 0.0)
    return src


def decode(pred, indices):
    z, q, u = pred
    scores, ids = z.softmax(2).max(2)
    tags = q[:, :3].sigmoid().numpy()
    confidence, count = q[:, 3:14].softmax(1).max(1)
    kind = q[:, 14:18].argmax(1).numpy()
    uni = u.softmax(1).numpy()
    tok = ids.numpy()
    prob = scores.numpy()
    entered = (tok != np.roll(tok, 1, 1)) & (tok > 0)
    entered[:, 0] = tok[:, 0] > 0
    out = []
    for j, (key, idx, aug) in enumerate(indices):
        pos = np.flatnonzero(entered[j])
        if not 1 <= len(pos) <= 10:
            continue
        text = "".join(es.TOKENS[c - 1] for c in tok[j, pos])
        if not es.NUMBER.fullmatch(text):
            continue
        n = len(text.lstrip("-").replace(".", ""))
        if not 1 <= n <= 8:
            continue
        present, neg, point = tags[j]
        align = int(count[j]) == len(text)
        if present < 0.50 or (not align and float(confidence[j]) > 0.91):
            continue
        match = min(neg if text[0] == "-" else 1.0 - neg, point if "." in text else 1.0 - point)
        ok = prob[j, pos]
        u = int(uni[j].argmax())
        out.append(
            (
                key,
                idx,
                aug,
                text,
                float(present),
                float(ok.min()),
                float(ok.mean()),
                float(match),
                float(confidence[j]) if align else 0.0,
                WORDS[u],
                float(uni[j, u]),
                int(kind[j]),
            )
        )
    return out


BASIC = (
    (0.717, 1.43, 0.348, 0.355, "native"),
    (0.56, 1.23, 0.303, 0.285, "contrast"),
    (0.937, 1.74, 0.37, 0.423, "white"),
    (0.79, 1.5, 0.49, 0.38, "native"),
)
RICH = (
    (0.68, 1.28, 0.393, 0.364, "sharp"),
    (0.465, 1.07, 0.337, 0.381, "native"),
    (0.819, 1.84, 0.384, 0.329, "contrast"),
    (0.72, 1.34, 0.41, 0.467, "color"),
)


def scan(model, image, groups, expired, rich=False):
    import torch

    ims = []
    ids = []
    pred = [[] for _ in groups]
    patterns = BASIC + RICH if rich else BASIC

    def flush():
        with torch.inference_mode():
            batch = torch.from_numpy(np.stack(ims)[:, None]).float().div_(255.0)
            for k, *a in decode(model(batch), ids):
                pred[k].append(a)
        ims.clear()
        ids.clear()

    for j, g in enumerate(groups):
        if expired():
            return []
        for i, d in enumerate(g[:6]):
            for n, spec in enumerate(patterns):
                ims.append(patch(image, d, *spec))
                ids.append((j, i, n))
                if len(ims) == 48:
                    if expired():
                        return []
                    flush()
    if ims and not expired():
        flush()
    return pred if not expired() else []


def summarize(rows):
    by = Counter()
    names = Counter()
    for idx, aug, text, p, lo, av, check, ln, u, conf, kind in rows:
        if av < 0.76 or lo < 0.38 or check < 0.42 or p < 0.73:
            continue
        val = p * lo**0.53 * av * (0.43 + 0.57 * ln) * check
        by[text] += val
        if conf > 0.51:
            names[u] += val * conf
    if not by:
        return
    winner, cnt = by.most_common(1)[0]
    good = []
    ids = set()
    support = set()
    styles = set()
    mode = Counter()
    attached = Counter()
    for idx, aug, text, p, lo, av, check, ln, u, conf, kind in rows:
        if text != winner or av < 0.81 or lo < 0.48 or check < 0.5 or p < 0.83:
            continue
        good.append((idx, aug, lo, p, check, ln))
        ids.add(idx)
        mode[kind] += 1
        if min(lo, check) > 0.85 and p > 0.95 and ln > 0.62:
            support.add(idx)
            styles.add(aug)
        if conf > 0.84:
            attached[u] += 1
    if not good:
        return

    def compact(v):
        return [[s, round(float(w), 4)] for s, w in v.most_common(4)]

    return dict(
        text=winner,
        votes=len(good),
        strong=sum(
            1 for _, _, lo, p, check, ln in good if min(lo, check) > 0.85 and p > 0.95 and ln > 0.62
        ),
        support=len(support),
        styles=len(styles),
        views=len(ids),
        mass=round(float(cnt), 4),
        mode=mode.most_common(1)[0][0],
        share=round(float(cnt / sum(by.values())), 4),
        options=compact(by),
        suffix=compact(names),
        unit_votes=dict(attached),
        total=len(rows),
    )
