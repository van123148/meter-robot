"""Read only the lit region. Preserve leading signs, zeros, dots and a single narrow '1'."""

import numpy as np
import re, cv2
from collections import Counter
from functools import lru_cache
from .active_digits import signal_views, WIDTH, HEIGHT, ALPHABET
from pathlib import Path

WEIGHT = "lit_text.torchscript"


@lru_cache(maxsize=1)
def load(path):
    import torch, io

    return torch.jit.load(io.BytesIO(Path(path).read_bytes()), map_location="cpu").eval()


def chips(image, d):
    q = np.float32(d["poly"])
    w = 76 * d["width"] / d["height"]
    target = np.float32([[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]])
    proj = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, 76], [0, 76]]))
    for i, (l, r, t, b) in enumerate(
        (
            (9, 10, 10, 9),
            (5, 5, 4, 5),
            (14, 15, 12, 14),
            (22, 10, 8, 13),
            (6, 14, 15, 7),
            (12, 6, 6, 6),
            (23, 22, 11, 12),
            (39, 8, 9, 9),
            (52, 10, 11, 10),
            (64, 13, 11, 8),
            (14, 29, 9, 10),
            (20, 36, 14, 13),
        )
    ):
        mat = (
            cv2.getPerspectiveTransform(
                np.float32([[-l, -t], [w + r, -t], [w + r, 76 + b], [-l, 76 + b]]), target
            )
            @ proj
        )
        patch = cv2.warpPerspective(
            image, mat, (WIDTH, HEIGHT), flags=2 if i % 3 == 0 else 1, borderMode=1
        )
        yield signal_views(patch)


def predict(image, reg, net, expired):
    import torch

    if expired():
        return []
    batch = np.stack(list(chips(image, reg)))
    with torch.inference_mode():
        x = torch.from_numpy(batch).float().permute(0, 3, 1, 2) / 255.0
        prob, idx = net(x).softmax(-1).max(-1)
    out = []
    for inds, scores in zip(idx.tolist(), prob.tolist()):
        prev = 0
        word = []
        cl = []
        for j, s in zip(inds, scores):
            if j and j == prev:
                cl[-1] = max(s, cl[-1])
            elif j:
                word.append(ALPHABET[j - 1])
                cl.append(s)
            prev = j
        out.append(("".join(word), round(min(cl), 5) if cl else 0.0))
    return out


def valid(s):
    return bool(
        re.fullmatch(r"-?(?:\d{1,6}(?:\.\d{1,5})?|\.\d{1,6})", s) and sum(c.isdigit() for c in s) <= 6
    )


def summary(seq, threshold=0.72):
    return Counter(s for s, p in seq if p >= threshold and valid(s))
