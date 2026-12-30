"""Visual support of a proposed digital reading in the original context.

The detector is intentionally permissive. A scale number, a socket rating,
a keyboard digit, an inactive LCD outline or a legend is not a live display.
This classifier looks around the number, without a proposed numeric value.
"""

import numpy as np
import cv2
from .optical_inference import load as load

WEIGHT = "screen_context.torchscript"
WIDTH = 168
HEIGHT = 72


def patch(a, d, pad=1.28, span=0.99, sx=0.0, sy=0.0, angle=0.0):
    p = np.float32(d["poly"])
    x = (p[1] - p[0] + p[2] - p[3]) * 0.5
    y = (p[2] + p[3] - p[0] - p[1]) * 0.5
    h = max(float(np.linalg.norm(y)), 1.0)
    u = x / max(float(np.linalg.norm(x)), 1.0)
    m = (x + 2.0 * pad * h * u) / WIDTH
    n = (1.0 + 2.0 * span) * y / HEIGHT
    q0 = p.mean(0) + sx * h * u + sy * y
    # rotate the calibrated axes without moving the centre
    mat = np.column_stack([m, n])
    if angle:
        s, c = np.sin(angle), np.cos(angle)
        mat = np.array([[c, -s], [s, c]]) @ mat
    warp = np.column_stack([mat, q0 - mat @ [WIDTH * 0.5, HEIGHT * 0.5]])
    return cv2.warpAffine(
        a,
        warp,
        (WIDTH, HEIGHT),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def evaluate(net, image, groups, expired):
    import torch

    blocks = []
    index = []
    for g in groups:
        if expired():
            return []
        start = len(blocks)
        for d in g[:3]:
            blocks.append(patch(image, d))
            blocks.append(patch(image, d, 1.77, 1.39))
        index.append((start, len(blocks)))
    prob = []
    with torch.inference_mode():
        for j in range(0, len(blocks), 48):
            if expired():
                return []
            batch = torch.from_numpy(np.stack(blocks[j : j + 48])).permute(0, 3, 1, 2).float().div_(255.0)
            prob.extend(net(batch).sigmoid().reshape(-1).tolist())
    r = []
    for i, j in index:
        t = prob[i:j]
        r.append(
            dict(
                median=round(float(np.median(t)), 5),
                minimum=round(min(t), 5),
                maximum=round(max(t), 5),
                strong=sum(v > 0.89 for v in t),
                n=len(t),
            )
            if t
            else {}
        )
    return r
