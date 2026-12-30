"""An independent local glyph verifier, centred in the original camera frame.
All positions must be supplied by another detector. This local classifier
cannot extend a number or select a decimal gap by itself.
"""

import cv2
import numpy as np
from functools import lru_cache
from pathlib import Path
import io

WEIGHT = "edge_glyphs.torchscript"
CLASSES = "0123456789.-+?"


def crop(frame, center, axis, height):
    normal = np.array([-axis[1], axis[0]])
    xs = height / 33.0
    mat = np.column_stack([axis * xs, normal * xs, center - xs * (axis * 31.5 + normal * 23.5)])
    patch = cv2.warpAffine(
        frame,
        mat,
        (64, 48),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch


@lru_cache(maxsize=1)
def load(f):
    import torch

    return torch.jit.load(io.BytesIO(Path(f).read_bytes()), map_location="cpu").eval()


def verify(net, image, center, axis, height, symbol):
    import torch

    if (
        height < 11
        or symbol not in CLASSES[:-1]
        or not np.isfinite(center).all()
        or not np.isfinite(axis).all()
    ):
        return
    u = np.asarray(center)
    if (u < 1.0).any() or (u >= np.asarray(image.shape[1::-1]) - 1.0).any():
        return
    axis = np.asarray(axis)
    if not 0.97 <= np.linalg.norm(axis) <= 1.03:
        return
    normal = np.array([-axis[1], axis[0]])
    samples = []
    for x, y, rot, scale in (
        (0.0, 0.0, 0.0, 1.0),
        (0.013, -0.012, 0.026, 1.085),
        (-0.021, 0.018, -0.023, 0.922),
        (0.003, 0.015, -0.032, 1.038),
        (-0.005, -0.011, 0.015, 0.96),
    ):
        patch = crop(
            image,
            u + height * (x * axis + y * normal),
            axis * np.cos(rot) + normal * np.sin(rot),
            height * scale,
        )
        samples.append(patch)
    with torch.inference_mode():
        probs = net(torch.from_numpy(np.stack(samples)).float().div_(255.0)[:, None]).softmax(1).numpy()
    ix = CLASSES.index(symbol)
    p = probs.mean(0)
    return dict(
        peak=CLASSES[int(np.argmax(p))],
        score=round(float(p[ix]), 5),
        minimum=round(float(probs[:, ix].min()), 5),
        support=int(np.sum(probs.argmax(1) == ix)),
        non_glyph=round(float(p[-1]), 5),
        plus=round(float(p[-2]), 5),
        minus=round(float(p[-3]), 5),
    )
