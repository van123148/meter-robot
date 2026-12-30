"""Check a full word including an extra letter at both ends.

An erased 'm' or a text group that is not a single mode needs an abstention.
This verifier can veto, but cannot supply a replacement unit by itself.
"""

import io
from functools import lru_cache
from pathlib import Path
import numpy as np
import cv2

WEIGHT = "screen_mode_context.torchscript"
TOKENS = ("?", "VAC", "VDC", "ADC", "AAC", "mVAC", "mVDC", "mADC", "mAAC")


@lru_cache(maxsize=1)
def load(path):
    import torch

    return torch.jit.load(io.BytesIO(Path(path).read_bytes()), map_location="cpu").eval()


def verify(net, frame, tag):
    import torch

    mid = tag["xy"]
    width, height = np.linalg.norm(tag["axes"], axis=1)
    if height < 6 or width / height > 5.0:
        return
    gray = cv2.cvtColor(frame, 6) if frame.ndim == 3 else frame
    patches = []
    for sx, sy, angle, tx, ty in (
        (1.0, 1.0, 0.0, 0.0, 0.0),
        (1.12, 1.08, 2.0, 0.022, -0.022),
        (1.06, 0.935, -2.0, 0.0, 0.036),
        (0.933, 0.95, -1.0, 0.014, -0.021),
        (1.16, 1.044, 0.0, -0.081, 0.0),
        (1.17, 1.1, -0.8, 0.075, 0.0),
        (0.953, 0.93, 1.75, -0.041, 0.031),
    ):
        k = max(height * sy, width / 4.49) * 2.12 / 40.0
        a = np.deg2rad(angle)
        axis = np.array([np.cos(a), np.sin(a)])
        normal = np.array([-axis[1], axis[0]])
        mat = np.column_stack([axis * k * sx / sy, normal * k])
        transform = np.column_stack([mat, mid + height * (axis * tx + normal * ty) - mat @ [47.5, 19.5]])
        patches.append(cv2.warpAffine(gray, transform, (96, 40), flags=17, borderMode=1))
    with torch.inference_mode():
        z = net(torch.from_numpy(np.stack(patches)).float().div_(255.0)[:, None]).softmax(1).numpy()
    votes = z.mean(0)
    first, second = np.argsort(-votes)[:2]
    return dict(
        token=TOKENS[first],
        score=round(float(votes[first]), 5),
        support=int((z.argmax(1) == first).sum()),
        floor=round(float(z[:, first].min()), 5),
        rival=TOKENS[second],
        second_score=round(float(votes[second]), 5),
    )


def read_polarity(image, tag):
    """Suppress shading and adjacent rows vertically, never erase the
    area to the left and right that may carry a prefix or punctuation."""
    y = tag["region"][1]
    b = tag["region"][3]
    size = min(51, max(7, round(0.8 * (b - y)))) | 1
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    op = cv2.MORPH_TOPHAT if tag["side"] else cv2.MORPH_BLACKHAT
    dark = cv2.morphologyEx(gray, op, k)
    band = cv2.copyMakeBorder(dark[y:b], y, gray.shape[0] - b, 0, 0, cv2.BORDER_REPLICATE)
    return 255 - band


def compare(folder, image, tag, mode):
    path = folder / WEIGHT
    if not path.is_file() or mode not in TOKENS[1:]:
        return
    net = load(path)
    original = verify(net, image, tag)
    if not original:
        return
    if original["token"] not in (mode, "?"):
        return
    if original["token"] == "?" and (original["rival"] != mode or original["second_score"] < 0.14):
        return
    secondary = verify(net, read_polarity(image, tag), tag)
    if not secondary or secondary["token"] not in (mode, "?"):
        return
    if original["token"] == mode and original["score"] > 0.937 and original["floor"] > 0.68:
        if secondary["token"] != mode or secondary["score"] < 0.59:
            return
    elif not (
        secondary["token"] == mode
        and secondary["score"] > 0.948
        and secondary["floor"] > 0.741
        and secondary["support"] == 7
    ):
        return
    return dict(unfiltered=original, flat_field=secondary)
