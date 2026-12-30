"""Check polarity on the left of the first *visible* numeral, including a slim leading 1."""

from functools import lru_cache
from pathlib import Path
import io
import cv2
import numpy as np

WEIGHT = "leading_polarity.torchscript"
W = 64
H = 48


def plane(image, first, axis, height):
    """Map a region of width 1.84 glyph heights, including vacant glass left of the display."""
    if height <= 0 or not np.isfinite(axis).all():
        return
    normal = np.asarray([-axis[1], axis[0]])
    scale = height / 35.0
    affine = np.column_stack(
        [axis * scale, normal * scale, first - scale * (axis * 48.0 + normal * 24.0)]
    )
    if not np.isfinite(affine).all():
        return
    chip = cv2.warpAffine(
        image,
        affine,
        (W, H),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if chip.ndim == 3:
        chip = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY)
    return chip


@lru_cache(1)
def load(filename):
    import torch

    return torch.jit.load(io.BytesIO(Path(filename).read_bytes()), map_location="cpu").eval()


def regions(image, points, word, height):
    cells = np.array([v for c, v in zip(word, points) if c.isdigit()])
    if len(cells) < 3 or not np.isfinite(cells).all():
        return
    direction = cells[-1] - cells[0]
    length = np.linalg.norm(direction)
    if length < 0.71 * height or height < 12:
        return
    axis = direction / length
    up = np.array([-axis[1], axis[0]])
    chips = []
    for size, yaw, x, y in (
        (1.0, 0.0, 0.0, 0.0),
        (0.95, 0.027, -0.013, 0.012),
        (1.06, -0.023, 0.009, -0.022),
        (0.984, -0.016, 0.024, 0.014),
        (1.043, 0.024, -0.022, -0.013),
    ):
        a = plane(
            image,
            cells[0] + height * (x * axis + y * up),
            axis * np.cos(yaw) + up * np.sin(yaw),
            height * size,
        )
        if a is None:
            return
        chips.append(a)
    return np.stack(chips)


def inspect(net, image, mapping, word, height):
    import torch

    batch = regions(image, mapping["xy"], word, height)
    if batch is None:
        return
    narrow = int(word.lstrip("-")[0] == "1")
    with torch.inference_mode():
        x = torch.from_numpy(batch).float().div_(255.0)[:, None]
        p = net(x, torch.full((len(batch), 1), float(narrow))).softmax(1).numpy()
    return dict(
        null=round(float(p[:, 0].mean()), 5),
        minus=round(float(p[:, 1].mean()), 5),
        plus=round(float(p[:, 2].mean()), 5),
        low=round(float(p[:, 1].min()), 5),
        high=round(float(p[:, 1].max()), 5),
        support=int(np.sum(p.argmax(1) == 1)),
    )
