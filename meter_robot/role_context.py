"""Look past the last letter before linking two process-controller rows."""

from pathlib import Path
from functools import lru_cache
import cv2, numpy as np

WEIGHT = "complete_role.torchscript"
VOCAB = ["?", "PV", "SV", "SP"]


@lru_cache(maxsize=1)
def load(filename):
    import torch, io

    return torch.jit.load(io.BytesIO(Path(filename).read_bytes()), map_location="cpu").eval()


def read(view, rectangles, net, expired):
    import torch

    tiles = []
    indices = []
    supplement = {}
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    if not rectangles or expired():
        return []
    for index, (box, parts) in enumerate(rectangles):
        x, y, r, t = box

        def append(data):
            for a, b in ((2.52, 2.21), (2.21, 1.96), (2.76, 2.4)):
                ww, hh = (r - x) * a, (t - y) * b
                m = np.array(
                    [[ww / 80.0, 0.0, 0.5 * (x + r) - 0.428 * ww], [0.0, hh / 36.0, 0.5 * (y + t - hh)]]
                )
                tiles.append(
                    cv2.warpAffine(
                        data,
                        m,
                        (80, 36),
                        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                )

        indices.append(len(tiles) // 3)
        append(gray)
        if parts == 2:
            filtered = without_emitters(view, gray, box)
            if filtered is not None:
                supplement[index] = len(tiles) // 3
                append(filtered)
    groups = []
    with torch.inference_mode():
        for i in range(0, len(tiles), 72):
            if expired():
                return []
            data = torch.from_numpy(np.stack(tiles[i : i + 72])[:, None]).float().div_(255.0)
            v = net(data).softmax(-1).numpy()
            for j, q in enumerate(v.reshape(-1, 3, len(VOCAB))):
                score = q.mean(0)
                groups.append(
                    {
                        token: (
                            round(float(score[k]), 5),
                            round(float(np.max(q[:, k])), 4),
                            round(float(np.min(q[:, k])), 4),
                        )
                        for k, token in enumerate(VOCAB)
                    }
                )
    return [
        {key: max(groups[i][key], groups[supplement.get(k, i)][key]) for key in VOCAB}
        for k, i in enumerate(indices)
    ]


def without_emitters(view, gray, box):
    """Exclude a taller, saturated digit next to a neutral printed label.
    Leave intact any ordinary suffix, even one close to the V."""
    x, y, r, t = box
    h = t - y
    if h < 6 or r >= view.shape[1] - 0.8 * h:
        return
    top = max(0, y - h)
    region = view[top : t + h, x : r + int(2.62 * h)]
    b, g, red = cv2.split(region)
    peak = cv2.max(red, g)
    glow = ((cv2.subtract(peak, b) > 58) & (peak > 120) & (cv2.absdiff(red, g) > 21)).astype("u1")
    yy = y - top
    if np.mean(glow[yy : yy + h, : r - x]) > 0.04:
        return
    n, lab, stats, _ = cv2.connectedComponentsWithStats(glow, 8)
    keep = np.zeros_like(glow)
    for k, (left, up, width, height, mass) in enumerate(stats[1:], 1):
        if left < r - x - 1 or left > r - x + 1.62 * h or height < 1.46 * h:
            continue
        if up + height <= yy or up > yy + h or mass < 0.20 * h * h:
            continue
        keep[lab == k] = 1
    if not keep.any():
        return
    radius = max(1, round(0.125 * h))
    keep = cv2.dilate(keep, np.ones((2 * radius + 1,) * 2, "u1"))
    keep[:, : r - x] = 0
    out = gray.copy()
    panel = out[top : top + len(keep), x : x + keep.shape[1]]
    panel[keep != 0] = int(np.median(panel[:, : r - x]))
    return out
