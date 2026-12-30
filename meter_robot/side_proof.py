"""A second shape verifier on tight, asymmetric legends and nearby clutter."""

from functools import lru_cache
from pathlib import Path
import cv2, numpy as np

WEIGHT = "controller_side.torchscript"
VOCAB = ("?", "°C", "°F", "PV", "SV", "SP")


@lru_cache(maxsize=1)
def load(path):
    import torch, io

    return torch.jit.load(io.BytesIO(Path(path).read_bytes()), map_location="cpu").eval()


def check(view, items, net, expired):
    import torch

    if not items or expired():
        return
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    tiles = []
    for box, parts in items:
        x, y, r, t = box
        for scale, (a, b) in enumerate(((1.76, 1.82), (1.55, 1.67), (1.94, 2.01))):
            ww, hh = (r - x) * a, (t - y) * b
            m = np.array([[ww / 64.0, 0.0, 0.5 * (x + r - ww)], [0.0, hh / 40.0, 0.5 * (y + t - hh)]])
            tile = cv2.warpAffine(
                gray,
                m,
                (64, 40),
                flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            if scale == 1:
                dx = int(32 * (1.0 - 1 / a) - 2)
                dy = int(20 * (1.0 - 1 / b) - 1)
                pad = np.ones_like(tile, "u1")
                pad[dy:-dy, dx:-dx] = 0
                edge = cv2.dilate(1 - pad, np.ones((5, 5), "u1")) & pad
                tile[pad.astype(bool)] = np.median(tile[edge != 0])
            tiles.append(tile)
    with torch.inference_mode():
        for i in range(0, len(tiles), 63):
            if expired():
                return
            data = torch.from_numpy(np.stack(tiles[i : i + 63])[:, None]).float().div_(255.0)
            prob = net(data).softmax(-1).numpy()
            for j, v in enumerate(prob.reshape(-1, 3, len(VOCAB))):
                score = v.mean(0)
                best = int(score.argmax())
                box, parts = items[i // 3 + j]
                yield VOCAB[best], float(score[best]), float(v[:, best].min()), box, parts
