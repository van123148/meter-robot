"""Center detector for disconnected seven-segment numerals and small unit characters."""

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .assets import model_directory

ALPH = "0123456789.-%CFVAW°"


def layer(a, b, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, stride=s, padding=k // 2, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(inplace=True),
    )


class Residual(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.block = nn.Sequential(
            layer(n, n), nn.Conv2d(n, n, 3, padding=1, bias=False), nn.BatchNorm2d(n)
        )

    def forward(self, x):
        return F.silu(x + self.block(x))


class CenterNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = nn.Sequential(layer(1, 16, 5, 2), layer(16, 24, 3, 2), Residual(24))
        self.coarse = nn.Sequential(
            layer(24, 40, 3, 2), Residual(40), Residual(40), layer(40, 32, 1)
        )
        self.head = nn.Sequential(
            layer(56, 40), layer(40, 32), nn.Conv2d(32, len(ALPH) + 5, 1)
        )
        nn.init.constant_(self.head[-1].bias.data[0], -3)

    def forward(self, x):
        t = self.fine(x)
        return self.head(
            torch.cat(
                [t, F.interpolate(self.coarse(t), size=t.shape[2:], mode="nearest")], 1
            )
        )


@lru_cache(maxsize=1)
def get_model(directory):
    m = CenterNet()
    m.load_state_dict(
        torch.load(
            directory / "panel_centers.pt", map_location="cpu", weights_only=True
        )
    )
    return m.eval()


def normalized(im):
    low, high = np.percentile(im, (2, 98))
    return np.clip(
        (im.astype("float32") - low) * (2.0 / max(28, float(high - low))) - 1, -1, 1
    ).astype(np.float32)


@torch.inference_mode()
def infer(tile):
    h, w = tile.shape
    if min(h, w) < 20:
        return []
    x = F.pad(
        torch.tensor(normalized(tile))[None, None],
        (0, (-w) % 8, 0, (-h) % 8),
        mode="replicate",
    )
    t = get_model(model_directory.get())(x).float()
    score = t[:, :1].sigmoid()
    pick = (score == F.max_pool2d(score, 3, 1, 1)) & (score > 0.38)
    iy, ix = torch.where(pick[0, 0])
    raw = t[0, :, iy, ix].T
    conf, idx = raw[:, 5:].softmax(1).max(1)
    wh = raw[:, 3:5].clamp(-3.0, 2.0).exp() * 32
    xy = (torch.stack([ix, iy], dim=1) + raw[:, 1:3] + 0.5) * 4
    vals = torch.cat(
        (
            xy - wh / 2,
            xy + wh / 2,
            score[0, 0, iy, ix, None],
            conf[:, None],
            idx[:, None],
        ),
        1,
    ).numpy()
    return [
        (ALPH[int(i)], float(p), float(pc), np.float64([l, b, r, d]))
        for l, b, r, d, p, pc, i in vals
        if pc > 0.46
    ]
