"""Small classifier of individually segmented dark/light glyphs, with an 'other' class."""

from functools import lru_cache

import cv2
import numpy as np
import torch
from torch import nn

from .assets import model_directory

ALPH = "0123456789%CFkWmMhVAHzPaBrYngµuT?"


class Shapes(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        cin = 1
        for width in (12, 20, 32):
            layers.extend(
                [
                    nn.Conv2d(cin, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            cin = width
        self.net = nn.Sequential(
            *layers,
            nn.Flatten(),
            nn.Linear(32 * 3 * 2, 52),
            nn.ReLU(),
            nn.Dropout(0.12),
            nn.Linear(52, len(ALPH)),
        )

    def forward(self, x):
        return self.net(x)


def normalize(plane):
    a = np.zeros((28, 20), dtype=np.uint8)
    h, w = plane.shape
    width = int(np.clip(round(w * 45 / h), 5, 16))
    start = (20 - width) // 2
    a[2:-2, start : start + width] = cv2.resize(
        plane, (width, 24), interpolation=cv2.INTER_AREA if h > 22 else cv2.INTER_LINEAR
    )
    return a


@lru_cache(maxsize=1)
def net(directory):
    m = Shapes()
    m.load_state_dict(
        torch.load(directory / "panel_shapes.pt", map_location="cpu", weights_only=True)
    )
    return m.eval()


@torch.inference_mode()
def predict(patches):
    if not patches:
        return []
    x = (
        torch.from_numpy(np.stack([normalize(p) for p in patches])).float()[:, None]
        / 255
    )
    return net(model_directory.get())(x).softmax(-1).numpy()
