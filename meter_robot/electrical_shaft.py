"""Score visible needle segments using cross-sections from real electrical dials."""
from pathlib import Path

import cv2
import numpy as np


def profile_features(photo, lines):
    """Each line is two points on the visible shaft, in the photo's pixel coordinates."""
    lines = np.asarray(lines, np.float32).reshape(-1, 2, 2)
    if not len(lines):
        return np.empty((0, 36), dtype=np.float32)
    origins = lines[:, 0]
    delta = lines[:, 1] - origins
    lengths = np.maximum(1, np.linalg.norm(delta, axis=1))
    normal = delta[:, ::-1] * [-1., 1.] / lengths[:, None]
    # Fractional offsets make the description independent of image resolution.
    radii = np.maximum(2.2, .045 * lengths)
    along = origins[:, None, :] + np.linspace(.04, .96, 18)[None, :, None] * delta[:, None, :]
    widths = np.array([-1.65, -1., -.45, -.18, 0, .18, .45, 1., 1.65])
    coords = (along[:, :, None, :] + (radii[:, None] * widths)[:, None, :, None] * normal[:, None, None, :]).astype('f')
    shape = (len(lines), -1)
    sampled = cv2.remap(photo, coords[..., 0].reshape(shape), coords[..., 1].reshape(shape),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(len(lines),18,9,3).astype('f')
    gray = sampled.mean(axis=-1)
    red = sampled[..., 2] - (sampled[..., 1] + sampled[..., 0]) * .5
    sides = np.minimum(gray[:, :, :2].mean(2), gray[:, :, -2:].mean(2))
    core = gray[:, :, 2:7]
    dark = sides - core.min(2)
    centered = sides - core[:, :, 2]
    chroma = red[:, :, 2:7].max(2) - .5*(red[:, :, :2].mean(2)+red[:, :, -2:].mean(2))
    asym = np.abs(gray[:, :, 1] - gray[:, :, -2])
    def describe(x):
        return np.concatenate([np.stack((a.mean(1), np.quantile(a,.25,axis=1),np.quantile(a,.75,axis=1)),axis=1)
                               for a in np.array_split(x,3,axis=1)],axis=1)
    return np.concatenate([describe(v) for v in (dark, centered, chroma, asym)],axis=1).astype('f')


class ShaftProfile:
    def __init__(self, weights):
        with np.load(Path(weights),allow_pickle=False) as model:
            self.weights = model['weights']
            self.intercept = float(model['intercept'].item())

    def probability(self, photo, lines):
        scores = profile_features(photo, lines) @ self.weights + self.intercept
        return 1 / (1 + np.exp(-np.clip(scores, -30, 30)))
