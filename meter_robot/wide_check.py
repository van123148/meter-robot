"""Test for missing outer strokes even when several decoders agree on the tight crop."""

import io
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
from .wide_light import ALPHABET, WEIGHT, crop
from .hot_strokes import valid


@lru_cache(maxsize=1)
def load(path):
    import torch

    return torch.jit.load(io.BytesIO(path.read_bytes()), map_location="cpu").eval()


# Vary all four edges, never choose the view with a preferred reading.
WINDOWS = (
    (0.92, 0.91, 0.22, 0.22),
    (0.82, 1.03, 0.14, 0.23),
    (1.02, 0.75, 0.21, 0.135),
    (0.77, 0.76, 0.28, 0.28),
    (0.91, 1.04, 0.26, 0.13),
    (1.04, 0.9, 0.134, 0.30),
)


def vote(image, detector, folder, expired):
    import torch

    f = Path(folder) / WEIGHT
    if expired() or not f.is_file():
        return []
    net = load(f)
    if min(detector["height"], detector["width"]) < 4:
        return []
    tiles = np.stack(
        [
            crop(image, detector["poly"], detector["width"], detector["height"], *window)
            for window in WINDOWS
        ]
    )
    with torch.inference_mode():
        scores, preds = (
            net(torch.from_numpy(tiles).permute(0, 3, 1, 2).float().div_(255.0)).softmax(-1).max(-1)
        )
    votes = []
    for scores0, row in zip(scores.tolist(), preds.tolist()):
        prev = 0
        chars = []
        confidence = []
        for i, score in zip(row, scores0):
            if i and prev != i:
                chars.append(ALPHABET[i - 1])
                confidence.append(score)
            elif i and confidence[-1] < score:
                confidence[-1] = score
            prev = i
        word = "".join(chars)
        p = min(confidence, default=0.0)
        if not valid(word):
            word = ""
            p = 0.0
        votes.append((word, round(p, 5)))
    return votes


def decide(votes):
    table = Counter(t for t, p in votes if p >= 0.8)
    if not table:
        return None
    winner, n = table.most_common(1)[0]
    support = [p for s, p in votes if s == winner]
    if n < 4 or np.median(support) < 0.95:
        return None
    return dict(text=winner, views=n, confidence=round(float(np.median(support)), 4))
