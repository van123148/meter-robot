"""Independent check on the full, expanded LCD window, with optical evidence."""

from pathlib import Path
from functools import lru_cache
import io
import numpy as np
from .reflective_stack import ALPHABET, WEIGHT as WEIGHT, grey_stack, sample

WINDOWS = (
    (0.51, 0.51, 0.18, 0.18, 1),
    (0.43, 0.61, 0.148, 0.216, 2),
    (0.61, 0.47, 0.11, 0.22, 1),
    (0.53, 0.53, 0.23, 0.15, 2),
    (0.415, 0.454, 0.16, 0.155, 2),
    (0.57, 0.64, 0.18, 0.20, 1),
)


@lru_cache(maxsize=2)
def load(f):
    import torch

    return torch.jit.load(io.BytesIO(Path(f).read_bytes()), map_location="cpu").eval()


def digits(s):
    return s.lstrip("-").replace(".", "")


def numeric(s):
    return bool(
        s
        and s.count(".") <= 1
        and s.count("-") <= 1
        and not s.endswith(".")
        and s.lstrip("-").replace(".", "").isdigit()
        and 2 <= len(digits(s)) <= 6
    )


def votes(net, frame, group, expired):
    import torch

    out = []
    for start in range(0, min(7, len(group)), 4):
        if expired():
            return []
        chips = []
        for d in group[start : min(start + 4, 7)]:
            if d["height"] <= 0 or d["width"] <= 0:
                return []
            for opt in WINDOWS:
                strip = sample(frame, d["poly"], d["width"], d["height"], *opt)
                chips.append(grey_stack(strip))
        with torch.inference_mode():
            x = torch.from_numpy(np.stack(chips)).permute(0, 3, 1, 2).float().div_(255.0)
            c, i = net(x).softmax(-1).max(-1)
        for k, (probs, indices) in enumerate(zip(c.tolist(), i.tolist())):
            last = 0
            word = []
            score = []
            for conf, index in zip(probs, indices):
                if index and index == last:
                    score[-1] = max(score[-1], conf)
                elif index:
                    word.append(ALPHABET[index - 1])
                    score.append(conf)
                last = index
            text = "".join(word)
            if not numeric(text):
                text = ""
            out.append(
                (
                    start + k // len(WINDOWS),
                    text,
                    round(min(score, default=0.0), 5),
                    [round(c, 5) for c in score],
                )
            )
    return out
