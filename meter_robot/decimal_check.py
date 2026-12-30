"""Check length, sign and decimal position without generating a value.

The paired-render classifier never transcribes digits at inference. Multiple
warps of one proposal count as a single location for the consensus score.
"""

import numpy as np

WEIGHT = "punctuator.torchscript"


def structure(text):
    return (
        sum(s.isdigit() for s in text),
        int(text.startswith("-")),
        len(text) - 1 - text.index(".") if "." in text else 0,
    )


def infer(net, image, group, expired, samples=(0, 1, 2, 3, 4, 5, 6, 10)):
    from .field_rows import chips
    import torch

    if net is None or not group or expired():
        return
    out = []
    for i in range(0, min(len(group), 7), 4):
        if expired():
            return
        a = np.concatenate([chips(image, d)[list(samples)] for d in group[i : min(i + 4, 7)]])
        x = torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255.0
        with torch.inference_mode():
            z = net(x)
            out.append(
                np.concatenate([p.softmax(1).numpy() for p in z[:3]], axis=1).reshape(
                    -1, len(samples), 16
                )
            )
    if not expired():
        return np.concatenate(out)


def support(prob, text):
    if prob is None:
        return
    p = np.asarray(prob, dtype=float)
    if (
        p.ndim != 3
        or p.shape[-1] != 16
        or min(p.shape) < 1
        or not np.all(np.isfinite(p))
        or p.min() < 0.0
        or p.max() > 1.0001
    ):
        return
    keys = structure(text)
    if not (1 <= keys[0] <= 6 and keys[-1] <= 6):
        return
    layers = np.split(p, [7, 9], axis=2)
    mass = np.stack([layer[:, :, key] for layer, key in zip(layers, keys)], axis=-1)
    votes = np.stack([layer.argmax(2) == key for layer, key in zip(layers, keys)], axis=-1)
    means = np.mean(mass, axis=1)
    level = np.median(means, axis=0)
    enough = votes.all(axis=2).mean(axis=1) >= 0.50
    observed = means.min(axis=1)
    winner = tuple(int(np.argmax(np.median(layer.mean(1), axis=0))) for layer in layers)
    return dict(
        count=round(float(level[0]), 5),
        sign=round(float(level[1]), 5),
        point=round(float(level[2]), 5),
        joint=int(np.count_nonzero(enough)),
        coherent=int(np.count_nonzero(observed >= 0.69)),
        views=len(p),
        majority=bool(winner == keys),
        best=winner,
    )
