"""Local recognition of one short printed label (number, unit or state).

An independent crop model. No range, type or multiplier is selected without
an image region. Distinguish the absence of a label from a bare integer.
"""

from collections import Counter
import cv2
import numpy as np
import re

WEIGHT = "plate_imprint.torchscript"
CODE = "0123456789.-"
NAMES = (
    "_ # µ m k M V A µA mA kA µV mV kV Ω kΩ MΩ Hz kHz W mW kW Ah mAh Wh kWh VA kVA °C °F % "
    "psi MPa kPa bar Pa mbar inHg mmHg kg/cm² kgf/cm² rpm F mF nF pF µF dB kg H "
    "DC AC CV CC PV SV SET HOLD MAX MIN OUT IN LIMIT ERROR AVG REL AUX TEMPERATURE VOLTAGE CURRENT"
).split()
NUMBER = re.compile(r"-?(?:\d+(?:\.\d+)?|\.\d+)")
WIDTH = 160
HEIGHT = 48
from .optical_inference import load as load


def word(xy, dx, dy):
    return np.array([xy, dx, dy], dtype="f")


def from_box(poly):
    p = np.float32(poly)
    return word(p.mean(0), (p[1] - p[0] + p[2] - p[3]) * 0.5, (p[2] + p[3] - p[0] - p[1]) * 0.5)


def frame(a, p, sx, sy, style=0):
    xy, dx, dy = p
    M = np.column_stack([dx * (sx / WIDTH), dy * (sy / HEIGHT)])
    mat = np.column_stack([M, xy - M @ [WIDTH * 0.5, HEIGHT * 0.5]])
    tile = cv2.warpAffine(
        a,
        mat,
        (WIDTH, HEIGHT),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if tile.ndim == 2:
        return tile
    if style == 1:
        return np.max(tile, axis=2)
    if style == 2:
        return np.min(tile, axis=2)
    if style == 3:
        return np.uint8(np.clip(0.78 * np.ptp(tile, axis=2) + 0.59 * tile.max(2), 0, 255))
    v = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    if style == 4:
        v = cv2.addWeighted(v, 1.57, cv2.GaussianBlur(v, (7, 7), 1.4), -0.57, 0.0)
    return v


def variants(p, full):
    _, dx, dy = p
    w, h = np.linalg.norm(dx), np.linalg.norm(dy)
    if not (h >= 3.32 and w >= 1.68 and (dx[0] * dy[1] - dx[1] * dy[0]) > 0.44 * w * h):
        return []
    c = 1.81 if w / h > 1.16 else 2.55
    return [(c, 1.81, 0), (1.56, 1.63, 0), (c, 1.98, 1), (c * 1.12, 1.84, 4)] + (
        [(c * 0.92, 1.71, 2), (c, 1.66, 3), (1.4, 1.55, 1), (2.17, 1.99, 0), (2.78, 1.76, 0)]
        if full
        else []
    )


def decode(net, patches):
    import torch

    with torch.inference_mode():
        unit, digits, length = net(torch.from_numpy(np.stack(patches)[:, None]).float().div_(255.0))
        prob, classes = unit.softmax(1).max(1)
        pc, tokens = digits.softmax(2).max(2)
        size, count = length.softmax(1).max(1)
    result = []
    for t, p, letters, conf, n, belief in zip(
        classes.tolist(), prob.tolist(), tokens.tolist(), pc.tolist(), count.tolist(), size.tolist()
    ):
        candidate = NAMES[t]
        q = min([belief] + conf)
        value = "".join(CODE[i - 1] for i in letters if i)
        if (
            any(letters[n:])
            or len(value) != n
            or (value and not NUMBER.fullmatch(value))
            or (not value and candidate == "#")
        ):
            q = 0.0
        result.append((candidate, value, p, q))
    return result


def combine(results):
    tokens = Counter()
    joint = Counter()
    for unit, num, p, q in results:
        if p >= 0.33:
            tokens[unit] += p
        if min(p, q) >= 0.35:
            joint[unit, num] += min(p, q)
    if not results or not tokens:
        return {}
    token, score = tokens.most_common(1)[0]
    lead, weight = joint.most_common(1)[0] if joint else ((None, ""), 0.0)
    same = [min(p, q) for u, n, p, q in results if (u, n) == lead and min(p, q) >= 0.35]
    return dict(
        count=len(results),
        unit=token,
        unit_share=round(score / sum(tokens.values()), 4),
        unit_count=sum(u == token and p > 0.68 for u, _, p, _ in results),
        unit_strong=sum(u == token and p > 0.936 for u, _, p, _ in results),
        kind=lead[0],
        text=lead[1],
        support=len(same),
        strong=sum(v > 0.909 for v in same),
        confidence=round(float(np.median(same)), 4) if same else 0.0,
        share=round(weight / sum(joint.values()), 4) if joint else 0.0,
        choices=[[k, n, round(float(v), 3)] for (k, n), v in joint.most_common(3)],
    )


def recognize(net, image, regions, expired, full=False):
    results = []
    indices = []
    patches = []
    for box in regions:
        if expired():
            return []
        x = variants(box, full)
        indices.append((len(patches), len(patches) + len(x)))
        patches.extend(frame(image, box, *t) for t in x)
    for start in range(0, len(patches), 64):
        if expired():
            return []
        results.extend(decode(net, patches[start : start + 64]))
    return [combine(results[a:b]) for a, b in indices]
