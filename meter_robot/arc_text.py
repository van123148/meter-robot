"""Read each end of a signed arc from an independent local image.

An endpoint crop knows only the local text. Numeric confidence includes
the decimal and all padding symbols. Reject two independently plausible
scales, inconsistent units, and evidence of another scale passing through.
"""

import io, re
from functools import lru_cache
from collections import Counter
import cv2
import numpy as np

WEIGHT = "arc_label.torchscript"
CAP = [
    "?",
    "#",
    "A",
    "V",
    "mA",
    "mV",
    "µA",
    "µV",
    "kA",
    "kV",
    "W",
    "kW",
    "AMP",
    "AMPS",
    "AMPERES",
    "VOLTS",
    "MILLIAMPERES",
    "VOLTMETER",
    "AMMETER",
    "uA",
]
ALPHABET = "0123456789._"
FULL = {"AMP": "A", "AMPS": "A", "AMPERES": "A", "VOLTS": "V", "MILLIAMPERES": "mA", "uA": "µA"}
NUMBER = re.compile(r"(?:[1-9][0-9]*|0)(?:\.[0-9]+)?\Z")


@lru_cache(1)
def load(file):
    import torch

    return torch.jit.load(io.BytesIO(file.read_bytes()), map_location="cpu").eval()


@lru_cache(1)
def load_variant(file):
    import torch

    return torch.jit.load(io.BytesIO(file.read_bytes()), map_location="cpu").eval()


def tile(a, point, width, angle):
    mat = cv2.getRotationMatrix2D((0.0, 0.0), angle, 112 / width)
    mat[:, 2] = [55.5, 31.5] - mat[:, :2] @ point
    x = cv2.warpAffine(a, mat, (112, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)


def read(net, chips, CAP=CAP):
    import torch

    with torch.inference_mode():
        z = net(torch.from_numpy(np.stack(chips)[:, None]).float() / 255.0)
        score, k = z[:, : len(CAP)].softmax(1).max(1)
        q, chars = z[:, len(CAP) :].reshape(-1, 4, 12).softmax(2).max(2)
    out = []
    for idx, s, p, v in zip(k.tolist(), score.tolist(), q.tolist(), chars.tolist()):
        t = CAP[idx]
        if t == "#":
            t = "".join(ALPHABET[j] for j in v).rstrip("_")
            if not NUMBER.fullmatch(t):
                t = "?"
            s *= min(p)
        out.append((t, round(s, 6)))
    return out


def options(image, geom, i):
    xy = geom["corrected"]
    o, _, l, r = xy[:4]
    pt = xy[i]
    w = geom["w"]
    axis = np.degrees(np.arctan2((r - l)[1], (r - l)[0]))
    tangent = np.degrees(np.arctan2(pt[0] - o[0], o[1] - pt[1]))
    if i == 7:
        for scale in (0.44, 0.72, 1.08, 1.46):
            for angle in (axis - 5.0, axis + 6.0, 0.0):
                yield tile(image, pt, w * scale, angle)
    else:
        for scale in (0.367, 0.457, 0.56):
            for share in (0.0, 0.32, 0.68, 1.0):
                yield tile(image, pt, w * scale, axis + (tangent - axis) * share)


def observe(image, geom, folder):
    if not (folder / WEIGHT).is_file():
        return
    indices = [5, 6]
    if geom["qual"][1] > 0.56 and geom["conf"][7] > 0.165 and geom["mad"][7] < 0.091:
        pt = geom["corrected"][7]
        if (pt > 2).all() and (pt < np.array(image.shape[1::-1]) - 2).all():
            indices.append(7)
    chips = [a for i in indices for a in options(image, geom, i)]
    votes = read(load(folder / WEIGHT), chips)
    return {i: votes[12 * j : 12 * (j + 1)] for j, i in enumerate(indices)}


def consensus(ops):
    if not ops:
        return
    count = Counter(t for t, q in ops if t != "?" and q >= 0.83)
    if not count:
        return
    s, n = count.most_common(1)[0]
    pts = [q for t, q in ops if t == s]
    opp = [(t, q) for t, q in ops if t != s and t != "?" and q > 0.845]
    sizes = {j // 4 for j, (word, p) in enumerate(ops) if word == s and p > 0.83}
    if len(sizes) < 2 or len(pts) < 9 or n < 6 or len(opp) > 1 or any(q > 0.966 for _, q in opp):
        return
    return dict(text=s, hits=n, votes=len(pts), quality=round(float(np.median(pts)), 5))


def symmetric(g, proposals, info):
    if not info:
        return
    xy = g["corrected"]
    w = g["w"]
    left, right = [consensus(info[j]) for j in (5, 6)]
    if not left or not right or left["text"] != right["text"]:
        return
    word = left["text"]
    if not NUMBER.fullmatch(word) or not float(word) > 0:
        return
    if min(left["quality"], right["quality"]) < 0.905 or max(left["quality"], right["quality"]) < 0.97:
        return
    if min(g["conf"][5:7]) < 0.459 or max(g["mad"][5:7]) > 0.062:
        return
    # Words must lie either both inside or both outside the arc.
    o, _, l, r, z = xy[:5]
    pt = xy[5:7]
    side = np.linalg.norm(pt - o, axis=1) / np.linalg.norm(xy[2:4] - o, axis=1)
    if min(side) < 0.53 or max(side) > 1.57 or np.ptp(side) > 0.23 or min(side) < 1 < max(side):
        return
    u = (r - l) / w
    v = np.array([-u[1], u[0]])
    length = (pt[1] - pt[0]) @ u
    if not 0.56 * w < length < 1.556 * w:
        return
    if abs((pt.mean(0) - z) @ u) > 0.112 * w or abs((pt[1] - pt[0]) @ v) > 0.196 * w:
        return
    # On each side, a well supported different original numeral is a veto,
    # as is a second independently confirmed row of scale endpoints.
    strength = 0
    zeros = []
    for d in proposals:
        labels = Counter(t for t, p in d["opinions"] if p > 0.8)
        if not labels:
            continue
        s, n = labels.most_common(1)[0]
        if n < 3:
            continue
        c = np.asarray(d["center"])
        if abs(float(s)) == 0.0 and np.linalg.norm(c - z) < 0.22 * w:
            if abs((c - z) @ u) > 0.072 * w:
                return
            zeros.append(c)
        near = np.linalg.norm(pt - c, axis=1) < 0.072 * w
        if near.any():
            if abs(float(s)) != float(word):
                return
            strength += 1
        elif abs((c - z) @ u) > 0.46 * length and n >= 5 and np.linalg.norm(c - o) < 1.67 * g["r"]:
            if abs(float(s)) != float(word):
                return
    if not strength and (
        min(left["hits"], right["hits"]) < 9 or min(left["quality"], right["quality"]) < 0.972
    ):
        return

    def anchor(d, i):
        return dict(
            text=word,
            number=float(word),
            center=pt[i],
            votes=d["hits"],
            agreement=12,
            confidence=d["quality"],
            source="local_arc_numerals",
        )

    return dict(left=anchor(left, 0), right=anchor(right, 1), zero=zeros)


def caption(g, info, shape):
    if not info or not info.get(7):
        return
    d = consensus(info[7])
    if not d or d["quality"] < 0.984 or d["hits"] < 8:
        return
    t = d["text"]
    if t not in FULL and t not in ("A", "V", "mA", "mV", "µA", "µV"):
        return
    if min(g["conf"][7], g["qual"][1]) < 0.29 or g["mad"][7] > 0.05:
        return
    if len(t) < 3 and (d["votes"] < 12 or d["hits"] < 11 or d["quality"] < 0.994 or g["qual"][1] < 0.91):
        return
    c = g["corrected"][7]
    delta = g["w"] * np.asarray([min(0.61, max(0.125, 0.079 * len(t))), 0.123])
    area = np.stack([c - delta, c + delta]) / np.array(shape[1::-1])
    if np.any(area < 0.0) or np.any(area > 1.0):
        return
    return FULL.get(t, t), area.flatten().tolist(), "local_legend_on_signed_face", d
