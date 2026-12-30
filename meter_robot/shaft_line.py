"""Fit the observed shaft in native pixels in a strip around a learned crossing.

The pivot can be hidden under an opaque bezel. Fit the visible part first, and
only use a pivot for interpolation when the projected direction is supported.
An unsupported distal tick or a small coloured stop is insufficient.
"""

import cv2
import numpy as np
from functools import lru_cache
import math


def sample(image, g):
    z = g["points"]
    size = g["side"]
    center = z[0]
    at = z[1]
    middle = z[3]
    if g["round"] and np.linalg.norm(center - at) * 0.3 > np.linalg.norm(at - middle):
        middle = 0.5 * (center + at)
    L = np.linalg.norm(at - middle)
    if L < 8 or L < 0.077 * size:
        return
    u = (at - middle) / L
    v = np.array([-u[1], u[0]])
    height = min(max(0.064 * size, 5.0), 0.51 * L)
    step = height / 24.0
    d = np.linspace(-0.57, 1.18, 116)
    points = middle + d[:, None, None] * (at - middle) + v * step * np.arange(-24, 25)[None, :, None]
    valid = (points.min(2) >= 0) & (points < image.shape[1::-1]).all(2)
    if valid[14:100, 19:30].mean() < 0.931:
        return
    patch = cv2.remap(image, points.astype("f"), None, cv2.INTER_LINEAR, borderMode=1).astype("f")
    b, green, r = cv2.split(patch)
    l = 0.156 * b + 0.597 * green + 0.247 * r

    # Local contrast across BOTH flanks. A single edge of a dial housing
    # cannot by itself create a long, isolated ridge.
    def relative(x):
        lo = np.median(x[:, 2:9], axis=1)[:, None]
        hi = np.median(x[:, 40:47], axis=1)[:, None]
        return x - 0.55 * np.maximum(lo, hi) - 0.225 * (lo + hi)

    red = r - 0.5 * (green + b)
    blue = b - 0.5 * (green + r)
    bright = relative(l)
    dark = relative(-l)
    redline = relative(red)
    blueline = relative(blue)
    values = np.array([dark - 0.79 * np.maximum(red - 13, 0), bright, redline, blueline])
    return values, d, middle, at, u, v, step, patch


@lru_cache(1)
def rays():
    # Search a narrow fan of paths. Positions are relative to the predicted
    # intermediate support point (0.0), then the predicted crossing (1.0).
    t = np.linspace(-0.57, 1.18, 116)[13:98]
    starts = np.arange(-8.0, 9.0, 2.0)
    ends = np.arange(-10.0, 11.0, 2.0)
    paths = (
        24.0 + (1.0 - t[:, None, None]) * starts[None, :, None] + t[:, None, None] * ends[None, None, :]
    ).reshape(len(t), -1)
    idx = np.clip(np.rint(paths).astype(int), 2, 46)
    penalty = (
        0.0047
        * (
            np.abs(starts[:, None])
            + 0.8 * np.abs(ends[None, :])
            + np.abs(ends[None, :] - starts[:, None]) * 0.82
        ).ravel()
    )
    return idx, penalty


def fit(image, g):
    q = sample(image, g)
    if q is None:
        return
    values, d, middle, at, u, v, step, patch = q
    idx, penalty = rays()
    trace = np.arange(len(idx))[:, None]
    out = []
    for name, w in zip(("black", "white", "red", "blue"), values):
        # Permit a sub-pixel line. Reward an unbroken shaft over isolated maxima.
        p = cv2.GaussianBlur(w, (3, 3), 0.55)[13:98]
        peak = cv2.dilate(p, np.ones((1, 3), "u1"))
        w0 = peak[trace, idx]
        x = np.clip((w0 - 6) / 52.0, 0, 1)
        score = (
            x.mean(0)
            + 0.44 * (w0 > 19.0).mean(0)
            + 0.26 * np.min([part.mean(0) for part in np.array_split(x, 4)], 0)
            - penalty
        )
        j = np.argmax(score)
        col = idx[:, j]
        z = w0[:, j]
        support = np.mean(z > 16.0)
        samples = (col[:, None] + np.arange(-6, 7)[None, :]).clip(0, 48)
        local = p[trace, samples]
        cutoff = np.maximum(z[:, None] * 0.44, 9.0)
        ink = np.clip(local - 0.74 * cutoff, 0, 84.0) * (local >= cutoff)
        weights = ink.sum(1)
        loc = ((samples - 24) * ink).sum(1) / np.maximum(0.01, weights)
        wgt = np.clip(weights / 60.0, 0, 1.0)
        t = d[13:98]
        good = weights > 3.1
        if np.sum(good) < 15 or np.ptp(t[good]) < 0.43:
            continue
        X = np.stack([1.0 - t, t], 1)
        y = np.zeros(2)
        for k in range(3):
            y = np.linalg.lstsq(X * wgt[:, None], loc * wgt, rcond=None)[0]
            wgt = wgt / np.maximum(1.0, np.abs(loc - X @ y) / 2.15)
        delta = np.abs(X @ y - loc)
        errors = float(np.median(delta[good]))
        sections = [round(float(np.mean(t0 > 13.0)), 3) for t0 in np.array_split(z, 4)]
        ok = (delta < 2.15) & (z > 14.0)
        line = np.array([middle + v * step * y[0], at + v * step * y[1]])
        crossing = line[1]
        axis = line[1] - line[0]
        axis /= np.linalg.norm(axis)
        offset = float(np.linalg.norm(crossing - at) / g["side"])
        width = np.sum(local >= cutoff, axis=1) * step
        advantage = 0.0
        if g["signals"][6] > 0.54 and name == "red":
            advantage = 0.035
        if g["signals"][6] < 0.26 and name == "black":
            advantage = 0.032
        out.append(
            dict(
                ink=name,
                support=float(support),
                coverage=sections,
                contrast=float(np.percentile(z, 41)),
                aligned=float(np.mean(ok)),
                offset=offset,
                angular_change=math.degrees(math.acos(np.clip(float(axis @ u), -1.0, 1.0))),
                mid=line[0],
                crossing=crossing,
                spread=errors * step / g["side"],
                width=float(np.median(width[good]) / g["side"]),
                score=float(score[j] - 0.105 * min(errors, 4) + advantage),
            )
        )
    return max(out, key=lambda q: q["score"], default=None)


def supported(f):
    return bool(
        f
        and f["aligned"] >= 0.44
        and f["support"] >= 0.47
        and f["contrast"] >= 11
        and f["spread"] < 0.0079
        and f["offset"] < 0.031
        and f["angular_change"] <= 10
        and np.sum(np.asarray(f["coverage"]) > 0.48) >= 3
    )


def strong(f):
    return bool(
        supported(f)
        and f["aligned"] > 0.725
        and f["contrast"] > 26
        and f["offset"] < 0.022
        and f["angular_change"] < 5.7
        and min(f["coverage"]) > 0.31
    )
