"""Independent line and tick checks in native radial coordinates."""

import math
import cv2
import numpy as np


def track(image, g):
    # Search narrow, interrupted ridges through printed letters. A single
    # isolated tick near the perimeter is not a sufficiently long line.
    z = g["points"]
    c = z[0]
    ray = z[1] - c
    r = np.linalg.norm(ray)
    if r < 28.0 or g["strength"] < 0.22 or g["spread"][1] > 0.019:
        return
    if not 0.28 < np.linalg.norm(z[3] - c) / r < 0.73:
        return
    u = ray / r
    n = np.array([-u[1], u[0]])
    t = np.linspace(0.265, 0.994, 91)
    offsets = np.linspace(-0.129, 0.129, 61)
    mid = z[3]
    at = np.linalg.norm(z[3] - c) / r
    if abs((mid - c) @ n) > 0.082 * r:
        return
    axis = mid[None] + (t[:, None] - at) * (z[1] - mid) / (1.0 - at)
    pp = axis[:, None, :] + offsets[None, :, None] * n * r
    if not (np.all(pp > 0) and np.all(pp < image.shape[1::-1])):
        return
    patch = cv2.remap(image, np.float32(pp), None, cv2.INTER_LINEAR).astype("f")
    blue, green, red = cv2.split(patch)
    light = green * 0.615 + red * 0.23 + blue * 0.155
    traces = []
    delta = np.arange(-6, 7)[None]
    for name, plane in [("black", -light), ("white", light), ("red", red - 0.5 * (green + blue))]:
        bg = (plane[:, 3:12].mean(1) + plane[:, -12:-3].mean(1)) * 0.5
        strength = plane - bg[:, None]
        s1 = plane[:, 16:-16] - plane[:, :-32]
        s2 = plane[:, 16:-16] - plane[:, 32:]
        val = 0.36 * strength[:, 16:-16] + 0.64 * np.minimum(s1, s2)
        y = np.arange(len(t))[:, None]
        zero = np.arange(-7, 8, 2)[:, None]
        end = np.arange(-7, 8, 2)[None, :]
        path = (
            np.rint((1.0 - t[:, None, None]) * zero + t[:, None, None] * end)
            .astype(int)
            .reshape(len(t), -1)
            + 14
        )
        score = val[y, path]
        visible = score > 8.0
        raw = np.clip((score - 4.0) / 26.0, 0.0, 1.0)
        q = (
            raw.mean(0)
            + 0.37 * visible.mean(0)
            + 0.36 * min_piece(raw)
            - 0.017 * (abs(zero) + abs(end) + 0.24 * abs(zero - end)).ravel()
        )
        i = int(q.argmax())
        v = score[:, i]
        ok = v > 9.0
        if not np.any(ok):
            continue
        parts = np.array([u.mean() for u in np.array_split(ok, 5)])
        start = (i // 8) * 2 - 7
        last = (i % 8) * 2 - 7
        line_score = float(q[i] + (0.04 if name == "red" and g["signals"][6] > 0.34 else 0.0))
        traces.append(
            dict(
                ink=name,
                pieces=np.round(parts, 2).tolist(),
                strength=line_score,
                aligned=float(ok.mean()),
                gap=float(np.percentile(v, 60)),
                high=float(np.percentile(v, 80)),
                start=start,
                last=last,
                mid=mid + n * r * 0.0043 * (start * (1.0 - at) + last * at),
                crossing=z[1] + n * r * 0.0043 * last,
            )
        )
    if not traces:
        return
    return max(traces, key=lambda v: v["strength"])


def min_piece(x):
    return np.min([v.mean(0) for v in np.array_split(x, 4)], axis=0)


def interrupted(image, g, d):
    """Coincident tip + printed end + two estimates of an interrupted line.

    Use only for direct contact. Do not extend the substitute to interpolate
    or replace a numerical result. The endpoint's number is checked later.
    """
    if g["strength"] < 0.35 or min(g["probs"][1], g["probs"][3]) < 0.43:
        return
    p = g["points"]
    r = np.linalg.norm(p[1] - p[0])
    m = d["marks"]
    if not (m[1] and m[1]["support"] >= 4 and np.linalg.norm(m[1]["xy"] - p[1]) < 0.04 * r):
        return
    match = any(
        m[i + 2]
        and m[i + 2]["support"] >= 4
        and g["probs"][i + 4] > 0.45
        and np.linalg.norm(p[i + 4] - p[1]) < 0.035 * r
        and np.linalg.norm(m[i + 2]["xy"] - p[1]) < 0.045 * r
        for i in (0, 1)
    )
    if not match:
        return
    tr = track(image, g)
    if not tr or tr["ink"] != "black" or tr["high"] < 23.0 or tr["gap"] < 10.0 or tr["aligned"] < 0.41:
        return
    pieces = tr["pieces"]
    if min(max(pieces[:2]), max(pieces[-2:])) < 0.49 or sum(u > 0.45 for u in pieces) < 3:
        return
    if abs(tr["start"] - tr["last"]) > 6:
        return
    return dict(
        ink=tr["ink"],
        support=tr["aligned"],
        coverage=pieces,
        contrast=tr["high"],
        aligned=tr["aligned"],
        offset=np.linalg.norm(tr["crossing"] - p[1]) / g["side"],
        angular_change=math.degrees(0.0043 * abs(tr["start"] - tr["last"])),
        mid=tr["mid"],
        crossing=tr["crossing"],
        width=0.0,
        broken=True,
    )
