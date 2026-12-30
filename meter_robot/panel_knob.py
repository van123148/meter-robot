"""Separate an adjustable temperature knob below a lighted display from an analogue gauge."""

import cv2, numpy as np


def sample(image, center, start, end, steps=116, angles=540):
    theta = np.arange(angles) * (np.pi * 2.0 / angles)
    xy = (
        center
        + np.array([np.cos(theta), np.sin(theta)]).T[:, None]
        * np.linspace(start, end, steps)[None, :, None]
    )
    if np.min(xy) < 0 or (xy >= np.array(image.shape[1::-1]) - 1).any():
        return
    return cv2.remap(image, np.float32(xy), None, 1, borderMode=1)


def ridges(a):
    """Regular knurling on the outside of an adjustment wheel remains visible *past* all tick marks."""
    z = np.float32(a)
    smooth = cv2.GaussianBlur(z, (1, 21), 3.0)
    profile = z - smooth
    amp = profile.std(0)
    energy = np.square(abs(np.fft.rfft(profile, axis=0)))
    rate = np.sqrt(energy[24:143].max(0) / (energy[5:].sum(0) + 1e-5))
    return float(np.max(rate * np.minimum(1.0, amp / 12)))


def structure(image, row):
    if row.get("kind") != "pointer" or row.get("unit") not in ("°C", "°F"):
        return
    if row.get("read_path") != "local_angular_bracket" or not row.get("estimate_only"):
        return
    if row.get("scale_selection_uncertain"):
        return
    if not row.get("unit_bbox") or len(row.get("anchor_values") or []) != 2:
        return
    origin = row.get("pivot_xy_normalized")
    tip = row.get("tip_xy_normalized")
    if np.shape(origin) != (2,) or np.shape(tip) != (2,):
        return
    wh = image.shape[1::-1]
    c = np.float32(origin) * wh
    t = np.float32(tip) * wh
    radius = float(np.linalg.norm(t - c))
    if radius < 39 or radius < 0.086 * min(wh) or c[1] < 0.46 * wh[1]:
        return
    polar = sample(image, c, 0.08 * radius, 1.24 * radius, 117, 540)
    if polar is None:
        return
    gray = cv2.cvtColor(polar, cv2.COLOR_BGR2GRAY).astype("f")
    # A broad metal disc covers both sides of the shaft. Need the two
    # annuli of the ring and a marked outer index with no shaft inside.
    v0 = np.median(gray[:, 5:31])
    v1 = np.median(gray[:, 57:74])
    v2 = np.median(gray[:, 89:109])
    if min(v0, v2) < 113 or min(v0, v2) - v1 < 71:
        return
    if np.mean(gray[:, 4:27] > v1 + 45) < 0.76:
        return
    knurl = ridges(gray[:, 99:117])
    if knurl < 0.255:
        return
    b, g, r = cv2.split(polar.astype("f"))
    ink = r - np.maximum(b, g)
    degree = np.arctan2(*(t - c)[::-1])
    col = round(degree * 540 / (np.pi * 2))
    line = ink[np.arange(col - 9, col + 10) % 540].max(0)
    if np.mean(line[48:85] > 38) < 0.67 or np.mean(line[:26] > 27) > 0.18:
        return
    return dict(
        outer_texture=round(knurl, 4),
        center_to_ring_delta=round(float(v0 - v1), 2),
        marking_fraction=round(float(np.mean(line[48:85] > 38)), 3),
        radius=radius,
        origin=origin,
    )


def joined(image, row, facts):
    u = facts["origin"]
    wh = image.shape[1::-1]
    xy = np.asarray(row["center"])
    r = facts["radius"]
    dx, dy = np.array(wh) * u - xy
    return (
        abs(dx) < 0.58 * r
        and 1.28 * r < dy < 2.85 * r
        and 0.79 * r < row["width"] < 2.19 * r
        and 0.22 * r < row["height"] < 0.96 * r
        and abs(row["angle"]) < 12
    )
