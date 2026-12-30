"""Reject through-going leads using the forward extension in camera coordinates."""

import cv2
import numpy as np


def through_line(plane, strip, hand):
    """A pointer can hide one or more cells but should not continue across the captions.
    Reconstruct a straight observed ray. The printed graduation centre may differ
    from the actual mechanical spindle, so no pivot constraint is imposed here."""
    track = strip["arc"]

    def point(x, y):
        arc = strip["xx"][0] + x / strip["scale"]
        radius = track["radius"]
        theta = arc / radius
        return track["pivot"] + (radius + (y - strip["up"]) / strip["scale"]) * np.array(
            [np.sin(theta), np.cos(theta)]
        )

    tip = point(hand["at"], strip["up"])
    start = point(*hand["origin"])
    length = float(np.linalg.norm(tip - start))
    h = float(track["step"])
    if length < 1.55 * h or h < 3.0:
        return False
    axis = (tip - start) / length
    perp = np.array([-axis[1], axis[0]])
    # Follow the printed arc outwards in the actual photograph. Sample
    # both flanks so a horizontal edge cannot qualify as a crossing lead.
    y = np.r_[np.linspace(-2.3, -0.8, 26), np.linspace(0.86, 3.91, 66)]
    x = np.arange(-17, 18) / 25.0
    lines = tip + h * (axis * y[:, None, None] + perp * x[None, :, None])
    valid = ((lines >= 0) & (lines < np.asarray(plane.shape[::-1]) - 1)).all((1, 2))
    if valid[:26].sum() < 21 or valid[26:].sum() < 39:
        return False
    bands = cv2.remap(plane, np.float32(lines), None, cv2.INTER_LINEAR).astype("f")
    flank = np.minimum(bands[:, :4].mean(1), bands[:, -4:].mean(1))
    dark = flank[:, None] - bands
    # Allow the outer line to broaden a little. Use the same width reference
    # throughout the scan and admit up to 0.16 cell heights of transverse drift.
    core = dark[:, 13:22].max(1)
    amp = np.percentile(core[:26][valid[:26]], 35)
    if amp < 26:
        return False
    limit = max(21.0, 0.46 * amp)
    active = dark > limit
    width = np.percentile(active[:26, 9:26].sum(1), 30)
    good = (core > limit) & (active[:, 9:26].sum(1) >= max(2, width * 0.56))
    out = good[26:][valid[26:]]
    return bool(out.mean() > 0.816 and all(s.mean() > 0.64 for s in np.array_split(out, 4)))
