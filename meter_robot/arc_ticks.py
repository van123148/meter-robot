"""Verify scale intervals against radial tick strokes on a normalized disk."""

import cv2
import numpy as np


def _tracks(gray):
    # Rows correspond to radii, columns to clockwise quarter degrees.
    ring = cv2.warpPolar(gray, (306, 1440), (320.0, 320.0), 306.0, cv2.INTER_LINEAR).T
    blur = cv2.blur(ring.astype("f"), (2, 11))
    for radius in range(105, 296, 6):
        yield radius, blur[radius]


def _extend(hit, left, right, cap):
    # Stop before an unobserved interval. Isolated specks beyond it are not endpoints.
    for i in range(cap):
        if not hit[left - 1]:
            break
        left -= 1
    for i in range(cap):
        if not hit[right + 1]:
            break
        right += 1
    return left, right


def recover(gray, path):
    """Infer visible limits only where regular graduations span the label track."""
    values = path["values"]
    slope = path["degrees_per_unit"]
    span = (values[-1] - values[0]) * slope
    n = round((values[-1] - values[0]) / path["step"])
    if n < 2 or abs(span) < 50:
        return None
    start = path["origin"] + values[0] * slope
    tracks = [(r, q) for r, q in _tracks(gray) if 17 < abs(r - path["radius"]) < 112]
    if not tracks:
        return None
    data = np.stack([q for _, q in tracks])
    best = None
    # Contrast between a line and its flanks removes the slowly varying illumination.
    for divisions in range(1, min(26, int(abs(span) / n / 1.12) + 1)):
        count = n * divisions
        if count < 6:
            continue
        pitch = span / count
        offset = max(1, round(1.45 * abs(pitch)))
        a = np.roll(data, offset, axis=1) - data
        b = np.roll(data, -offset, axis=1) - data
        contrast = np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0)
        # Search phase and a small angular drift, not a new value scale.
        drifts = np.linspace(
            -min(abs(span) * 0.035, 6.0), min(abs(span) * 0.035, 6.0), 9
        )
        shifts = np.linspace(
            -min(4.0, 0.5 * abs(pitch)), min(4.0, 0.5 * abs(pitch)), 13
        )
        x = np.arange(count + 1)
        sample = (
            start
            + pitch * x
            + shifts[None, :, None]
            + drifts[:, None, None] * (x / count - 0.5)
        )
        pos = np.rint(4 * sample).astype(int) % 1440
        responses = contrast[:, pos]
        votes = np.clip(responses / 31, -1, 1)
        # Dense uniform submarks win against a harmonic seeing every other tick.
        support = abs(votes.mean(-1)) * (count**0.31)
        i, j, k = np.unravel_index(np.argmax(support), support.shape)
        quality = float(support[i, j, k])
        if best and quality <= best[0]:
            continue
        sign = np.sign(votes[i, j, k].mean())
        refined_pitch = pitch + drifts[j] / count
        first = start + shifts[k] - drifts[j] / 2
        cap = min(2 * divisions, int(max(0, 351 - abs(span)) / abs(pitch)))
        indexes = np.arange(-cap, count + cap + 1)
        centers = np.rint(4 * (first + indexes * refined_pitch)).astype(int) % 1440
        width = max(1, int(0.88 * min(5.0, abs(pitch))))
        neighborhood = (
            sign * contrast[i, (centers[:, None] + np.arange(-width, width + 1)) % 1440]
        )
        peak = np.max(neighborhood, axis=1)
        hit = peak > max(10.0, 0.27 * np.median(peak[cap : cap + count + 1]))
        coverage = float(hit[cap : cap + count + 1].mean())
        if coverage < 0.77 or quality < 1.0:
            continue
        left, right = _extend(hit, cap, count + cap, cap)
        # Suppress fractional extensions unsupported by a half or whole label
        # interval. An adjacent numeral or a hand can also leave a dark stroke.
        unit = divisions // 2 if divisions % 2 == 0 else divisions
        first_count = (cap - left) // unit * unit
        last_count = (right - cap - count) // unit * unit
        left = cap - first_count
        right = cap + count + last_count
        if divisions == 1:
            # When only the major strokes are visible, any apparent extension
            # is indistinguishable from lettering without independent support.
            left, right = cap, cap + count
        if abs(refined_pitch) * (right - left) > 353:
            continue
        delta = path["step"] / divisions
        limits = [values[0] + indexes[left] * delta, values[0] + indexes[right] * delta]
        best = (
            quality,
            {
                "radius": tracks[i][0],
                "subdivisions": divisions,
                "coverage": round(coverage, 3),
                "minor_step": round(delta, 7),
                "limits": np.round(limits, 7).tolist(),
                "inferred": [left != cap, right != cap + count],
                "start_angle": float(first),
                "pitch": float(refined_pitch),
            },
        )
    return best[1] if best else None
