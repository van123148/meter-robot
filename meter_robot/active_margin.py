"""Verify the full length of a luminous reading before trusting recognition agreement.
All recognizers can agree on a truncated image."""

import cv2, numpy as np
from . import lit_slots as slots


def bounds(plane, left, right, height):
    h = height
    top = int(0.79 * h)
    bottom = int(2.20 * h)
    work = plane[top:bottom].copy()
    # Fill intra-digit gaps first. Decimal dots and minus signs are included in the
    # envelope of any nearby digit. Cut off indicators separated by wide gaps.
    line = np.max(work, 0) > 0
    intervals = np.where(np.diff(np.r_[False, line, False].astype("i")))[0].reshape(-1, 2)
    output = []
    for l, r in intervals:
        y, x = np.nonzero(work[:, l:r])
        if len(x) < h * h * 0.0024:
            continue
        u, v = top + min(y), top + max(y)
        if v - u < 0.058 * h or r - l < 0.037 * h:
            continue
        if u < 0.818 * h or v > 2.19 * h:
            continue
        if output and l - output[-1][1] < 0.5 * h:
            last = output[-1]
            last[1] = r
            last[2] = min(u, last[2])
            last[3] = max(v, last[3])
            last[4] += len(y)
        else:
            output.append([l, r, u, v, len(y)])
    for l, r, u, v, n in output:
        if min(r, right) - max(l, left) < 0.48 * (right - left):
            continue
        if not 0.61 * h < v - u < 1.42 * h:
            continue
        if min(l, r) >= right or r <= left or n < 0.068 * h * h:
            continue
        yield l, r, u, v


def extension(image, d):
    marks = []
    for mode, t, m, s, (a, w, h, p) in slots.lights(image, d):
        parts = list(bounds(m, h, h + w, h))
        if len(parts) != 1:
            continue
        l, r, u, v = parts[0]
        if l > h + 0.22 * h or r < h + w - 0.22 * h:
            continue
        if max(h - l, r - h - w) < 0.225 * h:
            continue
        marks.append((mode, t, np.float64([l, r, u, v]), p, h, w))
    if len(marks) < 2:
        return
    for mode, t, b, p, h, w in marks:
        paired = [q for q in marks if np.max(np.abs(q[2] - b)) < 0.143 * h]
        if len(paired) < 2 or len({z[0] for z in paired}) < 2:
            continue
        l, r, u, v = np.median([z[2] for z in paired], axis=0)
        if max(h - l, r - h - w) < 0.28 * h:
            continue
        poly = np.float32([[l, u], [r, u], [r, v], [l, v]])
        pts = cv2.perspectiveTransform(poly[None], np.linalg.inv(p))[0]
        if (pts < 0).any() or (pts >= image.shape[1::-1]).any():
            continue
        if r - l > 5.8 * h or min(v - u, r - l) < 0.5 * h:
            continue
        return dict(
            d,
            poly=pts,
            width=d["height"] * (r - l) / h,
            height=d["height"] * (v - u) / h,
            center=pts.mean(0),
            extended_by=[round(float((h - l) / h), 3), round(float((r - h - w) / h), 3)],
            boundary_votes=len(paired),
        )


def full_candidates(image, d, rows):
    """Try a complete detector view first when its endpoints agree with the optical envelope."""
    ext = extension(image, d)
    if not ext:
        return []
    h = d["height"]
    candidates = []
    for other in rows:
        if other is d or other["source"][0].split("-")[0] != d["source"][0].split("-")[0]:
            continue
        if other["width"] < d["width"] + 0.22 * h or abs(other["width"] - ext["width"]) > 0.16 * h:
            continue
        if abs(other["height"] - ext["height"]) > 0.23 * h or abs(other["angle"] - d["angle"]) > 15:
            continue
        if np.linalg.norm(other["center"] - ext["center"]) > 0.17 * h:
            continue
        candidates.append(other)
    return candidates[:1] + [ext]
