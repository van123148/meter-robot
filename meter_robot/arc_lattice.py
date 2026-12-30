"""Cross-check the centres and periodicity of visible radial marks on small laboratory arcs."""

import math, cv2
import numpy as np


def circle(g):
    l, r, z = g["xy"][2:5]
    chord = r - l
    points = np.asarray([l, r, z])
    theta = math.atan2(chord[1], chord[0])
    basis = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
    t = (points - z) @ basis.T
    if abs(np.linalg.det(t[:2])) < 0.027 * g["w"] ** 2:
        return
    c = np.linalg.solve(2 * t[:2], np.sum(t[:2] ** 2, axis=1))
    radius = np.linalg.norm(c)
    if not 0.52 * g["w"] < radius < 2.8 * g["w"] or abs(c[0]) > 0.156 * g["w"] or c[1] <= 0:
        return
    center = z + c @ basis

    def polar(pts):
        v = (pts - center) @ basis.T
        return np.arctan2(v[..., 0], -v[..., 1])

    left, right, zero = polar(points)
    if min(right - zero, zero - left) < 0.69 * max(right - zero, zero - left):
        return

    def world(angle, delta=0):
        return (
            center
            + np.stack([np.sin(angle), -np.cos(angle)], -1)
            @ basis
            * np.asarray(radius + delta)[..., None]
        )

    return radius, polar, world, (left, zero, right), center


def unwrap(image, g, d):
    system = circle(g)
    if not system:
        return
    radius, polar, world, ends, center = system
    left, zero, right = ends
    tip = d["tip"]
    hand = d["tip"] - d["origin"]
    reach = float(np.linalg.norm(hand))
    if not np.isfinite(reach) or reach < 1.0:
        return
    v = hand / reach
    distance = center - tip
    forward = float(distance @ v)
    z = radius**2 + forward**2 - distance @ distance
    if z <= 0:
        return
    touch = tip + v * (forward + np.sqrt(z))
    if np.linalg.norm(touch - tip) > 0.118 * g["w"]:
        return
    target = polar(touch)
    if not left < target < right:
        return
    pos = np.arange(560)
    degrees = left + (pos - 40) / 480.0 * (right - left)
    dy = np.arange(153)
    xy = world(degrees[None, :], (0.5 - dy[:, None] / 152.0) * 0.392 * g["w"])
    strip = cv2.remap(image, np.float32(xy), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    grid = (zero - left) * 480 / (right - left) + 40
    tip = (target - left) * 480 / (right - left) + 40
    return strip, grid, tip, xy


def traces(strip, light):
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    a = np.float32(gray if light else 255 - gray)
    # Oriented ridges under the number band. Search more than one strip
    # because the needle may cover the middle tick near the hub.
    for top, bottom in ((57, 88), (62, 86), (52, 80), (68, 91), (67, 89), (71, 94), (65, 90), (46, 74)):
        z = a[top:bottom]
        detrended = z - cv2.blur(z, (23, 1))
        trace = np.mean(detrended, 0)
        peaks = np.where((trace >= np.roll(trace, 1)) & (trace > np.roll(trace, -1)) & (trace > 9))[0]
        sig = [
            i
            for i in peaks
            if 24 < i < 538
            and trace[i] > np.percentile(trace[32:528], 92) * 0.33
            and np.median(detrended[:, i]) > 6
            and min(np.sum(detrended[:, i] > 6), bottom - top) > (bottom - top) * 0.64
        ]
        if len(sig) < 9:
            continue
        # Locate a flat-topped stroke at its centre, not its right edge.
        mid = []
        for i in sig:
            start = i
            while start > 0 and i - start < 10 and trace[start - 1] == trace[i]:
                start -= 1
            mid.append(0.5 * (start + i))
        peaks = np.asarray(mid)
        gaps = np.diff(peaks)
        g = np.median(gaps)
        if not 5.8 < g < 54:
            continue
        yield top, bottom, trace, peaks


def uniform(strip, light, center, needle):
    candidates = []
    for lo, hi, trace, peaks in traces(strip, light):
        # If a needle lies just to the side of the zero stroke, the two
        # ridges may be distinct in one strip. Only remove a *single*
        # extra peak coincident with the separately located needle.
        if len(peaks) % 2 == 0:
            step = np.median(np.diff(peaks))
            ix = int(np.argmin(abs(peaks - needle)))
            ix0 = int(np.argmin(abs(peaks - center)))
            if (
                ix == ix0
                or abs(peaks[ix] - needle) > 0.115 * step
                or abs(peaks[ix] - peaks[ix0]) > 0.357 * step
            ):
                continue
            peaks = np.delete(peaks, ix)
        n = (len(peaks) - 1) // 2
        if len(peaks) != n * 2 + 1 or n < 4 or n > 34:
            continue
        step = np.median(np.diff(peaks))
        if not 0.75 <= (step * n) / 240.0 <= 1.25:
            continue
        if max(abs(peaks[0] - 40), abs(520 - peaks[-1])) > 0.51 * step:
            continue
        gaps = np.diff(peaks)
        if min(gaps) < 0.69 * step or max(gaps) > 1.38 * step or np.ptp(gaps) > 0.42 * step:
            continue
        if abs(peaks[n] - center) > 0.5 * step:
            continue
        j = int(np.searchsorted(peaks, needle))
        if not 1 <= j < len(peaks):
            continue
        a, b = peaks[j - 1 : j + 1]
        f = ((j - 1 - n) + (needle - a) / (b - a)) / n
        candidates.append((n, j, a, b, float(f), peaks))
    if len(candidates) < 2 or len({t[0] for t in candidates}) > 1:
        return
    if np.ptp([q[4] for q in candidates]) > 0.021:
        return
    distinct = np.asarray([q[-1] for q in candidates])
    if np.max(np.ptp(distinct, 0)) > 0.17 * np.median(np.diff(distinct, axis=1)):
        return
    n = candidates[0][0]
    peaks = np.median(distinct, 0)
    j = int(np.searchsorted(peaks, needle))
    if not 1 <= j < len(peaks):
        return
    return dict(
        n=n, f=float(np.median([t[4] for t in candidates])), peaks=peaks, pair=j, lanes=len(candidates)
    )


def readings(image, g, d):
    bundle = unwrap(image, g, d)
    if not bundle:
        return
    strip, center, needle, xy = bundle
    found = uniform(strip, g["qual"][5] > 0.5, center, needle)
    if not found:
        return
    n = found["n"]
    j = found["pair"]
    ticks = xy[76, np.rint(found["peaks"]).astype(int)]
    return dict(
        side=n,
        travel=found["f"],
        lanes=found["lanes"],
        grid=ticks,
        index=j,
        left=ticks[j - 1],
        right=ticks[j],
        position=needle,
    )
