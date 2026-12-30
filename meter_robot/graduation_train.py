"""Measure a complete, possibly non-uniform run of ticks in a single printed interval."""

import cv2
import numpy as np
from scipy.signal import find_peaks

from .measurement_units import inspection_result, live_reading


def eligible(p):
    if (
        p.get("read_path") != "measured_minor_graduations"
        or not live_reading(p)
        or p.get("kind") != "pointer"
        or p.get("geometry_method") != "hub"
        or p.get("multiplier", 1) != 1
        or p.get("selected_channel") is not None
        or any(
            p.get(k)
            for k in (
                "active_range",
                "terminal_range",
                "display_state",
                "unit_conflict",
                "channels",
                "active_terminal",
                "multiplier_evidence",
                "ambiguous_scale",
                "target_face",
                "acceptance_passed",
                "alarm",
                "configured_range",
                "selected_scale",
            )
        )
    ):
        return False
    g = p.get("graduation_evidence") or {}
    s = g.get("subdivisions") or {}
    return (
        isinstance(s, dict)
        and not s.get("method")
        and not s.get("padded")
        and 2 <= s.get("n", 0) <= 6
        and s.get("support", 9) <= 3
        and len(g.get("anchors", [])) >= 3
        and np.shape(s.get("limits")) == (2,)
        and g.get("agreement", 0) >= 3
        and g.get("shaft_support", 0) > 0.55
        and (g.get("shaft_ink") or {}).get("dark", 0) > 0.40
        and p.get("printed_value") == p.get("value")
        and s.get("result") == p.get("value")
    )


def polar(image, p):
    g = p["graduation_evidence"]
    s = g["subdivisions"]
    marks = g["anchors"]
    limits = s["limits"]
    j = next(
        (
            j
            for j in range(len(marks) - 1)
            if [a.get("value") for a in marks[j : j + 2]] == list(limits)
        ),
        None,
    )
    if j is None or limits[0] == limits[1]:
        return
    anchors = marks[j : j + 2]
    if min(a.get("ocr_votes", 0) for a in anchors) < 2:
        return
    points = [p.get("pivot_xy_normalized"), p.get("tip_xy_normalized")] + [
        a.get("tick") for a in anchors
    ]
    if any(np.shape(a) != (2,) for a in points) or not np.isfinite(points).all():
        return
    hub, tip, l, r = np.asarray(points) * image.shape[1::-1]
    vec = np.array([l, tip, r]) - hub
    radius = np.linalg.norm(vec, axis=1)
    mean = (radius[0] + radius[-1]) / 2
    if (
        mean < 65
        or abs(radius[0] - radius[-1]) > 0.15 * mean
        or not 0.70 * mean <= radius[1] <= 1.24 * mean
    ):
        return
    angles = np.unwrap(np.arctan2(vec[:, 1], vec[:, 0]))
    sweep = angles[2] - angles[0]
    if not 0.25 < abs(sweep) < 1.85 or mean * abs(sweep) < 64:
        return
    pointer = (angles[1] - angles[0]) / sweep
    if not 0.035 < pointer < 0.965:
        return
    n = min(1680, round(mean * abs(sweep) * 4))
    t = np.arange(-round(0.09 * n), round(1.09 * n) + 1) / n
    phase = angles[0] + sweep * t
    dirs = np.column_stack((np.cos(phase), np.sin(phase)))
    depth = np.arange(76, 111) * 0.01
    grid = hub + mean * depth[:, None, None] * dirs
    if np.any(grid < 0) or np.any(grid > np.asarray(image.shape[1::-1]) - 1):
        return
    strip = cv2.remap(image, grid.astype("f"), None, cv2.INTER_LINEAR)
    return hub, angles[0], sweep, mean, t, depth, strip, pointer


def aligned_runs(runs):
    """Two non-overlapping radial bands must contain all marks, in order."""
    groups = []
    for rid, marks in runs:
        if len(marks) < 2:
            continue
        agrees = [
            v
            for i, v in runs
            if len(v) == len(marks)
            and np.max(abs(v - marks)) < 0.16 * np.median(np.diff(marks))
            and i != rid
        ]
        if agrees:
            groups.append((len(agrees) + 1, np.median([marks] + agrees, axis=0)))
    if not groups:
        return
    groups.sort(key=lambda g: -g[0])
    top = groups[0]
    if any(
        o[0] == top[0]
        and (len(o[1]) != len(top[1]) or np.max(abs(o[1] - top[1])) > 0.12 * np.median(np.diff(top[1])))
        for o in groups[1:]
    ):
        return
    return top


def full_ticks(gray, t, depth, tip, n):
    stride = t[1] - t[0]
    runs = []
    for i, mid in enumerate((0.95, 0.98, 1.01, 1.04)):
        signal = -gray[np.abs(depth - mid) < 0.014].mean(0)
        idx, _ = find_peaks(
            signal, distance=max(4, int(0.019 / stride)), prominence=max(18.0, np.ptp(signal) * 0.12)
        )
        peaks = t[idx]
        a = peaks[np.abs(peaks) < 0.032]
        b = peaks[np.abs(peaks - 1) < 0.032]
        if len(a) != 1 or len(b) != 1:
            continue
        marks = peaks[(peaks >= a[0]) & (peaks <= b[0])]
        if not max(8, n + 3) <= len(marks) <= 21:
            continue
        gaps = np.diff(marks)
        if (
            gaps.min() < 0.028
            or gaps.max() > 2.6 * gaps.min()
            or np.max(abs(np.diff(np.log(gaps)))) > 0.31
        ):
            continue
        # Require several marks on both sides of the interval that show
        # the same progressive compression. A broken line is not a new division.
        trend = np.corrcoef(np.arange(len(gaps)), gaps)[0, 1] if np.ptp(gaps) > 1.0e-5 else 0
        if abs(trend) < 0.84 or gaps.max() < 1.30 * gaps.min():
            continue
        runs.append((i, marks))
    result = aligned_runs(runs)
    if not result:
        return
    support, marks = result
    step = np.median(np.diff(marks))
    # Follow the physical tip before it touches the print. A broad, asymmetric
    # shaft may not pass through the same pixel as its narrow point.
    positions = []
    for mid in (0.82, 0.85, 0.88, 0.91, 0.94):
        ar = -gray[np.abs(depth - mid) < 0.014].mean(0)
        idx, props = find_peaks(ar, prominence=44, width=2)
        near = idx[abs(t[idx] - tip) < min(0.070, 0.72 * step)]
        if len(near) == 1:
            positions.append(t[near[0]])
    if len(positions) < 3 or np.ptp(positions) > 0.33 * step:
        return
    return marks, float(np.median(positions[-3:])), support, "nonuniform_ticks"


def painted_gaps(strip, gray, t, depth, tip):
    """Distinguish unprinted gaps between coloured sectors from fine black marks."""
    sat = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)[:, :, 1].astype("f")
    step = t[1] - t[0]
    runs = []
    strokes = []
    for i, mid in enumerate((0.94, 0.98, 1.02, 1.06)):
        y = abs(depth - mid) < 0.016
        s = sat[y].mean(0)
        v = gray[y].mean(0)
        if np.mean(s > 100) < 0.55:
            continue
        idx, props = find_peaks(
            -s, prominence=65, width=(0.032 / step, 0.125 / step), distance=0.085 / step
        )
        # White spaces transmit light. A dark needle also lowers saturation.
        keep = (v[idx] > 148) & (s[idx] < 76) & (abs(t[idx] - tip) > 0.07)
        peaks = t[idx[keep]]
        if (
            len(peaks) != 3
            or np.max(abs(peaks - [0, 0.5, 1])) > 0.042
            or np.ptp(props["widths"][keep]) * step > 0.035
        ):
            continue
        # Do not override a scale with ordinary short strokes on top of colour.
        dark, _ = find_peaks(-v, prominence=28, width=(2, 0.024 / step))
        strokes.append([t[j] for j in dark if 0.04 < t[j] < 0.96 and abs(t[j] - tip) > 0.09])
        runs.append((i, peaks))
    if any(
        abs(x - y) < 0.016
        for i, line in enumerate(strokes)
        for other in strokes[:i]
        for x in line
        for y in other
    ):
        return
    result = aligned_runs(runs)
    if not result or result[0] < 3:
        return
    support, marks = result
    return marks, tip, support, "painted_intervals"


def review(image, p):
    if not eligible(p):
        return p
    geometry = polar(image, p)
    if geometry is None:
        return p
    hub, angle, sweep, radius, t, depth, strip, tip = geometry
    g = p["graduation_evidence"]
    old = g["subdivisions"]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype("f")
    hit = full_ticks(gray, t, depth, tip, old["n"])
    if hit is None and old["n"] > 2:
        hit = painted_gaps(strip, gray, t, depth, tip)
    if hit is None:
        return p
    marks, pos, support, method = hit
    if not marks[0] < pos < marks[-1]:
        return p
    limits = old["limits"]
    levels = np.linspace(*limits, len(marks))
    v = float(np.interp(pos, marks, levels))
    if abs(v - p["value"]) > 0.22 * abs(limits[1] - limits[0]):
        return p
    j = int(np.searchsorted(marks, pos) - 1)
    phi = angle + sweep * np.r_[pos, marks[j : j + 2]]
    xy = (hub + radius * np.column_stack((np.cos(phi), np.sin(phi)))) / image.shape[1::-1]
    sub = dict(
        method=method,
        support=support,
        limits=limits,
        n=len(marks) - 1,
        result=v,
        step=float(levels[1] - levels[0]),
        index=[j, j + 1],
        positions=marks.tolist(),
        needle_fraction=pos,
        adjacent_values=levels[j : j + 2].tolist(),
        adjacent_xy=xy[1:].tolist(),
    )
    ev = dict(g, subdivisions=sub, previous_subdivisions=old)
    return inspection_result(
        dict(
            p,
            value=v,
            printed_value=v,
            graduation_evidence=ev,
            tip_xy_normalized=xy[0].tolist(),
            angular_fraction=float(pos),
            read_path=method,
        )
    )
