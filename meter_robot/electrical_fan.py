"""Locate a fan of physical graduations and associate its printed scale with the needle."""

import cv2
import numpy as np
from meter_robot.electrical_sequence import panel_proposals
from meter_robot.local_bracket import _regions
from meter_robot.sector_print import (
    gradients,
    graduation_ring,
    needle_lines,
    radial_needle,
)


def regions(image, prior):
    h, w = image.shape[:2]
    loc = dict(prior.get("localization") or {})
    if prior.get("bbox") is not None:
        loc.setdefault("scale_window", prior["bbox"])
    candidates = list(_regions(image.shape, loc)) + list(panel_proposals(image))
    factor = 640 / max(w, h)
    thumb = cv2.resize(image, None, fx=factor, fy=factor)
    gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
    edge = cv2.morphologyEx(
        cv2.Canny(gray, 40, 110), cv2.MORPH_CLOSE, np.ones((3, 3), "uint8")
    )
    extra = []
    for contour in cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, a, b = cv2.boundingRect(contour)
        area = abs(cv2.contourArea(contour))
        if (
            min(a, b) < 20
            or not 0.44 < a / b < 3
            or not 0.003 * gray.size < area < 0.90 * gray.size
            or area < 0.42 * a * b
        ):
            continue
        pad = 0.08 * max(a, b)
        box = np.clip(
            np.rint(np.array([x - pad, y - pad, x + a + pad, y + b + pad]) / factor),
            0,
            [w, h, w, h],
        ).astype(int)
        extra.append((area, box))
    for _, box in sorted(extra, key=lambda t: -t[0]):
        if len(candidates) >= 10:
            break
        if not any(
            np.max(abs((box - other) / np.array([w, h, w, h]))) < 0.045
            for other in candidates
        ):
            candidates.append(box)
    return candidates


def shaft_contrast(crop, features, ring, gray_mode=False):
    """Measure a continuous faint or red shaft against both parallel flanks."""
    gray = features[0]
    sz = np.array(gray.shape[::-1])
    c, R, pts, lens = ring
    tile = cv2.resize(crop, tuple(sz)).astype("f")
    b, g, r = cv2.split(tile)
    red = -gray.astype(np.float32) if gray_mode else r - 0.6 * g - 0.4 * b
    d = pts - c
    aa = np.arctan2(d[:, 0], -d[:, 1])
    lo, hi = np.quantile(aa, [0.02, 0.98]) + [-0.15, 0.15]
    ang = np.arange(lo, hi, 0.004)
    ray = np.column_stack([np.sin(ang), -np.cos(ang)])
    side = np.column_stack([-ray[:, 1], ray[:, 0]])
    loc = c + ray[:, None] * R * np.linspace(0.38, 1.0, 44)[None, :, None]

    def sample(sh):
        xy = (loc + side[:, None] * sh).astype("f")
        return cv2.remap(red, xy[:, :, 0], xy[:, :, 1], cv2.INTER_LINEAR)

    core = sample(0)
    inc = core - np.maximum(sample(max(3, R * 0.022)), sample(-max(3, R * 0.022)))
    parts = np.array([np.mean(v, axis=1) for v in np.array_split(inc, 4, axis=1)])
    score = np.maximum(0, np.percentile(parts, 25, axis=0)) + 0.30 * np.mean(
        parts, axis=0
    )
    k = score.argmax()
    if score[k] < (3.8 if gray_mode else 2.8) or score[k] < 1.65 * max(
        1, np.max(score[abs(ang - ang[k]) > 0.08], initial=0)
    ):
        return None
    tip = c + R * ray[k]
    return float(score[k]), tip, c


def make_fans(image, prior):
    output = []
    h, w = image.shape[:2]
    for box in regions(image, prior):
        x, y, r, b = box
        crop = image[y:b, x:r]
        features = gradients(crop)
        if features is None:
            continue
        ring = graduation_ring(features, [], 0)
        if ring is None:
            continue
        center, radius, points, lengths = ring
        v = points - center
        angles = np.arctan2(v[:, 0], -v[:, 1])
        order = np.argsort(angles)
        ai = angles[order]
        # Concentrate on the fan above the pivot. Discard the lower housing.
        ii = abs(ai) < 2.65
        if ii.sum() < 9:
            continue
        ai = ai[ii]
        ix = order[ii]
        ps = points[ix]
        ls = lengths[ix]
        if np.ptp(ai) < 0.49:
            continue
        gray = features[0]
        size = np.array(gray.shape[::-1])
        rays = needle_lines(*[features[k] for k in (0, 1, 3, 2, 4)], center, radius)
        radial = radial_needle(gray, center, radius, np.arctan2(v[:, 1], v[:, 0]))
        if radial is not None:
            rays = rays + [radial]
        rays = [
            t
            for t in rays
            if ai.min() - 0.1
            < np.arctan2(t[2][0] - center[0], center[1] - t[2][1])
            < ai.max() + 0.1
        ]
        optical_method = "dark_shaft"
        if not rays:
            shaft = shaft_contrast(crop, features, ring)
            optical_method = "red_shaft"
            if shaft is None:
                shaft = shaft_contrast(crop, features, ring, gray_mode=True)
                optical_method = "low_contrast_shaft"
            if shaft is None:
                continue
            strength, tip, base = shaft
            rays = [(strength, None, tip, base)]
        quality = (
            len(np.unique(np.rint(ai / 0.06)))
            * min(np.ptp(ai), 1.7)
            * min(1.0, radius / 90)
        )
        fan = dict(
            optical_method=optical_method,
            box=list(map(int, box)),
            size=size.tolist(),
            center=center.tolist(),
            radius=radius,
            ticks=ps.tolist(),
            lengths=ls.tolist(),
            rays=[[v[0], v[2].tolist(), v[3].tolist()] for v in rays[:5]],
            quality=quality,
        )
        output.append(fan)
    output.sort(key=lambda f: -f["quality"])
    kept = []
    for f in output:
        x, y, r, b = f["box"]
        factor = (r - x) / f["size"][0]
        geom = np.r_[
            np.array([x, y]) + np.array(f["center"]) * factor, f["radius"] * factor
        ]
        if any(np.linalg.norm(geom - g) < 0.065 * max(geom[2], g[2]) for _, g in kept):
            continue
        kept.append((f, geom))
    return [f for f, _ in kept[:4]]


from scipy.signal import find_peaks
import re


def physical_ticks(gray, f):
    c = np.array(f["center"])
    R = f["radius"]
    pts = np.array(f["ticks"]) - c
    a = np.arctan2(pts[:, 0], -pts[:, 1])
    order = a.argsort()
    angles = a[order]
    r = np.linalg.norm(pts[order], axis=1)
    lo, hi = angles[[0, -1]] + [-0.18, 0.18]
    grid = np.arange(lo, hi, 0.0025)
    # Follow an obliquely photographed arc using the radii of the local tick edges.
    rg = np.interp(grid, angles, r)
    rg = cv2.GaussianBlur(rg[None, :], (0, 1), 12)[0]
    u = np.stack([np.sin(grid), -np.cos(grid)], axis=1)
    offsets = np.linspace(-0.135, 0.135, 49)
    xy = (c + u[:, None] * (rg[:, None] + R * offsets)[..., None]).astype("f")
    strip = cv2.remap(
        gray, xy[:, :, 0], xy[:, :, 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    ).astype("f")
    # Contrast with the two flanks filters long shadows and the curved frame.
    shift = max(3, round(0.014 / 0.0025))
    diff = np.minimum(np.roll(strip, shift, 0), np.roll(strip, -shift, 0)) - strip
    score = np.max([np.mean(diff[:, j : j + 9], axis=1) for j in (15, 19, 23)], axis=0)
    peaks, info = find_peaks(
        score, distance=6, prominence=max(5, np.percentile(score, 95) * 0.13)
    )
    length = (diff[peaks] > max(4, np.percentile(score, 94) * 0.12)).sum(1)
    return grid[peaks], length, score[peaks]


def scale_tokens(f, tokens):
    c = np.array(f["center"])
    size = np.array(f["size"])
    R = f["radius"]
    raw = []
    for s, cf, poly in tokens:
        s = s.strip(" '~_=\"")
        if cf < 0.38 or not re.fullmatch(r"-?(?:0|[1-9]\d{0,3})(?:[.,]\d{1,2})?", s):
            continue
        pos = np.mean(poly, axis=0) * size - c
        a = float(np.arctan2(pos[0], -pos[1]))
        r = np.linalg.norm(pos) / R
        if not 0.60 < r < 1.54:
            continue
        val = float(s.replace(",", "."))
        raw.append((val, a, r, cf))
    group = []
    for v, a, r, cf in sorted(raw, key=lambda v: -v[-1]):
        if not any(v == x[0] and abs(a - x[1]) < 0.055 for x in group):
            group.append((v, a, r, cf))
    return sorted(group, key=lambda x: x[1])


import itertools
import math


def variants(actual, known):
    a, b = str(int(actual)), str(int(known))
    if actual != int(actual) or known != int(known) or len(b) < 2:
        return False
    return (
        len(a) + 1 == len(b) and any(b[:i] + b[i + 1 :] == a for i in range(len(b)))
    ) or (len(a) == len(b) and sum(c != d for c, d in zip(a, b)) == 1)


def tidy(v):
    return (
        1
        if abs(v) < 1e-8
        else int(abs(v) / 10 ** math.floor(math.log10(abs(v))) * 10 + 1e-5)
        in (10, 15, 20, 25, 30, 40, 50, 60, 75, 80)
    )


def fit_numbered_ticks(im, f, tokens):
    x, y, r, b = f["box"]
    g = cv2.cvtColor(cv2.resize(im[y:b, x:r], tuple(f["size"])), cv2.COLOR_BGR2GRAY)
    angles, L, S = physical_ticks(g, f)
    if len(angles) < 7:
        return []
    c = np.array(f["center"])
    ray = max(f["rays"], key=lambda t: t[0])
    dv = np.array(ray[1]) - c
    theta = np.arctan2(dv[0], -dv[1])
    if not angles[0] - 0.1 < theta < angles[-1] + 0.1:
        return []
    obs = scale_tokens(f, tokens)
    candidates = []
    for p, q in itertools.combinations(obs, 2):
        v0, a0, r0, cf0 = p
        v1, a1, r1, cf1 = q
        gap = a1 - a0
        diff = v1 - v0
        if gap < 0.20 or diff <= 0 or not tidy(diff) or v0 < 0 or abs(r1 - r0) > 0.33:
            continue
        for denom in (1, 2, 3, 4, 5):
            step = diff / denom
            pitch = gap / denom
            if (
                not tidy(step)
                or pitch < 0.14
                or pitch > 1.45
                or (abs(v0 / step - round(v0 / step)) > 0.03)
            ):
                continue
            assigned = {}
            for j in range(
                -min(9, round(v0 / step)),
                min(12, math.ceil((angles[-1] - a0) / pitch) + 3),
            ):
                v = v0 + j * step
                guess = a0 + j * pitch
                opts = []
                for w, aa, rr, cf in obs:
                    residual = abs(aa - guess) / pitch
                    if residual > 0.48 or abs(rr - (r0 + r1) * 0.5) > 0.37:
                        continue
                    exact = abs(w - v) < 1e-7
                    if not exact and (v <= 0 or not variants(w, v)):
                        continue
                    # One-character repairs are only supported by the surrounding exact legends.
                    rating = (
                        (1 if exact else 0.27)
                        * (0.70 + 0.30 * cf)
                        * (1 - 0.48 * residual)
                    )
                    opts.append((rating, exact, aa, rr, cf, w))
                if opts:
                    assigned[j] = max(opts)
            exact = [v for v in assigned.values() if v[1]]
            if len(exact) < 2:
                continue
            if (
                len(exact) == 2
                and p[0] == 0
                and max(p[0], q[0]) < 3
                and len(assigned) == 2
            ):
                continue
            pairs = sorted(assigned.items())
            if any(t[1][2] - s[1][2] < 0.095 for s, t in zip(pairs, pairs[1:])):
                continue
            # Snap a numeral to a longer dark mark at its base; neighboring thin graduations
            # alone are insufficient reason to shift a numeral by an entire division.
            calib = []
            for j, item in pairs:
                aa = item[2]
                near = np.where(abs(angles - aa) < min(0.125, 0.30 * pitch))[0]
                if len(near):
                    k = max(
                        near,
                        key=lambda k: 0.06 * min(L[k], 32)
                        - 12 * abs(angles[k] - aa)
                        + 0.001 * min(S[k], 80),
                    )
                    aligned = angles[k]
                else:
                    aligned = aa
                calib.append((v0 + j * step, aligned, item[1], item[5]))
            arc = np.array([a for _, a, _, _ in calib])
            vals = np.array([v for v, *_ in calib])
            if np.any(np.diff(arc) < 0.07):
                continue
            seg = np.clip(np.searchsorted(arc, theta) - 1, 0, len(arc) - 2)
            u = (theta - arc[seg]) / (arc[seg + 1] - arc[seg])
            if not -1.25 <= u <= 2.25:
                continue
            value = vals[seg] + u * (vals[seg + 1] - vals[seg])
            if value < -0.03 * step:
                continue
            # Penalize isolated single digits alongside better-read multi-digit scales.
            weight = sum(
                item[0] * (1 + 0.24 * min(3, len(str(int(abs(v0 + j * step)))) - 1))
                for j, item in pairs
            )
            weight -= 0.22 * max(0, -u, u - 1) + 0.14 * np.count_nonzero(
                np.diff([j for j, _ in pairs]) > 1
            )
            if max(vals) <= 2 and len(exact) < 3:
                weight -= 0.65
            candidates.append(
                (
                    weight,
                    dict(
                        value=float(max(0, value)),
                        anchors=vals.tolist(),
                        matches=[
                            [v, round(a, 3), bool(e), float(raw)]
                            for v, a, e, raw in calib
                        ],
                        quality=float(weight),
                        exact=len(exact),
                        ray=float(ray[0]),
                        base=ray[2],
                        tip=ray[1],
                        amount=float(u),
                        step=float(step),
                    ),
                )
            )
    return candidates
