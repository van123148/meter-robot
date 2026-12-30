"""Locate physical tick strokes in an unwrapped scale band. No zero or full-scale defaults."""

import math

import cv2
import numpy as np


def remap(z, xy):
    x = xy[..., 0].astype("f")
    y = xy[..., 1].astype("f")
    return cv2.remap(z, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def smooth(x, sigma):
    return cv2.GaussianBlur(x[None], (0, 1), sigmaX=sigma)[0]


def profile(view, image, arc, ctr, coord, sweep, anchors, dbg=None):
    # Sample angular density is adaptive but capped for bounded memory.
    radius = float(np.median([np.linalg.norm(a["tick"] - ctr) for a in anchors]))
    length = max(60.0, radius * math.radians(sweep))
    n = int(np.clip(round(length * 2.75), 256, 2032))
    s = np.linspace(-0.047, 1.047, n)
    ds = s[1] - s[0]
    rays = coord.rays(s)
    r = np.arange(max(4.0, radius * 0.45), min(845.0, radius * 1.55), 1.75)
    if len(r) < 8:
        return
    xy = ctr + r[:, None, None] * rays
    m = remap(arc, xy)
    # Keep the radial branch near a physical graduation, even for non-circular projections.
    centers = np.array([q["at"] for q in anchors])
    radii = np.array([np.linalg.norm(a["tick"] - ctr) for a in anchors])
    expected = np.interp(s, centers, radii)
    weights = m**1.7 * np.exp(-0.5 * ((r[:, None] - expected) / 14) ** 2)
    mu = (weights * r[:, None]).sum(0)
    den = weights.sum(0)
    origin = smooth((mu + expected * 0.095) / (den + 0.095), max(1.0, n / 240.0))
    # Resample the original frame directly. It is never resized globally or converted to a binary image.
    off = np.arange(-13.0, 13.1, 0.82)
    pos = ctr + (origin[None, :, None] + off[:, None, None]) * rays
    if image is None:
        image = view["patch"]
    else:
        inv = view["inv"]
        pos = pos @ inv[:, :2].T + inv[:, 2]
    table = remap(image, pos).astype(np.float32)
    depth = np.maximum(0.0, 1.0 - abs(off) / 17.0)
    # BGR contrast keeps black ticks on red paint and coloured strokes on black legible.
    # Require both sides of a narrow line, instead of scoring broad colour transitions.
    # Use one stroke polarity for the same printed ring. Counting both peaks
    # would treat each gap as a second physical graduation.
    base = view["patch"]
    polarity = []
    for m1 in anchors:
        i, j = np.rint(m1["xy"]).astype(int)
        cut = base[max(0, j - 9) : j + 10, max(0, i - 7) : i + 8]
        if cut.size:
            lo, med, hi = np.percentile(cut.mean(2), (7, 50, 93))
            if hi - lo > 22:
                polarity.append((lo + hi - 2.0 * med) / (hi - lo))
    bright = np.median(polarity) > 0 if polarity else np.median(table) < 115
    if dbg is not None:
        dbg.update(bright=bool(bright))
    features = []
    for delta in (1.65, 3.6):
        d = max(1, round(delta / (length * ds)))
        sides = [table - np.roll(table, j, axis=1) for j in (-d, d)]
        sign = 1.0 if bright else -1.0
        line = np.maximum(0.0, np.minimum(sides[0] * sign, sides[1] * sign))
        level = np.max(line, 2)
        level = np.minimum(level, 126.0)
        radial = cv2.blur(level, (1, 7))
        strong = np.max(radial * depth[:, None], 0)
        features.append(0.53 * strong + 0.47 * np.average(level, axis=0, weights=depth))
    signal = np.maximum(features[0], features[1] * 0.92)
    signal = smooth(signal, max(1.0, 0.43 / (length * ds)))
    signal *= np.clip(den / 1.6, 0.0, 1.0)
    signal[:6] = signal[-6:] = 0.0
    base = float(np.percentile(signal, 35))
    high = float(np.percentile(signal, 94))
    if dbg is not None:
        dbg.update(strip=table, axis=s, signal=signal, r=origin)
    if high < 6.0 or high < base * 1.43:
        return
    peak = np.where(
        (signal >= np.roll(signal, -1))
        & (signal > np.roll(signal, 1))
        & (signal > base + 0.16 * (high - base))
    )[0]
    scores = []
    delta = max(2, round(3.0 / (length * ds)))
    for i in peak:
        lo = max(0, i - delta)
        hi = min(n, i + delta)
        prominence = signal[i] - max(signal[lo:i].min(), signal[i + 1 : hi].min())
        if prominence < max(1.1, 0.105 * (high - base)):
            continue
        weight = float(np.clip((0.46 * prominence + 0.54 * (signal[i] - base)) / (high - base), 0.0, 1.3))
        scores.append((s[i], weight))
    keep = []
    for x, weight in sorted(scores, key=lambda q: -q[1]):
        if all(abs(x - t) * length > 1.65 for t, _ in keep):
            keep.append((x, weight))
    if len(keep) < 4:
        return
    locations = np.array(sorted(keep))
    return locations[:, 0], locations[:, 1], length


def pair_strokes(observed, weights, length, left, right):
    span = right - left
    start = np.searchsorted(observed, left - 0.045)
    stop = np.searchsorted(observed, right + 0.045)
    x = observed[start:stop]
    w = weights[start:stop]
    if len(x) < 4:
        return []
    cand = []
    mmax = min(28, round(span * length / 2.43), len(x) + 2)
    for n in range(3, mmax + 1):
        pitch = span / n
        # Align only a modest phase and pitch drift around the printed marks. Avoid matching every other stroke.
        grid = np.linspace(left, right, n + 1)
        phase = np.linspace(-0.56, 0.56, 7)[:, None, None] * pitch
        ideals = grid[None, :, None] + phase
        err = (x[None, None, :] - ideals) / pitch
        hits = np.exp(-0.5 * (err / 0.208) ** 2) * np.minimum(w, 1.0)
        best = hits.max(-1)
        idx = hits.argmax(-1)
        precision = hits.max(1).sum(1) / max(
            1.0, np.minimum(w[(x > left - 0.42 * pitch) & (x < right + 0.42 * pitch)], 1.0).sum()
        )
        score = best.mean(1) * 0.7 + np.minimum(precision, 1.0) * 0.29 - 0.12 * abs(phase[:, 0, 0]) / pitch
        j = int(score.argmax())
        v = idx[j]
        found = best[j] > 0.15
        if found.sum() < max(3, math.ceil((n + 1) * 0.62)):
            continue
        if not found[0] or not found[-1]:
            continue
        ref = np.flatnonzero(found)
        t = x[v[found]]
        stren = w[v[found]]
        if np.any(np.diff(t) <= 0):
            continue
        # Fit the true phase from a corroborated sequence. Retain measured local nonuniformity.
        design = np.c_[ref, np.ones(len(ref))]
        if len(ref) > 5:
            design = np.c_[design, (ref - n * 0.5) ** 2 / n]
        coeff = np.linalg.lstsq(design * stren[:, None], t * stren, rcond=None)[0]
        residual = t - design @ coeff
        e = abs(residual) / pitch
        if np.median(e) > 0.17 or np.max(e) > 0.35:
            continue
        certainty = score[j] - 0.21 * np.mean(e) - 0.035 * (n < 4)
        cand.append(dict(n=n, x=t, idx=ref, support=float(certainty), step=float(pitch), strength=stren))
    return sorted(cand, key=lambda a: -a["support"])


def propose(profile, anchors, target, trace=None):
    if not profile:
        return
    x, w, length = profile
    lo = []
    intervals = []
    for a, b in zip(anchors, anchors[1:]):
        p = a["at"]
        q = b["at"]
        if a is anchors[0] and abs(p) < min(0.045, 0.22 * (q - p)):
            peaks = np.where((np.abs(x) < 0.013) & (w > 0.42))[0]
            if len(peaks):
                p = float(x[peaks[np.argmax(w[peaks] - 0.2 * abs(x[peaks]) / 0.013)]])
        if b is anchors[-1] and abs(1 - q) < min(0.045, 0.22 * (q - p)):
            peaks = np.where((np.abs(x - 1) < 0.013) & (w > 0.42))[0]
            if len(peaks):
                q = float(x[peaks[np.argmax(w[peaks] - 0.2 * abs(1 - x[peaks]) / 0.013)]])
        options = pair_strokes(x, w, length, p, q)
        for z in options:
            z["increment"] = abs(b["value"] - a["value"]) / z["n"]
        if options:
            top = options[0]
            if top["support"] > 0.51:
                lo.append(top["increment"])
        intervals.append((a, b, options))
    if trace is not None:
        trace["fits"] = [[(z["n"], round(z["support"], 2)) for z in seq[:3]] for _, _, seq in intervals]
    if not lo:
        return
    proposals = []
    for interval_idx, (a, b, seq) in enumerate(intervals):
        for cand in seq[:4]:
            n = cand["n"]
            step = cand["step"]
            t = cand["x"]
            inds = cand["idx"]
            if not t[0] - 0.24 * step < target < t[-1] + 0.24 * step:
                continue
            # Denser subdivisions or unequal local spacing are accepted only with strong measurable support.
            support = sum(abs(k / cand["increment"] - 1) < 0.025 for k in lo)
            confirmed = support >= 2
            # A terminal pad or a shortened first division can absorb one apparent gap.
            # Propagate a measured minor spacing from the adjacent labelled end only
            # when two *other* intervals agree, the observed count is off by one and
            # the indicator lies on the interior side. Do not force a zero label.
            adjacent = None
            if not confirmed and interval_idx in (0, len(intervals) - 1) and n >= 5:
                for inc in lo:
                    if abs(abs(b["value"] - a["value"]) / inc - n - 1.0) > 0.02:
                        continue
                    if sum(abs(k / inc - 1.0) < 0.025 for k in lo) < 2:
                        continue
                    if len(t) < n or np.std(np.diff(t) / np.diff(inds)) > 0.18 * step:
                        continue
                    if interval_idx == 0 and target < t[0] + 0.55 * (t[-1] - t[0]):
                        continue
                    if interval_idx > 0 and target > t[0] + 0.45 * (t[-1] - t[0]):
                        continue
                    adjacent = inc
                    break
            rank = cand["support"] + 0.115 * min(2, support) + (0.09 if adjacent is not None else 0.0)
            if not confirmed and (cand["support"] < 0.65 or seq[0]["n"] != n):
                continue
            if confirmed and cand["support"] < 0.60:
                continue
            # Contradictory local step sizes can arise from the edges of a filled warning band.
            if np.std(np.diff(t) / np.diff(inds)) > 0.24 * step:
                continue
            j = int(np.clip(np.searchsorted(t, target), 1, len(t) - 1))
            if inds[j] - inds[j - 1] > 2:
                continue
            u = (target - t[j - 1]) / (t[j] - t[j - 1])
            frac = inds[j - 1] + u * (inds[j] - inds[j - 1])
            frac = float(np.clip(frac, 0, n)) / n
            signed = (b["value"] - a["value"]) / n
            value = a["value"] + (b["value"] - a["value"]) * frac
            if adjacent is not None:
                signed = math.copysign(adjacent, signed)
                value = (
                    (b["value"] - signed * n * (1.0 - frac))
                    if interval_idx == 0
                    else (a["value"] + signed * n * frac)
                )
            ce = abs(np.array([t[0] - a["at"], t[-1] - b["at"]]))
            if max(ce) > 0.045 or max(ce) > 0.22 * (b["at"] - a["at"]):
                continue
            if (
                abs(
                    value
                    - (a["value"] + (target - a["at"]) / (b["at"] - a["at"]) * (b["value"] - a["value"]))
                )
                > abs(b["value"] - a["value"]) * 0.19
            ):
                continue
            proposals.append(
                dict(
                    rank=float(rank),
                    result=float(value),
                    support=support,
                    index=[int(inds[j - 1]), int(inds[j])],
                    interval=[float(t[j - 1]), float(t[j])],
                    limits=[a["value"], b["value"]],
                    n=n,
                    step=float(signed),
                    padded=adjacent is not None,
                )
            )
    if not proposals:
        return
    proposals.sort(key=lambda p: -p["rank"])
    z = proposals[0]
    if any(
        abs(r["result"] - z["result"]) > 0.42 * abs(z["step"]) and r["rank"] > z["rank"] * 0.90
        for r in proposals[1:]
    ):
        return
    return z


def separated_labels(observation, labels, proposals, target, arc_center, coord):
    """Split stuck labels only when two independent character groups predict the same tick grid.

    Require the integer increment from further, separately recognised labels, both packed
    OCR alternatives and all corresponding physical major ticks. The first number is read
    from a packed glyph, never assigned from a presumed range or instrument type.
    """
    if observation is None or len(labels) < 5:
        return
    first, second = labels[:2]
    if first["direct"] or second["direct"] or target > second["at"] or first["at"] > 0.10:
        return
    if not any("." in m["word"] for m in (first, second)):
        return
    singles = labels[2:]
    if sum(m["direct"] >= 2 for m in singles) < 3 or not all(m["word"].isdigit() for m in singles):
        return
    increments = np.diff([m["value"] for m in singles])
    step = float(min(increments))
    if step <= 0 or sum(increments == step) < 2 or np.any(increments % step != 0.0):
        return

    def pairs(m):
        for x in proposals:
            if x["i"] != m["i"] or not x["word"].isdigit() or x["score"] < 0.20:
                continue
            word = x["word"]
            for i in range(1, len(word)):
                a = int(word[:i])
                b = int(word[i:])
                if b - a == step and str(a) + str(b) == word:
                    yield (a, b)

    x, w, length = observation
    ticks = x[(w > 0.61) & (x > first["at"] - 0.088) & (x < singles[0]["at"] + 0.056)]
    if len(ticks) < 5 or len(ticks) > 10:
        return
    choices = []
    for a, b in pairs(first):
        for c, d in pairs(second):
            if c <= b or (c - b) % step or d + step != singles[0]["value"]:
                continue
            if (singles[0]["value"] - a) / step != len(ticks) - 1:
                continue
            gaps = np.diff(ticks)
            if min(gaps) * length < 3.0 or max(gaps) > 3.75 * min(gaps):
                continue
            if abs(ticks[-1] - singles[0]["at"]) > 0.32 * gaps[-1]:
                continue
            if abs(ticks[:2].mean() - first["at"]) > 0.4 * gaps[0]:
                continue
            if abs(ticks[-3:-1].mean() - second["at"]) > 0.4 * gaps[-2]:
                continue
            if not ticks[0] <= target <= ticks[-2]:
                continue
            choices.append(a)
    if len(set(choices)) != 1:
        return
    initial = choices[0]
    j = max(0, int(np.searchsorted(ticks, target)) - 1)
    f = float((target - ticks[j]) / (ticks[j + 1] - ticks[j]))
    directions = coord.rays(ticks)
    radii = np.interp(
        ticks, [m["at"] for m in labels], [np.linalg.norm(m["tick"] - arc_center) for m in labels]
    )
    nearby = []
    for k in [j, j + 1]:
        nearby.append(
            dict(
                at=float(ticks[k]), value=initial + k * step, xy_tick=arc_center + radii[k] * directions[k]
            )
        )
    return dict(
        result=initial + (j + f) * step,
        near=nearby,
        alpha=f,
        first=initial,
        step=step,
        major_positions=ticks.tolist(),
        observed_words=[first["word"], second["word"]],
    )
