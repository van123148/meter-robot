"""Re-measure local engraved strokes and the shaft in the original image.

Templates only provide approximate locations of *numbered* marks. No
constant-zero origin or global constant-pitch angle is assumed.
"""

import cv2
import numpy as np
from .sector_ticks import graduated_arc

RES = 1000
PAD = 97
UP = 102


def band(image, marks):
    pos = marks[:, 1:]
    if not 3 <= len(marks) <= 10 or not np.isfinite(marks).all():
        return
    if np.min(np.diff(marks[:, 0])) <= 0:
        return
    chords = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    n = len(marks) - 1
    size = chords.sum()
    if size < 186 or min(chords) < 0.52 * max(chords):
        return
    curve = graduated_arc(pos, RES)
    idx = np.arange(-PAD, RES + PAD + 1)
    z = curve[np.clip(idx, 0, RES) * n]
    z[:PAD] = pos[0] + idx[:PAD, None] * (curve[16] - pos[0]) * (n / 16)
    z[-PAD:] = pos[-1] + (idx[-PAD:, None] - RES) * (pos[-1] - curve[-17]) * (n / 16)
    slope = np.gradient(z, axis=0)
    normal = np.column_stack((-slope[:, 1], slope[:, 0]))
    normal /= np.maximum(0.001, np.linalg.norm(normal, axis=1, keepdims=True))
    u = pos[-1] - pos[0]
    v = pos[len(pos) // 2] - pos[0]
    if u[0] * v[1] - u[1] * v[0] > 0:
        normal = -normal
    depth = np.arange(-UP, 192)
    xy = np.float32(z[None] + (depth[:, None, None] * size / RES) * normal[None])
    strip = cv2.remap(image, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if strip.ndim == 3:
        strip = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    gray = strip.astype("f")
    gray[~np.isfinite(gray)] = 0
    return gray, xy


def dark_ridges(gray, scales=(4, 7, 11)):
    smooth = cv2.GaussianBlur(gray, (9, 1), 1.42)
    signal = np.zeros_like(smooth)
    for gap in scales:
        mid = smooth[:, gap:-gap]
        s = np.minimum(smooth[:, : -2 * gap], smooth[:, 2 * gap :]) - mid
        np.maximum(signal[:, gap:-gap], s, out=signal[:, gap:-gap])
    return signal


def shaft(signal, index):
    """Fit the dark core away from the print itself, allowing a diagonal
    path through the unwrapped strip in an oblique photograph.
    """
    xx = PAD + index * RES
    widths = np.arange(-55, 56, 2)
    slopes = np.arange(-1.46, 1.461, 0.028)
    y = np.arange(49, 154, 3)
    x = xx + widths[None, :, None] + slopes[:, None, None] * y
    pix = signal[y + UP, np.clip(np.rint(x).astype(int), 0, signal.shape[1] - 1)]
    pix = np.minimum(pix, 70.0)
    bands = np.stack([a.mean(2) for a in np.array_split(pix, 5, axis=2)])
    rpt = np.minimum(np.median(bands, axis=0) * 1.65, np.mean(bands, axis=0))
    strength = 0.62 * rpt + 0.38 * np.percentile(bands, 24, axis=0)
    strength *= np.maximum(0.4, 1.0 - 0.005 * abs(widths) - 0.29 * abs(slopes[:, None]))
    i, j = np.unravel_index(np.argmax(strength), strength.shape)
    level = float(strength[i, j])
    if level < 4:
        return
    trace = x[i, j]
    candidate = pix[i, j]
    vote = float((candidate > max(2.0, level * 0.26)).mean())
    other = np.where(abs(x[:, :, 4] - trace[4]) > 18, strength, 0.0)
    alt = float(other.max()) / level
    # Recover centre from both flanks even if the prior traced an edge.
    along = np.arange(43, 161, 2)
    actual = xx + widths[j] + slopes[i] * along
    tracks = np.rint(actual[:, None]).astype(int) + np.arange(-7, 8)
    if tracks.min() <= 1 or tracks.max() >= signal.shape[1] - 1:
        return
    s = signal[along[:, None] + UP, tracks]
    weights = np.maximum(0.0, s - 0.40 * s.max(1, keepdims=True))
    centre = np.sum(weights * tracks, axis=1) / np.maximum(1.0, weights.sum(1))
    good = (s.max(1) > max(2.0, level * 0.26)) & (abs(centre - actual) < 6)
    if good.sum() < 21:
        return
    line = np.polyfit(along[good], centre[good], 1)
    plausible = good & (abs(centre - np.polyval(line, along)) < 3.8)
    if plausible.sum() < 21:
        return
    a, b = np.polyfit(along[plausible], centre[plausible], 1)
    residual = float(np.std(centre[plausible] - along[plausible] * a))
    return dict(
        x=float(b),
        slope=float(a),
        level=round(level, 2),
        ratio=round(alt, 3),
        support=round(vote, 3),
        residual=round(residual, 2),
        samples=int(plausible.sum()),
    )


def map_line(gray, x, angle):
    # A vertical connected stroke in the new image is the observed shaft.
    rows = np.arange(-UP, len(gray) - UP, dtype="f")
    ids = np.arange(-255, 256, dtype="f")
    mx = np.float32(x + ids[None] + angle * rows[:, None])
    yy = rows[:, None] + UP + np.zeros_like(mx)
    return cv2.remap(gray, mx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def shafts(band, index):
    q = shaft(dark_ridges(band), index)
    if q is None or q["level"] < 8:
        v = shaft(dark_ridges(band, (5, 12, 19)), index)
        if v and (q is None or v["level"] * v["support"] > q["level"] * q["support"]):
            q = v
    return q


def grid_map(strip, origin, delta):
    """Find repeating narrow lines independently of the needle detector."""
    from scipy.signal import find_peaks

    ridge = dark_ridges(strip, (5, 9, 12, 17))
    size = len(ridge[0])
    left, right = origin, origin + delta
    x0 = max(2, int(left - 0.23 * delta))
    x1 = min(size - 2, int(right + 0.23 * delta))
    if x1 - x0 < delta * 0.75:
        return []
    scale = np.percentile(strip[UP - 64 : UP + 49, x0:x1], [2, 94])
    contrast = scale[1] - scale[0]
    threshold = max(2.0, min(8.0, 0.055 * contrast))
    rows = np.arange(UP - 64, UP + 52, 4)
    maps = np.stack([ridge[j : j + 9].mean(0) for j in rows], axis=0)
    runs = []
    maxima = cv2.dilate(maps, np.ones((1, 15), "u1"))
    for y, row in zip(rows - UP + 4, maps):
        under = find_peaks(
            row, distance=max(7, int(delta / 22)), height=threshold, prominence=0.49 * threshold
        )[0]
        under = under[(under >= x0) & (under <= x1)]
        if len(under) < 4:
            continue
        a = under[(abs(under - left) < 0.252 * delta)]
        b = under[(abs(under - right) < 0.252 * delta)]
        if not len(a) or not len(b):
            continue
        loc = under
        for u in a:
            for v in b:
                dist = v - u
                if not 0.75 * delta <= dist <= 1.29 * delta:
                    continue
                cell = loc[(loc >= u) & (loc <= v)]
                # One or two pitch intervals can disappear behind the shaft.
                diffs = np.diff(cell)
                if len(diffs) < 3:
                    continue
                pitch = np.median(diffs)
                n = round(dist / pitch)
                if n < 3 or n > 16 or n < len(diffs) - 1 or n > len(diffs) + 3:
                    continue
                pitch = dist / n
                pos = (cell - u) / pitch
                residual = np.abs(pos - pos.round())
                good = residual < 0.255
                if good.sum() < max(4, 0.7 * (n + 1)):
                    continue
                if np.sum(~good) > 1:
                    continue
                vals = pos[good].round().astype(int)
                if len(set(vals)) != len(vals):
                    continue
                dispersion = float(np.mean(residual[good]))
                # End lines should persist on neighboring scan lines. A
                # numeral above the scale cannot provide a run by itself.
                strong = np.count_nonzero(maxima[:, cell[good]] > threshold, axis=0)
                strength = np.log(1 + np.percentile(row[cell[good]], 40) / threshold)
                coverage = (good.sum() - 1) / n
                dt = (abs(u - left) + abs(v - right)) / delta
                line_length = (strong[0] + strong[-1]) / (2 * np.median(strong) + 1.0)
                score = (0.70 + 0.3 * min(3.0, strength)) * coverage**1.45 / (1.0 + dispersion * 2.3)
                score *= (0.7 + 0.52 * min(1.72, line_length)) / (1 + 1.5 * dt)
                score *= min(1.0, min(strong[0], strong[-1]) / 5)
                runs.append(
                    dict(
                        y=int(y),
                        n=n,
                        a=int(u),
                        b=int(v),
                        peaks=cell[good].tolist(),
                        index=vals.tolist(),
                        quality=round(float(score), 4),
                        error=round(dispersion, 3),
                        pitch=round(pitch, 2),
                        threshold=float(threshold),
                    )
                )
    return runs


def count_marks(gray, n):
    """Estimate the minor pitch over multiple major intervals. Half-
    frequency aliases are checked using the count of all foreground peaks.
    """
    from scipy.signal import find_peaks

    size = RES / n
    raw = dark_ridges(gray, (5, 10, 13, 17))
    threshold = max(2.0, min(8.0, 0.055 * np.ptp(np.percentile(gray[UP - 64 : UP + 49], [2, 94]))))
    candidates = []
    for i in range(-64, 57, 4):
        q = i + UP
        s = raw[q - 4 : q + 5].mean(0)
        p = find_peaks(
            s, distance=max(7, int(size / 19)), height=threshold, prominence=0.48 * threshold
        )[0]
        p = p[(p > PAD - 12) & (p < RES + PAD + 12)]
        d = np.diff(p)
        d = d[(d > 0.065 * size) & (d < 0.37 * size)]
        if len(d) < n * 2:
            continue
        med = np.median(d)
        quality = np.sum(abs(d / med - 1) < 0.23)
        if quality >= 0.53 * len(d) and quality >= n * 2:
            candidates.append((quality, size / med, len(d), i))
    if len(candidates) < 2:
        return
    winners = sorted(candidates, reverse=True)[:5]
    m = round(np.median([v[1] for v in winners]))
    count = np.median([v[2] for v in winners])
    # A one-tick loss at either edge is common. A loss over the entire
    # span that is consistent with a rival pitch, however, is ambiguous.
    if (
        m < 3
        or m > 16
        or count < 0.58 * m * n
        or count > 1.32 * m * n
        or np.ptp([v[1] for v in winners[:3]]) > 1.4
    ):
        return
    target = count / n
    return m, int(round(count)), round(float(target), 2)


def stroke_lengths(buf, trial):
    """Inspect longer portions of the primary tick above the neighboring
    shorter marks. To avoid the numeral itself, walk up from the scale.
    """
    from scipy.ndimage import maximum_filter1d

    ridge, cache = buf
    y = trial["y"] + UP
    x = np.array(trial["peaks"], int)
    lim = np.maximum(trial["threshold"] * 0.86, 0.16 * ridge[y - 3 : y + 4].mean(0)[x])
    span = min(8, int(0.32 * trial["pitch"]))
    vertical = np.zeros((2, len(x)))
    if span not in cache:
        cache[span] = maximum_filter1d(ridge, size=span * 2 + 1, axis=1)
    blurred = cache[span]
    for k, sign in enumerate((-1, 1)):
        s = np.arange(0, min(y if sign < 0 else 70, 84), 2)
        heights = blurred[y + sign * s[:, None], x[None]]
        active = np.float32(heights > lim)
        hit = cv2.blur(active, (1, 4), borderType=cv2.BORDER_REPLICATE)
        length = np.cumprod((hit > 0.3), axis=0).sum(0)
        vertical[k] = length * 2
    return vertical


def agreement(strip, origin, delta, ndiv, measured=None):
    possible = grid_map(strip, origin, delta)
    if not possible:
        return
    if measured is not None:
        possible = [r for r in possible if r["n"] == measured]
    elif ndiv:
        desired = ndiv[0]
        possible = [
            r
            for r in possible
            if abs(r["n"] - desired) <= 1
            and (abs(r["n"] - ndiv[2]) < 1.5 or abs(r["n"] - desired) == 0)
        ]
    if not possible:
        return
    options = []
    buf = dark_ridges(strip, (5, 9, 14, 18)), {}
    for q in sorted(possible, key=lambda x: -x["quality"])[:36]:
        if q["quality"] < 0.48 or q["a"] >= 255 or q["b"] <= 255:
            continue
        h = stroke_lengths(buf, q)
        span = h.sum(0)
        centre = float(np.median(span[1:-1]))
        if centre < 10:
            continue
        a, b = [min(2.3, t / centre) for t in span[[0, -1]]]
        # The endpoints must include a visibly extended stroke. This
        # avoids choosing a very regular train shifted by one minor mark.
        if max(a, b) < 1.25 or min(a, b) < 0.50:
            continue
        rank = q["quality"] * (0.15 + 0.55 * min(a, b) + 0.37 * max(a, b))
        if not measured and ndiv:
            rank *= 1 / (1.0 + abs(ndiv[0] - q["n"]) * 0.42)
        index = np.array(q["index"])
        peaks = np.array(q["peaks"])
        val = np.interp(255, peaks, index)
        close = np.searchsorted(peaks, 255)
        if close <= 0 or close >= len(peaks) or index[close] - index[close - 1] > 2:
            continue
        options.append(
            dict(
                q,
                major=[round(float(a), 2), round(float(b), 2)],
                fraction=float(val / q["n"]),
                score=round(float(rank), 4),
            )
        )
    if not options:
        return
    hypotheses = []
    for opt in options:
        pitch = opt["pitch"]
        related = [
            s
            for s in options
            if s["n"] == opt["n"]
            and abs(s["a"] - opt["a"]) < 0.31 * pitch
            and abs(s["b"] - opt["b"]) < 0.31 * pitch
        ]
        if len({s["y"] for s in related}) < 2:
            continue
        score = sum(sorted((s["score"] for s in related), reverse=True)[:4]) / min(
            3, len(related) + 0.5
        )
        best = max(related, key=lambda x: x["score"])
        hypotheses.append((score, best, related))
    if not hypotheses:
        return
    score, hyp, related = max(hypotheses, key=lambda t: t[0])
    rival = max(
        (s for s, z, v in hypotheses if abs(z["fraction"] - hyp["fraction"]) > 0.35 / hyp["n"]),
        default=0.0,
    )
    return dict(
        hyp,
        lines=len(related),
        ambiguity=round(float(rival / score), 4),
        position=float(np.median([s["fraction"] for s in related])),
    )


def local_index(q, pitch, major_span):
    # A heavy frame just beyond the last mark produces one extra interval.
    # Keep a repeated inner set of divisions only when the near numbered
    # mark is strong, the measured spacing agrees with the rest of the
    # physical band and the excess occurs at the extreme end.
    n = q["n"]
    ids = np.array(q["index"])
    peaks = np.array(q["peaks"])
    if pitch and n != pitch[0]:
        expected, measured, per_interval = pitch
        if (
            n != expected + 1
            or abs(expected - per_interval) > 0.43
            or not major_span
            or min(q["major"]) < 1.43
            or n < 6
            or len(peaks) < expected
        ):
            return
        # Remove one non-uniform terminal gap. Neither end is invented.
        dist = np.diff(peaks)
        if len(dist) < 5:
            return
        ratios = dist / np.median(dist)
        if np.max(abs(ratios[1:-1] - 1)) > 0.38:
            return
        if ratios[-1] > 1.49 and ids[-1] - ids[-2] == 2 and major_span > 0:
            peaks = peaks[:-1]
            ids = ids[:-1]
        elif ratios[0] > 1.49 and ids[1] - ids[0] == 2 and major_span < 0:
            peaks = peaks[1:]
            ids = ids[1:] - 1
        else:
            return
        n = expected
    j = int(np.searchsorted(peaks, 255))
    if not 0 < j < len(peaks) or ids[j] - ids[j - 1] > 2:
        return
    return n, peaks[j - 1 : j + 1], ids[j - 1 : j + 1]


def observe(image, marks, old, minor_step=None):
    """Return the two visible neighbors, measured shaft and candidate
    intersection only if their geometry is supported by multiple slices."""
    if not np.isfinite(old):
        return
    values = marks[:, 0]
    if not values[0] < old < values[-1]:
        return
    n = len(marks) - 1
    raw = band(image, marks)
    if raw is None:
        return
    gray, xy = raw
    approx = np.interp(old, values, np.arange(n + 1)) / n
    shaft0 = shafts(gray, approx)
    if (
        not shaft0
        or shaft0["support"] < 0.83
        or shaft0["samples"] < 44
        or shaft0["ratio"] > 0.59
        or shaft0["residual"] > 1.85
    ):
        return
    xi = shaft0["x"]
    ti = (xi - PAD) * n / RES
    i = int(np.floor(ti))
    if not 0 <= i < n or min(ti - i, i + 1 - ti) < 0.085:
        return
    delta = RES / n
    left = 255 + (i - ti) * delta
    rect = map_line(gray, xi, shaft0["slope"])
    step = values[i + 1] - values[i]
    count = None
    if minor_step is not None and np.isfinite(minor_step) and minor_step > 0:
        count = round(step / minor_step)
        if not 2 <= count <= 16 or not np.isclose(count * minor_step, step):
            return
    # An inner count only transfers across intervals with an equal step.
    if not np.allclose(np.diff(values), step):
        return
    pitch = count_marks(gray, n)
    source = agreement(rect, left, delta, pitch, count)
    if not source or source["lines"] < 3 or source["score"] < 1.21 or min(source["major"]) < 1.36:
        return
    if count is None and (pitch is None or not 0.92 <= (pitch[2] / source["n"]) <= 1.08):
        if source["lines"] < 5 or min(source["major"]) < 1.37 or source["ambiguity"] > 0.93:
            return
    if source["ambiguity"] > 0.91:
        return
    edge = 1 if i + 1 == n else -1 if i == 0 else 0
    local = local_index(source, None if count else pitch, edge)
    if local is None:
        return
    div, peaks, ids = local
    if div != source["n"] and source["lines"] < 5:
        return
    if count is None and not pitch and (len(source["index"]) != div + 1 or source["lines"] < 6):
        return
    # Interpolate on the strongest slice only if the other slices concur.
    f = float(np.interp(255, peaks, ids) / div)
    if div == source["n"] and abs(f - source["position"]) * div > 0.16:
        return
    lower, upper = values[i] + step * ids / div
    # Use a local fraction of the two actually seen strokes. The interpolated
    # position always lies between these strokes, even for a covered tick.
    val = float(values[i] + step * f)
    rel = abs(val - old) / np.ptp(values)
    # A small correction is still supported by the same physical strokes.
    # A lower cutoff here would make the result jump as the prior jitters.
    if rel > 0.064:
        return
    y = int(source["y"])

    def project(row, px=255):
        it = int(round(xi + row * shaft0["slope"] + px - 255))
        return np.array(xy[UP + row, np.clip(it, 0, xy.shape[1] - 1)]) / image.shape[1::-1]

    points = [project(y, x) for x in peaks]
    base = project(135)
    tip = project(y)
    if np.linalg.norm((tip - base) * image.shape[1::-1]) < 14:
        return
    if any(min(v) < 0 or max(v) > 1 for v in (base, tip, *points)):
        return
    return dict(
        value=val,
        base=base.tolist(),
        tip=tip.tolist(),
        support=dict(
            major=values[i : i + 2].tolist(),
            stroke_ratio=source["major"],
            ticks=[float(lower), float(upper)],
            divisions=int(div),
            rows=source["lines"],
            measured_pitch=bool(pitch),
            end_gap_removed=div != source["n"],
            marks=[v.tolist() for v in points],
            connected=shaft0["support"],
            shaft_rms=shaft0["residual"],
            alternative=source["ambiguity"],
            previous=float(old),
        ),
    )


def correct(image, result, matches, atlas):
    """Correct an accepted strip reading, preserving range and unit."""
    from .fast_match import over_deadline

    if not matches or result.get("read_path") != "learned_graduation_crossing" or over_deadline():
        return result
    m = matches[0]
    i = m["i"]
    if (
        m["quality"] < 0.84
        or m["ink"] < 0.68
        or m["n"] < 18
        or atlas["units"][i] != result.get("unit")
        or m["unit"] < 0.48
    ):
        return result
    detail = atlas["detailed"][i]
    detail = detail[np.isfinite(detail[:, 0])]
    if len(detail) < 3 or not np.allclose(detail[[0, -1], 0], result["observed_scale_interval"]):
        return result
    scene = cv2.perspectiveTransform(np.float32(detail[None, :, 1:]), np.asarray(m["H"]))[0]
    marks = np.column_stack((detail[:, 0], scene))
    hit = observe(image, marks, result["value"])
    if hit is None or over_deadline():
        return result
    return dict(
        result,
        value=hit["value"],
        pivot_xy_normalized=hit["base"],
        tip_xy_normalized=hit["tip"],
        adjacent_graduations=hit["support"]["ticks"],
        local_stroke_fit=hit["support"],
        tip_kind="observed_shaft_between_strokes",
    )


def check_edge(reader, image, p):
    """Revisit nearly end-of-scale readings when a wider fit found no pair.
    Strong evidence of matching print, a connected line and flanking minor
    strokes is still required. A physical stop is not silently rounded to zero.
    """
    if (
        p.get("read_path") != "learned_graduation_crossing"
        or p.get("local_stroke_fit")
        or p.get("value") is None
        or p.get("unit") is None
        or p.get("status") != "candidate"
        or p.get("multiplier") not in (None, 1)
        or np.shape(p.get("observed_scale_interval")) != (2,)
        or any(
            p.get(k)
            for k in (
                "channels",
                "instruments",
                "station_id",
                "active_range",
                "terminal_range",
                "scale_selection_uncertain",
                "configured_range",
                "unit_conflict",
                "acceptance_passed",
                "alarm",
                "active_terminal",
                "target_face",
                "requested_quantity",
                "requested_quantities",
            )
        )
    ):
        return p
    a, b = p["observed_scale_interval"]
    if (
        b <= a
        or not 0.015 < min(p["value"] - a, b - p["value"]) / (b - a) < 0.13
        or reader._over_budget()
    ):
        return p
    from .offline import OfflineReader
    from .measurement_units import inspection_result

    matcher = OfflineReader(reader.root, gpu=False).electrical_feature_matcher
    if matcher is None or reader._over_budget():
        return p
    choices = matcher.match(image, {})
    if not choices or reader._over_budget() or choices[0]["ink"] < 0.78 or choices[0]["n"] < 36:
        return p
    result = correct(image, p, choices, matcher.data)
    if result is p or reader._over_budget():
        return p
    obs = result["local_stroke_fit"]
    if obs["rows"] < 5 or obs["connected"] < 0.9 or obs["shaft_rms"] > 1.3:
        return p
    evidence = dict(obs, whole_image_check=True)
    return inspection_result(dict(result, local_stroke_fit=evidence))
