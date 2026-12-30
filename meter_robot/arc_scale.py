"""Infer a circular linear scale from independent printed labels and tick spacing."""

from collections import defaultdict

import numpy as np


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _deduplicate(items):
    # A second recognition of the same numeral is evidence, not another mark.
    marks = []
    for token in sorted(items, key=lambda x: -x["score"]):
        if abs(token["value"]) > 1.0e5:
            continue
        for q in marks:
            if (
                q["value"] == token["value"]
                and abs(q["r"] - token["r"]) < 16
                and abs(wrap(q["angle"] - token["angle"])) < 4.0
            ):
                q["weight"] = min(1.22, q["weight"] + 0.12)
                break
        else:
            # Zero is valid, even when the OCR reads it as a single component.
            base = 0.50 + 0.50 * token["score"]
            if token["width"] < 0.18 * token["height"]:
                base *= 0.5
            marks.append(dict(token, weight=base))
    return sorted(marks, key=lambda x: -x["weight"])[:70]


def _candidates(tokens):
    # The abscissa is physical angle, unwrapped relative to a pair of marks.
    # Fit both directions. Lost minus signs are alternatives, never new votes.
    marks = _deduplicate(tokens)
    if len(marks) < 3:
        return
    theta, rad, val, weight = np.array(
        [[x[k] for x in marks] for k in ("angle", "r", "value", "weight")], float
    )
    n = len(theta)
    allow = (val > 0) & np.array([not m.get("explicit_plus") for m in marks])
    idx = np.r_[np.arange(n), np.where(allow)[0]]
    y = np.r_[val, -val[allow]]
    cost = np.r_[weight, weight[allow] * 0.72]
    i, j = np.triu_indices(len(y), 1)
    sep = wrap(theta[idx[j]] - theta[idx[i]])
    use = (
        (abs(sep) >= 13)
        & (abs(sep) < 177)
        & (y[i] != y[j])
        & (abs(rad[idx[i]] - rad[idx[j]]) <= 29)
        & (i < n)
    )
    i, j, sep = i[use], j[use], sep[use]
    if not len(i):
        return
    pitch = sep / (y[j] - y[i])
    dist = (y[None, :] - y[i, None]) * pitch[:, None]
    error = wrap(theta[idx][None, :] - theta[idx[i], None] - dist)
    radial = abs(rad[idx][None, :] - (rad[idx[i]] + rad[idx[j]])[:, None] * 0.5)
    support = (abs(error) < 6.4) & (radial < 26) & (abs(dist) < 342)
    # Require regular value increments. A number between two real labels can
    # otherwise invalidate the spacing of the entire row (e.g. a date or logo).
    delta = (y[None, :] - y[i, None]) / (y[j] - y[i])[:, None]
    align = np.zeros_like(support)
    best = np.zeros(len(i))
    for count in range(1, 9):
        order = delta * count
        subset = support & (np.abs(order - np.round(order)) < 0.032)
        nodes = np.where(subset, order, 0)
        filled = subset.sum(1)
        utility = filled - 0.22 * (np.ptp(nodes, axis=1) + 1 - filled)
        improved = (abs(sep) >= count * 6) & (utility > best)
        best[improved] = utility[improved]
        align[improved] = subset[improved]
    support &= align
    confidence = (
        support
        * cost
        * (1 - 0.43 * (error / 6.4) ** 2)
        * (1 - 0.32 * (radial / 26) ** 2)
    )
    merit = confidence.sum(1)
    visited = set()
    for z in np.argsort(-merit)[:100]:
        if merit[z] < 1.64:
            break
        choices = np.flatnonzero(support[z])
        if len(choices) < 3:
            continue
        # Enforce a one-to-one match between distinct angular positions and values.
        unique = {}
        for k in choices[np.argsort(-confidence[z, choices])]:
            if y[k] in unique:
                continue
            if any(
                abs(wrap(theta[idx[k]] - theta[idx[prev]])) < 6.0
                for prev in unique.values()
            ):
                continue
            unique[y[k]] = int(k)
        if len(unique) < 3:
            continue
        ids = np.array(sorted(unique.values(), key=lambda k: y[k]))
        key = tuple(ids)
        if key in visited:
            continue
        visited.add(key)
        v = y[ids]
        if (ids >= n).any() and not (v[-1] > 0 and v[0] < 0):
            continue
        x = theta[idx[i[z]]] + dist[z, ids] + error[z, ids]
        if np.ptp(x) > 349 or np.ptp(x) < 39:
            continue
        direction = np.sign(pitch[z])
        if (np.diff(x) * direction < 6).any():
            continue
        # At least three numbers must lie on a common arithmetic lattice.
        dy = np.diff(v)
        intervals = dy.min()
        multiple = dy / intervals
        if np.max(abs(multiple - np.rint(multiple))) > 0.055:
            continue
        if multiple.max() > 5:
            continue
        w = cost[ids]
        mx = np.average(x, weights=w)
        mv = np.average(v, weights=w)
        slope = float(np.sum(w * (x - mx) * (v - mv)) / np.sum(w * (v - mv) ** 2))
        step = abs(slope) * intervals
        if not 6.0 <= step <= 127.0:
            continue
        residual = abs(x - (mx + (v - mv) * slope))
        if residual.max() > min(step * 0.30, 6.0):
            continue
        score = float(
            w.sum()
            - 0.22 * (multiple - 1).sum()
            - 0.075 * residual.sum()
            - 0.012 * np.std(rad[idx[ids]])
            + 0.0045 * np.ptp(x)
        )
        if direction < 0:
            score -= 0.45
        signed = [int(t) for t in np.flatnonzero(ids >= n)]
        if signed and not (v == 0).any() and not (val[idx[ids]] < 0).any():
            score -= 0.33
        yield {
            "angles": x.tolist(),
            "values": v.tolist(),
            "radius": float(np.median(rad[idx[ids]])),
            "degrees_per_unit": slope,
            "step": float(intervals),
            "origin": float(mx - mv * slope),
            "score": score,
            "recovered_signs": signed,
            "residual": float(residual.mean()),
        }


def scales(labels):
    by_view = defaultdict(list)
    for item in labels:
        by_view[item["mode"]].append(item)
    result = []
    for mode, items in by_view.items():
        paths = sorted(_candidates(items), key=lambda a: -a["score"])
        if paths:
            result.append(dict(paths[0], mode=mode))
    return sorted(result, key=lambda a: -a["score"])


def read_angle(path, angle):
    """Return a reading and extrapolation distance in major intervals."""
    x = np.asarray(path["angles"])
    center = (x.max() + x.min()) / 2
    a = center + wrap(angle - center)
    value = (a - path["origin"]) / path["degrees_per_unit"]
    extrap = max(x.min() - a, 0, a - x.max()) / abs(
        path["step"] * path["degrees_per_unit"]
    )
    return float(value), float(extrap)
