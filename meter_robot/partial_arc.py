"""Reconstruct a short run of readable graduations around a needle."""

import numpy as np
from itertools import product


def verified_span(data, row, unit):
    """Require legible digits on *both* sides of the hand. A missing,
    truncated or conflicting numeral outside this segment should not
    prevent a measurement. No assumed start, end or dial template.
    """
    if not (3 <= len(row) <= 10 and unit):
        return
    a, b = data["main"], data["second"]
    pos = 0.5 * (a["position"] + b["position"])
    ts = np.array([m["at"] for m in row])
    j = int(np.searchsorted(ts, pos))
    if not 0 < j < len(row):
        return
    i = j - 1
    pitch = np.diff(ts)
    if min(pitch) < 0.048 or not 0.065 < pitch[i] < 0.42:
        return
    if abs(a["position"] - b["position"]) > 0.018 or not 0.012 < pos < 0.988:
        return
    if min(unit["score"], unit["direct"]) < 0.86:
        return
    if (
        len(unit["unit"]) > 1
        and min(unit["score"], unit["direct"]) < 0.94
        and min(unit.get("wide_scores") or [0.0]) < 0.78
    ):
        return
    if not unit["wide_scores"] or max(unit["wide_scores"]) < 0.56:
        return
    if unit["count"] < 2 and min(unit["direct"], unit["score"]) < 0.967:
        return

    def shape(z):
        return float(np.linalg.norm(np.subtract(z["axes"][0], [0, 0])))

    if any(m["weight"] < 0.42 or shape(m) < 1.6 for m in row[i : j + 1]):
        return

    def best(m):
        out = []
        for w, e, rel, strong, rep in m["options"]:
            if e["score"] < 0.68 or (not rel and not rep):
                continue
            if e["models"] < 2 and e["both_heads"] < 0.55:
                continue
            agreement = 0.25 * strong + 0.12 * rep + 0.175 * rel
            out.append((float(w), e["score"] + agreement, w, e, rel, strong, rep))
        return sorted(out, key=lambda x: -x[1])

    labels = [best(m) for m in row]
    if not labels[i] or not labels[j]:
        return
    alpha = float((pos - ts[i]) / pitch[i])
    segment = np.subtract(row[j]["tick"], row[i]["tick"])
    length = float(np.linalg.norm(segment))
    if length < 6.5:
        return
    midpoint = np.add(a["tip"], b["tip"]) * 0.5
    projected = float(np.dot(midpoint - row[i]["tick"], segment) / (length * length))
    if abs(projected - alpha) > 0.126 or not -0.08 < projected < 1.08:
        return
    if np.linalg.norm(midpoint - row[i]["tick"] - projected * segment) > max(1.72, 0.15 * length):
        return
    local = pitch[max(0, i - 1) : min(len(pitch), i + 2)]
    if min(local) < 0.58 * max(local):
        return
    fits = {}
    for left, right in product(labels[i], labels[j]):
        if abs(left[0] - right[0]) < 1e-6:
            continue
        step = right[0] - left[0]
        chosen = {}
        for h, items in enumerate(labels):
            val = left[0] + (h - i) * step
            for item in items:
                if abs(item[0] - val) < 1.0e-6 and item[1] > 0.62 * items[0][1]:
                    chosen[h] = item
                    break
        if min(chosen.keys(), default=10) > i or max(chosen.keys(), default=-1) < j:
            continue
        if i not in chosen or j not in chosen:
            continue
        if len(chosen) < 3 or not (i - 1 in chosen or j + 1 in chosen):
            continue
        strongs = [h for h, v in chosen.items() if v[5]]
        reliable = [h for h, v in chosen.items() if v[4]]
        repeated = [h for h, v in chosen.items() if v[6]]
        optical = [h for h, v in chosen.items() if v[3]["models"] >= 3]
        score = sum(min(v[3]["score"], 3.0) for v in chosen.values())
        if len(reliable) < 3 or len(repeated) < 3 or len(strongs) < 2 or len(optical) < 2:
            continue
        if not i in reliable or not j in reliable:
            continue
        if len(strongs) < 3 and not (i in strongs and j in strongs):
            continue
        if min(left[1], right[1]) < 1.28 or max(left[1], right[1]) < 2.25:
            continue
        if len(chosen) < 4:
            if min(left[1], right[1]) < 1.85 or max(left[1], right[1]) < 2.53:
                continue
            if score < 6.85 or len(optical) < 3 or min(local) < 0.72 * max(local):
                continue
            if len(row) > 5:
                continue
        if len(chosen) < 0.58 * len(row):
            continue
        if score < 1.78 * len(chosen):
            continue
        invalid = False
        for k, items in enumerate(labels):
            v = chosen.get(k)
            if v:
                if v != items[0] and (items[0][5] or k in (i, j)):
                    invalid = True
                if any(abs(v[0] + x[0]) < 1.0e-6 and abs(v[0]) > 0 and x[1] > 0.48 * v[1] for x in items):
                    invalid = True
                if k in (i, j) and len(items) > 1 and items[1][1] > 0.70 * v[1]:
                    invalid = True
                continue
            if not items:
                continue
            # A label one step away may be a spurious OCR repeat.
            # If legible and contradictory require a majority plus
            # either a decimal slip or a repeated value, never use it.
            conflict = items[0]
            if conflict[5] and step < 0 and min(left[0], right[0]) >= 0 and left[0] + (k - i) * step < 0:
                invalid = True
            numbers = [z[0] for z in chosen.values()]
            compressed = any(
                abs(abs(conflict[0]) - abs(v * 10)) < 1e-6 and v != 0 for v in [left[0] + (k - i) * step]
            )
            duplicate = any(np.isclose(v, conflict[0]) for v in numbers)
            near = min(abs(k - i), abs(k - j)) <= 1
            if conflict[5] or conflict[1] > 2.05:
                if len(chosen) < 4 or (near and not (duplicate or compressed)):
                    invalid = True
            if near and conflict[1] > 1.5 and len(chosen) < 5 and not duplicate:
                invalid = True
        if invalid:
            continue
        support = sorted(chosen)
        evidence = []
        contacts = []
        for k in support:
            val, _, w, e, rel, solid, rep = chosen[k]
            m = row[k]
            contacts.append((dict(m, words={**m["words"], w: e}), val, w))
            evidence.append(
                dict(
                    position=k, text=w, readers=e["models"], local=k in (i, j), score=round(e["score"], 3)
                )
            )
        fits[(left[0], right[0])] = dict(
            value=float(left[0] + alpha * step),
            units_per_interval=step,
            unit=unit,
            position=pos,
            contacts=contacts,
            alpha=alpha,
            near=(support.index(i), support.index(j)),
            support=list(range(len(contacts))),
            method="corroborated_adjacent_contacts",
            series_evidence=evidence,
        )
    if len(fits) == 1:
        return next(iter(fits.values()))
