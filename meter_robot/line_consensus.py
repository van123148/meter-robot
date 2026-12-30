"""Compare *observed* complete readings across optical views.

The selector has no vocabulary of values. It sees the cropping geometry,
agreement, relative counts and confidence for each proposed transcription.
It cannot insert characters or produce a number which no reader returned.
"""

from collections import Counter, defaultdict
from functools import lru_cache
import math
import numpy as np

LIGHT_READER = "luminous_ctc.pt"
WEIGHT = "line_consensus.npz"
FEATURES = 1
KINDS = ("raw", "pixel", "luminous", "ink", "segments", "colour")


def body(s):
    return s.lstrip("-").replace(".", "")


def _ratio(a, b):
    return a / max(1, b)


def collect(group, votes, pixel, luminous):
    from .field_rows import approved

    table = [defaultdict(list) for _ in KINDS]
    n = min(7, len(group), len(votes), len(pixel), len(luminous))
    for i in range(n):
        for src, rows in enumerate((votes, pixel, luminous)):
            for s, c, tag, j, _ in rows[i]:
                if not approved(s) or not math.isfinite(c) or c < 0.65:
                    continue
                if src:
                    kind = src
                elif tag == "raw":
                    kind = 0
                elif tag == "ink":
                    kind = 3
                elif tag == "segments":
                    kind = 4
                elif tag in ("light", "bound"):
                    kind = 5
                else:
                    continue
                table[kind][s].append((i, c, j))
    return n, table


def overall(table, n):
    # A bank of correlated crops from a single localization is one observation.
    rank = Counter()
    summaries = []
    for k, data in enumerate(table):
        counts = Counter({s: len(w) for s, w in data.items()})
        total = sum(counts.values())
        for s, v in data.items():
            by_pose = Counter()
            for i, c, j in v:
                by_pose[i] += c * c
            rank[s] += sum(min(5.0, val) for val in by_pose.values()) * (1.0 if k < 3 else 0.58)
        first = counts.most_common(2)
        summaries.append((counts, total, first))
    return rank, summaries


def features(group, votes, pixel, luminous):
    n, table = collect(group, votes, pixel, luminous)
    if n < 2:
        return []
    rank, summaries = overall(table, n)
    if not rank:
        return []
    heights = [d["height"] for d in group[:n]]
    if min(heights) <= 0:
        return []
    ratios = [d["width"] / d["height"] for d in group[:n]]
    probs = [float(d["conf"]) for d in group[:n]]
    h = sorted(heights)[n // 2]
    pitch = sorted(ratios)[n // 2]
    p = sum(probs) / n
    common = [
        n / 7,
        min(1.0, h / 30.0),
        pitch / 5,
        min(heights) / max(heights),
        min(ratios) / max(ratios),
        p,
        min(probs),
        max(probs),
        len({t["resolution"] for t in group[:n]}) / n,
        sum(int(d.get("category", 0) == 0) for d in group[:n]) / n,
        min(1, len(rank) / 15),
    ]
    total = sum(rank.values())
    top = rank.most_common(9)
    output = []
    for s, mass in top[:8]:
        digits = body(s)
        others = [(r, t) for r, t in rank.items() if r != s]
        rivalry = [0.0] * 6
        for other, score in others:
            b = body(other)
            tests = (
                other.lstrip("-") == s.lstrip("-"),
                other.replace(".", "") == s.replace(".", ""),
                b == "1" + digits,
                b == digits + "1",
                b == digits,
                len(b) > len(digits),
            )
            for j, hit in enumerate(tests):
                if hit:
                    rivalry[j] = max(rivalry[j], score / (mass + score))
        vec = (
            common
            + [
                len(digits) / 6,
                min(pitch / len(digits), 1.8),
                int("." in s),
                int(s.startswith("-")),
                int(digits[0] == "1"),
                int(digits[-1] == "1"),
                int(s.lstrip("-").startswith(".")),
                mass / total,
                mass / top[0][1],
                (mass - max((v for r, v in others), default=0)) / total,
            ]
            + rivalry
        )
        support = Counter()
        crossing = Counter()
        matches = Counter()
        word_obs = []
        strong = set()
        allvotes = []
        chips = Counter()
        for k, (counts, alln, leaders) in enumerate(summaries):
            w = table[k].get(s, ())
            v = len(w)
            pos = {i for i, c, j in w}
            confidence = [c for _, c, _ in w]
            high = {i for i, c, j in w if c >= 0.91}
            strong.update(high)
            support.update(pos)
            allvotes.extend(confidence)
            if k < 3:
                crossing.update(pos)
                for i, c, j in w:
                    if j in (0, 1, 2, 4, 5):
                        chips["narrow"] += 1
                    if j in (7, 8, 9):
                        chips["wide"] += 1
                    if j >= 10:
                        chips["right"] += 1
                    word_obs.append((i, c, j))
            matches[KINDS[k]] = v
            rival = next((m for t, m in leaders if t != s), 0)
            f = [
                len(pos) / n,
                len(high) / n,
                _ratio(v, alln),
                _ratio(v - rival, alln),
                min(v / (n * 12), 1.0),
                min(alln / (n * 12), 1.0),
                _ratio(sum(confidence), v),
                max(confidence, default=0),
                _ratio(sum(c >= 0.95 for c in confidence), v),
            ]
            if k < 3:
                f.extend(
                    sum(j in subset for i, c, j in w) / (len(subset) * n)
                    for subset in ((0, 1, 2, 4, 5), (7, 8, 9), (10, 11))
                )
            vec.extend(f)
        if not support:
            continue
        conf = sorted(allvotes)
        med = conf[len(conf) // 2]
        views = set(support)
        raw_views = set(crossing)
        repeated = {i for i in crossing if crossing[i] >= 2}
        trusted = max(probs[i] for i in support)
        vec.extend(
            [
                len(views) / n,
                len(strong) / n,
                len(raw_views) / n,
                len(repeated) / n,
                sum(v == 3 for v in crossing.values()) / n,
                trusted,
                med,
                conf[len(conf) // 4],
                sum(v > 0 for v in matches.values()) / 6,
                sum(v > 0 for v in (matches[t] for t in KINDS[:3])) / 3,
                sum(int(i in support) * probs[i] for i in range(n)) / (p * n + 1e-6),
            ]
        )
        idx = max(
            repeated or raw_views or views,
            key=lambda i: (probs[i] + 0.044 * crossing[i] + 0.015 * support[i], -i),
        )
        proof = dict(
            agree=len(views),
            localized=n,
            high=len(strong),
            median=round(med, 4),
            share=round(mass / total, 4),
            ink=matches["ink"],
            segments=matches["segments"],
            light=matches["colour"],
            raw=matches["raw"],
            second_raw=matches["pixel"],
            luminous=matches["luminous"],
            raw_poses=len(raw_views),
            agreement_poses=len(repeated),
            independent_scales=len({group[i]["resolution"] for i in repeated}),
            narrow=chips["narrow"],
            wide=chips["wide"],
            right=chips["right"],
            contested=len(top) > 1 and top[1][1] > 0.45 * top[0][1],
            view_count=len({group[i]["resolution"] for i in support}),
        )
        output.append((s, idx, proof, vec))
    return output


@lru_cache(maxsize=4)
def parameters(path):
    if not path.is_file():
        return
    with np.load(path, allow_pickle=False) as data:
        if int(data["version"][0]) != FEATURES:
            raise ValueError("Wrong consensus weights")
        return {k: data[k] for k in data.files}


def scores(candidates, net):
    """Shared, regularized binary classifier. Abstaining is allowed."""
    if not candidates or not net:
        return []
    x = np.float32([c[-1] for c in candidates])
    a = np.clip((x - net["mean"]) / net["scale"], -4, 4)[None, :, :]
    for j in range(3):
        w = net["W" + str(j)]
        b = net["b" + str(j)][:, None, :]
        a = a @ w.swapaxes(1, 2) + b
        if j < 2:
            a = np.tanh(a)
    prob = (1.0 / (1.0 + np.exp(-np.clip(a[:, :, 0], -35.0, 35.0)))).mean(0)
    return sorted(
        ((float(v), s, i, proof) for v, (s, i, proof, _) in zip(prob, candidates)), reverse=True
    )


def same_baseline(a, b):
    """A tall proposal can enclose two adjacent faces. Compare *character*
    height and the normal displacement of the baselines, not intersection
    divided by the smaller area (which is one for nested rectangles).
    """
    from . import emitting_rows as er

    qa, qb = a["poly"], b["poly"]
    if min(a["height"], b["height"]) < 0.63 * max(a["height"], b["height"]):
        return False
    if not er.parallel(qa, qb) or er.overlap(qa, qb) <= 0.54:
        return False
    direction = qa[1] - qa[0] + qa[2] - qa[3] + qb[1] - qb[0] + qb[2] - qb[3]
    direction = direction / max(0.1, np.linalg.norm(direction))
    v = qa.mean(0) - qb.mean(0)
    displacement = abs(direction[0] * v[1] - direction[1] * v[0])
    return displacement < 0.46 * min(a["height"], b["height"]) and abs(direction @ v) < 0.36 * max(
        a["width"], b["width"]
    )


def regroup(group):
    """Return indices for close rows when the same row has two or more views."""
    n = len(group)
    all_idx = list(range(n))
    if n < 3:
        return [all_idx]
    compatible = np.eye(n, dtype=bool)
    for i in range(n):
        for j in range(i):
            compatible[i, j] = compatible[j, i] = same_baseline(group[i], group[j])
    ids = all_idx.copy()
    cliques = []
    while len(ids) >= 2:
        m = max(ids, key=lambda j: (sum(compatible[j, ids]), group[j]["conf"], -j))
        chosen = [j for j in ids if compatible[m, j]]
        if len(chosen) < 2:
            break
        cliques.append(chosen)
        ids = [j for j in ids if j not in chosen]
    if not cliques:
        return [all_idx]
    # A proposal surrounding both rows should not compete with two precise
    # crops. Likewise do not create duplicate rows by splitting on width.
    if len(cliques) > 1:
        cliques.sort(key=lambda x: (np.median([group[i]["height"] for i in x]), -len(x)))
        keep = []
        for idx in cliques:
            q = group[idx[0]]
            if any(same_or_nested(q, group[js[0]]) for js in keep):
                continue
            keep.append(idx)
        return keep
    idx = cliques[0]
    large = any(group[i]["height"] > 1.5 * np.median([group[j]["height"] for j in idx]) for i in ids)
    return cliques if (len(idx) >= 2 and (large or (0 not in idx and len(idx) >= 3))) else [all_idx]


def same_or_nested(a, b):
    from . import emitting_rows as er

    return er.overlap(a["poly"], b["poly"]) > 0.48
