"""Verify one printed scale along a coloured band before local interpolation.

A band may contain alarm markings and extra labels below the graduations.
Do not treat hue transitions as graduation marks. Do not extrapolate to
an unseen terminal, infer a zero from a stop or select a measurement mode.
"""

import math
from collections import Counter
import cv2
import numpy as np
from . import mini_dial as md
from . import dial_landmarks as dl

HEADS = (
    ("joint_dial.torchscript", (0.0, 0.14, 0.31)),
    ("dial_varied.torchscript", (0.06, 0.20)),
    (md.DIAL, (0.0, 0.14)),
)
GRID = 480
HEIGHT = 132


def length(v):
    return float(np.linalg.norm(v))


def cross(v, w):
    return v[0] * w[1] - v[1] * w[0]


def stable(observations):
    rows = [
        v
        for v in observations
        if v["q"]["debug"]["shaft"] > 0.62
        and v["q"]["debug"]["tip_votes"] >= 3
        and 30 < v["q"]["sweep"] < 137
        and v["q"]["debug"]["contrast"] >= 9.0
    ]
    if len(rows) < 4:
        return

    def center(group):
        return {
            field: np.median([v["q"][field] for v in group], axis=0)
            for field in ("start", "tip", "first", "last", "origin")
        }

    z = center(rows)
    width = length(z["last"] - z["first"])
    rows = [
        v
        for v in rows
        if all(
            length(z[k] - v["q"][k]) < max(2.5, epsilon * width)
            for k, epsilon in (("first", 0.057), ("last", 0.057), ("tip", 0.032), ("start", 0.125))
        )
    ]
    if len(rows) < 4 or len({r["which"] for r in rows}) < 2:
        return
    z = center(rows)
    if not 0.3 * width < length(z["tip"] - z["start"]) < 1.42 * width:
        return
    if not 87 < width:
        return
    return z, rows


def basis(z):
    """The arc center is only used for unwrapping. The shaft is measured
    independently and need not project through the center of the arc.
    """
    origin = z["origin"]
    a = z["first"] - origin
    b = z["last"] - origin
    phi = math.atan2(a[1], a[0])
    sweep = math.atan2(cross(a, b), a @ b)
    if not math.radians(27) < sweep < math.radians(143):
        return
    width = length(b - a)

    def coords(xy):
        v = xy - origin
        return np.array([math.atan2(cross(a, v), a @ v) / sweep, length(v)])

    def back(t, r):
        u = phi + sweep * t
        return origin + np.stack([np.cos(u) * r, np.sin(u) * r], -1)

    return width, coords, back


def band(image, z, rows, fmt):
    width, coords, back = fmt
    pairs = [coords(z["first"]), coords(z["last"]), coords(z["tip"])]
    for d in rows:
        for m in d["labels"]:
            if m["kind"] == "numeral" and m["total"] > 0.36:
                pairs.append(coords(m["tick"]))
    if len(pairs) < 10:
        return
    points = np.array(pairs)
    if np.ptp(points[:, 0]) < 0.56:
        return
    coef = np.polynomial.polynomial.polyfit(points[:, 0], points[:, 1], 2)
    t = np.linspace(0.0, 1.0, GRID + 1)
    v = (np.arange(HEIGHT + 1) - 0.5 * HEIGHT) * (width / GRID)
    fit = np.polynomial.polynomial.polyval(t, coef)
    if np.any(fit < width * 0.34) or np.ptp(fit) > 0.47 * width:
        return
    sampling = back(t, fit - v[:, None]).astype("f")
    grid = cv2.remap(image, sampling, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    chroma = np.ptp(grid, axis=2)
    mask = chroma > np.clip(np.percentile(chroma, 91) * 0.47, 32, 91)
    # Fit the middle of one continuous, thin strip. Relatively deep
    # excursions on one side can be a needle, legend or bezel.
    valid = np.abs(v) < 0.056 * width
    trace = mask & valid[:, None]
    y0 = np.arange(HEIGHT + 1) - 0.5 * HEIGHT
    thickness = trace.sum(0)
    offset = (trace * y0[:, None]).sum(0) / np.maximum(1.0, thickness)
    keep = thickness >= 6
    if np.mean(keep) < 0.59 or np.median(thickness[keep]) > 46:
        return
    for _ in range(2):
        if keep.sum() < 0.55 * GRID:
            return
        smooth = np.polynomial.polynomial.polyval(
            t, np.polynomial.polynomial.polyfit(t[keep], offset[keep], 3)
        )
        keep &= np.abs(offset - smooth) < 8.0
    if keep.sum() < 0.53 * GRID or np.max(abs(smooth)) > 28:
        return
    center = fit - smooth * width / GRID
    delta = np.median(thickness[keep])
    if not 6.2 <= delta <= 44:
        return
    inner = abs(y0) < 0.39 * delta
    outer = (abs(y0) > delta * 0.88) & (abs(y0) < delta * 1.64)
    sampling = back(t, center - v[:, None]).astype("f")
    result = cv2.remap(image, sampling, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    c = np.ptp(result, axis=2).astype(float)
    deep = c[inner].mean(0)
    if np.mean(deep > 30) < 0.70 or np.median(deep) < 2.0 * np.median(c[outer]) + 8:
        return
    if np.any([np.mean(part > 28) < 0.42 for part in np.array_split(deep, 6)]):
        return
    return dict(
        center=center, grid=result, thickness=float(delta), coverage=float(np.mean(keep)), width=width
    )


def alignment(image, z, ring, fmt):
    width, coords, back = fmt
    # Estimate the visible shaft crossing rather than using the end of
    # the painted tip, which can extend past the colored band.
    head = z["tip"]
    tail = z["start"]
    run = dl.direction(head - tail)
    t = np.arange(GRID + 1) / GRID
    center = back(t, ring["center"])
    diff = (center - tail) @ dl.ortho(run)
    ix = np.flatnonzero(diff[1:] * diff[:-1] <= 0.0)
    if not len(ix):
        return
    i = min(ix, key=lambda j: length(center[j] - head))
    if abs(diff[i + 1] - diff[i]) < 0.24 * width / GRID:
        return
    target = float(i + diff[i] / (diff[i] - diff[i + 1])) / GRID
    hit = back(target, np.interp(target, t, ring["center"]))
    if length(hit - head) > 0.039 * width:
        return
    ink = md.stroke(image, z)
    if not ink or ink["connected"] < 0.88 or min(ink["bands"]) < 0.70 or ink["contrast"] < 13:
        return
    return target, hit, ink


def inspect_band(image, obs, box, debug=None):
    d = debug if debug is not None else {}
    d["stop"] = "geometry"
    pair = stable(obs)
    if pair is None:
        return
    z, rows = pair
    fmt = basis(z)
    if not fmt:
        return
    d["stop"] = "color"
    b = band(image, z, rows, fmt)
    if not b:
        return
    d["stop"] = "shaft"
    d["stats"] = [round(b[k], 3) for k in ("width", "coverage", "thickness")]
    if debug is not None:
        d["unroll"] = b["grid"]
    x = alignment(image, z, b, fmt)
    if not x:
        return
    target, hit, ink = x
    d["info"] = round(target, 4)
    d["stop"] = "words"
    return z, rows, b, fmt, x


def collect_words(rows, z, b, fmt):
    width, coords, back = fmt
    t = np.arange(GRID + 1) / GRID
    pool = []
    for j, row in enumerate(rows):
        for m in row["labels"]:
            if m["total"] < 0.27 or m["votes"] < 3:
                continue
            xy = np.asarray(m["xy"])
            tick = np.asarray(m["tick"])
            if m["kind"] == "numeral":
                u, r = coords(tick)
                if not -0.05 <= u <= 1.05:
                    continue
                radius = np.interp(u, t, b["center"])
                outside = (length(xy - z["origin"]) - radius) / width
                if (
                    abs(r - radius) > 0.053 * width
                    or abs(outside) < 0.025
                    or abs(outside) > 0.28
                    or abs(coords(xy)[0] - u) > 0.125
                ):
                    continue
                side = "outer" if outside > 0 else "inner"
                key = u
            else:
                # Unit must be printed on the face, between the hub and arc.
                pos = coords(xy)
                if not 0.10 < pos[0] < 0.90:
                    continue
                radial = (np.interp(pos[0], t, b["center"]) - pos[1]) / width
                if not 0.115 < radial < 0.63:
                    continue
                side = "unit"
                key = pos[0]
            pool.append((side, float(key), m, j))
    bags = []
    for side, u, m, j in sorted(pool, key=lambda i: -i[2]["total"]):
        slot = next(
            (
                g
                for g in bags
                if g[0][0] == side
                and abs(g[0][1] - u) < 0.048
                and length(np.subtract(g[0][2]["xy"], m["xy"])) < 0.057 * width
            ),
            None,
        )
        if slot is None:
            bags.append([(side, u, m, j)])
        elif not any(n[3] == j for n in slot):
            slot.append((side, u, m, j))
    groups = dict(outer=[], inner=[], unit=[])
    for bag in bags:
        if len(bag) < max(3, 0.55 * len(rows)) or len({rows[j]["which"] for _, _, _, j in bag}) < 2:
            continue
        pos = float(np.median([u for _, u, _, _ in bag]))
        marks = [m for _, _, m, _ in bag]
        side = bag[0][0]
        weight = float(np.mean([m["total"] for m in marks]))
        if weight < 0.39:
            continue
        center = np.median([m["xy"] for m in marks], axis=0)
        tick = back(pos, np.interp(pos, t, b["center"]))
        items = {}
        for method in ("net", "optical", "strip"):
            vote = sum((Counter(m[method]) for m in marks), Counter())
            for name, score in vote.items():
                if side == "unit":
                    if name not in ("V", "A", "mV", "mA", "kV", "kA", "µA"):
                        continue
                elif not md.NUMBER.fullmatch(name):
                    continue
                item = items.setdefault(name, {})
                item[method] = float(score / len(marks))
        for name, v in items.items():
            v["joint"] = sum(v.values())
        axes = np.median([m["axes"] for m in marks], axis=0)
        groups[side].append(
            dict(u=pos, tick=tick, xy=center, weight=weight, axes=axes, count=len(marks), words=items)
        )
    for line in groups.values():
        line.sort(key=lambda q: q["u"])
    return groups


def ticks(b):
    grid = b["grid"].astype("f")
    height = round(0.30 * b["thickness"])
    rgb = grid[HEIGHT // 2 - height : HEIGHT // 2 + height + 1]
    p = rgb.max(2).mean(0)
    lo = rgb.min(2).mean(0)

    # Dark ink interrupts the value component of the coloured paint.
    # Light ink is visible in the opposite component. Suppress steps
    # with no return to the local baseline on the other side.
    def peaks(signal):
        return (
            np.minimum(
                np.maximum.reduce([np.roll(signal, h) for h in range(3, 9)]),
                np.maximum.reduce([np.roll(signal, -h) for h in range(3, 9)]),
            )
            - signal
        )

    sidebands = np.abs(np.arange(len(grid)) - HEIGHT // 2)
    paper = grid[(sidebands > 1.52 * b["thickness"]) & (sidebands < 2.2 * b["thickness"])]
    dark = not paper.size or np.median(paper) > 130.0
    signal = p if dark else -lo
    strength = peaks(signal)
    minima = (signal <= np.roll(signal, 1)) & (signal <= np.roll(signal, -1))
    strength[~minima] = 0.0
    strength[:4] = 0.0
    strength[-4:] = 0.0
    centers = []
    threshold = max(9.0, 0.19 * np.percentile(strength, 95))
    for i in np.argsort(-strength):
        if strength[i] < threshold:
            break
        if any(abs(i - q[0]) < 5 for q in centers):
            continue
        centers.append((int(i), float(strength[i])))
    return sorted(centers)


def tick_train(marks, l, r, hit):
    n = (r - l) * GRID
    if n < 22:
        return
    hypotheses = []
    for count in range(3, 17):
        gap = n / count
        if gap < 6.6 or gap > 64:
            continue
        # Camera yaw changes pitch gradually. Fit a small amount of
        # foreshortening, penalising both unaccounted and missing marks.
        for warp in (0.0, -0.075, 0.075, -0.15, 0.15):
            use = []
            delta = []
            for j in range(1, count):
                u = l * GRID + gap * j * (1.0 + warp * (1.0 - j / count))
                near = [q for q in marks if abs(q[0] - u) < gap * 0.34]
                if not near:
                    continue
                pos, score = min(
                    near, key=lambda q: abs(q[0] - u) / gap - 0.084 * min(1.0, q[1] / 50.0)
                )
                use.append((j, pos, score))
                delta.append(abs(pos - u) / gap)
            if len(use) < max(2, 0.63 * (count - 1)):
                continue
            possible = [p for p, s in marks if l * GRID + 0.52 * gap < p < r * GRID - 0.52 * gap]
            unused = max(0, len(possible) - len(use))
            score = (
                len(use) / (count - 1)
                + 0.027 * len(use)
                - 1.12 * np.mean(delta)
                - 0.095 * unused
                + 0.13 * np.mean([min(1.0, s / 50.0) for _, _, s in use])
                - 0.37 * abs(warp)
            )
            hypotheses.append((score, count, use))
    if not hypotheses:
        return
    score, count, use = max(hypotheses)
    train = [(0, l * GRID, 0.0)] + use + [(count, r * GRID, 0.0)]
    tx = hit * GRID
    for left, right in zip(train, train[1:]):
        if left[1] <= tx <= right[1]:
            ratio = (tx - left[1]) / (right[1] - left[1])
            fraction = (left[0] + (right[0] - left[0]) * ratio) / count
            return dict(
                fraction=float(fraction),
                count=count,
                train=train,
                left=left,
                right=right,
                support=len(use),
                quality=round(float(score), 4),
            )


def judge_word(g):
    words = sorted(g["words"].items(), key=lambda q: -q[1]["joint"])
    if not words:
        return
    word, v = words[0]
    other = max([w["joint"] for s, w in words if float(s) != float(word)] + [0.0])
    if (
        v["joint"] < 0.395
        or v["joint"] < 1.32 * other
        or max(v.get("optical", 0), v.get("strip", 0), 3 * v.get("recheck", 0)) < 0.3
        or g["weight"] < 0.43
    ):
        return
    seen = sum(v.get(k, 0) > 0.068 for k in ("net", "optical", "strip", "recheck"))
    if seen < 2:
        return
    return dict(g, text=word, value=float(word), s=v["joint"], seen=seen, runner=other)


def printed_unit(primary):
    candidates = []
    for z in primary:
        for s, e in z["words"].items():
            if (
                e["joint"] >= 1.93
                and min(e.get("net", 0), e.get("optical", 0)) > 0.5
                and e.get("strip", 0) > 0.56
            ):
                candidates.append((s, e["joint"], z))
    if not candidates or len({s for s, w, z in candidates}) != 1:
        return
    return max(candidates, key=lambda e: e[1])


def fit_scale(rows, b, z, fmt, tip, debug, verify=None):
    width, coords, back = fmt
    target, hit, ink = tip
    groups = collect_words(rows, z, b, fmt)
    debug["stop"] = "unit"
    checked = printed_unit(groups["unit"])
    if checked is None:
        return
    debug["stop"] = "paired_scales"
    # A second series aligned to the very same rays is ambiguous.
    # Auxiliary warning-level numbers are typically staggered instead.
    if sum(any(abs(i["u"] - o["u"]) < 0.044 for o in groups["outer"]) for i in groups["inner"]) >= 2:
        return
    if len(groups["inner"]) >= 3 and len(groups["inner"]) >= len(groups["outer"]):
        return
    if verify is not None:
        for g in groups["outer"]:
            if g["words"] and g["weight"] > 0.55 and judge_word(g) is None:
                verify(g)
    values = [judge_word(g) for g in groups["outer"]]
    debug["stop"] = "words"
    if len(values) < 3 or len(values) > 12:
        return
    line = [v for v in values if v]
    if len(line) < 3 or max(v["s"] for v in line) < 1.45:
        return
    x = np.array([v["u"] for v in line])
    y = np.array([v["value"] for v in line])
    debug["stop"] = "calibration"
    # Use values as actually printed; require a visible progression.
    # Physical spacing is allowed to change, as on moving-iron dials.
    if not (np.all(np.diff(y) > 0.0) or np.all(np.diff(y) < 0.0)):
        return
    if x[0] > target or x[-1] < target or np.ptp(x) < 0.38 or min(np.diff(x)) < 0.058:
        return
    i = int(np.clip(np.searchsorted(x, target, side="right") - 1, 0, len(line) - 2))
    left, right = line[i : i + 2]
    if any(not v for v in values[values.index(left) : values.index(right) + 1]):
        return
    if np.max(np.diff(x)) > 2.23 * min(np.diff(x)):
        return
    if min(left["s"], right["s"]) < 0.65:
        if (
            left["s"] + right["s"] < 1.11
            or min(left["weight"], right["weight"]) < 0.59
            or min(left["count"], right["count"]) < 5
        ):
            return
    steps = np.diff(y)
    if not np.allclose(steps, steps[0], rtol=0.002, atol=1.0e-8):
        return
    # Strong, independently printed inner numbers must not contradict
    # the selected outer progression, even on an offset scale.
    for g in groups["inner"]:
        other = judge_word(g)
        if not other or other["s"] < 2.18 or not x[0] <= other["u"] <= x[-1]:
            continue
        interpolated = np.interp(other["u"], x, y)
        if abs(interpolated - other["value"]) > 0.23 * abs(steps[0]):
            return
    debug["stop"] = "ticks"
    lin = (target - x[i]) / (x[i + 1] - x[i])
    locations = ticks(b)
    # A label near a physical stop can be horizontally offset. Use the
    # actual band edge only if a terminal numeral is present on that edge.
    start = min(0.0, x[i]) if x[i] < 0.021 else x[i]
    end = max(1.0, x[i + 1]) if x[i + 1] > 0.979 else x[i + 1]
    train = tick_train(locations, start, end, target)
    if train is None or train["quality"] < 0.805 or train["support"] < 3:
        return
    if min(left["s"], right["s"]) < 0.65 and train["support"] < 5:
        return
    local = train["fraction"]
    if abs(lin - local) > 0.055:
        return
    alpha = float(local)
    amount = float(y[i] + (y[i + 1] - y[i]) * alpha)
    evidence = []
    for j, pos, strength in (train["left"], train["right"]):
        fraction = pos / GRID
        mark = back(fraction, np.interp(pos, np.arange(GRID + 1), b["center"]))
        evidence.append((mark, float(y[i] + steps[i] * j / train["count"]), strength))
    debug["stop"] = "ok"
    return dict(
        anchors=line,
        unit=checked,
        amount=amount,
        shaft=ink,
        crossing=hit,
        train=train,
        ratio=alpha,
        near=i,
        arc=b["coverage"],
        ticks=evidence,
        extent=width,
        visible=z,
        count=len(rows),
    )


def read(image, obs, box, debug=None, verify=None):
    d = debug if debug is not None else {}
    data = inspect_band(image, obs, box, d)
    if data:
        z, rows, b, fmt, x = data
        return fit_scale(rows, b, z, fmt, x, d, verify)


def rotated_numeral(image, tag, net):
    """Read a perspective-compressed outer caption with a separate model.
    Only corroborate a string already seen by the face and crop heads.
    """
    from . import microprint

    samples = []
    u, v = tag["axes"]
    for factor in (0.87, 0.97, 1.07, 1.20, 1.29, 1.37, 1.58):
        for turn in (-0.18, 0.0, 0.16, 0.28):
            pair = np.array([u * factor - turn * v, v + turn * u])
            for margin in ((1.44, 1.55), (1.16, 1.32), (1.68, 1.73)):
                a = microprint.extract(image, dict(xy=tag["xy"], axes=pair), margin)
                if a is not None:
                    samples.append(a)
    if len(samples) < 30:
        return
    votes = Counter()
    for word, score in microprint.decode(net, samples, "cpu"):
        if md.NUMBER.fullmatch(word):
            votes[word] += score
    if not votes:
        return
    word, value = votes.most_common(1)[0]
    if value < 0.114 * len(samples) or value < 1.26 * max(
        [s for k, s in votes.items() if k != word] + [0.0]
    ):
        return
    signal = tag["words"].get(word)
    if not signal or signal["joint"] < 0.335 or signal.get("optical", 0) < 0.206:
        return
    if signal["joint"] < max(v["joint"] for v in tag["words"].values()):
        return
    signal["recheck"] = value / len(samples)
    signal["joint"] += min(0.38, signal["recheck"] * 1.55)


def publish(record, box, wh):
    """Return the actual shaft crossing. The arc-fit origin need not be
    the spindle in a photographed fan, so do not publish it as the pivot.
    """
    from .auto_reader import INSTRUMENTS
    from .measurement_units import UNIT_QUANTITY, inspection_result

    wh = np.asarray(wh)

    def norm(x):
        return (np.asarray(x) / wh).tolist()

    unit, prob, letter = record["unit"]
    half = 0.5 * np.abs(letter["axes"]).sum(0)
    region = np.clip(np.r_[norm(letter["xy"] - half), norm(letter["xy"] + half)], 0, 1).tolist()
    if not all(
        np.all((np.asarray(p) >= 0.0) & (np.asarray(p) <= wh))
        for p in [record["crossing"], record["visible"]["start"], *[m["xy"] for m in record["anchors"]]]
    ):
        return
    quantity = UNIT_QUANTITY[unit]
    anchors = [
        dict(
            value=g["value"],
            label=g["text"],
            tick=norm(g["tick"]),
            numeral=norm(g["xy"]),
            ocr_votes=int(g["seen"]),
            views=int(g["count"]),
            position=round(g["u"], 5),
        )
        for g in record["anchors"]
    ]
    ticks = [
        dict(
            tick=norm(x),
            value=round(n, 7),
            ink=round(v, 2),
            source="local_subdivision" if v else "printed_anchor",
        )
        for x, n, v in record["ticks"]
    ]
    train = record["train"]
    near = anchors[record["near"] : record["near"] + 2]
    data = dict(
        anchors=anchors,
        agreement=len(anchors),
        near_values=[a["value"] for a in near],
        visible_shaft_start=norm(record["visible"]["start"]),
        shaft_ink=record["shaft"],
        band_coverage=round(record["arc"], 5),
        nearest_ticks=ticks,
        measured_subdivisions=train["count"],
        detected_intermediate_ticks=train["support"],
        local_interval_fraction=round(record["ratio"], 5),
        pitch_fit_score=train["quality"],
        position_method="shaft_intersection",
        independent_views=record["count"],
    )
    number = round(record["amount"], 6)
    return inspection_result(
        dict(
            kind="pointer",
            status="candidate",
            read_path="colored_band_graduations",
            value=number,
            printed_value=number,
            unit=unit,
            multiplier=1.0,
            alarm=None,
            confidence=None,
            acceptance_passed=False,
            confidence_calibrated=False,
            estimate_only=True,
            experimental=True,
            reading_basis="with_unit",
            quantity=quantity,
            instrument_type=INSTRUMENTS[quantity],
            bbox=list(box),
            proposal_bbox=list(box),
            object_detection="individual_dial",
            unit_bbox=region,
            unit_evidence="face_and_aligned_crops",
            unit_checks=dict(matching_views=int(letter["count"]), combined_signal=round(prob, 4)),
            tip_xy_normalized=norm(record["crossing"]),
            geometry_method="visible_subdivisions",
            graduation_evidence=data,
            anchor_values=[a["value"] for a in anchors],
            observed_scale_interval=sorted([anchors[0]["value"], anchors[-1]["value"]]),
        )
    )


def possible(image, box):
    from .instrument_scene import valid_box

    if not valid_box(box):
        return False
    l, t, r, b = np.rint(np.asarray(box) * np.tile(image.shape[1::-1], 2)).astype(int)
    if min(r - l, b - t) < 69 or max(r - l, b - t) < 100 or not 0.65 < (r - l) / (b - t) < 3.0:
        return False
    crop = image[t:b, l:r]
    c = np.ptp(crop, axis=2)
    return bool((c > 49).mean() > 0.012 and np.mean(c.max(axis=0) > 48) > 0.41)


def review(reader, image, box):
    from .instrument_scene import expanded, marker
    from .microprint import WEIGHT

    folder = reader.root / "models"
    stop = reader._over_budget
    if stop() or not possible(image, box):
        return
    files = [name for name, _ in HEADS] + [md.READ, "imprint_strip.torchscript", WEIGHT]
    if any(not (folder / f).is_file() for f in files):
        return
    ocr = dl.load(folder / md.READ, "cpu")
    observations = []
    for which, pads in HEADS:
        if stop():
            return
        net = dl.load(folder / which, reader.device)
        for pad in pads:
            if stop():
                return
            q = md.read_geometry(net, image, expanded(box, pad), reader.device, stop, True)
            if not q or stop() or q["debug"]["shaft"] < 0.5:
                continue
            tags = md.labels(image, q, ocr, reader.optical_dial.numeral)
            fields = {k: q[k] for k in ("first", "last", "start", "tip", "debug", "sweep", "origin")}
            observations.append(dict(labels=tags, q=fields, which=which))
    if len(observations) < 4 or stop():
        return
    words = [v for entry in observations for v in entry["labels"]]
    ink = dl.load(folder / "imprint_strip.torchscript", "cpu")
    for m, test in zip(words, md.recheck_letters(ink, image, words)):
        m["strip"] = test
    if stop():
        return

    def check(tag):
        if not stop():
            rotated_numeral(image, tag, dl.load(folder / WEIGHT, "cpu"))

    found = read(image, observations, box, verify=check)
    if not found or stop():
        return
    wh = image.shape[1::-1]
    if not all(marker(box, found["visible"][k] / wh, 0.16) for k in ("first", "last", "start", "tip")):
        return
    return publish(found, box, wh)
