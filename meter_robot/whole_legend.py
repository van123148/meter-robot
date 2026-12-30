"""Verify complete physical unit captions rather than treating fragments as units."""

import cv2
import numpy as np
from . import dial_landmarks as dl, range_caption as rc

WEIGHT = "whole_legend.torchscript"
WORDS = (
    "? POUNDS_PRESSURE PER_SQUARE INCHES_WATER MM_WATER INCHES_MERCURY MM_MERCURY "
    "POUNDS_AREA OIL_PSI PRESS KG_SQ KGF_SQ MPa kPa bar mbar Pa mA µA A V kA kV mV RANGE LIMIT"
).split()
UNITS = {
    "INCHES_WATER": "inH2O",
    "MM_WATER": "mmH2O",
    "INCHES_MERCURY": "inHg",
    "MM_MERCURY": "mmHg",
    "OIL_PSI": "psi",
    "POUNDS_AREA": "psi",
    "KG_SQ": "kg/cm²",
    "KGF_SQ": "kgf/cm²",
    **{u: u for u in WORDS[12:24]},
}


def read(image, tags, folder, expired):
    """Read labels in their native direction after aligning to text baselines."""
    import torch

    if expired() or not (folder / WEIGHT).is_file() or not tags:
        return []
    chips = []
    indices = [0]
    for tag in tags:
        if expired():
            return []
        # Long titles (e.g. a fully spelled out column unit) can
        # span more characters than a range number. Preserve the width.
        u, v = tag["axes"]
        if np.linalg.norm(u) > 13.5 * np.linalg.norm(v):
            v = v * (np.linalg.norm(u) / (13.5 * np.linalg.norm(v)))
            tag = dict(tag, axes=np.array([u, v]))
        chips.extend(rc.crops(image, tag))
        indices.append(len(chips))
    if not chips:
        return [None] * len(tags)
    model = dl.load(folder / WEIGHT, "cpu")
    parts = []
    with torch.inference_mode():
        for i in range(0, len(chips), 52):
            if expired():
                return []
            x = torch.from_numpy(np.stack(chips[i : i + 52])).float()[:, None] / 255.0
            parts.append(model(x).softmax(1).cpu().numpy())
    out = []
    scores = np.concatenate(parts)
    for i, j in zip(indices, indices[1:]):
        if j - i < 4:
            out.append(None)
            continue
        section = scores[i:j]
        a = section.mean(0)
        u, v = np.argsort(-a)[:2]
        out.append(
            dict(
                word=WORDS[u],
                unit=UNITS.get(WORDS[u]),
                score=round(float(a[u]), 5),
                hits=int((section.argmax(1) == u).sum()),
                views=j - i,
                runner=WORDS[v],
                runner_score=round(float(a[v]), 5),
            )
        )
    return out


def rectangular(xy, w, h, angle):
    t = np.deg2rad(angle)
    a = np.array([np.cos(t), np.sin(t)])
    return dict(xy=np.array(xy), axes=np.array([w * a, h * np.array([-a[1], a[0]])]))


def lines(gray, expired):
    """Join small printed words across spaces without merging adjacent lines."""
    h, w = gray.shape
    short = min(w, h)
    for z in (0.012, 0.024, 0.042):
        kernel = max(5, 2 * int(round(0.5 * short * z)) + 1)
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
        for op in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):
            if expired():
                return
            a = cv2.morphologyEx(gray, op, se)
            hi = np.percentile(a, 99.71)
            if hi < 8:
                continue
            for f in (0.29, 0.53):
                mask = np.uint8(a >= max(f * hi, 6.0))
                n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
                if n > 6000:
                    continue
                x, y, b, d, count = stats[1:].T
                keep = (
                    (count >= 5)
                    & (d >= 4)
                    & (d <= 0.114 * short)
                    & (b < 0.23 * w)
                    & (b >= 2)
                    & (count > 0.081 * d * b)
                    & (d > 0.23 * kernel)
                    & (d < 3.8 * kernel)
                )
                if not keep.any() or keep.sum() > 410:
                    continue
                rect = stats[1:][keep]
                cx = rect[:, 0] + rect[:, 2] * 0.5
                cy = rect[:, 1] + rect[:, 3] * 0.5
                sizes = np.maximum(rect[:, 2], rect[:, 3])
                for i in range(len(rect)):
                    ht = rect[i, 3]
                    if ht < max(0.006 * short, 4) or ht > short * 0.082:
                        continue
                    dx = cx - cx[i]
                    dy = cy - cy[i]
                    radius = np.hypot(dx, dy)
                    close = (
                        (radius > 0.43 * ht)
                        & (radius < 2.79 * ht)
                        & (rect[:, 3] > 0.58 * ht)
                        & (rect[:, 3] < 1.64 * ht)
                    )
                    if close.sum() < 1:
                        continue
                    for j in np.argsort(np.where(close, radius, 1.0e9))[:2]:
                        if not close[j] or dx[j] <= 0:
                            continue
                        u = np.array([dx[j], dy[j]]) / radius[j]
                        if u[0] < 0.44:
                            continue
                        along = dx * u[0] + dy * u[1]
                        drift = dy * u[0] - dx * u[1]
                        same = (
                            (abs(drift) < 0.46 * ht)
                            & (sizes > 0.41 * ht)
                            & (sizes < 3.21 * ht)
                            & (abs(along) < 17 * ht)
                        )
                        if not same[i] or same.sum() < 3:
                            continue
                        order = np.where(same)[0][np.argsort(along[same])]
                        # Stop at a break wider than a normal blank space.
                        seq = np.split(order, np.flatnonzero(np.diff(along[order]) > 2.45 * ht) + 1)
                        seq = next(q for q in seq if i in q)
                        if len(seq) < 3:
                            continue
                        xy = np.column_stack([cx[seq], cy[seq]])
                        cov = np.cov(xy, rowvar=False)
                        v = np.linalg.eigh(cov)[1][:, -1]
                        if v[0] < 0:
                            v = -v
                        normal = np.array([-v[1], v[0]])
                        t = xy @ v
                        s = xy @ normal
                        b0 = rect[seq, 2] * 0.5
                        h0 = rect[seq, 3] * 0.5
                        edges = b0 * np.abs(v[0]) + h0 * np.abs(v[1])
                        l, r = np.min(t - edges), np.max(t + edges)
                        height = float(np.median(2 * h0))
                        if not 2.3 * height < r - l < 16.1 * height or r - l > 0.68 * w:
                            continue
                        if np.std(s) > 0.31 * height:
                            continue
                        center = 0.5 * (l + r) * v + np.median(s) * normal
                        yield (
                            center,
                            np.stack([(r - l) * v, height * normal]),
                            len(seq),
                            float(np.std(s) / height),
                        )


def propose(image, p, expired, cap=64):
    from .inscriptions import box

    view = box(image, p)
    if not view:
        return []
    gray, corner, z = view
    pivot = (np.array(p["pivot_xy_normalized"]) * image.shape[1::-1] - corner) * z
    h, w = gray.shape
    bags = {}
    for xy, axes, n, disp in lines(gray, expired):
        dist = np.linalg.norm((xy - pivot) / [w, h])
        if dist > 0.605:
            continue
        length, ht = np.linalg.norm(axes, axis=1)
        key = tuple(
            np.round(np.r_[xy / 4.0, length / 6.0, ht / 3.0, axes[0, 1] / length * 8]).astype(int)
        )
        if key in bags:
            bags[key]["repeats"] += 1
            continue
        bags[key] = dict(
            xy=xy / z + corner,
            axes=axes / z,
            repeats=1,
            letters=n,
            score=min(12, n) * 0.12 - disp - 0.50 * dist,
        )
    return sorted(bags.values(), key=lambda q: -(q["score"] + 0.29 * min(q["repeats"], 5)))[:cap]


def long_lines(gray, expired):
    """Find the outline of long phrases including small words between blanks."""
    h, w = gray.shape
    side = min(w, h)
    for a in (0.013, 0.026, 0.046):
        if expired():
            return
        r = max(2, round(0.54 * a * side))
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        for op in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):
            ink = cv2.morphologyEx(gray, op, disk)
            peak = np.percentile(ink, 99.55)
            if peak < 8.0:
                continue
            for frac in (0.25, 0.53):
                m = np.uint8(ink > max(6.0, peak * frac))
                for ratio in (1.55, 2.5):
                    if expired():
                        return
                    # Longitudinal grouping keeps a narrow inter-line gap.
                    length = max(7, 2 * round(r * ratio) + 1)
                    joined = cv2.dilate(m, np.ones((3, length), "u1"))
                    cnt = cv2.findContours(joined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
                    for line in cnt:
                        x, y, b, c = cv2.boundingRect(line)
                        if b < length + 18 or c < 6 or b > 0.81 * w or c > 0.21 * h:
                            continue
                        if b < 1.9 * c or b > 29 * c:
                            continue
                        xx, yy = np.nonzero(m[y : y + c, x : x + b])[::-1]
                        if len(xx) < 21:
                            continue
                        dots = np.float32(np.column_stack([xx + x, yy + y]))
                        center, dims, angle = cv2.minAreaRect(dots)
                        width, height = dims
                        if angle > 45:
                            angle -= 90.0
                            width, height = height, width
                        width += 1.0
                        height += 1.0
                        if (
                            abs(angle) > 30
                            or not 4.9 < width / height < 23.0
                            or not max(4.0, r * 1.05) < height < 4.4 * r
                            or not 0.12 < len(xx) / (width * height) < 0.75
                        ):
                            continue
                        tag = rectangular(center, width, height, angle)
                        be = (dots - center) @ (tag["axes"][0] / width)
                        density = np.histogram(be, 15, (-width * 0.5, width * 0.5))[0]
                        if (density >= 0.25 * height).sum() < 12:
                            continue
                        yield tag


def wide(image, p, expired):
    from .inscriptions import box

    zone = box(image, p)
    if not zone:
        return []
    gray, corner, z = zone
    pivot = (np.asarray(p["pivot_xy_normalized"]) * image.shape[1::-1] - corner) * z
    wh = gray.shape[::-1]
    merged = []
    for tag in long_lines(gray, expired):
        if np.max(abs(tag["xy"] - pivot) / wh) > 0.565:
            continue
        size = np.linalg.norm(tag["axes"], axis=1)
        prior = next(
            (
                q
                for q in merged
                if np.linalg.norm(q["xy"] - tag["xy"]) < size[1] * 0.30
                and np.max(abs(q["size"] / size - 1.0)) < 0.25
            ),
            None,
        )
        if prior:
            prior["repeats"] += 1
        else:
            merged.append(dict(tag, repeats=1, size=size))
    merged.sort(key=lambda z: -(min(z["repeats"], 4) + min(18.0, z["size"][0] / z["size"][1]) * 0.16))
    return [
        dict(xy=m["xy"] / z + corner, axes=m["axes"] / z, repeats=m["repeats"]) for m in merged[:30]
    ]


def certain(q, word, cut=0.96, need=7):
    return bool(q and q["word"] == word and q["hits"] >= need and q["score"] >= cut)


def adjacent_ranges(image, p, folder, expired, headings, prior):
    """Look down the normal to a printed range heading. Exclude rated limits."""
    from .face_units import bbox

    answers = []
    for tag, word, cap in headings[:3]:
        if expired():
            return []
        if (
            not certain(word, "RANGE", 0.98)
            or tag["repeats"] < 3
            or not cap
            or cap["role"] != "caption"
            or cap["score"] < 0.975
            or cap["hits"] < 7
        ):
            continue
        u, v = tag["axes"]
        tags = [
            dict(xy=tag["xy"] + off * v, axes=np.array([u * x, v * y]))
            for off in (1.12, 1.3, 1.46, 1.63)
            for x, y in ((0.5, 0.72), (0.59, 0.8), (0.68, 0.82), (0.84, 0.87))
        ]
        reads = rc.read(image, tags, folder, expired)
        if not reads or expired():
            return []
        winners = []
        for z, ans in zip(tags, reads):
            pair = rc.paired([(tag, cap), (z, ans)], p.get("quantity"))
            if pair and rc.compatible_plate(p, ans):
                winners.append((z, ans))
        if len(winners) < 3:
            continue
        if len({(q["unit"], float(q["text"])) for _, q in winners}) != 1:
            return []
        if len({round(np.linalg.norm(z["axes"][0]), 2) for z, _ in winners}) < 2:
            continue
        choice = rc.paired([(tag, cap), *zip(tags, reads), *prior], p.get("quantity"))
        if not choice or expired():
            continue
        z, q, h, role = choice
        if q["unit"] != winners[0][1]["unit"] or float(q["text"]) != float(winners[0][1]["text"]):
            continue
        if not rc.label_pair(tag, z):
            continue
        answers.append(
            (
                q["unit"],
                z,
                dict(
                    heading=bbox(image.shape[1::-1], tag),
                    heading_score=word["score"],
                    heading_role=cap["score"],
                    plate_type=q["role"],
                    matches=len(winners),
                    printed_endpoint=q["text"],
                    unit_score=q["unit_score"],
                    number_score=q["number_score"],
                    confirmation="heading_and_complete_range",
                ),
            )
        )
    return answers


def pounds_lines(image, folder, expired, words):
    """Confirm both parts of a two-line pounds per square inch label."""
    from . import inscriptions as ins, face_units as fu

    upper = [(a, q) for a, q in words if certain(q, "POUNDS_PRESSURE", 0.974)]
    lower = [(a, q) for a, q in words if certain(q, "PER_SQUARE", 0.974)]
    for a, x in upper[:3]:
        for b, y in lower[:3]:
            if expired() or not rc.label_pair(a, b):
                continue
            u, v = a["axes"]
            if abs((b["xy"] - a["xy"]) @ u) > 0.18 * (u @ u):
                continue
            # A little vertical context prevents a missing or clipped superscript.
            ext = [dict(t, axes=t["axes"] * np.array([[1.0], [1.38]])) for t in (a, b)]
            verify = ins.read(image, ext, folder, expired)
            if (
                len(verify) != 2
                or not certain(verify[0], "PRESSURE", 0.95)
                or not certain(verify[1], "PER_INCH", 0.52, 5)
            ):
                continue
            return (
                "psi",
                b,
                dict(
                    heading=fu.bbox(image.shape[1::-1], a),
                    heading_score=x["score"],
                    unit_score=y["score"],
                    confirmation="pounds_per_square_inch",
                ),
            )


def pressure_below(image, folder, expired, heading):
    from . import inscriptions as ins, face_units as fu

    u, v = heading["axes"]
    tags = [
        dict(xy=heading["xy"] + off * v, axes=np.array([sx * u, sy * v]))
        for off in (0.89, 1.07, 1.24, 1.46, 1.7)
        for sx, sy in ((0.29, 0.55), (0.41, 0.68), (0.58, 0.8), (0.8, 0.95))
    ]
    vv = ins.read(image, tags, folder, expired)
    ww = fu.words(image, tags, folder, expired)
    choices = []
    for tag, x, y in zip(tags, vv, ww):
        if not x or x["word"] not in ("psi", "bar", "mbar", "MPa", "kPa"):
            continue
        if not certain(x, x["word"], 0.91) or not certain(y, x["word"], 0.97):
            continue
        choices.append((tag, x, y))
    if len(choices) < 2 or len({x["word"] for _, x, _ in choices}) > 1:
        return
    evidence = read(image, [t for t, _, _ in choices], folder, expired)
    for (tag, x, y), z in zip(choices, evidence):
        if z and z["unit"] == x["unit"] and z["score"] > 0.78 and z["hits"] >= 7:
            return (
                x["unit"],
                tag,
                dict(
                    heading=fu.bbox(image.shape[1::-1], heading),
                    matches=len(choices),
                    unit_score=x["score"],
                    spelling=y["score"],
                    confirmation="printed_unit_below_pressure",
                ),
            )


def same_line(a, b):
    u, v = a["axes"]
    w, h = b["axes"]
    dot = u @ w
    if not 0.68 < dot / (u @ u) < 1.42 or dot < 0.97 * np.linalg.norm(u) * np.linalg.norm(w):
        return False
    d = b["xy"] - a["xy"]
    return abs(d @ v) < 0.53 * (v @ v) and abs(d @ u) < 0.16 * (u @ u)


def long_column(image, tag):
    """Check the three printed words in INCHES OF WATER, including the long prefix."""
    u, v = tag["axes"]
    w, h = np.linalg.norm([u, v], axis=1)
    if w < 70 or w / h < 10:
        return False
    m = np.column_stack([1.14 * u / 200.0, 1.48 * v / 26.0, tag["xy"] - 0.57 * u - 0.74 * v])
    b = cv2.warpAffine(
        image,
        m,
        (200, 26),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    gray = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if b.ndim == 3 else b
    lo, hi = np.percentile(gray, (5, 90))
    if hi - lo < 22:
        return False
    if np.median(gray[[0, -1]]) < 0.5 * (lo + hi):
        gray, lo, hi = 255 - gray, 255 - hi, 255 - lo
    for frac in (0.36, 0.45, 0.56):
        visible = (gray[4:22] < lo + frac * (hi - lo)).sum(0) > 3
        # Broad white spaces should surround a shorter middle word.
        edges = np.flatnonzero(np.diff(np.r_[0, visible, 0]))
        if len(edges) < 8:
            continue
        ends = edges[1:-1].reshape(-1, 2)
        gaps = ends[(ends[:, 1] - ends[:, 0]) >= 6].mean(1)
        if (
            np.any((gaps > 71) & (gaps < 99))
            and np.any((gaps > 106) & (gaps < 130))
            and visible[12:81].sum() >= 27
            and visible[90:114].sum() >= 7
            and visible[127:189].sum() >= 25
        ):
            return True
    return False


def multiword(image, folder, expired, words):
    """Printed words, never a conversion inferred from the instrument type."""
    from . import inscriptions as ins, face_units as fu

    selected = [
        (a, x)
        for a, x in words
        if x
        and x["score"] > 0.93
        and x["hits"] >= 7
        and x["word"]
        in ("RANGE", "PRESS", "mA", "µA", "mV", "bar", "mbar", "MPa", "kPa", "POUNDS_AREA")
    ]
    if not selected or expired():
        return [], []
    tags = [a for a, x in selected]
    first = ins.read(image, tags, folder, expired)
    second = fu.words(image, tags, folder, expired)
    spans = rc.read(image, tags, folder, expired)
    ranges = []
    titles = []
    hits = []
    full = {"mA": "MILLIAMPERES", "mV": "MILLIVOLTS", "µA": "MICROAMPERES"}
    for (a, x), y, z, q in zip(selected, first, second, spans):
        unit = x["unit"]
        if x["word"] == "RANGE":
            ranges.append((a, x, q))
        if certain(x, "PRESS", 0.99) and certain(y, "PRESSURE", 0.965) and a["repeats"] >= 3:
            if not any(same_line(b, a) for b in titles):
                titles.append(a)
        if not unit:
            continue
        w, h = np.linalg.norm(a["axes"], axis=1)
        if unit in full:
            if (
                a.get("letters", 0) < 7
                or w / h < 5.6
                or x["score"] < 0.995
                or not certain(z, full[unit], 0.79, 6)
                or (q and q["role"] == "limit" and q["score"] > 0.74)
            ):
                continue
            hits.append((unit, a, x["score"], z["score"], "complete_electrical_word"))
        elif unit == "psi":
            if x["score"] > 0.987 and certain(y, "lb/in²", 0.983):
                hits.append((unit, a, x["score"], y["score"], "pressure_and_area"))
        elif (
            x["score"] > 0.992
            and certain(y, unit, 0.978)
            and certain(z, unit, 0.98)
            and q
            and q["role"] == "plain"
            and q["score"] > 0.946
            and q["unit"] == unit
            and q["unit_score"] > 0.97
            and q["hits"] >= 7
        ):
            hits.append((unit, a, x["score"], y["score"], "complete_pressure_unit"))
    candidates = []
    for unit, a, score, check, kind in hits:
        agree = [b for name, b, *_ in hits if name == unit and same_line(a, b)]
        if len(agree) < 2 or sum(b["repeats"] for b in agree) < 4:
            continue
        proof = dict(unit_score=score, spelling=check, matches=len(agree), confirmation=kind)
        if kind == "pressure_and_area":
            upper = next((b for b in titles if rc.label_pair(b, a)), None)
            if not upper:
                continue
            proof["heading"] = fu.bbox(image.shape[1::-1], upper)
        candidates.append((unit, a, proof))
    if not candidates:
        for title in titles[:2]:
            if expired():
                return [], []
            extra = pressure_below(image, folder, expired, title)
            if extra:
                candidates.append(extra)
    return candidates, ranges


def supplement(image, p, folder, expired, prior=()):
    from . import field_review as fr, face_units as fu, inscriptions as ins

    if expired() or not ins.allowed(p) or p.get("unit") or not (folder / WEIGHT).is_file():
        return p
    tags = propose(image, p, expired, 60) + wide(image, p, expired)
    if not tags or expired():
        return p
    words = list(zip(tags, read(image, tags, folder, expired)))
    if not words or expired():
        return p
    answers, headings = multiword(image, folder, expired, words)
    if headings:
        answers += adjacent_ranges(image, p, folder, expired, headings, prior)
    lines = pounds_lines(image, folder, expired, words)
    if lines:
        answers.append(lines)
    columns = [(t, q) for t, q in words if certain(q, "INCHES_WATER", 0.89, 8)]
    for t, q in columns:
        if t["repeats"] < 3 or not long_column(image, t):
            continue
        matches = [c for c, z in columns if same_line(t, c)]
        if len(matches) >= 2:
            answers.append(
                (
                    "inH2O",
                    t,
                    dict(
                        unit_score=q["score"],
                        matches=len(matches),
                        confirmation="full_water_column_phrase",
                    ),
                )
            )
    if expired() or len({u for u, t, z in answers}) != 1:
        return p
    unit, tag, proof = max(answers, key=lambda a: a[2]["unit_score"])
    if p.get("quantity") is not None and fr.UNIT_QUANTITY.get(unit) != p["quantity"]:
        return p
    if any(
        q
        and q["unit"]
        and q["unit"] != unit
        and q["score"] > 0.993
        and q["hits"] >= 7
        and q["word"] not in ("A", "V")
        and same_line(tag, t)
        for t, q in words
    ):
        return p
    proof.update(rescaled=False)
    return fr.publish_unit(p, unit, "complete_face_legend", fu.bbox(image.shape[1::-1], tag), proof)
