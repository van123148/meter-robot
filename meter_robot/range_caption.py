"""Read complete physical range plates separately from limits and part numbers.

The recognizer decodes the role, SI prefix and up to four character positions.
A classifier alone never sets the reading or chooses a connection.
"""

from pathlib import Path
import cv2
import numpy as np

from . import dial_landmarks as dl

TOKENS = "0123456789."
UNITS = "? A V mA mV kA kV µA µV W kW Hz Ω kΩ MPa kPa bar rpm".split()
ROLES = "other endpoint span limit plain caption".split()
WEIGHT = "range_caption.torchscript"


def crops(image, tag):
    u, v = np.array(tag["axes"], float)
    xy = np.asarray(tag["xy"], float)
    w, h = np.linalg.norm([u, v], axis=1)
    if not (
        np.isfinite([u, v, xy]).all()
        and w >= 7
        and h >= 3.8
        and 0.45 < w / h < 14
        and u[0] * v[1] - u[1] * v[0] > 0.69 * w * h
    ):
        return
    for sx, sy, dx, dy in (
        (1.20, 1.31, 0.0, 0.0),
        (1.34, 1.48, 0.0, 0.0),
        (1.52, 1.60, 0.0, 0.0),
        (1.78, 1.86, 0.0, 0.0),
        (1.53, 1.58, -0.057, 0.0),
        (1.53, 1.58, 0.057, 0.0),
        (1.29, 1.42, 0.0, -0.07),
        (1.29, 1.42, 0.0, 0.07),
    ):
        start = xy + (dx - 0.5 * sx) * u + (dy - 0.5 * sy) * v
        mat = np.column_stack((sx / 112 * u, sy / 40 * v, start))
        chip = cv2.warpAffine(
            image,
            mat,
            (112, 40),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        gray = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY) if chip.ndim == 3 else chip
        lo, hi = np.percentile(gray, (3, 96))
        if hi - lo < 11:
            continue
        light = np.median(np.r_[gray[1], gray[-2], gray[:, 1], gray[:, -2]]) > 0.5 * (lo + hi)
        z = np.clip(255.0 * (gray.astype("f") - lo) / (hi - lo), 0.0, 255.0)
        yield np.uint8(255.0 - z if light else z)


def numeral(chars):
    chars = list(chars)
    if len(TOKENS) in chars:
        i = chars.index(len(TOKENS))
        if any(t != len(TOKENS) for t in chars[i:]):
            return
        chars = chars[:i]
    s = "".join(TOKENS[i] for i in chars)
    if not s or s.endswith(".") or s.count(".") > 1 or float(s) <= 0:
        return
    return s


def summarize(roles, units, char):
    if len(roles) < 3:
        return
    means = roles.mean(0), units.mean(0), char.mean(0)
    c = means[0].argmax()
    u = means[1].argmax()
    indices = means[2].argmax(1)
    text = numeral(indices) if c in (1, 2, 3) else None
    matches = roles.argmax(1) == c
    if c in (1, 2, 3, 4):
        matches &= units.argmax(1) == u
    glyphs = np.all(char.argmax(2) == indices, axis=1)
    return dict(
        role=ROLES[c],
        score=round(float(means[0][c]), 4),
        unit=UNITS[u] if u and c in (1, 2, 3, 4) else None,
        unit_score=round(float(means[1][u]), 4),
        views=len(matches),
        hits=int(matches.sum()),
        text=text,
        complete=int((matches & glyphs).sum()),
        number_score=round(float(np.min(means[2].max(1))), 4),
        limit_score=round(float(means[0][3]), 4),
    )


def read(image, tags, folder, expired):
    import torch

    path = Path(folder) / WEIGHT
    if not path.is_file() or expired():
        return []
    arrays = []
    at = [0]
    for tag in tags:
        if expired():
            return []
        arrays.extend(crops(image, tag))
        at.append(len(arrays))
    if not arrays:
        return [None] * len(tags)
    net = dl.load(path, "cpu")
    groups = []
    with torch.inference_mode():
        for l in range(0, len(arrays), 48):
            if expired():
                return []
            inp = torch.from_numpy(np.stack(arrays[l : l + 48])).float().unsqueeze(1) / 255.0
            groups.append([head.softmax(-1).cpu().numpy() for head in net(inp)])
    probs = [np.concatenate(g) for g in zip(*groups)]
    return [summarize(*(t[i:j] for t in probs)) for i, j in zip(at, at[1:])]


def label_pair(heading, line):
    """A range heading and the next line must have compatible baselines."""
    a, b = heading["axes"]
    c, d = line["axes"]
    u, v = np.linalg.norm([a, b], axis=1)
    w, h = np.linalg.norm([c, d], axis=1)
    if (
        min(u, v, w, h) < 4
        or not 0.23 < w / u < 1.80
        or not 0.43 < h / v < 1.73
        or np.dot(a, c) < 0.949 * u * w
    ):
        return False
    pos = np.asarray(line["xy"]) - heading["xy"]
    return abs(np.dot(pos, a / u)) < 0.38 * max(u, w) and 0.87 < np.dot(pos, b / v) / v < 2.3


def paired(entries, quantity=None):
    from .field_review import UNIT_QUANTITY

    noticed = []
    for tag, q in entries:
        if (
            not q
            or q["role"] != "span"
            or q["score"] < 0.94
            or q["unit_score"] < 0.96
            or q["hits"] < 7
            or q["number_score"] < 0.84
            or q["complete"] < 7
            or not q["text"]
            or q["limit_score"] > 0.02
            or q["unit"] not in UNIT_QUANTITY
        ):
            continue
        captions = [
            (t, role)
            for t, role in entries
            if role
            and role["role"] == "caption"
            and role["hits"] >= 7
            and role["score"] > 0.96
            and label_pair(t, tag)
        ]
        if not captions:
            continue
        title, head = max(captions, key=lambda t: t[1]["score"])
        noticed.append((tag, q, title, head))
    if not noticed:
        return
    if len({(q["unit"], float(q["text"])) for _, q, _, _ in noticed}) != 1:
        return
    tag, q, title, head = max(noticed, key=lambda t: t[1]["score"] * t[1]["unit_score"] * t[3]["score"])
    if quantity is not None and UNIT_QUANTITY[q["unit"]] != quantity:
        return
    # A cropped reading of the same line omitting its leading 0- is allowed;
    # a different unit within this caption or a longer limit phrase is not.
    for x, a in entries:
        if not a or a["hits"] < 6 or a["score"] < 0.84 or a["role"] == "caption":
            continue
        if np.linalg.norm(np.linalg.solve(tag["axes"].T, x["xy"] - tag["xy"])) < 0.56:
            if a["role"] == "limit" or (
                a["unit"] and a["unit"] != q["unit"] and a["unit_score"] > 0.94
            ):
                return
    return tag, q, title, head


def _printed(reader, image, p):
    from . import field_review as fr, face_units as fu, inscriptions as ins

    if (
        not ins.allowed(p)
        or p.get("unit")
        or reader._over_budget()
        or getattr(reader, "target_quantity", None) is not None
    ):
        return p
    folder = reader.root / "models"
    if not (folder / WEIGHT).is_file():
        return p
    tags = ins.proposals(image, p, reader._over_budget, 120)
    readings = read(image, tags, folder, reader._over_budget)
    if reader._over_budget():
        return p
    pair = paired(list(zip(tags, readings)), p.get("quantity"))
    if not pair:
        from .whole_legend import supplement

        return supplement(image, p, folder, reader._over_budget, list(zip(tags, readings)))
    tag, q, title, head = pair
    if not compatible_plate(p, q):
        return p
    # This identifies the dimension printed on the instrument, not the
    # selected range, transfer factor, full-scale graduation or alarm value.
    checks = dict(
        heading=fu.bbox(image.shape[1::-1], title),
        heading_score=head["score"],
        plate_type=q["role"],
        views=q["views"],
        matches=q["hits"],
        printed_endpoint=q["text"],
        unit_score=q["unit_score"],
        rescaled=False,
    )
    return fr.publish_unit(
        p, q["unit"], "printed_range_with_heading", fu.bbox(image.shape[1::-1], tag), checks
    )


def review(reader, image, p):
    """Read the full printed range before trying a detached unit at the rim."""
    from . import margin_legend

    q = _printed(reader, image, p)
    if not q.get("unit"):
        q = dim_range(reader, image, q)
    return margin_legend.review(reader, image, q)


def compatible_plate(p, q):
    """Do not label a measured dial whose visible graduations exceed the plate."""
    try:
        limit = float(q["text"])
        values = [float(p["value"]), *(float(v) for v in (p.get("anchor_values") or []))]
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return bool(
        np.isfinite(limit)
        and limit > 0
        and np.isfinite(values).all()
        and max(map(abs, values)) <= 1.035 * limit
    )


def low_light_votes(tags, heading, readings, p):
    """Require repeated complete span readings on raw and brightened pixels."""
    chosen = None
    best = []
    for batch in readings:
        if len(batch) != len(tags):
            return
        good = []
        for t, q in zip(tags, batch):
            if not q or not label_pair(heading, t):
                continue
            if q["role"] == "limit" and q["score"] > 0.94 and q["hits"] >= 7:
                return
            if (
                q["role"] != "span"
                or q["score"] < 0.76
                or not q["unit"]
                or q["unit_score"] < 0.76
                or q["hits"] < 6
            ):
                continue
            if chosen and q["unit"] != chosen[0]:
                return
            if (
                q["score"] < 0.90
                or q["unit_score"] < 0.90
                or q["hits"] < 7
                or q["limit_score"] > 0.04
                or q["number_score"] < 0.74
                or q["complete"] < 6
                or not q["text"]
                or not compatible_plate(p, q)
            ):
                continue
            key = (q["unit"], float(q["text"]))
            if chosen and key != chosen:
                return
            chosen = key
            good.append((t, q))
        if len(good) < 3 or len({round(np.linalg.norm(t["axes"][0]), 2) for t, q in good}) < 2:
            return
        best.extend(good)
    if len(readings) != 2 or not chosen:
        return
    if any(
        q
        and q["role"] == "span"
        and q["score"] > 0.8
        and q["unit_score"] > 0.8
        and q["unit"]
        and q["unit"] != chosen[0]
        for batch in readings
        for q in batch
    ):
        return
    t, q = max(best, key=lambda item: item[1]["number_score"] * item[1]["unit_score"])
    return t, q, len(best)


def dim_range(reader, image, p):
    """Use local contrast only to propose a plate. The unmodified image
    must independently support the exact same unit and endpoint.
    """
    from . import whole_legend as wl, inscriptions as ins, face_units as fu, field_review as fr

    expired = reader._over_budget
    folder = reader.root / "models"
    if (
        p.get("unit")
        or expired()
        or not ins.allowed(p)
        or getattr(reader, "target_quantity", None) is not None
        or not (folder / WEIGHT).is_file()
        or not (folder / wl.WEIGHT).is_file()
    ):
        return p
    zone = ins.box(image, p)
    if not zone:
        return p
    gray, _, _ = zone
    if min(gray.shape) < 120 or image.size > 3 * 4400000:
        return p
    mid, upper = np.percentile(gray, (50, 92))
    if mid > 71 or upper > 141 or upper - mid < 11:
        return p
    local = cv2.createCLAHE(3.8, (9, 9)).apply(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    enhanced = cv2.cvtColor(local, cv2.COLOR_GRAY2BGR)
    rows = wl.propose(enhanced, p, expired, 108)
    if not rows or expired():
        return p
    heads = [
        (t, q)
        for t, q in zip(rows, wl.read(enhanced, rows, folder, expired))
        if t["repeats"] >= 2 and wl.certain(q, "RANGE", 0.95, 8)
    ]
    candidates = []
    if len(heads) > 6:
        return p
    for h, word in heads:
        if expired():
            return p
        names = read(enhanced, [h], folder, expired)
        if not names:
            continue
        name = names[0]
        if (
            not name
            or name["role"] != "caption"
            or name["score"] < 0.94
            or name["hits"] < 8
            or name["limit_score"] > 0.04
        ):
            continue
        u, v = h["axes"]
        tags = [
            dict(xy=h["xy"] + sx * u + sy * v, axes=np.array([u * alpha, v * beta]))
            for sx in (0.0, 0.05, -0.05)
            for sy in (1.2, 1.39, 1.58, 1.77, 1.95)
            for alpha, beta in (
                (0.50, 0.98),
                (0.55, 1.1),
                (0.60, 1.12),
                (0.67, 1.25),
                (0.71, 1.25),
                (0.72, 1.4),
            )
        ]
        readings = [read(img, tags, folder, expired) for img in (image, enhanced)]
        pair = low_light_votes(tags, h, readings, p)
        if pair:
            candidates.append((pair, h, word, name))
    if expired() or len({(q["unit"], q["text"]) for (_, q, _), _, _, _ in candidates}) != 1:
        return p
    (t, q, n), heading, word, name = max(candidates, key=lambda z: z[0][1]["unit_score"])
    unit = q["unit"]
    if p.get("quantity") and fr.UNIT_QUANTITY.get(unit) != p["quantity"]:
        return p
    proof = dict(
        heading=fu.bbox(image.shape[1::-1], heading),
        heading_score=word["score"],
        heading_role=name["score"],
        confirmation="raw_and_enhanced_range_plate",
        matches=n,
        unit_score=q["unit_score"],
        printed_endpoint=q["text"],
        rescaled=False,
    )
    return fr.publish_unit(p, unit, "low_light_range_plate", fu.bbox(image.shape[1::-1], t), proof)
