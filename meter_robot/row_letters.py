"""Map one digit row to symbols in the same local coordinate system.

Units carry a signed SI prefix. The inferred dimension of another row,
a matching digit count and a plausible numeric range cannot justify it.
"""

from collections import Counter, defaultdict
import numpy as np
from .measurement_units import UNIT_QUANTITY
from .instrument_scene import same, valid_box


def point(rect):
    q = np.array(rect)
    return (q[:2] + q[2:]) * 0.5


def inside(row, xy):
    return np.linalg.solve(row["axes"], np.asarray(xy) - row["center"])


def describe(group, wh):
    quad = np.median(np.array([d["poly"] for d in group[:5]]), axis=0)
    dx = (quad[1] - quad[0] + quad[2] - quad[3]) * 0.5
    dy = (quad[2] + quad[3] - quad[1] - quad[0]) * 0.5
    width = float(np.linalg.norm(dx))
    height = float(np.linalg.norm(dy))
    if min(width, height) < 6 or dx[0] * dy[1] - dx[1] * dy[0] < 0.44 * width * height:
        return
    box = np.clip(np.r_[quad.min(0), quad.max(0)] / np.tile(wh, 2), 0, 1).tolist()
    if not valid_box(box):
        return
    return dict(
        axes=np.stack((dx / width, dy / height), 1) * height,
        center=quad.mean(0),
        w=width,
        h=height,
        aspect=width / height,
        box=box,
        quad=quad,
        wh=wh,
        dir=dx / width,
    )


def plausibility(row, rect):
    """Normalized distance of one suffix to the right edge of the number."""
    if not valid_box(rect):
        return
    xy = point(rect) * row["wh"]
    x, y = inside(row, xy)
    gap = x - row["aspect"] * 0.5
    if gap < -0.36 or gap > 1.49 or abs(y) > 1.21:
        return
    return float(0.50 * abs(gap - 0.34) + abs(y) * 0.91)


def marks(row):
    out = []
    for v in row["aux"].get("marks", []):
        b = v["unit_bbox"]
        d = plausibility(row, b)
        if d is None or d > 1.17:
            continue
        w = v["word"]
        if not w in UNIT_QUANTITY:
            continue
        if v["views"] < 2 or v["score"] < 0.705 or v["strong"] < 4:
            continue
        out.append(
            dict(
                code=w,
                rect=b,
                conf=v["score"],
                n=v["views"],
                power=v["strong"],
                cost=d,
                source="active_glyph",
            )
        )
    return out


def labels(row):
    g = row["g"]
    words = row["words"]
    wh = row["wh"]
    table = defaultdict(list)
    for info in words:
        idx = info["i"]
        key = info["slot"]
        d = g[idx][key]
        xy = np.asarray(d["location"])
        x, y = inside(row, xy)
        if abs(y) > 1.85 or abs(x) > 0.5 * row["aspect"] + 2.1:
            continue
        p = np.asarray(d["poly"])
        b = np.clip(np.r_[p.min(0), p.max(0)] / np.tile(wh, 2), 0, 1).tolist()
        if not valid_box(b):
            continue
        local = info["local"]
        outside = abs(x) > 0.5 * row["aspect"] - 0.21 or abs(y) > 0.54
        if not outside:
            continue
        if info["count"] >= 4 and info["share"] >= 0.53 and local not in (None, "_", "#"):
            table[local].append(
                dict(
                    i=idx,
                    box=b,
                    x=float(x),
                    y=float(y),
                    clear=info["verified"] >= 3,
                    grade=info["count"],
                    second=info["word"] == local and info["prob"] > 0.72,
                    confidence=d["confidence"] if d["token"] == local else 0.0,
                    slot=key,
                )
            )
    groups = []
    for word, things in table.items():
        clusters = []
        for o in things:
            hit = next((z for z in clusters if same(z[0]["box"], o["box"])), None)
            if hit is None:
                clusters.append([o])
            elif not any(a["i"] == o["i"] for a in hit):
                hit.append(o)
        for z in clusters:
            v = np.median([o["box"] for o in z], 0).tolist()
            x, y = inside(row, point(v) * wh)
            groups.append(
                dict(
                    code=word,
                    rect=v,
                    n=len(z),
                    clear=sum(o["clear"] for o in z),
                    power=sum(o["grade"] for o in z),
                    second=sum(o["second"] for o in z),
                    agree=sum(o["confidence"] > 0.63 for o in z),
                    right=bool(x > row["aspect"] * 0.5 - 0.24 and abs(y) < 0.72),
                    dx=round(float(x), 3),
                    dy=round(float(y), 3),
                    source="local_imprint",
                )
            )
    return sorted(groups, key=lambda z: -(z["n"] + 0.12 * z["clear"] + 0.05 * z["power"]))


def assign(row, all_rows):
    r = row["e"]["read"] or {}
    votes = Counter(r.get("unit_votes", {}))
    photo = row.get("photo") or {}
    if photo.get("text") == row["text"] and photo.get("support", 0) >= 2:
        # The two versions of the same line OCR are correlated.
        # Use max, never sum, and still require independent local glyphs.
        votes |= Counter(photo.get("unit_votes", {}))
    labels0 = row["letters"]
    state = row["aux"].get("state")
    role = next(
        (
            v
            for v in labels0
            if v["code"] in ("PV", "SV", "SET", "HOLD", "MAX", "MIN", "LIMIT", "OUT", "IN")
            and v["n"] >= 2
            and v["clear"] >= 2
            and v["power"] >= 12
            and abs(v["dy"]) < 0.78
        ),
        None,
    )
    if role:
        row["role"] = role["code"]
    if state:
        row["role"] = state["word"]
    viable = []
    for v in row["marks"]:
        # View under projection, not the y coordinate in the source photo.
        near = any(
            q is not row
            and q["approved"]
            and row["dir"] @ q["dir"] > 0.9
            and any(same(v["rect"], u["rect"]) and u["cost"] < v["cost"] - 0.108 for u in q["marks"])
            for q in all_rows
        )
        if near:
            continue
        u = v["code"]
        linked = any(m["code"] == u and same(m["rect"], v["rect"]) and m["n"] >= 2 for m in labels0)
        rank = 0
        if v["n"] >= 3 and v["conf"] > 0.920 and v["power"] >= 9:
            rank = 4
        elif v["n"] >= 2 and v["conf"] > 0.85 and linked:
            rank = 3
        elif (
            v["n"] >= 3
            and v["conf"] > 0.885
            and v["cost"] < 0.31
            and v["power"] >= 13
            and any(m["code"] == u and same(m["rect"], v["rect"]) for m in labels0)
        ):
            rank = 3
        elif v["n"] >= 3 and v["conf"] > 0.73 and v["power"] >= 6 and v["cost"] < 0.45:
            rank = 2
        if rank:
            viable.append(dict(v, rank=rank))
    for o in labels0:
        code = o["code"]
        if code not in UNIT_QUANTITY or o["n"] < 2 or not o["clear"]:
            continue
        direct = votes[code] if r.get("text") == row["text"] else 0
        other = max([v for k, v in votes.items() if k != code] + [0])
        linked = any(x["code"] == code and same(x["rect"], o["rect"]) for x in viable)
        reason = None
        rank = 0
        if o["right"] and direct >= 6 and direct > 0.86 * other and o["power"] >= 12:
            reason = "row_and_suffix"
            rank = 4
        elif (
            o["clear"] >= 2
            and o["power"] >= 13
            and o["second"] >= 2
            and (o["right"] or abs(o["dy"]) > 0.58)
        ):
            if o["n"] >= 3 or direct > 2 or linked:
                reason = "independent_glyphs"
                rank = 3
        elif (
            o["n"] >= 4
            and o["clear"] >= 3
            and o["power"] >= 28
            and abs(o["dx"]) < row["aspect"] * 0.49
            and 0.57 < abs(o["dy"]) < 0.92
            and o["code"] in ("V", "A")
            and o["n"] >= 0.55 * min(len(row["g"]), 6)
        ):
            reason = "panel_caption"
            rank = 3
        elif (
            o["right"]
            and o["n"] >= 4
            and o["agree"] >= 3
            and o["clear"] >= 3
            and o["power"] >= 29
            and direct >= 3
        ):
            reason = "located_word"
            rank = 3
        if reason:
            viable.append(dict(o, rank=rank, source=reason))
    row["unit"] = None
    if viable:
        viable.sort(key=lambda x: -(x["rank"] + 0.044 * x["n"] + 0.003 * x["power"]))
        best = viable[0]
        c = best["code"]
        for v in viable[1:]:
            if v["code"] == c:
                continue
            if v["code"].endswith(c) and same(v["rect"], best["rect"]) and v["rank"] >= 3:
                best = v
                c = v["code"]
                continue
            if c.endswith(v["code"]) and same(v["rect"], best["rect"]):
                continue
            if v["rank"] >= best["rank"] or (
                UNIT_QUANTITY[v["code"]] == UNIT_QUANTITY[c] and v["rank"] >= 3
            ):
                return
        # A visible small prefix can be separate from its base letter.
        if c in ("A", "V") and any(
            z["code"] in ("µ", "m", "k")
            and z["n"] >= 2
            and z["right"]
            and z["dx"] < row["aspect"] * 0.5 + 0.5
            for z in labels0
        ):
            return
        if any(x != c and x.endswith(c) and v >= max(4, votes[c]) for x, v in votes.items()):
            return
        if best["rank"] >= 3:
            row["unit"] = best
        else:
            row["weak_unit"] = best
