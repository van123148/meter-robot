"""Short/centre-zero scales. Localize the mid-graduation and the live shaft
independently. A midpoint in the photograph is not necessarily a zero.
"""

from collections import Counter
import cv2
import numpy as np
from . import rod_read as rod, shaft_line as line
from .instrument_scene import marker, location, valid_box, same
from .measurement_units import UNIT_QUANTITY, needs_review

WEIGHT = "index_zero.torchscript"
UNITS = ("", "A", "V", "mA", "µA", "mV", "kA", "psi", "bar", "kPa", "MPa")
N = 192
norm = np.linalg.norm
from .optical_inference import load as model


def variants(image, g):
    side = g["side"]
    wh = np.array(image.shape[1::-1])
    sz = np.asarray(g["box"]) * np.tile(wh, 2)
    w, h = sz[2:] - sz[:2]
    gain = np.clip((w / h) ** 0.52, 0.72, 1.32)
    for scale, ang, dx, dy, aspect in [
        (1.0, 0.0, 0.0, 0.0, 1.0),
        (1.14, 6, 0.01, 0.017, gain),
        (0.89, -6.0, -0.019, -0.028, 1.0),
        (0.974, 3.5, 0.037, -0.029, gain),
        (1.195, -2.5, -0.026, 0.058, 1.0),
    ]:
        m = cv2.getRotationMatrix2D((0.0, 0.0), ang, side * scale / N)
        m[0, :2] *= min(1.0, aspect)
        m[1, :2] /= max(1.0, aspect)
        m[:, 2] = g["center"] + [dx * side, dy * side] - m[:, :2] @ [N * 0.5, N * 0.5]
        q = cv2.warpAffine(image, m, (N, N), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=1)
        yield q, m


def extract(net, image, g, expired):
    import torch

    if expired():
        return
    views, mats = zip(*variants(image, g))
    m = np.stack(mats)
    with torch.inference_mode():
        h, v = net(torch.from_numpy(np.stack(views)).permute(0, 3, 1, 2).float().div_(255.0))
        h = h.flatten(2)
        grid = 4 * (torch.arange(N // 4) + 0.5)
        pts = torch.stack(torch.meshgrid(grid, grid, indexing="xy"), 2).reshape(-1, 2)
        best = h.argmax(-1)
        d = (pts[None, None] - pts[best][:, :, None]).square().sum(-1) / 16.0
        xy = ((h - d * 0.067).softmax(2) @ pts).numpy()
        heat = h.softmax(-1).amax(-1).numpy()
        confidence = v[:, :26].sigmoid().numpy()
        units = v[:, 26:37].softmax(1).numpy()
        position = v[:, 37:40].numpy()
    src = xy @ m[:, :, :2].transpose(0, 2, 1) + m[:, None, :, 2]
    med = np.median(src, axis=0)
    delta = np.linalg.norm(src - med, axis=2) / g["side"]
    return dict(
        points=med,
        spread=np.quantile(delta, 0.75, axis=0),
        support=(delta < 0.035).sum(0),
        peak=np.median(heat, axis=0),
        confidence=confidence.mean(0),
        prob=np.median(confidence[:, 15:], axis=0),
        unit=units.mean(0),
        position=np.median(position, axis=0),
        consistency=np.std(position, axis=0),
    )


def consider(g, d, prior):
    good = g["confidence"][1] > 0.52 and g["support"][1] >= 3 and g["spread"][1] < 0.044
    if not good or g["side"] < 46:
        return False
    if prior.get("read_path") == "local_angular_bracket":
        return True
    return (
        sum(
            not t["unit"] and t["support"] >= 3 and t["n"] >= 2 and t["confidence"] > 0.47
            for t in d["rows"]
        )
        >= 2
    )


def observe(image, p, objects, folder, expired):
    net_path = folder / WEIGHT
    if not net_path.is_file() or expired():
        return []
    net = model(net_path)
    records = []
    for j, o in enumerate(objects):
        if expired():
            return []
        g, d = o["g"], o["d"]
        if not consider(g, d, p):
            continue
        row = extract(net, image, g, expired)
        if row:
            records.append(dict(index=j, obs=row))
    return records


def strong_units(d, start, end, unit_required=None):
    labels = []
    L = norm(end - start)
    if L < 16:
        return
    for t in d["rows"]:
        if not t["unit"] or t["support"] < 3 or t.get("n", 0) < 1:
            continue
        q = norm(t["xy"] - (start + end) * 0.5) / L
        if q > 1.19 or t["w"] > 1.42 * L or t["h"] > 0.55 * L:
            continue
        votes = Counter()
        a = t.get("optical") or {}
        b = t.get("imprint") or {}
        if t["confidence"] > 0.68 and t["n"] >= 2 and t.get("multiplier", 1) == 1:
            votes[t["text"]] += 1
        if a.get("strong", 0) >= 2 and a.get("support", 0) >= 4 and a.get("multiplier", 1) == 1:
            votes[a["text"]] += 1
        if b.get("unit_strong", 0) >= 4 and b.get("unit_share", 0) > 0.77 and not b.get("text"):
            votes[b["unit"]] += 1
        if not votes:
            continue
        unit, agreement = votes.most_common(1)[0]
        if agreement < 2 or UNIT_QUANTITY.get(unit) not in ("current", "voltage", "pressure"):
            continue
        if unit_required and unit_required != UNIT_QUANTITY.get(unit):
            continue
        if a.get("strong", 0) < 3 and b.get("unit_strong", 0) < 6:
            continue
        if any(v != unit and UNIT_QUANTITY.get(v) == UNIT_QUANTITY.get(unit) for v in votes):
            continue
        labels.append(
            dict(
                unit=unit,
                votes=agreement,
                xy=t["xy"],
                w=t["w"],
                h=t["h"],
                support=t["support"],
                source="independent_legend_votes",
                weight=agreement + 0.155 * t["support"] + 0.061 * b.get("unit_strong", 0) - 0.51 * q,
            )
        )
    if not labels or len({v["unit"] for v in labels}) != 1:
        return
    return max(labels, key=lambda v: v["weight"])


def valid_axis(g, b):
    x = b["points"][3]
    tip = g["points"][1]
    size = g["side"]
    if b["support"][3] < 3 or b["spread"][3] > 0.027 or b["confidence"][3] < 0.66:
        return False
    if g["spread"][1] > 0.029 or g["support"][1] < 4 or g["confidence"][1] < 0.57:
        return False
    if b["prob"][0] < 0.83 or b["peak"][3] < 0.028:
        return False
    if norm(x - tip) > 0.046 * size:
        return False
    return True


def shaft(image, b, g):
    # Two independently measured points and a fit to the observed ink.
    start, center, end, tip, back = b["points"][:5]
    size = g["side"]
    if not valid_axis(g, b) or b["spread"][4] > 0.045:
        return
    if not 0.105 < norm(tip - back) / size < 0.71:
        return
    vec = (tip - back) / norm(tip - back)
    if vec @ g["field"] < 0.776:
        if vec @ g["field"] < 0.155 or vec @ g["field"] < 0.914 * norm(g["field"]):
            return
        if g["strength"] < 6 or g["support"][1] < 4 or b["spread"][3] > 0.015:
            return
        if norm(g["points"][4] - back) > 0.25 * size:
            return
    if norm(tip - g["points"][4]) < 0.054 * size:
        return
    o = g["points"][0]
    subset = [(tip, tip + 0.46 * (back - tip)), (g["points"][1], g["points"][4])]
    if norm(g["points"][4] - back) < 0.272 * size:
        subset.append((tip, back))
    fits = []
    for h, m in subset:
        if norm(h - m) < 0.059 * size:
            continue
        f = line.fit(image, dict(points=[o, h, h, m], side=size, round=False, signals=[0.5] * 10))
        if not line.supported(f):
            continue
        if f["aligned"] < 0.6 or f["support"] < 0.6:
            continue
        v = f["crossing"] - f["mid"]
        v = v / norm(v)
        if vec @ v < 0.969 or norm(f["crossing"] - tip) > 0.053 * size:
            continue
        fits.append((f, v))
    if not fits:
        return
    f, v = max(fits, key=lambda a: a[0]["score"] + 0.37 * line.strong(a[0]))
    return dict(f=f, ray=v, h=tip, back=back, center=center)


def numeric_marks(d):
    for t in d["rows"]:
        if (
            t["unit"]
            or t["support"] < 3
            or t["spread"] > 0.036
            or not t.get("text")
            or t.get("tick") is None
        ):
            continue
        scores, seen = rod.votes(t)
        for v, q in scores.items():
            if not (q > 1.59 and seen[v] >= 1):
                continue
            yield dict(
                value=v,
                score=q,
                support=seen[v],
                text=t["text"],
                position=t["tick"],
                numeral=t["xy"],
                src=t,
            )


def symmetric_pair(g, b, d, shaft_info):
    if b["prob"][1] < 0.39 or b["spread"][1] > 0.031 or b["support"][1] < 4:
        return
    c = b["points"][1]
    x = b["points"][3]
    R = g["side"]
    origin = g["points"][0]
    z = g["points"][2:4]
    axis = shaft_info["ray"]
    mid = shaft_info["f"]["crossing"]
    normal = axis[::-1] * [-1, 1]
    marks = list(numeric_marks(d))
    pairs = []
    for a in marks:
        if abs(a["value"]) <= 0 or a["score"] < 1.64:
            continue
        for e in marks:
            if a is e or e["value"] != abs(a["value"]) or e["score"] < 1.64:
                continue
            v = e["position"] - a["position"]
            L = norm(v)
            if not max(26, 0.184 * R) < L < 0.91 * R or v[0] < 0.112 * L:
                continue
            if abs(v @ axis) > 0.38 * L:
                continue
            if min(a["support"], e["support"]) < 2 and (
                max(a["support"], e["support"]) < 2
                or max(a["score"], e["score"]) < 4.0
                or min(a["src"]["verified"], e["src"]["verified"]) < 4
            ):
                continue
            if min(a["src"]["verified"], e["src"]["verified"]) < 2 and max(a["support"], e["support"]) < 3:
                continue
            if abs((c - 0.5 * (a["position"] + e["position"])) @ v) > 0.112 * L**2:
                continue
            if norm(c - 0.5 * (a["position"] + e["position"])) > 0.35 * L:
                continue
            if (
                norm(a["position"] - a["numeral"]) > 0.43 * L
                or norm(e["position"] - e["numeral"]) > 0.43 * L
            ):
                continue
            aligned = np.array([min(norm(p - h) for h in z) for p in (a["position"], e["position"])]) / L
            alt = (
                np.array(
                    [min(norm(p - h) for h in b["points"][[0, 2]]) for p in (a["position"], e["position"])]
                )
                / L
            )
            matched = np.minimum(aligned, alt)
            zero = [
                v
                for v in marks
                if v["value"] == 0 and v["score"] > 2.215 and norm(v["position"] - c) < 0.071 * L
            ]
            if not zero and min(a["support"], e["support"]) < 2:
                continue
            direct = max(matched) < 0.194 and min(matched) < 0.096
            if not direct:
                # A symmetric inner pair is usable between printed endpoints.
                if not zero or b["spread"][0] > 0.034 or b["spread"][2] > 0.034:
                    continue
                beta = (b["points"][2] - b["points"][0]) @ v / (L * L)
                if (
                    not 1.52 <= beta < 2.63
                    or abs(v @ (b["points"][0] + b["points"][2] - 2 * c)) > 0.24 * L**2
                ):
                    continue
                if min(a["src"]["verified"], e["src"]["verified"]) < 4:
                    continue
            if norm(x - c) > 0.168 * L:
                continue
            delta = abs((mid - c) @ normal) / L
            if delta > 0.177:
                continue
            agreement = a["score"] + e["score"] - 6 * max(matched)
            pairs.append((agreement, a, e, L, zero, delta))
    return max(pairs, key=lambda a: a[0], default=None)


def envelope(g, a, b, c, wh):
    pts = np.vstack((a, b, c))
    o = (pts.max(0) + pts.min(0)) * 0.5
    span = norm(a - b)
    extent = 0.5 * (pts.max(0) - pts.min(0)) + 0.31 * span
    v = rod.ar.rectangle(o, extent, wh)
    outer = g["box"]
    valid = valid_box(outer) and all(marker(outer, rod.ar.npt(x, wh), 0.068) for x in pts)
    if valid and g["side"] < 2.64 * span:
        return list(outer)
    return v


def reading(g, wh, method, value, main, markers, unit, *, inferred=False, **extra):
    wh = np.array(wh)
    evidence = dict(
        source="independent_index_and_shaft",
        method=method,
        start=rod.ar.npt(main["a"], wh),
        end=rod.ar.npt(main["e"], wh),
        crossing=rod.ar.npt(main["x"], wh),
        back=rod.ar.npt(main["m"], wh),
        views=main["views"],
        inferred=bool(inferred),
        anchors=[
            dict(
                value=float(v["value"]),
                tick=rod.ar.npt(v["position"], wh),
                numeral=rod.ar.npt(v["numeral"], wh),
                support=int(v["support"]),
                text=v["text"],
            )
            for v in markers
        ],
        **extra,
    )
    bbox = envelope(g, main["a"], main["e"], main["m"], wh)
    unit_name = unit and unit["unit"]
    quantity = UNIT_QUANTITY.get(unit_name)
    kind = {"current": "ammeter", "voltage": "voltmeter", "pressure": "pressure_gauge"}.get(
        quantity, "pointer_unspecified"
    )
    raw = [float(t["value"]) for t in markers]
    out = dict(
        kind="pointer",
        status="candidate",
        read_path="measured_index",
        geometry_method=method,
        value=float(value),
        printed_value=float(value),
        unit=unit_name,
        multiplier=1.0,
        quantity=quantity,
        instrument_type=kind,
        instrument_type_source="printed_legend" if unit else "index_geometry",
        bbox=bbox,
        anchor_values=raw,
        observed_scale_interval=[min([value] + raw), max([value] + raw)],
        tip_xy_normalized=evidence["crossing"],
        index_evidence=evidence,
        alarm=None,
        acceptance_passed=False,
        experimental=True,
        confidence=None,
        confidence_calibrated=False,
        review_required=True,
        estimate_only=True,
        measurements=[],
        optical_only=True,
        reading_basis="with_unit" if unit else "numeric_only",
    )
    if unit:
        out.update(
            unit_evidence=unit.get("source", "independent_legend_votes"),
            unit_bbox=rod.ar.rectangle(unit["xy"], 0.5 * np.array([unit["w"], unit["h"]]), wh),
        )
    return out


def main(a, e, f, b):
    return dict(a=a, e=e, x=f["h"], m=f["back"], views=int(b["support"][3]))


def direct_zero(d, b, center, L):
    return [
        r
        for r in numeric_marks(d)
        if r["value"] == 0
        and r["score"] > 3.4
        and r["support"] >= 2
        and norm(r["position"] - center) < 0.113 * L
    ]


def matched_suffix(d):
    # Incomplete apparent charge symbol or a type name without an SI symbol
    # is insufficient to assign A, mA or µA.
    return any(
        q["unit"]
        and q["n"] >= 2
        and q["support"] >= 3
        and q["confidence"] > 0.52
        and UNIT_QUANTITY.get(q["text"]) == "current"
        for q in d["rows"]
    )


def unlabeled_outer(g, b, d, fit):
    a, c, e = map(np.asarray, b["points"][:3])
    L = norm(a - e)
    if min(b["support"][:3]) < 4 or max(b["spread"][:3]) > 0.019 or L < 0.322 * g["side"]:
        return
    if b["prob"][1] < 0.90 or b["prob"][0] < 0.93 or b["consistency"][0] > 0.084:
        return
    if (
        norm(c - fit["h"]) > 0.028 * L
        or abs((fit["f"]["crossing"] - c) @ (fit["ray"][::-1] * np.array([-1, 1]))) > 0.038 * L
    ):
        return
    if not (line.strong(fit["f"]) and abs(b["position"][0]) < 0.12):
        return
    if max(min(norm(p - q) for q in g["points"][2:4]) for p in (a, e)) > 0.121 * L:
        return
    names = [t for t in numeric_marks(d) if t["support"] >= 2 and t["score"] >= 5.0]
    zero = direct_zero(d, b, c, L)
    if not zero:
        return
    for va in names:
        if va["value"] <= 0 or norm(va["numeral"] - a) > 0.29 * L:
            continue
        for vb in names:
            if va["value"] != vb["value"] or norm(vb["numeral"] - e) > 0.29 * L:
                continue
            if norm((va["numeral"] - a) - (vb["numeral"] - e)) > 0.112 * L:
                continue
            return (
                va["score"] + vb["score"],
                dict(va, position=a),
                dict(vb, position=e),
                L,
                zero,
                norm(c - fit["h"]) / L,
            )


def neutral(image, g, d, b, f):
    if not f:
        return
    pair = symmetric_pair(g, b, d, f) or unlabeled_outer(g, b, d, f)
    if not pair:
        return
    confidence, a, e, L, zero, error = pair
    u = strong_units(d, a["position"], e["position"], "current")
    if not zero:
        if not u or u["votes"] < 2 or min(a["score"], e["score"]) < 4.0 or b["prob"][1] < 0.468:
            return
        if norm(f["h"] - f["center"]) > 0.028 * L or error > 0.029:
            return
        if not line.strong(f["f"]) or min(a["src"]["verified"], e["src"]["verified"]) < 4:
            return
    elif not u:
        if max(a["score"], e["score"]) < 5.0 or min(e["support"], a["support"]) < 2:
            return
        if b["prob"][1] < 0.52 or max(z["score"] for z in zero) < 3.9:
            return
    if not 0.056 * g["side"] < norm(f["h"] - f["back"]):
        return
    if error > 0.043 or norm(f["h"] - f["center"]) > 0.047 * L:
        return
    if abs(b["position"][0]) > 0.255 or b["consistency"][0] > 0.148:
        return
    if not line.strong(f["f"]) and (f["f"]["support"] < 0.74 or f["f"]["contrast"] < 18):
        return
    # The two values may be unsigned magnitudes. Do not assign a sign to
    # a deflected shaft merely from symmetry or guess the positive side.
    used = [a] + ([max(zero, key=lambda z: z["score"])] if zero else []) + [e]
    return reading(
        g,
        image.shape[1::-1],
        "symmetric_neutral_contact",
        0.0,
        main(a["position"], e["position"], f, b),
        used,
        u,
        inferred=not bool(zero),
        center=rod.ar.npt(f["center"], image.shape[1::-1]),
        neutral_offset=round(float(error), 4),
        symmetric_magnitudes=True,
        shaft_ink=f["f"]["ink"],
    )


def outside_domain(r, q, objects, wh):
    """A large candidate on a different mechanism needs its own type and units."""
    other = r.get("observed_unit")
    if not location(r) or not location(q):
        return False
    if same(location(r), location(q)) or marker(location(q), r.get("tip_xy_normalized"), 0.04):
        return False
    if UNIT_QUANTITY.get(other) == "speed" and r.get("quantity") == "pressure":
        return True
    if r.get("unit") or r.get("quantity"):
        return False
    for obj in objects:
        g, d = obj["g"], obj["d"]
        if not same(location(r), g["box"]):
            continue
        for v in d["rows"]:
            if not v.get("unit") or v["support"] < 4:
                continue
            t = v.get("optical") or {}
            if (
                UNIT_QUANTITY.get(v["text"]) == "speed"
                and t.get("text") == v["text"]
                and t.get("support", 0) >= 4
            ):
                if marker(location(r), rod.ar.npt(v["xy"], wh), 0.0):
                    return True
    return False


def propose(image, g, d, b, folder, expired):
    f = shaft(image, b, g)
    return neutral(image, g, d, b, f)


def merge(image, p, objects, records, folder, expired):
    if not rod.possible(p) or p.get("unresolved_windows") or p.get("reacquire_recommended") or expired():
        return p
    wh = np.array(image.shape[1::-1])
    rows = list(rod.prior_readings(p))
    if not rows and p.get("kind") == "pointer" and p.get("value") is not None:
        rows = [p]
    if not rows and p.get("status") != "unreadable":
        return p
    if any(
        v.get("kind") != "pointer" or not rod.ar.eligible(v) or v.get("multiplier", 1.0) != 1.0
        for v in rows
    ):
        return p
    offers = []
    for t in records:
        if expired():
            return p
        g, d = objects[t["index"]]["g"], objects[t["index"]]["d"]
        z = propose(image, g, d, t["obs"], folder, expired)
        if z:
            offers.append(z)
    if not offers or expired():
        return p

    def quality(x):
        e = x["index_evidence"]
        return (
            x.get("unit") is not None,
            not e["inferred"],
            len(e["anchors"]),
            -e.get("neutral_offset", 0.05),
            e["views"],
        )

    candidates = []
    for q in sorted(offers, key=quality, reverse=True):
        other = [v for v in offers if v is not q and same(location(v), location(q))]
        if any(v.get("unit") and q.get("unit") and v["unit"] != q["unit"] for v in other):
            continue
        if any(
            abs(v["value"] - q["value"]) > 0.02 * max(0.001, max(map(abs, q["anchor_values"])))
            for v in other
        ):
            continue
        if any(same(location(v), location(q)) for v in candidates):
            continue
        candidates.append(q)
    result = list(rows)
    extras = []
    for q in candidates:
        e = q["index_evidence"]
        hits = [
            i
            for i, v in enumerate(result)
            if same(location(q), location(v)) or marker(location(v), e["crossing"], 0.0)
        ]
        if len(hits) > 1:
            continue
        if not hits:
            if rows and not q.get("unit"):
                continue
            if rows and any(not valid_box(location(t)) for t in rows):
                continue
            if p.get("channels") and not any(same(location(q), v.get("bbox")) for v in p["channels"]):
                continue
            if result and not any(outside_domain(r, q, objects, wh) for r in result) and e["inferred"]:
                continue
            if (
                p.get("kind") in ("digital", "unknown")
                and not q.get("unit")
                and (e["inferred"] or len(e["anchors"]) < 3 or e.get("neutral_offset", 1.0) > 0.027)
            ):
                continue
            for r in result[:]:
                if outside_domain(r, q, objects, wh):
                    extras.append(
                        dict(
                            role="unresolved_instrument",
                            bbox=location(r),
                            reason="conflicting_speedometer_scale",
                            previous_path=r.get("read_path"),
                        )
                    )
                    result.remove(r)
            result.append(q)
            continue
        i = hits[0]
        v = result[i]
        if needs_review(v) or not q.get("unit") or v.get("unit") and q["unit"] != v["unit"]:
            continue
        path = v.get("read_path")
        if (
            path == "local_angular_bracket"
            and e["method"] == "symmetric_neutral_contact"
            and not e["inferred"]
        ):
            if not any(v["value"] != 0.0 and t["value"] == 0 and t["support"] >= 2 for t in e["anchors"]):
                continue
        elif (
            not v.get("unit")
            and e["method"] == "symmetric_neutral_contact"
            and not e["inferred"]
            and v.get("value") == q["value"]
        ):
            if not marker(location(q), v.get("tip_xy_normalized"), 0.04):
                continue
        else:
            continue
        e.update(previous_path=path, previous_value=v["value"], previous_unit=v.get("unit"))
        result[i] = q
    if len(rows) == len(result) and all(x is y for x, y in zip(rows, result)):
        return p
    out = rod.result_pack(p, result, extras)
    pending = [
        v for v in p.get("channels") or [] if not any(same(v.get("bbox"), location(t)) for t in result)
    ]
    pending += extras
    if pending:
        out.update(
            unresolved_windows=pending,
            scene_incomplete=True,
            reacquire_recommended=True,
            estimate_only=True,
            review_required=True,
            optical_only=True,
            measurements=[],
            acceptance_passed=False,
            alarm=None,
        )
    return out
