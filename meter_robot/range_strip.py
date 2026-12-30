"""Read a separate electrical range strip attached below a moving-coil window.
Match it to one dial using geometry. A nominal range is optical evidence
only, and must never supersede a configured or wired range.
"""

import math
import cv2
import numpy as np
from . import imprint, range_caption
from .measurement_units import UNIT_QUANTITY


def plates(image, box):
    wh = np.asarray(image.shape[1::-1])
    a, b, c, d = np.array(box) * np.tile(wh, 2)
    w = c - a
    h = d - b
    if w < 97 or h < 46 or h / w > 1.62 or d > wh[1] - 0.057 * w:
        return
    x = max(0, int(a - 0.13 * w))
    y = max(0, int(d - 0.068 * h))
    crop = image[y : int(d + 0.66 * w), x : int(c + 0.13 * w)]
    if min(crop.shape[:2]) < 14:
        return
    f = min(1.0, 568 / w)
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if f < 1:
        g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(g, [12, 93])
    if hi - lo < 40:
        return
    seen = []
    for frac in [0.41, 0.64, 0.29, 0.81]:
        bw = cv2.threshold(g, lo + frac * (hi - lo), 255, 0)[1]
        for contour in cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if len(contour) < 4:
                continue
            (u, v), (width, height), ang = cv2.minAreaRect(contour)
            if width < height:
                width, height, ang = height, width, ang + 90
            ang = (ang + 90) % 180 - 90
            if not (
                0.4 * w * f < width < 1.025 * w * f
                and height > 8
                and 3.7 * height < width < 17.5 * height
                and abs(ang) < 29
                and cv2.contourArea(contour) > 0.734 * width * height
            ):
                continue
            m = np.array([u / f + x, v / f + y])
            width /= f
            height /= f
            if abs(m[0] - (a + c) * 0.5) > 0.205 * w or m[1] < d + 0.03 * w:
                continue
            if any(
                np.linalg.norm(m - p) < 0.31 * height and 0.8 < length / width < 1.25 for p, length in seen
            ):
                continue
            dir = np.array([math.cos(math.radians(ang)), math.sin(math.radians(ang))])
            perp = dir[::-1] * [-1, 1]
            seen.append((m, width))
            yield m, dir * width, perp * height
            if len(seen) >= 4:
                return


def dark_labels(image, plate):
    m, dx, dy = plate
    H = 52
    W = int(np.linalg.norm(dx) / np.linalg.norm(dy) * H)
    M = np.column_stack([dx / W, dy / H])
    mat = np.column_stack([M, m - 0.5 * (dx + dy)])
    tile = cv2.warpAffine(image, mat, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    dark, light = np.percentile(gray, [5, 80])
    if light < 96 or light - dark < 21:
        return
    parts = []
    for frac in [0.54, 0.34]:
        mask = (gray < dark + (light - dark) * frac).astype("B")
        _, _, cc, _ = cv2.connectedComponentsWithStats(mask)
        parts = []
        for x, y, w, h, size in cc[1:]:
            if (
                y < 1
                or y + h >= H
                or x < 0.45 * W
                or not (9 < h < 0.87 * H and 0.038 * H < w < 1.28 * H and size > 27)
            ):
                continue
            parts.append([x, y, x + w, y + h])
        parts.sort()
        if 2 <= len(parts) <= 9:
            break
    if not 2 <= len(parts) <= 9:
        return
    groups = []
    heights = np.array([d - b for a, b, c, d in parts])
    h = np.percentile(heights, 70)
    for a, b, c, d in parts:
        if not groups or a - groups[-1][2] > 0.92 * h:
            groups.append([a, b, c, d])
        else:
            prev = groups[-1]
            groups[-1] = [min(prev[0], a), min(prev[1], b), max(prev[2], c), max(prev[3], d)]
    for x, y, u, v in groups:
        if not (
            1.21 * h < u - x < min(6.2 * h, 0.435 * W) and 0.3 * H < v - y < 0.91 * H and u > 0.817 * W
        ):
            continue
        xy = mat @ [(x + u) / 2, (y + v) / 2, 1.0]
        yield imprint.word(xy, (u - x) * M[:, 0], (v - y) * M[:, 1])


def guesses(image, box, folder, expired):
    weight = folder / imprint.WEIGHT
    if not weight.is_file() or expired():
        return []
    tags = [t for plate in plates(image, box) for t in dark_labels(image, plate)]
    if not tags or expired():
        return []
    a = imprint.recognize(imprint.load(weight), image, tags, expired, True)
    b = range_caption.read(image, [dict(xy=tag[0], axes=tag[1:]) for tag in tags], folder, expired)
    return [(tag.tolist(), c, r) for tag, c, r in zip(tags, a, b)]


def bare(r):
    a = r.get("anchor_values") or []
    if r.get("kind") != "pointer" or r.get("unit") or r.get("value") is None or not r.get("bbox"):
        return False
    if len(a) < 3 or r.get("multiplier", 1) != 1 or min(a) != 0 or max(a) <= 0:
        return False
    if r.get("geometry_method") in ("printed_centre_zero", "physical_stop_progression"):
        return False
    return (r.get("graduation_evidence") or r.get("arc_evidence")) and not any(
        r.get(k)
        for k in (
            "selector_evidence",
            "terminal_range",
            "active_terminal",
            "range_override",
            "input_ports",
            "configured_range",
            "range_strip",
            "multirange_evidence",
            "scale_selection_uncertain",
            "unit_conflict",
        )
    )


def decision(r, tags, wh):
    if not bare(r):
        return
    a = np.unique(np.asarray(r["anchor_values"], float))
    if len(a) < 3:
        return
    step = np.diff(a)
    if np.min(step) < 0.77 * np.max(step):
        return
    h = max(a)
    marks = (r.get("graduation_evidence") or {}).get("anchors") or []
    if marks and not any(t["value"] == h and t.get("ocr_votes", 0) >= 2 for t in marks):
        return
    good = {}
    for region, c, s in tags:
        if (
            not c
            or not s
            or c["kind"] not in UNIT_QUANTITY
            or UNIT_QUANTITY[c["kind"]] not in ("voltage", "current")
        ):
            continue
        if not c.get("text") or not s.get("text") or s.get("role") not in ("span", "endpoint"):
            continue
        if c["kind"] != s["unit"] or float(c["text"]) != float(s["text"]) or c["unit"] != c["kind"]:
            continue
        if c["strong"] < 4 or c["support"] < 6 or c["share"] < 0.87 or c["confidence"] < 0.914:
            continue
        if s["complete"] < 5 or min(s["unit_score"], s["score"]) < 0.9 or s["number_score"] < 0.65:
            continue
        cap = float(c["text"])
        if not cap > 0:
            continue
        factor = cap / h
        if not 0.0009999 <= factor <= 1000 or abs(math.log10(factor) - round(math.log10(factor))) > 0.00002:
            continue
        x, u, v = np.asarray(region)
        poly = np.array(
            [x - u * 0.5 - v * 0.5, x + u * 0.5 - v * 0.5, x + u * 0.5 + v * 0.5, x - u * 0.5 + v * 0.5]
        )
        good[c["kind"], cap] = dict(
            region=np.clip(poly / wh, 0, 1).tolist(),
            text=c["text"],
            unit=c["kind"],
            imprint_support=c["support"],
            caption_support=s["complete"],
            full_mark=float(h),
            multiplier=round(float(factor), 8),
        )
    if len(good) == 1:
        return next(iter(good.values()))


def apply(r, tags, wh):
    found = decision(r, tags, wh)
    if not found:
        return r
    unit = found["unit"]
    display = r["value"]
    power = found["multiplier"]
    q = UNIT_QUANTITY[unit]
    typ = "ammeter" if q == "current" else "voltmeter"
    return dict(
        r,
        printed_value=display,
        multiplier=power,
        value=float(display * power),
        unit=unit,
        quantity=q,
        instrument_type=typ,
        instrument_type_source="separate_range_strip",
        reading_basis="with_unit",
        unit_evidence="separate_range_strip",
        range_strip=found,
        review_required=True,
        optical_only=True,
        acceptance_passed=False,
        confidence_calibrated=False,
        alarm=None,
        estimate_only=True,
        confidence=None,
    )


def evidence_for_face(r, geometry, wh):
    """Test an integer OCR sequence against an independently visible end.
    Keep the old sub-tick interpolation. Only change scale if the glyphs,
    terminal position and the inferred number of major intervals coincide.
    """
    unit = r.get("unit")
    if r.get("kind") != "pointer" or r.get("read_path") not in (
        "joint_shaft_scale",
        "measured_minor_graduations",
    ):
        return
    if (
        UNIT_QUANTITY.get(unit) not in ("voltage", "current")
        or r.get("multiplier", 1) != 1
        or r.get("value") is None
    ):
        return
    if (
        r["value"] <= 0
        or not r.get("anchor_values")
        or not r.get("bbox")
        or r.get("range_strip")
        or r.get("graduation_decimal")
    ):
        return
    e = r.get("graduation_evidence") or {}
    a = sorted(e.get("anchors") or [], key=lambda t: t["value"])
    if (
        len(a) < 4
        or a[0]["value"] != 0
        or not all(t["value"] == int(t["value"]) and t.get("tick") for t in a)
    ):
        return
    if e.get("separate_red_marker") or e.get("shaft_support", 0) < 0.58:
        return
    values = np.array([t["value"] for t in a])
    step = np.min(np.diff(values))
    if step <= 0 or values[-1] > 99 or np.any(np.diff(values) > 2.01 * step) or np.any(values % step):
        return
    if r["value"] > values[-1] or any(
        r.get(k)
        for k in (
            "active_terminal",
            "terminal_range",
            "configured_range",
            "input_ports",
            "selector_evidence",
            "multirange_evidence",
        )
    ):
        return
    tick = np.array([t["tick"] for t in a]) * wh
    spacing = np.linalg.norm(np.diff(tick, axis=0), axis=1) * step / np.diff(values)
    avg = np.median(spacing)
    if avg < 10 or min(spacing) < 0.66 * avg or max(spacing) > 1.44 * avg:
        return
    for obj in geometry:
        g = obj["g"]
        d = obj["d"]
        f = np.asarray(g["points"], float)
        if g["round"] or np.linalg.norm(f[4] - tick[0]) > 0.26 * avg:
            continue
        probe = lambda z: np.linalg.norm(np.asarray(z) - f[5])
        end = d["marks"][3]
        if not end or probe(end["xy"]) > 0.23 * avg:
            continue
        sep = np.linalg.norm(f[5] - tick[-1]) / avg
        n = round(sep)
        if n < 1 or n > 4 or abs(sep - n) > 0.29:
            continue
        if np.dot(f[5] - tick[-1], tick[-1] - tick[-2]) < 0.54 * avg**2 * n:
            continue
        target = values[-1] + step * n
        nodes = [
            t
            for t in d["rows"]
            if not t["unit"]
            and t.get("tick") is not None
            and t["verified"] >= 2
            and t["support"] >= 2
            and t["spread"] < 0.018
            and t["score"] >= 0.33
        ]
        if not any(t["unit"] and t["text"] == unit and t["support"] >= 3 for t in d["rows"]):
            continue
        for t in nodes:
            if probe(t["tick"]) > 0.21 * avg or not t.get("text", "").isdigit():
                continue
            cap = float(t["text"])
            if not 0 < cap < values[-1] or t["confidence"] < 0.58:
                continue
            scale = cap / target
            if not any(abs(scale - k) < 1.0e-7 for k in (0.1, 0.01, 0.001)):
                continue
            secondary = t.get("optical") or {}
            on_end = t["text"] == secondary.get("text") and secondary.get("confidence", 0) >= 0.75
            if not on_end and (t["confidence"] < 0.73 or t["score"] < 0.34):
                continue
            subset = []
            for z in nodes:
                x = np.linalg.norm(tick - z["tick"], axis=1)
                j = x.argmin()
                if j and x[j] < 0.24 * avg:
                    subset.append((int(j), z))
                elif x[j] >= 0.4 * avg and probe(z["tick"]) > 0.37 * avg:
                    if np.linalg.norm(np.asarray(z["tick"]) - f[0]) > 0.62 * np.linalg.norm(f[1] - f[0]):
                        subset.append((-1, z))
            if not subset:
                continue
            yield dict(
                label=t,
                endpoint=cap,
                scale=scale,
                raw_max=target,
                matched=on_end,
                nodes=subset,
                step=step * scale,
                values=values,
                spacing=avg,
            )


def tangent_tag(t):
    # Numerals on an arc may be rotated 180 degrees in the original image.
    # The vector to the actual graduation supplies a second local baseline.
    xy = np.asarray(t["xy"], float)
    line = xy - t["tick"]
    return imprint.word(xy, np.array([-line[1], line[0]]) * 0.62, -0.67 * line)


def decimal_votes(image, r, geometry, folder, expired):
    if not (folder / imprint.WEIGHT).is_file():
        return []
    wh = np.array(image.shape[1::-1])
    out = []
    for attrs in evidence_for_face(r, geometry, wh):
        if expired():
            break
        nodes = attrs["nodes"]
        tags = [imprint.word(t["xy"], t["dx"], t["dy"]) for j, t in nodes]
        tags.extend(tangent_tag(z) for j, z in nodes)
        tags.append(tangent_tag(attrs["label"]))
        marks = imprint.recognize(imprint.load(folder / imprint.WEIGHT), image, tags, expired, True)
        if expired() or len(marks) != len(tags):
            break
        cap = marks[-1]
        edge_confirmed = bool(
            cap.get("kind") == "#"
            and cap.get("text") == attrs["label"]["text"]
            and cap["support"] >= 5
            and cap["share"] > 0.72
        )
        found = []
        for (i, z), v, w in zip(nodes, marks, marks[len(nodes) :]):
            if i <= 0:
                continue
            expected = attrs["scale"] * attrs["values"][i]

            def same(text):
                return (
                    text
                    and "." in text
                    and imprint.NUMBER.fullmatch(text)
                    and abs(float(text) - expected) < 1.0e-6
                )

            raw = same(z["text"]) and z["confidence"] >= 0.63
            local = z.get("optical") or {}
            clear = (
                same(local.get("text"))
                and local.get("confidence", 0) > 0.77
                and local.get("support", 0) >= 3
            )
            alt = max(
                [
                    weight
                    for vote in (v, w)
                    for kind, text, weight in vote.get("choices", [])
                    if kind == "#" and same(text)
                ]
                + [0.0]
            )
            if alt < 1.55 and not raw and not clear:
                continue
            found.append(
                dict(
                    tick=(np.array(z["tick"]) / wh).tolist(),
                    raw=float(attrs["values"][i]),
                    observed=round(float(expected), 8),
                    global_read=bool(raw),
                    local_read=bool(clear),
                    support=alt,
                )
            )
        score = dict(
            factor=round(float(attrs["scale"]), 8),
            raw_full=float(attrs["raw_max"]),
            printed_end=attrs["endpoint"],
            end_agreement=bool(attrs["matched"] or edge_confirmed),
            end_xy=(np.array(attrs["label"]["tick"]) / wh).tolist(),
            decimal_marks=found,
        )
        out.append(score)
    return out


def correct_decimal(r, options):
    good = []
    for t in options:
        found = t["decimal_marks"]
        if len({k["raw"] for k in found}) < 2:
            continue
        if len(found) < 3 and not (t["end_agreement"] and min(k["support"] for k in found) > 2.2):
            continue
        strong = [k for k in found if k["global_read"] or k["local_read"] or k["support"] >= 3.7]
        if not strong:
            continue
        if not t["end_agreement"] and not any(
            (k["global_read"] or k["local_read"]) and k["support"] >= 3.0 for k in found
        ):
            continue
        good.append(t)
    if not good or len({t["factor"] for t in good}) != 1:
        return r
    best = max(good, key=lambda t: (t["end_agreement"], len(t["decimal_marks"])))
    factor = best["factor"]

    def scaled(x):
        return round(float(x) * factor, 12)

    # Keep raw anchors inside their own evidence, with explicit conversion.
    ev = dict(r["graduation_evidence"], raw_scale_to_printed=factor)
    return dict(
        r,
        printed_value=scaled(r["value"]),
        value=scaled(r["value"]),
        graduation_evidence=ev,
        anchor_values=[scaled(x) for x in r["anchor_values"]],
        observed_scale_interval=[0.0, float(best["printed_end"])],
        graduation_decimal=best,
        review_required=True,
        optical_only=True,
        confidence=None,
        confidence_calibrated=False,
        acceptance_passed=False,
        alarm=None,
        estimate_only=True,
    )
