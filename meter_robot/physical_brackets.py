"""Cross-check difficult angular brackets against different views of the same shaft."""

from itertools import combinations

import cv2
import numpy as np

from . import dial_landmarks as dial
from . import shaft_review as evidence


def observations(attempts):
    for views, box, angle, dbg in attempts:
        loc = dbg.get("optics")
        if (
            not loc
            or dbg.get("runner", 1.0) > 0.54
            or dbg.get("shaft", 0.0) < 0.81
            or dbg.get("contrast", 0) < 24
            or dbg.get("cross_support", 0) < 0.53
            or dbg.get("open_end")
            or not 36 < dbg["sweep"] < 199
        ):
            continue
        yield dict(loc, box=box, rotation=angle, diagnostics=dbg)


def local_row(q, marks, alpha, method, n, imprint=None):
    a, b = marks[:2]
    val = a["value"] + alpha * (b["value"] - a["value"])
    return dict(
        q,
        anchors=marks,
        near=(a, b),
        value=float(val),
        alpha=float(alpha),
        method=method,
        corroboration=n - 1,
        other_visible_shaft=False,
        direct=sum(m["direct"] > 0 for m in marks),
        imprint=imprint,
    )


def compressed(prior, hypotheses):
    # A regular grid fit can skip the compressed beginning of a nonlinear scale.
    # Demand a printed zero from the image and the same next three values from
    # both the original OCR and the new views. No assumed origin is permitted.
    matches = prior.get("printed_matches") or []
    if not matches or (prior.get("scale_origin") or {}).get("status") != "unresolved":
        return
    labels = sorted(
        set(m[0] for m in matches if isinstance(m, (list, tuple)) and len(m) >= 4 and m[2] and m[0] == m[3])
    )
    if len(labels) < 3 or labels[0] <= 0:
        return
    a, b, end = labels[0], labels[1], labels[-1]
    if a < 1.3 * (b - a) or not a <= prior["value"] <= b:
        return
    fits = []
    for q in hypotheses:
        if not 0.003 < q["angle"] < 0.2:
            continue
        points = []
        for v in (0, a, b, end):
            choices = [
                m
                for m in q["marks"]
                if m["value"] == v
                and m["votes"] >= 2
                and m["score"] > 0.65
                and (v == a or m["direct"] >= 2)
                and (v or abs(m["at"]) < 0.035)
            ]
            if len(choices) != 1:
                break
            points.append(choices[0])
        if len(points) != 4:
            continue
        lo, hi, nxt, last = (m["at"] for m in points)
        if not (
            lo < q["angle"] < hi < nxt < last and 0.94 < last < 1.05 and 0.04 < hi - lo < 0.75 * (nxt - hi)
        ):
            continue
        if any(
            lo + 0.015 < m["at"] < hi - 0.015 and m["direct"] >= 2 and m["score"] > 0.75 for m in q["marks"]
        ):
            continue
        fits.append(((q["angle"] - lo) / (hi - lo), points, q))
    if (
        len(fits) < 3
        or len({tuple(q["box"]) for _, _, q in fits}) < 2
        or np.ptp([v for v, _, _ in fits]) > 0.095
        or sum(p[1]["direct"] > 0 for _, p, _ in fits) < 2
    ):
        return
    alpha = float(np.median([v for v, _, _ in fits]))
    _, m, q = max(fits, key=lambda o: o[1][1]["score"])
    if any(
        np.linalg.norm(q["tip"] - other["tip"]) > 0.095 * np.linalg.norm(q["tip"] - q["origin"])
        for _, _, other in fits
    ):
        return
    return local_row(q, m, alpha, "compressed_printed_origin", len(fits))


def named_face(image, q, get_ocr, expired):
    # An instrument name must belong to this face, and be legible in two
    # contrast views. A name alone is not enough to assign a prefix.
    h, w = image.shape[:2]
    s = min(2.0, 1024 / max(h, w))
    reader = get_ocr()
    items = []
    modes = {
        "VOLT": "V",
        "VOLTS": "V",
        "MILLIVOLTS": "mV",
        "MILLIVOLT": "mV",
        "MILLIAMPERES": "mA",
        "AMPERES": "A",
        "AMMETER": "A",
        "MILLIAMMETER": "mA",
        "VOLTMETER": "V",
    }
    l, t, r, b = q["box"]
    reach = np.linalg.norm(q["tip"] - q["origin"])
    for pix in (255 - image.max(2), cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)):
        if expired():
            return
        small = cv2.resize(pix, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        found = reader.readtext(
            small,
            detail=1,
            canvas_size=1140,
            mag_ratio=1.1,
            min_size=6,
            text_threshold=0.42,
            low_text=0.25,
            link_threshold=0.2,
        )
        group = []
        for poly, text, conf in found:
            name = text.strip().upper()
            xy = np.asarray(poly) / s
            mid = xy.mean(0)
            if not l < mid[0] / w < r or not t < mid[1] / h < b:
                continue
            if not 0.18 * reach < np.linalg.norm(mid - q["origin"]) < 1.42 * reach:
                continue
            if name in ("MILLI", "KILO", "MICRO", "MV", "MA", "UA", "KV"):
                return
            if name not in modes or conf < 0.3:
                continue
            group.append((name, np.r_[xy.min(0), xy.max(0)] / np.tile([w, h], 2), mid, float(conf)))
        if len(group) != 1:
            return
        items.append(group[0])
    a, b = items
    if a[0] != b[0] or np.linalg.norm(a[2] - b[2]) > 0.045 * reach:
        return
    if len(a[0]) < 6 and min(a[3], b[3]) < 0.78:
        return
    return modes[a[0]], a[1].clip(0, 1).tolist(), [a[0], b[0]]


def coloured_stop(image, prior, hypotheses, get_ocr, expired):
    # When a coloured shaft overlaps a numeral, the global arc may include
    # mounting screws. Use an actually transcribed endpoint, not the screw.
    hits = []
    for q in hypotheses:
        if abs(q["angle"]) > 0.025:
            continue
        marks = [
            m
            for m in q["marks"]
            if m["direct"] >= 2 and m["votes"] >= 2 and m["score"] > 0.85 and m["at"] > 0.12
        ]
        if not 3 <= len(marks) <= 7:
            continue
        a, b, c = marks[:3]
        step = b["value"] - a["value"]
        if (
            step <= 0
            or a["value"] <= step
            or abs(c["value"] - b["value"] - step) > 0.005 * step
            or c["at"] < 0.91
            or not 0.21 < b["at"] - a["at"] < 0.47
            or not 0.18 < c["at"] - b["at"] < 0.47
        ):
            continue
        if not 0.8 < a["at"] / (b["at"] - a["at"]) < 1.65:
            continue
        reach = np.linalg.norm(q["tip"] - q["origin"])
        evidence.shaft_colors(image, q)
        if q["ink"]["colored"] < 0.58:
            continue
        for alt in hypotheses:
            if (
                alt is q
                or np.linalg.norm(alt["tip"] - q["tip"]) > 0.083 * reach
                or np.linalg.norm(alt["origin"] - q["origin"]) > 0.19 * reach
            ):
                continue
            # Require recognition of the same following mark in the narrower crop.
            if not any(
                m["value"] == a["value"] and m["direct"] >= 2 and m["at"] > alt["angle"] + 0.07
                for m in alt["marks"]
            ):
                continue
            for m in alt["marks"]:
                if abs(m["at"] - alt["angle"]) > 0.025 or m["direct"] < 3 or m["votes"] < 1:
                    continue
                steps = (a["value"] - m["value"]) / step
                if m["value"] <= 0 or not 1 <= steps <= 2 or abs(round(steps) - steps) > 0.01:
                    continue
                conv = lambda pt: dial.transform(
                    cv2.invertAffineTransform(q["inv"]), dial.transform(alt["inv"], pt)
                )
                if np.linalg.norm(dial.transform(alt["inv"], m["tick"]) - q["tip"]) > 0.085 * reach:
                    continue
                if any(
                    g["direct"] >= 3
                    and g["votes"] >= 2
                    and g["value"] != m["value"]
                    and abs(g["at"]) < 0.06
                    for g in q["marks"]
                ):
                    continue
                hits.append((q, [dict(m, xy=conv(m["xy"]), tick=conv(m["tick"]), at=q["angle"]), a, b, c]))
    if not hits or len({m[0]["value"] for _, m in hits}) != 1:
        return
    q, m = hits[0]
    label = named_face(image, q, get_ocr, expired)
    if label and label[0] in ("V", "mV", "A", "mA"):
        return local_row(q, m, 0.0, "occluded_coloured_stop", len(hits) + 1, label)


def covered_centre(image, hypotheses, get_ocr, expired):
    # Centre-zero is permitted only AT a covered printed centre tick. Equal
    # values on opposite sides, a second outer label and matching increments
    # must independently fix the intercept. Never infer polarity from colour.
    hits = []
    for q in hypotheses:
        pos = q["angle"]
        if not 0.45 < pos < 0.55:
            continue
        reliable = [m for m in q["marks"] if m["direct"] >= 3 and m["votes"] >= 3 and m["score"] > 0.85]
        if not 3 <= len(reliable) <= 8:
            continue
        for outer, left, right in combinations(reliable, 3):
            if not (0 < left["value"] == right["value"] and outer["value"] == 2 * left["value"]):
                continue
            if not (-0.04 < outer["at"] < 0.06 and 0.17 < left["at"] < 0.34 and 0.68 < right["at"] < 0.89):
                continue
            gap = left["at"] - outer["at"]
            if (
                not 0.82 < (right["at"] - left["at"]) / (2 * gap) < 1.2
                or abs(pos - left["at"] - gap) > 0.19 * gap
            ):
                continue
            if abs(pos - (right["at"] + left["at"]) / 2) > 0.052:
                continue
            if any(left["at"] + 0.04 < m["at"] < right["at"] - 0.04 and m["value"] != 0 for m in reliable):
                continue
            centre = [
                m
                for m in q["marks"]
                if abs(m["at"] - pos) < 0.026 and (m["votes"] >= 2 or m["direct"] >= 2)
            ]
            if not centre:
                continue
            m = min(centre, key=lambda m: abs(m["at"] - pos))
            reach = np.linalg.norm(q["tip"] - q["origin"])
            if np.linalg.norm(dial.transform(q["inv"], m["tick"]) - q["tip"]) > 0.13 * reach:
                continue
            hits.append((q, outer, left, m, right))
    if len(hits) < 3 or len({tuple(q["box"]) for q, *_ in hits}) < 2:
        return
    q, o, l, m, r = max(hits, key=lambda h: h[0]["diagnostics"]["cross_support"])
    reach = np.linalg.norm(q["tip"] - q["origin"])
    if any(
        row[-1]["value"] != r["value"] or np.linalg.norm(q["tip"] - row[0]["tip"]) > 0.09 * reach
        for row in hits
    ):
        return
    name = named_face(image, q, get_ocr, expired)
    if not name or name[0] not in ("A", "mA"):
        return
    # The centre number is inferred from the two mirrored intervals. It is NOT an OCR vote.
    mid = dict(m, value=0.0, direct=0, votes=0, word="inferred centre")
    row = local_row(q, [mid, r], 0.0, "covered_symmetric_centre", len(hits), name)
    row.update(centre_zero=True, mirrored=[o["value"], l["value"]], opposite=l)
    return row


def reconcile(image, prior, attempts, get_ocr, expired, folder):
    opts = list(observations(attempts))
    if len(opts) < 2:
        return
    q = compressed(prior, opts)
    if (
        q is None
        and not prior.get("unit")
        and not prior.get("quantity")
        and not expired()
        and (folder / "ocr/english_g2.pth").is_file()
    ):
        q = coloured_stop(image, prior, opts, get_ocr, expired) or covered_centre(
            image, opts, get_ocr, expired
        )
    if not q or expired():
        return
    evidence.shaft_colors(image, q)
    if q["ink"]["visible"] < 0.96 or q["ink"]["connected"] < 0.62:
        return
    return q


def left_of_zero(image, prior, hypotheses):
    # Report orientation separately from current polarity. The lead convention
    # cannot be inferred from two unsigned copies of the same graduation.
    hits = []
    wh = np.array(image.shape[1::-1])
    p = wh * prior["tip_xy_normalized"]
    pivot = wh * prior["pivot_xy_normalized"]
    for q in hypotheses:
        radius = np.linalg.norm(q["origin"] - q["tip"])
        if (
            np.linalg.norm(q["tip"] - p) > 0.07 * radius
            or np.linalg.norm(q["origin"] - pivot) > 0.2 * radius
        ):
            continue
        vis = [m for m in q["marks"] if m["direct"] >= 2 and m["votes"] >= 1 and m["score"] > 0.53]
        zeros = [m for m in vis if m["value"] == 0 and 0.38 < m["at"] < 0.62]
        if len(zeros) != 1 or q["angle"] > zeros[0]["at"] - 0.05:
            continue
        t = zeros[0]["at"]
        paired = []
        for m in vis:
            if m["at"] > t - 0.05 or m["value"] <= 0:
                continue
            if any(
                o["value"] == m["value"] and o["at"] > t + 0.05 and abs(o["at"] + m["at"] - 2 * t) < 0.07
                for o in vis
            ):
                paired.append(m)
        if len(paired) < 2 or not paired[0]["at"] < q["angle"] < paired[-1]["at"]:
            continue
        if not all(a["value"] > b["value"] for a, b in zip(paired, paired[1:])):
            continue
        ticks = np.array([m["at"] for m in paired])
        values = np.array([m["value"] for m in paired])
        magnitude = np.interp(q["angle"], ticks, values)
        if abs(magnitude - prior["value"]) > 0.06 * max(values):
            continue
        hits.append(float(magnitude))
    if len(hits) >= 2:
        return dict(
            zero_location="center",
            deflection_side="left",
            polarity_confirmed=False,
            magnitude=float(abs(prior["value"])),
            corroborating_views=len(hits),
        )
