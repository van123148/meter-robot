"""Read units around dials while preserving the adjacent SI prefix in the crop."""

import cv2
import numpy as np

from . import dial_landmarks as dl, face_units as fu

WEIGHT = "legend_border.torchscript"
LETTERS = "? A V mA mV kA kV µA µV Pa kPa MPa bar mbar psi kg/cm² kgf/cm² lb/in²".split()


def fields(image, tag):
    """Retain at least one character of padding each side of an isolated glyph."""
    a, b = tag["axes"]
    xy = tag["xy"]
    w, h = np.linalg.norm(tag["axes"], axis=1)
    if (
        not np.isfinite([a, b, xy]).all()
        or min(w, h) < 3.5
        or w / h < 0.32
        or w / h > 8.0
        or a[0] * b[1] - a[1] * b[0] < 0.65 * w * h
    ):
        return
    for sx, sy, l, k in (
        (2.55, 1.9, 0.0, 0.0),
        (2.22, 1.67, 0.0, 0.0),
        (3.05, 2.28, 0.0, 0.0),
        (2.85, 2.07, -0.11, 0.0),
        (2.65, 2.1, 0.09, 0.0),
        (2.89, 2.06, 0.0, -0.07),
        (2.42, 1.87, 0.0, 0.075),
        (2.18, 1.83, -0.06, 0.03),
    ):
        m = np.column_stack(
            [sx * a / 96.0, sy * b / 56.0, xy + (l - 0.5 * sx) * a + (k - 0.5 * sy) * b]
        )
        clip = cv2.warpAffine(
            image,
            m,
            (96, 56),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        gray = cv2.cvtColor(clip, cv2.COLOR_BGR2GRAY) if clip.ndim == 3 else clip
        if np.ptp(gray[14:43, 30:65]) >= 10:
            yield gray


def read(image, tags, folder, expired):
    import torch

    if not tags or expired() or not (folder / WEIGHT).is_file():
        return []
    crops = []
    marks = [0]
    for tag in tags:
        if expired():
            return []
        crops.extend(fields(image, tag))
        marks.append(len(crops))
    if not crops:
        return [None] * len(tags)
    out = []
    net = dl.load(folder / WEIGHT, "cpu")
    with torch.inference_mode():
        for i in range(0, len(crops), 48):
            if expired():
                return []
            x = torch.from_numpy(np.stack(crops[i : i + 48])).float()[:, None] / 255.0
            logits, p = net(x)
            out.append(torch.cat((logits.softmax(1), p.sigmoid()), 1).cpu().numpy())
    scores = np.concatenate(out)
    result = []
    for i, j in zip(marks, marks[1:]):
        if j - i < 4:
            result.append(None)
            continue
        m = scores[i:j, : len(LETTERS)]
        v = m.mean(0)
        top, runner = np.argsort(-v)[:2]
        name = LETTERS[top]
        clipped, hidden, tiny = scores[i:j, len(LETTERS) :].mean(0)
        result.append(
            dict(
                word=name,
                unit=None if not top else "psi" if name == "lb/in²" else name,
                score=round(float(v[top]), 4),
                hits=int((m.argmax(1) == top).sum()),
                views=j - i,
                runner=LETTERS[runner],
                second=round(float(v[runner]), 4),
                prefix_outside=round(float(clipped), 3),
                occluded=round(float(hidden), 3),
                small=round(float(tiny), 3),
            )
        )
    return result


def isolated_letter(image, tag, unit):
    """A needs an enclosed counter and crossbar. V needs two sloping strokes.

    Do not accept isolated edge highlights, the tip of a triangular pointer or
    a plain scale division. Use the original pixels including the left margin.
    """
    a, b = tag["axes"]
    u, v = np.linalg.norm(tag["axes"], axis=1)
    if a[0] < 0.74 * u or b[1] < 0.7 * v or not 0.45 < u / v < 1.35 or min(u, v) < 10:
        return False
    xy = tag["xy"]
    m = np.column_stack([a / 48.0, b / 48.0, xy - 1.5 * a - 0.625 * b])
    raw = cv2.warpAffine(
        image,
        m,
        (112, 60),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    g = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(g[7:54, 48:96], (9, 92))
    if hi - lo < 26:
        return False
    passed = 0
    for frac in (0.36, 0.45, 0.54, 0.63):
        dark = np.uint8(g < lo + frac * (hi - lo))
        # A separated prefix is a reason to abstain. The case edge is
        # continuous into the padding, not a free-standing printed character.
        n, _, stats, _ = cv2.connectedComponentsWithStats(dark)
        if any(
            5 < x
            and 24 < x + w < 53
            and 5 <= w <= 49
            and h >= 13
            and y > 0
            and y + h < 59
            and area >= 46
            and area / (w * h) < 0.9
            for x, y, w, h, area in stats[1:]
        ):
            continue
        if unit == "A":
            _, _, holes, where = cv2.connectedComponentsWithStats(1 - dark)
            for (x, y, w, h, area), (cx, cy) in zip(holes[1:], where[1:]):
                if (
                    not 59 < cx < 87
                    or not 16 < cy < 39
                    or not 3 < w < 21
                    or not 3 < h < 24
                    or area < 17
                    or area > 245
                    or cy < y + 0.4 * h
                ):
                    continue
                # The inner hole must close above the legs, leaving a gap below it.
                bar = dark[y + h : min(48, y + h + 10), x : x + w]
                base = dark[43:54, 49:96]
                if not bar.size or bar.mean(1).max() < 0.75:
                    continue
                if not (
                    base[:, :15].mean() > 0.18
                    and base[:, 29:].mean() > 0.14
                    and base[:, 17:27].mean() < 0.57
                ):
                    continue
                passed += 1
                break
        elif unit == "V":
            # Scan over offset and stroke weight. A hand crossing one arm
            # is acceptable if the other and the central opening remain.
            top = dark[12:23]
            neck = dark[39:49]
            if min(top[:, 41:65].mean(), top[:, 79:98].mean()) < 0.16:
                continue
            if top[:, 68:76].mean() > 0.34 or neck[:, 68:80].mean() < 0.31:
                continue
            if neck[:, 86:98].mean() > 0.57 or dark[21:47, 96:109].mean() > 0.18:
                continue
            if (
                top[:, 81:95].mean() <= neck[:, 88:102].mean() + 0.09
                or dark[9:29, 83:98].max(1).mean() < 0.55
            ):
                continue
            passed += 1
    return passed >= 2


def contextual(p, wh):
    """Use the tick geometry, not a predicted instrument name, to bound the search."""
    hub, tip = np.array([p["pivot_xy_normalized"], p["tip_xy_normalized"]], float) * wh
    r = np.linalg.norm(tip - hub)
    if not np.isfinite(r) or r < 36:
        return
    vals = set((p.get("scale_values") or []) + (p.get("anchor_values") or []))
    if len(vals) < 3:
        return
    arc = (p.get("graduation_evidence") or {}).get("sweep_deg")
    sector = (arc is not None and 35 < arc < 171) or (
        arc is None
        and p.get("geometry_method")
        in (
            "graduation_fan",
            "visible_shaft_and_three_labels",
            "colored_shaft",
            "visible_collinear_shaft",
        )
    )
    if sector and tip[1] < hub[1] - 0.31 * r:
        return "sector", hub, r
    if arc is not None and 181 < arc < 348:
        return "round", hub, r


def proposals(reader, image, p, kind, hub, r):
    folder = reader.root / "models"
    expired = reader._over_budget
    device = getattr(reader, "device", "cpu")
    box = p.get("bbox") or [0.0, 0.0, 1.0, 1.0]
    lo, hi = np.asarray(box).reshape(2, 2) * image.shape[1::-1]
    for name in (
        ("oblique_pressure", "panel_reader", "bench_face")
        if kind == "sector"
        else ("oblique_pressure", "panel_reader", "joint_dial", "dial_varied")
    ):
        if expired():
            return
        f = folder / (name + ".torchscript")
        if not f.is_file():
            continue
        for tag in fu.proposals(dl.predict(dl.load(f, device), device, image, box, expired=expired)):
            if tag["heat"] < 0.185 or tag["support"] < 2:
                continue
            xy = tag["xy"]
            if np.any(xy < lo) or np.any(xy > hi):
                continue
            pos = (xy - hub) / r
            w, h = np.linalg.norm(tag["axes"], axis=1)
            if kind == "sector":
                if (
                    not 0.25 < np.linalg.norm(pos) < 1.67
                    or not -1.38 < pos[1] < 0.28
                    or not 0.055 < h / r < 0.47
                    or not 0.42 < w / max(h, 1) < 1.7
                ):
                    continue
            elif (
                not 0.13 < np.linalg.norm(pos) < 0.89
                or not 0.035 < h / r < 0.27
                or not 1.3 < w / max(h, 1) < 6.3
            ):
                continue
            yield dict(tag, source=name)


def recover(reader, image, p):
    from . import whole_legend as wl, field_review as fr, covered_unit as cu
    from . import inscriptions as ins, mode_legend as mode

    expired = reader._over_budget
    folder = reader.root / "models"
    if expired() or not (folder / WEIGHT).is_file():
        return p
    wh = np.array(image.shape[1::-1])
    context = contextual(p, wh)
    if not context:
        return p
    kind, hub, r = context
    raw = list(proposals(reader, image, p, kind, hub, r))
    tags = [t for t in raw if any(t["source"] != s["source"] and wl.same_line(t, s) for s in raw)]
    if not tags or expired():
        return p
    results = read(image, tags, folder, expired)
    detect = [
        (i, q)
        for i, q in enumerate(results)
        if q
        and q["unit"]
        and q["prefix_outside"] < 0.19
        and (
            (kind == "sector" and q["unit"] in ("A", "V") and q["score"] > 0.79 and q["hits"] >= 7)
            or (kind == "round" and q["word"] == "lb/in²" and q["score"] > 0.51 and q["hits"] >= 5)
        )
    ]
    if not detect or expired():
        return p
    wide = wl.read(image, tags, folder, expired)
    text = ins.read(image, tags, folder, expired)
    if not wide or not text or expired():
        return p
    readers = [wide, text]
    if kind == "sector":
        readers.extend(
            [
                fu.words(image, tags, folder, expired, cu.TOKENS, cu.WEIGHT),
                fu.words(image, tags, folder, expired),
                mode.read(image, tags, folder, expired),
            ]
        )
        if any(len(v) != len(tags) for v in readers):
            return p
    found = []
    for i, q in detect:
        tag = tags[i]
        if tag["support"] < 3:
            continue
        unit = q["unit"]
        if p.get("quantity") and fr.UNIT_QUANTITY.get(unit) != p["quantity"]:
            continue
        nearby = [j for j, t in enumerate(tags) if wl.same_line(tag, t)]
        if any(
            v and v["unit"] and v["unit"] != unit and v["score"] > 0.78
            for j in nearby
            for v in [results[j]] + [a[j] for a in readers]
        ):
            continue
        if kind == "sector":
            aligned = {
                tags[j]["source"]
                for j in nearby
                if results[j]
                and (
                    results[j]["unit"] == unit
                    or (
                        results[j]["word"] == "?"
                        and results[j]["runner"] == unit
                        and results[j]["second"] > 0.3
                    )
                )
            }
            if len(aligned) < 2:
                continue
            if not all(
                row[i] and row[i]["word"] == unit and row[i]["score"] > 0.88 and row[i]["hits"] >= 7
                for row in readers[1:]
            ):
                continue
            if q["prefix_outside"] > 0.05 and (len(aligned) < 3 or q["occluded"] > 0.3):
                continue
            if not isolated_letter(image, tag, unit):
                continue
            reason = "isolated_unit_with_complete_strokes"
        else:
            aligned = {
                tags[j]["source"]
                for j in nearby
                if results[j]
                and results[j]["word"] == "lb/in²"
                and results[j]["score"] > 0.55
                and wide[j]
                and wide[j]["word"] == "POUNDS_AREA"
                and wide[j]["score"] > 0.93
                and wide[j]["hits"] >= 7
                and tags[j]["support"] >= 3
            }
            if len(aligned) < 3 or not any(
                text[j] and text[j]["word"] == "lb/in²" and text[j]["score"] > 0.58 for j in nearby
            ):
                continue
            reason = "pounds_per_square_inch"
        evidence = dict(
            rescaled=False,
            confirmation=reason,
            word=q["word"],
            models=sorted(aligned),
            score=q["score"],
            matches=q["hits"],
            views=q["views"],
            prefix_risk=q["prefix_outside"],
        )
        found.append((unit, tag, evidence))
    if expired() or len({x[0] for x in found}) != 1:
        return p
    unit, tag, proof = max(found, key=lambda x: x[2]["score"])
    return fr.publish_unit(p, unit, "unit_with_adjacent_margin", fu.bbox(wh, tag), proof)


def review(reader, image, p):
    from .inscriptions import allowed

    if (
        not allowed(p)
        or p.get("unit")
        or reader._over_budget()
        or getattr(reader, "target_quantity", None) is not None
    ):
        return p
    q = recover(reader, image, p)
    if q.get("unit") or reader._over_budget():
        return q
    from .bright_tick_ring import stepped_voltage

    return stepped_voltage(image, p)
