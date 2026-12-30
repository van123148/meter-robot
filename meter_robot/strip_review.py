"""Rectified evidence for the sign and active cells of a single LCD.
The terminal and the range legends are outside the numeric quadrilateral.
A rescue is an optical candidate until the rest of the instrument is checked.
"""

from collections import Counter
import math
import cv2
import numpy as np
from . import electrode_strip as es
from .measurement_units import UNIT_QUANTITY, inspection_result


def rectify(image, d):
    span = int(round(100 * d["width"] / max(1, d["height"])))
    if not 64 <= span <= 660:
        return
    m = cv2.getPerspectiveTransform(
        np.float32(d["poly"]), np.float32([[115, 95], [115 + span, 95], [115 + span, 195], [115, 195]])
    )
    patch = cv2.warpPerspective(
        image, m, (span + 253, 263), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return patch, span, m


def verify_bar(image, d, label):
    if not label:
        return
    out = rectify(image, d)
    if not out:
        return
    patch, width, m = out
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    x, y = np.rint(cv2.perspectiveTransform(np.float32([[label["center"]]]), m)[0, 0]).astype(int)
    if not 48 < x < 179 or abs(y - 145) > 29:
        return
    dark, light = np.percentile(gray[97:193, 137 : 113 + width], [13, 78])
    if light - dark < 11:
        return
    near = gray[y - 36 : y + 37, x - 45 : x + 46].copy()
    stripe = near[31:42, 36:55]
    black = float(np.percentile(stripe, 23))
    sides = [float(np.percentile(z, 55)) for z in [near[11:22, 37:54], near[49:60, 37:54]]]
    gap = min(sides) - black
    rel = gap / (light - dark)
    votes = []
    for f in (0.28, 0.36, 0.44, 0.55, 0.63):
        mask = np.uint8(near < min(sides) - f * (light - dark))
        _, ids, rect, _ = cv2.connectedComponentsWithStats(mask)
        for i, (l, t, w, h, n) in enumerate(rect[1:], 1):
            if not (
                14 <= w <= 58
                and 3 <= h <= 20
                and 1.8 < w / h < 9.8
                and l > 0
                and l + w < 91
                and abs(l + w * 0.5 - 45) <= 9
                and abs(t + h * 0.5 - 36) <= 8
                and n > 0.48 * w * h
            ):
                continue
            # A DC annunciator has short dashes underneath a horizontal line.
            dash = mask[t + h + 1 : t + h + 10, l : l + w]
            if dash.size and (dash.mean() > 0.12 or (dash.sum(axis=1) > 0.39 * w).any()):
                continue
            if mask[t - 8 : t, l : l + w].mean() > 0.19:
                continue
            votes.append([int(l), int(t), int(w), int(h)])
    return dict(
        x=int(x),
        y=int(y),
        contrast=round(float(light - dark), 2),
        gap=round(float(gap), 2),
        relative=round(float(rel), 3),
        line=votes[0] if votes else None,
        thresholds=len(votes),
    )


def repeated_digital(ctc, limit=0.82):
    top = []
    for g in ctc:
        cnt = Counter(t for t, c in g if t and es.NUMBER.fullmatch(t) and c >= limit)
        if not cnt:
            return
        s, n = cnt.most_common(1)[0]
        if n < max(7, 0.46 * len(g), 0.73 * sum(cnt.values())):
            return
        views = len({i // 7 for i, (t, c) in enumerate(g) if s == t and c >= limit})
        if views < 2:
            return
        top.append(dict(text=s, count=n, ratio=n / len(g), views=views, total=len(g)))
    if len(top) != 2 or top[0]["text"] != top[1]["text"]:
        return
    return top


def consensus(image, e):
    """Separate agreement about cells from agreement about a sign outside them."""
    v = e["votes"]
    text = v["text"]
    group = e["group"]
    if len(group) < 2 or group[0]["conf"] < 0.68:
        return
    marks = v["labels"]
    strict = e["strict"]
    if (
        v["share"] < 0.76
        or v["support"] < 2
        or v["strong"] < 3
        or v["votes"] < 8
        or v["states"][0] < 0.57
        or len(text.lstrip("-").replace(".", "")) < 3
    ):
        return
    if any(
        marks.get(key, {}).get("stable", 0) < 0.60 * v["votes"]
        for key in ["strokes"] + [key for key, c in [("sign", "-"), ("dot", ".")] if c in text]
    ):
        return
    votes = repeated_digital(e["ctc"])
    if not votes:
        return
    words = votes[0]["text"]
    if "-" in words and not text.startswith("-"):
        return
    proof = dict(
        agreement=[i["count"] for i in votes],
        strong=v["strong"],
        votes=v["votes"],
        distinct=v["support"],
        electrode_text=text,
        panel_text=words,
    )
    signed = text.startswith("-")
    if signed and not words.startswith("-"):
        rays = [verify_bar(image, d, marks["sign"]) for d in group[:5]]
        lines = [i for i in rays if i and i["thresholds"] >= 2 and i["relative"] > 0.49 and i["gap"] > 18]
        if len(lines) < max(2, 0.60 * len(rays)):
            return
        proof.update(
            bar_checks=len(lines), contrast_ratio=round(float(np.median([i["relative"] for i in lines])), 3)
        )
    a = text.lstrip("-")
    b = words.lstrip("-")
    if a != b:
        # A slanted digit can be truncated in one rectification. Only accept
        # an alternate cell seen by all three models with the same decimal.
        if (
            len(a) != len(b)
            or a.find(".") != b.find(".")
            or sum(x != y for x, y in zip(a, b)) != 1
            or min(i["ratio"] for i in votes) < 0.68
            or min(i["views"] for i in votes) < 3
            or v["states"][0] < 0.81
            or v["strong"] >= 0.57 * v["votes"]
            or not any(t.lstrip("-") == b and n >= 2 for t, n in v["second"])
        ):
            return
        text = ("-" if signed else "") + b
        proof.update(cell_by_majority=True)
    elif not strict:
        if min(v["strong"], v["votes"]) < 12 or v["share"] < 0.90 or min(i["ratio"] for i in votes) < 0.80:
            return
        if (
            v["support"] < 4
            or v["votes"] < 18
            or v.get("labels", {}).get("sign", {}).get("count", 0) > 1
            and not signed
        ):
            return
    if all(d == "8" for d in a if d.isdigit()):
        return
    return text, proof


def detect(reader, a, res, deg=0):
    from . import emitting_rows as er

    det, _, _, device = reader.control_screen
    frame = a
    if deg:
        wh = np.array(a.shape[1::-1])
        size = np.int32(np.rint(wh * min(1.0, 1180.0 / max(wh))))
        base = (
            cv2.resize(a, tuple(size), interpolation=cv2.INTER_AREA) if not np.array_equal(size, wh) else a
        )
        m = cv2.getRotationMatrix2D(tuple(size * 0.5), deg, 1.0)
        dim = np.ceil(abs(m[:, :2]) @ size).astype(int)
        m[:, 2] += 0.5 * (dim - size)
        frame = cv2.warpAffine(base, m, tuple(dim), borderMode=cv2.BORDER_REPLICATE)
        inv = cv2.invertAffineTransform(m)
    for d in er.locate(det, frame, device, res):
        if d["conf"] < 0.39 or d["height"] < 9:
            continue
        if deg:
            for k in ("poly", "unit_quad"):
                if d[k] is not None:
                    d[k] = np.float32(er.dl.transform(inv, d[k]) * wh / size)
            if not np.all((d["poly"] >= 0) & (d["poly"] < wh)):
                continue
            for k in ("height", "width"):
                d[k] *= float(np.mean(wh / size))
        d.update(strength=0.0, orientation=deg)
        yield d


def collect(reader, a, group, net):
    from . import field_rows as fr, lcd_topology as lt

    expired = reader._over_budget
    rows = es.scan(net, a, group, expired)
    v = es.summary(group, rows, False)
    if not v or v["support"] < 2 or expired():
        return
    pooled = []
    for obs in group[:6]:
        pooled += list(fr.chips(a, obs)[:7])
    _, ctc, _, device = reader.control_screen
    batch = fr.led_rows.tensor_images(pooled, device)
    checks = []
    for model in (ctc, reader.pixel_screen[1]):
        if expired():
            return
        checks.append(fr.led_rows.decode_runs(model(batch)))
    e = dict(group=group, votes=v, strict=bool(es.summary(group, rows)), ctc=checks)
    if expired() or not consensus(a, e):
        return e
    info, conflict = lt.control_letter(a, group, reader.root / "models", expired)
    e.update(info=info, conflict=bool(conflict))
    return e


def competing(row, others):
    from .instrument_scene import same

    for d in others:
        if same(row["rect"], d["rect"]):
            continue
        if d["height"] > 0.54 * row["height"] and d["width"] > 0.43 * row["width"] and d["conf"] > 0.59:
            return True
    return False


def primary(prior, layout):
    from . import panel_roles as pr, selector_conflict as sc
    from .instrument_scene import same, location

    if not (layout and pr.valid_input(prior) and sc.safe_state(prior)):
        return
    if prior.get("channels") or len(prior.get("instruments") or []) > 1:
        return
    for p in prior.get("instruments") or []:
        if (
            not sc.safe_state(p)
            or not pr.valid_input(p)
            or p.get("channels")
            or p.get("instruments")
            or any(p.get(k) != prior.get(k) for k in ("status", "kind", "value", "text", "unit"))
        ):
            return
    p = prior
    kind = p.get("kind")
    if kind not in ("pointer", "digital", "unknown"):
        return
    if p.get("status") == "candidate":
        if kind == "digital":
            if p.get("unit") or p.get("observed_unit") or p.get("unit_evidence") or not p.get("text"):
                return
        elif kind == "pointer":
            if (
                p.get("read_path") != "electrical_scale_sequence"
                or (p.get("scale_origin") or {}).get("status") != "unresolved"
                or p.get("target_face")
                or p.get("multiplier", 1) != 1
                or p.get("active_terminal")
            ):
                return
            j = p.get("pivot_xy_normalized")
            k = p.get("tip_xy_normalized")
            if np.shape(j) != (2,) or np.shape(k) != (2,):
                return
            # A short line near a flat range legend is weak dial evidence.
            if np.linalg.norm(np.asarray(j) - k) > 0.16:
                return
        else:
            return
    elif (
        p.get("value") is not None
        or p.get("measurements")
        or p.get("reason") in ("multiple_dials", "multiple_instruments")
    ):
        return
    raw = layout.get("raw") or []
    choices = []
    for row in raw:
        if not (row["height"] >= 20 and row["width"] >= 42 and row["conf"] >= 0.53):
            continue
        if kind == "digital" and p.get("text") and not same(row["rect"], location(p)):
            continue
        if kind == "pointer" and p.get("status") == "candidate" and row["height"] * 1.39 < row["width"]:
            continue
        if competing(row, raw):
            continue
        choices.append(row)
    return max(choices, key=lambda u: u["height"] * u["width"] * u["conf"], default=None)


def proposals(reader, a, row):
    from . import emitting_rows as er
    from .instrument_scene import same

    expired = reader._over_budget
    wh = np.array(a.shape[1::-1])
    raw = []

    def add(res, deg):
        if expired():
            return
        for d in detect(reader, a, res, deg):
            if same(er.bounds(d["poly"], wh), row["rect"]) and d["height"] > 0.44 * row["height"]:
                raw.append(d)

    for res in (672, 512, 832, 1024):
        add(res, 0)
    if row["width"] < 1.40 * row["height"] and not any(
        d["conf"] > 0.83 and d["width"] > 1.5 * d["height"] for d in raw
    ):
        for deg in (-90, 90):
            add(832, deg)
        best = max(
            (d for d in raw if d["orientation"] and d["conf"] > 0.74 and d["width"] > 1.36 * d["height"]),
            key=lambda z: z["conf"],
            default=None,
        )
        if best:
            base = best["orientation"]
            for res, deg in [
                (512, base),
                (960, base),
                (672, base - 16),
                (960, base + 16),
                (512, base + 16),
                (832, base - 16),
            ]:
                add(res, deg)
    if expired():
        return []
    return [g for g in er.clusters(raw) if len(g) >= 2 and g[0]["conf"] >= 0.68 and g[0]["height"] >= 18][
        :3
    ]


def recognized(info):
    from .instrument_scene import valid_box

    if not info or info.get("unit") not in UNIT_QUANTITY or not valid_box(info.get("unit_bbox")):
        return
    d = info.get("unit_checks") or {}
    if d.get("models", 0) < 3 or d.get("score", 0) < 0.924:
        return
    return info


def refine_suffix(image, group, labels, folder, expired):
    """An almost identical box can round away a narrow SI prefix.

    Check four subpixel offsets against an independently localized word.
    A single bare suffix cannot defeat a consistently observed longer word.
    Conflicts between unrelated units or prefixes remain unresolved.
    """
    from . import lcd_topology
    from .instrument_scene import same

    strong = [
        d
        for d in labels
        if d["views"] >= 3 and d["strong"] >= 10 and d["score"] >= 0.75 and d["word"] in UNIT_QUANTITY
    ]
    if len(strong) != 1:
        return
    mark = strong[0]
    word = mark["word"]
    if any(
        other["word"] != word and other["views"] >= 2 and same(other["unit_bbox"], mark["unit_bbox"])
        for other in labels
    ):
        return
    agreements = []
    for dx, dy in ((-0.5, 0), (0.5, 0), (0, -0.5), (0, 0.5)):
        if expired():
            return
        shifted = [
            dict(
                t,
                **{
                    key: t[key] + np.float32([dx, dy])
                    for key in ("poly", "unit_quad")
                    if t.get(key) is not None
                },
            )
            for t in group
        ]
        info, conflict = lcd_topology.control_letter(image, shifted, folder, expired)
        if conflict:
            return
        q = recognized(info)
        if not q or not same(mark["unit_bbox"], q["unit_bbox"]):
            continue
        if q["unit"] != word:
            if not (len(word) > 1 and word.endswith(q["unit"]) and mark["score"] > 0.90):
                return
            continue
        if q["unit_checks"]["score"] >= 0.96:
            agreements.append(q)
    if not agreements:
        return
    best = max(agreements, key=lambda q: q["unit_checks"]["score"])
    if len(agreements) < 2 and (
        mark["score"] < 0.90 or mark["strong"] < 13 or best["unit_checks"]["score"] < 0.98
    ):
        return
    return dict(best, unit_checks=dict(best["unit_checks"], subpixel_agreement=len(agreements)))


def adjacent(reader, image, group, record, folder, expired, supplement=False):
    """Check the symbol under a proposal, including any neighbouring prefix."""
    from . import display_annunciators as ann
    from .instrument_scene import same

    labels, state = ann.inspect(image, group, folder, expired)
    choice = recognized(record.get("info")) or recognized(record.get("more_info"))
    if (
        not choice
        and supplement
        and not any(record.get(x) for x in ("conflict", "more_conflict"))
        and not expired()
    ):
        from . import emitting_rows as er, field_rows as fr, lcd_topology as lt

        shape = image.shape[1::-1]
        base = er.bounds(group[0]["poly"], shape)
        model, _, _, device = reader.control_screen
        fresh = er.clusters(list(fr.keypoints(model, image, device, expired)))
        for g in fresh:
            if len(g) < 2 or not same(er.bounds(g[0]["poly"], shape), base):
                continue
            info, conflict = lt.control_letter(image, g, reader.root / "models", expired)
            if conflict:
                return None, state
            choice = recognized(info)
            if not choice and not state:
                choice = refine_suffix(image, g, labels, folder, expired)
            break
    if expired():
        return None, None
    if any(record.get(x) for x in ("conflict", "more_conflict")):
        return None, state
    if choice:
        unit = choice["unit"]
        for x in labels:
            if x["views"] < 2 or not same(x["unit_bbox"], choice["unit_bbox"]):
                continue
            if x["word"] != unit and x["word"].endswith(unit) and x["score"] > 0.84:
                return None, state
        corroboration = [
            d for d in labels if d["word"] == unit and same(d["unit_bbox"], choice["unit_bbox"])
        ]
        if corroboration:
            checks = dict(
                choice["unit_checks"],
                visible_word_views=corroboration[0]["views"],
                word_score=corroboration[0]["score"],
            )
            return dict(choice, unit_source="visible_display_glyph", unit_checks=checks), state
        if (
            choice["unit_checks"].get("views", 0) >= 3
            and choice["unit_checks"]["score"] > 0.982
            and not labels
        ):
            return dict(choice, unit_source="visible_display_glyph"), state
        return None, state
    consistent = []
    for x in labels:
        if x.get("v_strokes", 0) >= 3 and x["views"] >= 4:
            consistent.append(x)
        if (
            x["word"] in ("°C", "°F", "nF", "µF", "mA", "µA", "mV", "µV", "kΩ", "MΩ", "kHz")
            and x["views"] >= 3
            and x["strong"] >= 13
            and x["score"] > 0.978
        ):
            consistent.append(x)
    if len({x["word"] for x in consistent}) != 1:
        return None, state
    y = consistent[0]
    v = y["word"]
    if any(d["word"] != v and d["word"].endswith(v) and d["score"] > 0.74 for d in labels):
        return None, state
    return dict(
        unit=v,
        unit_bbox=y["unit_bbox"],
        unit_evidence="rectified_annunciator",
        unit_source="visible_display_glyph",
        unit_checks={k: t for k, t in y.items() if k != "unit_bbox"},
    ), state


def restore(image, p, row, e, info, state, out):
    from .instrument_scene import same, location
    from . import emitting_rows as er

    s, proof = out
    g = e["group"]
    d = g[0]
    verified = p["status"] == "candidate"
    # When there is another readout of a similar size, association needs
    # to happen in the scene layer instead of the single-instrument path.
    polys = np.stack([np.asarray(item["poly"]) for item in g[:5]])
    xy = np.median(polys, axis=0)
    wh = np.array(image.shape[1::-1])
    b = er.bounds(xy, wh)
    if not same(row["rect"], b) or not info:
        return p
    if verified and p["kind"] == "digital":
        if (
            not same(location(p), b)
            or p.get("unit")
            or p.get("text") != s
            or not isinstance(p.get("value"), (float, int))
            or abs(p["value"] - float(s)) > 1.0e-6
        ):
            return p
        q = {k: v for k, v in p.items() if k not in ("instruments", "instrument_count", "measurements")}
    else:
        if verified:
            if (
                p["kind"] != "pointer"
                or proof["distinct"] < 4
                or proof["votes"] < 19
                or proof["strong"] < 11
            ):
                return p
            if not (
                len(g) >= 4
                and d["conf"] > 0.84
                and row["height"] >= 28
                and abs(xy[1, 1] - xy[0, 1]) > abs(xy[1, 0] - xy[0, 0]) * 1.4
            ):
                return p
            if not (info["unit_checks"].get("v_strokes") or info["unit_checks"].get("models", 0) >= 3):
                return p
        if e["votes"]["states"][0] < 0.55:
            return p
        if len(g) < 3 or d["conf"] < 0.775 or d["height"] < 22 or max(t["width"] for t in g) < 58:
            return p
        ang = math.degrees(math.atan2(*(xy[1] + xy[2] - xy[0] - xy[3])[::-1]))
        q = dict(
            kind="digital",
            status="candidate",
            read_path="verified_segment_strip",
            text=s,
            value=float(s),
            digit_string=s.lstrip("-").replace(".", ""),
            instrument_type="digital_meter",
            instrument_type_source="digit_row_and_symbols",
            bbox=b,
            primary_row_bbox=b,
            classification=dict(
                family="digital", source="digit_strip_and_legend", previous_family=p.get("kind")
            ),
            rotation_deg=round(ang, 3),
        )
        if "scene_route" in p:
            q["scene_route"] = p["scene_route"]
        labels = e["votes"]["labels"]
        if "." in s and "dot" in labels:
            q["decimal_point"] = (np.asarray(labels["dot"]["center"]) / wh).tolist()
        if s.startswith("-") and "sign" in labels:
            q["negative_sign"] = (np.asarray(labels["sign"]["center"]) / wh).tolist()
        if box := row.get("rect"):
            h = d["height"]
            rim = (np.array([-0.32, -0.32, 0.42, 0.31]) * h) / np.tile(wh, 2)
            q["screen_bbox"] = np.clip(np.asarray(b) + rim, 0.0, 1.0).tolist()
        if verified:
            proof = dict(
                proof, prior_path=p.get("read_path"), prior_kind=p.get("kind"), prior_value=p.get("value")
            )
    q.update(info)
    q.update(
        quantity=UNIT_QUANTITY.get(info["unit"]),
        reading_basis="with_unit",
        strip_review=proof,
        estimate_only=True,
        experimental=True,
        confidence=None,
        confidence_calibrated=False,
        alarm=None,
        acceptance_passed=False,
    )
    if state:
        q.update(
            display_state=state["word"].lower(),
            state_evidence=state,
            review_required=True,
            optical_only=True,
        )
    if info["unit_evidence"] == "rectified_annunciator" and not info["unit_checks"].get("models"):
        q.update(review_required=True, optical_only=True)
    return inspection_result(q)


def evaluate(reader, image, p, row, e, folder, supplement=False):
    from . import input_ports, panel_roles

    out = consensus(image, e)
    if not out:
        return p
    if p["kind"] == "digital" and p["status"] == "candidate" and p.get("text") != out[0]:
        return p
    info, state = adjacent(reader, image, e["group"], e, folder, reader._over_budget, supplement)
    if reader._over_budget() or not info:
        return p
    y = restore(image, p, row, e, info, state, out)
    if y is p:
        return p
    if y.get("unit") in ("µA", "mA", "A") and not y.get("review_required"):
        y = input_ports.attach(reader, image, y)
    if reader._over_budget():
        return p
    return panel_roles.result_pack(p, [y], []) if p.get("instruments") else y


def review(reader, image, p, layout, folder):
    expired = reader._over_budget
    row = primary(p, layout)
    path = folder / es.WEIGHT
    if not row or expired() or not path.is_file() or not reader.control_screen or not reader.pixel_screen:
        return p
    model = es.load(path)
    choices = []
    for g in proposals(reader, image, row):
        if expired():
            return p
        record = collect(reader, image, g, model)
        if not record or expired():
            continue
        if consensus(image, record):
            choices.append(record)
    if len(choices) != 1 or expired():
        return p
    return evaluate(reader, image, p, row, choices[0], folder, True)
