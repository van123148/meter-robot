"""Separate annunciators from the measured row on a passive segmented LCD."""

import re
import cv2
import numpy as np
from .measurement_units import inspection_result, UNIT_QUANTITY
from .instrument_scene import valid_box


def crop(image, box):
    if not valid_box(box):
        return
    lim = np.tile(image.shape[1::-1], 2)
    x, y, r, b = np.clip(np.rint(np.asarray(box) * lim), 0, lim).astype(int)
    if b - y < 20 or r - x < 28 or not 0.95 < (r - x) / (b - y) < 7:
        return
    gray = cv2.cvtColor(image[y:b, x:r], cv2.COLOR_BGR2GRAY)
    black, bg = np.percentile(gray, [9, 69])
    if bg - black < 29:
        return
    return (x, y, r, b), float(bg), float(bg - black)


def dots(mask):
    # In units of one hundredth of the height of the main digits. The
    # caller remaps a 1.20 high strip, leaving 0.10 above and below.
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    comps = [
        (int(x), int(y), int(x + w), int(y + h), int(area)) for x, y, w, h, area in stats[1:] if area >= 3
    ]

    def long(c):
        x, y, r, b, n = c
        return (
            x > 1
            and r < mask.shape[1] - 1
            and 14 <= r - x <= 60
            and 2 <= b - y <= 18
            and (r - x) > 2.12 * (b - y)
            and 24 <= 0.5 * (b + y) <= 97
            and n > 0.44 * (r - x) * (b - y)
        )

    bars = list(filter(long, comps))
    if len(bars) != 1:
        return
    x, y, r, b, n = bars[0]
    w = r - x
    h = b - y
    if x < mask.shape[1] - 86 or r > mask.shape[1] - 2 or w < 20 or h > 10 or w < 4 * h:
        return
    # DC is a continuous bar over a set of short, co-linear dashes.
    parts = sorted(
        [
            z
            for z in comps
            if z[0] >= x - 0.11 * w
            and z[2] <= r + 0.11 * w
            and 0.09 * w <= z[2] - z[0] <= 0.41 * w
            and b <= z[1] <= b + max(7.0, 1.52 * h)
            and max(1.0, 0.36 * h) <= z[3] - z[1] <= max(6.0, 1.9 * h)
        ]
    )
    if not 3 <= len(parts) <= 4:
        return
    if max(z[1] for z in parts) - min(z[1] for z in parts) > max(2.0, 0.55 * h):
        return
    if max(abs(parts[0][0] - x), abs(parts[-1][2] - r)) > 0.13 * w:
        return
    gaps = [v[0] - u[2] for u, v in zip(parts, parts[1:])]
    if min(gaps) < 1 or max(gaps) > 0.255 * w or max(gaps) - min(gaps) > 0.14 * w:
        return
    lengths = [q[2] - q[0] for q in parts]
    if max(lengths) > 1.9 * min(lengths):
        return
    # Confirm a pair of taller characters immediately above or below.
    for d in (-1, 1):
        letters = sorted(
            [
                z
                for z in comps
                if z[0] >= x - 0.17 * w
                and z[2] <= r + 0.17 * w
                and 0.18 * w <= z[2] - z[0] < 0.69 * w
                and 0.31 * w <= z[3] - z[1] <= 1.0 * w
                and (0 <= y - z[3] <= 0.24 * w if d < 0 else 0 <= z[1] - parts[-1][3] <= 0.24 * w)
            ]
        )
        if len(letters) != 2:
            continue
        l, t = letters
        if t[2] - l[0] < 0.69 * w or abs(l[1] - t[1]) > 0.20 * w or abs(l[3] - t[3]) > 0.21 * w:
            continue
        return dict(line=[x, y, r, b], dashes=len(parts), letters="above" if d < 0 else "below")


def dc_icon(image, p, params):
    if p.get("read_path") != "lcd_glass_primary" or not valid_box(p.get("reading_bbox")):
        return
    (x, y, r, b), bg, contrast = params
    h = b - y
    wh = np.array(image.shape[1::-1])
    left, top, right, end = np.asarray(p["reading_bbox"]) * np.tile(wh, 2)
    if not 0.16 * h < x - left < 0.84 * h or not (r - 0.1 * h < right < r + 0.25 * h):
        return
    if (p.get("screen_review") or {}).get("sign_votes", 0) >= 3:
        return
    m = h / 100.0
    band = np.float32([[m, 0, x - 1.21 * h], [0, m, y - 0.1 * h]])
    a = cv2.warpAffine(
        image,
        band,
        (121, 120),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    votes = []
    for t in (0.39, 0.49, 0.58, 0.66, 0.74):
        check = dots(np.uint8(gray < bg - t * contrast))
        if check is None:
            continue
        l, y1, r1, b1 = check.pop("line")
        if abs(band[0, 2] + l * m - left) > 0.19 * h:
            continue
        check.update(
            solid_bbox=((np.array([l, y1, r1, b1]) * m + np.tile(band[:, 2], 2)) / np.tile(wh, 2)).tolist()
        )
        votes.append(check)
    if len(votes) < 2 or len({v["letters"] for v in votes}) != 1:
        return
    return dict(votes[len(votes) // 2], thresholds=len(votes), method="solid_and_dashed_dc")


def suffix_box(image, p, params):
    if not valid_box(p.get("primary_row_bbox")) or not valid_box(p.get("unit_bbox")):
        return
    (x, y, r, b), bg, contrast = params
    h = b - y
    lim = np.tile(image.shape[1::-1], 2)
    a, c, z, d = np.array(p["primary_row_bbox"]) * lim
    i, j, e, f = np.array(p["unit_bbox"]) * lim
    if not (
        abs(x - a) < 0.23 * h
        and abs(y - c) < 0.24 * h
        and abs(b - d) < 0.24 * h
        and z + 0.025 * h < i < e < r + 0.09 * h
        and 0.04 * h < e - i < 0.40 * h
        and y + 0.04 * h < j < f < b
        and 0.04 * h <= f - j <= 0.35 * h
        and 0.26 * h < r - z < 0.92 * h
        and r - z < 0.47 * (z - a)
    ):
        return
    return int(round(z))


def separator(image, params, z):
    (x, y, r, b), bg, contrast = params
    h = b - y
    l = max(x, z - round(0.28 * h))
    gray = cv2.cvtColor(image[y:b, l:r], cv2.COLOR_BGR2GRAY)
    start = max(0, int(z - l - 0.115 * h))
    end = min(gray.shape[1], int(z - l + 0.076 * h))
    cnt = (gray < bg - 0.54 * contrast).sum(0)
    if end - start < 2:
        return
    best = np.flatnonzero(cnt[start:end] <= 0.085 * h) + start
    if len(best) < 0.025 * h:
        return
    k = int(best[np.argmin(np.abs(best - (z - l)))])
    # Require a full-height digit before the gap, and no comparably
    # long stem beyond it. The thin digit 1 may lean in either direction.
    if k < 0.13 * h or gray.shape[1] - k < 0.25 * h:
        return

    def tall(mask):
        for slope in (-0.30, -0.19, -0.10, 0, 0.10, 0.19, 0.30):
            width = mask.shape[1]
            a = cv2.warpAffine(
                mask,
                np.float32([[1, slope, 0.32 * h], [0, 1, 0]]),
                (width + int(0.68 * h), h),
                flags=cv2.INTER_NEAREST,
            )
            q = cv2.dilate(a, np.ones((1, max(3, int(0.075 * h))), np.uint8))
            if np.max(np.minimum(q[: h // 2].mean(0), q[h // 2 :].mean(0))) > 0.43:
                return True
        return False

    if not tall(np.uint8(gray[:, :k] < bg - 0.53 * contrast)):
        return
    # The black rim of the glass can border the decoded box. A real
    # stroke has a brighter background on both sides, even when tilted.
    side = gray[:, k:]
    span = max(5, int(0.34 * h)) | 1
    arm = np.ones((1, span), "u1")
    left_bg = cv2.dilate(side, arm, anchor=(span - 1, 0), borderType=cv2.BORDER_REPLICATE)
    right_bg = cv2.dilate(side, arm, anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
    edge = cv2.subtract(np.minimum(left_bg, right_bg), side)
    actual = (edge > max(6.0, 0.23 * contrast)) & (side < bg - 0.38 * contrast)
    # A connected strip on the rim continuing beyond both the top and
    # bottom of the row is not a pair of LCD electrodes. Never drop
    # a separated pair or a component ending within the digit height.
    _, ids, stats, _ = cv2.connectedComponentsWithStats(actual.astype("u1"))
    for n, (xx, yy, ww, hh, _) in enumerate(stats[1:], 1):
        if (
            yy == 0
            and hh == h
            and xx + ww >= side.shape[1] - 0.035 * h
            and xx > 0.23 * h
            and ww >= 0.06 * h
            and b + 0.10 * h < image.shape[0]
            and y > 0.10 * h
        ):
            ext = cv2.cvtColor(
                image[int(y - 0.1 * h) : int(b + 0.1 * h), l + k + xx : r], cv2.COLOR_BGR2GRAY
            )
            if (
                min(
                    (ext[: max(1, int(0.08 * h))] < bg - 0.38 * contrast).mean(),
                    (ext[-max(1, int(0.08 * h)) :] < bg - 0.38 * contrast).mean(),
                )
                > 0.24
            ):
                actual[ids == n] = False
    if tall(np.uint8(actual)):
        return
    return k + l


def recheck(reader, image, params, z):
    from . import field_rows as fr

    if reader._over_budget() or reader.control_screen is None:
        return []
    (x, y, r, b), bg, contrast = params
    _, net, compact, device = reader.control_screen
    quad = np.float32([[x, y], [z, y], [z, b], [x, b]])
    crops = fr.chips(image, dict(poly=quad, width=z - x, height=b - y))[:7]
    masks = []
    for chip in crops:
        gray = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY)
        lit = 255 - gray
        mask = np.uint8(np.clip((lit.astype("f") - 75.0) * 1.5, 0.0, 255.0))
        masks.append(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
    xx = fr.led_rows.tensor_images(list(crops) + masks, device)
    data = []
    for network in (net, compact):
        if reader._over_budget():
            return []
        data.append(fr.led_rows.decode_runs(network(xx)))
    return data


def review(reader, image, p):
    from .panel_roles import valid_input

    if (
        reader._over_budget()
        or p.get("kind") != "digital"
        or p.get("status") != "candidate"
        or not valid_input(p)
    ):
        return p
    if p.get("instruments"):
        if len(p["instruments"]) != 1 or p.get("selected_instrument") is not None:
            return p
        item = p["instruments"][0]
        if (
            not isinstance(item, dict)
            or item.get("instruments")
            or any(item.get(k) != p.get(k) for k in ("text", "unit", "value", "status", "kind"))
        ):
            return p
        out = review(reader, image, item)
        if out is item:
            return p
        from .panel_roles import result_pack

        return result_pack(p, [out], [])
    if p.get("channels") or p.get("active_range") or p.get("selected_channel") is not None:
        return p
    text = p.get("text")
    if not isinstance(text, str) or not re.fullmatch(
        r"-?(?:[0-9]{1,7}(?:\.[0-9]{1,6})?|\.[0-9]{1,6})", text
    ):
        return p
    if not isinstance(p.get("value"), (int, float)) or abs(p["value"] - float(text)) > 1.0e-6:
        return p
    if not text.startswith("-") and not (text.endswith("1") and p.get("unit_bbox") is not None):
        return p
    params = crop(image, p.get("bbox"))
    if not params:
        return p
    if text.startswith("-"):
        note = dc_icon(image, p, params)
        if note:
            new = text[1:]
            return inspection_result(
                dict(
                    p,
                    text=new,
                    value=float(new),
                    symbol_review=dict(note, previous_text=text),
                    reading_bbox=p["bbox"],
                    estimate_only=True,
                    acceptance_passed=False,
                    alarm=None,
                    confidence=None,
                    confidence_calibrated=False,
                    experimental=True,
                )
            )
    if (
        text.endswith("1")
        and len(text.replace(".", "").lstrip("-")) >= 4
        and not text.startswith("-")
        and text[-2] != "."
        and p.get("unit_source") in (None, "lcd_glyph_consensus")
        and p.get("unit") in UNIT_QUANTITY
        and not any(p.get(t) for t in ("unit_evidence", "unit_checks", "observed_unit"))
    ):
        z = suffix_box(image, p, params)
        gap = separator(image, params, z) if z else None
        if gap is not None:
            return corrected_end(reader, image, p, params, gap)
    return p


def raised_letters(image, params, z):
    (x, y, r, b), bg, contrast = params
    h = b - y
    side = cv2.cvtColor(image[y:b, z:r], cv2.COLOR_BGR2GRAY)
    radius = max(7, round(0.25 * h)) | 1
    ink = cv2.morphologyEx(side, cv2.MORPH_BLACKHAT, np.ones((radius, radius), "u1"))
    tags = []
    for t in (0.29, 0.38, 0.46, 0.56):
        mask = np.uint8((ink > max(7.0, t * contrast)) & (side < bg - 0.25 * contrast))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for k, (u, v, dx, dy, n) in enumerate(stats[1:], 1):
            if not (
                0.03 * h < u < side.shape[1] - 0.04 * h
                and 0 < v
                and v + dy < h
                and 0.09 * h < dy < 0.31 * h
                and 0.055 * h < dx < 0.31 * h
                and 0.18 <= n / (dx * dy) <= 0.76
                and n > 8
            ):
                continue
            # Do not strip a live SI prefix or accept one piece of a larger symbol.
            other = labels[max(0, int(v - 0.09 * dy)) : int(v + dy + 0.03 * dy), max(0, int(u - dy)) : u]
            if np.sum((other != 0) & (other != k)) > 0.11 * dx * dy:
                continue
            if np.sum(labels[v : v + dy, u + dx : u + dx + int(dy * 0.58)] > 0) > 0.09 * dx * dy:
                continue
            tags.append(
                dict(
                    xy=np.array([z + u + 0.5 * dx, y + v + 0.5 * dy]),
                    axes=np.diag([dx, dy]).astype(float),
                    bbox=[int(z + u), int(y + v), int(z + u + dx), int(y + v + dy)],
                    threshold=t,
                    peak=int(np.percentile(ink[labels == k], 80)),
                    gain=float(np.median(ink[labels == k]) / contrast),
                )
            )
    return tags


def corrected_end(reader, image, p, params, gap):
    from . import field_rows as fr, mode_legend

    text = p["text"][:-1]
    votes = recheck(reader, image, params, gap)
    if not votes or reader._over_budget():
        return p
    count = sum(t == text and score > 0.76 for t, score in votes[0][:7])
    if count < 3 or sum(t == text for t, s in votes[0][:7]) < 5:
        return p
    if any(t != text and s > 0.91 for t, s in votes[0][:7]):
        return p
    if any(t == p["text"] and s > 0.77 for g in votes for t, s in g):
        return p
    tags = raised_letters(image, params, gap)
    if not 2 <= len(tags) <= 24 or reader._over_budget():
        return p
    folder = reader.root / "models"
    labels = fr.printed(image, tags, folder, reader._over_budget)
    if not labels or len({c[1] for c in labels}) != 1:
        return p
    k, unit, n, score, _ = max(labels, key=lambda u: (u[2], u[3]))
    if unit not in UNIT_QUANTITY or n < 3 or score < 0.865:
        return p
    old = p["unit"]
    if old != unit and (
        score < 0.965 or old in ("m" + unit, "µ" + unit, "k" + unit, "M" + unit, "n" + unit)
    ):
        return p
    words = mode_legend.read(image, tags, folder, reader._over_budget)
    strong = [
        (q, d)
        for q, d in zip(tags, words or [])
        if d and d.get("unit") and d["hits"] >= 6 and d["score"] > 0.92
    ]
    if (
        reader._over_budget()
        or len({q["threshold"] for q, d in strong if d["unit"] == unit}) < 2
        or any(t["unit"] != unit for _, t in strong)
        or max(q["gain"] for q, _ in strong) < 0.48
    ):
        return p
    # A brighter letter may be below an unpowered mode legend. Demand
    # a measurable contrast separation before changing a proposed unit.
    if old != unit:
        (_, _, _, _), bg, C = params
        l, t, r, b = np.rint(np.asarray(p["unit_bbox"]) * np.tile(image.shape[1::-1], 2)).astype(int)
        alt = image[t:b, l:r]
        if not alt.size:
            return p
        ink = np.percentile(cv2.cvtColor(alt, cv2.COLOR_BGR2GRAY), 10)
        if bg - ink > 0.51 * C or tags[k]["gain"] < 0.65:
            return p
    box = list(p["bbox"])
    box[2] = float(gap / image.shape[1])
    info = dict(
        method="annunciator_outside_row",
        previous_text=p["text"],
        previous_unit=old,
        views=count,
        unit_models=n,
        unit_votes=len(strong),
        glyph=round(float(score), 4),
    )
    out = {
        k: v
        for k, v in p.items()
        if k
        not in (
            "normalized_text",
            "measurements",
            "reading_bbox",
            "reading_unit",
            "polygon",
            "unit_support",
            "ctc_agreement",
            "digit_ctc_agreement",
            "digit_evidence",
            "digit_confidence",
            "digit_boxes",
            "symbol_boxes",
            "decimal_votes",
            "unit_inferred",
        )
    }
    out.update(
        text=text,
        value=float(text),
        digit_string=text.replace(".", ""),
        bbox=box,
        reading_bbox=box,
        unit=unit,
        quantity=UNIT_QUANTITY[unit],
        unit_evidence="isolated_live_suffix",
        unit_source="visible_display_glyph",
        unit_bbox=(np.array(tags[k]["bbox"]) / np.tile(image.shape[1::-1], 2)).tolist(),
        reading_basis="with_unit",
        symbol_review=info,
        digit_evidence="segment_gap_and_row_transcription",
        confidence=None,
        confidence_calibrated=False,
        acceptance_passed=False,
        estimate_only=True,
        experimental=True,
        alarm=None,
    )
    return inspection_result(out)
