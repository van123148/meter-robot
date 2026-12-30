"""Inspect foreground and background colour across two candidate rows.

Only a regular, unbroken pane justifies reading secondary fields of the
same instrument together. A pair of nearby numeric rows is insufficient.
"""

from collections import Counter
import numpy as np
import cv2
from . import (
    control_readout as labels,
    panel_roles as roles,
    unit_badges as badges,
    verify_caption as letters,
)
from .instrument_scene import valid_box, same
from .measurement_units import UNIT_QUANTITY, live_reading, inspection_result


def patch_levels(tile, preferred=None):
    """Dominant BGR colour in the gap, excluding the printed digits."""
    words = tile.reshape(-1, 3)
    code = words.astype(np.int32) // 24
    seq = code[:, 0] * 256 + code[:, 1] * 16 + code[:, 2]
    counts = np.bincount(seq)
    best = counts.argmax()
    if preferred is not None:
        near = words[np.max(abs(words - preferred), axis=1) < 38]
        if len(near) > 0.24 * len(words):
            return np.median(near, axis=0)
    ink = words[seq == best]
    return np.median(ink, axis=0)


def continuity(a, main, sub):
    """Measure a strip parallel to each row in the principal row plane."""
    ref = labels.reference_basis(a, main)
    second = labels.reference_basis(a, sub)
    if not ref or not second:
        return
    p, x, w, h = ref
    q, z, v, g = second
    if min(h, g) < 10 or h > 1.5 * w or x @ z < 0.914:
        return
    d = np.asarray([-x[1], x[0]])
    shift = (q - p) @ x / w
    step = (q - p) @ d / h
    # The outer rectangle of a slanted line overestimates its height.
    if not sub.get("display_corners") and main.get("display_corners") and abs(x[1]) > 0.10:
        g = max(g * 0.52, g - x[0] * abs(x[1]) * v)
    if not (
        0.59 <= abs(step) <= 2.37 and abs(shift) < 0.51 and 0.19 < v / w < 0.835 and 0.23 < g / h < 0.913
    ):
        return
    if shift + v / w / 2 < -0.45 or shift - v / w / 2 > 0.45:
        return
    if step < 0:
        d = -d
    n = 92
    scale = w / n
    levels = 64
    m = np.column_stack([x * scale, d * (abs(step) * h / levels)])
    mat = np.column_stack([m, p - m @ np.array([n / 2, 19.0])])
    area = cv2.warpAffine(
        a, mat, (n, levels + 39), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=1
    )
    # Prefer the part of the main row directly above the candidate.
    offset = int(round(n * shift + n / 2))
    delta = max(10, int(0.45 * n * v / w))
    col = slice(max(0, offset - delta), min(n, offset + delta + 1))
    top, bottom = area[7:32], area[levels + 10 : levels + 29, col]
    s = patch_levels(top)
    t = patch_levels(bottom, s)
    spread = np.linalg.norm(s - t)
    cut = area[19 : 20 + levels].astype(np.float32)
    grad = np.linspace(s, t, levels + 1)[:, None, :]
    near = np.max(abs(cut - grad), axis=2)
    # A thin drawn rule may separate displayed fields. A thick bezel
    # should produce a sustained horizontal colour discontinuity.
    share = (near < 40).mean(1)
    inside = share[15:52]
    run = max(
        (
            i
            for i in range(1, 10)
            if np.any(np.convolve((inside < 0.17).astype(float), np.ones(i), "valid") >= i)
        ),
        default=0,
    )
    band = round(float((inside > 0.32).mean()), 4)

    def signal(zone, bg):
        v = np.mean(zone, axis=-1) - np.mean(bg)
        return float(
            np.percentile(v, 91) if np.percentile(v, 91) > -np.percentile(v, 9) else np.percentile(v, 9)
        )

    return dict(
        row_height_ratio=round(float(g / h), 4),
        width_ratio=round(float(v / w), 4),
        offset=round(float(shift), 4),
        separation=round(float(step), 4),
        colour_distance=round(float(spread), 2),
        background_share=band,
        break_length=run,
        foreground=[round(signal(top, s), 2), round(signal(bottom, t), 2)],
    )


def coherent(proof):
    if not proof:
        return False
    a, b = proof["foreground"]
    return (
        proof["colour_distance"] < 78
        and proof["background_share"] > 0.79
        and proof["break_length"] <= 3
        and a * b > 0
        and min(abs(a), abs(b)) >= 19
        and 0.45 < abs(a / b) < 2.22
        and proof["width_ratio"] < 0.752
        and proof["row_height_ratio"] < 0.797
        and abs(proof["offset"]) < 0.405
        and abs(proof["separation"]) < 2.15
    )


def lettering(reader, a, row, peers):
    """A numeric-only recognizer can turn lettering into a plausible integer.
    Confirm long alphabetic transcriptions without any brand dictionary.
    """
    expired = reader._over_budget
    if (
        not peers
        or expired()
        or row.get("unit")
        or row.get("unit_bbox")
        or row.get("read_path") not in ("small_luminous_digits", "perspective_led_row")
        or sum(i.isdigit() for i in (row.get("text") or "")) < 3
    ):
        return
    x, y, r, t = np.rint(np.array(row["bbox"]) * np.tile(a.shape[1::-1], 2)).astype(int)
    h = t - y
    w = r - x
    if min(x, y) < 0 or h < 10 or not 1.84 * h < w < 7.1 * h:
        return
    if not any(
        (b[3] - b[1]) * a.shape[0] > h * 1.56
        and y > b[3] * a.shape[0]
        and abs(x + 0.5 * w - (b[0] + b[2]) * 0.5 * a.shape[1]) < 0.97 * (b[2] - b[0]) * a.shape[1]
        and y < (b[3] + 2.96 * (b[3] - b[1])) * a.shape[0]
        for d in peers
        for b in (d["bbox"],)
    ):
        return
    surface = a[y:t, x:r]
    if surface.size == 0:
        return
    sample = surface[:: max(1, h // 170), :: max(1, w // 354)]
    hi = sample.max(2)
    colour = float(np.mean(((hi - sample.min(2)) > 50) & (hi > 118)))
    if colour < 0.046:
        return
    ocr = getattr(getattr(reader, "pointer", None), "ocr", None)
    if not callable(getattr(ocr, "recognize", None)):
        return
    votes = Counter()
    crops = set()
    styles = set()
    high = 0
    count = 0
    for pad in (0.0, 0.096, 0.203):
        m = round(h * pad)
        cut = a[max(0, y - m) : t + m, max(0, x - m) : r + m]
        step = 70 / cut.shape[0]
        chip = cv2.resize(cut, None, fx=step, fy=step, interpolation=cv2.INTER_CUBIC)
        grey = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY)
        for mode, c in enumerate(
            (grey, 255 - grey, 255 - cv2.normalize(chip.max(2), None, 0, 255, cv2.NORM_MINMAX))
        ):
            if expired():
                return
            result = ocr.recognize(c, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-", detail=1)
            if len(result) != 1:
                continue
            _, text, score = result[0]
            if any(t.isdigit() for t in text) and score > 0.32:
                return
            if len(text) < 4 or not text.isalpha():
                continue
            count += 1
            if score < 0.57:
                continue
            votes[text] += 1
            crops.add(pad)
            styles.add(mode)
            high += int(score > 0.81)
    if count < 8 or not votes or len(crops) < 3 or len(styles) < 2 or high < 3:
        return
    best, n = votes.most_common(1)[0]
    if n < 4 or sum(votes.values()) < 6:
        return
    return dict(
        role="printed_lettering",
        bbox=row["bbox"],
        evidence="alphabetic_crops",
        character_views=count,
        matching_views=n,
        ocr_candidate=best,
        colour_share=round(colour, 3),
    )


def local_symbol(reader, a, main, side, monochrome=False):
    """A free-standing symbol in the narrow gap above or below the digits.
    Require multiple optical thresholds, visible sides and two context nets.
    """
    folder = reader.root / "models"
    path = folder / badges.WEIGHT
    expired = reader._over_budget
    if expired() or not path.is_file():
        return
    if monochrome:
        # Monochromatic evidence on saturated backlit panels. Only warp the
        # small digit neighborhood, never allocate a full frame float buffer.
        original_dims = a.shape[1::-1]
        view = badges.patch(a, main)
        if not view:
            return
        _, _, matrix, width, _ = view
        plane = cv2.warpAffine(
            a, matrix, (width + 208, 308), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=1
        )
        gray = plane.max(2) if monochrome == "peak" else cv2.cvtColor(plane, cv2.COLOR_BGR2GRAY)
        a = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        main = dict(main)
        main.pop("display_corners", None)
        main["bbox"] = [77 / (width + 208), 120 / 308, (77 + width) / (width + 208), 184 / 308]
    candidates = badges.scores(a, main, badges.model(path), expired, nearby=True)
    results = []
    for q in candidates:
        if (
            q["side"] != side
            or q["token"] not in ("A", "V")
            or not 0.41 <= abs(q["gap"]) <= 0.83
            or q["height"] < 5.0
            or q["floor"] < 0.85
            or q["mean"] < 0.951
            or q["box"][3] > 19
            or q["fill"] > 0.86
        ):
            continue
        if any(same(q["bbox"], z["bbox"]) for z, _ in results):
            continue
        support = [
            z
            for z in candidates
            if z["token"] == q["token"]
            and z["side"] == side
            and same(z["bbox"], q["bbox"])
            and z["mean"] > 0.842
            and z["floor"] > 0.59
        ]
        if len(support) < 2 or len({z["cut"] for z in support}) < 2:
            continue
        if any(z["mean"] > 0.76 and z["side"] == side and z["token"] != q["token"] for z in candidates):
            continue
        proof = letters.corroborate(a, main, q, folder, expired)
        if not proof or proof["whole_score"] < 0.938 or proof["whole_floor"] < 0.75:
            continue
        if q["token"] == "A" and proof.get("inner_stroke", 0) < 0.15:
            continue
        results.append(
            (
                q,
                dict(
                    proof,
                    token=q["token"],
                    side=side,
                    views=len(support),
                    centre_score=q["mean"],
                    height=q["height"],
                ),
            )
        )
    if len(results) == 1:
        q, proof = results[0]
        if monochrome:
            x, y, l, t = q["box"]
            quad = (
                np.array([[x, y], [x + l, y], [x + l, y + t], [x, y + t]]) @ matrix[:, :2].T
                + matrix[:, 2]
            )
            box = np.r_[quad.min(0), quad.max(0)] / np.tile(original_dims, 2)
            if not valid_box(box):
                return
            q = dict(q, bbox=box.tolist())
            proof = dict(proof, height=round(float(t * view[4] / 64), 2), monochrome=True)
        if proof["height"] < 5:
            return
        return q, proof


def typed(row):
    return (
        row.get("kind") == "digital"
        and live_reading(row)
        and valid_box(row.get("bbox"))
        and roles.valid_input(row)
        and not any(
            row.get(k)
            for k in (
                "controller_legends",
                "station_id",
                "configured_range",
                "unit_multiplier",
                "role",
                "channels",
                "primary_instrument",
                "instruments",
                "active_range",
                "target_face",
                "frozen_value",
                "voltage_prefix_uncertain",
            )
        )
    )


def companion(reader, a, main, sub, evidence):
    """Keep an independently transcribed non-primary display as a channel."""
    if not coherent(evidence) or reader._over_budget():
        return
    if (
        not main.get("unit")
        and not main.get("unit_bbox")
        and not main.get("observed_unit")
        and evidence["separation"] > 1.24
    ):
        from .field_review import publish_unit

        badge = local_symbol(reader, a, main, "below")
        if badge:
            q, n = badge
            if q["bbox"][3] < sub["bbox"][1]:
                main = publish_unit(main, q["token"], "adjacent_isolated_letter", q["bbox"], n)
    if UNIT_QUANTITY.get(main.get("unit")) not in ("current", "voltage"):
        return
    if not valid_box(main.get("unit_bbox")):
        return
    unit = sub.get("unit")
    if unit in ("Hz", "kHz", "MHz", "mHz", "°C", "°F"):
        if not valid_box(sub.get("unit_bbox")):
            return
        if same(sub["unit_bbox"], main["unit_bbox"]):
            return
        reason = "secondary_quantity"
    elif (
        not unit
        and not sub.get("unit_bbox")
        and not sub.get("observed_unit")
        and evidence["width_ratio"] < 0.565
        and evidence["separation"] > 0.0
        and main.get("read_path")
        in (
            "complete_screen_context",
            "control_window",
            "rectified_lcd_cell",
            "perspective_led_row",
            "measurement_row",
            "lcd_verified_row",
        )
        and sub.get("read_path")
        in ("perspective_led_row", "control_window", "rectified_lcd_cell", "complete_screen_context")
        and evidence["colour_distance"] < 41
        and evidence["background_share"] > 0.81
        and evidence["break_length"] <= 2
    ):
        # For an unlabelled secondary mode require compact spacing or a
        # contrasting LCD with closely matching foreground and background.
        v, w = evidence["foreground"]
        if not (
            (
                0.59 < evidence["separation"] < 0.982
                and abs(evidence["offset"]) < 0.25
                and v < 0
                and w < 0
                and min(-v, -w) > 45
                and evidence["row_height_ratio"] < 0.78
            )
            or (
                evidence["row_height_ratio"] < 0.63
                and v > 55
                and w > 55
                and abs(v - w) < 55
                and 1.12 < evidence["separation"] < 2.05
            )
        ):
            return
        reason = "smaller_readout_on_same_glass"
    else:
        return
    if sub.get("unit") and UNIT_QUANTITY[sub["unit"]] == UNIT_QUANTITY[main["unit"]]:
        return
    ch = {
        k: v
        for k, v in sub.items()
        if k not in ("instruments", "measurements", "auxiliary_regions", "instrument_count")
    }
    return inspection_result(
        dict(
            main,
            channels=[dict(ch, role="secondary")],
            display_layout=dict(**evidence, decision=reason),
            acceptance_passed=False,
            alarm=None,
        )
    )


def grouped(reader, image, prior):
    if prior.get("status") != "multi_display" or prior.get("reason") != "multiple_instruments":
        return prior
    rows = prior.get("instruments") or []
    if not (2 <= len(rows) <= 7 and all(typed(r) for r in rows)):
        return prior
    aux = []
    eligible = []
    for k, z in enumerate(rows):
        mark = lettering(reader, image, z, rows[:k] + rows[k + 1 :])
        if reader._over_budget():
            return prior
        if mark:
            aux.append(mark)
        else:
            eligible.append(z)
    if not eligible:
        return prior
    candidates = []
    for i, main in enumerate(eligible):
        for j, sub in enumerate(eligible):
            if i == j:
                continue
            proof = continuity(image, main, sub)
            if coherent(proof):
                candidates.append((i, j, proof))
    used = Counter(k for i, j, _ in candidates for k in (i, j))
    gone = set()
    for i, j, proof in candidates:
        if used[i] != 1 or used[j] != 1:
            continue
        row = companion(reader, image, eligible[i], eligible[j], proof)
        if reader._over_budget():
            return prior
        if not row:
            continue
        eligible[i] = row
        gone.add(j)
    if not gone and not aux:
        return prior
    return roles.result_pack(prior, [z for i, z in enumerate(eligible) if i not in gone], aux)


def frequency_channel(reader, image, result):
    """A recovered high-contrast main row may have an unambiguous Hz sub-row.
    Preserve every review block; nothing here can promote it to live status.
    """
    if (
        result.get("kind") != "digital"
        or result.get("reason") != "multiple_instruments"
        or result.get("status") != "multi_display"
        or result.get("value") is not None
        or len(result.get("instruments") or []) != 2
        or result.get("channels")
    ):
        return result
    for row in [result, *result["instruments"]]:
        if (
            row.get("selected_channel") is not None
            or row.get("selected_instrument") is not None
            or row.get("alarm") is not None
            or any(
                row.get(k)
                for k in (
                    "scene_incomplete",
                    "unresolved_windows",
                    "reacquire_recommended",
                    "station_id",
                    "active_range",
                    "unit_conflict",
                    "lead_evidence",
                    "input_ports",
                    "wiring_conflict",
                    "active_terminal",
                    "controller_legends",
                    "display_state",
                    "frozen_value",
                    "state",
                    "channels",
                    "acceptance_passed",
                    "requested_quantity",
                    "requested_quantities",
                    "selector_evidence",
                    "ambiguous_target",
                    "target_face",
                    "configured_range",
                    "role",
                    "unit_multiplier",
                    "multirange_evidence",
                )
            )
        ):
            return result
    source = [r for r in result["instruments"] if r.get("optical_only") and r.get("review_required")]
    if len(source) != 1:
        return result
    p = source[0]
    checks = p.get("sequence_checks") or {}
    if (
        p.get("status") != "candidate"
        or p.get("kind") != "digital"
        or p.get("read_path") != "control_window"
        or p.get("measurements")
        or p.get("unit") not in ("V", "A", "mV", "mA", "µA", "µV")
        or checks.get("corroboration") != "inverted_cell_check"
        or checks.get("conflicting_sign")
        or checks.get("landmark_votes", 0) < 10
        or checks.get("sequence_votes", 0) < 10
        or checks.get("agree", 0) < 3
        or not valid_box(p.get("unit_bbox"))
        or not valid_box(p.get("bbox"))
    ):
        return result
    small = next((r for r in result["instruments"] if r is not p), None)
    if (
        not small
        or not typed(small)
        or small.get("unit") not in ("Hz", "kHz")
        or small.get("read_path") != "control_window"
        or not valid_box(small.get("unit_bbox"))
        or small.get("bbox")[1] <= p["unit_bbox"][3]
        or not small.get("display_corners")
        or not p.get("display_corners")
    ):
        return result
    z = continuity(image, p, small)
    if (
        not z
        or not 0.73 < z["separation"] < 2.34
        or z["colour_distance"] > 25
        or z["break_length"] > 2
        or min(z["foreground"]) < 70
        or z["background_share"] < 0.846
        or z["width_ratio"] > 0.72
        or z["row_height_ratio"] > 0.79
        or abs(z["offset"]) > 0.268
    ):
        return result
    if reader._over_budget():
        return result
    small = inspection_result(
        dict(small, role="secondary", review_required=True, optical_only=True, alarm=None)
    )
    out = inspection_result(
        dict(p, channels=[small], display_layout=dict(z, decision="verified_frequency_subrow"))
    )
    out = roles.result_pack(result, [out], result.get("auxiliary_regions") or [])
    return out if out.get("review_required") and not out.get("measurements") else result


def rectified_unit(reader, image, p, layout):
    """Two detections of the complete same row must agree. Require a clear
    prefix zone in both luminance and maximum-channel views of an oblique LCD.
    """
    if not layout or not roles.valid_input(p) or p.get("read_path") != "perspective_lcd_electrodes":
        return p
    group = p.get("instruments") or [p]
    if len(group) != 1:
        return p
    item = group[0]
    if (
        not typed(item)
        or item.get("unit")
        or p.get("unit")
        or item.get("unit_bbox")
        or item.get("unit_conflict")
        or item.get("observed_unit")
        or not valid_box(item.get("screen_bbox"))
        or item.get("text") != p.get("text")
        or len(item.get("text") or "") < 3
        or item.get("displays_found") != 1
    ):
        return p
    det = [
        z
        for z in layout.get("raw", [])
        if z.get("conf", 0) > 0.76
        and z.get("category") == 1
        and (z.get("unit") or 0.0) > 0.865
        and same(z.get("rect"), item["bbox"])
    ]
    if len(det) != 1 or reader._over_budget():
        return p
    from . import field_rows, scene_route
    from .field_review import publish_unit

    rows = field_rows.search(reader, image)
    if len(rows) != 1 or not typed(rows[0]) or reader._over_budget():
        return p
    r = rows[0]
    ev = r.get("sequence_checks") or {}
    if (
        not same(r["bbox"], item["bbox"])
        or r.get("text") != item["text"]
        or not r.get("display_corners")
        or r.get("unit")
        or r.get("unit_bbox")
        or r.get("unit_conflict")
        or r.get("observed_unit")
        or ev.get("agree", 0) < 3
        or ev.get("high", 0) < 3
        or ev.get("median", 0) < 0.938
    ):
        return p
    cand = []
    for side in ("above", "below"):
        if reader._over_budget():
            return p
        a = local_symbol(reader, image, r, side, True)
        b = local_symbol(reader, image, r, side, "peak")
        if (
            not a
            or not b
            or not same(a[0]["bbox"], b[0]["bbox"])
            or a[0]["token"] != b[0]["token"]
            or min(a[0]["mean"], b[0]["mean"]) < 0.982
            or scene_route.inside(a[0]["bbox"], item["screen_bbox"]) < 0.978
        ):
            continue
        cand.append((a[0], dict(a[1], peak_check=b[1], aligned_text=r["text"])))
    if not cand or len(cand) > 1 or reader._over_budget():
        return p
    q, proof = cand[0]
    out = publish_unit(item, q["token"], "repeated_rectified_letter", q["bbox"], proof)
    return roles.result_pack(p, [out], p.get("auxiliary_regions") or [])


def repeated_letter(reader, a, main, side):
    """Require the same suffix in frame coordinates across small row offsets."""
    poly = np.asarray(main.get("display_corners"), float)
    if poly.shape != (4, 2) or not np.isfinite(poly).all():
        return
    choices = []
    for du, dv in ((0.0, 0.0), (-0.026, 0.0), (0.026, 0.0), (0.0, -0.08), (0.0, 0.08)):
        if reader._over_budget():
            return
        corners = poly + du * (poly[1] - poly[0]) + dv * (poly[3] - poly[0])
        if corners.min() < 0.0 or corners.max() > 1.0:
            continue
        q = local_symbol(reader, a, dict(main, display_corners=corners.tolist()), side)
        if not q:
            continue
        if choices and (
            choices[0][0]["token"] != q[0]["token"] or not same(choices[0][0]["bbox"], q[0]["bbox"])
        ):
            return
        choices.append(q)
    if len(choices) < 3 or min(q[0]["mean"] for q in choices) < 0.973:
        return
    v, e = max(choices, key=lambda q: q[0]["mean"])
    return v, dict(e, aligned_views=len(choices))
