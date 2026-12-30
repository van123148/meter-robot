"""Opt-in optical preview for a moving camera. Never publish measurements.

The same scene proposal models as full inspection supply candidate faces.
No frame history, external profiles, expected values or assumed units.
Every returned number is provisional. A camera should stop for inspection.
"""

import numpy as np
from . import (
    scene_route as route,
    field_review as fr,
    instrument_scene as scene,
    preview_checks as checks,
)
from .measurement_units import live_reading
from .observation_deadline import remaining


def slack(seconds):
    left = remaining()
    return left is None or left > seconds


def provisional(row):
    """Explicitly invalidate all confirmation fields, also on secondary rows."""
    banned = (
        "confirmed",
        "confirmed_value",
        "threshold_check",
        "confirmed_text",
        "alarm_status",
        "acceptance_report",
        "accepted",
        "decision",
    )
    data = {k: v for k, v in row.items() if k not in banned}
    for k in ("channels", "instruments", "readings", "displays"):
        if isinstance(data.get(k), (tuple, list)):
            data[k] = [provisional(d) if isinstance(d, dict) else d for d in data[k]]
    return dict(
        data,
        optical_only=True,
        review_required=True,
        preview_only=True,
        measurements=[],
        estimate_only=True,
        acceptance_passed=False,
        confidence_calibrated=False,
        alarm=None,
    )


def package(rows, multi, observed):
    outline = dict(
        kind="unknown",
        value=None,
        text=None,
        unit=None,
        measurements=[],
        status="unreadable",
        reason="preview_requires_inspection",
        alarm=None,
        acceptance_passed=False,
    )
    seen = []
    for row in rows:
        if not live_reading(row):
            continue
        box = scene.location(row)
        if multi and box is None:
            continue
        if box is not None and any(
            scene.same(box, scene.location(q)) for q in seen if scene.location(q) is not None
        ):
            continue
        seen.append(provisional(row))
    if not seen:
        result = outline
    elif not multi and len(seen) == 1:
        result = seen[0]
    elif len(seen) == 1:
        result = dict(outline, reason="partial_preview", instruments=seen, instrument_count=1)
    else:
        result = scene.publish(seen, outline)
    return dict(
        provisional(result),
        scene_route="camera_preview",
        preview_only=True,
        review_required=True,
        optical_only=True,
        measurements=[],
        alarm=None,
        acceptance_passed=False,
        reacquire_recommended=True,
        preview_layout=observed,
    )


def imprints(reader, image, p, attempts, q):
    folder = reader.root / "models"
    file = folder / fr.LEGEND
    if not file.is_file() or not slack(0.20) or not attempts:
        return p
    net = fr.lettering.detector(file, reader.device)
    groups = [v for v, b, a, d in attempts if fr.search.overlap(b, q["box"])[0] > 0.73]
    tested = fr.imprint.verify_prints(net, image, groups, [], reader.device, reader._over_budget)
    unit = fr.imprint.elect(tested, [])
    if (
        not unit
        or unit.get("confirmations", 0) < 2
        or unit.get("agree", 0) < 4
        or unit.get("spelling", 0) < 0.83
    ):
        return p
    return fr.publish_unit(p, unit["label"], "preview_imprint", unit["box"], fr.print_details(unit))


def dial(reader, image, b, decision):
    folder = reader.root / "models"
    device = reader.device
    if not (folder / fr.DIAL).exists() or reader.optical_dial is None or reader._over_budget():
        return
    num = reader.optical_dial.numeral
    if num is None:
        return
    prior = dict(
        kind="pointer",
        value=None,
        unit=None,
        status="unreadable",
        bbox=b,
        _enclosed_face=True,
        _panel_proposal=True,
        classification=decision,
    )
    for k, filename in enumerate((fr.DIAL, fr.VARIED)):
        if k and (not slack(0.56) or not (folder / filename).is_file()):
            break
        net = fr.landmarks.load(folder / filename, device)
        q, attempts = fr.analyze(image, prior, net, num, device, reader._over_budget, [b])
        if reader._over_budget():
            return
        if not (q and fr.update_is_supported(prior, q)):
            continue
        if q.get("fractional_conflict") or q.get("centre_zero") or q.get("marker_conflict"):
            return
        res = fr.pointer_output(image, prior, q)
        if not live_reading(res):
            continue
        from . import scale_contact

        res = scale_contact.reassemble(image, res)
        if reader._over_budget():
            return
        # A high-contrast window seam can touch the first tick even when
        # the actual needle is on the opposite half of the dial. Reject
        # one-sided steps at the arc boundary and unsupported end contact.
        printed = res.get("anchor_values") or []
        proof = res["graduation_evidence"]
        ink = proof["shaft_ink"]
        if len(printed) < 3 or printed[-1] < printed[0]:
            continue
        if min(proof["tip_position"], 1.0 - proof["tip_position"]) < 0.05:
            if ink["background_step"] > 25 and (proof["shaft_support"] < 0.91 or ink["dark"] > 0.76):
                continue
            # At the printed end stop, a perspective-shifted thin tip a fraction
            # of a division from zero must not be snapped to zero mechanically.
            if (
                0.0 < proof["tip_position"] < 0.05
                and proof["sweep_deg"] < 68
                and not proof.get("endpoint_alignment")
            ):
                continue
            if ink["reach"] > 1.45 * np.linalg.norm((np.asarray(b[2:]) - b[:2]) * image.shape[1::-1]):
                continue
        checked = checks.decimal_review(reader, image, res)
        if not checked:
            continue
        return imprints(reader, image, checked, attempts, q)


def calibrated_strip(reader, image, faces):
    """Re-register a known print using current pixels on a single instrument.
    A matched housing alone cannot identify a range or the current needle.
    """
    if not slack(0.41):
        return
    host = reader.pointer
    matcher = host.electrical_feature_matcher
    if matcher is None or not slack(0.23):
        return
    h, w = image.shape[:2]
    regions = [(0, 0, w, h)]
    if len(faces) == 1:
        box = np.clip(faces[0][1], 0.0, 1.0)
        if 0.12 < route.size(box) < 0.73:
            regions.append(tuple(np.rint(box * [w, h, w, h]).astype(int)))
    blank = dict(kind="pointer", value=None, unit=None, status="unreadable")
    matches = matcher.match(image, blank, regions=regions)
    if not matches or not slack(0.16):
        return
    first = matches[0]
    if first["ink"] < 0.57 or first["unit"] < 0.50 or first["n"] < 17 or first["quality"] < 0.69:
        return
    data = matcher.data

    def span(m):
        key = m["i"]
        a = data["values"][key]
        return str(data["units"][key]), float(np.nanmin(a)), float(np.nanmax(a))

    unit, lo, hi = span(first)
    # The strip model is trained on milliammeter arcs only.
    if unit != "mA" or hi <= lo:
        return
    relevant = [m for m in matches[:6] if m["quality"] > 0.44 * first["quality"]]
    if any(span(m) != (unit, lo, hi) for m in relevant):
        return
    detector = host.needle_crossing
    if detector is None:
        return
    readings = detector.observations(image, data, relevant)
    crossing = detector.consensus(readings)
    if not crossing or not slack(0.12):
        return
    tips = np.asarray([q["xy"][1] for q in readings])
    if np.min(tips) < 0 or np.max(tips) > 1 or np.max(np.ptp(tips, axis=0)) > 0.093:
        return
    point = crossing["tip_xy_normalized"]
    if faces and not any(b[0] <= point[0] <= b[2] and b[1] <= point[1] <= b[3] for p, b in faces):
        return
    if crossing["crossing_support"] < 0.6 or first["n"] < 22 and crossing["agreeing_prints"] < 2:
        return
    from .electrical_feature_matching import measure_shaft
    from .electrical_refinement import select, combine_crossing

    props = []
    for m in relevant[:3]:
        if not slack(0.09):
            break
        props.append(measure_shaft(image, data, m))
    early = select(blank, props, [], (w, h)) if props else blank
    if early.get("value") is not None:
        if abs(early["value"] - crossing["value"]) > 0.052 * (hi - lo):
            return
    elif crossing["agreeing_prints"] < 2 and (first["n"] < 42 or crossing["crossing_support"] < 0.85):
        return
    q = combine_crossing(early, crossing)
    if not live_reading(q):
        return
    return dict(
        q,
        print_registration=True,
        read_path="preview_registered_crossing",
        print_matches=first["n"],
        numeral_agreement=round(first["ink"], 4),
        unit_match=round(first["unit"], 4),
    )


def panels(reader, image, layout, faces, panes, rows, multi):
    family = layout["family"]["family"]
    use = [
        (p, b)
        for p, b in faces
        if p > 0.57 and not any(v > 0.61 and route.inside(c, b) > 0.61 for v, c in rows)
    ]
    if not multi:
        if family == "pointer":
            use = sorted(
                [
                    (d["score"], d["bbox"])
                    for name in ("face", "cab")
                    for d in layout.get(name, ())
                    if d["score"] > 0.43
                ],
                key=lambda t: -t[0],
            )[:1] or [(1.0, [0.0, 0.0, 1.0, 1.0])]
        elif family == "digital" and (rows or panes):
            return []
        else:
            use = use[:1]
    if (
        family == "pointer"
        and not multi
        and not rows
        and len(faces) < 2
        and layout["family"]["score"] > 0.68
    ):
        if not faces and not panes and 0.56 < image.shape[0] / image.shape[1] < 1.63:
            round_read = checks.round_face(reader, image)
            if round_read:
                return [round_read]
        known = calibrated_strip(reader, image, faces)
        if known:
            return [known]
    keep = []
    for score, b in use[:5]:
        if not slack(0.50 if keep else 0.18):
            break
        q = dial(reader, image, b, layout["family"])
        if q and live_reading(q):
            keep.append(q)
    return keep


def monitors(reader, image, layout, multi):
    rows = []
    if layout["family"]["family"] == "digital" and (not multi or len(route.features(layout)[2]) == 1):
        from .industrial_led import red_window

        red = red_window(image)
        # High saturation can coexist with a failing red-box heuristic.
        # The transcriber itself checks for active segments in each slot.
        thumb = image[:: max(1, image.shape[0] // 220), :: max(1, image.shape[1] // 260)].astype("i2")
        bright = (thumb[:, :, 2] - np.maximum(thumb[:, :, 1], thumb[:, :, 0]) > 42) & (
            thumb[:, :, 2] > 112
        )
        if red is not None or bright.mean() > 0.0013:
            p = reader.digital.illuminated_reading(image)
            if p and len(p.get("digit_string") or "") >= 2 and checks.led_fits(p, layout):
                if slack(0.24) and not multi:
                    from . import led_emission_review

                    p = led_emission_review.review(reader, image, p)
                return [p]
    if reader._over_budget():
        return []
    from . import register_context as reg

    wh = np.tile(image.shape[1::-1], 2)
    # Reuse the scene detector, then look for the dominant line in each pane.
    # A smaller number such as Hz in a corner is not the main indication.
    boxes = [(np.asarray(b) * wh, c, k == 0) for k, c, b in layout.get("panes", ()) if c >= 0.24]
    groups = reg.pane_groups(image, reader.lcd_screen, reader._over_budget, extra=boxes)
    neutral = dict(kind="digital", status="unreadable", unit=None, value=None, reason="display_not_found")
    pair = reg.networks(reader) if groups else None
    for group in groups[:4]:
        if not pair or not slack(0.27) or group["panescore"] < 0.43:
            break
        detail = {}
        q = reg.read_pane(reader, image, neutral, group, pair, orient=1, detail=detail)
        if not q and slack(0.31):
            q = reg.secondary_check(reader, image, group, pair, detail)
        if q and live_reading(q):
            box = q.get("primary_row_bbox") or q.get("bbox")
            if not box:
                continue
            h = box[3] - box[1]
            if any(
                s > 0.47
                and t == 1
                and route.inside(r, group["rect"]) > 0.67
                and (r[3] - r[1]) > 1.40 * h
                and route.inside(box, r) < 0.42
                for t, s, r in layout.get("panes", ())
            ):
                continue
            rows.append(q)
    if rows:
        return rows
    if groups and not multi and slack(0.35) and pair:
        q = reg.sc.read(*pair, image, neutral, reader.lcd_screen, reader.device, reader._over_budget)
        if q and live_reading(q) and q.get("unit"):
            return [q]
    if not multi and layout.get("panes") and slack(0.35) and reader.lcd_screen is not None:
        screen = reader.lcd_screen.locate(image)
        if screen is not None and screen.row is not None and slack(0.30):
            from .lcd_screen_locator import read_primary

            result = read_primary(reader.digital, image, screen)
            if result:
                word, box, point, exact, support = result
                pixel_decimal = (
                    point is not None
                    and word.count(".") == 1
                    and support >= 12
                    and screen.row_confidence >= 0.60
                    and screen.confidence >= 0.63
                )
                if (exact >= 2 and support >= 3 or pixel_decimal) and word.lstrip("+-").replace(
                    ".", "", 1
                ).isdigit():
                    return [
                        dict(
                            kind="digital",
                            text=word,
                            value=float(word),
                            unit=None,
                            status="candidate",
                            bbox=box.tolist(),
                            read_path="preview_glass_row",
                            **screen.fields(),
                        )
                    ]
    if slack(0.43) and (layout.get("raw") or layout.get("micro")):
        from . import emitting_rows as er

        if reader.illuminated_rows:
            results = er.read(image, reader.illuminated_rows, reader.root / "models", reader._over_budget)
            if results:
                return results
    if not groups and layout["family"]["family"] == "digital" and slack(0.48):
        from . import complete_glass as cg

        file = reader.root / "models" / cg.WEIGHT
        if file.is_file():
            frame = [0.0, 0.0, 1.0, 1.0]
            full = cg.consensus(cg.dl.load(file, "cpu"), image, frame)
            if full and full["dominance"] > 0.90 and full["hits"] >= 12 and min(full["quality"]) > 0.91:
                geom = cg.axes(full)
                if geom and "." in full["text"] and cg.punctuation(image, full, geom):
                    ink = cg.ink_box(image, full, geom)
                    if ink is not None and route.size(ink) > 0.21:
                        return [
                            dict(
                                kind="digital",
                                status="candidate",
                                unit=None,
                                text=full["text"],
                                value=float(full["text"]),
                                bbox=np.asarray(ink).tolist(),
                                read_path="preview_entire_glass",
                            )
                        ]
    return []


def read(reader, image, layout):
    if not layout:
        return package([], False, {})
    multi = route.multiple(layout)
    faces, panes, rows = route.features(layout)
    family = layout["family"]["family"]
    summary = dict(family=family, multiple=multi, faces=len(faces), panes=len(panes), lines=len(rows))
    if family == "liquid_column" and not multi and layout["family"]["score"] >= 0.93:
        from .ruler_preview import quick

        ruler = quick(reader.column, image)
        return package([ruler] if ruler else [], False, summary)
    results = []
    if family == "digital" or (multi and rows) or (not faces and (rows or panes)):
        results = monitors(reader, image, layout, multi)
    if (not results or multi and family != "digital") and not reader._over_budget():
        results += panels(reader, image, layout, faces, panes, rows, multi)
    if multi and len(results) == 1 and results[0].get("kind") == "digital":
        item = results[0]
        target = item.get("screen_bbox") or item.get("bbox")
        if (
            target is not None
            and len(rows) == 1
            and route.inside(rows[0][1], target) > 0.64
            and len(faces) < 2
            and not any(score > 0.68 and not route.common(b, target) for score, b in panes)
        ):
            if item.get("read_path") == "led_row_color_ctc" and len(faces) == 0:
                multi = False
    return package(results, multi, summary)
