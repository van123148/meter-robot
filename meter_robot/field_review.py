"""Joint checks of an observed shaft and printed scale, or an observed row and unit.

This stage receives a BGR frame and the preceding automatic interpretation.
It cannot access a filename, test labels, hardware profiles or a database.
"""

import math

import numpy as np

from . import binding_posts as binding
from . import dial_landmarks as landmarks
from . import dial_search as search
from . import display_symbols as screen
from . import electric_focus as focus
from . import face_spelling as legends
from . import numeral_check as reread
from . import selector_readout as selector
from . import shaft_review as evidence
from . import unit_spelling as lettering
from . import upright_legend as imprint
from . import written_units as full_words
from .auto_reader import INSTRUMENTS
from .measurement_units import UNIT_QUANTITY, inspection_result, live_reading

DIAL = "joint_dial.torchscript"
LETTER = "unit_net_extended.torchscript"
CHECK = "spelling_extended.torchscript"
SELECT = "selector.torchscript"
GLASS = "glass.torchscript"
SYMBOL = "glass_symbols.torchscript"
LEGEND = "legend.torchscript"
VARIED = "dial_varied.torchscript"
CONTACT = "lead.torchscript"
RANGES = "range_print.torchscript"
NUMBER = "number.torchscript"


def eligible(p, kind):
    if p.get("status") not in ("candidate", "unreadable") or p.get("acceptance_passed"):
        return False
    if any(
        p.get(k)
        for k in (
            "alarm",
            "channels",
            "display_state",
            "state",
            "requested_quantity",
            "requested_quantities",
            "active_range",
            "value_bounds",
            "scale_selection_uncertain",
            "ambiguous_scale",
            "configured_range",
            "station_id",
            "ambiguous_target",
            "unit_conflict",
        )
    ):
        return False
    target = p.get("target_face")
    if target:
        regions = (p.get("localization") or {}).get("face_boxes") or []
        if (
            kind == "auto"
            and p.get("status") == "candidate"
            and p.get("kind") == "pointer"
            and p.get("value") is not None
            and not p.get("unit")
            and isinstance(target, dict)
            and not target.get("visible_rpm")
            and not target.get("unit")
            and p.get("bbox")
            and target.get("bbox")
            and search.overlap(p["bbox"], target["bbox"])[0] > 0.87
        ):
            return (
                p.get("selected_channel") is None
                and bool(live_reading(p))
                and p.get("multiplier") in (None, 1)
            )
        if not (
            kind == "auto"
            and isinstance(target, dict)
            and target.get("bbox") in regions
            and not target.get("unit")
            and not target.get("instrument_type")
            and p.get("reason") == "unverified_shaft_or_scale"
            and p.get("value") is None
        ):
            return False
    if p.get("selected_channel") is not None:
        return False
    if p.get("reason") == "multiple_dials" and (
        kind != "auto"
        or p.get("kind") != "pointer"
        or p.get("value") is not None
        or len((p.get("localization") or {}).get("face_boxes") or []) < 2
    ):
        return False
    if p.get("reason") in (
        "multiple_displays",
        "requested_quantity_not_visible",
        "multiple_matching_measurements",
        "displayed_setting_or_stored_value",
    ):
        return False
    if p.get("kind") == "digital":
        if (
            kind == "auto"
            and p.get("status") == "unreadable"
            and (
                p.get("reason") == "display_not_found"
                or (p.get("reason") is None and p.get("read_path") == "display_search")
            )
            and not p.get("text")
            and p.get("value") is None
        ):
            return True
        return (
            kind in (None, "auto", "digital")
            and live_reading(p)
            and (
                lettering.permitted(p)
                or (
                    p.get("unit") in ("A", "MA", "V", "MV", "mA", "mV", "µA", "µV")
                    and not p.get("observed_unit")
                    and not p.get("confidence_calibrated")
                    and p.get("displays_found", 1) in (None, 1)
                )
            )
        )
    if kind not in (None, "auto", "pointer"):
        return False
    if p.get("kind") not in ("unknown", "pointer"):
        return False
    if p.get("kind") == "unknown" and kind == "pointer":
        return False
    if p.get("status") == "unreadable":
        return p.get("value") is None
    if not live_reading(p) or p.get("kind") != "pointer" or p.get("multiplier") not in (None, 1):
        return False
    return not p.get("unit") or replaceable(p)


def replaceable(p):
    return evidence.changeable(p)


def publish_unit(p, unit, method, box, detail):
    quantity = UNIT_QUANTITY.get(unit)
    if not quantity or not live_reading(p) or p.get("unit"):
        return p
    if p.get("kind")=="pointer":
        # A written speed or rotation unit is easy to confuse with a
        # pressure marking. Preserve the conflict instead of switching
        # the quantity through a second, small letter crop.
        earlier = UNIT_QUANTITY.get(p.get("observed_unit"))
        if earlier and earlier != quantity:
            return dict(p,unit_conflict=True,review_required=True,optical_only=True,
                        competing_unit=dict(unit=unit,method=method,bbox=box),
                        alarm=None,measurements=[],acceptance_passed=False)
    out = dict(
        p,
        unit=unit,
        quantity=quantity,
        unit_evidence=method,
        unit_bbox=box,
        unit_checks=detail,
        reading_basis="with_unit",
        estimate_only=True,
        experimental=True,
        acceptance_passed=False,
        confidence_calibrated=False,
        confidence=None,
        alarm=None,
    )
    if out.get("kind") == "pointer":
        out["instrument_type"] = INSTRUMENTS.get(quantity, "pointer_unspecified")
        out["instrument_type_source"] = "printed_legend"
    return inspection_result(out)


def print_details(q):
    return dict(
        detector=round(q["conf"], 4),
        spelling=round(q.get("spelling", q.get("prior_like")), 4),
        views=q["support"],
        matching_crops=q["agree"],
    )


def read_selector(image, p, folder, expired, *, located=None):
    if expired() or not (folder / SELECT).is_file():
        return p
    if selector.pose(image, p) is None:
        return p
    if located is None:
        model = landmarks.load(folder / SELECT, "cpu")
        found = selector.locate(model, image, p, expired)
    else:
        found = dict(located)
    if not found or expired():
        return p
    from .dmm_rotary_unit import _detect_bar_and_tip

    mid, r = found["mid"], found["r"]
    found["bar"] = _detect_bar_and_tip(image, *mid, r / 0.92)
    trace = {}
    notch = selector.painted_notch(image, found)
    dot = selector.direction_dot(image, found)
    if dot is not None and notch is not None and selector.distance(dot, notch) > 9.0:
        return p
    bearing = dot if dot is not None else notch
    if bearing is not None:
        phi = math.radians(bearing)
        found = dict(found, axis=np.array([math.cos(phi), math.sin(phi)]), index_direction=bearing)
    item = selector.choose(found, p, trace)
    if not item or expired():
        return p
    m = item["imprint"]
    xy = m["xy"]
    wh = np.array(image.shape[1::-1])
    if np.any(xy < 0) or np.any(xy > wh - 1):
        return p
    box = np.clip(
        np.r_[(xy - [0.22 * r, 0.115 * r]) / wh, (xy + [0.22 * r, 0.115 * r]) / wh], 0.0, 1.0
    ).tolist()
    detail = dict(
        center=(mid / wh).tolist(),
        range_center=(xy / wh).tolist(),
        angle_error_deg=round(item["delta"], 2),
        range_number=item["range"],
        ring_support=m["support"],
        neighboring_labels=item["neighbors"],
        inferred_decade=item["inferred"],
        opposite_contrast=round(trace.get("contrast", 0.0), 3),
    )
    if "adjacent_ranges" in trace:
        detail["adjacent_ranges"] = trace["adjacent_ranges"]
    if dot is not None:
        detail["index_dot_deg"] = round(dot, 2)
    if notch is not None:
        detail["painted_index_deg"] = round(notch, 2)
    return publish_unit(p, item["unit"], "visible_selector_and_decimal", box, detail)


def read_screen(image, p, pair, folder, device, expired):
    results = []
    contested = False
    if pair:
        for stage in range(2):
            if stage:
                if results or contested or expired() or not p.get("screen_bbox"):
                    break
                original = (folder / "unit_net.torchscript", folder / "spelling.torchscript")
                if not all(f.is_file() for f in original):
                    break
                pair = tuple(lettering.detector(f, device) for f in original)
            for extra in (False, True):
                if expired():
                    return p
                choices = lettering.screen_candidates(*pair, image, p, device, expired, extra)
                selected = lettering.choose(choices, p)
                if not selected:
                    if any(lettering.credible(v, p) for v in choices):
                        contested = True
                else:
                    results.append(selected)
    if expired() or contested:
        return p
    if results:
        if len({q["label"] for q in results}) != 1:
            return p
        q = max(results, key=lambda q: (q["support"], q["vc"]))
        return publish_unit(p, q["label"], "verified_full_unit_glyph", q["box"], print_details(q))
    return read_selector(image, p, folder, expired)


def checked_hypothesis(q, debug):
    if not q or not math.isfinite(q["value"]) or q["quality"] < 3.0:
        return False
    if debug["shaft"] < 0.51 or debug["cross_support"] < 0.345 or debug["runner"] > 0.78:
        return False
    if debug["length"] < 31.0 or debug["contrast"] < 9.0 or q["dispersion"] > 0.38:
        return False
    if q["direct"] < 2 and not (q["support"] >= 4 and q["direct"] and debug["cross_support"] > 0.56):
        return False
    for m in q["near"]:
        if m["score"] < 0.37 or (m["direct"] < 2 and m["votes"] < 2):
            return False
    return True


def candidate_face_boxes(p):
    boxes = list(landmarks.choose_boxes(p))
    # A detected scale window may have removed most of the actual needle or its pivot.
    # Check a containing face separately when both refer to the same object.
    loc = p.get("localization") or {}
    regions = loc.get("face_boxes") or []
    if len(regions) == 1 and boxes and len(boxes) < 2:
        l, t, r, b = regions[0]
        a, c, x, y = boxes[0]
        smaller = (x - a) * (y - c)
        larger = (r - l) * (b - t)
        area = max(0.0, min(r, x) - max(l, a)) * max(0.0, min(b, y) - max(t, c))
        if 0.07 * larger < smaller < 0.79 * larger and area > 0.85 * smaller:
            boxes.append(regions[0])
    return [list(box) for box in boxes[:2] if len(box) == 4 and np.all(np.isfinite(box))]


def analyze(image, p, net, num, device, expired, boxes):
    attempts = []
    results = []
    tested = []

    def use(box, angle):
        if expired():
            return
        # A fixed 1.7% of the full image can exceed an entire digit on a
        # distant dial. Deduplicate relative to the proposal on panels.
        threshold=0.017
        if p.get('_panel_proposal'):
            threshold=min(threshold,.031*max(box[2]-box[0],box[3]-box[1]))
        if any(abs(a - angle) < 1.0 and max(abs(np.asarray(box) - b)) < threshold for b, a in tested):
            return
        tested.append((box, angle))
        if angle == 0.0:
            views = landmarks.measure_views(net, device, image, box, num, expired)
        else:
            rotations = [(z, angle + rot, k, c) for z, rot, k, c in landmarks.TILES]
            views = landmarks.predict(net, device, image, box, rotations, expired)
            if not views or expired():
                return
            landmarks.read_tokens(image, views, num)
        if not views or expired():
            return
        debug = {}
        optics = {}
        q = landmarks.solve(views, debug, image, optics)
        if optics:
            debug["optics"] = optics
        attempts.append((views, box, angle, debug))
        if q is not None:
            q.update(
                box=box,
                rotation=angle,
                diagnostics=debug,
                inv=views[0]["inv"],
                tile_views=views,
                passed=checked_hypothesis(q, debug),
            )
            evidence.shaft_colors(image, q)
            results.append(q)

    for box in boxes:
        use(box, 0.0)
    if expired():
        return None, []
    if p.get("_enclosed_face"):
        b = np.asarray(boxes[0])
        scales = (0.82, 1.11, 0.91, 1.20) if p.get("_round_pair") else (0.82, 1.11)
        if p.get("_panel_proposal"):
            scales = (1.11, 0.82, 1.28)
            # Tall windows can be landscape panels photographed sideways.
            # Each affine view retains its inverse in original frame pixels.
            width, height = (b[2:] - b[:2]) * image.shape[1::-1]
            if width < .87 * height:
                for angle in (-90., 90.):
                    use(boxes[0], angle)
                    if any(t['rotation']==angle and t['passed'] for t in results):
                        mid=(b[2:]+b[:2])*.5
                        pad=(b[2:]-b[:2])*.56
                        use(np.clip(np.r_[mid-pad,mid+pad],0,1).tolist(),angle)
        for scale in scales:
            center = (b[2:] + b[:2]) / 2
            half = (b[2:] - b[:2]) * (scale * 0.5)
            use(np.clip(np.r_[center - half, center + half], 0, 1).tolist(), 0.0)
    elif not results or p.get("value") is None or replaceable(p):
        if not any(min(search.overlap(b, [0, 0, 1, 1])) > 0.86 for b in boxes):
            use([0.0, 0.0, 1.0, 1.0], 0.0)
        for box, theta in search.shortlist(net, device, image, p, expired, limit=6):
            use(box, theta)
            if expired():
                return None, []
    q = evidence.select(results, p)
    # Native point components on three independent labels contradict a tenfold
    # larger integer fit. Ask the second geometry network to settle that conflict.
    if q and not any(m.get("point_views") for m in q["anchors"]):
        conflict = [
            r
            for r in results
            if r is not q
            and r["passed"]
            and r["direct"] >= 2
            and sum(bool(m.get("point_views")) for m in r["anchors"]) >= 3
            and evidence.related(q, r)
            and abs(q["value"] - r["value"] * 10) < 0.055 * q["span"]
            and abs(q["value"]) > 0.04 * q["span"]
        ]
        if conflict:
            q["fractional_conflict"] = True
    if (
        q is None
        and not p.get("_enclosed_face")
        and p.get("value") is None
        and not any(z["passed"] for z in results)
    ):
        for box in boxes[:1]:
            for angle in (90.0, -90.0, 180.0):
                use(box, angle)
                if expired():
                    return None, []
        q = evidence.select(results, p)
    return q, attempts


def recheck_labels(image, attempts, prior, folder, device, expired):
    """Recover only scales backed by native-resolution numeral votes and the same physical ray."""
    if expired() or not (folder / NUMBER).is_file():
        return
    net = None
    options = []
    for views, box, angle, debug in attempts:
        if expired():
            return
        if debug.get("fail") not in ("labels", "conflicting", None) or len(debug.get("marks", [])) < 3:
            continue
        if net is None:
            net = lettering.detector(folder / NUMBER, device)
        checked, confirm = reread.validated(net, image, views, device, expired)
        words = {u["text"] for u in confirm}
        if len(words) < 3:
            continue
        trace = {}
        q = landmarks.solve(checked, trace, image)
        if not q or q["direct"] < 3 or len(words.intersection(m["word"] for m in q["anchors"])) < 3:
            continue
        q.update(
            box=box,
            rotation=angle,
            diagnostics=trace,
            inv=checked[0]["inv"],
            tile_views=views,
            passed=checked_hypothesis(q, trace),
            ocr_checks=confirm,
        )
        evidence.shaft_colors(image, q)
        options.append(q)
    # On an arc under the pivot, the printed digits may be upright to a human but
    # upside down in the rectified dial. Reverse glyph axes only, never needle order.
    if not options and prior.get("value") is None and net is not None:
        for views, box, angle, debug in attempts:
            if expired():
                return
            seq = debug.get("marks", [])
            if (
                debug.get("fail") != "labels"
                or len(seq) < 3
                or debug.get("shaft", 0) < 0.74
                or debug.get("cross_support", 0) < 0.57
                or not any(m[1] > 0.92 and m[0] == "0" and m[2] > 0.8 for m in seq)
                or not any(m[1] < 0.08 and m[2] > 0.85 and m[0] != "0" for m in seq)
            ):
                continue
            checked, confirm = reread.validated(net, image, reread.opposite_text(views), device, expired)
            words = {u["text"] for u in confirm if u["votes"] >= 4 and u["confidence"] > 0.81}
            if len(words) < 3:
                continue
            trace = {}
            q = landmarks.solve(checked, trace, image)
            if (
                not q
                or q["direct"] < 3
                or q["dispersion"] > 0.16
                or not all(m["word"] in words for m in q["anchors"])
            ):
                continue
            q.update(
                box=box,
                rotation=angle,
                diagnostics=trace,
                inv=checked[0]["inv"],
                tile_views=views,
                passed=checked_hypothesis(q, trace),
                ocr_checks=confirm,
                inverted_print=True,
            )
            evidence.shaft_colors(image, q)
            options.append(q)
    best = evidence.select(options, prior)
    if best and (best["corroboration"] >= 1 or (best["strength"] >= 5.6 and best["direct"] >= 4)):
        return best


def update_is_supported(prior, q):
    if q and q.get("method")=="short_spade_on_grid":
        return bool(q.get("short_pointer") and prior.get("_panel_proposal") and prior.get("kind")=="pointer"
                    and prior.get("value") is None and not prior.get("target_face"))
    return evidence.justified(prior, q)


def same_dial_refinement(prior, q, target, shape):
    if (
        not replaceable(prior)
        or prior.get("unit")
        or prior.get("observed_unit")
        or len(prior.get("anchor_values", [])) != 2
        or q["direct"] < 4
        or q["corroboration"] < 1
        or q["support"] < 4
        or q["ink"]["connected"] < 0.67
        or q["dispersion"] > 0.18
        or search.overlap(q["box"], target)[0] < 0.87
    ):
        return False
    l, t, r, b = target
    # The pivot can lie just below a cropped scale window. The visible shaft, tip
    # and every accepted numeral must still belong to the selected instrument.
    x, y = q["origin"] / shape[1::-1]
    if not (
        l - 0.09 * (r - l) <= x <= r + 0.09 * (r - l) and t - 0.09 * (b - t) <= y <= b + 0.09 * (b - t)
    ):
        return False
    for pos in (
        q["start_of_visible"],
        q["tip"],
        *(landmarks.transform(q["inv"], m["xy"]) for m in q["anchors"]),
    ):
        x, y = pos / shape[1::-1]
        if not (l <= x <= r and t <= y <= b):
            return False
    return True


def pointer_output(image, prior, q):
    wh = np.array(image.shape[1::-1])

    def coord(v):
        return (v / wh).tolist()

    def original(pt):
        return coord(landmarks.transform(q["inv"], pt))

    dbg = q["diagnostics"]
    if any(np.any(pt < -wh * 0.04) or np.any(pt > wh * 1.04) for pt in (q["tip"], q["start_of_visible"])):
        return prior
    l, r = q["near"]
    ticks = q.get("graduations")
    marks = [
        dict(
            label=m["word"],
            value=m["value"],
            tick=original(m["tick"]),
            numeral=original(m["xy"]),
            views=m["views"],
            ocr_votes=m["direct"],
        )
        for m in q["anchors"]
    ]
    evidence = dict(
        anchors=marks,
        shaft_contrast=dbg["contrast"],
        shaft_support=dbg["shaft"],
        visible_shaft_start=coord(q["start_of_visible"]),
        rotation_deg=q["rotation"],
        near_values=[l["value"], r["value"]],
        sweep_deg=dbg["sweep"],
        tip_position=dbg["position"],
        agreement=q["direct"],
    )
    evidence.update(
        shaft_ink=q["ink"],
        confirming_views=q["corroboration"],
        separate_red_marker=q["other_visible_shaft"],
    )
    if any(m.get("point_views") for m in q["anchors"]):
        evidence["leading_point_votes"] = [m.get("point_views", 0) for m in q["anchors"]]
    if q.get('short_pointer'):
        evidence['short_pointer']=q['short_pointer']
    if q.get("inverted_print"):
        evidence["glyph_rotation"] = 180
    if q.get("ocr_checks"):
        evidence["label_checks"] = q["ocr_checks"]
    if q.get("terminal"):
        evidence["observed_stop"] = q["terminal"]
    if q.get("endpoint_alignment"):
        evidence["endpoint_alignment"] = q["endpoint_alignment"]
    if q.get("second_geometry_head"):
        evidence["independent_head_agrees"] = True
    if q.get("opposite"):
        evidence["opposite_tick"] = original(q["opposite"]["tick"])
    if q.get("centre_zero"):
        evidence["mirrored_half"] = q["mirrored"]
    if q.get("packed"):
        split = q["packed"]
        evidence.update(
            stuck_labels=dict(
                first_value=split["first"],
                step=split["step"],
                positions=split["major_positions"],
                printed_clusters=split["observed_words"],
                bracket_ticks=[original(m["xy_tick"]) for m in split["near"]],
            ),
            near_values=[m["value"] for m in split["near"]],
            angular_value=q["angular_value"],
        )
    if ticks:
        evidence.update(subdivisions=ticks, angular_value=q["angular_value"])
    unit = prior.get("unit") if prior.get("value") is not None else None
    quantity = UNIT_QUANTITY.get(unit)
    result = dict(
        kind="pointer",
        status="candidate",
        read_path="measured_minor_graduations" if ticks else "joint_shaft_scale",
        value=q["value"],
        printed_value=q["value"],
        unit=unit,
        multiplier=1.0,
        alarm=None,
        confidence=None,
        acceptance_passed=False,
        confidence_calibrated=False,
        estimate_only=True,
        experimental=True,
        reading_basis="with_unit" if unit else "numeric_only",
        classification=prior.get("classification"),
        quantity=quantity,
        instrument_type=INSTRUMENTS.get(quantity, "pointer_unspecified"),
        bbox=q["box"],
        pivot_xy_normalized=coord(q["origin"]),
        tip_xy_normalized=coord(q["tip"]),
        geometry_method=q["method"],
        graduation_evidence=evidence,
        anchor_values=[m["value"] for m in marks],
        observed_scale_interval=sorted([marks[0]["value"], marks[-1]["value"]]),
        angular_fraction=q["alpha"],
    )
    if q.get("packed"):
        split = q["packed"]
        result["anchor_values"] = [
            split["first"] + j * split["step"] for j in range(len(split["major_positions"]) - 1)
        ] + result["anchor_values"][2:]
        result["observed_scale_interval"] = sorted(
            [result["anchor_values"][0], result["anchor_values"][-1]]
        )
        evidence["printed_groups"] = evidence["anchors"][:2]
        evidence["anchors"] = evidence["anchors"][2:]
    if unit:
        for key in ("unit_evidence", "unit_bbox", "instrument_type_source"):
            if prior.get(key) is not None:
                result[key] = prior[key]
    if prior.get("value") is not None:
        evidence["prior_estimate"] = prior["value"]
    return inspection_result(result)


def read_dial(image, prior, folder, pair, num, device, expired, get_ocr):
    boxes = candidate_face_boxes(prior)
    if not boxes:
        boxes = list((prior.get("localization") or {}).get("face_boxes") or [])[:3] or [
            [0.0, 0.0, 1.0, 1.0]
        ]
    attempts = []
    q = None
    out = prior
    varied = False
    print_groups = None
    if (folder / DIAL).is_file() and num is not None:
        net = landmarks.load(folder / DIAL, device)
        q, attempts = analyze(image, prior, net, num, device, expired, boxes)
        if expired():
            return prior
        weak = bool(
            q
            and replaceable(prior)
            and not update_is_supported(prior, q)
            and abs(q["value"] - prior["value"]) > 0.055 * q["span"]
            and q["corroboration"] == 0
        )
        cross_check = bool(q and q.get("opposite") and not q.get("corroboration"))
        fractional = bool(q and q.get("fractional_conflict"))
        if (
            (not q or weak or cross_check or fractional)
            and (folder / VARIED).is_file()
            and (prior.get("value") is None or replaceable(prior))
        ):
            second = landmarks.load(folder / VARIED, device)
            other, alt = analyze(image, prior, second, num, device, expired, boxes)
            if (
                cross_check
                and other
                and other.get("opposite")
                and other["span"] == q["span"]
                and evidence.related(q, other)
                and np.linalg.norm(q["tip"] - other["tip"]) < 0.10 * q["ink"]["reach"]
            ):
                q["corroboration"] += 1
                q["second_geometry_head"] = True
            if fractional and not weak:
                if (
                    other
                    and other["corroboration"] >= 1
                    and evidence.related(q, other)
                    and sum(bool(m.get("point_views")) for m in other["anchors"]) >= 3
                    and abs(q["value"] - 10 * other["value"]) < 0.055 * q["span"]
                    and (prior.get("value") is None or update_is_supported(prior, other))
                ):
                    q = other
                    q["second_geometry_head"] = True
            elif not q or update_is_supported(prior, other):
                q = other
            varied = True
            attempts = alt + attempts
            if expired():
                return prior
        if (not q or (weak and not update_is_supported(prior, q))) and (
            prior.get("value") is None or replaceable(prior)
        ):
            checked = recheck_labels(image, attempts, prior, folder, device, expired)
            if expired():
                return prior
            if checked and update_is_supported(prior, checked):
                q = checked
        if prior.get("_panel_proposal") and prior.get("value") is None and not expired():
            from . import enclosed_scale
            if not q or q["tip"][1]>q["origin"][1]:
                upside=enclosed_scale.reversed_print(image,attempts,num,folder,device,expired,prior)
                if upside is not None:q=upside
            if not q:
                q=enclosed_scale.touching_stop(image,attempts,prior,expired)
            if not q and not expired():
                from . import microprint, small_scale
                print_groups=microprint.combined(microprint.tokens(image,attempts,folder,device,expired))
                if print_groups and not expired():
                    q=small_scale.reconcile(image,attempts,print_groups,prior,expired)
            from . import panel_scale
            if (not q or panel_scale.conflict_near_stop(q)) and not expired():
                from . import microprint
                extra=folder/panel_scale.HEAD
                if extra.is_file():
                    reader=landmarks.load(extra,device)
                    more,additional=analyze(image,prior,reader,num,device,expired,boxes)
                    if expired():return prior
                    if not q and more and (more.get("corroboration") or more["direct"]>=4):
                        q=more
                        attempts=additional+attempts
                        print_groups=None
                    elif additional:
                        pooled=microprint.combined(microprint.tokens(
                            image,additional+attempts,folder,device,expired))
                        checked=panel_scale.at_tick(image,additional,pooled,prior,folder,expired)
                        if not checked and not expired() and (not q or panel_scale.conflict_near_stop(q)):
                            # A crossed end label can disagree with the remainder of
                            # a scale even if the first reader produced a number.
                            # Pool both sets of tip/stop predictions as well as text.
                            checked=panel_scale.at_tick(image,additional+attempts,pooled,prior,folder,expired)
                        if not q and not checked and not expired():
                            # On uniform faces the two ends can be the only
                            # numbers printed. Count the actual marks twice.
                            from . import verified_tick_row as ticks
                            row=ticks.adjacent(image,additional,expired)
                            if row and row['corroboration']>=2:
                                evidence.shaft_colors(image,row)
                                if (row['ink']['connected']>.80 and row['ink']['visible']>.90 and
                                    row['diagnostics'].get('shaft',0)>.90):
                                    q=row
                                    attempts=additional+attempts
                                    print_groups=pooled
                        if not q and not checked and not expired():
                            from . import labelled_fan
                            checked=labelled_fan.solve(image,additional+attempts,pooled,prior,folder,expired)
                        if not q and not checked and not expired():
                            from . import spade_pointer
                            checked=spade_pointer.solve(image,additional+attempts,expired)
                        if not q and not checked and not expired():
                            from . import contact_fan
                            checked=contact_fan.solve(image,additional+attempts,pooled,prior,folder,expired)
                        if panel_scale.accept_revision(q,checked):
                            q=checked
                            attempts=additional+attempts
                            print_groups=pooled
        if (
            not q
            and prior.get("value") is None
            and not prior.get("target_face")
            and prior.get("reason") != "multiple_dials"
            and not prior.get("_enclosed_face")
            and not expired()
        ):
            from . import verified_tick_row as interval

            row = interval.adjacent(image, attempts, expired)
            if row:
                evidence.shaft_colors(image, row)
                if row["ink"]["connected"] > 0.68 and row["ink"]["visible"] > 0.90:
                    q = row
        if (
            replaceable(prior)
            and not prior.get("target_face")
            and not prior.get("observed_unit")
            and not prior.get("channels")
            and not expired()
        ):
            from . import physical_brackets as local

            recovered = local.reconcile(image, prior, attempts, get_ocr, expired, folder)
            if recovered is not None and not expired():
                result = pointer_output(image, prior, recovered)
                if result is not prior:
                    result["graduation_evidence"]["constraint"] = recovered["method"]
                    if recovered.get("imprint"):
                        label, box, words = recovered["imprint"]
                        result = publish_unit(
                            result,
                            label,
                            "written_instrument_side",
                            box,
                            dict(visible_words=words, views=len(words), matching_crops=len(words)),
                        )
                    return result
        target = (prior.get("target_face") or {}).get("bbox")
        if target and q and search.overlap(q["box"], target)[0] < 0.81:
            return prior
        # Do not jump to a neighbour. An automatic weak two-label guess can be
        # refined only on the same face, with independently observed intervening ticks.
        locked = target and prior.get("value") is not None
        if locked and q and same_dial_refinement(prior, q, target, image.shape):
            locked = False
        if (
            q
            and (q.get("method") == "verified_endpoint_grid" or update_is_supported(prior, q))
            and not locked
        ):
            out = pointer_output(image, prior, q)
            if out is not prior:
                out["graduation_evidence"]["varied_head"] = varied
    if out is not prior and prior.get("target_face"):
        out["target_face"] = prior["target_face"]
    if out is not prior and q and q.get("physical_unit") and not expired():
        label,bounds,detail=q["physical_unit"]
        factor=q.get("printed_factor")
        if factor is not None:
            out=dict(out,multiplier=factor,value=out["printed_value"]*factor,
                     multiplier_evidence="adjacent_printed_factor")
        return publish_unit(out,label,"verified_panel_caption",bounds,detail)
    # Never transfer an unlocalized pressure symbol across a change of scale
    # without checking the original print on the selected face.
    if (
        out is not prior
        and out.get("quantity") == "pressure"
        and q
        and not any(
            prior.get(k)
            for k in ("unit_bbox", "unit_evidence", "observed_unit", "unit_source", "target_face")
        )
        and (folder / LEGEND).is_file()
        and not expired()
    ):
        tiles = [v for v, b, a, dbg in attempts if search.overlap(b, q["box"])[0] > 0.75]
        tested = imprint.verify_prints(
            lettering.detector(folder / LEGEND, device), image, tiles, [], device, expired
        )
        printed = imprint.elect(tested, [])
        if (
            printed
            and UNIT_QUANTITY.get(printed["label"]) == "pressure"
            and printed.get("landmark")
            and printed["confirmations"] >= 2
            and printed["agree"] >= 5
            and printed["spelling"] > 0.88
            and printed["conf"] > 0.38
            and search.overlap(printed["box"], q["box"])[0] > 0.94
        ):
            detail = print_details(printed)
            detail.update(previous=out["unit"], other_imprints=printed["confirmations"])
            out = publish_unit(
                dict(out, unit=None, quantity=None),
                printed["label"],
                "verified_pressure_imprint",
                printed["box"],
                detail,
            )
    # Look past a clipped AMPERES/VOLTS suffix for a written SI prefix.
    weak_symbol = out.get("unit") in ("A", "V") and not out.get("unit_bbox") and replaceable(prior)
    if (
        q
        and live_reading(out)
        and (not out.get("unit") or weak_symbol)
        and not expired()
        and (folder / "ocr/english_g2.pth").is_file()
        and not prior.get("target_face")
        and (out is not prior or max(search.overlap(b, q["box"])[0] for b in boxes) > 0.7)
    ):
        views_for_word = [v for v, b, a, dbg in attempts if search.overlap(b, q["box"])[0] > 0.75]
        full = full_words.read(get_ocr, image, views_for_word, expired)
        if (
            not full
            and not varied
            and (folder / VARIED).is_file()
            and next(full_words.windows(image, views_for_word, expired, 3), None) is not None
        ):
            alt = landmarks.load(folder / VARIED, device)
            extras = []
            for v, b, angle, dbg in attempts[:4]:
                if expired():
                    return prior
                if search.overlap(b, q["box"])[0] < 0.75:
                    continue
                rotations = [(z, angle + rot, k, c) for z, rot, k, c in landmarks.TILES]
                views = landmarks.predict(alt, device, image, b, rotations, expired)
                if views:
                    extras.append(views)
            full = full_words.read(get_ocr, image, extras + views_for_word[:4], expired)
        if expired():
            return prior
        if full and full["label"] != out.get("unit") and (not weak_symbol or full["agree"] >= 3):
            info = print_details(full)
            info.update(visible_words=full["transcription"], previous=out.get("unit"))
            clean = dict(out, unit=None, quantity=None)
            clean.pop("unit_source", None)
            return publish_unit(clean, full["label"], "written_unit", full["box"], info)
    if (prior.get("_panel_proposal") and live_reading(out) and not out.get("unit") and
        not expired() and q and not q.get("inverted_print") and q["diagnostics"]["sweep"]<153):
        from . import microprint, small_scale
        if print_groups is None:
            print_groups=microprint.combined(microprint.tokens(image,attempts,folder,device,expired))
        if print_groups and not expired():
            visible=small_scale.unit_proof(print_groups,image,prior["bbox"])
            if visible:
                from . import shaft_prefix
                resolved=shaft_prefix.resolve(image,out,visible,print_groups,folder,expired)
                if not resolved:
                    return dict(out,unit_conflict='shaft_over_prefix')
                unit,bounds,detail=resolved
                from . import unit_silhouette
                verified=unit_silhouette.upright(image,out,unit,bounds,folder,expired)
                if verified:
                    symbol,region,checks=verified
                    return publish_unit(out,symbol,"confirmed_letter_opening",region,checks)
                return publish_unit(out,unit,"isolated_microprint",bounds,detail)
            from . import panel_scale
            label=panel_scale.captions(image,print_groups,prior['bbox'],folder,expired)
            if label and label[1]is None:
                unit,bounds,detail=label[0]
                return publish_unit(out,unit,'verified_panel_caption',bounds,detail)
    if not pair or out.get("unit") or not live_reading(out):
        return out
    if q and (out is not prior or not boxes or max(search.overlap(b, q["box"])[0] for b in boxes) > 0.7):
        boxes = [q["box"]] + [
            b
            for b in boxes
            if min(search.overlap(b, q["box"])) < 0.83 and search.overlap(b, q["box"])[0] > 0.59
        ][:2]
    rows = []
    scene = []
    aligned = []
    tile_sets = []
    anchor_box = boxes[0]
    for views, box, rotation, dbg in attempts:
        if expired():
            return out
        shared, scale = search.overlap(box, anchor_box)
        if q and q["tile_views"] is not views and (shared < 0.79 or scale < 0.32):
            continue
        if not q and (shared < 0.72 or scale < 0.28):
            continue
        if q and q.get("inverted_print") and prior.get("_panel_proposal"):
            views = reread.opposite_text(views)
        tile_sets.append(views)
        scene.extend(legends.scene_words(views, image))
        aligned += legends.aligned_words(pair[1], views, image, device, expired)
    angle = q["rotation"] if q else 0.0
    # A rotated V may resemble A. Recover orientation from strokes independent of the shaft.
    guides = sorted(
        (e for e in aligned if e["score"] > 0.62 and e["det"] > 0.39),
        key=lambda e: e["score"] * e["det"] * (1.0 + 0.24 * (e["verify"] == e["label"])),
        reverse=True,
    )
    if guides and (abs(angle) > 9 or guides[0]["det"] > 0.46):
        angle = guides[0]["slope"]
    for box in boxes:
        if expired():
            return out
        rows.extend(legends.face_candidates(*pair, image, box, expired, device, angle))
    if expired():
        return out
    item = legends.rank_words(rows, scene, prior, aligned)
    if (folder / LEGEND).is_file():
        net = lettering.detector(folder / LEGEND, device)
        if not varied and (folder / VARIED).is_file() and (not item or not item.get("landmark")):
            alt = landmarks.load(folder / VARIED, device)
            for box in boxes[:2]:
                if expired():
                    return out
                views = landmarks.predict(alt, device, image, box, expired=expired)
                if views:
                    tile_sets.insert(0, views)
        if expired():
            return out
        if q and q.get("inverted_print") and not prior.get("_panel_proposal"):
            tile_sets = [reread.opposite_text(v) for v in tile_sets]
        tested = imprint.verify_prints(net, image, tile_sets, rows, device, expired)
        item = imprint.elect(tested, rows, item)
        if (prior.get("_panel_proposal") and q and q.get("inverted_print") and
                not expired() and (not item or abs(item.get("slope",0))>90)):
            straight = legends.face_candidates(*pair, image, prior["bbox"], expired, device, 0.0)
            verified = imprint.verify_prints(net, image, [q["tile_views"]], straight, device, expired)
            candidate = imprint.elect(verified, straight)
            if (candidate and candidate["agree"]>=4 and candidate["spelling"]>.84
                    and candidate.get("confirmations",0)>=2 and abs(candidate.get("slope",0))<32):
                item = candidate
        if (
            not item
            and q
            and q["diagnostics"]["sweep"] > 158
            and q["direct"] >= 2
            and not prior.get("target_face")
            and not expired()
        ):
            badge = imprint.badge_read(net, image, q["origin"], q["ink"]["reach"], device, expired)
            if badge and prior.get("observed_unit") in (None, badge["label"]):
                detail = print_details(badge)
                detail["printed_angle"] = round(badge["slope"], 2)
                return publish_unit(out, badge["label"], "isolated_unit_badge", badge["box"], detail)
        if expired():
            return out
    if not item and not expired() and rows and (folder / "ocr/english_g2.pth").is_file():
        alt = []
        for views, box, rotation, dbg in attempts:
            if q and q["tile_views"] is not views:
                continue
            alt += legends.spelled_units(get_ocr(), views, image, rows, expired)
            if expired():
                return out
        if len(set(v["label"] for v in alt)) == 1:
            item = alt[0]
    if item:
        if len(item["label"]) >= 4 and not item.get("confirmations") and item.get("spelling", 1.0) < 0.83:
            return out
        expected = out.get("quantity")
        if expected and UNIT_QUANTITY.get(item["label"]) != expected:
            return out
        detail = print_details(item)
        detail["matches_dial_head"] = item["landmark"]
        if "confirmations" in item:
            detail.update(other_imprints=item["confirmations"], printed_angle=round(item["slope"], 2))
        if item.get("transcription"):
            detail["visible_words"] = item["transcription"]
        return publish_unit(out, item["label"], "printed_face_and_unit_crops", item["box"], detail)
    return out


def review(reader, image, prior, kind="auto"):
    if (
        reader.pointer_reader is not None
        or reader.target_quantity is not None
        or reader._over_budget()
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 40
        or image.dtype != np.uint8
    ):
        return prior
    original = prior
    enclosed = focus.feature(prior) if kind == "auto" else None
    if enclosed:
        if enclosed.get("pressure_pair"):
            l, t, r, b = enclosed["bbox"]
            if not 0.67 < (r - l) * image.shape[1] / ((b - t) * image.shape[0]) < 1.49:
                return original
        prior = dict(
            kind="pointer",
            status="unreadable",
            reason="unverified_shaft_or_scale",
            _round_pair=bool(enclosed.get("pressure_pair")),
            bbox=enclosed["bbox"],
            observed_unit=enclosed["unit"],
            _enclosed_face=True,
            classification=original.get("classification"),
        )
    rotary = kind == "auto" and not enclosed and screen.same_switch(prior)
    if rotary:
        prior = dict(prior, kind="unknown", reason="unverified_shaft_or_scale", channels=[])
    if not eligible(prior, kind):
        # A partial auxiliary face can look like a tachometer on a centre-zero
        # ammeter. Only attach lettering when it belongs to the prior shaft.
        target = prior.get("target_face") or {}
        if (
            kind == "auto"
            and not rotary
            and not enclosed
            and isinstance(target, dict)
            and target.get("nearby_speed_scale")
            and not target.get("visible_rpm")
            and not target.get("visible_multiplier")
            and not target.get("unit")
            and prior.get("pivot_xy_normalized")
            and replaceable(prior)
            and prior.get("estimate_only")
            and prior.get("bbox")
            and eligible(dict(prior, target_face=None), kind)
            and not prior.get("unit")
            and not prior.get("observed_unit")
        ):
            return check_unsigned_dial(reader, image, prior, reader._over_budget)
        return original
    folder = reader.root / "models"
    device = reader.device
    if not enclosed and not rotary and (prior.get("value") is None or replaceable(prior)):
        from . import illuminated_scale as illuminated

        lit = (
            illuminated.red_scale(image, prior, folder, device, reader._over_budget)
            if prior.get("unit")
            else illuminated.read(image, prior, folder, device, reader._over_budget)
        )
        if reader._over_budget():
            return original
        if lit:
            return lit
    pair = None
    digital = prior.get("kind") == "digital"
    other = (
        not enclosed
        and kind == "auto"
        and prior.get("reason") != "multiple_dials"
        and not prior.get("target_face")
        and (prior.get("value") is None or (replaceable(prior) and len(prior["anchor_values"]) == 2))
    )
    # A clipped selector with two adjacent range numbers may be the only round
    # detector hit in a sideways photo. The entire frame must favour digital, and
    # the dial must have no actual RPM label, unit or independently confirmed scale.
    face = prior.get("target_face") or {}
    cls = prior.get("classification") or {}
    clipped_selector = (
        kind == "auto"
        and not enclosed
        and not rotary
        and replaceable(prior)
        and isinstance(face, dict)
        and face.get("nearby_speed_scale")
        and not any(face.get(k) for k in ("unit", "visible_rpm", "visible_multiplier"))
        and not prior.get("observed_unit")
        and not prior.get("unit")
        and cls.get("frame_family") == "digital"
        and (cls.get("frame_score") or 0) > 0.73
        and len(prior.get("anchor_values") or []) == 2
        and len(face.get("bbox") or []) == 4
        and (face["bbox"][0] < 0.01 or face["bbox"][2] > 0.99)
    )
    if clipped_selector and (folder / GLASS).is_file() and (folder / SYMBOL).is_file():
        answer = screen.sideways(
            landmarks.load(folder / GLASS, device),
            lettering.detector(folder / SYMBOL, device),
            image,
            prior,
            reader.lcd_screen,
            device,
            reader._over_budget,
        )
        proof = answer.get("screen_review") or {}
        unit = answer.get("unit_checks") or {}
        if (
            answer is not prior
            and proof.get("consistent", 0) >= 14
            and proof["consistent"] >= 0.84 * proof["examined"]
            and unit.get("matched_crops", 0) >= 8
            and unit.get("prefix_quality", 0) > 0.92
            and not reader._over_budget()
        ):
            return answer
    if (digital or other) and (folder / GLASS).is_file() and (folder / SYMBOL).is_file():
        net = landmarks.load(folder / GLASS, device)
        control = lettering.detector(folder / SYMBOL, device)
        retry = (
            digital
            and prior.get("value") is None
            and prior.get("reason") == "display_not_found"
            and kind == "auto"
        )
        glass = reader.lcd_screen if other and (retry or not prior.get("primary_row_bbox")) else None
        get_text = (
            (lambda: reader.pointer.ocr)
            if (folder / "ocr/english_g2.pth").is_file() and not rotary
            else None
        )
        checked = screen.read(net, control, image, prior, glass, device, reader._over_budget, get_text)
        if reader._over_budget():
            return original
        if rotary:
            if not screen.above_switch(checked, original):
                return original
            return dict(
                checked,
                focus_reason="verified_display_above_single_switch",
                other_candidates=original["channels"],
            )
        if checked is prior and other and not prior.get("primary_row_bbox"):
            checked = screen.sideways(net, control, image, prior, glass, device, reader._over_budget)
            if reader._over_budget():
                return original
        if checked is not prior:
            if checked.get("unit"):
                return checked
            prior = checked
    if rotary:
        return original
    if prior.get("unit") and prior.get("kind") == "digital":
        return prior
    if not prior.get("unit") and (folder / LETTER).is_file() and (folder / CHECK).is_file():
        pair = (lettering.detector(folder / LETTER, device), lettering.detector(folder / CHECK, device))
    if reader._over_budget():
        return original
    if prior.get("kind") == "digital" and prior.get("status") == "candidate":
        if not lettering.permitted(prior):
            return prior
        return read_screen(image, prior, pair, folder, device, reader._over_budget)
    model = reader.optical_dial
    result = read_dial(
        image,
        prior,
        folder,
        pair,
        getattr(model, "numeral", None),
        device,
        reader._over_budget,
        lambda: reader.pointer.ocr,
    )
    if reader._over_budget():
        return original
    if (
        result is not prior
        and result.get("quantity") in ("current", "voltage")
        and result.get("graduation_evidence")
        and (folder / CONTACT).is_file()
        and (folder / RANGES).is_file()
    ):
        result = binding.apply_binding_posts(
            landmarks.load(folder / CONTACT, device),
            lettering.detector(folder / RANGES, device),
            device,
            image,
            result,
            reader._over_budget,
        )
        if reader._over_budget():
            return original
    if (
        not enclosed
        and not result.get("unit")
        and not prior.get("observed_unit")
        and not prior.get("target_face")
        and (folder / "ocr/english_g2.pth").is_file()
        and result.get("graduation_evidence")
        and not reader._over_budget()
    ):
        found = full_words.tick_suffix(image, result, lambda: reader.pointer.ocr, reader._over_budget)
        if found and not reader._over_budget():
            label, box, details = found
            if not result.get("quantity") or UNIT_QUANTITY.get(label) == result.get("quantity"):
                result = publish_unit(result, label, "graduation_suffix", box, details)
    if enclosed:
        proof = result.get("graduation_evidence") or {}
        # Reuse a legible pressure imprint only on the single face seen by the global detector.
        if (
            enclosed.get("pressure_pair")
            and result is not prior
            and not result.get("unit")
            and original.get("instrument_type_source") == "printed_legend"
            and original.get("quantity") == "pressure"
            and len((original.get("localization") or {}).get("face_boxes") or []) == 1
            and search.overlap(original["localization"]["face_boxes"][0], enclosed["bbox"])[0] > 0.91
            and proof.get("confirming_views", 0) >= 2
            and proof.get("shaft_support", 0) > 0.87
        ):
            result = publish_unit(
                result,
                enclosed["unit"],
                "single_face_pressure_imprint",
                None,
                dict(previous=original["observed_unit"], source="printed_legend"),
            )
        if (
            result is prior
            or result.get("unit") != enclosed["unit"]
            or not live_reading(result)
            or (
                proof.get("agreement", 0) < 3
                and (
                    len(proof.get("anchors", [])) < 4
                    or proof.get("agreement", 0) < 2
                    or proof.get("shaft_support", 0) < 0.88
                    or not (result.get("unit_checks") or {}).get("matches_dial_head")
                )
            )
            or proof.get("shaft_support", 0) < 0.58
            or not focus.contains_hypothesis(result, enclosed["bbox"])
        ):
            return original
        why = "only_enclosed_verified_electrical_face"
        if enclosed.get("pressure_pair"):
            if (
                proof.get("confirming_views", 0) < 1
                or proof.get("sweep_deg", 0) < 145
                or len(proof.get("anchors", [])) < 4
            ):
                return original
            x, y = result["pivot_xy_normalized"]
            if not all(l < x < r and t < y < b for l, t, r, b in enclosed["pressure_pair"]):
                return original
            why = "verified_single_round_face"
        result = dict(result, other_candidates=original["channels"], focus_reason=why)
    return result


def check_unsigned_dial(reader, image, prior, expired):
    from . import physical_brackets as local

    folder = reader.root / "models"
    if not (folder / DIAL).is_file() or not (folder / "ocr/english_g2.pth").is_file():
        return prior
    num = getattr(reader.optical_dial, "numeral", None)
    if not num or expired():
        return prior
    net = landmarks.load(folder / DIAL, reader.device)
    _, attempts = analyze(image, prior, net, num, reader.device, expired, candidate_face_boxes(prior))
    if expired():
        return prior
    meta = local.left_of_zero(image, prior, local.observations(attempts))
    if not meta:
        return prior
    full = full_words.read(lambda: reader.pointer.ocr, image, [v for v, b, a, d in attempts], expired)
    if not full or expired() or UNIT_QUANTITY.get(full["label"]) != "current" or full["spelling"] < 0.8:
        return prior
    x, y, r, b = prior["bbox"]
    l, t, u, v = full["box"]
    if not x < l < u < r or not y < t < v < b:
        return prior
    result = dict(
        prior,
        deflection=meta,
        polarity_confirmed=False,
        reading_semantics="unsigned_magnitude",
        previous_face_hypothesis=prior.get("target_face"),
    )
    result.pop("target_face", None)
    detail = print_details(full)
    detail.update(visible_words=full["transcription"])
    from .signed_travel import centered_indication

    return centered_indication(
        publish_unit(result, full["label"], "centre_zero_written_units", full["box"], detail)
    )
