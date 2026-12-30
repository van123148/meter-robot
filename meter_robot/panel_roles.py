"""Relate measured luminous rows to process/setpoint legends using physical image geometry only."""

import numpy as np
import cv2
from . import active_margin as margin
from . import boundary_proof as boundary
from pathlib import Path
from . import control_readout as cr, controller_lines as cc, lit_evidence as le, lit_slots as slots
from . import thermo_suffix as temperature, hot_strokes as hot, side_proof as second
from .instrument_scene import valid_box, same


def center(box):
    return (np.asarray(box[:2]) + box[2:]) * 0.5


def size(box):
    return np.subtract(box[2:], box[:2])


def contain(a, b):
    s = np.prod(size(a))
    return np.prod(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))) / max(s, 1.0e-12)


def common(a, b):
    return (
        same(a, b)
        or (contain(a, b) > 0.67 or contain(b, a) > 0.67)
        and max(abs(center(a) - center(b)) / np.maximum(size(a), size(b))) < 0.45
    )


def on_unit(b, e):
    """The letter V in PV/SV cannot double as the unit V or mV."""
    if not valid_box(b):
        return False
    box = e["bbox"]
    return (
        max(contain(b, box), contain(box, b)) > 0.62
        and np.max(np.abs(center(b) - center(box)) / np.maximum(size(b), size(box))) < 0.55
    )


def check_y(a, b):
    if a["side"] != b["side"] or a["token"] != "PV" or b["token"] not in ("SV", "SP"):
        return
    if min(a["score"], b["score"]) < 0.982 or min(a["floor"], b["floor"]) < 0.92:
        return
    if a["parts"] + b["parts"] < 3:
        return
    if min(a["scale"], b["scale"]) < 0.118 or max(a["scale"], b["scale"]) > 0.55:
        return
    if not all(1.05 < q["aspect"] < 2.37 and -0.08 < q["dx"] < 2.79 for q in (a, b)):
        return
    s, t = a["bbox"], b["bbox"]
    if np.min(np.minimum(size(s), size(t)) / np.maximum(size(s), size(t))) < 0.55:
        return
    return (
        abs(center(s)[0] - center(t)[0]) < max(size(s)[0], size(t)[0]) * 0.91
        and 1.02 < abs(a["dy"] - b["dy"]) < 2.46
        and abs(a["dy"]) < 0.81
        and abs(a["dy"]) + 0.18 < abs(b["dy"])
    )


def linked(proof):
    for p in proof:
        if p["token"] != "PV":
            continue
        for s in proof:
            if check_y(p, s):
                return p, s


def pair_sets(image, descs, lines):
    """Competing proposals for the *same* glyphs may differ in row width."""
    options = []
    wh = image.shape[1::-1]
    for i, j in cc.pairs(descs):
        l, r = lines[i], lines[j]
        for p in l["labels"]:
            for s in r["labels"]:
                check = cr.pair_score(p, s, l["row"], r["row"], wh)
                if check is None:
                    continue
                a, b, px, sx = (i, j, p, s) if p["token"] == "PV" else (j, i, s, p)
                quality = (
                    check
                    + 0.018 * min(descs[a]["width"] / descs[a]["height"], 4.0)
                    + 0.006 * min(descs[b]["width"] / descs[b]["height"], 4.0)
                )
                options.append((quality, a, b, px, sx))
    groups = []
    for w, i, j, a, b in sorted(options, key=lambda o: -o[0]):
        if any(common(a["bbox"], g[2]["bbox"]) or common(b["bbox"], g[3]["bbox"]) for g in groups):
            continue
        if any(
            (common(a["bbox"], p["bbox"]) and not common(b["bbox"], s["bbox"]))
            or (common(b["bbox"], s["bbox"]) and not common(a["bbox"], p["bbox"]))
            for _, _, _, p, s in options
        ):
            continue
        groups.append((i, j, a, b))
    return groups


def peer_proof(image, prior, net, confirm, expired, context=None):
    """Find the process and setting rows independently, retain the adjacent tag text."""
    other = []
    for i, d in enumerate(prior):
        if d.get("kind") != "digital":
            other.append([])
            continue
        t = cr.read(image, d, net, expired, True, extended=True, context=context)
        aux = cr.read(image, d, net, expired, True, extended=True, confirm=confirm, context=context)
        accepted = []
        for s in t + aux:
            if s["score"] < 0.94 or s["token"] not in cr.ROLES:
                continue
            support = [
                m
                for m in (aux if s in t else t)
                if m["token"] == s["token"] and common(s["bbox"], m["bbox"])
            ]
            if not support or max(m["score"] for m in support) < 0.452:
                continue
            r = dict(s, check=round(max(m["score"] for m in support), 4))
            if context:
                # A competing crop could lose the trailing digit while a wider
                # head sees PW, PV1, or another inscription with a common prefix.
                nearby = [
                    m
                    for m in t + aux
                    if m["token"] == s["token"] and common(s["bbox"], m["bbox"]) and m["score"] > 0.80
                ]
                usable = [m["context"] for m in nearby]
                if not usable:
                    continue
                r["best_complete"] = max(usable)
                if r["best_complete"] < 0.05:
                    continue
            if r["parts"] == 1 and r["check"] < 0.62:
                continue
            accepted.append(r)
        other.append(sorted(accepted, key=lambda z: -z["score"]))
    return other


def interline(image, rows, proof):
    """Eccentric perspective where the two labels sit in the gap beside the SV row."""
    if len(rows) != 2:
        return
    i, j = sorted(range(2), key=lambda i: rows[i]["bbox"][1])
    d, e = rows[i], rows[j]
    if any(v.get("unit") for v in rows):
        return
    x, y = d.get("display_corners"), e.get("display_corners")
    if np.shape(x) != (4, 2) or np.shape(y) != (4, 2):
        return
    a, b = (cr.reference_basis(image, q) for q in (d, e))
    if not a or not b or a[1] @ b[1] < 0.951:
        return
    wh = np.asarray(image.shape[1::-1])
    if max(abs(a[1][1]), abs(b[1][1])) < 0.10:
        return
    if not 0.5 < a[3] / b[3] < 2.0 or not 0.5 < a[2] / b[2] < 2.0:
        return
    for p in proof[i]:
        if p["token"] != "PV" or p["parts"] != 2 or p["score"] < 0.99 or p["check"] < 0.92:
            continue
        if p["dx"] < -0.18 or p["dx"] > 1.35 or not 0.52 < p["dy"] < 1.29:
            continue
        for s in proof[j]:
            if s["token"] not in ("SV", "SP") or s["side"] != p["side"] or abs(s["dy"]) > 0.55:
                continue
            if s["parts"] != 2 or s["score"] < 0.99 or s["check"] < 0.92:
                continue
            if not any(z["token"] == p["token"] and common(p["bbox"], z["bbox"]) for z in proof[j]):
                continue
            if (
                np.min(
                    np.minimum(size(p["bbox"]), size(s["bbox"]))
                    / np.maximum(size(p["bbox"]), size(s["bbox"]))
                )
                < 0.58
            ):
                continue
            diff = (center(s["bbox"]) - center(p["bbox"])) * wh
            if (
                abs(diff @ a[1]) > 0.5 * a[3]
                or not 0.41 * a[3] < diff @ [float(-a[1][1]), float(a[1][0])] < 1.46 * a[3]
            ):
                continue
            return i, j, p, s


def stamp(z):
    return {
        key: z[key]
        for key in ("token", "score", "floor", "parts", "bbox", "check", "best_complete")
        if key in z
    }


def attach_title(row, p, s):
    proof = dict(process=stamp(p), setting=stamp(s))
    row = dict(row, controller_legends=proof)
    if row.get("unit") in ("V", "mV", "µV", "kV") and any(
        on_unit(row.get("unit_bbox"), t) for t in (p, s)
    ):
        row["controller_legends"]["misplaced_unit"] = {"unit": row["unit"], "bbox": row["unit_bbox"]}
        row.update(unit=None, quantity=None, reading_basis="optical_digits")
        for key in (
            "unit_source",
            "unit_bbox",
            "unit_checks",
            "unit_evidence",
            "instrument_type_source",
            "screen_review",
        ):
            row.pop(key, None)
        row.update(instrument_type="digital_meter", measurements=[], alarm=None, acceptance_passed=False)
    return row


def unambiguous_digit(image, d, net, confirm, expired):
    """Read temperature markings when they occupy the right upper corner."""
    opts = [q for q in cr.read(image, d, net, expired) if cr.temp_symbol(q)]
    if opts and len({q["token"] for q in opts}) == 1:
        return stamp(opts[0])
    return temperature.read(image, d, net, expired, confirm=confirm)


def with_temperature(row, mark):
    if (
        not mark
        or row.get("unit")
        or row.get("unit_conflict")
        or row.get("channels")
        or row.get("kind") != "digital"
    ):
        return row
    if mark["token"] not in ("°C", "°F"):
        return row
    return dict(
        row,
        unit=mark["token"],
        unit_bbox=mark["bbox"],
        unit_evidence="adjacent_temperature_caption",
        unit_checks=stamp(mark),
        quantity="temperature",
        instrument_type="thermometer",
        reading_basis="with_unit",
        acceptance_passed=False,
        alarm=None,
        estimate_only=True,
    )


def new_row(old, proof, box, reason):
    from .measurement_units import inspection_result

    text = proof["text"]
    if not hot.valid(text):
        return
    row = dict(
        kind="digital",
        text=text,
        value=float(text),
        status="candidate",
        unit=None,
        quantity=None,
        digit_string="".join(c for c in text if c.isdigit()),
        bbox=box,
        read_path=reason,
        instrument_type="digital_meter",
        confidence=None,
        confidence_calibrated=False,
        estimate_only=True,
        experimental=True,
        alarm=None,
        acceptance_passed=False,
        reading_basis="optical_digits",
        row_confirmation=proof,
    )
    if old:
        for k in (
            "controller_legends",
            "classification",
            "unit",
            "quantity",
            "unit_bbox",
            "unit_checks",
            "unit_evidence",
            "unit_source",
            "instrument_type",
            "reading_basis",
            "input_ports",
            "lead_evidence",
        ):
            if k in old:
                row[k] = old[k]
        row["row_confirmation"] = dict(
            proof, previous_text=old.get("text"), previous_bbox=old.get("bbox")
        )
    return inspection_result(row)


def aligned(a, b):
    return (
        abs(center(a)[1] - center(b)[1]) < 0.42 * max(size(a)[1], size(b)[1])
        and max(contain(a, b), contain(b, a)) > 0.49
    )


def valid_input(v):
    from .measurement_units import needs_review

    if any(
        v.get(k)
        for k in (
            "scene_incomplete",
            "unresolved_windows",
            "reacquire_recommended",
            "display_state",
            "ambiguous_target",
            "unit_conflict",
            "wiring_conflict",
            "optical_only",
            "review_required",
            "lead_evidence",
            "input_ports",
            "channels",
            "requested_quantity",
            "requested_quantities",
            "acceptance_passed",
            "alarm",
            "selector_evidence",
            "multirange_evidence",
            "frozen_value",
        )
    ):
        return False
    if v.get("status") not in (None, "candidate", "unreadable", "multi_display") or needs_review(v):
        return False
    return True


def result_pack(prior, items, aux):
    """Rebuild measurement and quantity fields after resolving any rows."""
    from .instrument_scene import publish
    from .measurement_units import inspection_result

    if not items:
        return prior
    rows = [
        inspection_result(
            {
                k: v
                for k, v in q.items()
                if k
                not in (
                    "instruments",
                    "measurements",
                    "instrument_count",
                    "selected_instrument",
                    "auxiliary_regions",
                )
            }
        )
        for q in items
    ]
    out = publish(rows, prior)
    if "instruments" in prior and len(rows) == 1:
        out = dict(out, instruments=rows, instrument_count=len(rows))
    if prior.get("scene_route"):
        out = dict(out, scene_route=prior["scene_route"])
    if aux or prior.get("auxiliary_regions"):
        out = dict(out, auxiliary_regions=list(prior.get("auxiliary_regions") or []) + aux)
    return out


def controller_context(image, prior, folder, expired, base=None):
    """Resolve local control panels at the end of a full-frame automatic inspection."""
    from .measurement_units import live_reading
    from .instrument_scene import prior_readings
    from . import lit_adjudicate as resolve, panel_knob as knob, role_context as contextual

    folder = Path(folder)
    base = Path(base) if base else folder
    if (
        expired()
        or not valid_input(prior)
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 36
    ):
        return prior
    if not all(
        (folder / k).is_file()
        for k in (cr.WEIGHT, second.WEIGHT, hot.WEIGHT, contextual.WEIGHT, boundary.WEIGHT)
    ):
        return prior
    adjust = knob.structure(image, prior)
    if not adjust and prior.get("kind") not in ("digital", "unknown"):
        return prior
    # Keep partial scenes, selector readings and measurements with safety warnings out of this pass.
    items = list(prior_readings(prior))
    if len(items) > 7 or any(not valid_input(d) or not valid_box(d.get("bbox")) for d in items):
        return prior
    if items and not adjust and any(d.get("kind") != "digital" for d in items):
        return prior
    if not items and live_reading(prior):
        return prior
    if not items and prior.get("status") != "unreadable":
        return prior
    if not adjust and len(items) == 1:
        d = items[0]
        if d.get("unit") and d["unit"] not in ("V", "mV", "µV", "kV"):
            return prior
        if d.get("read_path") not in (
            "main_row",
            "measurement_row",
            "perspective_led_row",
            "complete_screen_context",
            "led_row_color_ctc",
            "led_panel_visible_window",
            "small_luminous_digits",
            "control_window",
        ):
            return prior
    # Reject neutral scenes early. No large temporary float buffers on full megapixel frames.
    quick = image[:: max(1, image.shape[0] // 480), :: max(1, image.shape[1] // 480)]
    b, g, r = cv2.split(quick)
    if cv2.countNonZero(np.uint8((cv2.absdiff(r, g) > 64) & (cv2.max(r, g) > 132))) < 20:
        return prior
    net = cr.model(folder / cr.WEIGHT)
    net2 = second.load(folder / second.WEIGHT)
    sequence = hot.load(folder / hot.WEIGHT)
    guard = contextual.load(folder / contextual.WEIGHT)
    labels = peer_proof(image, items, net, net2, expired, guard)
    pairs = list(cr.paired_rows(image, items, labels))
    if not pairs:
        lateral = interline(image, items, labels)
        if lateral:
            pairs.append(lateral)
    aux = []
    skip = set()
    done = set()
    changed = False
    for i, j, pv, sv in pairs:
        if expired():
            return prior
        a = attach_title(items[i], pv, sv)
        b = attach_title(items[j], pv, sv)
        # A real voltage on one channel and current on another are not a setting.
        if any(e.get("unit") not in (None, "°C", "°F") for e in (a, b)):
            continue
        if a.get("unit") and b.get("unit") and a["unit"] != b["unit"]:
            continue
        dark = le.test_row(image, a)
        if dark:
            a = new_row(a, dark, a["bbox"], "inactive_segment_check")
            if not a:
                return prior
        caption = unambiguous_digit(image, a, net, net2, expired)
        a = with_temperature(a, caption)
        if not a.get("unit"):
            twin = temperature.matched(image, a, b, expired)
            if twin:
                a = with_temperature(a, twin)
        aux.append(
            dict(
                reason="controller_setpoint", bbox=b["bbox"], observed_text=b.get("text"), label=stamp(sv)
            )
        )
        items[i] = a
        skip.add(j)
        done.add(i)
        changed = True
    for i, entry in enumerate(items):
        if i in skip or i in done or adjust or expired():
            continue
        if entry.get("unit"):
            continue
        if entry.get("read_path") in (
            "led_row_color_ctc",
            "control_window",
            "small_luminous_digits",
            "perspective_led_row",
        ):
            caption = unambiguous_digit(image, entry, net, net2, expired)
            if caption and caption["score"] > 0.982 and caption["floor"] > 0.91:
                items[i] = with_temperature(entry, caption)
                changed = True
    if done or len(items) > 1:
        if expired() or not changed:
            return prior
        return result_pack(prior, [e for i, e in enumerate(items) if i not in skip], aux)
    # Candidate-finding is necessary only for a disputed standalone row, a dial
    # below a display, or a completely unreadable scene.
    old = items[0] if items else None
    if old and old.get("unit") and old["unit"] not in ("V", "mV", "kV", "µV") and not adjust:
        return result_pack(prior, items, aux) if changed else prior
    if expired():
        return prior
    z = cc.rows(image, expired)[:10]
    views = [dict(row=cc.rowdict(a, image.shape[1::-1]), labels=[]) for a in z]
    if adjust:
        # A large centre and a coloured cursor alone are not sufficient.
        # The upper luminous row also needs unambiguous independent evidence.
        matches = []
        for i, d in enumerate(z):
            if not knob.joined(image, d, adjust) or expired():
                continue
            q = resolve.read(image, d, sequence, base, expired)
            if (
                q
                and q.get("segments")
                and q["other_models"] >= 3
                and q["other_views"] >= 31
                and q["stable_views"] >= 9
            ):
                matches.append((views[i]["row"], q))
        if len(matches) != 1 or expired():
            return prior
        row, proof = matches[0]
        out = new_row(
            None, dict(proof, adjustment=adjust), row["bbox"], "controller_over_adjustment_wheel"
        )
        out = with_temperature(
            out, dict(token=prior["unit"], bbox=prior["unit_bbox"], proof="adjacent_caption")
        )
        out["unit_evidence"] = "temperature_controller_legend"
        # Unit is established by the inscription. A knob-angle estimate is not a reading.
        aux.append(dict(reason="temperature_setting_dial", bbox=prior["bbox"]))
        return result_pack(prior, [out], aux)
    if expired():
        return prior
    use = set(i for pair in cc.pairs(z) for i in pair)
    if old:
        use.update(i for i, o in enumerate(views[:5]) if aligned(old["bbox"], o["row"]["bbox"]))
    for i in sorted(use):
        if expired():
            return prior
        v = views[i]
        v["labels"] = cr.read(image, v["row"], net, expired)
    pairs = pair_sets(image, z, views)
    # Never pick a different unknown panel on the basis of hue or number size.
    if len(pairs) > 1:
        return prior
    if pairs:
        i, j, p, s = pairs[0]
        d = z[i]
        row = views[i]["row"]
        if old and not aligned(old["bbox"], row["bbox"]):
            return prior
        if (
            old
            and old.get("unit")
            and not on_unit(old.get("unit_bbox"), p)
            and not on_unit(old.get("unit_bbox"), s)
        ):
            return prior
        confirmed = peer_proof(image, [row, views[j]["row"]], net, net2, expired, guard)
        if not any(u["token"] == "PV" and common(u["bbox"], p["bbox"]) for v in confirmed for u in v):
            return prior
        if not any(
            u["token"] == s["token"] and common(u["bbox"], s["bbox"]) for v in confirmed for u in v
        ):
            return prior
        if old:
            old = attach_title(old, p, s)
        alternatives = margin.full_candidates(image, d, z)
        if alternatives:
            # No vote on a truncated input is an independent confirmation of its length.
            widened = []
            for whole in alternatives:
                if expired():
                    return prior
                proof = resolve.read(image, whole, sequence, base, expired)
                if proof and proof["stable_views"] >= 9 and proof["other_models"] >= 3:
                    widened.append((whole, proof))
            if not widened or len({k["text"] for _, k in widened}) != 1:
                return prior
            d, q = widened[0]
            row = cc.rowdict(d, image.shape[1::-1])
            if not valid_box(row["bbox"]):
                return prior
            ext = alternatives[-1]
            q = dict(q, extended_by=ext["extended_by"], confirmation_count=ext["boundary_votes"])
        else:
            q = resolve.read(image, d, sequence, base, expired)
        if old and old.get("text") and old["text"].isdigit() and len(old["text"]) >= 2:
            physical = slots.group(slots.optical(image, d))
            if physical and (
                physical["text"].count(".") == 1
                and physical["text"].replace(".", "") == old["text"]
                and "core" in physical["planes"]
                and len(physical["planes"]) >= 2
                and physical["min_gap"] > 0.54
                and len(physical["thresholds"]) >= 2
                and physical["count"] >= 7
            ):
                q = physical
        if q and not expired():
            d, q = boundary.reconcile(image, d, q, folder, expired)
            row = cc.rowdict(d, image.shape[1::-1])
            if not valid_box(row["bbox"]):
                return prior
        if q and not expired():
            if old and q["text"] == old.get("text"):
                if prior.get("unit") and not old.get("unit"):
                    return result_pack(prior, [old], aux)
                return prior
            record = new_row(old, q, row["bbox"], "controller_process_row")
            if not record:
                return prior
            record = attach_title(record, p, s)
            aux.append(dict(reason="controller_setpoint", bbox=views[j]["row"]["bbox"], label=stamp(s)))
            return result_pack(prior, [record], aux)
    if not old:
        return prior
    if old.get("unit"):
        for i in sorted(use):
            if not aligned(old["bbox"], views[i]["row"]["bbox"]) or expired():
                continue
            t = linked(views[i]["labels"])
            if not t or not old.get("unit_bbox") or not any(on_unit(old["unit_bbox"], q) for q in t):
                continue
            if not linked(peer_proof(image, [views[i]["row"]], net, net2, expired, guard)[0]):
                continue
            out = attach_title(old, *t)
            if not out.get("unit") and not expired():
                return result_pack(prior, [out], aux)
        return prior
    if old.get("read_path") == "measurement_row":
        candidate = extend_illuminated(image, old, z, sequence, net, net2, base, expired)
        if candidate and not expired():
            return result_pack(prior, [candidate], aux)
    return result_pack(prior, items, aux) if changed and not expired() else prior


def extend_illuminated(image, old, regions, sequence, net, net2, base, expired):
    from . import lit_adjudicate as resolve

    prev = old.get("text") or ""
    if not prev or not hot.valid(prev) or old.get("channels") or old.get("unit"):
        return
    bound = old["bbox"]
    caption = unambiguous_digit(image, old, net, net2, expired)
    if not caption or caption["score"] < 0.95 or caption["floor"] < 0.80:
        return
    out = []
    for d in regions[:6]:
        if expired():
            return
        row = cc.rowdict(d, image.shape[1::-1])
        bbox = row["bbox"]
        if not valid_box(bbox) or not aligned(bound, bbox) or contain(bound, bbox) < 0.69:
            continue
        if size(bbox)[0] < size(bound)[0] * 1.26 or size(bbox)[0] > size(bound)[0] * 3.73:
            continue
        if not 0.78 < size(bbox)[1] / size(bound)[1] < 1.39:
            continue
        if abs(bbox[2] - bound[2]) > 0.19 * size(bound)[0]:
            continue
        if caption["bbox"][0] < bbox[2] - 0.041 * size(bbox)[0]:
            continue
        result = resolve.read(image, d, sequence, base, expired)
        if (
            not result
            or result["stable_views"] < 10
            or result["other_models"] < 3
            or result["other_views"] < 22
        ):
            continue
        s = result["text"]
        if not s.replace(".", "").endswith(prev.replace(".", "")) or len(s.replace(".", "")) <= len(
            prev.replace(".", "")
        ):
            continue
        if prev.startswith("-") and not s.startswith("-"):
            continue
        out.append((bbox, result))
    if not out or len({p["text"] for b, p in out}) > 1:
        return
    box, proven = out[0]
    return with_temperature(new_row(old, proven, box, "complete_temperature_row"), caption)
