"""Join distinct rows without interpreting a neighbouring channel or dial tick as the main measurement."""

import re
from collections import Counter
import numpy as np
from . import row_letters as ink
from .instrument_scene import prior_readings, valid_box, same, location, marker
from .measurement_units import UNIT_QUANTITY, live_reading, inspection_result, needs_review
from .panel_roles import result_pack
from . import screen_context as ctx, margin_sign

MODEL = "screen_reality.torchscript"


def blockers(p):
    return (
        not isinstance(p, dict)
        or p.get("status") not in ("candidate", "multi_display", "unreadable")
        or p.get("selected_channel") is not None
        or p.get("selected_instrument") is not None
        or any(
            p.get(k)
            for k in (
                "requested_quantity",
                "requested_quantities",
                "station_id",
                "target_roi",
                "alarm",
                "acceptance_passed",
                "ambiguous_target",
                "scene_incomplete",
                "unresolved_windows",
                "reacquire_recommended",
                "display_state",
                "wiring_conflict",
                "unit_conflict",
                "frozen_value",
                "selector_evidence",
                "active_terminal",
                "configured_range",
                "terminal_range",
                "multirange_evidence",
                "range_override",
                "optical_only",
                "review_required",
                "lead_evidence",
                "input_ports",
            )
        )
        or needs_review(p)
    )


def apertures(shape, layout, row):
    q = row["box"]
    best = 0.0
    for mode, conf, box in layout.get("panes", ()):
        if conf < 0.15 or not valid_box(box):
            continue
        pos = row["center"] / row["wh"]
        if not marker(box, pos, 0.01):
            continue
        a = np.array(box)
        size = a[2:] - a[:2]
        ratio = np.prod(size * row["wh"]) / (row["h"] * row["w"])
        if ratio < 0.44 or ratio > 16.0:
            continue
        best = max(best, float(conf))
    return best


def number(row):
    e = row["e"]
    a = e.get("read") or {}
    b = e.get("verified") or {}
    r = row["reality"]["median"]
    u = row["context"]["median"]
    n = len(row["g"])
    c = row["g"][0]["conf"]
    h = row["h"]
    if n < 2 or c < 0.62:
        return
    ta = a.get("text")
    tb = b.get("text")
    sa = a.get("strong", 0)
    sb = b.get("strong", 0)
    if not ta and not tb:
        return
    goodline = ta and sa >= 4 and a["support"] >= 2 and a["votes"] >= 7 and a["share"] > 0.575
    dots = b.get("labels", {}).get("dot", {})
    strongdot = dots.get("stable", 0) >= 0.47 * b.get("votes", 1) and dots.get("score", 0) > 0.96
    paired = bool(ta and ta == tb and sa >= 2 and sb >= 2)
    joint = bool(
        paired
        and min(a["share"], b["share"]) > 0.71
        and sa + sb >= 14
        and max(a["support"], b["support"]) >= 3
        and min(a["votes"], b["votes"]) >= 7
    )
    read = None
    if joint:
        read = (ta, "two_decoders", 3)
    elif (
        paired
        and sa + sb >= 8
        and min(a["share"], b["share"]) >= 0.50
        and max(a["support"], b["support"]) >= 2
    ):
        read = (ta, "weak_pair", 2)
    elif ta and ta == tb and goodline and a["share"] > 0.78 and b["votes"] >= 3 and b["share"] > 0.64:
        read = (ta, "clear_line", 2)
    elif (
        e.get("stable")
        and tb
        and sb >= 10
        and b["share"] >= 0.90
        and (not ta or tb.replace(".", "") == ta.replace(".", "") and "." in tb and strongdot)
    ):
        read = (tb, "electrode_point", 2)
    elif (
        tb
        and sb >= 6
        and b["support"] >= 3
        and b["share"] >= 0.9
        and b["votes"] >= 12
        and sa == 0
        and strongdot
    ):
        read = (tb, "stable_strokes", 1)
    elif (
        ta
        and tb
        and sa >= 3
        and a["support"] >= 2
        and a["share"] > 0.52
        and (sb == 0 or (sb <= sa * 0.50 and ta in tb))
        and h >= 13
        and r > 0.86
        and u > 0.75
    ):
        read = (ta, "line_margin", 1)
    elif (
        ta
        and tb
        and len(ta) == len(tb)
        and sa >= 24
        and a["support"] >= 4
        and a["share"] > 0.98
        and sum(x != y for x, y in zip(ta, tb)) == 1
        and strongdot
        and u > 0.903
        and r > 0.95
    ):
        read = (ta, "consistent_word", 2)
    elif (
        ta
        and tb
        and sa >= 4
        and a["support"] >= 2
        and a["share"] > 0.79
        and any(s == ta and count >= 4 for s, count in b["second"])
        and u > 0.90
        and r > 0.96
        and strongdot
    ):
        read = (ta, "alternate_electrodes", 1)
    photo = row.get("photo") or {}
    corroborated = (
        ta
        and photo.get("text") == ta
        and photo.get("strong", 0) >= 6
        and photo["support"] >= 2
        and photo["share"] > 0.63
        and a["votes"] >= 6
    )
    if not read and corroborated:
        if tb == ta and sa >= 4 and b["votes"] >= 3 and b["share"] >= 0.78 and a["share"] > 0.75:
            read = (ta, "three_views", 2)
        elif (
            tb
            and ta in tb
            and len(tb) == len(ta) + 1
            and sa >= 3
            and a["share"] > 0.73
            and any(s == ta and count >= 3 for s, count in b["second"])
            and photo["support"] >= 3
            and (
                strongdot
                or photo["strong"] >= 12
                and dots.get("stable", 0) >= 11
                and dots.get("score", 0) > 0.98
            )
        ):
            read = (ta, "leading_cell", 2)
        elif (
            tb
            and sa == 0
            and len(ta) == len(tb)
            and ta[:-1] == tb[:-1]
            and a["share"] > 0.62
            and photo["support"] >= 4
            and photo["strong"] >= 14
            and photo["share"] > 0.9
            and any(s == ta and count >= 4 for s, count in b["second"])
            and strongdot
        ):
            read = (ta, "end_cell", 2)
    if not read:
        return
    s, reason, level = read
    digits = s.lstrip("-").replace(".", "")
    if not 2 <= len(digits) <= 8:
        return
    if s.startswith("-") and reason not in ("two_decoders", "weak_pair", "clear_line", "electrode_point"):
        return
    if not re.fullmatch(r"-?(?:\d+(?:\.\d+)?|\.\d+)", s):
        return
    if set(digits) == {"8"} and not e.get("stable"):
        return
    row.update(
        text=s,
        basis=reason,
        grade=level,
        agree=joint,
        support=sa + sb,
        present=round((0.72 * r + 0.28 * u), 5),
        approved=False,
    )


def choose_number(v):
    number(v)
    evidence = v.get("isolated")
    if not evidence:
        return
    b = evidence["verified"]
    s = b["text"]
    a = evidence["read"]
    strong = (
        a["strong"] + b["strong"] >= 14
        and min(a["support"], b["support"]) >= 3
        and min(a["share"], b["share"]) > 0.577
        and b["strong"] >= 5
    )
    if v.get("agree") and not v["e"].get("ink_type"):
        return
    if "text" in v and v["text"] != s:
        if not strong or v["grade"] >= 2:
            return
        if v["text"].startswith("-") != s.startswith("-"):
            return
        if "." in v["text"] and "." not in s:
            return
    if v["g"][0]["conf"] < 0.707 or v["reality"]["median"] < 0.77 or v["context"]["median"] < 0.71:
        return
    if not re.fullmatch(r"-?(?:\d+(?:\.\d+)?|\.\d+)", s):
        return
    if not 2 <= len(s.lstrip("-").replace(".", "")) <= 8:
        return
    if s.startswith("-") and not evidence["stable"]:
        return
    if not strong and not evidence["stable"]:
        return
    if v.get("disagreement") and not (
        strong
        and s == (v["e"].get("read") or {}).get("text")
        and len(s) == len(v["disagreement"])
        and sum(u != t for u, t in zip(s, v["disagreement"])) == 1
        and a["strong"] >= 9
        and b["votes"] >= 12
        and b["support"] >= 4
        and b["share"] > 0.71
    ):
        return
    if s == v.get("text") and v.get("grade", 0) > 2:
        return
    v.update(
        text=s,
        grade=3 if strong else 2,
        agree=strong or evidence["stable"],
        basis=evidence["ink_type"] + "_separated",
        support=a["strong"] + b["strong"],
        approved=False,
        present=round(0.72 * v["reality"]["median"] + 0.28 * v["context"]["median"], 5),
        e=dict(v["e"], **evidence),
        unfiltered=v["e"],
    )


def materialize(shape, layout, rows, image=None):
    wh = np.array(shape[:2][::-1])
    pool = []
    for details in rows:
        g = details["g"]
        frame = ink.describe(g, wh)
        if frame is None:
            continue
        v = dict(details, **frame, role=None)
        choose_number(v)
        if image is not None:
            margin_sign.near_frame(image, v)
        if v.get("edge") and not v.get("agree"):
            info = v["edge"]
            a = info["read"]
            b = info["verified"]
            if not v.get("text") or v["text"] == a["text"]:
                v.update(
                    text=a["text"],
                    grade=2,
                    agree=True,
                    basis="isolated_body",
                    support=a["strong"] + b["strong"],
                    approved=False,
                    present=0.72 * v["reality"]["median"] + 0.28 * v["context"]["median"],
                    e=dict(v["e"], read=a, verified=b),
                )
        if "text" not in v:
            continue
        v["pane"] = apertures(shape, layout, v)
        v["letters"] = ink.labels(v)
        v["marks"] = ink.marks(v)
        pool.append(v)
    # Assign an explicit word before suppressing the row on appearance alone.
    # A genuine secondary colour panel can look printed in context.
    for v in pool:
        v["approved"] = bool(v["grade"] >= 2 and v["present"] > 0.69 and v["h"] >= 12)
    for v in pool:
        ink.assign(v, pool)
    from . import caption_link as link

    for v in pool:
        complete_edge(v)
    for v in pool:
        link.assign(v, pool)
    co_visible(pool)
    from . import emitted_suffix as es

    es.associate(pool)
    chosen = []
    for v in pool:
        context = v["present"]
        ng = len(v["g"])
        view = v["g"][0]
        level = v["grade"]
        pane = v["pane"]
        unit = v["unit"]
        text = v["text"]
        h = v["h"]
        role = v["role"]
        if v["basis"] == "isolated_body" and not v.get("edge_confirmed"):
            continue
        if v.get("role") in ("HOLD", "MAX", "MIN", "SET", "LIMIT", "OUT", "IN", "PEAK", "AVG", "REL"):
            continue
        clear = bool(
            (v["agree"] or v["basis"] in ("clear_line", "three_views"))
            and unit
            and unit["rank"] >= 4
            and unit["source"] == "row_and_suffix"
            and unit["n"] >= 3
            and unit["clear"] >= 2
        )
        caption = any(
            u["n"] >= 2 and u["clear"] >= 1 and u["code"] in ("CURRENT", "VOLTAGE", "DC", "AC", "V", "A")
            for u in v["letters"]
        )
        paired_words = (
            v["basis"] in ("clear_line", "three_views")
            and unit
            and unit["rank"] == 4
            and v.get("photo")
            and v["photo"]["text"] == v["text"]
        )
        if paired_words and context > 0.52 and h >= 14:
            clear = True
        if v.get("verified_edge"):
            clear = True
        if not clear and (
            context < (0.56 if caption and v["agree"] else 0.635)
            or (context < 0.83 and pane < 0.35 and not unit and not caption)
        ):
            continue
        if h < 10.6 and not (clear and h > 8.5):
            continue
        if not clear and level == 1 and not (ng >= 3 and context > 0.882 and (pane > 0.39 or h > 32)):
            continue
        if not clear and ng < 3 and (context < 0.92 or not pane > 0.43):
            continue
        if view["conf"] < 0.698 or not (
            unit or role or pane > 0.32 or context > 0.91 and ng >= 3 or caption and v["agree"]
        ):
            continue
        if (
            level <= 2
            and not v["agree"]
            and role not in ("PV", "SV")
            and not clear
            and context < 0.749
            and not (v["basis"] == "clear_line" and v["unit"])
            and not caption
        ):
            continue
        v["score"] = float(
            1.0 * level + 0.47 * ng + 0.7 * pane + 1.75 * context + 1.9 * bool(unit) + 0.3 * bool(role)
        )
        v["approved"] = True
        chosen.append(v)
    result = []
    for v in sorted(chosen, key=lambda x: -x["score"]):
        if any(same(v["box"], x["box"]) for x in result):
            continue
        result.append(v)
    return result


def separation(top, other):
    x, y = ink.inside(top, other["center"])
    return float(x), float(y)


def control(rows):
    """A legible set value must not become the live process value."""
    # A printed SV between a full size process row and smaller setting
    # can be localized from both. Give one legend only one owner.
    for q in rows:
        close = [u for u in q["letters"] if u["code"] == "SV" and u["n"] >= 2 and abs(u["dy"]) < 0.69]
        if not close:
            continue
        for r in rows:
            if r is q or q["h"] < 1.29 * r["h"] or q["dir"] @ r["dir"] < 0.94:
                continue
            x, y = separation(q, r)
            if not (0.82 < y < 1.70 and abs(x) < 1.35):
                continue
            legends = [z for z in r["letters"] if z["code"] == "SV" and z["n"] >= 2 and z["dy"] < -0.16]
            if q["role"] == "SV" and any(
                v["dy"] > 0.35 and same(v["rect"], u["rect"]) for u in legends for v in close
            ):
                q["role"] = None
                r["role"] = "SV"
    settings = [q for q in rows if q["role"] == "SV"]
    for v in settings:
        before = []
        for q in rows:
            if q is v or q["role"] not in (None, "PV") or q["dir"] @ v["dir"] < 0.93:
                continue
            x, y = separation(q, v)
            if not 0.83 < y < 2.72 or abs(x) > max(1.0, 0.46 * q["aspect"]):
                continue
            if not 0.37 < v["h"] / q["h"] < 1.45:
                continue
            before.append((abs(x) * 0.3 + y, q))
        if before:
            q = min(before, key=lambda t: t[0])[1]
            if q["role"] is None:
                q["role"] = "above_setpoint"
            q["set_box"] = v["box"]
    lower = []
    for q in rows:
        if q["role"] not in ("PV", "above_setpoint"):
            continue
        for r in rows:
            if q is r or r["role"] or q["dir"] @ r["dir"] < 0.941:
                continue
            x, y = separation(q, r)
            if 0.83 < y < 2.72 and abs(x) < max(1.0, 0.46 * q["aspect"]) and r["h"] < q["h"] * 1.1:
                lower.append(r)
    for r in lower:
        r["role"] = "lower_auxiliary"
    return [q for q in rows if q["role"] not in ("SV", "lower_auxiliary")]


def slim(row):
    return dict(
        index=row["index"],
        text=row["text"],
        unit=(row.get("unit") or {}).get("code"),
        reason=row["basis"],
        shape=[round(row["w"], 2), round(row["h"], 2)],
        evidence=row["support"],
        quality=row["grade"],
        role=row.get("role"),
        letter=row.get("unit"),
        association=round(row["pane"], 4),
        confidence=row["present"],
        box=row["box"],
    )


def electrical_pair(u, v):
    return bool(
        u
        and v
        and {UNIT_QUANTITY.get(u["code"]), UNIT_QUANTITY.get(v["code"])} == {"current", "voltage"}
        and not same(u["rect"], v["rect"])
    )


def companion(x, y):
    if x is y or x["dir"] @ y["dir"] < 0.88:
        return False
    if min(x["h"], y["h"]) < 0.54 * max(x["h"], y["h"]):
        return False
    along, down = separation(x, y)
    return (
        abs(down) < 0.66
        and abs(along) < 8.5
        and abs(along) > x["aspect"] * 0.48
        or 0.81 < abs(down) < 3.55
        and abs(along) < max(1.18, x["aspect"] * 0.55)
    )


def pair_letters(rows):
    for v in rows:
        v["paired"] = False
    for i, v in enumerate(rows):
        if v["role"]:
            continue
        for t in rows[i + 1 :]:
            if t["role"] or not (companion(v, t) or companion(t, v)):
                continue
            vertical = abs(separation(v, t)[1]) > 0.7

            def options(q):
                if q["unit"]:
                    return [q["unit"]]
                out = []
                if q.get("weak_unit") and q["weak_unit"]["cost"] < 0.24:
                    out.append(q["weak_unit"])
                for m in q["letters"]:
                    if m["code"] not in ("V", "A", "mA", "mV") or m["clear"] < 2:
                        continue
                    above = (
                        not vertical and 0.56 < abs(m["dy"]) < 1.26 and abs(m["dx"]) < 0.53 * q["aspect"]
                    )
                    side = bool(m["right"] and m["n"] >= 3 and m["power"] >= 21 and m["clear"] >= 3)
                    matching = vertical and 0.59 < abs(m["dy"]) < 1.03 and abs(m["dx"]) < 0.46 * q["aspect"]
                    supported = (
                        matching
                        and m["power"] >= 15
                        and m["n"] >= 2
                        and q["pane"] > 0.24
                        and q["agree"]
                        and q["present"] > 0.9
                        and q["g"][0]["lit"] < 0.5
                    )
                    corroborated_side = bool(
                        side
                        or m["right"]
                        and m["n"] >= 2
                        and m["power"] >= 14
                        and m["agree"] >= 2
                        and q["basis"] == "emission_separated"
                        and q["agree"]
                    )
                    if supported or above or corroborated_side:
                        out.append(dict(m, rank=2, source="paired_captions"))
                return out

            pairs = [(a, b) for a in options(v) for b in options(t) if electrical_pair(a, b)]
            if len(pairs) != 1:
                continue
            a, b = pairs[0]
            if a["rank"] < 3 and b["rank"] < 3:
                if a["source"] != "paired_captions" or b["source"] != "paired_captions":
                    continue
                if abs(a["dy"] - b["dy"]) > 0.28:
                    continue
            if min(a["rank"], b["rank"]) < 3:
                if not (v["agree"] and t["agree"]):
                    continue
                if min(v["present"], t["present"]) < 0.83:
                    continue
            if not v["unit"]:
                v["unit"] = a
            if not t["unit"]:
                t["unit"] = b
            v["paired"] = True
            t["paired"] = True
    # Never use one glyph on two separate readings.
    for i, v in enumerate(rows):
        u = v["unit"]
        if not u:
            continue
        for t in rows[i + 1 :]:
            m = t["unit"]
            if not m or not same(u["rect"], m["rect"]):
                continue
            left = ink.plausibility(v, u["rect"])
            right = ink.plausibility(t, m["rect"])
            if left is not None and right is not None and abs(left - right) > 0.17:
                victim = v if left > right else t
                victim["unit"] = None
                victim["paired"] = False
            else:
                v["unit"] = t["unit"] = None
                v["paired"] = t["paired"] = False
            if not v["unit"]:
                break


def attach(v, previous=None):
    from .measurement_units import format_digital_row

    unit = v["unit"]
    text = v["text"]
    if previous and previous.get("text") == text:
        q = dict(previous)
    else:
        q = dict(
            kind="digital",
            status="candidate",
            text=text,
            value=float(text),
            unit=None,
            bbox=v["box"],
            primary_row_bbox=v["box"],
            digit_string=text.lstrip("-").replace(".", ""),
            instrument_type="digital_meter",
            instrument_type_source="verified_digits",
            read_path="physical_display_row",
            reading_basis="optical_digits",
            classification=dict(family="digital", source="digits_and_panel_context"),
        )
        if previous:
            q["previous_observation"] = {
                k: previous.get(k) for k in ("text", "value", "unit", "bbox", "read_path")
            }
            if previous.get("unit"):
                for k in (
                    "unit",
                    "unit_bbox",
                    "unit_evidence",
                    "unit_source",
                    "unit_checks",
                    "reading_basis",
                ):
                    if k in previous:
                        q[k] = previous[k]
        labels = (v["e"].get("verified") or {}).get("labels") or {}
        if "." in text and labels.get("dot", {}).get("stable", 0) >= 3:
            q["decimal_point"] = (np.asarray(labels["dot"]["center"]) / v["wh"]).tolist()
        if v.get("sign"):
            q["negative_sign"] = v["sign"]["center"]
            q["sign_verification"] = v["sign"]
        elif "-" in text and labels.get("sign", {}).get("stable", 0) >= 3:
            q["negative_sign"] = (np.asarray(labels["sign"]["center"]) / v["wh"]).tolist()
    if unit and not q.get("unit"):
        q.update(
            unit=unit["code"],
            unit_evidence=unit["source"],
            unit_bbox=unit["rect"],
            unit_source="row_aligned_legend",
            reading_basis="with_unit",
        )
    q.update(
        quantity=UNIT_QUANTITY.get(q.get("unit")),
        row_verification=slim(v),
        estimate_only=True,
        experimental=True,
        confidence=None,
        confidence_calibrated=False,
        alarm=None,
        acceptance_passed=False,
        review_required=True,
        optical_only=True,
        measurements=[],
    )
    return inspection_result(format_digital_row(q))


def shared_lcd(rows, prior):
    """Stacked subchannels on one tilted LCD with a single already known line."""
    if len(rows) != 2 or len(prior) != 1 or prior[0].get("kind") != "digital":
        return
    candidates = sorted(rows, key=lambda q: q["center"][1])
    a, b = candidates
    if not (a["paired"] and b["paired"] and a["agree"] and b["agree"]):
        return
    if max(q["g"][0]["lit"] for q in rows) > 0.16 or min(q["present"] for q in rows) < 0.84:
        return
    if min(q["pane"] for q in rows) < 0.19 or max(q["pane"] for q in rows) > 0.65:
        return
    if not electrical_pair(a["unit"], b["unit"]):
        return
    if not all(q["unit"]["source"] == "active_glyph" and q["unit"]["n"] >= 3 for q in rows):
        return
    if not all(q["support"] >= 21 and q["h"] >= 16 for q in rows):
        return
    x, y = separation(a, b)
    if abs(x) > 0.61 or not 0.95 < y < 1.52 or not 0.61 < b["h"] / a["h"] < 0.95:
        return
    old = prior[0]
    if (
        not same(location(old), b["box"])
        or old.get("text") != b["text"]
        or old.get("unit") != b["unit"]["code"]
    ):
        return
    if old.get("channels"):
        return
    main = attach(a)
    secondary = attach(b, old)
    return dict(
        main,
        channels=[dict(main, role="primary"), dict(secondary, role="secondary")],
        selected_channel=0,
        channel_selection="larger_upper_row_on_shared_glass",
    )


def prior_ok(p):
    if blockers(p):
        return False
    if p.get("channels") and any(
        not isinstance(t, dict)
        or t.get("status") != "unreadable"
        or t.get("role") != "instrument"
        or t.get("value") is not None
        or blockers(t)
        for t in p["channels"]
    ):
        return False
    return True


def auxiliary(old, reason):
    return dict(
        reason=reason, **{k: old.get(k) for k in ("kind", "bbox", "text", "value", "unit", "read_path")}
    )


def proposed(v, all_rows, known):
    if v["role"] in ("PV", "above_setpoint"):
        return bool(v["grade"] >= 2 and v["present"] > 0.81 and v["support"] >= 11 and v["h"] >= 14)
    if v["role"]:
        return False
    letters = v["unit"]
    if (
        v["paired"]
        and v["grade"] >= 2
        and (v["present"] > 0.50 or v.get("paired_suffix") or v["agree"] and letters["rank"] >= 4)
    ):
        return True
    if v["grade"] == 1 and v["present"] < 0.92:
        return False
    if (
        v["agree"]
        and v["present"] > 0.56
        and any(m["code"] in ("CURRENT", "VOLTAGE") and m["clear"] for m in v["letters"])
    ):
        for r in all_rows:
            if not companion(v, r) or not r["agree"] or r["present"] < 0.56:
                continue
            if any(
                {a["code"], b["code"]} == {"VOLTAGE", "CURRENT"}
                and a["clear"]
                and b["clear"]
                and abs(a["dy"] - b["dy"]) < 0.285
                for a in v["letters"]
                for b in r["letters"]
            ):
                return True
    if v["present"] < 0.78:
        return False
    if v["support"] < 8 and (v["pane"] < 0.64 or len(v["g"]) < 4):
        return False
    if len(v["text"].lstrip("-").replace(".", "")) < 2:
        return False
    if v["agree"] and letters and letters["rank"] >= 3 and v["pane"] > 0.37 and len(v["g"]) >= 3:
        return True
    if v["agree"] and v["pane"] > 0.48 and v["h"] > 25 and v["present"] > 0.86 and len(v["g"]) >= 4:
        if not known and len(all_rows) == 1 and not letters:
            return False
        if (
            v["g"][0]["lit"] < 0.16
            and len(known) == 1
            and any(z.get("unit") and z.get("status") == "candidate" for z in known)
        ):
            if not any(k["code"] in ("AC", "DC", "°C", "°F") and k["n"] >= 2 for k in v["letters"]):
                return False
        return True
    if (
        v["basis"] == "leading_cell"
        and any(t["unit"] and t["agree"] for t in all_rows)
        and "." in v["text"]
    ):
        return True
    if len(all_rows) < 2:
        return False
    if (
        v["agree"]
        and v["h"] >= 23
        and v["pane"] > 0.32
        and any(z["code"] in ("DC", "AC", "V", "A") and z["n"] >= 2 for z in v["letters"])
    ):
        return True
    pairs = [t for t in all_rows if not t["role"] and companion(v, t) and t["present"] > 0.84]
    for r in pairs:
        if v["grade"] < 2 and r["grade"] < 2:
            continue
        x, y = separation(v, r)
        if not 0.57 < v["h"] / r["h"] < 1.67:
            continue
        if min(v["pane"], r["pane"]) > 0.52 and min(len(v["g"]), len(r["g"])) >= 3:
            return True
        if v["agree"] and r["agree"] and v["h"] >= 19 and r["h"] >= 19 and (letters or r["unit"]):
            if min(v["present"], r["present"]) > 0.86 and not r["paired"] and abs(y) < 2.05:
                return True
        if (
            v["grade"] >= 2
            and r["grade"] >= 2
            and v["present"] > 0.91
            and abs(y) < 0.46
            and v["g"][0]["lit"] > 0.85
            and r["g"][0]["lit"] > 0.85
            and v["h"] > 14
            and "." in v["text"]
            and "." in r["text"]
            and v["support"] >= 7
            and r["support"] >= 7
        ):
            return True
    for q in known:
        if q.get("kind") != "digital" or not valid_box(location(q)):
            continue
        b = location(q)
        center = ink.point(b) * v["wh"]
        x, y = ink.inside(v, center)
        if (
            abs(y) < 0.54
            and v["aspect"] * 0.5 < abs(x) < 8.2
            and "." in v["text"]
            and "." in str(q.get("text"))
            and v["h"] > 17
            and v["present"] > 0.90
            and v["grade"] >= 2
            and len(v["g"]) >= 3
            and 0.57 < (b[3] - b[1]) * v["wh"][1] / v["h"] < 1.65
            and v["g"][0]["lit"] > 0.68
        ):
            return True
    return False


def revise(old, v):
    if old.get("kind") != "digital" or old.get("channels") or old.get("instruments") or blockers(old):
        return old
    s = v["text"]
    prev = old.get("text")
    if not prev or not isinstance(prev, str):
        return old
    unit = (v["unit"] or {}).get("code")
    if old.get("unit") and unit and old["unit"] != unit:
        return old
    if prev == s:
        if (
            not old.get("unit")
            and unit
            and (
                v["grade"] >= 2
                or v["unit"]["rank"] >= 3
                and v["present"] > 0.92
                and (v["unit"]["n"] >= 3 or v["role"])
            )
            and (v["present"] > 0.76 or v["paired"])
        ):
            return attach(v, old)
        return old
    if v["present"] < 0.81:
        return old
    if (
        v.get("verified_edge")
        and not old.get("unit")
        and s + "1" == prev
        and unit == "V"
        and not old.get("unit_inferred")
    ):
        return attach(v, old)
    if not v["agree"] and v["basis"] != "end_cell":
        return old
    if old.get("reading_basis") in ("rotary_selector", "selector") or old.get("unit_inferred"):
        return old
    if prev.startswith("-") and not s.startswith("-"):
        return old
    if prev.lstrip("-") == s.lstrip("-") or (
        s.startswith("-")
        and prev == "0" + s[1:]
        and not old.get("unit")
        and (v.get("photo") or {}).get("text") == s
    ):
        if (
            v.get("sign")
            or v["e"].get("stable")
            and v["e"]["verified"]["labels"].get("sign", {}).get("stable", 0) >= 5
        ):
            return attach(v, old)
    if (
        prev.replace(".", "") == s.replace(".", "")
        and "." in s
        and "." not in prev
        and (
            v["e"].get("stable")
            or v["e"]["verified"]["labels"].get("dot", {}).get("stable", 0) >= 12
            and (v.get("photo") or {}).get("text") == s
        )
        and v["support"] >= 14
        and (v["role"] in ("PV", "above_setpoint") or unit and v["pane"] > 0.59)
    ):
        return attach(v, old)
    if (
        v["basis"] == "end_cell"
        and not old.get("unit")
        and len(prev.replace(".", "")) == len(s.replace(".", ""))
        and prev.replace(".", "")[:-1] == s.replace(".", "")[:-1]
    ):
        return attach(v, old)
    return old


def merge(image, p, layout, rows, folder=None, expired=lambda: False):
    if not rows or not prior_ok(p):
        return p
    old = list(prior_readings(p))
    if not old and live_reading(p):
        old = [p]
    if any(not prior_ok(q) or not live_reading(q) for q in old):
        return p
    if old and not any(q.get("kind") == "digital" for q in old):
        return p
    if not old and p.get("status") != "unreadable":
        return p
    from . import emitted_suffix as es

    if folder:
        es.inspect(image, rows, folder, expired)
        if expired():
            return p
    pool = materialize(image.shape, layout, rows, image)
    if not pool:
        return p
    if folder:
        from . import socket_exclusion as se

        resolved = se.review(image, p, pool, folder, expired)
        if resolved is not p:
            return resolved
    live = control(pool)
    if not live:
        return p
    pair_letters(live)
    for v in live:
        margin_sign.add(image, v, rows)
    special = shared_lcd(live, old)
    if special:
        return result_pack(p, [special], [])
    old = [partition(q, live) for q in old]
    remaining = set(range(len(old)))
    new = list(old)
    added = []
    aux = []
    changes = 0
    for v in live:
        close = [i for i, q in enumerate(old) if same(location(q), v["box"])]
        if close:
            idx = next((i for i in close if old[i].get("text") == v["text"]), close[0])
            if idx not in remaining:
                continue
            remaining.discard(idx)
            existing = old[idx]
            revised = revise(existing, v)
            if revised is not existing:
                changes += 1
                new[idx] = revised
            continue
        if any(same(location(q), v["box"]) for q in added):
            continue
        if subsidiary(v, old, live):
            continue
        if not proposed(v, live, old):
            continue
        # Do not turn an extra status line on a handheld into a new meter.
        if len(old) == 1 and location(old[0]) is not None and not v["role"]:
            if len(live) == 1:
                continue
            if not v["paired"] and not any(companion(v, u) for u in live) and len(live) == 2:
                continue
        if p.get("kind") == "pointer" and len(live) == 1:
            confirmed_setpoint = bool(
                v.get("set_box")
                and v["role"] == "PV"
                and v["support"] >= 14
                and v["pane"] > 0.47
                and v["present"] > 0.9
            )
            if not (v["unit"] and v["agree"] and v["pane"] > 0.5 or confirmed_setpoint):
                continue
        added.append(attach(v))
    # Suppress a control setting only after a corresponding process row is
    # accounted for. Keep its text and its full location in auxiliary_regions.
    for v in pool:
        role = v["role"]
        if role not in ("SV", "lower_auxiliary"):
            continue
        if not any(
            q.get("role") in ("PV", "above_setpoint")
            and companion(q, v)
            and any(z and same(location(z), q["box"]) for z in new + added)
            for q in live
        ):
            continue
        for j in sorted(remaining.copy()):
            x = new[j]
            if x.get("kind") != "digital" or not same(location(x), v["box"]):
                continue
            if x.get("text") != v["text"] and role != "SV":
                continue
            aux.append(auxiliary(x, "setting_row" if role == "SV" else "secondary_row"))
            remaining.discard(j)
            new[j] = None
            changes += 1
    if not changes and not added:
        return p
    # Displace an unlocated legacy transcription only for a fully resolved
    # process/set pair or an independent, verified measurement row.
    if len(old) == 1 and location(old[0]) is None:
        if len(added) != 1 or not any(v.get("set_box") for v in live):
            return p
        aux.append(auxiliary(old[0], "unlocated_legacy"))
        new = []
    # A cluster of much smaller legends cannot compete with the verified
    # primary number(s). Keep the old evidence as auxiliary, not lost.
    if (
        len(live) == 1
        and live[0].get("sign")
        or len(live) >= 2
        and sum(int(v["paired"]) for v in live) >= 2
    ):
        high = max(v["h"] for v in live)
        for j in sorted(remaining):
            if j >= len(new):
                continue
            x = new[j]
            b = location(x)
            if b is None or x.get("kind") != "digital" or x.get("unit") or x.get("channels"):
                continue
            if (b[3] - b[1]) * image.shape[0] >= 0.33 * high:
                continue
            if (b[2] - b[0]) * image.shape[1] >= 1.5 * high:
                continue
            aux.append(auxiliary(x, "tiny_unconfirmed_legend"))
            new[j] = None
    output = [t for t in new if t] + added
    if not output or any(not valid_box(location(v)) for v in output):
        return p
    out = result_pack(p, output, aux)
    if p.get("channels"):
        unresolved = [
            q.get("bbox")
            for q in p["channels"]
            if not any(same(q.get("bbox"), location(v)) for v in output)
        ]
        if unresolved:
            out = dict(
                out,
                unresolved_windows=unresolved,
                scene_incomplete=True,
                estimate_only=True,
                alarm=None,
                acceptance_passed=False,
                review_required=True,
                optical_only=True,
                measurements=[],
            )
    return out


def possible(p, layout):
    if not layout or not prior_ok(p):
        return False
    if p.get("kind") == "pointer" and p["status"] != "unreadable":
        return False
    return bool(
        layout.get("micro")
        or layout.get("raw")
        or layout.get("panes")
        or layout.get("family", {}).get("family") in ("digital", "unknown")
        or p.get("kind") in ("digital", "mixed")
        or p.get("status") == "unreadable"
    )


def review(reader, image, p, layout, folder):
    if not possible(p, layout) or reader._over_budget():
        return p
    from . import line_evidence as le, display_words as dw, nearby_ink as ni, photo_digits as pd
    from . import screen_channels, lit_segments

    expired = reader._over_budget
    groups = screen_channels.locate(le.load(folder / screen_channels.WEIGHT), image, layout, expired, True)
    if expired() or not groups:
        return p
    obs = le.capture(image, groups, folder, expired)
    if expired():
        return p
    from . import row_caption as rc, colour_rows as cr

    filtered = lit_segments.collect(image, groups, obs, folder, expired)
    if expired() or not obs and not filtered:
        return p
    new = cr.additional(image, groups, obs, filtered, folder, expired)
    if expired():
        return p
    captions = dw.observe(image, groups, obs, folder, expired)
    if (not captions and not new) or expired():
        return p
    photo = pd.read(image, groups, obs, folder, expired)
    if expired():
        return p
    alt = ctx.evaluate(ctx.load(folder / MODEL), image, [groups[x["index"]] for x in captions], expired)
    if expired():
        return p
    marks = ni.capture(image, groups, obs, captions, folder, expired)
    if expired():
        return p
    auxiliary = {x["index"]: x for x in marks}
    notes = {x["index"]: dict(x, reality=h) for x, h in zip(captions, alt)}
    rows = [
        dict(notes[j], photo=photo.get(j), aux=auxiliary.get(j, {}), e=e, g=groups[j])
        for e in obs
        if (j := e["index"]) in notes
    ]
    rows = cr.recover(rows, groups, filtered, new)
    if expired():
        return p
    labels = rc.observe(image, groups, obs, filtered, folder, expired)
    for v in rows:
        v["halo"] = labels.get(v["index"], [])
    if expired():
        return p
    out = merge(image, p, layout, rows, folder, expired)
    return p if expired() else out


def partition(old, live):
    """Tighten an oversized box only when the original text picks one peer."""
    b = location(old)
    if old.get("kind") != "digital" or not valid_box(b):
        return old
    vs = [q for q in live if same(b, q["box"]) and q["present"] > 0.88]
    if len(vs) < 2:
        return old
    exact = [v for v in vs if v["text"] == old.get("text")]
    if len(exact) != 1:
        return old
    q = exact[0]
    other = [r for r in vs if companion(q, r) and not same(r["box"], q["box"])]
    if not other or (b[2] - b[0]) < 1.54 * (q["box"][2] - q["box"][0]):
        return old
    return dict(old, bbox=q["box"], primary_row_bbox=q["box"], aperture_bbox=b)


def subsidiary(v, known, live):
    """A history list or statistics on the same LCD do not form new meters."""
    for q in known:
        if q.get("kind") != "digital" or not valid_box(location(q)):
            continue
        if (
            v.get("paired")
            and v.get("unit")
            and q.get("unit")
            and (
                {UNIT_QUANTITY.get(v["unit"]["code"]), UNIT_QUANTITY.get(q["unit"])}
                == {"current", "voltage"}
            )
        ):
            continue
        box = location(q)
        point = ink.point(box) * v["wh"]
        x, y = ink.inside(v, point)
        primary_h = (box[3] - box[1]) * v["wh"][1]
        if v["h"] < 0.57 * primary_h and abs(x) < max(1.61, 0.56 * v["aspect"]) and abs(y) < 7.45:
            return True
        if (
            v["unit"]
            and v["unit"]["code"] == "Hz"
            and abs(y) < 2.16
            and abs(x) < v["aspect"] * 0.78
            and v["h"] < 0.78 * primary_h
        ):
            return True
        if (
            abs(x) < 0.53 * v["aspect"]
            and -2.52 < y < -0.79
            and not v["unit"]
            and q.get("text") == v["text"]
        ):
            return True
    return False


def complete_edge(v):
    """Check a suffix that could have been consumed as an extra '1'."""
    if v["unit"] or v["role"] or v["present"] < 0.84 or v["basis"] != "line_margin":
        return
    f = v.get("filtered") or {}
    s = v["text"]
    if not f or len(f.get("maps", ())) < 3:
        return
    a = v["e"]["read"]
    b = v["e"]["verified"]
    if b["text"] != s + "1" or "." not in s or b["strong"] > 1 or a["support"] < 2:
        return
    readings = [f.get(k) or {} for k in ("original", "verified", "photo")]
    if not all(x.get("text") == s for x in readings):
        return
    if readings[-1]["support"] < 2 or readings[-1]["strong"] < 5 or readings[-1]["share"] < 0.87:
        return
    point = readings[1].get("labels", {}).get("dot") or {}
    if point.get("stable", 0) < 2 or point.get("score", 0) < 0.96:
        return
    votes = Counter(a["unit_votes"])
    labels = [
        m
        for m in v["letters"]
        if m["code"] in ("A", "V")
        and m["right"]
        and m["clear"]
        and m["power"] >= 7
        and abs(m["dy"]) < 0.33
        and votes[m["code"]] >= 4
    ]
    if len(labels) != 1:
        return
    o = labels[0]
    if any(k.endswith(o["code"]) and k != o["code"] and n >= 2 for k, n in votes.items()):
        return
    v.update(
        verified_edge=True,
        grade=2,
        basis="suffix_after_decimal",
        unit=dict(o, rank=3, source="glyph_and_colour_separation"),
        e=dict(v["e"], verified=readings[1]),
    )


def co_visible(rows):
    """Look for a pair of small same-level numbers on one illuminated panel.

    A weak secondary observation cannot pass alone. Require a verification
    of both complete strings, both actual suffix positions and distinct
    units. Narrow the geometry using only detections that localize a suffix.
    """
    supported = []
    for v in rows:
        if (
            v["role"]
            or v["basis"] not in ("clear_line", "three_views")
            or v["context"]["median"] < 0.82
            or v["g"][0]["lit"] < 0.75
            or v["h"] < 12
            or "." not in v["text"]
        ):
            continue
        a = v["e"]["read"]
        p = v.get("photo") or {}
        if not p or p["text"] != a["text"] or p["strong"] < 5 or a["strong"] < 4:
            continue
        if min(a["support"], p["support"]) < 2:
            continue
        choices = []
        for o in v["words"]:
            code = o["local"]
            if o["slot"] != "unit" or code not in ("V", "A", "mA", "mV", "µA", "µV"):
                continue
            d = v["g"][o["i"]]
            w = d["unit"]
            if not w or w["token"] != code or w["confidence"] < 0.78 or o["verified"] < 4:
                continue
            if min(q["unit_votes"].get(code, 0) for q in (a, p)) < 5:
                continue
            b = ink.describe([d], v["wh"])
            if not b:
                continue
            dx, dy = ink.inside(b, w["location"])
            if not -0.14 < dx - 0.5 * b["aspect"] < 0.56 or abs(dy) > 0.36:
                continue
            coords = np.array(w["poly"])
            rect = np.clip(np.r_[coords.min(0), coords.max(0)] / np.tile(v["wh"], 2), 0, 1).tolist()
            if valid_box(rect):
                choices.append((code, rect, b))
        if choices and len({t[0] for t in choices}) == 1:
            supported.append((v, choices))
    for v, a in supported:
        for r, b in supported:
            if r is v or not companion(v, r) or abs(separation(v, r)[1]) > 0.48:
                continue
            if not 0.74 < v["h"] / r["h"] < 1.34 or v["dir"] @ r["dir"] < 0.95:
                continue
            if len(a) + len(b) < 3:
                continue
            code, rect, geo = a[0]
            if not electrical_pair(dict(code=code, rect=rect), dict(code=b[0][0], rect=b[0][1])):
                continue
            if v["unit"] and v["unit"]["code"] != code:
                continue
            v.update(geo)
            v.update(
                verified_edge=True,
                paired_suffix=True,
                unit=dict(
                    code=code,
                    rect=rect,
                    n=len(a),
                    rank=4,
                    source="independent_pair_of_suffixes",
                    power=len(a) * 5,
                    clear=len(a),
                ),
            )
            break
