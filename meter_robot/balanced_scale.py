"""Require two printed, mirrored scale numbers and visible polarity marks."""

from collections import Counter
from . import arc_text
import numpy as np
from . import balance_landmarks as bl, panel_words as pw, panel_lettering as pl, face_units as fu
from . import dial_landmarks as dl, numeral_check as nc, field_review as fr
from .measurement_units import inspection_result, UNIT_QUANTITY
from .instrument_scene import valid_box


def applicable(p):
    if (
        p.get("kind") != "pointer"
        or p.get("status") not in ("unreadable", "candidate")
        or p.get("alarm") is not None
        or p.get("multiplier", 1) != 1
        or p.get("unit") not in ("A", "mA", "V", "µA", "mV", None)
        or p.get("observed_unit") not in ("A", "mA", "V", "µA", "mV", None)
        or p.get("selected_channel") is not None
        or p.get("selected_instrument") is not None
        or len(p.get("instruments") or []) > 1
        or any(
            p.get(k)
            for k in (
                "target_face",
                "station_id",
                "configured_range",
                "active_range",
                "units_inferred",
                "unit_multiplier",
                "active_terminal",
                "input_ports",
                "wiring_conflict",
                "lead_evidence",
                "ambiguous_scale",
                "requested_quantities",
                "requested_quantity",
                "polarity",
                "display_state",
                "unit_conflict",
                "configured_polarity",
                "channels",
                "selector_evidence",
                "reacquire_recommended",
                "calibration_required",
                "polarity_confirmed",
                "scale_selection_uncertain",
                "multirange_evidence",
                "acceptance_passed",
                "ambiguous_target",
                "optical_only",
                "review_required",
            )
        )
    ):
        return False
    if p.get("status") == "unreadable":
        return (
            p.get("value") is None
            and not p.get("measurements")
            and p.get("reason")
            in (
                "need at least three visible scale labels",
                "non-monotonic scale",
                "unverified_shaft_or_scale",
            )
            and len((p.get("localization") or {}).get("face_boxes") or []) == 1
        )
    dark = (p.get("graduation_evidence") or {}).get("shaft_ink") or {}
    rng = p.get("observed_scale_interval")
    return (
        p.get("read_path") in ("joint_shaft_scale", "measured_minor_graduations")
        and p.get("value") is not None
        and dark.get("dark", 1.0) < 0.39
        and dark.get("visible", 0) > 0.64
        and valid_box(p.get("bbox"))
        and np.shape(rng) == (2,)
        and np.isfinite(rng).all()
        and max(rng) > 0
        and min(rng) >= 0.0
    )


def symmetric_print(labels, g):
    xy = g["corrected"]
    a = xy[5:7]
    w = g["w"]
    if not 0.57 * w < np.linalg.norm(a[1] - a[0]) < 1.46 * w:
        return
    sides = [[], []]
    zeros = []
    for d in labels:
        votes = d["opinions"]
        counts = Counter(t for t, q in votes if q >= 0.77)
        if not counts:
            continue
        s, n = counts.most_common(1)[0]
        # The two strongest digit confusions near a circular bezel can
        # split one zero into its own crop. Require four independent crops
        # to match, 2/3 support and no confident recurring competitor.
        if n < 4 or 3 * n < 2 * len(votes):
            continue
        if n < 0.72 * len(votes) and (
            max([v for k, v in counts.items() if k != s] + [0]) > 1
            or min(v for k, v in votes if k == s) < 0.92
            or max([v for k, v in votes if k != s] + [0]) > 0.84
        ):
            continue
        v = float(s)
        pt = np.asarray(d["center"])
        if v == 0.0:
            if np.linalg.norm(pt - xy[4]) < 0.282 * w:
                zeros.append(pt)
            continue
        dist = np.linalg.norm(a - pt, axis=1) / w
        ix = int(dist.argmin())
        if v <= 0 and ix == 1:
            continue
        if dist[ix] > 0.115:
            continue
        sides[ix].append(dict(text=s, number=abs(v), center=pt, votes=n, agreement=len(votes)))
    if [len(d) for d in sides] != [1, 1]:
        return
    l, r = sides[0][0], sides[1][0]
    if l["number"] != r["number"]:
        return
    chord = (xy[3] - xy[2]) / w
    length = (r["center"] - l["center"]) @ chord
    if not 0.57 * w < length < 1.56 * w:
        return
    if abs(((r["center"] + l["center"]) * 0.5 - xy[4]) @ chord) > 0.112 * w:
        return
    if abs((r["center"] - l["center"]) @ [-chord[1], chord[0]]) > 0.193 * w:
        return
    if any(abs((q - xy[4]) @ chord) > 0.072 * w for q in zeros):
        return
    return dict(left=l, right=r, zero=zeros)


def unit_caption(a, rect, views, p, folder, expired):
    if p.get("unit") and valid_box(p.get("unit_bbox")):
        return p["unit"], p["unit_bbox"], p.get("unit_evidence"), p.get("unit_checks")
    z = pw.visual_caption(a, rect, folder, expired)
    guesses = []
    if z:
        guesses.append((z[0], z[1], "full_word_on_dial", z[2]))
    tags = list(fu.proposals(views))
    if tags and not expired():
        for tag, a1, b, c in zip(
            tags,
            pl.inspect_many(a, tags, folder, expired),
            pl.inspect_many(a, tags, folder, expired, True),
            fu.words(a, tags, folder, expired),
        ):
            if not a1 or not b or not c or a1["word"] != b["word"] or c.get("unit") != b["word"]:
                continue
            if min(q["hits"] for q in (a1, b, c)) < 6 or min(q["score"] for q in (a1, b, c)) < 0.888:
                continue
            u = b["word"]
            if len(u) == 1 and p.get("observed_unit") != u:
                continue
            box = fu.bbox(a.shape[1::-1], tag)
            if not valid_box(box):
                continue
            guesses.append((u, box, "three_print_checks", dict(small=a1, extended=b, face=c)))
    if len({v[0] for v in guesses}) != 1:
        return
    if guesses[0][0] not in ("A", "mA", "V", "mV", "µA", "µV"):
        return
    if (p.get("unit") or p.get("observed_unit")) not in (None, guesses[0][0]):
        return
    return guesses[0]


def read_one(a, folder, p, rect, expired):
    for box in bl.patches(a, rect, True):
        if expired():
            return
        pairs = bl.inputs(a, box)
        g = bl.physical_solution(a, bl.solution(bl.find(bl.model(folder / bl.WEIGHT), pairs)))
        if not g or expired():
            continue
        wh = np.asarray(a.shape[1::-1])
        xy = g["corrected"]
        if np.any(xy[:7] <= 0) or np.any(xy[:7] >= wh):
            continue
        # Do not attach a larger crop to a different, nearby face.
        if (xy[0] / wh < rect[:2]).any() or (xy[0] / wh > rect[2:]).any():
            continue
        if p.get("status") == "candidate":
            pivot = p.get("pivot_xy_normalized")
            if np.shape(pivot) != (2,) or np.linalg.norm(xy[0] - np.asarray(pivot) * wh) > 0.25 * g["r"]:
                continue
        views = dl.predict(dl.load(folder / fr.DIAL), "cpu", a, box, expired=expired)
        labels = nc.inspect_numbers(dl.load(folder / fr.NUMBER), a, views, expired=expired)
        print_pair = symmetric_print(labels, g)
        if expired():
            return
        observed = arc_text.observe(a, g, folder)
        paired = arc_text.symmetric(g, labels, observed)
        if print_pair and paired and print_pair["left"]["number"] != paired["left"]["number"]:
            continue
        print_pair = print_pair or paired
        if not print_pair or expired():
            continue
        largest = print_pair["left"]["number"]
        val = round(float(g["travel"] * largest), 6)
        unit = unit_caption(a, box, views, p, folder, expired)
        local = arc_text.caption(g, observed, a.shape)
        if local:
            if unit and unit[0] != local[0]:
                continue
            for key in ("unit", "observed_unit"):
                if p.get(key) not in (None, local[0]):
                    return
            if not unit:
                unit = local
        if p.get("status") == "candidate":
            if not unit:
                continue
            if max(p["observed_scale_interval"]) > largest:
                continue
            if p.get("unit") and abs(p["value"] - val) < 0.055 * largest:
                continue
        if expired():
            return
        return dict(g=g, pair=print_pair, unit=unit, largest=largest, reading=val, box=box)


def present(a, p, fit):
    g = fit["g"]
    end = fit["largest"]
    wh = np.asarray(a.shape[1::-1])
    coords = g["corrected"]

    def show(vec):
        return (np.asarray(vec) / wh).round(7).tolist()

    def stamp(item):
        return dict(item, center=show(item["center"]))

    pair = fit["pair"]
    unit, box, method, proof = fit["unit"] or (None, None, None, None)
    quantity = UNIT_QUANTITY.get(unit)
    ev = dict(
        landmarks={bl.POINTS[j]: show(pt) for j, pt in enumerate(coords[:7])},
        signs=dict(g["marks"], xy=show(g["marks"]["xy"])),
        width_pixels=round(g["w"], 2),
        angles=np.round(g["angular"], 6).tolist(),
        shaft={k: v for k, v in g["visible"].items() if k not in ("origin", "tip")},
        anchors=[stamp(pair["left"]), stamp(pair["right"])],
        printed_zero=[show(q) for q in pair["zero"]],
        median_travel=round(float(g["f"]), 6),
        shaft_travel=round(g["travel"], 6),
        views=g["stable"],
        mad=round(g["scatter"], 6),
        previous_path=p.get("read_path") or p.get("reason"),
    )
    # Even unambiguous +/- markings describe an indication at the dial.
    # They are not evidence of lead polarity or circuit configuration.
    out = dict(
        kind="pointer",
        status="candidate",
        bbox=fit["box"],
        value=fit["reading"],
        unit=unit,
        read_path="signed_arc_intersection",
        pivot_xy_normalized=show(coords[0]),
        tip_xy_normalized=show(coords[1]),
        classification=p.get("classification"),
        unit_bbox=box,
        unit_evidence=method,
        unit_checks=proof,
        observed_scale_interval=[-end, end],
        multiplier=1,
        reading_semantics="signed_pointer_deflection",
        printed_value=fit["reading"],
        polarity="visible_minus_left_plus_right",
        polarity_verified=False,
        quantity=quantity,
        instrument_type=fr.INSTRUMENTS.get(quantity, "pointer_unspecified"),
        graduation_evidence=ev,
        reading_basis="with_unit" if unit else "numeric_only",
        optical_only=True,
        review_required=True,
        measurements=[],
        alarm=None,
        estimate_only=True,
        acceptance_passed=False,
        confidence=None,
        experimental=True,
        confidence_calibrated=False,
    )
    return inspection_result(out)


def review(a, p, folder, expired):
    if not applicable(p) or expired():
        return p
    if not all((folder / v).is_file() for v in (fr.NUMBER, fr.DIAL, bl.WEIGHT)):
        return p
    rect = (p.get("localization") or {}).get("face_boxes") or []
    region = p["bbox"] if valid_box(p.get("bbox")) else (rect[0] if len(rect) == 1 else None)
    if not valid_box(region):
        return p
    fit = read_one(a, folder, p, region, expired)
    if not fit or expired():
        return p
    return present(a, p, fit)
