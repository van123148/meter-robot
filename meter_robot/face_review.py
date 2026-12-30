"""Keep optical scale, unit and needle on one physical face."""

import numpy as np
from . import isolated_arc as isolated, curved_words as words, panel_roles
from . import panel_bezels as rims, balance_landmarks as bl
from .field_review import publish_unit
from .instrument_scene import valid_box


def misplaced(p, layout):
    """Reject an unconfirmed local bracket assembled from distinct instruments."""
    if p.get("read_path") != "local_angular_bracket" or not p.get("anchor_text"):
        return
    if p.get("status") != "candidate" or p.get("alarm") is not None:
        return
    piv = p.get("pivot_xy_normalized")
    tip = p.get("tip_xy_normalized")
    marks = p.get("bracket_numerals_xy")
    if np.shape(marks) != (2, 2) or np.shape([piv, tip]) != (2, 2):
        return
    cls = p.get("classification") or {}
    if cls.get("frame_family") in ("unknown", "digital", "other") and valid_box(cls.get("bbox")):
        if all(not isolated.within(cls["bbox"], 0.1, pt) for pt in [*marks, tip, piv]):
            return "shaft_and_numbers_outside_pointer_proposal"
    rects = []
    for k in ("face", "cab"):
        for item in (layout or {}).get(k, ()):
            if item["score"] < 0.62 or not valid_box(item.get("bbox")):
                continue
            b = item["bbox"]
            if (b[2] - b[0]) * (b[3] - b[1]) < 0.65:
                rects.append(b)
    if not rects:
        return
    owners = [b for b in rects if isolated.within(b, 0.0, piv) and isolated.within(b, 0.12, tip)]
    if not owners:
        return
    if any(
        not any(isolated.within(b, 0.11, mark) for b in owners)
        and any(isolated.within(b, 0.0, mark) for b in rects)
        for mark in marks
    ):
        return "different_numeral_and_needle_faces"
    coords = p.get("bracket_unit_xy")
    if valid_box(p.get("unit_bbox")):
        coords = [np.mean(np.asarray(p["unit_bbox"]).reshape(2, 2), 0)]
    if p.get("unit") and coords and not any(isolated.within(b, 0.08, c) for b in owners for c in coords):
        return "different_unit_and_needle_faces"
    gap = abs(float(p.get("anchor_values", [0, 0])[0]) - float(p.get("anchor_values", [0, 0])[1]))
    if gap == 0:
        return
    if (
        p.get("bracket_radius")
        and min(p["bracket_radius"]) < 0.48
        and any(
            not any(isolated.within(b, 0.0, piv) for b in owners if rims.intersection(b, r) > 0.25)
            for r in rects
        )
        and (p.get("needle_body_evidence") or {}).get("axis_reliable") is False
    ):
        return "uncertain_axis_between_faces"


def withhold(p, reason):
    out = dict(
        kind="pointer",
        status="unreadable",
        value=None,
        unit=None,
        reason=reason,
        read_path="inconsistent_face_evidence",
        classification=p.get("classification"),
        bbox=p.get("bbox"),
        optical_only=True,
        review_required=True,
        measurements=[],
        alarm=None,
        confidence=None,
        experimental=True,
        acceptance_passed=False,
        confidence_calibrated=False,
        rejected_bracket={
            j: p.get(j)
            for j in (
                "anchor_text",
                "bracket_numerals_xy",
                "bracket_unit_xy",
                "pivot_xy_normalized",
                "tip_xy_normalized",
                "geometry_method",
            )
        },
    )
    if "instruments" in p:
        out.update(instrument_count=0, instruments=[])
    return out


def title(image, p, folder, expired):
    if (
        p.get("kind") != "pointer"
        or p.get("status") != "candidate"
        or not valid_box(p.get("bbox"))
        or p.get("value") is None
        or p.get("unit") in isolated.ELECTRIC
        or not panel_roles.valid_input(p)
        or p.get("observed_unit")
        or p.get("multiplier", 1) != 1
        or any(
            p.get(k)
            for k in (
                "station_id",
                "unit_multiplier",
                "selector_evidence",
                "target_face",
                "active_range",
                "configured_range",
                "value_bounds",
                "scale_selection_uncertain",
                "ambiguous_scale",
                "measured_range",
            )
        )
        or p.get("read_path") not in ("joint_shaft_scale", "measured_minor_graduations")
        or not (folder / words.WEIGHT).is_file()
    ):
        return p
    ev = p.get("graduation_evidence") or {}
    if ev.get("sweep_deg", 999) > 147 or ev.get("agreement", 0) < 2:
        return p
    if p.get("unit"):
        # A pressure guess is replaceable only if it is a weak crop on
        # the spindle, and cannot possibly be the entire visible legend.
        if (
            p.get("unit_evidence") != "printed_face_and_unit_crops"
            or not valid_box(p.get("unit_bbox"))
            or (p.get("unit_checks") or {}).get("detector", 1.0) > 0.32
            or (p.get("unit_checks") or {}).get("spelling", 1.0) > 0.86
            or not isolated.within(p["unit_bbox"], 0.18, p.get("pivot_xy_normalized"))
        ):
            return p
    word = None
    arc = words.arc(image, p)
    if arc:
        pt, theta, width, c = arc
        word = words.confirm(image, pt, theta, width, folder, expired, c, True)
    if word is None and not p.get("unit") and not expired() and (folder / isolated.WEIGHT).is_file():
        g = isolated.solved(image, p["bbox"], bl.model(folder / isolated.WEIGHT))
        if g and g["conf"][7] > 0.37 and g["qual"][1] > 0.65:
            word = isolated.visible_word(image, g, folder, expired)
    if not word or expired():
        return p
    unit, box, method, checks = word
    if not isolated.within(p["bbox"], 0.015, np.mean(np.asarray(box).reshape(2, 2), 0)):
        return p
    if p.get("unit"):
        if not arc or not checks.get("curve_per_pixel") or checks["reads"] < 16:
            return p
        checks = dict(
            checks, prior=p["unit"], prior_box=p["unit_bbox"], previous_source=p["unit_evidence"]
        )
        base = {
            k: v
            for k, v in p.items()
            if k
            not in (
                "unit",
                "quantity",
                "unit_bbox",
                "unit_source",
                "unit_evidence",
                "unit_checks",
                "instrument_type_source",
                "measurements",
                "instruments",
                "instrument_count",
            )
        }
        changed = publish_unit(base, unit, method, box, checks)
        return dict(
            changed,
            review_required=True,
            optical_only=True,
            measurements=[],
            alarm=None,
            acceptance_passed=False,
        )
    return publish_unit(p, unit, method, box, checks)


def review(image, p, layout, folder, expired):
    if p.get("kind") != "pointer" and not p.get("instruments"):
        return p
    if expired() or p.get("alarm") is not None:
        return p
    if p.get("kind") == "pointer":
        updated = isolated.review(image, p, layout, folder, expired)
        if updated is not p:
            return updated
        if expired():
            return p
        if panel_roles.valid_input(p) and len(p.get("instruments") or []) <= 1:
            reason = misplaced(p, layout)
            if reason:
                return withhold(p, reason)
    if not panel_roles.valid_input(p):
        return p
    if p.get("instruments"):
        items = p["instruments"]
        if len(items) > 6 or any(
            z.get("kind") != "pointer" or not panel_roles.valid_input(z) for z in items
        ):
            return p
        updated = [title(image, z, folder, expired) for z in items]
        if all(u is v for u, v in zip(updated, items)) or expired():
            return p
        return panel_roles.result_pack(p, updated, [])
    return title(image, p, folder, expired)


def signed_name(image, p, folder, expired):
    if (
        expired()
        or p.get("read_path") != "signed_arc_intersection"
        or p.get("unit")
        or not valid_box(p.get("bbox"))
    ):
        return p
    if not (folder / isolated.WEIGHT).is_file():
        return p
    g = isolated.solved(image, p["bbox"], bl.model(folder / isolated.WEIGHT))
    if not g:
        return p
    shaft = np.array([p["pivot_xy_normalized"], p["tip_xy_normalized"]]) * image.shape[1::-1]
    if np.max(np.linalg.norm(shaft - g["xy"][:2], axis=-1)) > 0.25 * g["w"]:
        return p
    word = isolated.visible_word(image, g, folder, expired)
    if (
        not word
        or expired()
        or not isolated.within(p["bbox"], 0.01, np.mean(np.asarray(word[1]).reshape(2, 2), 0))
    ):
        return p
    unit, box, method, checks = word
    return publish_unit(p, unit, method, box, checks)
