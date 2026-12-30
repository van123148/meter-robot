"""Confirm a round instrument when the detector also returned a clipped object.

The second proposal can be an actual instrument. Unreadable numerals alone
are never grounds to remove it. Both geometry models must find no evidence
of a scale or a shaft there before we can keep a single numeric candidate.
"""

import numpy as np

from . import dial_landmarks as dl
from . import oblique_pressure as op
from . import mini_dial
from .dial_target import assigned_box


def candidates(p):
    from .instrument_scene import same, valid_box

    if not op.eligible(p) or p.get("value") is not None or p.get("status") != "unreadable":
        return
    if p.get("reason") != "unverified_shaft_or_scale" or assigned_box(p) is not None:
        return
    if any(
        p.get(k)
        for k in (
            "unit",
            "observed_unit",
            "channels",
            "station_id",
            "calibration_required",
            "unresolved_dials",
            "unit_bbox",
            "active_range",
            "value_bounds",
            "review_required",
        )
    ):
        return
    target = p.get("target_face") or {}
    if any(
        target.get(k)
        for k in ("source", "unit", "visible_multiplier", "visible_rpm", "instrument_type")
    ):
        return
    requested = target.get("bbox")
    family = p.get("classification") or {}
    if family.get("family") != "pointer" or family.get("score", 0) < 0.80:
        return
    if not same(requested, family.get("bbox")):
        return
    boxes = (p.get("localization") or {}).get("face_boxes") or ()
    if not 2 <= len(boxes) <= 4 or not all(valid_box(b) for b in boxes):
        return
    if sum(same(b, requested) for b in boxes) != 1:
        return
    if min(requested) < 0.01 or max(requested) > 0.99:
        return
    others = [b for b in boxes if not same(b, requested)]
    for b in others:
        if min(b) > 0.004 and max(b) < 0.996:
            return
        intersection = np.prod(
            np.maximum(0.0, np.minimum(b[2:], requested[2:]) - np.maximum(b[:2], requested[:2]))
        )
        if intersection > 0.05 * min(np.prod(np.subtract(x[2:], x[:2])) for x in (requested, b)):
            return
    return requested, others


def empty_border(views):
    """Veto a rival if even a partial physical gauge is discernible."""
    if not views or len(views) < 3:
        return False
    g = dl.geometry(views)
    if any(s > 0.205 for group in g.values() for _, s, _ in group):
        return False
    if any(g[k] for k in ("start", "end", "inner")):
        return False
    arc, mask = dl.field(views)
    if np.mean(mask > 0.25) > 0.004 or np.mean(arc > 0.25) > 0.028 or np.mean(arc > 0.53) > 0.012:
        return False
    return op.fitted_ellipse(views) is None


def consistent(first, second):
    if not op.compatible(first, second):
        return False
    if (
        first.get("projected")
        or second.get("projected")
        or first.get("centre_zero")
        or second.get("centre_zero")
    ):
        return False
    span = min(first["span"], second["span"])
    reach = min(first["ink"]["reach"], second["ink"]["reach"])
    if span <= 0 or abs(first["value"] - second["value"]) > 0.013 * span:
        return False
    if any(np.linalg.norm(first[k] - second[k]) > 0.05 * reach for k in ("origin", "tip")):
        return False
    shared = []
    for a in first["anchors"]:
        if any(
            abs(a["value"] - b["value"]) < 1.0e-6 * span and abs(a["at"] - b["at"]) < 0.019
            for b in second["anchors"]
        ):
            shared.append(a)
    if len(shared) < 5 or np.ptp([m["value"] for m in shared]) < 0.78 * span:
        return False
    # Use visible anchors on both sides, with the same printed range. Never
    # infer a unit or extrapolate an unmarked end from the neighbouring dial.
    if not np.allclose([m["value"] for m in first["near"]], [m["value"] for m in second["near"]]):
        return False
    for q in (first, second):
        a, b = q["near"]
        if not min(a["value"], b["value"]) <= q["value"] <= max(a["value"], b["value"]):
            return False
        d = q["diagnostics"]
        if (
            d["shaft"] < 0.84
            or d["cross_support"] < 0.37
            or d["ring_score"] < 0.83
            or d["sweep"] < 185
            or d["tip_votes"] < 4
            or d["runner"] > 0.47
            or d["contrast"] < 18
            or q["direct"] < 4
            or q["ink"]["connected"] < 0.86
            or q["facing"] < 0.90
        ):
            return False
    return True


def review(reader, image, p, net):
    from .instrument_scene import marker

    regions = candidates(p)
    stop = reader._over_budget
    if not regions or stop() or reader.optical_dial is None:
        return p
    target, others = regions
    path = reader.root / "models" / mini_dial.COMPARE
    if not path.is_file():
        return p
    reads = []
    wh = np.asarray(image.shape[1::-1])
    if min(np.subtract(target[2:], target[:2]) * wh) < 80:
        return p
    for model in (net, dl.load(path, reader.device)):
        for other in others:
            if stop():
                return p
            views = dl.predict(model, reader.device, image, other, expired=stop)
            if stop() or not empty_border(views):
                return p
        v = dl.measure_views(model, reader.device, image, target, reader.optical_dial.numeral, stop)
        if not v or stop():
            return p
        fit = op.fitted_ellipse(v)
        if not fit or fit["fit"] > 0.081:
            return p
        opt = op.option(image, v, target, reader)
        if opt is None or stop():
            return p
        if any(not marker(target, opt[k] / wh, 0.015) for k in ("origin", "tip", "start_of_visible")):
            return p
        if np.linalg.norm(opt["origin"] - fit["center"]) > 0.18 * opt["ink"]["reach"]:
            return p
        reads.append(opt)
    if not consistent(*reads) or stop():
        return p
    first, second = reads
    first.update(corroboration=1, second_geometry_head=True)
    out = op.as_result(image, p, first, None, "two_independent_round_face_fits")
    if out is p or stop():
        return p
    return dict(
        out,
        focus_reason="sole_verified_round_face",
        target_evidence=dict(
            accepted_box=target,
            unconfirmed_border_boxes=others,
            second_value=round(float(second["value"]), 6),
            confirmed_pivot=True,
            confirmed_scale=True,
        ),
    )
