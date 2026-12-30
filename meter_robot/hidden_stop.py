"""Locate a physical stop without treating that position as a measurement.

This diagnostic is available when two geometry heads agree on the stop and
a printed unit, but the hand crosses the first or last numeral. It never
sets a value or a range. Downstream logic can request a closer inspection.
"""

import numpy as np
from . import mini_dial as md


def observation(d, wh):
    if not d or not md.verify_geometry(d):
        return
    if any(md.opposing_contacts(d[k]) for k in ("tags", "more")):
        return
    a, b = d["main"], d["second"]
    end = round(a["position"])
    if end not in (0, 1) or abs(a["position"] - end) > 0.021 or abs(b["position"] - end) > 0.021:
        return
    if any((side["position"] - end) * (1 - 2 * end) > 0.012 for side in (a, b)):
        return
    if abs(a["position"] - b["position"]) > 0.012:
        return
    if any(d[k]["connected"] < 0.9 or d[k]["contrast"] < 17 for k in ("ink", "other_ink")):
        return
    u = md.written_unit(d, wh)
    if not u or u["count"] < 2 or min(u["score"], u["direct"]) < 0.9:
        return
    if len(u["wide_scores"]) < 2 or min(u["wide_scores"]) < 0.74:
        return
    radius = d["ink"]["reach"]
    mark = "first" if end == 0 else "last"
    if any(
        np.linalg.norm(np.subtract(side["tip"], side[mark])) > max(2.0, 0.047 * radius)
        for side in (a, b)
    ):
        return
    labels = [
        t
        for t in d["tags"]
        if t["kind"] == "numeral"
        and abs(t["at"] - end) < 0.026
        and t["total"] > 0.21
        and t["votes"] >= 4
    ]
    if len(labels) != 1:
        return
    z = labels[0]
    ux, uy = np.asarray(z["axes"])
    w, h = np.linalg.norm((ux, uy), axis=1)
    if min(w, h) < 1.7 or max(w, h) > 0.27 * radius:
        return
    # Reject an ink blob next to the shaft. Check its footprint against
    # both line segments in sensor coordinates.
    for side in (a, b):
        tip = side["tip"]
        axis = md.dl.direction(np.subtract(side["start"], tip))
        diff = np.subtract(z["xy"], tip)
        if not -0.05 * radius < diff @ axis < 0.34 * radius:
            return
        along = md.dl.ortho(axis)
        margin = 0.5 * (abs(ux @ along) + abs(uy @ along))
        if abs(diff @ along) > margin + 0.55:
            return
    possible = md.marks(d, True)
    near = [
        m
        for m in possible
        if 0.052 < abs(m["at"] - end) < 0.42 and m["weight"] > 0.41 and m["independent"]
    ]
    if not near:
        return
    neighbour = min(near, key=lambda m: abs(m["at"] - end))
    words = [w for w in neighbour["words"] if md.supported(neighbour, w)]
    if len(words) != 1:
        return
    if not any(abs(m["at"] - end) > 0.57 and m["weight"] > 0.5 and m["independent"] for m in possible):
        return
    return dict(
        kind="pointer",
        status="unreadable",
        value=None,
        bbox=list(d["box"]),
        reason="covered_terminal_numeral",
        review_required=True,
        observed_unit=u["unit"],
        unit_bbox=u["rect"],
        measurements=[],
        alarm=None,
        pivot_xy_normalized=(np.asarray(a["origin"]) / wh).tolist(),
        tip_xy_normalized=(np.asarray(a["tip"]) / wh).tolist(),
        observed_end=mark,
        terminal_label_center=(np.asarray(z["xy"]) / wh).tolist(),
        neighbor_label=words[0],
        neighbor_tick=(neighbour["tick"] / wh).tolist(),
        observed_positions=[round(float(s["position"]), 5) for s in (a, b)],
        action="reacquire_closer_or_change_angle",
    )


def append_unresolved(p, staged):
    """Attach an unresolved window only if no independent read covered it."""
    if not staged or not staged.get("covered_stops") or p.get("scene_incomplete"):
        return p
    from .instrument_scene import prior_readings, location, same

    rows = prior_readings(p)
    unresolved = []
    for note in staged["covered_stops"]:
        if not any(same(location(t), note["bbox"]) for t in [*rows, *unresolved]):
            unresolved.append(note)
    if not unresolved:
        return p
    return dict(p, unresolved_windows=unresolved, reacquire_recommended=True)
