"""Separate measurements from printed controls and auxiliary counters.

This is a post-localization check. Preserve rejected regions and their OCR
as evidence; never use those to choose the identity of a requested channel.
"""

import numpy as np
from .instrument_scene import location, valid_box
from .measurement_units import live_reading


def _eligible(row):
    return (
        row.get("status") == "candidate"
        and not row.get("unit")
        and not any(
            row.get(k)
            for k in (
                "channels",
                "instruments",
                "unit_conflict",
                "alarm",
                "active_terminal",
                "active_range",
                "terminal_range",
                "state",
                "station_id",
                "ambiguous_target",
                "selected_instrument",
                "scale_selection_uncertain",
                "unit_evidence",
                "observed_unit",
                "display_state",
                "acceptance_passed",
            )
        )
        and row.get("selected_channel") is None
        and valid_box(location(row))
    )


def inconsistent_arc(row, wh):
    """Do the labels jump from outside to inside and back along a short arc?
    A single end numeral is occasionally offset to clear a mechanical stop.
    That is not enough evidence of a second row of labels.
    """
    scale = row.get("graduation_evidence") or {}
    numbers = scale.get("anchors") or ()
    if (
        not 3 <= len(numbers) <= 5
        or not 0 < scale.get("sweep_deg", 0) < 155
        or scale.get("confirming_views", 0) > 0
    ):
        return False
    hub = row.get("pivot_xy_normalized")
    if np.shape(hub) != (2,):
        return False
    rings = []
    for m in numbers:
        if np.shape(m.get("numeral")) != (2,) or np.shape(m.get("tick")) != (2,):
            return False
        direction = np.subtract(m["tick"], hub) * wh
        label = np.subtract(m["numeral"], m["tick"]) * wh
        length = np.linalg.norm(direction)
        projection = float(direction @ label) / max(1.0, length)
        if (
            length < 15
            or abs(projection) < max(1.5, 0.048 * length)
            or abs(projection) < 0.70 * np.linalg.norm(label)
        ):
            return False
        rings.append(int(projection > 0))
    return sum(a != b for a, b in zip(rings, rings[1:])) >= 2


def _near_lcd(b, peer):
    if (
        peer.get("kind") != "digital"
        or not peer.get("unit")
        or not valid_box(peer.get("primary_row_bbox"))
        or not valid_box(peer.get("screen_bbox"))
    ):
        return False
    pane = np.array(peer["screen_bbox"])
    ext = pane[2:] - pane[:2]
    if min(ext) <= 0:
        return False
    offset = ((b[:2] + b[2:]) * 0.5 - pane[:2]) / ext
    relation = (b[2:] - b[:2]) / ext
    return bool(np.max(relation) < 0.14 and -0.07 < offset[0] < 1.07 and 1.0 < offset[1] < 1.6)


def _near_dial(b, peer):
    if (
        peer.get("kind") != "pointer"
        or not peer.get("unit")
        or not valid_box(location(peer))
        or not peer.get("graduation_evidence")
    ):
        return False
    face = np.array(location(peer))
    center = (b[:2] + b[2:]) * 0.5
    size = face[2:] - face[:2]
    rel = (center - face[:2]) / size
    frac = (b[2:] - b[:2]) / size
    return (
        (1.0 < rel[1] < 1.55 or -0.55 < rel[1] < 0.0)
        and 0.19 < rel[0] < 0.81
        and 0.09 < frac[0] < 0.56
        and frac[1] < 0.31
    )


def _rating_stack(image, row, box, peers):
    """Identify a line of coloured print above two rows of light print.
    This only applies within a small area aligned below a much larger LCD.
    A separate luminous window must not be dropped solely for being small.
    """
    if row.get("object_detection") != "native_colour_row" or row.get("unit"):
        return False
    wh = np.asarray(image.shape[1::-1])
    x, y, u, v = np.rint(box * np.tile(wh, 2)).astype(int)
    h = v - y
    if h < 6 or u - x < 2.1 * h or v + 2 * h >= wh[1]:
        return False
    main = image[y:v, x:u].astype("f")
    if (
        not main.size
        or np.percentile(main.max(2), 98) > 192
        or np.mean(np.ptp(main, axis=2) > 45) < 0.20
    ):
        return False
    for offset in (1, 2):
        part = image[y + offset * h : v + offset * h, x:u].astype("f")
        neutral = np.ptp(part, axis=2) < 35
        paper = neutral & (part.mean(2) > 137)
        ink = part.mean(2) < 56
        if min(paper.mean(), ink.mean()) < 0.16 or (np.ptp(part, axis=2) > 55).mean() > 0.12:
            return False
        if np.mean(paper.any(0)) < 0.47:
            return False
    for q in peers:
        if not (
            q.get("unit")
            and q.get("kind") == "digital"
            and valid_box(q.get("screen_bbox"))
            and valid_box(q.get("primary_row_bbox"))
        ):
            continue
        pane = q["screen_bbox"]
        cx = (box[0] + box[2]) * 0.5
        if (
            pane[0] < cx < pane[2]
            and box[1] > pane[3] + (pane[3] - pane[1])
            and box[2] - box[0] < 0.21 * (pane[2] - pane[0])
            and h < 0.18 * wh[1] * (pane[3] - pane[1])
        ):
            return True
    return False


def _control_or_counter(image, row, peers):
    text = row.get("text") or ""
    box = np.asarray(location(row))
    wh = np.array(image.shape[1::-1])
    start = np.rint(box[:2] * wh).astype(int)
    stop = np.rint(box[2:] * wh).astype(int)
    if np.min(stop - start) < 4:
        return
    x, y = start
    u, v = stop
    if _rating_stack(image, row, box, peers):
        return "stacked_terminal_ratings"
    if _terminal_print(image, row, box, peers):
        return "printed_terminal_warning"
    if (
        row.get("object_detection") == "native_colour_row"
        and sum(c.isdigit() for c in text) < 3
        and any(_near_lcd(box, q) for q in peers)
    ):
        # Two different inks on the same baseline (e.g. coloured button
        # label and white caption), separated by a thin bright divider.
        inner = image[y:v, x:u].astype("f")
        gray = inner.mean(2)
        saturated = (np.ptp(inner, axis=2) > 38) & (gray > 69)
        flank = image[y:v, max(0, x - 2 * (v - y)) : u + 2 * (v - y)].astype("f")
        neutral = (np.ptp(flank, axis=2) < 35) & (flank.mean(2) > 135)
        divider = np.max(np.mean(neutral, axis=0))
        if np.mean(saturated) > 0.11 and divider > 0.72:
            return "control_label_below_screen"
    if (
        row.get("object_detection") == "independent_screen"
        and text.isdigit()
        and 3 <= len(text) <= 7
        and not (row.get("sequence_checks") or {}).get("light")
        and any(_near_dial(box, q) for q in peers)
    ):
        inner = image[y:v, x:u]
        gray = inner.mean(2)
        lo, hi = np.percentile(gray, [40, 93])
        pitch = (u - x) / (v - y) / len(text)
        # Positive contrast on dark mechanical wheels. Tiny decimal
        # screens, coloured/illuminated numbers or printed units stay.
        if (
            0.61 < pitch < 1.7
            and hi - lo > 35
            and np.percentile(np.ptp(inner, axis=2), 94) < 27
            and 0.075 < np.mean(gray > lo + 0.61 * (hi - lo)) < 0.49
        ):
            return "possible_mechanical_counter"
    return None


def _control_text(image, row, peers, reader):
    """A high-confidence crop can still be text on a pushbutton or trim."""
    rect = np.asarray(location(row))
    wh = np.array(image.shape[1::-1])
    box = rect * np.tile(wh, 2)
    w, h = box[2:] - box[:2]
    if min(w, h) < 7:
        return
    for peer in peers:
        if peer.get("kind") != "digital" or not (
            peer.get("unit")
            and valid_box(peer.get("primary_row_bbox"))
            and valid_box(peer.get("screen_bbox"))
        ):
            continue
        pane = np.asarray(peer["screen_bbox"])
        size = pane[2:] - pane[:2]
        if min(size) <= 0:
            continue
        center = (rect[2:] + rect[:2]) * 0.5
        if not (pane[0] < center[0] < pane[2] and rect[1] > pane[3]):
            continue
        letters = sum(ch.isdigit() for ch in row.get("text") or "")
        if (
            row.get("object_detection") == "illuminated_window"
            and letters >= 2
            and w / h / letters > 1.95
            and w / h > 5.0
            and row.get("display_corners") is None
            and not row.get("sequence_checks")
        ):
            return "implausible_character_spacing"
        if (
            reader is None
            or reader._over_budget()
            or row.get("object_detection") != "independent_screen"
            or max((rect[2:] - rect[:2]) / size) > 0.54
            or center[1] > pane[3] + 1.35 * size[1]
        ):
            continue
        from . import panel_lettering as pl, mode_legend as ml

        base = pl.pose(box)
        tags = [dict(xy=base["xy"], axes=base["axes"] * z) for z in (0.79, 0.96, 1.10)]
        m = ml.read(image, tags, reader.root / "models", reader._over_budget)
        if not m or reader._over_budget():
            return
        words = {
            e["word"]
            for e in m
            if e
            and e["score"] > 0.84
            and e["hits"] >= 6
            and e["word"] in ("HOLD", "AUTO", "REL", "MIN", "MAX", "RANGE", "POWER")
        }
        if len(words) != 1:
            return
        q = pl.inspect_many(image, tags, reader.root / "models", reader._over_budget, True)
        if (
            q
            and sum(bool(e and e["word"] in words and e["score"] > 0.72 and e["hits"] >= 6) for e in q)
            >= 2
        ):
            return "printed_button_text"


def separate(image, rows, reader=None):
    """Keep the evidence list apart from readings used for robot reporting."""
    if len(rows) < 2:
        return rows, []
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or min(image.shape[:2]) == 0
    ):
        return rows, []
    if len(rows) == 2 and all(_eligible(q) for q in rows):
        from . import dense_selector

        panel, knob = sorted(rows, key=lambda q: q.get("kind") != "digital")
        result = dense_selector.resistance_dial(reader, image, panel, knob)
        if result and result.get("unit"):
            return [result], [
                dict(
                    reason="selector_with_resistance_decades",
                    kind=knob["kind"],
                    bbox=location(knob),
                    read_path=knob.get("read_path"),
                )
            ]
    if not any(q.get("unit") and live_reading(q) for q in rows):
        return rows, []
    kept = []
    ancillary = []
    for i, r in enumerate(rows):
        reason = None
        if any(repeated_scale(s, r, image.shape[1::-1]) for s in kept):
            reason = "duplicate_physical_scale"
        if not reason and _eligible(r):
            if r.get("kind") == "pointer" and inconsistent_arc(r, image.shape[1::-1]):
                reason = "inconsistent_label_radii"
            peers = rows[:i] + rows[i + 1 :]
            if r.get("kind") == "digital":
                reason = _control_or_counter(image, r, peers) or _control_text(image, r, peers, reader)
            if not reason:
                from . import panel_controls

                reason = panel_controls.identify(image, r, peers, reader)
        if reason:
            item = dict(
                reason=reason, kind=r.get("kind"), bbox=location(r), read_path=r.get("read_path")
            )
            if r.get("text"):
                item["observed_text"] = r["text"]
            if reason == "inconsistent_label_radii":
                item["observed_labels"] = r.get("anchor_values", [])
            ancillary.append(item)
        else:
            kept.append(r)
    return kept, ancillary


def _terminal_print(image, row, rect, peers):
    """Legends next to a triangular caution symbol in a multimeter jack bank.

    Multiple short rows of matte, similarly coloured text are required,
    in addition to the symbol. A bright lone digit strip cannot qualify.
    """
    if (
        row.get("object_detection") != "illuminated_window"
        or row.get("sequence_checks")
        or row.get("display_corners") is not None
        or not row.get("text")
    ):
        return False
    if not any(
        q.get("kind") == "digital"
        and q.get("unit")
        and valid_box(q.get("primary_row_bbox"))
        and valid_box(q.get("screen_bbox"))
        and _under_glass(rect, q["screen_bbox"])
        for q in peers
    ):
        return False
    import cv2

    wh = np.asarray(image.shape[1::-1])
    x, y, u, v = np.rint(rect * np.tile(wh, 2)).astype(int)
    h = v - y
    if h < 7 or u - x < h or u - x > 6 * h:
        return False
    x0 = max(0, x - 3 * h)
    y0 = max(0, y - 6 * h)
    area = image[y0 : v + 6 * h, x0 : u + 3 * h].astype("f")
    b, g, r = area.transpose(2, 0, 1)
    amber = np.uint8((g > 105) & (r > 130) & (b < 0.65 * np.minimum(r, g)) & (np.abs(r - g) < 0.35 * r))
    near = False
    for c in cv2.findContours(amber, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        tx, ty, w, t = cv2.boundingRect(c)
        if not (
            1.0 * h < t < 3.6 * h
            and 0.91 * t < w < 1.58 * t
            and 0.32 < cv2.contourArea(c) / (w * t) < 0.67
        ):
            continue
        # The detector can cover just the digits in a longer caption.
        # The symbol must overlap that caption horizontally.
        if min(tx + x0 + w, u) - max(tx + x0, x) < 0.25 * min(w, u - x):
            continue
        if not (-0.12 * h <= ty + y0 - v <= 1.5 * h or -0.12 * h <= y - (ty + y0 + t) <= 1.98 * h):
            continue
        vertices = cv2.approxPolyDP(c, 0.062 * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(vertices) != 3:
            continue
        top = vertices[np.argmin(vertices[:, 1])]
        if (
            abs(top[0] - tx - 0.5 * w) < 0.22 * w
            and np.count_nonzero(vertices[:, 1] > ty + 0.8 * t) == 2
        ):
            near = True
            break
    if not near:
        return False
    # Use the colour of the suspect row as a template. A second line of
    # the same print should have similar glyph size with a baseline gap.
    chip = area[y - y0 : v - y0, x - x0 : u - x0]
    foreground = chip[(np.ptp(chip, axis=2) > 58) & (chip.max(2) > 129)]
    if len(foreground) < 0.16 * chip.shape[0] * chip.shape[1]:
        return False
    centre = np.median(foreground, axis=0)
    color = np.ptp(area, axis=2)
    similar = (np.max(abs(area - centre), axis=2) < 53) & (color > 52)
    density = similar[:, x - x0 : u - x0].mean(1)
    idx = np.flatnonzero(density > 0.115)
    lines = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    current = False
    other = False
    for line in lines:
        if not 0.46 * h <= len(line) <= 1.35 * h:
            continue
        distance = abs(np.mean(line) + y0 - (y + v) * 0.5) / h
        if distance < 0.35:
            current = True
        if 0.82 < distance < 2.8:
            other = True
    return current and other


def _under_glass(box, pane):
    w = pane[2] - pane[0]
    h = pane[3] - pane[1]
    center = (box[0] + box[2]) * 0.5
    return (
        box[1] > pane[3] + 1.2 * h
        and pane[0] - 0.12 * w < center < pane[2] + 0.12 * w
        and box[2] - box[0] < 0.23 * w
        and box[3] - box[1] < 0.18 * h
    )


def repeated_scale(p, q, wh):
    """Use the printed graduations as landmarks even when the detector
    proposes two non-overlapping pieces of glass around the same pivot.
    """
    if (
        p.get("unit") != q.get("unit")
        or p.get("kind") != "pointer"
        or q.get("kind") != "pointer"
        or not p.get("unit")
        or any(
            x.get("status") != "candidate"
            or not live_reading(x)
            or x.get("unit_conflict")
            or x.get("active_range")
            or x.get("scale_selection_uncertain")
            or x.get("active_terminal")
            or x.get("channels")
            or x.get("alarm")
            or x.get("station_id")
            or x.get("acceptance_passed")
            for x in (p, q)
        )
    ):
        return False

    def locations(v):
        base = v.get("pivot_xy_normalized")
        tip = v.get("tip_xy_normalized")
        anchors = (v.get("graduation_evidence") or {}).get("anchors", ())
        vals = {
            m["value"]: m["tick"]
            for m in anchors
            if isinstance(m.get("value"), (int, float)) and np.shape(m.get("tick")) == (2,)
        }
        if (
            np.shape(base) != (2,)
            or np.shape(tip) != (2,)
            or len(vals) < 3
            or len(vals) != len(anchors)
            or not np.isfinite([base, tip, *vals.values()]).all()
        ):
            return
        return np.multiply(base, wh), np.multiply(tip, wh), vals

    a = locations(p)
    b = locations(q)
    if a is None or b is None:
        return False
    radius = min(np.linalg.norm(a[0] - a[1]), np.linalg.norm(b[0] - b[1]))
    if (
        radius < 30
        or np.linalg.norm(a[0] - b[0]) > 0.057 * radius
        or np.linalg.norm(a[1] - b[1]) > 0.067 * radius
    ):
        return False
    shared = sorted(set(a[2]).intersection(b[2]))
    if len(shared) < 3 or len(shared) < 0.64 * max(len(a[2]), len(b[2])):
        return False
    displacements = np.subtract([a[2][k] for k in shared], [b[2][k] for k in shared]) * wh
    return bool(
        np.max(np.linalg.norm(displacements, axis=1)) < 0.075 * radius
        and np.ptp(shared) > 0
        and abs(p["value"] - q["value"]) < 0.012 * np.ptp(shared)
    )
