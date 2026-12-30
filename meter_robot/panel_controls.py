"""Cross-check measurements on a face with its printed legends and switches.

Runs after localization. Decisions need independent geometry and lexical evidence
on the original image, never just a particular text or reading.
"""

import numpy as np
import cv2
from .instrument_scene import location, valid_box
from .measurement_units import live_reading


def selector_arc(row, peers, wh):
    if row.get("kind") != "pointer" or not row.get("graduation_evidence"):
        return
    p = row.get("pivot_xy_normalized")
    if np.shape(p) != (2,):
        return
    marks = row["graduation_evidence"].get("anchors") or []
    if len(marks) < 3 or any(np.shape(m.get("numeral")) != (2,) for m in marks):
        return
    values = np.asarray([m.get("value", 0.0) for m in marks], float)
    # A scale with a linear or compressed zero must not be dismissed as a
    # switch. Require repeated decades *and* a switch confirmed from the LCD.
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        return
    decades = np.log10(values)
    repeated = int(np.sum(np.isclose(abs(np.diff(decades)), 1.0, atol=0.02))) >= 2
    # A selector can interrupt a decade series with a different function.
    # Permit separated decades only with a second, spatial match to the
    # actual chosen setting on the knob.
    pairs = np.count_nonzero(np.triu(np.isclose(abs(decades[:, None] - decades), 1.0, atol=0.02), 1))
    if not repeated and (pairs < 2 or len(marks) < 4):
        return
    for q in peers:
        if (
            q.get("kind") != "digital"
            or not live_reading(q)
            or not q.get("unit")
            or q.get("unit_conflict")
            or q.get("unit_evidence") != "visible_selector_and_decimal"
            or not valid_box(q.get("screen_bbox"))
        ):
            continue
        e = q.get("unit_checks") or {}
        if (
            np.shape(e.get("center")) != (2,)
            or np.shape(e.get("range_center")) != (2,)
            or e.get("ring_support", 0) < 5
            or e.get("angle_error_deg", 90) > 6
            or e.get("neighboring_labels", 0) < 1
        ):
            continue
        c = np.asarray(e["center"])
        radius = np.linalg.norm((e["range_center"] - c) * wh)
        pane = np.array(q["screen_bbox"])
        if not pane[0] < c[0] < pane[2] or c[1] < pane[3] or radius < 22:
            continue
        delta = np.linalg.norm((c - p) * wh) / radius
        positions = np.array([m["numeral"] for m in marks])
        offsets = np.linalg.norm((positions - c) * wh, axis=1) / radius
        if repeated and delta <= 0.115 and np.all((offsets > 0.70) & (offsets < 1.32)):
            return "selector_contacts_on_lcd_meter"
        if (
            delta > 0.24
            or pairs < 2
            or len(marks) < 4
            or e.get("ring_support", 0) < 7
            or e.get("neighboring_labels", 0) < 2
            or e.get("angle_error_deg", 90) > 3.0
            or e.get("inferred_decade", True)
            or np.shape(row.get("tip_xy_normalized")) != (2,)
            or not np.all((offsets > 0.88) & (offsets < 1.14))
        ):
            continue
        try:
            setting = float(e["range_number"])
        except (KeyError, TypeError, ValueError):
            continue
        center = np.asarray(e["range_center"])
        close = np.linalg.norm((positions - center) * wh, axis=1) < 0.055 * radius
        exact = np.flatnonzero(close & np.isclose(values, setting, rtol=1e-5))
        if len(exact) != 1 or marks[exact[0]].get("ocr_votes", 0) < 3:
            continue
        if np.linalg.norm((row["tip_xy_normalized"] - center) * wh) < 0.33 * radius:
            return "selector_setting_matches_scale_print"


def read_plain(reader, image, b):
    """Recognize with an open alphabet, retaining consensus across margins."""
    ocr = getattr(getattr(reader, "pointer", None), "ocr", None)
    if not callable(getattr(ocr, "recognize", None)):
        return
    bounds = b * np.tile(image.shape[1::-1], 2)
    w, h = bounds[2:] - bounds[:2]
    if min(w, h) < 11 or not 1.35 < w / h < 9.0:
        return
    readings = {}
    for i, (xpad, ypad) in enumerate(((0.06, 0.16), (0.15, 0.29), (0.10, 0.22), (0.0, 0.0))):
        if reader._over_budget():
            return
        l, t, r, u = np.rint(bounds + np.array([-w * xpad, -h * ypad, w * xpad, h * ypad])).astype(int)
        if min(l, t) < 0 or r > image.shape[1] or u > image.shape[0]:
            continue
        factor = 55 / (u - t)
        roi = cv2.resize(image[t:u, l:r], None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        for j, patch in enumerate((gray, roi[:, :, 2], 255 - gray)):
            if reader._over_budget():
                return
            hits = ocr.recognize(patch, detail=1, paragraph=False)
            if len(hits) != 1:
                continue
            _, text, conf = hits[0]
            text = text.strip().upper()
            if conf < 0.88 or not text.isascii() or not text.isalnum():
                continue
            readings.setdefault(text, []).append((i, j))
    votes = [
        x
        for x, y in readings.items()
        if len({i for i, j in y}) >= 2 and len({j for i, j in y}) >= 2 and len(y) >= 3
    ]
    if len(votes) == 1:
        return votes[0]


def dial_caption(image, row, peers, reader):
    text = row.get("text") or ""
    if (
        not text.isdigit()
        or len(text) < 3
        or row.get("object_detection") != "illuminated_quadrilateral"
    ):
        return
    b = np.array(location(row))
    mid = (b[:2] + b[2:]) * 0.5
    w, h = b[2:] - b[:2]
    for peer in peers:
        if (
            peer.get("kind") != "pointer"
            or not peer.get("unit")
            or not live_reading(peer)
            or not valid_box(peer.get("unit_bbox"))
            or not valid_box(location(peer))
            or not peer.get("graduation_evidence")
        ):
            continue
        face = np.array(location(peer))
        if not np.all((b[:2] > face[:2]) & (b[2:] < face[2:])):
            continue
        unit = np.array(peer["unit_bbox"])
        size = unit[2:] - unit[:2]
        if not (
            abs((unit[0] + unit[2]) * 0.5 - mid[0]) < 0.23 * w
            and 0.61 * size[1] < h < 1.8 * size[1]
            and 0 < b[1] - unit[3] < h
            and w < 0.52 * (face[2] - face[0])
        ):
            continue
        word = read_plain(reader, image, b)
        # Strings made solely of lookalikes (OOO, II, SS, etc.) are
        # insufficient to disprove an actual LED or hybrid dial.
        if (
            word
            and word.isalpha()
            and len(word) >= 4
            and len(set(word)) >= 3
            and any(x not in "OQDISBZGL" for x in word)
        ):
            return "printed_caption_on_pointer_face"


def selector_print(image, row, peers, reader):
    """Look for a short, dark range number printed on a coloured case.
    Verify adjacent legends around the same switch, not merely a short row.
    """
    text = row.get("text") or ""
    if (
        row.get("object_detection") != "illuminated_window"
        or not text.isdigit()
        or not 2 <= len(text) <= 4
        or row.get("display_corners") is not None
        or row.get("sequence_checks")
    ):
        return
    b = np.array(location(row))
    wh = np.array(image.shape[1::-1])
    x, y, r, u = np.rint(b * np.tile(wh, 2)).astype(int)
    w, h = r - x, u - y
    if min(w, h) < 11:
        return
    for peer in peers:
        if (
            peer.get("kind") != "digital"
            or not live_reading(peer)
            or not valid_box(peer.get("primary_row_bbox"))
            or not valid_box(peer.get("screen_bbox"))
        ):
            continue
        pane = np.array(peer["screen_bbox"])
        width = (pane[2] - pane[0]) * wh[0]
        if (
            not pane[0] < b[0] < b[2] < pane[2]
            or not 0.55 < (y - pane[3] * wh[1]) / width < 1.8
            or w > 0.2 * width
            or h > 0.26 * (pane[3] - pane[1]) * wh[1]
        ):
            continue
        tile = image[max(0, y - h) : u + h, max(0, x - w) : r + w]
        hsv = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
        base = float(np.median(hsv[:, :, 2]))
        if np.percentile(hsv[:, :, 1], 25) < 108 or np.percentile(hsv[:, :, 2], 92) > base + 38:
            continue
        light = cv2.cvtColor(image[y:u, x:r], cv2.COLOR_BGR2HSV)[:, :, 2]
        if np.percentile(light, 20) > base - 40 or np.percentile(light, 93) > base + 24:
            continue
        word = read_plain(reader, image, b)
        if not word or not word.isdigit() or len(word) <= len(text) or not word.endswith(text):
            continue
        # Actual selector positions have a dot above the range number and
        # other positions nearby on the same colour surface.
        strip = image[max(0, y - round(2.6 * h)) : y, max(0, x - 2 * w) : r + 2 * w]
        v = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)[:, :, 2]
        blobs, _ = cv2.findContours(
            np.uint8(v < 0.53 * base), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        stops = []
        for c in blobs:
            cx, cy, cw, ch = cv2.boundingRect(c)
            area = cv2.contourArea(c)
            if (
                0.25 * h < min(cw, ch) <= max(cw, ch) < 0.97 * h
                and 0.72 < cw / ch < 1.4
                and area >= 0.5 * cw * ch
                and 0 < cy
                and cy + ch < len(v)
            ):
                stops.append((cx + cw * 0.5 + max(0, x - 2 * w), cy + ch * 0.5))
        if (
            len(stops) >= 2
            and any(x < cx < r for cx, cy in stops)
            and np.ptp([cx for cx, cy in stops]) > 1.02 * w
        ):
            return "printed_range_below_selector"


def identify(image, row, peers, reader):
    if row.get("kind") == "pointer":
        return selector_arc(row, peers, np.array(image.shape[1::-1]))
    if reader is None or reader._over_budget():
        return
    if row.get("kind") == "digital":
        return (
            dial_caption(image, row, peers, reader)
            or selector_print(image, row, peers, reader)
            or printed_setting(reader, image, row, peers)
        )


def printed_setting(reader, image, row, peers):
    """A controller can read the backlit-looking, negative print on a
    rotary switch. Only a ring with several other stops is evidence.
    """
    if (
        reader is None
        or reader._over_budget()
        or row.get("kind") != "digital"
        or row.get("object_detection") not in ("independent_screen", "illuminated_window")
        or not (row.get("text") or "").isdigit()
        or len(row["text"]) < 2
    ):
        return
    wh = np.array(image.shape[1::-1])
    b = np.asarray(location(row))
    coord = 0.5 * (b[:2] + b[2:]) * wh
    width, height = (b[2:] - b[:2]) * wh
    if min(width, height) < 11:
        return
    for peer in peers:
        if (
            peer.get("kind") != "digital"
            or not live_reading(peer)
            or not valid_box(peer.get("screen_bbox"))
            or not valid_box(peer.get("primary_row_bbox"))
        ):
            continue
        pane = np.asarray(peer["screen_bbox"])
        if not (
            pane[0] < b[0] < b[2] < pane[2]
            and pane[3] < b[1]
            and b[2] - b[0] < 0.24 * (pane[2] - pane[0])
            and b[3] - b[1] < 0.32 * (pane[3] - pane[1])
        ):
            continue
        from . import field_review as fr

        path = reader.root / "models" / fr.SELECT
        if not path.is_file() or reader._over_budget():
            return
        found = fr.selector.locate(fr.landmarks.load(path, "cpu"), image, peer, reader._over_budget)
        if not found or reader._over_budget():
            continue
        radius, center = found["r"], found["mid"]
        if (
            radius < 47
            or not 0.22 < radius / found["ww"] < 0.48
            or not 0.32 < found["shift"] < 1.23
            or not 0.055 < height / radius < 0.26
            or found["center"] < 3.2
        ):
            continue
        marks = fr.selector.summarize_ring(found)
        if len(marks) < 9 or sum(m["support"] >= 5 and m["number_conf"] > 0.72 for m in marks) < 5:
            continue
        candidates = [
            m for m in marks if np.linalg.norm(m["xy"] - coord) < 0.094 * radius and m["support"] >= 5
        ]
        if len(candidates) != 1:
            continue
        mark = candidates[0]
        other = [
            m
            for m in marks
            if 7 < fr.selector.distance(m["angle"], mark["angle"]) < 31
            and m["support"] >= 5
            and abs(m["radial"] - mark["radial"]) < 0.20
            and m["heat"] > 0.54
        ]
        if len(other) < 2:
            continue
        v = mark["xy"] - center
        if not any(np.dot(v[::-1] * [1, -1], u["xy"] - center) > 0 for u in other):
            continue
        if not any(np.dot(v[::-1] * [1, -1], u["xy"] - center) < 0 for u in other):
            continue
        # Verify actual ink separately. Profiles with a strong polygon over
        # active segment electrodes or a decimal stay ambiguous.
        printed = read_plain(reader, image, b)
        if printed and printed.isdigit() and printed.endswith(row["text"]):
            return "range_on_verified_switch_ring"
