"""Last optical checks for a free-standing meter in an unconstrained scene.

Use only the displayed frame and the reader's current output. No station,
camera identifier, previous sample, reference scale or expected value is used.
"""

import re
import time
import cv2
import numpy as np

from .instrument_scene import valid_box, same
from .measurement_units import live_reading
from .observation_deadline import remaining
from .optical_inference import load, inference_device


def protected(p):
    return (
        p.get("status") not in ("unreadable", "multi_display", "candidate")
        or p.get("alarm") is not None
        or any(p.get(k) is not None for k in (
            "selected_instrument", "selected_channel", "active_range", "active_terminal",
            "configured_range", "terminal_range", "frozen_value", "confirmed_value",
            "requested_channel", "requested_instrument",
        ))
        or any(p.get(k) for k in (
            "display_state", "station_id", "target_roi", "configured_quantity",
            "requested_quantity", "requested_quantities", "ambiguous_target",
            "wiring_conflict", "unit_conflict", "lead_evidence", "range_override",
            "multirange_evidence", "selector_evidence", "input_ports", "confirmed",
            "accepted", "acceptance_passed", "scale_selection_uncertain",
            "scene_incomplete", "unresolved_windows", "reacquire_recommended",
            "displays", "readings", "alarm_status", "threshold_check", "decision",
            "selected_by_user", "target_face", "target_quantity", "confirmed_text",
        ))
    )


def withdraw(p, reason, proof, state=None):
    # Do not copy a stale main reading, child readings or a confirmation
    # into the public result when a shared display is in a non-live state.
    out = dict(
        kind=p["kind"], status="unreadable", value=None, text=None, unit=None,
        quantity=None, bbox=p.get("bbox"), reason=reason, read_path="scene_evidence_check",
        rejection_evidence=proof, review_required=True, optical_only=True,
        estimate_only=True, alarm=None, measurements=[], acceptance_passed=False,
        reacquire_recommended=True,
    )
    if state:
        out["display_state"] = state
    return out


def single_projection(p):
    """Only unwrap a public single-item list duplicating the top-level result."""
    items = p.get("instruments")
    if (not isinstance(items, list) or len(items) != 1 or p.get("instrument_count") != 1
            or not isinstance(items[0], dict) or protected(items[0]) or p.get("channels")
            or items[0].get("instruments") or items[0].get("channels") or not live_reading(p)
            or not valid_box(p.get("bbox")) or not valid_box(items[0].get("bbox"))
            or not np.allclose(items[0]["bbox"], p["bbox"], atol=1e-6)
            or any(items[0].get(k) != p.get(k) for k in ("status", "kind", "text", "value", "unit", "read_path"))):
        return p
    return {k: v for k, v in p.items() if k not in ("instruments", "instrument_count")}


def in_glass(rect, screen):
    return (valid_box(rect) and valid_box(screen)
            and screen[0] <= rect[0] < rect[2] <= screen[2]
            and screen[1] <= rect[1] < rect[3] <= screen[3])


def selector(image, p, folder, expired, *, check_legend=False):
    """Test for a thick knob with opposed grips and a ring of range legends."""
    if (
        p.get("channels") or p.get("instruments") or p.get("instrument_count", 1) != 1
        or p.get("multiplier", 1) != 1
        or not valid_box(p.get("bbox")) or not live_reading(p)
        or not (folder / "selector.torchscript").is_file()
    ):
        return p
    if check_legend:
        if (p.get("read_path") != "tft_glyph_row" or p.get("unit")
                or p.get("displays_found") != 1 or p.get("unit_evidence")
                or not re.fullmatch(r"\d{1,4}", p.get("text") or "")
                or not in_glass(p.get("bbox"), p.get("screen_bbox"))):
            return p
    elif (p.get("read_path") != "local_angular_bracket"
          or p.get("geometry_method") not in ("estimated_pose", "visible_needle_and_hub")):
        return p
    # A V or A printed on a range ring is not scale evidence. Preserve a dial
    # with a supported needle axis or a unit independently tied to the dial.
    needle = p.get("needle_body_evidence") or {}
    if (needle.get("axis_reliable") or needle.get("direction_reliable")
            or (p.get("unit") and (
                p.get("unit_evidence") != "printed_face_and_unit_crops"
                or (p.get("unit_checks") or {}).get("matches_dial_head") is not False
                or needle.get("axis_reliable") is not False))):
        return p
    from . import selector_readout as sr

    wh = np.asarray(image.shape[1::-1])
    lo, hi = np.array(p["bbox"]).reshape(2, 2) * wh
    size = hi - lo
    if check_legend:
        # A small outlined caption can look like an electronic display. Test
        # its location against a selector detected on the whole instrument.
        mid, span = wh / 2, float(min(wh))
        bounds = np.array(p["screen_bbox"]).reshape(2, 2) * wh
        if span < 180 or max(bounds[1] - bounds[0]) > .18 * span:
            return p
    else:
        if min(size) < 68 or max(size) > 1.8 * min(size):
            return p
        mid = (lo + hi) / 2
        span = float(np.mean(size))
    views = [(1.25, 0, False), (1.68, -6, True), (1.48, 5, True),
             (1.1, 0, True), (2.1, 1, False)]
    if check_legend:
        views.extend([(.90, 0, True), (.85, 15, True), (.90, -15, True)])
    chips = [
        sr.tile(image, mid, np.array([0., 1.]), span, 0., 0., scale, angle, eq)
        for scale, angle, eq in views
    ]
    if expired():
        return p
    with inference_device(False):
        local = sr.evaluate(load(folder / "selector.torchscript"), chips)
    obs = [dict(t, view=i) for i, vv in enumerate(local) for t in vv]

    def points(kind):
        radius = (.04 if check_legend else .055) * span
        return [v for v in sr.groups(obs, kind, radius, .34) if v["support"] >= 3]

    hubs = points("hub")
    if len(hubs) != 1 or hubs[0]["weight"] < 2.4 or sr.norm(hubs[0]["xy"] - mid) > .27 * span:
        return p
    hub = hubs[0]["xy"]
    ends = [v["xy"] - hub for v in points("head") if v["weight"] > 1.65]
    if len(ends) < 2:
        return p
    a, b = ends[:2]
    r = sr.norm(a - b) / 2
    if not .12 * span <= r <= .6 * span or sr.norm(a + b) > .48 * r:
        return p
    legends = [
        v for v in points("range")
        if v["weight"] >= 1.85 and 1.01 * r < sr.norm(v["xy"] - hub) < 2.4 * r
        and v["number_text"] != "other" and v["number_conf"] >= .48
    ]
    sides = {int((sr.angle(v["xy"] - hub) % 360) / 90) for v in legends}
    words = {v["number_text"] for v in legends}
    if len(sides) < 3 or len(legends) < 6 or len(words) < 3:
        return p
    if check_legend:
        radii = np.array([sr.norm(v["xy"] - hub) for v in legends])
        ring = float(np.median(radii))
        position = (hi + lo) / 2
        delta = abs(sr.norm(position - hub) - ring)
        neighbors = [v for v in points("range") if v["support"] >= 4
                     and np.all(v["xy"] >= bounds[0]) and np.all(v["xy"] <= bounds[1])]
        if (len(sides) != 4 or len(legends) < 9 or delta > .1 * ring
                or np.sum(np.abs(radii - ring) < .14 * ring) < 8
                or max(size) > .4 * ring or not neighbors):
            return p
        return withdraw(p, "range_label_not_display", dict(
            hub=(hub / wh).tolist(), positions=len(legends), sectors=len(sides),
            range_location=(neighbors[0]["xy"] / wh).tolist(),
            relative_radial_error=round(delta / ring, 4), label_views=neighbors[0]["support"],
        ))
    if "OFF" not in words and len({v["symbol_text"] for v in legends} - {"other"}) < 2:
        return p
    if p.get("unit") and not any(
        v["number_text"] == "OFF" and v["number_conf"] > .75 and v["support"] >= 4 for v in legends
    ):
        return p
    return withdraw(p, "rotary_selector_not_pointer", dict(
        hub=(hub / wh).tolist(), handle_ends=[((hub + t) / wh).tolist() for t in (a, b)],
        positions=len(legends), sectors=len(sides), range_words=sorted(words),
    ))


def printed_controls(image, p, folder, expired):
    """Check whether a weak, short LED box actually spans a bank of controls."""
    if (p.get("read_path") != "led_row_color_ctc" or not live_reading(p)
            or p.get("unit") or p.get("digit_evidence") or p.get("channels") or p.get("instruments")
            or not valid_box(p.get("bbox")) or p.get("displays_found") != 1
            or not re.fullmatch(r"\d{1,2}", p.get("text") or "")
            or not 0 < (p.get("weakest_glyph_support") or 0) < .82
            or not (folder / "selector.torchscript").is_file()):
        return
    from . import selector_readout as sr

    wh = np.asarray(image.shape[1::-1])
    lo, hi = np.array(p["bbox"]).reshape(2, 2) * wh
    if np.prod(hi - lo) < .32 * np.prod(wh) or min(hi - lo) < 110:
        return
    x, y = np.rint(lo).astype(int)
    r, b = np.rint(hi).astype(int)
    gray = cv2.cvtColor(cv2.resize(image[y:b, x:r], (224, 144)), cv2.COLOR_BGR2GRAY)
    dark, mid, bright = np.percentile(gray, (10, 50, 85))
    if bright < 136 or mid < .49 * bright or dark < .22 * bright:
        return
    span = float(np.mean(hi - lo))
    tiles = [sr.tile(image, (lo + hi) / 2, np.array([0., 1.]), span, 0., 0., s, a, eq)
             for a in range(-180, 180, 45) for s, eq in ((1., True), (.85, False))]
    if expired():
        return
    local = sr.evaluate(load(folder / "selector.torchscript"), tiles)
    obs = [dict(t, view=i) for i, vv in enumerate(local) for t in vv]
    labels = [v for v in sr.groups(obs, "range", .043 * span, .34)
              if v["support"] >= 6 and v["weight"] > 3.1 and np.all(v["xy"] > lo)
              and np.all(v["xy"] < hi) and v["number_text"] != "other"]
    if len(labels) < 9 or len({q["number_text"] for q in labels}) < 3:
        return
    pts = np.array([q["xy"] for q in labels])
    center = np.median(pts, axis=0)
    bands = {int((sr.angle(xy - center) % 360) / 45) for xy in pts}
    if len(bands) < 6 or min(np.ptp(pts, axis=0)) < .24 * span:
        return
    heads = [q for q in sr.groups(obs, "head", .04 * span, .34)
             if q["support"] >= 4 and q["weight"] > 2 and sr.norm(q["xy"] - center) < .22 * span]
    if heads:
        return dict(positions=len(pts), sectors=len(bands), handle=(heads[0]["xy"] / wh).tolist(),
                    weak_digit_support=p["weakest_glyph_support"])


def automatic_rows(p):
    """Only an automatic primary channel, with consistent local geometry."""
    i = p.get("selected_channel")
    rows = p.get("channels")
    if (p.get("kind") != "digital" or p.get("read_path") != "measurement_row"
            or p.get("instruments") or not live_reading(p) or type(i) is not int
            or not isinstance(rows, list) or not 0 <= i < len(rows)
            or not valid_box(p.get("bbox"))):
        return False
    for q in rows:
        if (not isinstance(q, dict) or protected(q) or q.get("kind") != "digital"
                or not live_reading(q) or q.get("read_path") != "measurement_row"
                or not valid_box(q.get("bbox")) or q.get("role")
                or q.get("channels") or q.get("instruments")):
            return False
    return (np.allclose(p["bbox"], rows[i]["bbox"], atol=1e-6)
            and all(p.get(k) == rows[i].get(k) for k in ("value", "unit", "text")))


def self_test_row(q):
    digits = str(q.get("text") or "").lstrip("+-").replace(".", "")
    return re.fullmatch(r"1?[08]{2,8}", digits) is not None


def panel_neighbors(rows):
    """A small pair of adjacent optical rows on a large LCD, in one line."""
    if len(rows) != 2 or any(
        q.get("read_path") != "physical_display_row" or not q.get("optical_only")
        or not valid_box(q.get("bbox")) or q.get("screen_bbox") is not None
        or q.get("channels") or q.get("instruments") for q in rows
    ):
        return False
    a, b = sorted((q["bbox"] for q in rows), key=lambda box: box[0])
    size = a[3] - a[1]
    return (0 < b[0] - a[2] < 1.2 * size and .06 < size < .28
            and abs(b[1] - a[1]) + abs(b[3] - a[3]) < .32 * size
            and a[1] > .03 and b[3] < .46 and a[0] > .08 and b[2] < .94)


def lamp_evidence(image, p):
    """Look for repeated segments AND three simultaneously lit decimal points."""
    from .lcd_display_state import lamp_test

    h, w = image.shape[:2]
    glass = p.get("screen_bbox")
    peers = p.get("instruments") or p.get("channels") or [p]
    if any(not isinstance(q, dict) or not live_reading(q) or q.get("kind") != "digital"
           or protected(q) for q in peers):
        return
    if p.get("instruments"):
        if (p.get("channels") or p.get("read_path") != "individual_instruments"
                or p.get("status") != "multi_display" or not panel_neighbors(peers)
                or not all(self_test_row(q) for q in peers)):
            return
        # Read the large digits below the pair, in the same part of the glass.
        # Never use a lamp test found at the other end of a wide panel.
        rects = np.asarray([q["bbox"] for q in peers])
        lo, hi = np.min(rects[:, :2], axis=0), np.max(rects[:, 2:], axis=0)
        band = hi[1] - lo[1]
        boxes = [[max(0., lo[0] - 2.3 * band), lo[1], min(1., hi[0] + band),
                  min(1., hi[1] + 3.9 * band)]]
    elif p.get("channels"):
        if not automatic_rows(p) or not self_test_row(p) or len(peers) > 2:
            return
        # Constrain testing to the selected row itself. If another row
        # doesn't look like a lamp test it must have its own dot evidence.
        boxes = []
        for q in peers:
            x, y, r, b = q["bbox"]
            gap = b - y
            if not (x < p["bbox"][2] and r > p["bbox"][0]):
                return
            if glass is not None and not in_glass(q["bbox"], glass):
                return
            separation = max(y - p["bbox"][3], p["bbox"][1] - b)
            if separation > .4 * max(gap, p["bbox"][3] - p["bbox"][1]):
                return
            if not self_test_row(q):
                if len(peers) != 2 or q["bbox"][1] < p["bbox"][3] or y - p["bbox"][3] > gap * .4:
                    return
                boxes.append([max(0., x - .55 * gap), y, min(1., r + .55 * gap), min(1., b + .10 * gap)])
            else:
                pad = .5 * gap * h / w
                boxes.append([max(0., x - pad), max(0., y - .24 * gap),
                              min(1., r + pad), min(1., b + .22 * gap)])
    else:
        if not self_test_row(p) or not valid_box(p.get("bbox")):
            return
        if in_glass(p["bbox"], glass):
            boxes = [glass]
        elif (glass is None and p.get("read_path") == "passive_glass_row"
              and w < 2.45 * h and max(h, w) < 800):
            # No glass boundary. Only use a local test adjacent to the row.
            x, y, r, b = p["bbox"]
            boxes = [[max(0., x - .12), max(0., y - .43), min(1., r + .65), min(1., b + .22)]]
        else:
            return
    def verify(frame):
        for width in dict.fromkeys((min(frame.shape[1], 840), 384, 512)):
            ratio = width / frame.shape[1]
            if ratio * frame.shape[0] > 1050:
                continue
            sample = cv2.resize(frame, None, fx=ratio, fy=ratio,
                                interpolation=cv2.INTER_AREA if ratio <= 1 else cv2.INTER_CUBIC)
            if lamp_test(sample, None):
                return True
        return False

    sharpened = False
    for box in boxes:
        x, y, r, b = np.rint(np.array(box) * [w, h, w, h]).astype(int)
        frame = image[y:b, x:r]
        if min(frame.shape[:2]) < 35:
            return
        if verify(frame):
            continue
        # Compensate for mild optical blur only when two separate rows
        # must independently show the repeated decimal pattern.
        if len(boxes) < 2 or max(frame.shape[:2]) > 1024:
            return
        smooth = cv2.GaussianBlur(frame, (0, 0), 1.3)
        if not verify(cv2.addWeighted(frame, 1.75, smooth, -.75, 0)):
            return
        sharpened = True
    if boxes:
        return dict(regions=boxes, repeated_segments=True, simultaneous_decimal_points=True,
                    sharpened=sharpened)


def letter_cells(mask, rect):
    """Find left uprights and horizontal bars at the height of the claimed digits."""
    x, y, r, b = rect
    size = b - y
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    upright, horizontal = [], []
    for u, v, w, h, area in stats[1:]:
        if area < .46 * w * h:
            continue
        center = (u + .5 * w, v + .5 * h)
        if .055 * size < w < .19 * size and .34 * size < h < .55 * size:
            upright.append(center)
        if .155 * size < w < .36 * size and .048 * size < h < .16 * size:
            horizontal.append(center)
    if not 4 <= len(upright) <= 28 or not 2 <= len(horizontal) <= 40:
        return {}
    result = {}
    for top, ty in upright:
        if abs(ty - y - .25 * size) > .09 * size:
            continue
        for bottom, by in upright:
            if abs(by - y - .75 * size) > .09 * size or abs(top - bottom) > .10 * size:
                continue
            # Use an actual bottom stroke to estimate both width and slant.
            slope = (bottom - top) / (by - ty)
            left = lambda row: top + slope * (row - ty)
            for cx, cy in horizontal:
                width = 2 * (cx - left(cy))
                if abs(cy - b) > .10 * size or not .18 * size < width < .42 * size:
                    continue
                if not 0 < left(cy) < left(cy) + width < mask.shape[1] - .025 * size:
                    continue
                def bar(level):
                    return any(abs(hy - y - level * size) < .09 * size
                               and abs(hx - left(hy) - width * .5) < .055 * size
                               for hx, hy in horizontal)

                def leg(level):
                    # Broken components or a connected right stroke must not
                    # turn a dark but legitimate 6 or 0 into E or C.
                    yy = int(round(y + level * size))
                    xx = int(round(left(yy) + width))
                    dx, dy = max(1, round(.052 * size)), max(1, round(.075 * size))
                    tile = mask[max(0, yy - dy):yy + dy, max(0, xx - dx):xx + dx]
                    return float(tile.mean()) if tile.size else .5

                a, g = bar(.05), bar(.5)
                upper, lower = leg(.25), leg(.75)
                name = None
                if max(upper, lower) < .10:
                    name = {(True, True): "E", (True, False): "C", (False, False): "L"}.get((a, g))
                elif min(upper, lower) > .70 and not a and not g:
                    name = "U"
                if name:
                    result[float(top)] = name
    return result


def letter_panel(image, p):
    """Reject a row of seven-segment letters mistaken for an unsigned number."""
    from .lcd_display_state import ink_image
    if (p.get("unit") or p.get("instruments") or p.get("channels") or not live_reading(p)
            or p.get("read_path") not in ("lcd_glass_primary", "passive_glass_row")
            or not str(p.get("text") or "").isdecimal()
            or not in_glass(p.get("bbox"), p.get("screen_bbox"))):
        return
    wh = np.tile(image.shape[1::-1], 2)
    l, t, right, base = np.rint(np.asarray(p["screen_bbox"]) * wh).astype(int)
    rect = np.asarray(p["bbox"]) * wh - [l, t, l, t]
    size = rect[3] - rect[1]
    if not .42 * (base - t) < size < base - t or size < 45 or not 16 <= right - l <= 1800:
        return
    ink = ink_image(cv2.cvtColor(image[t:base, l:right], cv2.COLOR_BGR2GRAY))
    if ink is None:
        return
    votes = []
    for threshold in (54, 62, 70, 78, 86):
        glyphs = letter_cells(np.uint8(ink > threshold), rect)
        inside = [(k, c) for k, c in sorted(glyphs.items())
                  if rect[0] - .12 * size < k < rect[2]]
        if (len(inside) >= 2 and any(c in ("E", "L", "C") for _, c in inside)
                and len({c for _, c in inside}) >= 2
                and any(.35 * size < v - u < .83 * size for (u, _), (v, _) in zip(inside, inside[1:]))):
            votes.append(inside)
    for i, one in enumerate(votes):
        for two in votes[i + 1:]:
            if len(one) == len(two) and all(c == d and abs(x - z) < .04 * size
                                             for (x, c), (z, d) in zip(one, two)):
                return dict(letters=[c for _, c in one], repeated_thresholds=True)


def history_mode(image, p, folder, expired):
    """Read a state word inside the glass, away from buttons and legends."""
    if (
        p.get("instruments") or not live_reading(p)
        or not in_glass(p.get("bbox"), p.get("screen_bbox"))
        or not (folder / "annunciator_word.torchscript").is_file()
    ):
        return
    from . import display_annunciators as words

    wh = np.asarray(image.shape[1::-1])
    x, y, r, b = np.array(p["bbox"]) * np.tile(wh, 2)
    if b - y < 24 or r - x < 51 or y < 0.16 * (b - y):
        return
    screen = p["screen_bbox"]
    for q in p.get("channels") or []:
        rect = q.get("bbox")
        if not valid_box(rect) or q.get("role") == "instrument" or protected(q):
            return
        if not in_glass(rect, screen):
            return
    if not screen[1] < p["bbox"][1] - .12 * (p["bbox"][3] - p["bbox"][1]):
        return
    hits = []
    for gap in (0., .08, -.06):
        if expired():
            return
        z = y + gap * (b - y)
        d = dict(poly=[[x, z], [r, z], [r, b], [x, b]], width=r - x, height=b - z)
        matches = words.scan(load(folder / words.WEIGHT), image, d, expired)
        found = []
        for v in matches:
            t = v["word"]
            if (v["part"] != "above" or t not in ("AVG", "MIN", "MAX", "HOLD", "PEAK")
                or v["hits"] != v["n"] or v["score"] < .985 or v["levels"] < 2
                or v["count"] < len(t) - 1 or not .46 <= v["gain"] <= 1.65):
                continue
            box = v["source_box"]
            if not valid_box(box) or not (
                screen[0] <= box[0] and screen[1] <= box[1]
                and screen[2] >= box[2] and box[3] < p["bbox"][1] + .08 * (b - y) / wh[1]
            ):
                continue
            found.append(v)
        if len({v["word"] for v in found}) > 1:
            return
        if found:
            hits.append(max(found, key=lambda v: v["score"]))
        if not hits:
            return
    if len(hits) >= 2 and all(
        v["word"] == hits[0]["word"] and same(v["source_box"], hits[0]["source_box"]) for v in hits[1:]
    ):
        return dict(word=hits[0]["word"], bbox=hits[0]["source_box"], views=len(hits))


def bright_consensus(v):
    """An illuminated row without a reliable bezel needs independent symbol evidence."""
    if (v.get("role") or v.get("set_box") or v.get("edge") or not v.get("agree")
            or v.get("basis") != "two_decoders" or v["present"] < .89
            or v["context"]["median"] < .72 or v["reality"]["median"] < .87
            or v["h"] < 15 or len(v["g"]) < 3):
        return False
    heads = v["g"]
    if sum(d["lit"] > .78 and d["conf"] > .58 for d in heads) < 3:
        return False
    text = v["text"]
    if not re.fullmatch(r"-?\d{1,5}\.\d{1,4}", text) or len(text.lstrip("-")) < 4:
        return False
    if any(m["code"] in ("HOLD", "SET", "SV", "MAX", "MIN", "AVG", "PEAK", "REL")
           and m["clear"] and m["n"] >= 2 for m in v["letters"]):
        return False
    read = v["e"]
    for q in (read.get("read"), read.get("verified"), v.get("photo")):
        if (not q or q["text"] != text or q["strong"] < 7 or q["support"] < 3
                or q["share"] < .86 or q["votes"] < 9):
            return False
    verified = read["verified"]
    for mark in (["dot", "sign"] if text.startswith("-") else ["dot"]):
        proof = verified.get("labels", {}).get(mark, {})
        if proof.get("stable", 0) < .60 * verified["votes"] or proof.get("score", 0) < .94:
            return False
    if not text.startswith("-") and verified.get("labels", {}).get("sign", {}).get("stable", 0) >= 3:
        return False
    return True


def recover(image, p, folder, expired):
    """Re-examine an empty display search without using the initial pane boxes."""
    from . import display_channels as dc, screen_channels as sc
    from . import line_evidence as le, display_words as dw, photo_digits as pd
    from . import nearby_ink as ni, row_caption as rc, screen_context as ctx
    from .optical_review import _SCREEN

    if (p.get("status") != "unreadable" or p.get("value") is not None
            or p.get("reason") not in ("display_not_found", "unsupported_or_uncertain_meter_family")
            or p.get("instruments") or p.get("channels") or p.get("auxiliary_regions")
            or not dc.prior_ok(p) or not all((folder / name).is_file() for name in _SCREEN)):
        return p
    detected = sc.locate(load(folder / sc.WEIGHT), image, {}, expired, True)
    groups = [g for g in detected if g and le.suitable(g)]
    # line_evidence.initial checks up to 40 rows. Never drop a potential
    # competitor on a crowded panel to make the surviving one look unique.
    if expired() or not groups or len(groups) > 40 or not any(
        len(g) >= 3 and g[0]["height"] >= 12 and g[0]["lit"] > .7 and g[0]["conf"] >= .72 for g in groups
    ):
        return p
    obs = le.capture(image, groups, folder, expired)
    if expired():
        return p
    # Any second plausible reading makes an isolated interpretation unsafe.
    candidates = [e for e in obs if e.get("read") and e.get("verified")
                  and e["read"]["strong"] >= 3 and e["verified"]["strong"] >= 3]
    if len(candidates) != 1:
        return p
    j = candidates[0]["index"]
    if any(e["index"] != j and any(
        (e.get(name) or {}).get("strong", 0) >= 4
        and len((e.get(name) or {}).get("text", "")) >= 2 for name in ("verified", "read")
    ) for e in obs):
        return p
    group = groups[j]
    if len(group) < 3 or group[0]["height"] < 12 or group[0]["lit"] < .7 or group[0]["conf"] < .72:
        return p
    photo = pd.read(image, groups, candidates, folder, expired)
    if expired() or not photo.get(j):
        return p
    labels = dw.observe(image, groups, candidates, folder, expired)
    if expired() or len(labels) != 1 or labels[0]["index"] != j:
        return p
    real = ctx.evaluate(load(folder / dc.MODEL), image, [group], expired)
    if not real or expired():
        return p
    extra = ni.capture(image, groups, candidates, labels, folder, expired)
    if expired():
        return p
    halo = rc.observe(image, groups, candidates, {}, folder, expired)
    if expired():
        return p
    row = dict(labels[0], reality=real[0], photo=photo[j], e=candidates[0], g=group,
               aux=next((a for a in extra if a["index"] == j), {}), halo=halo.get(j, []))
    rows = dc.materialize(image.shape, {}, [row], image)
    if len(rows) != 1 or not bright_consensus(rows[0]):
        return p
    v = rows[0]
    unit = v.get("unit")
    if unit and (unit["rank"] < 3 or unit.get("n", 0) < 2):
        v = dict(v, unit=None)
    out = dc.attach(v)
    out.update(read_path="illuminated_row_consensus", prior_reason=p.get("reason"),
               optical_views=len(group), decoder_count=3)
    return out


def review(image, p, folder, expired):
    if expired() or remaining() is not None or not isinstance(p, dict) or min(image.shape[:2]) < 48:
        return p
    prior = single_projection(p)
    out = _decide(image, prior, folder, expired)
    return p if out is prior else out


def _decide(image, p, folder, expired):
    # A row automatically chosen on a single LCD still needs a mode check.
    # Never redo a caller's selection or rebuild a live row from a history page.
    single_lcd = automatic_rows(p)
    if p.get("channels") and not single_lcd:
        return p
    if protected(dict(p, selected_channel=None) if single_lcd else p):
        return p
    if p.get("kind") == "pointer":
        return selector(image, p, folder, expired)
    if p.get("kind") not in ("digital", "unknown"):
        return p
    if p.get("status") == "unreadable":
        return recover(image, p, folder, expired)
    if p.get("read_path") == "tft_glyph_row":
        checked = selector(image, p, folder, expired, check_legend=True)
        if checked is not p:
            return checked
    controls = printed_controls(image, p, folder, expired)
    if controls:
        return withdraw(p, "printed_controls_not_display", controls)
    lamp = lamp_evidence(image, p)
    if lamp:
        return withdraw(p, "simultaneous_decimal_points", lamp, "segment_test")
    letters = letter_panel(image, p)
    if letters:
        return withdraw(p, "non_numeric_segment_row", letters, "status_text")
    history = history_mode(image, p, folder, expired)
    if history:
        return withdraw(p, "non_live_annunciator", history, history["word"].lower())
    return p


def _has_live_output(p):
    if not isinstance(p, dict):
        return False
    if live_reading(p):
        return True
    for key in ("instruments", "channels"):
        if any(isinstance(item, dict) and live_reading(item) for item in (p.get(key) or ())):
            return True
    return False


def _suppress(image, p, folder, expired, *, allow_requested_quantity=False):
    """Run non-live false-emission suppression only (never slow recovery)."""
    single_lcd = automatic_rows(p)
    if p.get("channels") and not single_lcd:
        return p
    check_p = dict(p, selected_channel=None) if single_lcd else p
    if allow_requested_quantity:
        check_p = {
            k: v for k, v in check_p.items()
            if k not in ("requested_quantity", "requested_quantities", "target_quantity")
        }
    if protected(check_p):
        return p
    if p.get("kind") == "pointer":
        return p if expired() else selector(image, p, folder, expired)
    if p.get("kind") not in ("digital", "unknown") or p.get("status") == "unreadable":
        return p
    # Pure OpenCV checks (<10ms) always run before NN checks so lamp-tests never slip past tight budgets.
    lamp = lamp_evidence(image, p)
    if lamp:
        return withdraw(p, "simultaneous_decimal_points", lamp, "segment_test")
    letters = letter_panel(image, p)
    if letters:
        return withdraw(p, "non_numeric_segment_row", letters, "status_text")
    if expired():
        return p
    if p.get("read_path") == "tft_glyph_row":
        checked = selector(image, p, folder, expired, check_legend=True)
        if checked is not p:
            return checked
    history = history_mode(image, p, folder, expired)
    if history:
        return withdraw(p, "non_live_annunciator", history, history["word"].lower())
    controls = printed_controls(image, p, folder, expired)
    if controls:
        return withdraw(p, "printed_controls_not_display", controls)
    return p


def suppress_nonlive(reader, image, result):
    """Lightweight non-live suppression safe for budgeted/live streams.

    Unlike ``apply``, this never triggers slow recovery paths (``recover`` or
    ``matrix_fields``) and runs even when a per-frame time budget is active so
    lamp-test / HOLD / rotary-selector false emissions cannot leak into live video.
    """
    if (reader.pointer_reader is not None or getattr(reader, "camera_preview", False)
            or not isinstance(result, dict) or not _has_live_output(result)
            or not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 48):
        return result
    from .optical_review import _native, _provisional

    folder = reader.root / "models"
    rem = remaining()
    # Provide a bounded safety grace window so late-finishing candidates do not fail-open.
    grace_s = max(0.75, rem) if rem is not None else 5.0
    deadline = time.monotonic() + grace_s
    expired = lambda: time.monotonic() >= deadline
    prior = single_projection(result)
    use_gpu = bool(getattr(reader, "gpu", False))
    with inference_device(use_gpu):
        out = _suppress(image, prior, folder, expired, allow_requested_quantity=True)
    if out is prior:
        return result
    return _native(_provisional(out))


def apply(reader, image, result):
    """Run after all original decisions, for an unlimited automatic still only."""
    if (reader._over_budget() or remaining() is not None or reader.target_quantity is not None
            or reader.pointer_reader is not None or getattr(reader, "camera_preview", False)
            or not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3):
        return result
    from .optical_review import _native, _provisional

    folder = reader.root / "models"
    if not (folder / "plate_imprint.torchscript").is_file():
        return result
    # CPU-only validation is a deterministic last step shared by both devices.
    with inference_device(False):
        out = review(image, result, folder, reader._over_budget)
        if (out is result and isinstance(result, dict) and not protected(result)
                and result.get("status") == "unreadable"):
            from . import matrix_fields
            out = matrix_fields.recover(image, result, reader._over_budget)
        if (out is result and isinstance(result, dict) and not protected(result)
                and result.get("status") == "unreadable"):
            ocr_reader = getattr(getattr(reader, "pointer", None), "ocr", None)
            if ocr_reader is not None:
                from . import panel_display
                out = panel_display.recover(image, result, ocr_reader, reader._over_budget)
        if (isinstance(out, dict) and out is result and not protected(out)
                and (out.get("status") == "unreadable" or out.get("kind") == "pointer")):
            from .panel_display import reflective_display
            prior = single_projection(out)
            ocr = getattr(getattr(reader, "pointer", None), "ocr", None)
            combined = reflective_display(image, prior, folder, reader._over_budget, ocr)
            if combined is not prior and not reader._over_budget():
                return _native(_provisional(combined))
        if isinstance(out, dict) and out.get("status") == "multi_display" and not protected(out):
            from .panel_display import complete_registers
            # Only new optical rows are provisional. Keep existing instrument
            # indices, measurement eligibility and review flags intact.
            base = out if out is result else _native(_provisional(out))
            filled = complete_registers(image, base, folder, reader._over_budget)
            if out is result and not any(protected(q) for q in (base.get("instruments") or [])):
                from .matrix_fields import supplement
                return supplement(image, filled, reader._over_budget)
            return filled
    if out is result or reader._over_budget():
        return result
    return _native(_provisional(out))
