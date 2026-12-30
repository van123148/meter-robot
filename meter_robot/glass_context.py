"""Look at the *complete* glass before assigning a unit or a secondary frequency.
Only pixel evidence is used. No inference on an absent decimal point or unit.
"""

import cv2
import re
import numpy as np
from . import panel_roles as roles, scene_route as route, paired_screen as line
from .instrument_scene import valid_box
from .measurement_units import UNIT_QUANTITY


def window(image, box):
    wh = np.array(image.shape[1::-1])
    l, t, r, b = np.rint(np.asarray(box) * np.tile(wh, 2)).astype(int)
    dx = round(0.22 * (r - l))
    dy = round(0.34 * (b - t))
    l = max(0, l - dx)
    t = max(0, t - dy)
    return image[t : b + dy, l : r + dx].copy(), np.asarray([l, t])


def reserve(q):
    return dict(
        q,
        alarm=None,
        measurements=[],
        review_required=True,
        optical_only=True,
        experimental=True,
        confidence=None,
        confidence_calibrated=False,
        acceptance_passed=False,
        estimate_only=True,
        instrument_type="digital_meter",
    )


def remap(box, rot, offset, wh, dims):
    l, t, r, b = box
    uv = np.array([[l, t], [r, t], [r, b], [l, b]])
    if rot == 1:
        uv = np.column_stack((1.0 - uv[:, 1], uv[:, 0]))
    if rot == 3:
        uv = np.column_stack((uv[:, 1], 1.0 - uv[:, 0]))
    pts = np.clip((uv * wh + offset) / dims, 0.0, 1.0)
    return np.r_[pts.min(0), pts.max(0)].tolist(), pts.tolist()


def allowed(p):
    return (
        roles.valid_input(p)
        and p.get("alarm") is None
        and not p.get("station_id")
        and p.get("selected_instrument") is None
        and p.get("selected_channel") is None
        and not any(
            p.get(k)
            for k in (
                "display_state",
                "state",
                "frozen_value",
                "unit_multiplier",
                "role",
                "active_range",
                "active_terminal",
                "configured_range",
                "selector_evidence",
                "unit_inferred",
                "controller_legends",
                "unresolved_windows",
                "wiring_conflict",
                "target_face",
            )
        )
    )


def tilted_channels(reader, image, box):
    from . import lcd_orientation as ori

    if reader.lcd_screen is None:
        return
    view, offset = window(image, box)
    wh = np.array(view.shape[1::-1])
    dims = np.array(image.shape[1::-1])
    if min(wh) < 115 or max(wh) > 1250 or not 0.61 < wh[0] / wh[1] < 1.62:
        return
    solutions = []
    for rot in (3, 1):
        if reader._over_budget():
            return
        chip = np.ascontiguousarray(np.rot90(view, rot))
        det = reader.lcd_screen.detections(chip)
        windows = [(p, b) for tag, p, b in det if tag == 0 and p > 0.58 and route.size(b) > 0.09]
        if len(windows) != 1:
            continue
        conf, gl = windows[0]
        labels = [(p, b) for tag, p, b in det if tag and p > 0.54 and route.inside(b, gl) > 0.78]
        if len(labels) != 1 or reader._over_budget():
            continue
        prob, row = labels[0]
        mask = ori.Screen(np.asarray(gl), np.asarray(row), conf, prob)
        key = ori.read_primary(reader.digital, chip, mask)
        if not key or reader._over_budget():
            continue
        text, rect, point, exact, support = key
        if not re.fullmatch(r"-?\d+\.\d+", text) or point is None or exact < 2 or support < 4:
            continue
        import torch

        with torch.inference_mode():
            ans = reader.read_core_frame(chip, "digital")
        channels = ans.get("channels") or []
        if (
            len(channels) != 2
            or ans.get("status") != "candidate"
            or ans.get("text") != text
            or not allowed(dict(ans, channels=[], selected_channel=None))
            or ans.get("read_path") != "measurement_row"
            or ans.get("unit") not in ("V", "A", "mV", "mA", "µA", "µV")
            or not roles.common(rect, ans["bbox"])
        ):
            continue
        if any(
            not allowed(c)
            or c.get("status") != "candidate"
            or c.get("unit_evidence") != "same_row_print"
            or not valid_box(c.get("bbox"))
            or not valid_box(c.get("unit_bbox"))
            or route.inside(c["bbox"], gl) < 0.81
            or route.inside(c["unit_bbox"], gl) < 0.67
            for c in channels
        ):
            continue
        freq = [c for c in channels if c.get("unit") in ("Hz", "kHz")]
        if len(freq) != 1:
            continue
        other = freq[0]
        primary = next(c for c in channels if c is not other)
        if primary["unit"] != ans["unit"] or primary["text"] != text:
            continue
        if ans.get("selected_channel") is not None and ans["selected_channel"] != channels.index(primary):
            continue
        ht = roles.size(primary["bbox"])[1]
        gap = abs(roles.center(other["bbox"])[1] - roles.center(primary["bbox"])[1])
        if not 0.60 < gap / ht < 2.1 or roles.size(other["bbox"])[1] > 0.89 * ht:
            continue
        if any(
            abs(roles.center(c["unit_bbox"])[1] - roles.center(c["bbox"])[1])
            > 0.61 * roles.size(c["bbox"])[1]
            or c["unit_bbox"][0] < c["bbox"][2] - 0.13 * ht
            for c in channels
        ):
            continue

        def project(c, role):
            b, quad = remap(c["bbox"], rot, offset, wh, dims)
            q = reserve(dict(c, bbox=b, display_corners=quad, role=role))
            q["unit_bbox"] = remap(c["unit_bbox"], rot, offset, wh, dims)[0]
            return q

        current = project(primary, "primary")
        current.update(
            read_path="sideways_measurement_rows",
            classification=dict(family="digital", source="two_rows_on_rotated_glass"),
            rotation_deg=(rot if rot == 1 else -1) * 90,
            channels=[project(other, "secondary")],
            screen_bbox=remap(gl, rot, offset, wh, dims)[0],
            decimal_point=remap([*point, *point], rot, offset, wh, dims)[0][:2],
            sequence_checks=dict(exact=int(exact), support=int(support), visible_point=True),
        )
        if route.inside(current["bbox"], box) < 0.86:
            continue
        solutions.append(current)
    if len(solutions) == 1 and not reader._over_budget():
        return solutions[0]


def print_line(chip, box, net):
    """Require continuous full-height digits, a point and separate, smaller suffix glyphs."""
    gray = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY)
    l, t, r, b = box
    # Measure black and white in the digit band only, irrespective of a bright bezel.
    band = gray[t:b, l:r]
    if min(band.shape, default=0) < 18:
        return
    low, hi = np.percentile(band, [37, 93])
    if low > 92 or hi - low < 48:
        return
    ink = np.uint8(np.clip((gray.astype("f") - low - 0.15 * (hi - low)) * (289 / (hi - low)), 0, 255))
    components = cv2.connectedComponentsWithStats(np.uint8(ink > 110))[2][1:]
    x, y, w, h, area = components.T
    cz = (
        (x + 0.5 * w >= l)
        & (x + 0.5 * w <= r)
        & (y + 0.5 * h >= t)
        & (y + 0.5 * h <= b)
        & (w > 0.13 * h)
        & (w < 1.1 * h)
        & (area > 0.06 * h * h)
    )
    digits = components[cz & (h > 0.39 * (b - t)) & (h < 1.13 * (b - t))]
    if len(digits) < 3 or len(digits) > 7:
        return
    digits = digits[np.argsort(digits[:, 0])]
    a, c, m, n, _ = digits.T
    s = np.median(n)
    if s < 17 or np.ptp(c) > 0.12 * s or np.ptp(c + n) > 0.12 * s or np.ptp(n) > 0.11 * s:
        return
    gaps = a[1:] - a[:-1] - m[:-1]
    if min(gaps) < 0.0 or max(gaps) > 0.78 * s:
        return
    start, top, end, bottom = map(int, (min(a), min(c), max(a + m), max(c + n)))
    ox = x + 0.5 * w
    oy = y + 0.5 * h
    inside = (ox > start) & (ox < end) & (oy > top) & (oy < bottom)
    dots = components[
        inside
        & (oy > bottom - 0.26 * s)
        & (area > 0.007 * s * s)
        & (h < 0.23 * s)
        & (w < 0.23 * s)
        & (w > 0.5 * h)
        & (w < 1.6 * h)
    ]
    if len(dots) != 1:
        return
    qx = dots[0, 0] + dots[0, 2] * 0.5
    if np.min(np.abs(qx - (a + 0.5 * m))) < 0.22 * s:
        return
    # A short bar just before the first digit is a possible minus sign.
    if np.any(
        (oy > top + 0.24 * s)
        & (oy < bottom - 0.22 * s)
        & (ox < start)
        & (ox > start - 1.1 * s)
        & (area > 0.021 * s * s)
    ):
        return
    tag = components[
        (ox > end)
        & (ox < end + 2.6 * s)
        & (y > top - 0.09 * s)
        & (y + h < bottom + 0.09 * s)
        & (h > 0.27 * s)
        & (h < 0.73 * s)
        & (w > 0.08 * s)
        & (area > 0.012 * s * s)
    ]
    if not 1 <= len(tag) <= 3:
        return
    tx, ty, tw, th, _ = tag.T
    if np.ptp(ty + th) > 0.15 * s or min(tx) < end + 0.08 * s or min(tx) > end + 1.16 * s:
        return
    if np.any((ox > end) & (ox < min(tx)) & (oy > top) & (oy < bottom) & (area > 0.008 * s * s)):
        return
    edge = int(max(tx + tw))
    if edge >= gray.shape[1] - 1:
        return
    resolved = []
    for pad in (0, max(1, round(0.044 * s))):
        q = line.decode_row(
            ink,
            (
                max(0, start - pad),
                max(0, top - pad),
                min(edge + pad, gray.shape[1]),
                min(bottom + pad, len(ink)),
            ),
            net,
        )
        if not q:
            continue
        text = q["text"]
        if (
            q["glyph"] in ("?", "B")
            or text.startswith("-")
            or text.count(".") != 1
            or len(text) - 1 != len(digits)
            or text.index(".") != int(np.sum(a < qx))
            or not end - 0.06 * s <= q["number"][2] <= min(tx) + 0.11 * s
        ):
            return
        resolved.append(q)
    if not resolved or len({(z["text"], z["glyph"]) for z in resolved}) != 1:
        return
    q = max(resolved, key=lambda v: v["peak"])
    # Mask the letters entirely. The digits must survive this independent crop.
    v = line.scan(net, list(line.crops(ink, (start, top, end, bottom))))
    votes = [f for f in v if f and f[2] > 0.52 and f[3] > 0.965]
    if len(votes) < 4 or any(f[:2] != (q["text"], "?") for f in votes):
        return
    return dict(
        q,
        number=(start, top, end, bottom),
        suffix=(int(min(tx)), int(min(ty)), int(max(tx + tw)), int(max(ty + th))),
        dot=(float(qx), float(dots[0, 1] + dots[0, 3] * 0.5)),
        masked=len(votes),
    )


def graphic(image, glass, rows, net):
    view, offset = window(image, glass)
    dims = np.asarray(image.shape[1::-1])
    wh = np.asarray(view.shape[1::-1])
    if min(wh) < 65 or max(wh) > 1520:
        return
    if not rows:
        return
    raw = rows[0]
    extent = np.array(raw) * np.tile(dims, 2) - np.tile(offset, 2)
    rect = np.clip(np.rint(extent), 0, np.tile(wh, 2)).astype(int)
    q = print_line(view, rect, net)
    if not q:
        return
    unit = "V" if q["glyph"] == "VDC" else q["glyph"]
    if unit not in UNIT_QUANTITY:
        return

    def shift(rect):
        return remap(np.asarray(rect) / np.tile(wh, 2), 0, offset, wh, dims)

    b, poly = shift(q["number"])
    u = shift(q["suffix"])[0]
    if route.inside(b, glass) < 0.95 or route.inside(b, raw) < 0.82 or route.inside(u, glass) < 0.85:
        return
    text = q["text"]
    return reserve(
        dict(
            kind="digital",
            status="candidate",
            text=text,
            value=float(text),
            normalized_text=text,
            digit_string=text.replace(".", ""),
            quantity=UNIT_QUANTITY[unit],
            unit=unit,
            bbox=b,
            unit_bbox=u,
            screen_bbox=np.asarray(glass, float).tolist(),
            display_corners=poly,
            unit_evidence="same_line_suffix",
            unit_checks=dict(glyph=q["glyph"], sequence_views=q["hits"], masked_views=q["masked"]),
            decimal_point=((np.asarray(q["dot"]) + offset) / dims).tolist(),
            read_path="full_glyph_row",
        )
    )


def pair(reader, image, p, layout):
    if (
        p.get("status") != "candidate"
        or p.get("unit")
        or p.get("read_path") != "perspective_led_row"
        or not valid_box(p.get("bbox"))
        or not p.get("text")
        or len(p.get("instruments") or []) > 1
        or not (reader.root / "models" / line.WEIGHT).is_file()
    ):
        return p
    if any(
        not allowed(z) or z.get("unit") or z.get("text") != p["text"] for z in p.get("instruments") or []
    ):
        return p
    panes = layout.get("panes", ())
    proposals = route.distinct([(s, b) for c, s, b in panes if not c and s > 0.44])
    if len(proposals) != 2:
        return p
    net = line.model(reader.root / "models" / line.WEIGHT)
    rows = []
    for prob, gl in proposals:
        if prob < 0.53 or reader._over_budget():
            return p
        labels = [b for c, s, b in panes if c and s > 0.28 and route.inside(b, gl) > 0.79]
        if not labels or any(not route.common(labels[0], b) for b in labels[1:]):
            return p
        z = graphic(image, gl, labels, net)
        if not z:
            return p
        rows.append(z)
    if reader._over_budget():
        return p
    if sum(z["text"] == p["text"] and roles.common(z["bbox"], p["bbox"]) for z in rows) != 1:
        return p
    if any(route.common(z["bbox"], w["screen_bbox"]) for z, w in [rows, rows[::-1]]):
        return p
    out = roles.result_pack(p, sorted(rows, key=lambda z: z["bbox"][0]), [])
    return dict(
        out, measurements=[], review_required=True, optical_only=True, alarm=None, acceptance_passed=False
    )


def review(reader, image, p, layout):
    if (
        not layout
        or p.get("kind") not in ("unknown", "digital")
        or not allowed(p)
        or getattr(reader, "all_instruments", False)
        or getattr(reader, "use_vlm_unit", False)
        or reader._over_budget()
    ):
        return p
    if p.get("kind") == "digital" and p.get("status") == "candidate":
        return pair(reader, image, p, layout)
    if (
        p.get("value") is not None
        or p.get("status") != "unreadable"
        or p.get("unit")
        or p.get("instruments")
        or p.get("reason")
        not in ("display_not_found", "unsupported_or_uncertain_meter_family", "no_visible_digits")
    ):
        return p
    panes = layout.get("panes", ())
    proposals = route.distinct(
        [(s, b) for c, s, b in panes if not c and s > 0.20 and route.size(b) > 0.014]
    )
    if len(proposals) != 1:
        return p
    prob, gl = proposals[0]
    if any(
        not route.common(gl, q["bbox"]) and q["score"] > 0.47
        for k in ("face", "cab")
        for q in layout.get(k, ())
    ):
        return p
    if any(not route.common(gl, b) and s > 0.36 for c, s, b in panes):
        return p
    if not any(c and s > 0.16 and route.inside(b, gl) > 0.81 for c, s, b in panes):
        return p
    if p.get("kind") == "digital" and not p.get("measurements"):
        candidate = tilted_channels(reader, image, gl)
        if candidate and not reader._over_budget():
            return candidate
    if prob > 0.59 and not p.get("measurements") and not reader._over_budget():
        from . import pale_segment

        candidate = pale_segment.dry(reader, image, gl)
        if candidate and not reader._over_budget():
            return candidate
    return p
