"""Read faint passive LCDs at oblique angles.
A rectified actuator row and a segment-by-segment check must agree.
"""

import cv2
import numpy as np
from . import lcd_orientation as ori, lcd_outline as edge, lcd_segment_row as seven, mode_legend
from . import scene_route as route, glass_context as context


def caps(ink, cy, height):
    """Link upper and lower horizontal strokes without using a digit value."""
    all_hits = []
    for threshold in (0.47, 0.59, 0.68, 0.74):
        cc = cv2.connectedComponentsWithStats(np.uint8(ink > threshold))[2][1:]
        x, y, w, h, n = cc.T
        keep = (
            (w > height * 0.206)
            & (w < height * 0.79)
            & (h > height * 0.076)
            & (h < height * 0.265)
            & (n > 0.34 * w * h)
        )
        keep &= (x > 3) & (x + w < ink.shape[1] - 3)
        for i in np.flatnonzero(keep):
            u = x[i] + w[i] * 0.5
            v = y[i] + h[i] * 0.5
            if abs(v - cy) > 0.78 * height or abs(v - cy) < 0.17 * height:
                continue
            group = next(
                (g for g in all_hits if np.linalg.norm(np.array(g[0][:2]) - [u, v]) < 0.086 * height),
                None,
            )
            if group is None:
                group = []
                all_hits.append(group)
            group.append((u, v, w[i], h[i], threshold))
    hits = np.array([np.median(g, 0)[:4] for g in all_hits if len(g) >= 2])
    if len(hits) < 6:
        return
    cells = []
    for x, y, w, h in hits:
        if y > cy:
            continue
        matches = [
            (u, v, a, b)
            for u, v, a, b in hits
            if 0.6 * height < v - y < 1.15 * height and abs(u - x) < 0.425 * height and 0.50 < a / w < 2.0
        ]
        if len(matches) != 1:
            continue
        u, v, a, b = matches[0]
        cells.append(((u + x) * 0.5, (y + v) * 0.5, v - y + 0.5 * (h + b), w, a, u - x))
    if not 3 <= len(cells) <= 6:
        return
    cells = np.array(sorted(cells))
    x, y, h, w, d, s = cells.T
    pitch = np.median(np.diff(x))
    if (
        np.ptp(h) > 0.2 * height
        or np.ptp(s) > 0.19 * height
        or np.ptp(y) > 0.28 * height
        or not 0.48 < pitch / height < 1.4
        or np.max(abs(np.diff(x) - pitch)) > 0.14 * pitch
    ):
        return
    return cells, pitch


def segment(ink, cells, pitch):
    previous = None
    votes = 0
    for clip in (0.74, 0.95, 1.20):
        for width in (0.79, 0.87, 0.94):
            word = ""
            for x, y, h, *_ in cells:
                # Moulded characters lean right. The lower bar is displaced
                # towards the left edge of its cell. Follow the measured shear.
                x -= 0.38 * np.median(cells[:, -1])
                l, t = np.rint((x - width * pitch * 0.5, y - h * 0.515)).astype(int)
                r, b = np.rint((x + width * pitch * 0.5, y + h * 0.515)).astype(int)
                if l < 0 or t < 0 or r > ink.shape[1] or b > len(ink):
                    return
                digit = seven.bar_digit(np.minimum(ink[t:b, l:r], clip), clip)
                if not digit:
                    break
                word += digit
            if len(word) != len(cells):
                continue
            if previous and word != previous:
                return
            previous = word
            votes += 1
    if votes >= 4:
        return previous, votes


def spot_unit(ink, patch, cells, folder, expired):
    x, y, h = cells.T[:3]
    scale = np.median(h)
    tags = []
    loc = []
    for f in (0.096, 0.122, 0.15, 0.183, 0.21, 0.27, 0.34, 0.42, 0.53):
        mask = np.uint8(ink > f)
        cc = cv2.connectedComponentsWithStats(mask)[2][1:]
        for l, t, w, b, n in cc.tolist():
            if (
                not 0.095 * scale < b < 0.42 * scale
                or not 0.54 < w / b < 1.4
                or not 0.21 * w * b < n < 0.89 * w * b
                or not x[0] - 0.29 * scale < l + w * 0.5 < x[-1] + 0.34 * scale
                or not min(y) - 1.25 * scale < t + b * 0.5 < min(y) - 0.603 * scale
            ):
                continue
            # Do not promote a glyph if a prefix, a second glyph or a mode
            # annunciator could be attached to the same symbol.
            u, v, m, k, a = cc.T
            beside = (
                (u < l + w + 1.28 * b)
                & (u + m > l - 1.28 * b)
                & (v + b * 0.15 < t + b)
                & (v + k > t + 0.18 * b)
                & (m < 3.5 * b)
                & (a > 0.051 * b * b)
            )
            if np.count_nonzero(beside) != 1:
                continue
            tags.append(dict(xy=np.array([l + w * 0.5, t + b * 0.5]), axes=np.diag([float(w), float(b)])))
            loc.append((l, t, l + w, t + b))
    if not 3 <= len(tags) <= 30 or expired():
        return
    votes = mode_legend.read(patch, tags, folder, expired)
    kept = [
        (v, b)
        for v, b in zip(votes, loc)
        if v and v["word"] in ("V", "A") and v["score"] > 0.93 and v["hits"] >= 6
    ]
    if len(kept) < 3 or len({q["word"] for q, b in kept}) != 1:
        return
    if np.ptp([b for q, b in kept], 0).max() > 0.14 * scale:
        return
    if any(v and v["unit"] and v["unit"] != kept[0][0]["unit"] and v["score"] > 0.52 for v in votes):
        return
    return kept[0][0]["word"], np.median([b for q, b in kept], 0), len(kept)


def rectify(view, quad):
    _, m = edge.rectify(view, quad)
    m[:2] += m[2] * 10
    patch = cv2.warpPerspective(view, m, (385, 168))
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    ink = cv2.subtract(
        cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (43, 43))),
        gray,
    )
    return patch, m, ink


def plain(ink, cells, pitch):
    x, y, h = cells.T[:3]
    v = np.median(h)
    # Veto a sign or narrow leading digit, even when directly beside the glass edge.
    l = int(x[0] - 0.53 * pitch)
    t = int(y[0] - 0.28 * v)
    b = int(y[0] + 0.31 * v)
    if l < 10 or t < 0 or b > len(ink):
        return False
    left = ink[t:b, round(0.10 * ink.shape[1]) : l]
    if left.size and np.count_nonzero(left > 0.33) > 0.008 * v * v:
        return False
    if x[-1] + 0.70 * pitch < 0.91 * ink.shape[1]:
        right = ink[
            int(y[-1] - 0.31 * v) : int(y[-1] + 0.31 * v),
            int(x[-1] + 0.57 * pitch) : int(ink.shape[1] * 0.94),
        ]
        if np.count_nonzero(right > 0.33) > 0.008 * v * v:
            return False
    for th in (0.27, 0.42, 0.55, 0.71):
        cc = cv2.connectedComponentsWithStats(np.uint8(ink > th))[2][1:]
        u, z, w, a, n = cc.T
        side = (u + 0.5 * w > x[0] - 0.74 * pitch) & (u + 0.5 * w < x[-1] + 0.67 * pitch)
        rel = (z + 0.5 * a - np.interp(u + 0.5 * w, x, y)) / v
        # Incomplete lower segments are uncertain too.
        if np.any(
            side
            & (rel > 0.20)
            & (rel < 0.59)
            & (n > 0.0019 * v * v)
            & (w < 0.21 * v)
            & (a < 0.23 * v)
            & (w > 0.49 * a)
            & (w < 1.8 * a)
            & (n > 0.31 * w * a)
        ):
            return False
    return True


def decode(ink, patch, row, folder, expired):
    height = np.linalg.norm(row[3] - row[0])
    cy = np.mean(row[:, 1])
    if not 42 < height < 108 or not 49 < cy < 122:
        return
    level = np.percentile(ink[40:136, 37:356], 93)
    if not 15 < level < 125:
        return
    norm = ink.astype("f") / level
    pair = caps(norm, cy, height)
    if not pair:
        return
    cells, pitch = pair
    x, y, h = cells.T[:3]
    if x[0] - min(row[:, 0]) > pitch * 0.98 or max(row[:, 0]) - x[-1] > pitch * 0.98:
        return
    seq = segment(norm, cells, pitch)
    if not seq or not plain(norm, cells, pitch):
        return
    tag = spot_unit(norm, patch, cells, folder, expired)
    if not tag:
        return
    result = (x[0] - 0.425 * pitch, min(y - h * 0.51), x[-1] + 0.50 * pitch, max(y + h * 0.51))
    return seq, tag, result


def dry(reader, image, gl):
    """Confirm tilted integers with a measured letter and segment geometry on different glass fits."""
    if reader.lcd_screen is None:
        return
    view, offset = context.window(image, gl)
    if min(view.shape[:2]) < 100 or max(view.shape[:2]) > 1150:
        return
    quads = edge.glasses(view)
    if len(quads) < 2 or reader._over_budget():
        return
    options = ori.read_views(reader, view)
    if reader._over_budget():
        return
    signals = [z for z in options if z.get("text") and z["score"] > 0.53 and z["glass_score"] > 0.6]
    if not signals or len({z["text"] for z in signals}) > 1:
        return
    row = max(signals, key=lambda z: z["score"])
    if (
        not row["text"].isdigit()
        or not 3 <= len(row["text"]) <= 6
        or row["exact"] < 3
        or row.get("point") is not None
        or abs(row["angle"]) > 60
        or row["score"] < 0.629
    ):
        return
    suspects = []
    for z in options:
        if z["score"] < 0.48 or z["glass_score"] < 0.53:
            continue
        dot, hold = ori.indicators(view, z)
        if hold or not route.common(row["screen"], z["screen"]):
            return
        if dot and z.get("text"):
            return
        suspects.extend(pt for _, pt in dot)
    _, inv = ori.rotate(view, row["angle"])
    l, t, r, b = row["straight_row"]
    corners = cv2.transform(np.array([[[l, t], [r, t], [r, b], [l, b]]]), inv)
    dims = np.asarray(image.shape[1::-1])
    seen = []
    for q in quads[:8]:
        if reader._over_budget():
            return
        if any(cv2.pointPolygonTest(q, tuple(x), True) < -0.09 * min(view.shape[:2]) for x in corners[0]):
            continue
        patch, m, ink = rectify(view, q)
        projected = cv2.perspectiveTransform(corners, m)[0]
        data = decode(ink, patch, projected, reader.root / "models", reader._over_budget)
        if not data:
            continue
        (word, support), (unit, ub, votes), bb = data
        if word != row["text"]:
            return
        # A point at the bottom of a wrong rotation can be the
        # middle segment of a real digit. Only resolve it when it projects
        # strictly into the upper portion of every corroborated upright row.
        for pt in suspects:
            point = np.asarray(pt) * view.shape[1::-1]
            u, v = cv2.perspectiveTransform(np.array([[point]]), m)[0, 0]
            if not (bb[0] < u < bb[2] and bb[1] < v < bb[1] + 0.64 * (bb[3] - bb[1])):
                return
        inv_m = np.linalg.inv(m)
        inv_m[:2] += inv_m[2] * offset[:, None]
        box, poly = context.line.map_quad(bb, inv_m, dims)
        unit_box = context.line.map_quad(ub, inv_m, dims)[0]
        if route.inside(box, gl) < 0.70 or route.inside(unit_box, gl) < 0.75:
            continue
        seen.append(
            dict(
                kind="digital",
                status="candidate",
                text=word,
                value=float(word),
                normalized_text=word,
                digit_string=word,
                bbox=box,
                display_corners=poly,
                unit_bbox=unit_box,
                unit=unit,
                quantity=context.UNIT_QUANTITY[unit],
                unit_evidence="separate_annunciator_above_row",
                unit_checks=dict(glyph=unit, views=votes),
                screen_bbox=np.asarray(gl, float).tolist(),
                classification=dict(family="digital", source="active_segments_in_glass"),
                read_path="passive_segment_consensus",
                sequence_checks=dict(
                    exact=int(row["exact"]), bar_checks=support, orientation_deg=int(row["angle"])
                ),
            )
        )
    if len(seen) < 2 or reader._over_budget():
        return
    z = seen[0]
    if any(c["unit"] != z["unit"] or not route.common(z["unit_bbox"], c["unit_bbox"]) for c in seen):
        return
    z["sequence_checks"]["pane_fits"] = len(seen)
    return context.reserve(z)
