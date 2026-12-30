"""Associate a marked switch end with a physically occupied current jack.

A switch can have compatible scales on opposite sides. Read the inscription at
the selected detent and the one by the cable independently, in original units.
"""

import re
import cv2
import numpy as np
from . import selector_readout as sl
from .measurement_units import live_reading


def short_groove(image, center, r, angle):
    """A short indentation, not the long bevel or a single edge of the bar."""
    d = np.array([np.cos(angle), np.sin(angle)])
    depth = np.arange(0.73, 1.098, 0.005)
    cross = np.arange(-0.16, 0.161, 0.005)
    offset = r * (depth[:, None, None] * d + cross[None, :, None] * sl.orient(d))
    scores = []
    for side in (1, -1):
        profile = cv2.remap(image, np.float32(center + side * offset), None, cv2.INTER_LINEAR)
        g = cv2.cvtColor(profile, cv2.COLOR_BGR2GRAY).astype("f")
        middle = np.flatnonzero(abs(cross) < 0.07)
        diff = np.mean(
            [np.minimum(g[:, middle - h], g[:, middle + h]) - g[:, middle] for h in (6, 9, 12)], axis=0
        )
        best = (-1.0, 0.0, 0.0)
        for slope in np.linspace(-0.34, 0.34, 9):
            near = (depth > 0.927) & (depth < 1.038)
            ix = np.rint((depth - 0.977) * slope / 0.005).astype(int)
            for j in np.flatnonzero(abs(cross[middle]) < 0.036):
                idx = ix + j
                if idx[near].min() < 0 or idx[near].max() >= len(middle):
                    continue
                signal = diff[near, idx[near]]
                if np.median(diff[depth < 0.86, j]) > 6.0:
                    continue
                strength = np.percentile(signal, 27)
                if np.median(signal) < 12:
                    continue
                best = max(best, (float(strength), float(slope), float(cross[middle[j]])))
        scores.append(best)
    first, other = scores if scores[0] > scores[1] else scores[::-1]
    if first[0] < 9 or first[0] < 2.5 * max(1.0, other[0]):
        return
    bearing = np.rad2deg(angle) + (180 if scores[1] > scores[0] else 0)
    return dict(
        bearing=float(bearing),
        relief=round(first[0], 2),
        other=round(max(0.0, other[0]), 2),
        incline=round(first[1], 3),
        position=round(first[2], 3),
    )


S = 120


def plane(image, found):
    # Local x is along the meter's screen, not along the switch.
    theta = np.deg2rad(found["theta"])
    a = np.asarray([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]) * found["r"] / S
    m = np.column_stack((a, found["mid"] - a @ np.array([2 * S, 2 * S])))
    return cv2.warpAffine(
        image, m, (4 * S, round(4.36 * S)), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    ), m


def dots(gray, angle):
    """The selected position and the two neighbours must be visible."""
    center = np.array([2 * S, 2 * S])
    strip = gray[round(0.62 * S) : round(3.38 * S), round(0.62 * S) : round(3.38 * S)]
    cut = np.mean(np.percentile(strip, [5, 88]))
    for threshold in (cut, cut * 0.92, cut * 1.1):
        circles = []
        for c in cv2.findContours(np.uint8(gray > threshold), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[
            0
        ]:
            x, y, w, h = cv2.boundingRect(c)
            v = np.array([x + w * 0.5, y + h * 0.5]) - center
            if not (
                1.10 < sl.norm(v) / S < 1.37
                and 0.042 * S < min(w, h) <= max(w, h) < 0.135 * S
                and 0.74 < w / h < 1.33
                and 0.49 < cv2.contourArea(c) / (w * h) < 0.93
            ):
                continue
            circles.append((sl.angle(v), v + center, sl.norm(v) / S))
        if len(circles) < 8:
            continue
        chosen = [u for u in circles if sl.distance(u[0], angle) < 3.4]
        if len(chosen) != 1:
            continue
        a, pos, radial = chosen[0]
        others = [v for v in circles if abs(v[2] - radial) < 0.125 and sl.distance(v[0], a) > 5]
        pitch = [(v[0] - a + 180) % 360 - 180 for v in others]
        if len(pitch) < 7 or not min(pitch) < 0 < max(pitch):
            continue
        left = -max(i for i in pitch if i < 0)
        right = min(i for i in pitch if i > 0)
        if not 9 < min(left, right) <= max(left, right) < 34 or abs(left / right - 1) > 0.2:
            continue
        return dict(xy=pos, angle=a, pitch=0.5 * (left + right), count=len(pitch) + 1)


def printed_groups(gray, roi, invert=False):
    """Gather 2-4 digits and their adjacent symbol, excluding AC/DC strokes."""
    l, t, u, v = np.int32(np.clip(np.asarray(roi).round(), 0, [*gray.shape[::-1], *gray.shape[::-1]]))
    if min(u - l, v - t) < 9:
        return []
    tile = gray[t:v, l:u]
    if invert:
        tile = 255 - tile
    b = cv2.threshold(tile, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    chars = sorted(
        [
            (int(x + l), int(y + t), int(w), int(h))
            for x, y, w, h, n in cv2.connectedComponentsWithStats(b)[2][1:]
            if 0 < x < x + w < u - l
            and 0 < y < y + h < v - t
            and 6 <= h <= 24
            and 0.20 * h < w < 1.31 * h
            and n > 0.15 * h * w
        ]
    )
    groups = []
    for x, y, w, h in chars:
        q = next(
            (
                o
                for o in groups
                if 0 <= x - o[2] < 0.47 * h
                and abs((o[3] + o[1]) / 2 - (y + h / 2)) < 0.23 * h
                and 0.72 < (o[3] - o[1]) / h < 1.36
            ),
            None,
        )
        if q:
            q[1] = min(q[1], y)
            q[2] = x + w
            q[3] = max(q[3], y + h)
            q[4] += 1
        else:
            groups.append([x, y, x + w, y + h, 1])
    return [q[:4] for q in groups if 3 <= q[4] <= 5]


def rated(reader, gray, box):
    l, t, r, b = box
    votes = []
    for pad in (1, 2, 3):
        if reader._over_budget():
            return
        tile = gray[max(0, t - pad) : b + pad, max(0, l - pad) : r + pad]
        s = 46 / tile.shape[0]
        patch = cv2.resize(tile, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        for v in (patch, 255 - patch):
            hits = reader.pointer.ocr.recognize(v, detail=1, paragraph=False)
            if len(hits) != 1:
                continue
            _, text, conf = hits[0]
            text = text.upper().replace(" ", "")
            if conf >= 0.63 and re.fullmatch("[1-9][0-9]{0,2}A", text):
                votes.append((text, pad, conf))
    if (
        len({n for n, d, c in votes}) == 1
        and len({d for n, d, c in votes}) >= 2
        and max(c for n, d, c in votes) > 0.9
    ):
        return votes[0][0][:-1]


def wired(tile, box):
    """Require a red lead emerging from a metal socket by this caption."""
    l, t, r, b = box
    y0 = max(0, int(t - 0.68 * S))
    x0 = int(r + 0.10 * S)
    roi = tile[y0 : y0 + round(1.45 * S), x0 : x0 + round(1.16 * S)]
    if min(roi.shape[:2]) < 0.46 * S:
        return
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    red = (s > 105) & ((h < 11) | (h > 163)) & (v > 95)
    sel = np.uint8(red)
    for x, y, w, h, n in cv2.connectedComponentsWithStats(sel)[2][1:]:
        if n < 0.021 * S * S or min(w, h) < 0.22 * S or n < 0.19 * h * w:
            continue
        # A cable exits the centre at an angle. Confirm a socket rim as
        # well as a continuous strip of red insulation in its vicinity.
        iy, ix = np.where(red)
        if len(ix) < 20:
            continue
        circles = cv2.HoughCircles(
            cv2.GaussianBlur(g, (5, 5), 1.15),
            cv2.HOUGH_GRADIENT,
            1.15,
            0.28 * S,
            param1=90,
            param2=16,
            minRadius=int(0.13 * S),
            maxRadius=int(0.35 * S),
        )
        if circles is None:
            continue
        for cx, cy, r0 in circles[0]:
            px = (cx + x0 - l) / S
            py = (cy + y0 - t) / S
            if not (0.36 < px < 1.35 and -0.52 < py < 0.11):
                continue
            if not 0.18 * S < r0 < 0.345 * S:
                continue
            if not (abs(x - cx) < 0.23 * S and 0.08 * S < y - cy < 0.52 * S):
                continue
            if np.quantile(np.hypot(ix - cx, iy - cy), 0.06) > 0.53 * S:
                continue
            return [float(cx + x0), float(cy + y0)]


def wired_rating(reader, tile, gray, rects):
    """Read the jack caption with DC/AC suffix in place for short printing."""
    for b in rects:
        socket = wired(tile, b)
        if not socket:
            continue
        number = rated(reader, gray, b)
        if not number:
            l, t, u, v = b
            h = v - t
            words = []
            for margin in (0.28, 0.45, 0.6):
                if reader._over_budget():
                    return
                tile0 = gray[
                    max(0, t - int(margin * h)) : v + int(0.25 * h),
                    max(0, l - int(0.3 * h)) : u + int(2.67 * h),
                ]
                s = 52 / tile0.shape[0]
                sub = cv2.resize(tile0, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
                for view in (sub, 255 - sub):
                    hits = reader.pointer.ocr.recognize(view, detail=1, paragraph=False)
                    if len(hits) != 1:
                        continue
                    _, text, confidence = hits[0]
                    m = re.fullmatch(r"([1-9][0-9]{0,2})A(?:AC|DC)", text.upper().replace(" ", ""))
                    if m and confidence > 0.57:
                        words.append((m[1], margin))
            if len({m for m, d in words}) == 1 and len({d for m, d in words}) >= 2:
                number = words[0][0]
        if number:
            yield number, socket, b


def current(reader, image, p, found, bar):
    if (
        not bar
        or reader._over_budget()
        or not live_reading(p)
        or p.get("unit")
        or not p.get("text")
        or p.get("unit_conflict")
        or p.get("observed_unit")
        or p.get("alarm")
        or p.get("acceptance_passed")
        or p.get("station_id")
        or found["r"] < 72
        or abs(found["theta"]) > 26
        or found["center"] < 4.0
        or bar[2] < 7
        or not (reader.root / "models/ocr/english_g2.pth").is_file()
    ):
        return
    words = sl.summarize_ring(found)
    if len(words) < 9:
        return
    notch = short_groove(image, found["mid"], found["r"], float(bar[0]))
    if not notch:
        return
    bearing = notch["bearing"]
    if sl.distance(bearing, sl.angle(found["axis"])) > 5.0:
        return
    a = (bearing - found["theta"] + 180) % 360 - 180
    if not -15 < a < 57:
        return
    nearby = [
        q
        for q in words
        if 6 < sl.distance(bearing, q["angle"]) < 48
        and q.get("symbol_text") == "A"
        and q.get("support", 0) >= 5
        and q.get("symbol_conf", 0) > 0.58
    ]
    if len(nearby) < 2:
        return
    tile, m = plane(image, found)
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    d = dots(gray, a)
    if d is None or reader._over_budget():
        return
    u, v = d["xy"]
    labels = printed_groups(gray, [u + 2, v - 0.21 * S, u + 0.64 * S, v + 0.18 * S])
    labels = [b for b in labels if abs(0.5 * (b[1] + b[3]) - v) < 0.15 * S and b[0] - u < 0.22 * S]
    if len(labels) != 1:
        return
    number = rated(reader, gray, labels[0])
    if not number or not sl.compatible(p, number, "", "A"):
        return
    contacts = printed_groups(gray, [u - 0.89 * S, v + 0.38 * S, u + 0.25 * S, v + 1.07 * S], True)
    matching = list(wired_rating(reader, tile, gray, contacts))
    if len(matching) != 1 or matching[0][0] != number or reader._over_budget():
        return
    _, socket, box = matching[0]
    wh = np.array(image.shape[1::-1])

    def point(q):
        return ((m @ np.r_[q, 1]) / wh).tolist()

    def bounds(q):
        l, t, u, v = q
        pts = np.stack([point(a) for a in ((l, t), (l, v), (u, t), (u, v))])
        return np.r_[pts.min(0), pts.max(0)].tolist()

    if not np.all((np.array(point(socket)) > 0) & (np.array(point(socket)) < 1)):
        return
    details = dict(
        position=notch,
        center=(found["mid"] / wh).tolist(),
        detent=point(d["xy"]),
        pitch_deg=round(d["pitch"], 2),
        rating=number,
        positive_input=bounds(box),
        socket=point(socket),
        neighbouring_current_marks=len(nearby),
    )
    from .field_review import publish_unit

    return publish_unit(p, "A", "switch_and_occupied_ampere_input", bounds(labels[0]), details)
