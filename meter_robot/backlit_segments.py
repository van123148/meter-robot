"""Cross-check a complete blue-backlit row without a separate foreground colour.

Some panels show white bars on coloured glass. Use local white levels on
the rectified row only, excluding detached icons and neighbouring fields.
Require a physical point and independent evidence from both text readers.
"""

from collections import Counter
import cv2
import numpy as np

from . import emitting_rows as er, led_scene_recovery as ls
from .measurement_units import inspection_result


def decode(tile, width):
    b, g, r = cv2.split(tile.astype("f"))
    body = (slice(15, 89), slice(23, 23 + width))
    halo = (b > r + 48) & (b > 154) & (b > g + 23)
    ink = np.minimum(np.minimum(r, g), b)
    core = ink[body]
    peak = np.percentile(core, 96)
    if (
        halo[body].mean() < 0.28
        or not 0.049 < np.mean(core > 151) < 0.43
        or peak < 183
        or np.median(core) > 0.49 * peak
    ):
        return
    reads = Counter()
    locations = []
    for threshold in (0.58, 0.68, 0.78, 0.87):
        mask = np.uint8(ink > peak * threshold)
        _, ids, stats, centers = cv2.connectedComponentsWithStats(mask)
        # Use complete connected components. Do not chop off the first or
        # last cell or a minus sign at the horizontal edges of the box.
        for j, (x, y, w, h, n) in enumerate(stats[1:], 1):
            if y + h < 15 or y > 89:
                mask[ids == j] = 0
        parts = ls.mask_parts(mask, 1.0, 0.5)
        if not parts or len(parts[1]) != 1:
            continue
        x, y, u, v = parts[2]
        if not (
            45 <= v <= 88
            and 0.70 * width < u < 1.17 * width
            and abs(x + u * 0.5 - 23 - width * 0.5) < 0.15 * width
            and abs(y + v * 0.5 - 52) < 13
            and min(x, mask.shape[1] - x - u) >= 5
        ):
            continue
        # Exclude a horizontal sign detached from the digit run. No
        # positive interpretation is allowed when a sign might be present.
        if any(
            0.12 * v < w < 0.58 * v
            and 0.025 * v < h < 0.20 * v
            and w > 1.65 * h
            and cx < x + 0.29 * v
            and y + 0.28 * v < cy < y + 0.71 * v
            for (_, _, w, h, _), (cx, cy) in zip(stats[1:], centers[1:])
        ):
            continue
        votes = Counter(ls.decode_segments(*parts, sh) for sh in np.arange(-0.44, 0.49, 0.05))
        votes.pop(None, None)
        if len(votes) > 1:
            return
        if not votes:
            continue
        word, n = votes.most_common(1)[0]
        if n >= 3 and "." in word:
            reads[word] += 1
            locations.append(list(parts[1][0]))
    if len(reads) != 1:
        return
    word, count = reads.most_common(1)[0]
    if count >= 3 and np.max(np.ptp(locations, axis=0)) < 2.7:
        return word, count, np.mean(locations, axis=0)


def outside_row(image, matrix, width):
    """Look one cell beyond both edges in the same backlight.

    A tight proposal on a leading 1 can start more than one cell away
    from the sign. A trailing 1 is often disjoint from the decimal group.
    Only inspect components connected by a strip of blue glass.
    """
    projection = matrix.copy()
    projection[0] += 105 * projection[2]
    tile = cv2.warpPerspective(image, projection, (width + 304, 148), flags=cv2.INTER_LINEAR)
    b, g, r = cv2.split(tile.astype("f"))
    lit = np.minimum(np.minimum(r, g), b)
    left, right = 152, 152 + width
    peak = np.percentile(lit[37:111, left:right], 96)
    mask = np.uint8(lit > max(116.0, 0.61 * peak))
    halo = (b > 149) & (b > r + 42) & (b > g + 19)
    screen = np.mean(halo[41:107] | (mask[41:107] > 0), axis=0)
    flags = []
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    for (x, y, w, h, n), (cx, cy) in zip(stats[1:], centers[1:]):
        if n < 16 or y + h < 45 or y > 105 or y < 26 or y + h > 124 or w > 72:
            continue
        if x + w <= left - 5:
            corridor = screen[x + w : left]
            side = "left"
        elif x >= right + 5:
            corridor = screen[right:x]
            side = "right"
        else:
            continue
        if len(corridor) > 108 or np.mean(corridor > 0.59) < 0.80:
            continue
        if (
            side == "left"
            and 8 <= w <= 44
            and 2 <= h <= 15
            and 1.52 * h < w
            and abs(cy - 74) < 15
            and n > 0.39 * h * w
            and cx > left - 107
        ):
            flags.append(("minus", int(x - left), int(x + w - left), int(y), int(y + h), int(n)))
        elif (h >= 12 and n >= 38) or (w > 9 and h > 3 and n > 27):
            flags.append((side, int(x - left), int(x + w - left), int(y), int(y + h), int(n)))
    return flags


def expanded_detection(image, d, m, width, marks):
    """Rectify a wider row for OCR when both ends of the crop are visible."""
    l = min(0, min(z[1] for z in marks))
    r = max(width, max(z[2] for z in marks))
    q = np.float32([[l, 0], [r, 0], [r, 74], [l, 74]]) + [47.0, 37.0]
    poly = cv2.perspectiveTransform(np.float32([q]), np.linalg.inv(m))[0]
    if np.any(poly < 0) or np.any(poly >= image.shape[1::-1]):
        return
    return dict(d, width=d["width"] * (r - l) / width, poly=poly, expanded=True)


def observed(image, d):
    if d.get("height", 0) < 27 or d.get("conf", 0) < 0.57 or not 0.9 < d["width"] / d["height"] < 6.0:
        return
    if np.any(d["poly"] < 0) or np.any(d["poly"] >= image.shape[1::-1]):
        return
    plane, width, m = er.map_tile(image, d)
    b, g, r = cv2.mean(plane[37:111, 47 : 47 + width])[:3]
    if b < 140 or b - r < 29 or b - g < 7:
        return
    marks = outside_row(image, m, width)
    expanded = d
    negative = False
    if marks:
        expanded = expanded_detection(image, d, m, width, marks)
        if not expanded:
            return
        sides = {z[0] for z in marks}
        if sides == {"minus"} and len(marks) == 1:
            _, l, r, top, bottom, n = marks[0]
            if not (
                9 <= r - l <= 38
                and 3 <= bottom - top <= 13
                and r - l > 1.85 * (bottom - top)
                and n > 0.52 * (r - l) * (bottom - top)
                and abs(0.5 * (bottom + top) - 74) < 10
            ):
                return
            negative = True
        else:
            # A separated 1 must cover most of a cell from top to bottom.
            # Re-read the full row rather than appending a digit to a guess.
            if len(sides) > 1 or "minus" in sides or len(marks) > 5:
                return
            if min(z[3] for z in marks) > 57 or max(z[4] for z in marks) < 91:
                return
            plane, width, m = er.map_tile(image, expanded)
            if outside_row(image, m, width):
                return
    tile = plane[22:126, 24 : 47 + width + 23]
    found = decode(tile, width)
    if not found:
        return
    word, n, dot = found
    if negative:
        # The horizontal mark must still be present after resampling, and
        # the signed string must also be found by both learned readers.
        _, new_width, mat = er.map_tile(image, expanded)
        if outside_row(image, mat, new_width):
            return
        word = "-" + word
    elif marks and not (word.startswith("1") if "left" in sides else word.endswith("1")):
        return
    pt = cv2.perspectiveTransform(np.float32([[dot + [24, 22]]]), np.linalg.inv(m))[0, 0]
    if np.min(pt) < 0 or np.max(pt / image.shape[1::-1]) >= 1:
        return
    return expanded, word, n, pt


def physical(image, d):
    hit = observed(image, d)
    return hit[1:] if hit else None


def read(image, groups, models, expired):
    """Never choose one of multiple successful displays."""
    from . import field_rows as ff

    if models is None or expired():
        return
    verified = []
    for group in groups[:8]:
        if expired():
            return
        if len(group) < 2 or group[0]["conf"] < 0.71:
            continue
        hits = []
        for j, d in enumerate(group[:7]):
            if expired():
                return
            hit = observed(image, d)
            if hit:
                hits.append((j, *hit))
        if len({d["resolution"] for _, d, *t in hits}) < 2 or len({q[2] for q in hits}) != 1:
            continue
        j, first, word, _, pt = hits[0]
        if any(np.linalg.norm(q[4] - pt) > 0.061 * first["height"] for q in hits):
            continue
        votes = ff.read_votes(image, [d for _, d, *t in hits], models[1:], expired)
        distinct = set()
        methods = Counter()
        consistent = Counter()
        for pos, items in enumerate(votes):
            for alt, score, network, _, _ in items:
                if alt == word:
                    methods[network] += 1
                    if score > 0.81:
                        distinct.add(pos)
                elif score > 0.87 and len(alt) >= len(word) - 1:
                    consistent[alt] += 1
        if (
            expired()
            or len(distinct) < 2
            or methods["raw"] < 1
            or methods["ink"] < 2
            or methods["segments"] < 4
        ):
            continue
        longer = [s for s, v in consistent.items() if len(s) > len(word) and v >= 2]
        if longer or max(consistent.values(), default=0) > sum(methods.values()) * 0.6:
            continue
        box = er.bounds(first["poly"], image.shape[1::-1])
        point = (np.mean([q[4] for q in hits], axis=0) / image.shape[1::-1]).tolist()
        verified.append(
            inspection_result(
                dict(
                    kind="digital",
                    status="candidate",
                    value=float(word),
                    text=word,
                    unit=None,
                    quantity=None,
                    reading_basis="numeric_only",
                    estimate_only=True,
                    experimental=True,
                    acceptance_passed=False,
                    alarm=None,
                    confidence=None,
                    confidence_calibrated=False,
                    read_path="backlit_segment_pattern",
                    instrument_type="digital_meter",
                    bbox=box,
                    screen_bbox=box,
                    object_detection="illuminated_quadrilateral",
                    display_corners=(first["poly"] / image.shape[1::-1]).tolist(),
                    sequence_checks=dict(
                        views=len(hits),
                        expanded_views=sum(bool(v[1].get("expanded")) for v in hits),
                        minimum_thresholds=min(q[3] for q in hits),
                        decimal_point=point,
                        ocr_support=dict(methods),
                    ),
                )
            )
        )
    if len(verified) == 1 and not expired():
        return verified[0]
