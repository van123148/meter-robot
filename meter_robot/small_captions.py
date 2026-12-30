"""Very small fixed panel labels, linked to an already verified luminous row."""

from collections import defaultdict
import cv2
import numpy as np

from . import emitting_rows as er

# A single V or A above/below the glass may be a cursor. In this position
# require either a long unit word or an attached range with separators.
WORDS = frozenset(
    (
        "VOLTMETER",
        "VOLTAGE",
        "VOLTS",
        "AMMETER",
        "AMPERES",
        "MILLIAMPERES",
        "MILLIVOLTS",
        "MICROAMPERES",
    )
)


def range_before(patch, rect):
    """Detect a pair of printed numbers with a separator, not a prefix or an arrow."""
    x, y, r, b = map(int, rect)
    h = b - y
    if x < 5 * h or h < 9:
        return False
    strip = cv2.cvtColor(patch[y:b, x - 5 * h : r], cv2.COLOR_BGR2GRAY)
    low, high = np.percentile(strip, [3, 85])
    if high - low < 59:
        return False
    ink = np.uint8(strip < (low + high) * 0.5)
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    parts = sorted(
        (
            (left / h - 5, (left + w) / h - 5, height / h, area / h**2)
            for left, top, w, height, area in stats
            if area > 0.041 * h * h and left + w < 4.91 * h
        ),
        reverse=True,
    )
    if len(parts) < 3:
        return False
    # The last character should have the proportions of a digit and
    # extend to the cap height, unlike a detached 'm' before A or V.
    a, b, height, area = parts[0]
    if not (-1.16 < b < -0.1 and 0.24 < b - a < 0.96 and height >= 0.84 and area > 0.17):
        return False
    for i, (_, end, s, _) in enumerate(parts[1:-1], 1):
        if end >= a or s > 0.47:
            continue
        return any(
            z > 0.72 and size > 0.20 and 0.32 < right - left < 1.36
            for left, right, z, size in parts[i + 1 :]
        )
    return False


def observations(image, d, folder, expired):
    from .field_rows import aligned_words, printed

    patch, matrix, entries = aligned_words(image, d)
    possible = [
        (rect, side, mask)
        for rect, side, mask in entries
        if side != "right" and 9 <= mask.shape[0] <= 30
    ]
    if not possible or expired():
        return
    words = printed(patch, [er.lt.pose(t[0]) for t in possible], folder, expired)
    for index, unit, models, score, token in words:
        if models != 3:
            continue
        rect, side, mask = possible[index]
        h, w = mask.shape
        if token in WORDS:
            if not 2.7 < w / h < 10.7 or score < 0.93:
                continue
        elif token in ("A", "V"):
            glyph, similarity, *_ = er.letter(mask)
            if (
                glyph != token
                or similarity < 0.70
                or not 0.47 < w / h < 1.55
                or not range_before(patch, rect)
            ):
                continue
        else:
            continue
        x, y, r, b = rect
        box = cv2.perspectiveTransform(
            np.float32([[[x, y], [r, y], [r, b], [x, b]]]), np.linalg.inv(matrix)
        )[0]
        if not er.valid(2.0 * box, True) or np.min(box) < 0 or np.max(box / image.shape[1::-1]) > 1.0:
            continue
        yield unit, side, score, token, er.bounds(box, image.shape[1::-1])


def consensus(observed):
    from .instrument_scene import same

    groups = defaultdict(list)
    for j, res, (unit, side, score, word, box) in observed:
        groups[unit, side].append((j, res, score, word, box))
    choices = []
    if len({u for u, s in groups}) != 1:
        return
    for (unit, side), hits in groups.items():
        for best in sorted(hits, key=lambda t: -t[2]):
            support = {}
            for row in hits:
                if same(row[-1], best[-1]) and (row[0] not in support or support[row[0]][2] < row[2]):
                    support[row[0]] = row
            if len(support) < 4 or len({r[1] for r in support.values()}) < 3:
                continue
            scores = [r[2] for r in support.values()]
            average = float(np.mean(scores))
            # A label which is stable across many different detector scales
            # need not rely on a single extreme confidence from one crop.
            spread = float(np.quantile(scores, 0.25))
            stable = len(scores) >= 5 and len({r[1] for r in support.values()}) >= 4 and spread >= 0.87
            if average < 0.91 or (best[2] < 0.95 and not stable):
                continue
            if len(best[3]) > 1 and average < 0.955:
                continue
            choices.append(
                dict(
                    unit=unit,
                    unit_bbox=best[-1],
                    unit_evidence="small_fixed_caption",
                    unit_checks=dict(
                        position=side,
                        views=len(support),
                        models=3,
                        score=round(average, 5),
                        glyph=best[3],
                        range_print=len(best[3]) == 1,
                    ),
                )
            )
            break
    if choices:
        return max(choices, key=lambda t: t["unit_checks"]["views"])


def recover(image, group, folder, expired):
    if len(group) < 4 or not 9 <= group[0]["height"] <= 32 or group[0]["conf"] < 0.65:
        return
    observed = []
    for j, d in enumerate(group[:11]):
        if expired():
            return
        for row in observations(image, d, folder, expired):
            observed.append((j, d.get("resolution"), row))
    if not expired():
        return consensus(observed)


def attach(image, rows, groups, folder, expired):
    """Only decorate one isolated row. Never choose a row or change a value."""
    from .field_rows import protected
    from .instrument_scene import location, same
    from .measurement_units import inspection_result, live_reading

    for i, r in enumerate(rows):
        if expired():
            return
        if (
            r.get("kind") != "digital"
            or not live_reading(r)
            or protected(r)
            or r.get("object_detection")
            not in ("illuminated_quadrilateral", "illuminated_window", "independent_screen")
        ):
            continue
        box = location(r)
        if box is None:
            continue
        matching = [g for g in groups if g and same(box, er.bounds(g[0]["poly"], image.shape[1::-1]))]
        if len(matching) != 1:
            continue
        group = matching[0]
        if not (9 <= group[0]["height"] <= 32) or len(group) < 4:
            continue
        if any(j != i and same(box, location(other)) for j, other in enumerate(rows)):
            continue
        unit = recover(image, group, folder, expired)
        if not unit:
            continue
        mark = np.array(unit["unit_bbox"])

        # A neighbouring display can be nearer to the label than our own row.
        def gap(b):
            return np.linalg.norm(
                (mark[:2] + mark[2:] - np.array(b[:2]) - np.array(b[2:])) * image.shape[1::-1]
            )

        if any(
            j != i and location(q) is not None and gap(location(q)) < 1.45 * gap(box)
            for j, q in enumerate(rows)
        ):
            continue
        rows[i] = inspection_result(dict(r, **unit))
