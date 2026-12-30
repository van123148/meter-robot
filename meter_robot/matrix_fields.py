"""Read multiple numeric fields on one illuminated 5-by-7 character LCD.

A geometric fallback for unassigned scenes. Discover the cell pitch from
the foreground. Never infer the decimal position, sign or unit from a range.
"""
import re

import cv2
import numpy as np

from .instrument_scene import publish
from .measurement_units import UNIT_QUANTITY

# Rows of five binary electrodes, most significant bit on the left.
_DRAW = {
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31),
    "3": (31, 2, 4, 2, 1, 17, 14),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (6, 8, 16, 30, 17, 17, 14),
    "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 2, 12),
    ".": (0, 0, 0, 0, 0, 12, 12),
    "-": (0, 0, 0, 31, 0, 0, 0),
    ":": (0, 12, 12, 0, 12, 12, 0),
    "+": (0, 4, 4, 31, 4, 4, 0),
    "V": (17, 17, 17, 17, 17, 10, 4),
    "W": (17, 17, 17, 21, 21, 21, 10),
    "A": (14, 17, 17, 17, 31, 17, 17),
    "H": (17, 17, 17, 31, 17, 17, 17),
    "h": (16, 16, 22, 25, 17, 17, 17),
    "z": (0, 0, 31, 2, 4, 8, 31),
    "m": (0, 0, 26, 21, 21, 17, 17),
    "S": (15, 16, 16, 14, 1, 1, 30),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "D": (30, 17, 17, 17, 17, 17, 30),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "X": (17, 17, 10, 4, 10, 17, 17),
    "I": (14, 4, 4, 4, 4, 4, 14),
    "N": (17, 17, 25, 21, 19, 17, 17),
}
_ALT = [
    ("0", (14, 17, 17, 17, 17, 17, 14)),
    ("1", (4, 12, 4, 4, 4, 4, 31)),
    ("2", (14, 17, 1, 6, 8, 16, 31)),
    ("3", (30, 1, 1, 14, 1, 1, 30)),
    ("6", (14, 16, 16, 30, 17, 17, 14)),
    ("7", (31, 1, 2, 4, 8, 16, 16)),
    ("9", (14, 17, 17, 15, 1, 1, 14)),
    ("V", (17, 17, 17, 17, 10, 10, 4)),
    ("W", (17, 17, 17, 17, 21, 21, 10)),
    ("A", (14, 17, 17, 31, 17, 17, 17)),
    (".", (0, 0, 0, 0, 0, 6, 6)),
    (".", (0, 0, 0, 0, 0, 0, 4)),
    (":", (0, 6, 6, 0, 6, 6, 0)),
    ("h", (16, 16, 30, 17, 17, 17, 17)),
]
_ALPHABET = list(_DRAW.items()) + _ALT
_NAMES = np.asarray([name for name, _ in _ALPHABET])
_BITS = ((np.asarray([rows for _, rows in _ALPHABET])[:, :, None] >>
          np.arange(4, -1, -1)) & 1).astype(np.float32)


def landscape_corners(pts):
    """Order cyclic corners by the physical long edges of a wide screen."""
    sides = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    if sides[::2].sum() < sides[1::2].sum():
        pts = np.roll(pts, -1, axis=0)
    if pts[:2, 1].mean() > pts[2:, 1].mean():
        pts = np.roll(pts, 2, axis=0)
    return pts[[1, 0, 3, 2]] if pts[0, 0] > pts[1, 0] else pts


def panels(image):
    h, w = image.shape[:2]
    scale = min(1., 1000. / max(h, w))
    thumb = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hue, sat, val = cv2.split(cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV))
    for blue, hue_ok in ((True, (hue >= 82) & (hue <= 131)),
                         (False, (hue >= 20) & (hue <= 79))):
        m = np.uint8(hue_ok & (sat > 74) & (val > 78))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        edges, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(edges, key=cv2.contourArea, reverse=True)[:4]:
            size = cv2.contourArea(c)
            if size < .012 * m.size:
                continue
            q = cv2.approxPolyDP(c, .022 * cv2.arcLength(c, True), True)
            if len(q) != 4 or not cv2.isContourConvex(q):
                continue
            pts = landscape_corners(q[:, 0].astype(np.float32) / scale)
            lengths = np.linalg.norm(np.roll(pts, 1, axis=0) - pts, axis=1)
            if min(lengths) < 45 or not 1.55 < sum(lengths[1::2]) / sum(lengths[::2]) < 5.7:
                continue
            if np.max(lengths / np.roll(lengths, 2)) > 1.42:
                continue
            width = int(np.clip(np.mean(lengths[1::2]), 420, 960))
            height = round(width * sum(lengths[::2]) / sum(lengths[1::2]))
            dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
            matrix = cv2.getPerspectiveTransform(pts, dst)
            view = cv2.warpPerspective(image, matrix, (width, height))
            yield view, np.linalg.inv(matrix), blue


def bands(line):
    spans = np.flatnonzero(np.diff(np.r_[0, line.astype(np.int8), 0]))
    return spans.reshape(-1, 2)


def foreground(view, blue):
    raw = (cv2.addWeighted(view[:, :, 2], .6, view[:, :, 1], .4, 0)
           if blue else 255 - view[:, :, 1])
    h, w = raw.shape
    out = raw.copy()
    out[:round(h*.055)] = out[-round(h*.055):] = 0
    out[:, :round(w*.024)] = out[:, -round(w*.024):] = 0
    base, peak = np.percentile(out, [56, 98.5])
    if peak - base < 42:
        return
    return np.clip((out.astype(np.float32) - base) / (peak - base), 0., 1.)


def lines(layer, cut):
    h, w = layer.shape
    active = np.uint8((layer > cut).sum(axis=1) > .012 * w)
    active = cv2.morphologyEx(active[:, None], cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
    return [(int(y), int(b)) for y, b in bands(active[:, 0]) if .068 * h <= b - y <= .425 * h]


def alignments(layer, cuts):
    """Share each deskewed image while retaining a separate optimum per cut."""
    h, w = layer.shape
    best = {}
    for shift in np.linspace(-.1, .1, 25):
        m = np.float32([[1, 0, 0], [shift * h / w, 1, -shift * h / 2]])
        turned = cv2.warpAffine(layer, m, (w, h))
        for cut in cuts:
            spans = lines(turned, cut)
            if not 2 <= len(spans) <= 5:
                continue
            heights = [b - y for y, b in spans]
            if min(heights) < .74 * max(heights):
                continue
            score = sum(heights) + abs(shift) * h * .1
            if cut not in best or score < best[cut][0]:
                best[cut] = score, turned, spans, cv2.invertAffineTransform(m)
    return best


def alignment(layer, cut, *, prepared=None):
    """Return a single threshold fit, optionally reusing this frame's deskew pass."""
    if prepared is None:
        prepared = alignments(layer, (cut,))
    return prepared.get(cut)


def pitch_fit(layer, y, b, cut):
    """Align empty inter-character columns, checking periodicity over a whole row."""
    weights = np.maximum(layer[y:b] - cut * .65, 0).sum(axis=0)
    width = layer.shape[1]
    height = b - y
    if weights.max() < height * .16:
        return
    x = np.arange(width, dtype=np.float32) + .5
    pitch = np.linspace(max(.65 * height, width / 44), min(1.14 * height, width / 6), 160)
    if pitch[0] >= pitch[-1]:
        return
    # Correlate with a narrow, periodic blank column. Phase and pitch are free.
    ph = np.arange(30, dtype=np.float32) / 30
    eff = np.clip(weights / (.26 * height), 0, 1)
    span = np.flatnonzero(eff > .12)
    if len(span) < 4 or span[-1] - span[0] < height * 3:
        return
    centers = ph[:, None] * pitch[None, :]
    steps = np.arange(int(width / pitch.min()) + 1)
    gaps = centers[:, :, None] + pitch[None, :, None] * steps
    a = np.arange(width)
    costs = np.zeros_like(centers)
    for delta in (-.052, 0., .052):
        g = gaps + delta * pitch[None, :, None]
        val = np.interp(g, a + .5, eff, left=0, right=0)
        costs += np.sum(val, axis=2)
    support = sum(np.interp(gaps + d * pitch[None, :, None], x, eff, left=0, right=0).sum(axis=2)
                  for d in (.162, .833))
    objective = (costs - .25 * support) * pitch[None, :]
    i, j = np.unravel_index(objective.argmin(), objective.shape)
    step = float(pitch[j])
    first = float(centers[i, j])
    if first > step * .5:
        first -= step
    return np.arange(first, width - .38 * step, step), step


def transcribe(layer, y, b, starts, step, cut):
    # Resample inside each electrode, allowing for small baseline and pitch errors.
    grid = starts[:, None] + step * np.arange(1, 6)[None, :] / 6.
    dx, dy = np.meshgrid(np.arange(-4, 5) * .05, np.arange(-2, 3) * .04)
    dy = dy.reshape(-1, 1)
    rows = y + (dy + (np.arange(7)[None, :] + .5) / 7.) * (b - y)
    shape = (len(rows), len(grid), 7, 5)
    xx = np.broadcast_to(grid[None, :, None, :] + step * dx.reshape(-1, 1, 1, 1), shape).astype('f') - .5
    yy = np.broadcast_to(rows[:, None, :, None], shape).astype('f') - .5
    cells = cv2.remap(layer, xx.reshape(-1, 5), yy.reshape(-1, 5), cv2.INTER_LINEAR).reshape(shape)
    binary = cells > cut
    # Require ink at the centre of the active electrodes; glare, grid lines
    # and a noisy blank cell are not digits.
    # Off-centre samples cannot win by sliding most of a stroke into empty space.
    bias = 1.3 * np.abs(dx.flatten()) / .2 + 1.1 * np.abs(dy.flatten()) / .08
    dist = np.count_nonzero(binary[:, :, None] != _BITS[None, None, :], axis=(3, 4)) + bias[:, None, None]
    # A sparse symbol cannot be chosen by shifting an upright out of the patch.
    central = binary[len(binary) // 2]
    dense = np.count_nonzero(central[:, :5], axis=(1, 2)) > 2
    dist[:, dense, :] += (_NAMES == ".")[None, None, :] * 20
    dist += np.minimum(1, np.maximum(0, binary.sum(axis=(2, 3)).max(axis=0)[None, :] -
                        binary.sum(axis=(2, 3)) - 3))[:, :, None] * 2
    scores = np.min(dist, axis=0)
    best = scores.argmin(axis=1)
    out = []
    for j, idx in enumerate(best):
        d, name = int(scores[j, idx]), str(_NAMES[idx])
        second = int(scores[j, _NAMES != name].min())
        active = binary[:, j].sum(axis=(1, 2))
        if central[j].sum() == 0 and active.max() <= 6:
            name = " "
        elif name == ".":
            if d > 2 or active.max() > 9 or active.max() < 1 or central[j, :5].sum() > 1:
                name = "?"
        elif d > 3 or second - d < 2:
            name = "?"
        out.append(name)
    return "".join(out)


def decode_view(view, blue):
    layer = foreground(view, blue)
    if layer is None:
        return []
    votes = []
    cuts = (.39, .46, .52, .58)
    best = alignments(layer, cuts)
    for cut in cuts:
        aligned = alignment(layer, cut, prepared=best)
        if aligned is None:
            continue
        _, image, spans, reverse = aligned
        for index, (y, b) in enumerate(spans):
            fit = pitch_fit(image, y, b, cut)
            if fit is None:
                # A short title (e.g. SET) often has too few glyphs to fit
                # a periodic row. It is not evidence for a live display.
                if index == 0 and len(spans) > 2:
                    occupied = np.flatnonzero((image[y:b] > cut).sum(axis=0) > .12 * (b - y))
                    if len(occupied) > 0 and np.ptp(occupied) < 4.5 * (b - y):
                        return []
                continue
            starts, step = fit
            seq = transcribe(image, y, b, starts, step, cut)
            if re.search(r"SET|H[0O]LD|SAVE|TEST|MAX|M[I1]N|H[0O]L|[0O]LD", seq):
                return []
            if index == 0 and len(spans) > 2 and len(seq.strip()) <= 5 and "." not in seq:
                return []
            for start, end, text, unit in fields(seq):
                pts = np.float32([[starts[start], y], [starts[end - 1] + step, y],
                                  [starts[end - 1] + step, b], [starts[start], b]])
                quad = cv2.transform(pts[None, :], reverse)[0]
                votes.append((cut, text, unit, quad))
    return group_votes(votes)


_NUMBER = re.compile(r"[-+]?\d{1,5}\.\d{1,4}")
_SUFFIX = re.compile(r" *(Wh|Ah|Hz|mA|mV|V|A|W|H)(?= |$)")
_TAG = re.compile(r"(?:^| )[VAW][\d?A-Za-z.\-]{1,6}: *$")


def fields(seq):
    for item in _NUMBER.finditer(seq):
        left, right = item.span()
        tail = seq[right:]
        tag = _TAG.search(seq[:left])
        suffix = _SUFFIX.match(tail)
        if tag:
            # Letters in the field identifier are not a physical unit.
            if tail and not tail.startswith(" ") and not suffix:
                continue
        elif not suffix or (left and seq[left - 1] != " "):
            continue
        # Never take a suffix of a truncated number, an orphaned sign, or
        # a bare number with no adjacent printed identifier.
        if seq[:left].rstrip().endswith(("-", "+", ".", "?")):
            continue
        unit = suffix[1] if suffix and suffix[1] != "H" else None
        yield left, right, item.group(), unit


def group_votes(votes):
    groups = []
    for cut, text, unit, quad in votes:
        center = quad.mean(axis=0)
        height = np.linalg.norm(quad[3] - quad[0])
        if height < 9:
            continue
        for items in groups:
            if np.linalg.norm(items[0][3].mean(axis=0) - center) < .55 * height:
                items.append((cut, text, unit, quad))
                break
        else:
            groups.append([(cut, text, unit, quad)])
    rows = []
    for group in groups:
        if len({q[0] for q in group}) < 2 or len({q[1:3] for q in group}) != 1:
            continue
        polys = np.array([q[3] for q in group])
        pts = np.median(polys, axis=0)
        if np.max(np.abs(polys - pts)) > .28 * np.linalg.norm(pts[3] - pts[0]):
            continue
        rows.append((group[0][1], group[0][2], pts, len(group)))
    if len(rows) < 2:
        return []
    heights = [np.linalg.norm(q[2][3] - q[2][0]) for q in rows]
    if min(heights) < .66 * max(heights):
        return []
    if np.ptp([q[2][:, 1].mean() for q in rows]) < .95 * min(heights):
        return []
    return rows


def eligible(p):
    if (p.get("value") is not None or p.get("status") != "unreadable"
            or p.get("instruments") or p.get("channels") or p.get("auxiliary_regions")
            or p.get("measurements") or p.get("active_range") is not None
            or p.get("unit") or p.get("target_quantity") or p.get("display_state")
            or p.get("incomplete") or p.get("adjacent_display_clipped")):
        return False
    return ((p.get("kind") in ("unknown", "digital")
             and p.get("reason") in ("display_not_found", "unsupported_or_uncertain_meter_family"))
            or (p.get("kind") == "pointer" and p.get("reason") == "need at least three visible scale labels"
                and not p.get("unit") and not p.get("anchor_values")))


def _remove_glow(view, rows):
    """Re-align after subtracting backlight gradients larger than individual dots."""
    gray = cv2.addWeighted(view[:, :, 2], .6, view[:, :, 1], .4, 0)
    size = max(3, round(.1 * len(gray)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    glow = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
    adjusted = cv2.cvtColor(cv2.subtract(gray, glow), cv2.COLOR_GRAY2BGR)
    extra = []
    matches = 0
    for item in decode_view(adjusted, True):
        text, unit, pts, _ = item
        near = [r for r in rows if np.linalg.norm(r[2].mean(0)-pts.mean(0)) < np.linalg.norm(pts[3]-pts[0])]
        if not near:
            extra.append(item)
        elif len(near) == 1 and near[0][:2] == (text, unit):
            matches += 1
        else:
            return rows
    return rows + extra if matches >= 2 else rows


def _verified_panels(image, expired):
    """Keep evidence scoped to one physical screen, even for equal-valued fields."""
    from .paired_screen import map_quad
    from .panel_display import _overlap

    dims = np.asarray(image.shape[1::-1])
    seen = []
    for i, (view, inv, blue) in enumerate(panels(image)):
        if i >= 4 or expired():
            break
        h, w = view.shape[:2]
        screen, corners = map_quad((0, 0, w, h), inv, dims)
        if any(_overlap(screen, b) > .2 for b in seen):
            continue
        decoded = decode_view(view, blue)
        if len(decoded) < 2:
            continue
        if blue and not expired():
            decoded = _remove_glow(view, decoded)
        rows = []
        for text, unit, pts, count in decoded:
            xy = cv2.perspectiveTransform(pts[None, :].astype("f"), inv)[0]
            norm = xy / dims
            if not np.isfinite(norm).all() or np.min(norm) < 0 or np.max(norm) > 1:
                continue
            bbox = np.r_[norm.min(axis=0), norm.max(axis=0)].tolist()
            rows.append(dict(kind="digital", status="candidate", value=float(text), text=text,
                             bbox=bbox, primary_row_bbox=bbox, unit=unit, quantity=UNIT_QUANTITY.get(unit),
                             panel_bbox=screen, panel_corners=corners,
                             read_path="character_matrix_fields", optical_only=True, estimate_only=True,
                             review_required=True, alarm=None, acceptance_passed=False, measurements=[],
                             digit_evidence="matrix_electrodes", threshold_agreement=count,
                             unit_evidence="right_suffix" if unit else None))
        if len(rows) >= 2:
            seen.append(screen)
            yield screen, rows


def recover(image, p, expired):
    """Publish all verified screens without selecting a single reading for the caller."""
    if not eligible(p) or expired() or min(image.shape[:2]) < 80:
        return p
    accepted = [q for _, rows in _verified_panels(image, expired) for q in rows]
    if len(accepted) < 2 or expired():
        return p
    out = publish(accepted, p)
    out.update(prior_reason=p["reason"], review_required=True, optical_only=True, measurements=[], alarm=None)
    return out


def supplement(image, prior, expired):
    """Append independent panels or extra fields verified against two known rows."""
    from .instrument_scene import valid_box
    from .panel_display import _overlap

    known = prior.get("instruments") or []
    if (prior.get("status") != "multi_display" or prior.get("value") is not None
            or prior.get("read_path") != "individual_instruments" or prior.get("channels")
            or len(known) < 2 or min(image.shape[:2]) < 80 or expired()
            or any(not valid_box(q.get("bbox")) or q.get("display_state") or q.get("unit_conflict")
                   or q.get("value") is None or q.get("read_path") == "character_matrix_fields"
                   for q in known)):
        return prior
    additions = []
    for screen, rows in _verified_panels(image, expired):
        touching = [q for q in known if _overlap(screen, q["bbox"]) > .05]
        if any(q.get("kind") != "digital" or _overlap(screen, q["bbox"]) < .8 for q in touching):
            continue
        anchors, new = set(), []
        for row in rows:
            near = [i for i, q in enumerate(touching) if _overlap(q["bbox"], row["bbox"]) > .2]
            if not near:
                new.append(row)
                continue
            j = near[0]
            q = touching[j]
            if (len(near) != 1 or j in anchors or _overlap(q["bbox"], row["bbox"]) < .7
                    or q["value"] != row["value"] or q.get("unit") not in (None, row["unit"])):
                break
            anchors.add(j)
        else:
            if not touching or len(anchors) >= 2:
                additions.extend(new)
    if not additions or expired():
        return prior
    # Keep all old measurement indices, including a pointer elsewhere in the frame.
    kind = "digital" if all(q.get("kind") == "digital" for q in known) else "mixed"
    return dict(prior, kind=kind, instruments=known + additions, instrument_count=len(known) + len(additions))
