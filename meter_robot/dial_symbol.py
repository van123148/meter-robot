"""Read a printed unit on one dial from the glyph strokes alone."""
import math

import cv2
import numpy as np

from .screen_fields import Mark, _percent, _temperature, union


def _holes(tile):
    contours, tree = cv2.findContours(tile, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return 0
    return sum(1 for c, link in zip(contours, tree[0])
               if link[3] >= 0 and cv2.contourArea(c) >= 2)


def _symbols(mask):
    """Match the raised ring of a temperature label or two rings AND a slash."""
    size = min(mask.shape)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    marks = {}
    for index, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if max(w, h) > .22 * size or min(w, h) < 3 or area < 6:
            continue
        p = Mark(x, y, x+w, y+h)
        if (p.x / mask.shape[1] - .5) ** 2 + (p.y / mask.shape[0] - .5) ** 2 < .24:
            marks[p] = index
    if len(marks) > 450:
        return
    rings = [r for r in marks if .55 <= r.w / r.h <= 1.6
             and r.h <= .1 * size and _holes(r.crop(mask)) == 1]
    for p in marks:
        if p.h < max(10, .018 * size) or not .24 < p.w / p.h < 1.55:
            continue
        tile = p.crop(mask)
        enclosed = _holes(tile)
        # Some printed percent signs have a stroke connecting both counters.
        if enclosed == 2 and _percent(tile):
            yield '%', p
        if enclosed:
            continue
        near = [r for r in rings if .12 < r.h / p.h < .55
                and abs(p.x - r.x) <= p.h and abs(p.y - r.y) <= .8 * p.h]
        for r in near:
            if r.right > p.left + .15 * p.w or r.bottom > p.top + .50 * p.h:
                continue
            if p.left - r.right > .47 * p.h or abs(r.top - p.top) > .32 * p.h:
                continue
            box = union((p, r))
            pair = box.crop(mask)
            unit = _temperature(pair)
            if unit and _holes(pair) == 1:
                yield unit, box
        upper = [r for r in near if r.x < p.x and r.y < p.y - .12 * p.h]
        lower = [r for r in near if r.x > p.x and r.y > p.y + .12 * p.h]
        if not upper or not lower or len(near) > 6:
            continue
        # The slash's bounding rectangle may also contain parts of both rings.
        y, x = np.nonzero(p.crop(labels) == marks[p])
        if x[y < .3 * p.h].mean() - x[y > .7 * p.h].mean() < .35 * p.w:
            continue
        for a in upper:
            for b in lower:
                if not .55 < a.h / b.h < 1.8:
                    continue
                box = union((a, b, p))
                patch = box.crop(mask)
                if _holes(patch) == 2 and _percent(patch):
                    yield '%', box


def _same(a, b):
    w = max(0, min(a.right, b.right) - max(a.left, b.left))
    h = max(0, min(a.bottom, b.bottom) - max(a.top, b.top))
    return w * h > .62 * max(a.w * a.h, b.w * b.h)


def recover_unit(image, prior):
    """Return optical evidence in full-image coordinates, without changing prior."""
    if (prior.get('kind') != 'pointer' or prior.get('status') != 'candidate'
            or prior.get('unit') or prior.get('observed_unit') or prior.get('unit_conflict')
            or prior.get('instrument_count', 1) != 1 or prior.get('channels')
            or prior.get('selected_instrument') is not None
            or not isinstance(prior.get('value'), (int, float))
            or not math.isfinite(prior['value'])):
        return None
    instruments = prior.get('instruments') or []
    if len(instruments) > 1 or any(i.get('unit') or i.get('kind') != 'pointer' for i in instruments):
        return None
    box = prior.get('bbox')
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    if not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in box):
        return None
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim not in (2, 3):
        return None
    height, width = image.shape[:2]
    x, y, right, bottom = np.rint(np.array(box) * [width, height, width, height]).astype(int)
    if min(right - x, bottom - y) < 70:
        return None
    gray = image[y:bottom, x:right]
    if gray.ndim == 3:
        if gray.shape[2] not in (3, 4):
            return None
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    # Keep work bounded on full-resolution photographs.
    scale = min(1., 1024 / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (3, 3), .6)
    level, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    hits = []
    for view, t in enumerate((level, level - 14, level + 14)):
        if not 0 <= t < 255:
            continue
        mask = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)[1]
        for ink in (mask, cv2.bitwise_not(mask)):
            hits.extend((unit, mark, view) for unit, mark in _symbols(ink))
    if not hits:
        return None
    unit, mark, _ = hits[0]
    if (len({view for _, _, view in hits}) < 2
            or any(u != unit or not _same(mark, b) for u, b, _ in hits)):
        return None
    shape = np.array([gray.shape[1], gray.shape[0]] * 2)
    frame = (mark.bounds() / shape * np.array([right - x, bottom - y] * 2)
             + np.array([x, y] * 2)) / [width, height, width, height]
    return dict(unit=unit, unit_bbox=frame.tolist())
