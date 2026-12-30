"""Conservative recovery of small passive LCD legends next to a known primary row.

A directional black hat suppresses uneven bezel shadows. Compare glyph shapes
at multiple thresholds and require agreement in physical location. Never infer
a unit from the numeric value or scale a measured value.
"""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .display_ink import InkRecognizer
from .fast_match import over_deadline
from .measurement_units import UNIT_QUANTITY, inspection_result, live_reading, quantity_matches
from .unit_print import letter

_LCD_PATHS = frozenset({
    'deskewed_lcd_register',
    'lcd_electrode_register', 'lcd_verified_row', 'complete_reflective_register',
    'lcd_glass_primary', 'lcd_geometry', 'passive_glass_row',
    'perspective_lcd_electrodes', 'complete_rectified_register',
})
_LEVELS = (.08, .11, .14, .17, .20, .24, .28, .32, .36, .42, .50, .58)


@lru_cache(maxsize=1)
def _glyph_reader():
    weights = Path(__file__).resolve().parents[1] / 'models/lcd_display_ink.torchscript'
    return InkRecognizer(weights, device='cpu') if weights.is_file() else None


def _row(image, prior):
    h, w = image.shape[:2]

    def box(name):
        bb = prior.get(name)
        if bb is None:
            return None
        try:
            a = np.asarray(bb, dtype=float)
        except (TypeError, ValueError):
            return None
        if a.shape != (4,) or not np.isfinite(a).all() or min(a[2:] - a[:2]) <= 0:
            return None
        return np.clip(a, 0, 1) * [w, h, w, h]

    row = box('primary_row_bbox')
    main = box('reading_bbox')
    if main is None:
        main = box('bbox')
    # Locator boxes can capture only the upper half of tall seven-segment digits.
    if row is None or (main is not None and row[3] - row[1] < .68 * (main[3] - main[1])):
        row = main
    if row is None:
        return None
    left, top, right, bottom = row
    dh = bottom - top
    if dh < 32 or right - left < .72 * dh:
        return None
    glass = box('screen_bbox')
    if glass is None:
        if right - left < .4 * w or dh < .3 * h:
            return None
        glass = [0, 0, w, h]
    gl, gt, gr, gb = glass
    x = round(max(0, gl - .02 * dh, left - .7 * dh))
    y = round(max(0, gt - .15 * dh, top - .61 * dh))
    end = round(min(w, gr + .08 * dh, right + 1.2 * dh))
    base = round(min(h, gb + .24 * dh, bottom + .32 * dh))
    if end - x < 25 or base - y < 24 or (base - y) * (end - x) > 1_000_000:
        return None
    gray = cv2.cvtColor(image[y:base, x:end], cv2.COLOR_BGR2GRAY)
    return gray, x, y, row


def _proposals(gray, x0, y0, row):
    left, top, right, bottom = row
    dh = bottom - top
    for directional in (True, False):
        size = min(29, round(.10 * dh)) if directional else min(41, round(.16 * dh))
        k = max(7, size) | 1
        img = cv2.GaussianBlur(gray, (3, 3), .7) if directional else gray
        ky = max(3, k // 3 | 1) if directional else k
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, ky))
        contrast = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, kernel)
        peak = max(22., np.mean(np.percentile(contrast, [96, 99.9])))
        for threshold in sorted({max(6, round(peak * cut)) for cut in _LEVELS}):
            if over_deadline():
                return
            binary = (contrast >= threshold).astype(np.uint8)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
            for idx, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
                if not (max(5, .035 * dh) <= h <= .34 * dh and max(3, .38 * h) <= w <= 3 * h
                        and .13 * w * h <= area <= .90 * w * h):
                    continue
                if min(x, y) <= 0 or x + w >= gray.shape[1] or y + h >= gray.shape[0]:
                    continue
                cx, cy = x0 + x + .5 * w, y0 + y + .5 * h
                side = right - .32 * dh < cx < right + .9 * dh and top - .07 * dh <= cy <= bottom + .1 * dh
                above = left - .52 * dh < cx < right + .45 * dh and top - .45 * dh <= cy < top + .06 * dh
                below = (left + .28 * (right - left) < cx < right + .4 * dh
                         and bottom - .05 * dh < cy <= bottom + .22 * dh)
                if above or below or side:
                    yield (x0 + x, y0 + y, w, h, directional, threshold), labels[y:y+h, x:x+w] == idx


def _read(gray, x0, y0, row, net):
    # Many consecutive thresholds produce identical masks. Classify each
    # distinct shape once, preserving the thresholds to check stability.
    masks, refs, keys = [], [], {}
    for loc, mask in _proposals(gray, x0, y0, row):
        if len(refs) >= 900:
            return []
        key = (mask.shape, mask.tobytes())
        if key not in keys:
            keys[key] = len(masks)
            masks.append(mask.astype(np.uint8))
        refs.append((loc, keys[key]))
    if not masks or over_deadline():
        return []
    shapes = [letter(mask) for mask in masks]
    neural = []
    for start in range(0, len(masks), 96):
        if over_deadline():
            return []
        neural.extend(net.classify([mask * 255 for mask in masks[start:start + 96]]))
    return [(*loc, *shapes[i], *neural[i]) for loc, i in refs]


def _votes(row, items):
    _, top, right, bottom = row
    height = bottom - top
    legends, prefixes = defaultdict(list), defaultdict(list)
    for item in items:
        x, y, w, h, mode, cut, char, fit, margin, token, prob, _ = item
        if token in ('V', 'A', 'F', 'Ω', 'MHz') and prob >= .86 and h >= 7:
            if token in ('Ω', 'MHz') or (char == token and fit >= .60):
                legends[token].append(item)
        if char in ('m', 'n') and margin >= .04 and fit >= .64:
            prefixes[char].append(item)
        if char == 'k' and margin >= .04 and fit >= .78:
            prefixes[char].append(item)
        if char == 'C' and fit >= .82 and margin >= .02 and h >= 9:
            legends[char].append(item)
        if char in ('O', '0') and fit >= .65:
            prefixes['°'].append(item)

    votes = defaultdict(dict)
    for symbol, cases in legends.items():
        for case in cases:
            x, y, w, h, mode, cut, _, _, _, _, prob, _ = case
            cx, cy = x + .5 * w, y + .5 * h
            side = (right - .15 * height < cx < right + .88 * height
                    and top - .04 * height < cy < bottom + .16 * height)
            if symbol in ('Ω', 'MHz'):
                if not side or prob < .94:
                    continue
                if symbol == 'Ω' and not .65 < w / h < 1.5:
                    continue
                if symbol == 'MHz' and w < 1.8 * h:
                    continue
                # A faint prefix can reverse the meaning of a bare Ω.
                nearby = any(x - 2.3*h < j + .5*f < x - .15*h and abs(cy - (k + .5*g)) < .44*h
                             and .5*h < g < 1.6*h for j, k, f, g, *_ in items)
                if not nearby:
                    votes[symbol][mode, cut] = (x, y, x + w, y + h)
                elif symbol == 'Ω':
                    for j, k, f, g, view, th, *_ in prefixes['k']:
                        if (0 <= x - j - f <= .65*h and abs((k + .5*g) - cy) < .22*h
                                and .77*h < g < 1.3*h and view == mode and abs(th - cut) <= .3*cut):
                            votes['kΩ'][mode, cut] = (j, min(y, k), x + w, max(y + h, k + g))
                continue
            if symbol == 'C':
                if not side or cy > bottom - .2 * height:
                    continue
                for j, k, f, g, view, th, *_ in prefixes['°']:
                    if (x - .65*h < j < x and abs(j + f - x) < .23*h and y - .44*h < k < y
                            and .2*h < g < .47*h and abs(th - cut) <= max(6, .4*cut) and view == mode):
                        votes['°C'][mode, cut] = (j, k, x + w, y + h)
                continue
            if symbol == 'F' and not side:
                continue
            prefix = 'n' if symbol == 'F' else 'm'
            for j, k, f, g, view, th, *_ in prefixes[prefix]:
                if (0 <= x - j - f <= 1.65*h and abs((k + g / 2) - cy) < .35*h and .51*h < g < 1.03*h
                        and .5*h < f < 1.57*h and abs(th - cut) <= max(4, .33*cut) and view == mode):
                    votes[prefix + symbol][mode, cut] = (j, min(y, k), x + w, max(y + h, k + g))
    return votes


def _consensus(votes):
    winners = []
    for unit, views in votes.items():
        strict = unit in ('Ω', 'kΩ', 'MHz')
        if len(views) < (4 if strict else 2):
            continue
        if strict and len({mode for mode, _ in views}) != 2:
            continue
        boxes = np.asarray(list(views.values()), float)
        center = np.median(boxes, axis=0)
        if np.max(np.abs(boxes - center)) > max(2, .27 * (center[3] - center[1])):
            continue
        winners.append((unit, center, len(views)))
    return winners[0] if len(winners) == 1 else None


def _selected_row(prior):
    """Only support vertically separated displays with one explicit primary."""
    idx = prior.get('selected_channel')
    channels = prior['channels']
    if (type(idx) is not int or not 0 <= idx < len(channels) or prior.get('bbox') is None
            or any(row.get('unit') or row.get('observed_unit') for row in channels)
            or not any(row.get('digit_evidence') == 'active_lcd_segments' for row in channels)):
        return False
    primary = channels[idx]
    if (not live_reading(primary) or primary.get('value') != prior['value']
            or not np.array_equal(primary.get('bbox'), prior['bbox'])):
        return False
    try:
        bounds = np.asarray([row.get('bbox') for row in channels], dtype=float)
    except (TypeError, ValueError):
        return False
    if bounds.shape != (len(channels), 4) or not np.isfinite(bounds).all():
        return False
    _, top, _, bottom = bounds[idx]
    return all(i == idx or base <= top or y >= bottom for i, (_, y, _, base) in enumerate(bounds))


def review(image, prior):
    """Supplement an unlabelled, selected live LCD reading or leave it untouched."""
    if (prior.get('kind') != 'digital' or not live_reading(prior) or prior.get('unit')
            or prior.get('observed_unit') or prior.get('measurements') or prior.get('adjacent_display_clipped')
            or prior.get('displays_found', 1) != 1 or over_deadline()):
        return prior
    path = prior.get('read_path')
    channels = prior.get('channels')
    if channels and (path != 'measurement_row' or not _selected_row(prior)):
        return prior
    if path not in _LCD_PATHS and not (path in ('direct', 'measurement_row')
                                       and (prior.get('screen_bbox') is not None or channels)):
        return prior
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        return prior
    prep = _row(image, prior)
    if prep is None:
        return prior
    net = _glyph_reader()
    if net is None:
        return prior
    choice = _consensus(_votes(prep[-1], _read(*prep, net)))
    if choice is None or over_deadline():
        return prior
    unit, box, count = choice
    quantity = UNIT_QUANTITY[unit]
    target = prior.get('requested_quantity') or prior.get('requested_quantities')
    if prior.get('quantity') not in (None, quantity) or not quantity_matches(quantity, target):
        return prior
    h, w = image.shape[:2]
    evidence = dict(unit=unit, quantity=quantity, unit_bbox=(box / [w, h, w, h]).tolist(),
                    unit_source='lcd_glyph_consensus', unit_support=count)
    updated = dict(prior, **evidence)
    if channels:
        _, top, right, bottom = np.asarray(prior['bbox']) * [w, h, w, h]
        if box[0] < right or box[1] < top or box[3] > bottom:
            return prior
        idx = prior['selected_channel']
        updated['channels'] = list(channels)
        updated['channels'][idx] = dict(channels[idx], **evidence)
    return inspection_result(updated, target)
