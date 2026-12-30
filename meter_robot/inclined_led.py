"""Read an entire coloured seven-segment row from pixels, without an OCR backend."""

import re
import cv2
import numpy as np


# Top, upper left/right, middle, lower left/right, bottom.
_CODES = ('1110111', '0010010', '1011101', '1011011', '0111010',
          '1101011', '1101111', '1010010', '1111111', '1111011')


def _box(value):
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        return None
    try:
        rect = np.asarray(value, dtype=float)
    except (ValueError, TypeError):
        return None
    if (rect.shape == (4,) and np.all(rect >= 0) and np.all(rect <= 1)
            and np.all(rect[2:] > rect[:2])):
        return rect


def _glyph(cell, height):
    x, y, w, h = cv2.boundingRect(cell)
    if h < .72 * height or not .038 * h < w < .91 * h:
        return None
    tile = cv2.resize(cell[y:y+h, x:x+w].astype('f'), (40, 80),
                      interpolation=cv2.INTER_AREA)
    if w < .30 * h:
        # Both halves of a 1 must be vertical and share the same column.
        cols = [tile[j:j+24].mean(axis=0) for j in (8, 48)]
        if np.minimum(*cols).max() > .72 and tile.mean() > .31:
            return '1'
        return None
    # Peak transverse occupancy tolerates narrow bars and dim corners.
    bars = (tile[:15, 12:28], tile[13:31, :15].T, tile[13:31, -15:].T,
            tile[31:49, 12:28], tile[49:67, :15].T, tile[49:67, -15:].T,
            tile[-15:, 12:28])
    levels = [np.sort(p.mean(axis=1))[-3:].mean() for p in bars]
    if any(.19 < z < .55 for z in levels) or tile.mean() > .77:
        return None
    if max(tile[16:28, 15:25].mean(), tile[52:64, 15:25].mean()) > .20:
        return None
    code = ''.join('1' if z > .5 else '0' for z in levels)
    if code in _CODES and code != _CODES[1]:
        return str(_CODES.index(code))


def _read_plane(mask, dots, shear):
    h, w = mask.shape
    mid = h * .5
    shift = .32 * h - shear * mid
    transform = np.float32([[1, shear, shift], [0, 1, 0]])
    flat = cv2.warpAffine(mask, transform, (w+h, h), flags=cv2.INTER_NEAREST)
    active = flat.sum(axis=0) >= max(1, .035*h)
    edges = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    cells = []
    for l, r in edges:
        if cells and l - cells[-1][1] < .051*h:
            cells[-1][1] = r
        else:
            cells.append([l, r])
    if not 3 <= len(cells) <= 9:
        return None
    pitch = np.diff([r for _, r in cells])
    if min(pitch) < .35*h or max(pitch) > 1.24*h or min(pitch) < .69*max(pitch):
        return None
    digits = [_glyph(flat[:, l:r], h) for l, r in cells]
    if None in digits or all(d == '1' for d in digits):
        return None
    if dots:
        x, y = dots[0]
        u = x + shear*y + shift
        slots = [i for i in range(1, len(cells))
                 if cells[i-1][1] - .018*h <= u < cells[i][0]]
        if len(slots) != 1:
            return None
        digits.insert(slots[0], '.')
    return ''.join(digits)


def _decode(mask):
    # Ignore isolated pinholes for orientation estimation. Include the small
    # components again for punctuation once the row axis is known.
    cnt, idx, stats, _ = cv2.connectedComponentsWithStats(mask)
    if not 3 <= cnt <= 180:
        return None
    keep = np.flatnonzero(stats[:, 4] >= max(5, .04*max(stats[1:, 4])))
    main = np.isin(idx, keep[keep != 0]).astype('uint8')
    points = cv2.findNonZero(main)
    if points is None:
        return None
    (x, y), (w, h), angle = cv2.minAreaRect(points)
    if h > w:
        w, h, angle = h, w, angle-90
    angle = (angle + 90) % 180 - 90
    if abs(angle) > 43 or h < 23 or not 1.15*h < w < 8.5*h:
        return None
    # Resample only the local row, keeping a guard band for sign and dot checks.
    width = round(100*w/h) + 100
    rot = cv2.getRotationMatrix2D((x, y), angle, 100/h)
    rot[:, 2] += np.array([width/2, 80]) - [x, y]
    plane = cv2.warpAffine(mask, rot, (width, 160), flags=cv2.INTER_NEAREST)
    _, ids, parts, _ = cv2.connectedComponentsWithStats(plane)
    dots, bars = [], []
    for j, (l, t, a, b, size) in enumerate(parts[1:], 1):
        if size < 8:
            continue
        if max(a, b) >= 22:
            bars.append(j)
        elif 4 <= b <= 19 and .45*b <= a <= 1.9*b and size > .36*a*b and t+b/2 > 107:
            dots.append((l+a/2, t+b/2))
        elif size > 32:
            return None
    if len(dots) > 1 or not bars:
        return None
    body = np.isin(ids, bars).astype('uint8')
    l, t, a, b = cv2.boundingRect(body)
    if b < 80 or b > 117 or min(l, width-l-a) < 4:
        return None
    if any(not t+.78*b < y < t+1.10*b for x, y in dots):
        return None
    reads = [_read_plane(body[t:t+b], [(x, y-t) for x, y in dots], shear)
             for shear in np.arange(-.24, .301, .045)]
    words = [z for z in reads if z]
    if len(words) < 2 or len(set(words)) != 1:
        return None
    pts = cv2.transform(cv2.findNonZero(body), cv2.invertAffineTransform(rot))
    box = cv2.boundingRect(pts)
    return words[0], np.array([box[0], box[1], box[0]+box[2], box[1]+box[3]])


def recover_led(image, prior):
    """Return a consensus full row or None. Never promote a partial observation."""
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or min(image.shape[:2]) < 28):
        return None
    row = _box(prior.get('primary_row_bbox'))
    screen = _box(prior.get('screen_bbox'))
    old = str(prior.get('text') or '')
    if old and not re.fullmatch(r'[0-9]+(?:\.[0-9]+)?', old):
        return None
    extent = np.array(image.shape[1::-1])
    region = screen if screen is not None else row
    if region is None:
        lo, hi = np.array([0, 0]), extent
    else:
        pad = (region[2:] - region[:2]) * ([.20, .25] if screen is not None else [1.4, .7])
        lo = np.maximum(0, np.floor((region[:2]-pad)*extent)).astype(int)
        hi = np.minimum(extent, np.ceil((region[2:]+pad)*extent)).astype(int)
    if min(hi-lo) < 24:
        return None
    tile = image[lo[1]:hi[1], lo[0]:hi[0]]
    hue, sat, val = cv2.split(cv2.cvtColor(tile, cv2.COLOR_BGR2HSV))
    strong = (sat > 110) & (val > 112)
    if row is not None:
        crop = np.rint(row * np.tile(extent, 2)).astype(int) - np.tile(lo, 2)
        x, y, r, v = np.clip(crop, 0, np.tile(hi-lo, 2))
        hues = hue[y:v, x:r][strong[y:v, x:r]]
    else:
        hues = hue[strong]
    if len(hues) < 45:
        return None
    peak = np.bincount(hues, minlength=180).argmax()
    delta = np.abs(hue.astype('int16') - peak)
    colour = (np.minimum(delta, 180-delta) < 16) & (sat > 80)
    signal = np.where(colour, val, np.uint8(0))
    high = np.percentile(signal[colour], 98)
    # Keep a separately localized annunciator out of the digit lattice.
    # Its bars may have exactly the same hue as the digits.
    unit = _box(prior.get('unit_bbox'))
    if row is not None and unit is not None and (
            unit[0] > row[2] or unit[3] < row[1] or unit[1] > row[3]):
        a, b, c, d = np.rint(unit * np.tile(extent, 2)).astype(int) - np.tile(lo, 2)
        if c > 0 and d > 0:
            signal[max(0, b-1):d+1, max(0, a-1):c+1] = 0
    proposals = []
    for frac in (.44, .58, .72, .85):
        decoded = _decode(np.uint8(signal >= max(65., frac*high)))
        if decoded is None:
            continue
        word, rect = decoded
        if min(*rect[:2], *(hi-lo-rect[2:])) < 2:
            return None
        proposals.append((word, rect))
    if len(proposals) < 3 or len({s for s, _ in proposals}) != 1:
        return None
    word = proposals[0][0]
    rects = np.array([rect for _, rect in proposals])
    rect = np.median(rects, axis=0)
    if max(np.ptp(rects, axis=0)) > .09*(rect[3]-rect[1]):
        return None
    box = (rect + np.tile(lo, 2))/np.tile(extent, 2)
    if row is not None:
        shared = np.minimum(box[2:], row[2:]) - np.maximum(box[:2], row[:2])
        if min(shared) <= 0 or shared.prod() < .55*np.prod(row[2:]-row[:2]):
            return None
    if old:
        if len(word.replace('.', '')) <= len(old.replace('.', '')):
            return None
        if row is None or (row[2]-row[0]) > .82*(box[2]-box[0]):
            return None
        if old not in word and row[2]-row[0] > .56*(box[2]-box[0]):
            return None
    return dict(text=word, bbox=box.tolist())
