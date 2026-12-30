"""Read a passive LCD row using the contrast of the seven physical bars in each cell."""
from collections import defaultdict

import cv2
import numpy as np

from .lcd_geometry import SEGMENTS
from .measurement_rows import Register, _band_proposals, _punctuation

PATTERNS = {frozenset(s): str(i) for i, s in enumerate(SEGMENTS)}


def bar_digit(signal, row_contrast):
    """Probe the long axis of each bar. Unenergized, pale outlines stay below the active level."""
    height, width = signal.shape
    view = cv2.resize(signal, (40, 64), interpolation=cv2.INTER_LINEAR)
    if width < .26 * height:
        # A digit 1 has two lit vertical halves. A straight edge extending above or
        # below this band is separately rejected when measuring the cell's cap height.
        levels = [np.max(np.mean(view[a:b], axis=0)) for a, b in ((9, 25), (38, 54))]
        if min(levels) > .56 * row_contrast and width >= .055 * height:
            return "1"
        return None
    def horizontal(y):
        profile = np.mean(view[max(0, y-6):min(64, y+7), 12:28], axis=1)
        return np.sort(profile)[-3:].mean()

    def vertical(x, y):
        profile = np.mean(view[y-6:y+7, max(0, x-6):min(40, x+7)], axis=0)
        return np.sort(profile)[-3:].mean()

    levels = np.array([horizontal(4), vertical(35, 16), vertical(35, 47), horizontal(59),
                       vertical(5, 47), vertical(5, 16), horizontal(31)])
    strongest = np.max(levels)
    if strongest < .49 * row_contrast:
        return None
    relative = levels / strongest
    if np.min(relative) >= .82:
        return "8" if np.median(levels) >= .82 * row_contrast else None
    # Uneven illumination can put a real stroke between the pale outlines and
    # the darkest strokes. Keep only splits that describe a physical digit.
    ordered = np.sort(relative)
    choices = []
    for faint, lit in zip(ordered, ordered[1:]):
        gap = lit - faint
        if gap < .22 or faint > .71 or lit < .53:
            continue
        bars = frozenset(name for name, level in zip("abcdefg", relative) if level >= lit)
        if bars in PATTERNS:
            choices.append((gap, PATTERNS[bars]))
    choices.sort(reverse=True)
    if not choices or (len(choices) > 1 and choices[0][0] - choices[1][0] < .10):
        return None
    return choices[0][1]


def digit_lattice(band, boxes):
    """Fit spacing to aligned detector right edges; the narrow glyph 1 shares this edge."""
    left, top, right, base = band
    height = base - top
    rights = sorted(q[2] for q in boxes if .55*height < q[3]-q[1] < 1.36*height
                    and abs(q[1]-top) < .20*height and abs(q[3]-base) < .39*height
                    and left-.16*height < q[2] < right+.15*height)
    unique = [x for i, x in enumerate(rights) if not i or x-rights[i-1] > .25*height]
    if len(unique) < 2:
        return None
    gaps = np.diff(unique)
    viable = gaps[(gaps > .31*height) & (gaps < 1.18*height)]
    if not len(viable):
        return None
    positions = np.rint((np.asarray(unique) - unique[0]) / np.median(viable)).astype(int)
    if positions[-1] > 8 or np.any(np.diff(positions) < 1):
        return None
    pitch, end = np.polyfit(positions, unique, 1)
    if max(abs(end + positions*pitch - unique)) > .18*pitch:
        return None
    return end, pitch, int(positions[-1])


def slot_cell(signal, mask, left, right, top, base, peak):
    height = base - top
    y = max(0, round(top - .095*height))
    bottom = min(mask.shape[0], round(base + .095*height))
    if right-left < .13*height or bottom <= y:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask[y:bottom, left:right])
    heights = stats[:, cv2.CC_STAT_HEIGHT]
    widths = stats[:, cv2.CC_STAT_WIDTH]
    valid = (heights > .22*height) | ((widths > .20*height) & (heights > .046*height))
    centers = y + stats[:, cv2.CC_STAT_TOP] + .5*heights
    valid &= (centers >= top-.015*height) & (centers <= base+.015*height)
    valid[0] = False
    x, t, w, h = cv2.boundingRect(valid[labels].astype(np.uint8))
    x += left
    t += y
    if not (.76*height <= h <= 1.17*height and .052*height <= w <= .88*height and abs(t+h-base) < .14*height):
        return None
    if t <= y or t+h >= bottom:
        return None
    glyph = signal[t:t+h, x:x+w]
    char = bar_digit(glyph, peak)
    if char is not None:
        return x, t, w, h, char, 1.
    # A faint empty cell is common on passive panels. A dark, unresolved
    # neighbor makes a shorter transcription unsafe to promote.
    return False if np.percentile(glyph, 91) >= .83 * peak else None


def grid_cells(signal, threshold, peak, top, base, end, pitch, last):
    mask = (signal > threshold).astype(np.uint8)
    height = base - top
    cols = np.sum(mask[max(0, round(top+.03*height)):round(base-.10*height)], axis=0)
    cuts = []
    for i in range(-3, last+3):
        center = end + (i+.035)*pitch
        indices = np.arange(max(0, round(center-.18*pitch)), min(len(cols), round(center+.18*pitch)+1))
        if len(indices):
            cut = int(indices[np.argmin(cols[indices] + .13*abs(indices-center))])
        else:
            cut = round(np.clip(center, 0, len(cols)))
        cuts.append(cut)
    slots = [slot_cell(signal, mask, l, r, top, base, peak) for l, r in zip(cuts, cuts[1:])]
    first, stop = 2, 2 + last
    if not all(slots[first:stop+1]):
        return None
    while first and slots[first-1]:
        first -= 1
    while stop+1<len(slots) and slots[stop+1]:
        stop += 1
    if (first and slots[first-1] is False) or (stop+1<len(slots) and slots[stop+1] is False):
        return None
    cells = slots[first:stop+1]
    measured = np.diff([c[0]+c[2] for c in cells])
    if max(abs(measured-pitch)) > .24*pitch:
        return None
    parts = cv2.connectedComponentsWithStats(mask)[2][1:]
    baseline = np.median([c[1]+c[3] for c in cells])
    # A row of bargraph ticks often starts just below the digit baseline.
    parts = parts[(parts[:,1]+.5*parts[:,3] <= baseline+.018*height)
                  & (parts[:,4] >= .63*parts[:,2]*parts[:,3])]
    word = _punctuation(parts, cells)
    if word is None:
        return None
    bounds = [cells[0][0], min(c[1] for c in cells), cells[-1][0]+cells[-1][2], max(c[1]+c[3] for c in cells)]
    return word, np.array(bounds)


def read_band(gray, band, boxes):
    left, top, right, bottom = band
    height = bottom - top
    if height < 15 or not .68*height <= right-left <= 12*height:
        return None
    lattice = digit_lattice(band, boxes)
    if lattice is None:
        return None
    end, pitch, last = lattice
    h, w = gray.shape
    x = max(0, int(min(left-1.20*height, end-2.4*pitch)))
    r = min(w, int(np.ceil(max(right+1.2*height, end+(last+2.3)*pitch))))
    y = max(0, int(top-.22*height))
    b = min(h, int(np.ceil(bottom+.22*height)))
    if x >= r or y >= b:
        return None
    scale = 80. / height
    shape = (max(1, round((r-x)*scale)), max(1, round((b-y)*scale)))
    tile = cv2.resize(gray[y:b, x:r], shape, interpolation=cv2.INTER_LINEAR)
    t, base = (top-y)*scale, (bottom-y)*scale
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))
    backing = cv2.morphologyEx(tile, cv2.MORPH_CLOSE, kernel)
    strength = cv2.subtract(backing, tile)
    core = np.s_[max(0,round(t)):round(base), max(0,round((left-x)*scale)):round((right-x)*scale)]
    if strength[core].size < 24 or np.median(tile[core]) < 49:
        return None
    peak = float(np.percentile(strength[core], 92))
    if peak < 19:
        return None
    hits = defaultdict(list)
    for skew in (0., .10):
        affine = np.float32([[1, skew, -skew*(t+base)/2], [0, 1, 0]])
        aligned = cv2.warpAffine(strength, affine, shape) if skew else strength
        for fraction in (.40, .52, .64, .78):
            answer = grid_cells(aligned, peak*fraction, peak, t, base, (end-x)*scale, pitch*scale, last)
            if answer is not None:
                text, box = answer
                hits[text].append((fraction, box/scale + [x, y, x, y]))
    readings = []
    for word, views in hits.items():
        if len({f for f, _ in views}) >= 2:
            box = np.median([v for _, v in views], axis=0)
            readings.append(Register(word, box, box[3]-box[1], 1., len(views), 'dark', bar_verified=True))
    return complete_reading(readings)


def complete_reading(readings):
    """Prefer supported punctuation or a visibly occupied extra cell on the same baseline."""
    def covers(full, part):
        a = full.text.lstrip('-').replace('.', '')
        b = part.text.lstrip('-').replace('.', '')
        if part.text.startswith('-') and not full.text.startswith('-'):
            return False
        added_left = (len(a) == len(b)+1 and a.endswith(b) and part.box[0]-full.box[0] > .30*full.height
                      and abs(full.box[2]-part.box[2]) < .18*full.height)
        if '.' in part.text and ('.' not in full.text or
                full.text.lstrip('-').index('.') != part.text.lstrip('-').index('.')+int(added_left)):
            return False
        if a == b:
            return True
        return added_left or (a.startswith(b) and len(a) == len(b)+1 and
                              full.box[2]-part.box[2] > .30*full.height and abs(full.box[0]-part.box[0]) < .18*full.height)

    supported = [r for r in readings if all(covers(r, part) for part in readings)]
    if len({r.text for r in supported}) == 1:
        return max(supported, key=lambda r: r.votes)
    return None


def verified_rows(image, digit_boxes, rows):
    if len(digit_boxes) < 2:
        return rows
    bands = list(_band_proposals(digit_boxes))
    bands.extend(r.box for r in rows if r.polarity == 'dark')
    if not bands:
        return rows
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    seen = []
    found = []
    for band in bands:
        height = band[3]-band[1]
        if any(max(abs(np.asarray(band)-b)) < .065*height for b in seen):
            continue
        seen.append(np.asarray(band))
        reading = read_band(gray, band, digit_boxes)
        if reading is not None:
            found.append(reading)
    result = list(rows)
    while found:
        seed = found[0]
        def same(row):
            return (abs((row.box[1]+row.box[3]-seed.box[1]-seed.box[3])/2) < .3*seed.height
                    and min(row.box[2], seed.box[2]) > max(row.box[0], seed.box[0]))

        peers = [r for r in found if same(r)]
        found = [r for r in found if not same(r)]
        best = complete_reading(peers)
        if best is None:
            continue
        result = [r for r in result if not same(r)] + [best]
    return sorted(result, key=lambda r: -r.height)
