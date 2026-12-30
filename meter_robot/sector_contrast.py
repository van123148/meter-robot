"""Optical review of thin leakage-current pointers on red/green sector bands.

Measure the spacing of the physical ticks in the current photo. Colour only
proposes a track. Numeric OCR must agree with the tick grid before the shaft
is sampled. A separate legend check verifies mA; the housing's range text
is never used as a scale endpoint.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .fast_match import over_deadline
from .measurement_units import inspection_result

# Geometry of the supported print. In the flattened band one small division
# occupies 8 pixels. The 31 marks run from x=40 to 280, centred at y=72.
DIVISIONS = 30
MAJOR_SPACING = 5
PITCH = 8
LEFT = 5 * PITCH
MIDLINE = 9 * PITCH


def _regions(mask):
    joined = cv2.morphologyEx(mask.astype('uint8'), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    regions = []
    for i in (np.argsort(-stats[1:, 4]) + 1)[:12]:
        x, y, w, h, area = stats[i]
        if area < 76:
            break
        if max(w, h) < 30 or area > joined.size * .06:
            continue
        pts = np.argwhere(labels[y:y+h, x:x+w] == i)[:, ::-1] + [x, y]
        regions.append(pts)
    return regions


def _fit_band(green, red):
    if not .25 < len(green) / len(red) < 4:
        return
    origin = green.mean(0)
    axis = red.mean(0) - origin
    dist = np.linalg.norm(axis)
    if not 80 < dist < 730:
        return
    axis /= dist
    frame = np.column_stack((axis, [-axis[1], axis[0]]))
    p = (np.vstack([green, red]) - origin) @ frame
    left, inner_g = np.percentile(p[:len(green), 0], [1, 99])
    inner_r, right = np.percentile(p[len(green):, 0], [1, 99])
    length = right - left
    if (length < 120 or not .34 < (inner_g-left)/length < .64 or
            not .23 < (right-inner_r)/length < .49 or not .08 < (inner_r-inner_g)/length < .34):
        return

    # A cubic centreline permits moderate perspective and unequal end slopes.
    x = (p[:, 0] - left) / length
    y = p[:, 1] / length
    fit = np.polyfit(x, y, 3)
    if not .065 < np.polyval(fit, [0, 1]).mean() - np.polyval(fit, .5) < .34:
        return
    if np.max(np.abs(np.polyval(np.polyder(fit), [0., 1.]))) > 1.4:
        return
    width = np.percentile(abs(y - np.polyval(fit, x)), 85) * 2
    if not .025 < width < .12:
        return
    t = np.linspace(-.16, 1.09, 1501)
    xy = origin + np.stack((left + length*t, np.polyval(fit, t)*length), 1) @ frame.T
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    arc -= arc[np.argmin(abs(t))]
    s = np.arange(arc[0], arc[-1], .5)
    knots = np.stack([np.interp(s, arc, q) for q in xy.T], 1)
    normals = np.gradient(knots, axis=0)[:, ::-1] * [-2, 2]
    edges = np.interp((np.array([inner_g, inner_r, right])-left)/length, t, arc)
    return knots, normals, s, edges, length, width


def _bands(image):
    b, g, r = cv2.split(image.astype('f'))
    light = np.maximum(np.maximum(b, g), r)
    red = (r-g > .20*light) & (r-b > .13*light) & (r > 24)
    green = (g-r > .17*light) & (b-r > .10*light) & (g > 22) & (b > g*.75)
    if red.sum() < 70 or green.sum() < 70:
        return
    reds, greens = _regions(red), _regions(green)
    for g_pts in greens:
        for r_pts in reds:
            fit = _fit_band(g_pts, r_pts)
            if fit is not None:
                yield fit


def _tick_grid(gray, band):
    knots, normals, s, (b, c, d), length, width = band
    offsets = np.linspace(-width*.32, width*.32, 15) * length
    coords = (knots[None] + normals[None]*offsets[:, None, None]).astype('f')
    strip = cv2.remap(gray, coords[..., 0], coords[..., 1], cv2.INTER_LINEAR)
    profile = strip.mean(0).astype('f')
    response = cv2.GaussianBlur(profile[None], (0, 1), length*.013)[0] - profile
    # White gap between the green and red bands spans six ticks on this
    # layout, followed by ten ticks to the end of the red band.
    pitch = (d-b)/16
    if not .85 < (c-b)/(6*pitch) < 1.17 or response.max() < 12:
        return
    ids = np.arange(DIVISIONS+1)
    peaks = np.flatnonzero((response > np.roll(response, 1)) & (response >= np.roll(response, -1))
                           & (response > response.max()*.08))
    if len(peaks) < 22:
        return
    # Search a quadratic grid for the strongest distributed ink support.
    left, right, sag = np.mgrid[-.32:.43:.08, -.32:.50:.08, -.96:.97:.04].reshape(3, -1, 1)
    t = (ids-14) / 16
    trials = (b+pitch*left)*(1-t) + (d+pitch*right)*t + pitch*sag*t*(t-1)
    ix = np.clip(np.rint((trials-s[0])*2).astype(int), 0, len(s)-1)
    scores = np.minimum(response[ix]/response.max(), .28).mean(axis=1)
    fitted = trials[np.argmax(scores)]
    for _ in range(3):
        distances = (s[peaks][None, :] - fitted[:, None])/pitch
        best = np.argmax(np.minimum(response[peaks]/response.max(), .25)[None, :]
                         - 1.6*distances**2, axis=1)
        present = abs(distances[ids, best]) < .43
        if present.sum() < 19:
            return
        near = peaks[best]
        fitted = np.polyval(np.polyfit(ids[present], s[near[present]], 2), ids)
    if (present.sum() < 23 or min(np.diff(fitted)) < .60*pitch or
            max(np.diff(fitted)) > 1.42*pitch or fitted[0] < s[0] or fitted[-1] > s[-1]):
        return
    marks = np.where(present, .4*fitted + .6*s[near], fitted)
    if min(np.diff(marks)) < .35*pitch:
        return
    return marks, present


def _flatten(gray, band, marks):
    knots, normals, s = band[:3]
    v = np.arange(-5, 35, 1/PITCH)
    j = np.arange(DIVISIONS+1)
    pitch = np.interp(v, j, np.gradient(marks))
    pos = np.interp(v, j, marks) + pitch*(np.minimum(v, 0) + np.maximum(v-DIVISIONS, 0))
    points = np.stack([np.interp(pos, s, u) for u in knots.T], 1)
    vectors = np.stack([np.interp(pos, s, u) for u in normals.T], 1)
    depth = np.arange(-9, 11, 1/PITCH)
    loc = (points[None] + vectors[None]*pitch[None, :, None]*depth[:, None, None]).astype('f')
    tile = cv2.remap(gray, loc[..., 0], loc[..., 1], cv2.INTER_LINEAR)
    return tile, loc


def _major_offset(tile):
    """Check for a one-cell shift in the initial colour-band registration.

    Long strokes above the shared upper edge should align with the printed
    labels. Require at least four interior strokes to show a common offset
    while the original positions are blank. The aperture edges are excluded.
    """
    gray = tile.astype('f')
    wing = PITCH//2
    score = np.minimum(np.roll(gray, wing, axis=1), np.roll(gray, -wing, axis=1))-gray
    profile = score[MIDLINE-2*PITCH+1:MIDLINE-PITCH].mean(0)
    deltas = []
    for tick in range(MAJOR_SPACING, DIVISIONS, MAJOR_SPACING):
        x = LEFT + tick*PITCH
        extent = PITCH+wing
        row = profile[x-extent:x+extent+1]
        peak = int(np.argmax(row))
        if row[peak] < 12 or np.max(profile[x-2:x+3]) > .30*row[peak]:
            continue
        deltas.append((peak-extent)/PITCH)
    for step in (-1,1):
        if sum(abs(d-step) <= .35 for d in deltas) >= 4:
            return step
    return 0


def _shift_marks(marks, present, offset):
    # An outlying boundary is needed to resample the tile only. It is never
    # accepted as a measured mark for numerical calibration or interpolation.
    shifted = np.roll(marks, -offset)
    visible = np.roll(present, -offset)
    edge = 0 if offset == -1 else -1
    shifted[edge] = marks[edge] + offset*np.gradient(marks)[edge]
    visible[edge] = False
    return shifted, visible


@lru_cache(maxsize=1)
def _numerals():
    from .scale_numeral import ScaleNumeral
    weight = Path(__file__).resolve().parents[1] / 'models' / 'scale_numeral.torchscript'
    return ScaleNumeral(weight, device='cpu') if weight.is_file() else None


def _attached_glyph(ink):
    # A terminal numeral can touch the long dark border. Isolate its visible
    # loop only if that loop is enclosed. Never create a missing endpoint.
    binary = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    _, _, stats, _ = cv2.connectedComponentsWithStats(255-binary)
    h, w = ink.shape
    holes = [(x,y,a,b) for x,y,a,b,area in stats[1:]
             if 7 <= b <= 24 and 2 <= a <= 16 and .28*a*b < area
             and min(x,y) >= 2 and y+b+2 <= h and x+a+2 <= w
             and abs(x+a/2-w/2) <= 11]
    if len(holes) != 1:
        return None
    x, y, a, b = holes[0]
    return 255-ink[y-2:y+b+2, x-2:x+a+2]


def _glyph(tile, center, kernel, terminal=False):
    patch = tile[22:58, center-19:center+19]
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    ink = cv2.morphologyEx(patch, cv2.MORPH_CLOSE, element) - patch
    _, binary = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    components = [(i, x,y,w,h,area) for i, (x,y,w,h,area) in enumerate(stats[1:], 1)
                  if y > 1 and 2 <= h < 30 and 1 <= w <= 33 and area >= 4]
    main = [c for c in components if c[4] >= 10 and c[3] > 2 and abs(c[1]+c[3]/2-19) < 14]
    if not main:
        if terminal:
            rim = tile[25:60, center-18:center+18]
            ink = cv2.morphologyEx(rim, cv2.MORPH_CLOSE, element) - rim
            return _attached_glyph(ink)
        return None
    # Keep adjacent digits, signs and decimal points. Taking only the largest
    # connected component silently loses powers of ten on wide labels.
    _, x, y, w, h, _ = max(main, key=lambda c: c[-1])
    left, right = x, x+w
    connected = set()
    while True:
        size = len(connected)
        for i, u, v, a, b, _ in components:
            if u+a >= left-.55*h and u <= right+.55*h and v <= y+h+1 and v+b >= y-.1*h:
                connected.add(i)
                left, right = min(left, u), max(right, u+a)
        if len(connected) == size:
            break
    connected = sorted(connected)
    glyph = np.where(np.isin(labels, connected), ink, 0).astype('uint8')
    x, y, w, h = cv2.boundingRect(glyph)
    if x == 0 or x+w == patch.shape[1] or not h:
        return None
    return 255-glyph[y:y+h,x:x+w]


def _confirm_print(tile):
    """Read numbers from several contrast views without assuming their values."""
    reader = _numerals()
    if reader is None:
        return
    observations = {}
    for kernel in (11, 15, 17):
        crops = {}
        for i in range(0, DIVISIONS+1, MAJOR_SPACING):
            glyph = _glyph(tile, LEFT+i*PITCH, kernel, i in (0, DIVISIONS))
            if glyph is not None:
                crops[i] = glyph
        if not crops:
            continue
        for tick, result in zip(crops, reader.read(list(crops.values()))):
            if result is None or result[1] < .97:
                continue
            try:
                value = float(result[0])
            except (TypeError, ValueError):
                continue
            if not np.isfinite(value):
                continue
            previous = observations.setdefault(tick, [])
            if previous and previous[0] != value:
                return
            previous.append(value)
    return {tick: votes[0] for tick,votes in observations.items() if len(votes) >= 2}


def _calibration(labels, present, tick, lo, hi):
    """Require a coherent numbered scale bracketing both observed local ticks."""
    marks = sorted((i,v) for i,v in labels.items() if present[i])
    if len(marks) < 3 or lo < marks[0][0] or hi > marks[-1][0]:
        return
    indices, values = np.array(marks, dtype=float).T
    if not np.isfinite(values).all() or not np.all(np.diff(values)>0):
        return
    # This geometry is restricted to linear scales. A second row, a missed
    # decimal or uneven graduation values veto this particular method.
    slope, intercept = np.polyfit(indices,values,1)
    if slope <= 0 or np.max(np.abs((values-intercept)/slope-indices)) > .15:
        return
    a, value, b = np.interp([lo,tick,hi], indices, values)
    return dict(value=float(value), anchor_values=[float(a),float(b)],
                observed_scale_interval=[float(values[0]),float(values[-1])],
                verified_scale_labels=values.tolist(), verified_tick_indices=indices.astype(int).tolist(),
                value_per_division=float(slope))


def _shaft(tile):
    """Search the white region inside the ticks for a dark thread on two bright sides."""
    gray = tile.astype('f')
    y = np.arange(83, 111, dtype='f')
    x0 = np.arange(LEFT, LEFT+DIVISIONS*PITCH+1, dtype='f')
    slopes = np.arange(-.60, .61, .04, dtype='f')
    x = x0[:, None, None] + slopes[None, :, None]*(y[None, None, :]-MIDLINE)
    xx = x.reshape(len(x0), -1)
    yy = np.broadcast_to(y, x.shape).reshape(xx.shape)

    def sample(delta):
        return cv2.remap(gray, xx+delta, yy, cv2.INTER_LINEAR).reshape(x.shape)

    mid = sample(0)
    wings = np.minimum(sample(3), sample(-3))
    response = np.clip(wings-mid, -12, 24)
    bands = response.reshape(*x.shape[:2], 4, -1).mean(-1)
    score = np.maximum(0, bands.mean(-1))*.4 + np.maximum(0, bands.min(-1))*.6
    background = np.percentile(gray[75:102, 55:264], 68)
    score *= np.mean(wings > background*.68, axis=-1)
    i, j = np.unravel_index(score.argmax(), score.shape)
    peak = float(score[i, j])
    other = np.max(score[abs(x0-x0[i]) > PITCH])
    if (peak < 5.5 or peak < 1.65*other or bands[i, j].min() < 2.5
            or np.median(mid[i, j]) < .52*background):
        return
    return int(x0[i]), float(slopes[j]), round(peak, 2), round(float(other), 2)

@lru_cache(maxsize=1)
def _unit_library():
    glyphs = {}
    for text in ('mA', 'mV', 'mW', 'mF', 'kA', 'MA', 'A', 'm'):
        samples = []
        for font in (cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_SIMPLEX):
            view = np.zeros((70, 128), np.uint8)
            cv2.putText(view, text, (2, 49), font, 2., 255, 3, cv2.LINE_AA)
            x, y, w, h = cv2.boundingRect(view)
            patch = cv2.resize(view[y:y+h, x:x+w], (44, 30), interpolation=cv2.INTER_AREA)
            samples.append(cv2.GaussianBlur(patch, (5, 5), 1.15))
        glyphs[text] = samples
    return glyphs


def _unit_evidence(gray, band, marks):
    """Verify a right-side range legend, including the three stems of a lowercase m."""
    knots, _, s = band[:3]
    start, end = knots[np.searchsorted(s, marks[[0, -1]])]
    u = end-start
    v = np.array([-u[1], u[0]])
    transform = np.stack((u/560, v/560, start+u*1.02+v*.1), 1)
    panel = cv2.warpAffine(gray, transform, (410, 315), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    ink = cv2.morphologyEx(panel, cv2.MORPH_CLOSE, kernel) - panel
    low, high = np.percentile(ink, [85, 99.8])
    if high < 8:
        return
    mask = (ink >= low+.32*(high-low)).astype('uint8')
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    curves, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return
    # The two oval counters of the auxiliary range text provide a local
    # direction and letter size. This is separate from reading the dial.
    zeros = []
    for i, curve in enumerate(curves):
        if hierarchy[0, i, -1] < 0:
            continue
        x, y, w, h = cv2.boundingRect(curve)
        if 12 <= h <= 40 and .22 < w/h < .98 and cv2.contourArea(curve) > .34*w*h:
            moment = cv2.moments(curve)
            shear = moment['mu11']/max(1e-6, moment['mu02'])
            zeros.append((x+w/2, y+h/2, h, shear))
    if len(zeros) > 40:
        return
    for x, y, h, g in zeros:
        for s, t, z, l in zeros:
            if not (2.25*h < s-x < 3.3*h and abs(y-t) < .25*h and .77 < z/h < 1.25):
                continue
            if abs(g-l) > .23:
                continue
            height = (h+z)/2
            depth, along = np.mgrid[-.92:.92:46j, -.4:.99:96j]
            px = (s + along*(s-x) + depth*height*(g+l)/2).astype('f')
            py = (t + along*(t-y) + depth*height).astype('f')
            patch = cv2.remap(ink, px[:, 38:93], py[:, 38:93], cv2.INTER_LINEAR)
            stems = patch[21:33].mean(0)
            # A closed lower curve (u) and a single rising stroke (k)
            # cannot supply a centre stem and two distinct valleys.
            bases = [max(stems[i:i+6]) for i in (6, 14, 21)]
            valleys = [min(stems[i:i+4]) for i in (11, 18)]
            if min(bases) < max(valleys)+.11*patch.max():
                continue
            scores = {label:max(float(cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED).max())
                                for tpl in templates)
                      for label, templates in _unit_library().items()}
            strength = scores.pop('mA')
            if strength < .64 or strength < max(scores.values())+.065:
                continue
            corners = np.array([[px[i,j], py[i,j], 1] for i in (5,40) for j in (41,90)]) @ transform.T
            bounds = (corners/gray.shape[::-1])
            if (bounds < 0).any() or (bounds > 1).any():
                continue
            return round(strength, 3), np.r_[bounds.min(0), bounds.max(0)].tolist()


def _read(gray, band):
    grid = _tick_grid(gray, band)
    if grid is None or over_deadline():
        return
    marks, present = grid
    tile, loc = _flatten(gray, band, marks)
    offset = _major_offset(tile)
    if offset:
        marks, present = _shift_marks(marks, present, offset)
        tile, loc = _flatten(gray, band, marks)
        if _major_offset(tile):
            return
    needle = _shaft(tile)
    if needle is None or over_deadline():
        return
    column, slope, strength, alternative = needle
    tick = (column - LEFT)/PITCH
    # At either end a radial edge of the white aperture can resemble a
    # thin pointer. Leave the outermost division to the main estimator.
    if tick < 1 or tick > DIVISIONS-1:
        return
    left = max(0, min(DIVISIONS-1, int(tick)))
    # The shaft may hide the mark it crosses. Both neighbours must exist.
    visible = np.flatnonzero(present)
    lo, hi = visible[visible <= left], visible[visible >= left+1]
    if not len(lo) or not len(hi) or hi[0]-lo[-1] > 2:
        return
    labels = _confirm_print(tile)
    if not labels or over_deadline():
        return
    calibration = _calibration(labels, present, tick, int(lo[-1]), int(hi[0]))
    if calibration is None:
        return
    unit = _unit_evidence(gray, band, marks)
    base = loc[109, int(round(column+slope*(109-MIDLINE)))] / gray.shape[::-1]
    tip = loc[MIDLINE, column] / gray.shape[::-1]
    if np.any(np.asarray([base, tip]) < 0) or np.any(np.asarray([base, tip]) > 1):
        return
    return dict(**calibration, unit='mA' if unit else None, kind='pointer', status='candidate',
                pivot_xy_normalized=base.tolist(), pivot_kind='visible_needle_base',
                tip_xy_normalized=tip.tolist(),
                anchor_xy_normalized=(loc[MIDLINE, LEFT+PITCH*np.array([lo[-1], hi[0]])]/gray.shape[::-1]).tolist(),
                observed_tick_count=int(present.sum()), major_tick_offset=offset,
                line_signal=strength, alternative_signal=alternative,
                read_path='verified_sector_contrast', estimate_only=True, experimental=True,
                confidence=None, confidence_calibrated=False, acceptance_passed=False, alarm=None,
                **(dict(unit_source='verified_auxiliary_legend', unit_bbox=unit[1],
                        unit_glyph_score=unit[0], quantity='current', instrument_type='ammeter',
                        instrument_type_source='printed_legend') if unit else
                   dict(reading_basis='printed_scale', quantity=None, instrument_type='pointer_unspecified')))


def review(image, prior):
    """Recover a rejected single sector or supply a verified missing unit."""
    if (prior.get('kind') != 'pointer' or prior.get('status') not in ('unreadable', 'candidate')
            or prior.get('channels') or prior.get('display_state') or prior.get('scale_selection_uncertain')
            or prior.get('value_bounds') or prior.get('observed_unit') not in (None, 'mA')
            or prior.get('active_range') or prior.get('active_terminal') or prior.get('ambiguous_scale')
            or prior.get('reason') in ('multiple_dials', 'requested_quantity_not_visible')
            or prior.get('unit') not in (None, 'mA') or prior.get('instrument_type') not in
            (None, 'pointer_unspecified', 'ammeter') or (prior.get('unit') and prior.get('value') is not None)
            or not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or min(image.shape[:2]) < 80 or over_deadline()):
        return prior
    if max(image.shape[:2]) > 1120:
        scale = 1120/max(image.shape[:2])
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found = []
    for band in _bands(image):
        if over_deadline():
            return prior
        result = _read(gray, band)
        if result:
            found.append(result)
    if len(found) != 1 or over_deadline():
        return prior
    result = found[0]
    if prior.get('value') is not None:
        if not result['unit'] or abs(prior['value']-result['value']) > .60*result['value_per_division']:
            return prior
        # Unit recovery must not replace an accepted numeric measurement.
        result = dict(prior, **{key:result[key] for key in (
            'unit','unit_source','unit_bbox','unit_glyph_score','quantity',
            'instrument_type','instrument_type_source')})
    else:
        for key in ('classification', 'localization', 'bbox'):
            if prior.get(key) is not None:
                result[key] = prior[key]
    return inspection_result(result, prior.get('requested_quantity') or prior.get('requested_quantities'))
