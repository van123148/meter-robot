"""Read the two photographed graduations crossed by a visible needle.

Printed major values fix the numbering. A second major interval or a calibrated
division confirms the count. Both published tick positions are measured on the
current frame, including when the shaft covers an intervening graduation.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.signal import find_peaks

from .local_scale_interpolation import _project


SAMPLES = 160
PADDING = 24
RADII = np.linspace(.76, 1.38, 59)


@dataclass
class TickRun:
    interval: int
    count: int
    row: int
    positions: np.ndarray
    quality: float
    slope: float = 0.


def _native_ring(image, evidence):
    """Unwrap only the annulus through the known physical major graduations."""
    h, w = image.shape[:2]
    marks = [m for m in evidence.get('marks', []) if not m.get('native_minor_tick')]
    if (len(marks) < 3 or len(marks) > 24 or not evidence.get('physical_marks')
            or len({m.get('ring_id') for m in marks}) != 1 or evidence.get('frame_shape') != [h, w]):
        return None
    values = np.asarray([m['value'] for m in marks], dtype=float)
    if np.all(np.diff(values) < 0):
        values = values[::-1]
        marks = marks[::-1]
    if not np.isfinite(values).all() or not np.all(np.diff(values) > 0):
        return None
    matrix = np.asarray(evidence.get('image_to_scale', np.diag([w, h, 1.])))
    xy = _project([m['xy_normalized'] for m in marks], matrix)
    if evidence.get('center_reliable'):
        center = _project([evidence['center_xy_normalized']], matrix)[0]
    else:
        # Used only to sample a curved strip. The needle crossing below uses
        # the measured shaft, independently of this approximate circle center.
        shifted = xy - xy.mean(0)
        system = np.column_stack((2 * shifted, np.ones(len(xy))))
        if np.linalg.cond(system) > 1e6:
            return None
        center = np.linalg.lstsq(system, (shifted**2).sum(1), rcond=None)[0][:2] + xy.mean(0)
    rel = xy - center
    angles = np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]))
    delta = np.diff(angles)
    radii = np.linalg.norm(rel, axis=1)
    if min(radii) < 1e-5 or not (np.all(delta > .02) or np.all(delta < -.02)) or np.max(abs(delta)) >= 2.2:
        return None
    index = np.arange(-PADDING, (len(xy)-1)*SAMPLES + PADDING + 1) / SAMPLES
    segment = np.clip(np.floor(index).astype(int), 0, len(xy)-2)
    fraction = index - segment
    phi = angles[segment] + fraction * delta[segment]
    r = radii[segment] + fraction * np.diff(radii)[segment]
    directions = np.column_stack((np.cos(phi), np.sin(phi)))
    band_scale = min(np.median(radii), np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    distances = r[None, :] + (RADII[:, None]-1)*band_scale
    plane = center + distances[..., None]*directions[None]
    native = (_project(plane.reshape(-1, 2), np.linalg.inv(matrix)).reshape(plane.shape) * [w, h]).astype('f')
    # Remap the color frame directly. This bounds intermediate memory even for
    # a phone photo with many megapixels.
    strip = cv2.remap(image, native[..., 0], native[..., 1], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype('f')
    ridge = cv2.GaussianBlur(gray, (0, 1), 7.5) - cv2.GaussianBlur(gray, (0, 1), 1.)
    valid = ((native[..., 0] > 1) & (native[..., 0] < w-2) &
             (native[..., 1] > 1) & (native[..., 1] < h-2))
    ridge[~valid] = 0
    return native, ridge, values


def _fit_run(peaks, heights, i, row, division):
    """Assign integer ordinals to actual stroke peaks, allowing a missing line."""
    near_start = np.flatnonzero(abs(peaks) <= .48 / division)
    near_end = np.flatnonzero(abs(peaks - 1) <= .48 / division)
    if not len(near_start) or not len(near_end):
        return None
    first = near_start[np.argmin(abs(peaks[near_start]))]
    last = near_end[np.argmin(abs(peaks[near_end] - 1))]
    if last - first < max(1, division - max(1, division//6)):
        return None
    pitch = (peaks[last] - peaks[first]) / division
    if pitch <= 0:
        return None
    observed = peaks[first:last+1]
    strength = heights[first:last+1]
    ordinal = (observed - observed[0]) / pitch
    rounded = np.rint(ordinal).astype(int)
    close = abs(ordinal - rounded) < .30
    median_height = max(2., float(np.median(strength[close])))
    if np.count_nonzero(~close & (strength > .45 * median_height)) > 1:
        return None
    positions = np.full(division + 1, np.nan)
    for j in np.flatnonzero(close & (strength >= max(2.3, .16*median_height))):
        k = rounded[j]
        if np.isfinite(positions[k]):
            return None
        positions[k] = observed[j]
    visible = np.isfinite(positions)
    if not visible[0] or not visible[-1] or visible.sum() < max(2, 1 + division - division//5 - int(division >= 3)):
        return None
    # An alias at half the true frequency has strong peaks between its bins.
    unexplained = np.maximum(0, strength[~close] / median_height - .2).sum()
    regularity = float(np.mean(abs(ordinal[close] - rounded[close])))
    q = (np.log1p(median_height) * (visible.mean() ** 2) / (1 + .65*unexplained)
         - 1.7*regularity - .32*(abs(positions[0]) + abs(positions[-1]-1))/pitch)
    return TickRun(i, division, row, positions, float(q))


def _runs(ridge, values, expected_step=None, slopes=(0.,)):
    all_runs = []
    # The longer numbered ticks often reach farther inwards than minor ticks.
    for i, gap in enumerate(np.diff(values)):
        options = {}
        lo = i*SAMPLES
        width = SAMPLES + 2*PADDING + 1
        xs=np.arange(width)
        for row in range(3, len(RADII)-3, 3):
            for slope in slopes:
                if slope:
                    ys=np.rint(row+slope*((xs-PADDING)/SAMPLES-.5)).astype(int)
                    if ys.min()<2 or ys.max()>len(ridge)-3:continue
                    profile=(ridge[ys-1,xs+lo]+ridge[ys,xs+lo]+ridge[ys+1,xs+lo])/3
                    threshold=max(1.8,float(np.percentile(profile,84))*.18)
                else:
                    profile=np.mean(ridge[row-2:row+3,lo:lo+width],axis=0)
                    threshold=max(2.6,float(np.percentile(profile,94))*.15)
                peaks,props=find_peaks(profile,distance=4,height=threshold,prominence=threshold)
                if len(peaks)<2:continue
                phases=(peaks-PADDING)/SAMPLES
                number=np.count_nonzero((phases>.025)&(phases<.975))+1
                if expected_step is not None:
                    n=round(gap/expected_step)
                    divisions=[n] if np.isclose(gap,n*expected_step,rtol=.007) and 2<=n<=24 else []
                else:
                    divisions=range(max(2,number-2),min(24,number+max(2,number//4))+1)
                for n in divisions:
                    run=_fit_run(phases,props['peak_heights'],i,row,n)
                    if run is not None and run.quality>1.65:
                        run.slope=slope
                        options.setdefault(n,[]).append(run)
        all_runs.append(options)
    return all_runs


def _supported_run(options, values, interval, expected_step):
    choices = []
    for n, runs in options[interval].items():
        step = (values[interval+1] - values[interval]) / n
        adjacent = [j for j in (interval-1, interval+1) if 0 <= j < len(options)]
        if expected_step is None:
            # Short strokes disappear towards the inner ends of a scale. A
            # regular run of long strokes there is a harmonic of the real
            # division. Look for the finer physical period across the full
            # radial thickness of the same run and its neighbours.
            finer = False
            for j in [interval, *adjacent]:
                for m, alternatives in options[j].items():
                    ratio = step * m / (values[j+1]-values[j])
                    clean = [s for s in alternatives if s.quality >= 2.25 and np.isfinite(s.positions).mean() >= .85]
                    if ratio >= 1.6 and len(clean) >= 2:
                        finer = True
            if finer:
                continue
        neighbors = [r for j in adjacent for m, rs in options[j].items()
                     if np.isclose((values[j+1]-values[j])/m, step, rtol=.012) for r in rs]
        if not neighbors and expected_step is None:
            continue
        for r in runs:
            if len(runs) < 2 and (not neighbors or expected_step is None):
                continue
            neighbour_strength = max((s.quality for s in neighbors if abs(s.row-r.row) <= 8), default=0.)
            if neighbour_strength == 0 and expected_step is None:
                continue
            agreement = sum(abs(s.row-r.row) <= 8 for s in runs)
            score = r.quality + .37*neighbour_strength + .15*min(agreement, 3)
            choices.append((score, r))
    if not choices:
        return None
    score, best = max(choices, key=lambda z: z[0])
    if any(alt.count != best.count and quality >= score-.42 for quality, alt in choices):
        return None
    return best


def _shorter_strokes(ridge,interval,run):
    """Find repeated ink between the nominal graduations, even if end marks are obscured."""
    first,last=run.positions[[0,-1]]
    lo=PADDING+(interval+first)*SAMPLES
    width=(last-first)*SAMPLES
    for subdivision in (2,3,4,5):
        n=run.count*subdivision
        pitch=width/n
        if n>28 or pitch<5:continue
        ordinals=np.arange(1,n)
        inner=ordinals[ordinals%subdivision!=0]
        if len(inner)<2:continue
        ticks=lo+inner*pitch
        # Sample peak and both flanks in the same radial row. Broad arcs and
        # isolated printed digits cannot account for an entire finer comb.
        phase_succeeded=np.zeros((3,len(ridge)),bool)
        for j,phase in enumerate((-.13,0.,.13)):
            x=np.rint(ticks+phase*pitch).astype(int)
            delta=max(2,round(.36*pitch))
            scores=ridge[:,x]-np.maximum(ridge[:,x-delta],ridge[:,x+delta])
            # Compare neighbouring coarse gaps separately. Under perspective,
            # short marks in the left and right gaps can peak at different depths.
            for group in np.array_split(scores,run.count,axis=1):
                if group.shape[1]<3:continue
                phase_succeeded[j]|=(np.mean(group>4.5,axis=1)>=.75)&(np.median(group,axis=1)>=6.)
            phase_succeeded[j]|=(np.mean(scores>4.5,axis=1)>=.75)&(np.median(scores,axis=1)>=6.)
        hit=phase_succeeded.any(0)
        if np.count_nonzero(hit[:-2]&hit[1:-1]&hit[2:])>=2:
            return True
    return False


def _shaft(image, base, tip):
    """Fit the middle of the visible stroke, away from the scale tick band."""
    length = np.linalg.norm(tip-base)
    if length < 14:
        return None
    along = (tip-base) / length
    normal = np.array([-along[1], along[0]])
    width = float(np.clip(.15*length, 4, 29))
    offsets = np.linspace(-width, width, 63)
    fractions = np.linspace(.16, .87, 32)
    line = base + fractions[:, None] * (tip-base)
    xy = (line[:, None] + offsets[None, :, None]*normal).astype('f')
    h, w = image.shape[:2]
    if np.any((line < 1) | (line > [w-2, h-2])):
        return None
    stripe = cv2.remap(image, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(stripe, cv2.COLOR_BGR2GRAY).astype('f')
    b, g, r = cv2.split(stripe.astype('f'))
    paint = np.maximum(r-np.maximum(b,g), b-np.maximum(r,g))
    # A thin red pointer can occupy fewer than five percent of the crop; its
    # gray shadow can be darker. Require chromatic support along the shaft.
    if np.mean(np.max(paint,axis=1)-np.median(paint,axis=1)>12)>.72:
        colored=_fit_shaft_ridge(paint,base,tip,normal,width,offsets,fractions,minimum=6.5)
        if colored is not None:return colored
    # Some electrical pointers are painted only at the tip. Following the
    # stronger gray shadow would move the crossing to the next graduation.
    if length>=65:
        start=base+.72*(tip-base)
        f=np.linspace(0,1,32)
        w=float(np.clip(.15*length,4,44))
        offsets2=np.linspace(-w,w,63)
        xy=((start+f[:,None]*(tip-start))[:,None]+offsets2[None,:,None]*normal).astype('f')
        strip=cv2.remap(image,xy[...,0],xy[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype('f')
        b,g,r=cv2.split(strip)
        for ink in (r-np.maximum(b,g),b-np.maximum(r,g)):
            if np.mean(ink.max(1)-np.median(ink,axis=1)>11)<.72:continue
            colored=_fit_shaft_ridge(ink,start,tip,normal,w,offsets2,f,minimum=6.5)
            if colored is not None:
                direction=colored[0][1]-colored[0][0]
                if direction@along>.94*np.linalg.norm(direction):return colored
    return _fit_shaft_ridge(255-gray,base,tip,normal,width,offsets,fractions,minimum=9.)


def _fit_shaft_ridge(ink,base,tip,normal,width,offsets,fractions,minimum):
    ink = cv2.GaussianBlur(ink, (3, 1), .75)
    response = np.zeros_like(ink)
    for flank in (4, 7, 11, 16):
        middle = ink[:, flank:-flank]
        rr = middle - np.maximum(ink[:, :-2*flank], ink[:, 2*flank:])
        response[:, flank:-flank] = np.maximum(response[:, flank:-flank], rr)
    ends = np.arange(9, 54, 2)
    starts, stops = np.meshgrid(ends, ends, indexing='ij')
    f = np.linspace(0, 1, len(fractions))
    tracks = starts[..., None]*(1-f) + stops[..., None]*f
    samples = response[np.arange(len(fractions)), np.rint(tracks).astype(int)]
    bands = np.stack([np.mean(np.clip(v, 0, 85), axis=-1) for v in np.array_split(samples, 4, axis=-1)])
    strengths = .65 * np.median(bands, axis=0) + .35 * np.min(bands, axis=0)
    i,j = np.unravel_index(np.argmax(strengths), strengths.shape)
    amount = float(strengths[i, j])
    if amount < minimum or (samples[i,j] > max(.55*minimum, .25*amount)).mean() < .66:
        return None
    # A score plateau can lie on either edge of a broad black needle. Use the
    # center of the supported cross section, then robustly fit its slope.
    track = tracks[i, j]
    local = np.abs(np.arange(len(offsets))[None] - track[:, None]) <= 7
    weights = np.maximum(0, response - .48 * samples[i, j, :, None]) * local
    mids = (weights*offsets).sum(1) / np.maximum(1., weights.sum(1))
    good = weights.sum(1) > 4
    if good.sum() < 16:
        return None
    fit = np.polyfit(fractions[good], mids[good], 1)
    dist = abs(mids - np.polyval(fit, fractions))
    inlier = good & (dist <= max(1.4, width*.15))
    if inlier.sum() < .62*len(fractions):
        return None
    fit = np.polyfit(fractions[inlier], mids[inlier], 1)
    return np.array([base+fit[1]*normal, tip+fit.sum()*normal]), amount


def _crossing(points, line):
    base, tip = line
    d = tip-base
    length2 = d @ d
    normal = np.array([-d[1], d[0]])
    sides = (points-base) @ normal
    hit = np.flatnonzero((sides[1:]*sides[:-1] <= 0) & (abs(np.diff(sides)) > 1e-6))
    if not len(hit) or length2 < 1:
        return None
    mix = sides[hit] / (sides[hit] - sides[hit+1])
    p = points[hit] + mix[:, None]*(points[hit+1] - points[hit])
    forward = (p-base) @ d / length2
    ii = np.flatnonzero((forward > .45) & (forward < 2.1))
    if not len(ii) or np.ptp((hit+mix)[ii]) > .6:
        return None
    return float((hit+mix)[ii[0]])


def measure(image, evidence, shaft, expected_step=None):
    if not evidence or not np.isfinite(shaft).all():
        return None
    size = np.asarray(image.shape[1::-1])
    try:
        ring = _native_ring(image, evidence)
    except (ValueError, np.linalg.LinAlgError):
        return None
    if ring is None:
        return None
    native, ridge, values = ring
    initial = np.asarray(shaft, dtype=float) * size
    fitted = _shaft(image, *initial)
    if fitted is None:
        return None
    axis, signal = fitted
    crossing = _crossing(native[np.argmin(abs(RADII-1))], axis)
    if crossing is None:
        return None
    nearby = int(np.floor((crossing-PADDING)/SAMPLES))
    possible = range(max(0, nearby-1), min(len(values)-1, nearby+2))
    if not possible:
        return None
    options = _runs(ridge, values, expected_step)
    slanted_options=None
    pairs = []
    for i in possible:
        run = _supported_run(options, values, i, expected_step)
        if run is None:
            continue
        if expected_step is None and _shorter_strokes(ridge,i,run):
            if slanted_options is None:
                slanted_options=_runs(ridge,values,slopes=(-8.,-4.,0.,4.,8.))
            finer=_supported_run(slanted_options,values,i,None)
            if finer is None or finer.count<=run.count or _shorter_strokes(ridge,i,finer):continue
            run=finer
        if run.slope:
            xs=np.arange(native.shape[1])
            ys=np.rint(run.row+run.slope*((xs-PADDING)/SAMPLES-i-.5)).astype(int).clip(0,len(native)-1)
            band=native[ys,xs]
        else:
            band=native[run.row]
        cut = _crossing(band, axis)
        if cut is None:
            continue
        phase = (cut - PADDING) / SAMPLES - i
        observed = np.flatnonzero(np.isfinite(run.positions))
        where = int(np.searchsorted(run.positions[observed], phase))
        if not 0 < where < len(observed):
            continue
        a,b = observed[where-1:where+1]
        if b-a > 2:
            continue
        positions = run.positions[[a,b]]
        mix = float((phase-positions[0]) / (positions[1]-positions[0]))
        if b-a == 2 and not .28 <= mix <= .72:
            continue
        step = (values[i+1] - values[i]) / run.count
        agreeing_intervals = 1 + sum(
            any(np.isclose((values[j+1]-values[j])/n, step, rtol=.012)
                and any(abs(item.row-run.row) <= 8 for item in rows)
                for n, rows in options[j].items())
            for j in (i-1,i+1) if 0 <= j < len(options))
        bounds = values[i] + np.array([a,b])*step
        idx = np.rint(PADDING + (i+positions)*SAMPLES).astype(int)
        ticks = band[idx]
        if np.linalg.norm(ticks[1]-ticks[0]) < 2.6*(b-a):
            continue
        # An unresolved shaft lying far from the original line belongs to a
        # different stroke. One observed small division bounds that ambiguity.
        initial_cut = _crossing(band, initial)
        if initial_cut is None or abs(initial_cut-cut) > 1.10*SAMPLES/run.count:
            continue
        pairs.append(dict(printed_value=float(bounds[0]+mix*(bounds[1]-bounds[0])),
                          printed_bounds=bounds.tolist(), tick_xy_normalized=(ticks/size).tolist(),
                          fraction=mix, divisions=run.count, physical_step=float(step),
                          major_values=values[i:i+2].tolist(), interval_index=i,
                          unobserved_intervening_ticks=int(b-a-1), shaft_xy_normalized=(axis/size).tolist(),
                          shaft_contrast=signal, stroke_quality=run.quality,
                          agreeing_major_intervals=agreeing_intervals))
    if len(pairs) != 1:
        return None
    return pairs[0]
