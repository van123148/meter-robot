"""Resolve a needle merging with the wide, printed low stop of a single scale."""

import cv2
import numpy as np
from scipy.signal import find_peaks


def eligible(prior):
    """The existing tick counter must have independently found the first small interval."""
    pair = prior.get('visible_tick_pair') or {}
    bounds = pair.get('printed_bounds') or []
    step = pair.get('physical_step')
    value = prior.get('value')
    fraction = pair.get('fraction')
    printed_zero = any(len(m) == 4 and m[0] == m[3] == 0 and m[2]
                       for m in (prior.get('printed_matches') or []))
    return bool(prior.get('kind') == 'pointer' and prior.get('status') == 'candidate'
                and not prior.get('channels') and prior.get('selected_channel') is None
                and prior.get('active_range') is None and not prior.get('active_terminal')
                and not prior.get('scale_selection_uncertain')
                and prior.get('multiplier', 1) in (None, 1) and pair.get('multiplier') == 1
                and pair.get('source') == 'counted_current_tick_runs'
                and pair.get('decision') == 'existing_value_within_observed_ticks'
                and pair.get('unit') == prior.get('unit') and printed_zero
                and pair.get('agreeing_major_intervals', 0) >= 2
                and pair.get('unobserved_intervening_ticks') == 0
                and step is not None and step > 0 and bounds == [0, step]
                and value is not None and 0 < value < step and fraction is not None
                and 0 <= fraction < .45 and value > (fraction + .12) * step)


def _peak_profile(strip, row, halfwidth=6):
    g = np.mean(strip[row-halfwidth:row+halfwidth+1], axis=0)
    ridge = np.minimum(np.roll(g, 8), np.roll(g, -8)) - g
    return g, ridge


def _observed_stop(strip):
    """Angles run left to right. Radial rows increase towards the hub."""
    bands = []
    for y in (102, 110, 118, 126, 134):
        gray, ridge = _peak_profile(strip, y)
        peaks = find_peaks(ridge, height=17, prominence=12, distance=13)[0]
        first = peaks[abs(peaks-240) <= 18]
        if len(first) != 1:
            continue
        x1 = first[0]
        for x2 in peaks[(peaks > x1+48) & (peaks < x1+108)]:
            step = x2-x1
            # Confirm the spacing beyond the region merged with the pointer.
            grid = [x1, x2]
            for _ in range(3):
                matches = peaks[abs(peaks - grid[-1] - step) <= .11*step]
                if len(matches) != 1:
                    break
                grid.append(matches[0])
            if len(grid) < 4:
                continue
            pitch, origin = np.polyfit(np.arange(1, len(grid)+1), grid, 1)
            if np.max(abs(np.polyval([pitch, origin], np.arange(1,len(grid)+1))-grid)) > .08*pitch:
                continue
            # A wide dark stop must straddle the independently extrapolated zero.
            left, right = int(origin-.55*pitch), int(origin+.55*pitch)
            local = gray[left:right+1]
            paper = min(np.median(local[:6]), np.median(local[-6:]))
            contrast = paper-np.quantile(local,.1)
            dark = np.flatnonzero(local < paper-.36*contrast)
            runs = np.split(dark, np.where(np.diff(dark) > 1)[0]+1)
            at_zero = [r+left for r in runs if len(r) and r[0]+left < origin < r[-1]+left]
            if len(at_zero) != 1 or contrast < 24:
                continue
            lo, hi = at_zero[0][[0,-1]]
            if not (.29*pitch < hi-lo < .83*pitch and abs((lo+hi)/2-origin) < .16*pitch):
                continue
            bands.append((len(grid), np.mean(ridge[grid]), y, origin, pitch, lo, hi))
    if len({b[2] for b in bands}) < 2:
        return None
    _, _, y, zero, pitch, lo, hi = max(bands)
    # Trace the exposed dark body inwards of the stop back onto one of its
    # ridges. A free-standing end mark, without a narrow dark shaft, cannot win.
    paths = []
    for yy in range(y+92, y-1, -4):
        profile, ridge = _peak_profile(strip, yy, 6)
        peaks = find_peaks(ridge, height=5, prominence=5, distance=5)[0]
        if not paths and yy == y+92:
            paths = [(float(ridge[p]), [int(p)]) for p in peaks
                     if lo-.16*pitch <= p <= hi+.22*pitch and ridge[p] >= 30]
            continue
        options = {}
        for score, path in paths:
            nearby = peaks[abs(peaks-path[-1]) <= .11*pitch]
            if not len(nearby) and path[-1] > 16 and path[-1] < len(profile)-17:
                # Inside a broad junction the profile can briefly lose its
                # narrow maximum. Require the shaft itself to stay visibly dark.
                p = path[-1]
                paper = max(profile[p-16], profile[p+16])
                if paper-profile[p] >= 22:
                    nearby = [p]
            for p in nearby:
                if lo-.25*pitch <= p <= hi+.27*pitch:
                    total = score + min(float(ridge[p]),80) - 3*abs(p-path[-1])
                    if p not in options or total > options[p][0]:
                        options[p] = total, path+[int(p)]
        paths = list(options.values())
        if not paths:
            return None
    choices = [(score, path) for score, path in paths if lo <= path[-1] <= hi
               and np.ptp(path[:5]) < .2*pitch]
    if not choices:
        return None
    score, path = max(choices)
    if any(s >= .92*score and abs(other[-1]-path[-1]) > .16*pitch for s, other in choices):
        return None
    fraction = (path[-1]-zero)/pitch
    if not -.11 <= fraction <= .36:
        return None
    return dict(fraction=float(max(0., fraction)), row=y, zero=zero, pitch=pitch,
                tip=path[-1], body=path[0], body_row=y+92,
                stop_width_in_steps=float((hi-lo)/pitch), supported_bands=len({b[2] for b in bands}))


def review(image, prior):
    if not eligible(prior) or image is None:
        return prior
    pair = prior['visible_tick_pair']
    scale = np.array(image.shape[1::-1])
    ticks = np.asarray(pair.get('tick_xy_normalized'), float)
    center = np.asarray(prior.get('pivot_xy_normalized'), float)
    if center.shape != (2,) or ticks.shape != (2, 2) or not np.isfinite(ticks).all() or not np.isfinite(center).all():
        return prior
    center = center*scale
    vectors = ticks*scale-center
    radius = np.linalg.norm(vectors[0])
    tick_width = np.linalg.norm(vectors[1]-vectors[0])
    angles = np.arctan2(vectors[:,1], vectors[:,0])
    delta = (angles[1]-angles[0]+np.pi)%(2*np.pi)-np.pi
    if not (tick_width >= 8 and radius > 3*tick_width and .015 < abs(delta) < .32):
        return prior

    def coordinates(x,y):
        angle = angles[0] + delta*(x-160)/80
        r = radius - tick_width*(y-125)/80
        return np.stack([center[0]+r*np.cos(angle), center[1]+r*np.sin(angle)], axis=-1)

    y, x = np.indices((240, 650))
    xy = coordinates(x,y).astype('float32')
    sampled = xy[95:234:4,100:610:4]
    if np.any(sampled < 1) or np.any(sampled >= scale-1):
        return prior
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    strip = cv2.remap(gray, xy[...,0], xy[...,1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    found = _observed_stop(strip)
    if not found or abs(found['fraction']-pair['fraction']) > .23:
        return prior
    step = pair['physical_step']
    value = found['fraction']*step
    if prior['value']-value <= .12*step:
        return prior
    def point(x,y):
        return (coordinates(x,y)/scale).tolist()
    lo = point(found['zero'],found['row'])
    hi = point(found['zero']+found['pitch'],found['row'])
    tip = point(found['tip'],found['row'])
    body = point(found['body'],found['body_row'])
    evidence = dict(fraction=found['fraction'], stop_width_in_steps=found['stop_width_in_steps'],
                    supported_bands=found['supported_bands'], previous_value=prior['value'],
                    previous_path=prior.get('read_path'), tick_xy_normalized=[lo,hi],
                    shaft_xy_normalized=[body,tip], engineering_bounds=[0.,step])
    counted = dict(pair, decision='refined_at_visible_low_stop', fraction=found['fraction'],
                   engineering_value=value, printed_value=value, tick_xy_normalized=[lo,hi],
                   shaft_xy_normalized=[body,tip], shaft_source='traced_visible_stop')
    result = dict(prior, value=value, printed_value=value, tip_xy_normalized=tip,
                  anchor_values=[0.,step], anchor_xy_normalized=[lo,hi], visible_tick_pair=counted,
                  read_path='visible_low_stop_interpolation', zero_stop_evidence=evidence)
    # The standard result formatter rebuilds measurements from this new value.
    for key in ('measurements','local_scale_review','angular_fraction','local_scale_interpolation','text'):
        result.pop(key, None)
    return result
