"""Read a rectified scale from its printed values and observed tick arc."""
import math
import re

import numpy as np

from .dial_labels import printed_unit


def _local_graduations(placed, offsets, needle):
    """Assign values to physical ticks only when another numbered interval confirms the increment."""
    if len(placed) < 3 or min(s.confidence for _, s in placed) < .82:
        return None
    angles = np.array([a for a, _ in placed])
    values = np.array([s.value for _, s in placed])
    indices = np.abs(angles[:, None] - offsets).argmin(axis=1)
    gaps = np.diff(offsets)
    local_pitch = np.minimum(np.r_[gaps[0], gaps], np.r_[gaps, gaps[-1]])
    if (indices[0] != 0 or indices[-1] != len(offsets)-1 or np.any(np.diff(indices) <= 0)
            or np.any(abs(offsets[indices]-angles) > .48*local_pitch[indices])):
        return None
    counts = np.diff(indices)
    increments = np.diff(values)/counts
    slopes = abs(np.diff(values)/np.diff(offsets[indices]))
    # A smooth change in the local pitch is possible on a moving-iron dial.
    # An abrupt hole inside a numbered interval can instead be a missed stroke.
    complete = []
    for a,b in zip(indices,indices[1:]):
        widths = gaps[a:b]
        ratios = widths[1:]/widths[:-1]
        continuous = len(widths)>=2 and np.all((ratios >= .65) & (ratios <= 1.55))
        # The first graduation of a compressed scale can be much shorter than
        # its neighbour. Verify a smooth trend over the rest of that interval.
        if not continuous and len(widths)>=5:
            pitch = np.median(widths)
            trend = np.diff(widths)
            continuous = (np.all((ratios >= .38) & (ratios <= 2.65))
                          and (np.all(trend>=-.12*pitch) or np.all(trend<=.12*pitch))
                          and max(abs(np.diff(trend)))<.72*pitch)
        complete.append(continuous)
    low = 0 if values[0] < values[-1] else len(counts)-1
    neighbour = 1 if low == 0 else low-1
    next_in = neighbour + (1 if low==0 else -1)
    compressed = (0 <= next_in < len(counts) and complete[next_in]
                  and np.isclose(increments[neighbour],increments[next_in],rtol=.01)
                  and abs(increments[low]) >= 3*abs(increments[neighbour]))
    edge_gap = counts[low] == 1 and complete[neighbour] and (compressed or
        gaps[indices[low]] > 2.6*np.median(gaps[indices[neighbour]:indices[neighbour+1]]))
    pos = int(np.clip(np.searchsorted(offsets[indices], needle, side='right')-1, 0, len(counts)-1))
    # Both ends of an undivided region can be labelled. Its interior is not calibrated.
    if edge_gap and pos == low:
        limits = values[low:low+2].tolist()
        for tick, v in zip(indices[low:low+2], limits):
            if abs(needle-offsets[tick]) < 1e-8:
                return dict(value=v, scale_spacing='nonuniform', interpolation_bounds=[v,v],
                            undivided_low_interval=True)
        return dict(value=None, scale_spacing='nonuniform', interpolation_bounds=sorted(limits),
                    undivided_low_interval=True)
    corroborated = any(0 <= j < len(counts) and complete[j] and
                       np.isclose(increments[pos], increments[j], rtol=.01, atol=1e-10)
                       for j in (pos-1, pos+1))
    if not complete[pos] or not corroborated:
        return None
    section = gaps[indices[pos]:indices[pos+1]]
    q10,q90 = np.quantile(section,[.1,.9])
    if max(slopes) < 1.22*min(slopes) and q90 < 1.35*q10 and not edge_gap:
        return None
    first,last = indices[pos:pos+2]
    k = int(np.clip(np.searchsorted(offsets,needle,side='right')-1,first,last-1))
    bounds = values[pos]+increments[pos]*np.array([k-first,k-first+1])
    value = float(np.interp(needle,offsets[k:k+2],bounds))
    return dict(value=value, scale_spacing='nonuniform', interpolation_bounds=bounds.tolist(),
                numbered_bounds=values[pos:pos+2].tolist(), undivided_low_interval=bool(edge_gap))


def endpoint_reading(labels, tick_angles, needle_angle, *, include_interval=False):
    """Measure both end angles on the ticks; use the adjacent printed numerals for values."""
    if not math.isfinite(needle_angle):
        return None
    units = {printed_unit(label.text) for label in labels if label.confidence >= .78}
    units.discard(None)
    if len(units) != 1 or any(re.search(r'[×✕]|[xX]\s*\d', label.text) for label in labels):
        return None
    numbers = [label for label in labels
               if label.value is not None and .42 < label.radius < 1.30 and label.confidence >= .50]
    if (len(numbers) < 2 or len({s.ink for s in numbers}) != 1 or np.ptp([s.radius for s in numbers]) > .23
            or not all(math.isfinite(s.value) and math.isfinite(s.angle) for s in numbers)):
        return None
    period = math.tau
    ticks = np.unique(np.mod(tick_angles, period))
    if len(ticks) < 8 or not np.all(np.isfinite(ticks)):
        return None
    gaps = np.diff(np.r_[ticks, ticks[0]+period])
    gap_index = int(np.argmax(gaps))
    first = float(ticks[(gap_index+1) % len(ticks)])
    offsets = np.sort((ticks-first) % period)
    span = float(offsets[-1])
    if not .48 < span < 5.80:
        return None
    steps = np.diff(offsets)
    pitch = float(np.median(steps))
    if pitch < .012 or gaps[gap_index] < 2.6*pitch:
        return None
    # One missed graduation is possible. Intervals still have to be integer
    # multiples of the same pitch, across the entire visible arc.
    multiples = np.rint(steps/pitch)
    uniform_ticks = (np.all((multiples >= 1) & (multiples <= 2)) and np.mean(multiples == 1) >= .80
                     and np.max(np.abs(steps/pitch-multiples)) <= .28)

    def relative(angle):
        return (angle-first-span/2+math.pi) % period - math.pi + span/2

    placed = sorted(((relative(s.angle), s) for s in numbers), key=lambda item: item[0])
    lo, hi = placed[0][1], placed[-1][1]
    tolerance = min(.08, .75*pitch)
    if (abs(placed[0][0]) > tolerance or abs(placed[-1][0]-span) > tolerance
            or min(lo.confidence, hi.confidence) < .88 or lo.value == hi.value):
        return None
    values = [s.value for _, s in placed]
    if any((b-a)*(hi.value-lo.value) <= 0 for a,b in zip(values, values[1:])):
        return None
    needle = relative(needle_angle)
    if not -1e-9 <= needle <= span+1e-9:
        return None
    needle=float(np.clip(needle,0,span))
    result = _local_graduations(placed, offsets, needle)
    if result is not None and result['value'] is None and not include_interval:
        return None
    if result is None:
        if not uniform_ticks or any(abs((s.value-lo.value)/(hi.value-lo.value)*span - a) > max(tolerance,.022*span)
                                   for a,s in placed[1:-1]):
            return None
        result = dict(value=float(lo.value+(hi.value-lo.value)*needle/span), scale_spacing='uniform',
                      interpolation_bounds=[lo.value,hi.value], undivided_low_interval=False)
    lower,upper=sorted((lo.value,hi.value))
    origin = 'printed_nonzero_start' if lower>0 else 'printed_zero' if lower==0 else 'signed_range'
    return dict(result, unit=units.pop(), anchors=values, first_angle=first, angular_span=span,
                angular_fraction=needle/span, tick_count=len(ticks), scale_start=origin,
                observed_scale_interval=[lower,upper])
