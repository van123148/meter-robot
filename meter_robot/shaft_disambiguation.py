"""Verify a registered pointer against the exposed shaft and printed graduations."""
import numpy as np

from .inset_needle import band_profiles, confirmed_grid, inset_arc, paper_shaft
from .optical_dial import face_view, publish
from .painted_arc import (arc_strip, painted_arcs, printed_numbers, scale_track,
                          tapered_shaft, tick_profiles, tick_track)


def eligible_shaft(result):
    if (result.get('kind') != 'pointer' or result.get('value') is None
            or result.get('unit') not in (None, 'mA', 'A', 'µA')
            or result.get('multiplier', 1) != 1 or result.get('active_terminal')
            or result.get('selected_channel') is not None or result.get('channels')
            or result.get('scale_selection_uncertain') or result.get('instrument_type') != 'ammeter'):
        return False
    return (result.get('read_path') == 'matched_print_shaft_consensus'
            or (result.get('read_path') == 'local_angular_bracket'
                and result.get('geometry_method') == 'registered_print_and_visible_shaft'))


def scale_arc(photo):
    inset = inset_arc(photo)
    if inset is not None:
        return inset
    arcs = painted_arcs(photo)
    if not arcs or (len(arcs) > 1 and arcs[1]['score'] > .86 * arcs[0]['score']):
        return None
    return arcs[0]


def confirmed_shaft(image, prior, crossing, base, shape, span):
    """Check the same crossing with a long tapered ridge at a second resolution."""
    view = face_view(image, prior, max_side=520)
    if view is None:
        return False
    photo, _, _ = view
    arc = scale_arc(photo)
    if arc is None:
        return False
    _, curve, normal, _ = arc_strip(photo, arc)
    ends = [{'tick': int(np.argmin(abs(curve[:, 0] - arc[k])))} for k in ('lo', 'hi')]
    alternative = tapered_shaft(photo, curve, normal, arc, ends)
    if alternative is None:
        return False
    root, tip = np.asarray(alternative['axis']) * np.asarray(shape[1::-1]) / photo.shape[1::-1]
    direction = tip - root
    # The estimated base can vary with occlusion. Measure its perpendicular
    # distance to the alternate axis instead of requiring identical endpoints.
    n = np.array([-direction[1], direction[0]]) / max(1., np.linalg.norm(direction))
    return np.linalg.norm(tip-crossing) <= .022 * span and abs((base-root) @ n) <= .025 * span


def local_ticks(strip, depth, arc, marks, crossing):
    thick = arc['thickness']
    ticks = tick_track(tick_profiles(strip, depth, thick), depth, marks)
    positions = np.array([t['tick'] for t in ticks])
    values = np.array([t['v'] for t in ticks])
    if len(ticks) < 4 or np.any(np.diff(positions) < 6) or not positions[0] <= crossing <= positions[-1]:
        return None
    i = int(np.clip(np.searchsorted(positions, crossing)-1, 0, len(ticks)-2))
    ends = positions[i:i+2]
    bounds = values[i:i+2]
    full, inside, _ = band_profiles(strip, depth, thick)
    grid = confirmed_grid([full.max(0), np.quantile(full, .73, axis=0), inside.max(0)], *ends)
    if grid:
        j = int(np.clip(np.searchsorted(grid, crossing)-1, 0, len(grid)-2))
        return ticks, grid[j:j+2], np.linspace(*bounds, len(grid))[j:j+2], 'counted_subdivisions'
    # The shaft can cover one minor stroke. Use the two *observed* major
    # marks only if a neighbouring interval corroborates their local pitch.
    pitch = np.diff(positions) / np.diff(values)
    neighbours = np.delete(pitch[max(0,i-1):i+2], min(1,i))
    if not len(neighbours) or not np.any(abs(neighbours / pitch[i] - 1) < .13):
        return None
    return ticks, ends, bounds, 'neighbouring_numbered_marks'


def review_shaft(image, result, ocr=None):
    if not eligible_shaft(result) or ocr is None:
        return result
    view = face_view(image, result, max_side=640)
    if view is None:
        return result
    photo, previous_axis, box = view
    arc = scale_arc(photo)
    if arc is None:
        return result
    span = arc['hi']-arc['lo']
    strip, curve, normal, depth = arc_strip(photo, arc)
    found = paper_shaft(strip, depth, arc)
    if found is None:
        return result
    column = int(found['s'])
    bottom = round(column + found['end'] * found['slope'])
    if bottom < 0 or bottom >= len(curve):
        return result
    tip = curve[column]
    base = curve[bottom] - found['end'] * normal[bottom]
    if np.linalg.norm(tip-previous_axis[1]) < .065 * span:
        return result
    if not confirmed_shaft(image, result, tip, base, photo.shape, span):
        return result
    reader = ocr() if callable(ocr) and not hasattr(ocr, 'recognize') else ocr
    if reader is None:
        return result
    marks = scale_track(printed_numbers(strip, depth, arc, reader), span)
    if len(marks) < 4:
        return result
    local = local_ticks(strip, depth, arc, marks, column)
    if local is None:
        return result
    ticks, pair, bounds, method = local
    value = float(np.interp(column, pair, bounds))
    numeric_span = abs(ticks[-1]['v'] - ticks[0]['v'])
    if abs(value - result['value']) < .06 * numeric_span:
        return result
    witness = dict(value=value, span=numeric_span, axis=[base,tip], method=method,
                   bounds=bounds.tolist(), shaft='exposed_paper_and_tapered_ridge',
                   marks=[dict(v=t['v'], xy=curve[t['tick']]) for t in ticks])
    updated = publish(image.shape, photo.shape, box, result, witness, [])
    if updated is result:
        return result
    xy = (curve[pair] / photo.shape[1::-1] * (box[2:]-box[:2]) + box[:2]) / image.shape[1::-1]
    updated.update(read_path='verified_exposed_shaft', pivot_kind='visible_needle_base',
                   anchor_xy_normalized=xy.tolist())
    for key in ('anchor_text','anchor_ocr_confidence','anchor_source','geometry_method',
                'local_scale_review','needle_body_evidence'):
        updated.pop(key,None)
    return updated
