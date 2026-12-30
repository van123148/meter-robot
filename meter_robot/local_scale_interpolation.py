"""Interpolate only between adjacent, same-ring physical marks flanking a ray.

The labels and registration are supplied by existing readers. This module neither
infers a range from a test answer nor assumes equal spacing over an entire dial.
"""
import math
import numpy as np


def _project(points, matrix):
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    q = np.column_stack((p, np.ones(len(p)))) @ np.asarray(matrix, dtype=float).T
    if not np.isfinite(q).all() or np.any(abs(q[:, 2]) < 1e-9):
        raise ValueError('invalid_coordinate_transform')
    return q[:, :2] / q[:, 2:]


def scale_evidence(marks, shape, unit, source, *, center=None, image_to_scale=None,
                   center_reliable=False, multiplier=1., physical=True):
    """Marks are ordered (printed value, image-normalized x, y) on ONE ring.

Extra unnumbered ticks may be supplied only when their values are independently
calibrated, e.g. manually marked training graduations registered to this photo.
Unknown divisions are never manufactured by dividing an entire dial uniformly.
"""
    arr = np.asarray(marks, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 2 or not np.isfinite(arr).all():
        return None
    h, w = shape[:2]
    result = dict(version=1, frame_shape=[int(h), int(w)], source=source,
                  ring_id='selected_ring', unit=unit, multiplier=float(multiplier),
                  value_space='printed', physical_marks=bool(physical),
                  marks=[dict(value=float(v), xy_normalized=[float(x), float(y)],
                              ring_id='selected_ring') for v, x, y in arr])
    if image_to_scale is not None:
        result['image_to_scale'] = np.asarray(image_to_scale, dtype=float).tolist()
    if center is not None and np.isfinite(center).all():
        result['center_xy_normalized'] = np.asarray(center, dtype=float).tolist()
        result['center_reliable'] = bool(center_reliable)
    return result


def reframe_evidence(evidence, box, shape):
    """Map crop-normalized evidence to a scene, preserving its rectified plane."""
    if not evidence:
        return evidence
    h, w = shape[:2]
    x, y, r, b = np.asarray(box, dtype=float)
    transform = np.array([[(r-x)/w, 0, x/w], [0, (b-y)/h, y/h], [0, 0, 1.]])
    result = dict(evidence, frame_shape=[int(h), int(w)])
    result['marks'] = [dict(m, xy_normalized=_project([m['xy_normalized']], transform)[0].tolist())
                       for m in evidence['marks']]
    if evidence.get('center_xy_normalized') is not None:
        result['center_xy_normalized'] = _project([evidence['center_xy_normalized']], transform)[0].tolist()
    old_h, old_w = evidence['frame_shape']
    old_plane = np.asarray(evidence.get('image_to_scale', np.diag([old_w, old_h, 1.])))
    result['image_to_scale'] = (old_plane @ np.linalg.inv(transform)).tolist()
    return result


def reframe_box(bounds, box, shape):
    """Map auxiliary crop-normalized ownership without creating a routing box."""
    h, w = shape[:2]
    x, y, r, b = np.asarray(box, dtype=float)
    return ((np.asarray(bounds, dtype=float)*[r-x,b-y,r-x,b-y]+[x,y,x,y])/[w,h,w,h]).tolist()


def _cross(a, b):
    return float(a[0]*b[1] - a[1]*b[0])


def interpolate(evidence, origin, tip, shape):
    """Return a supported local reading or (None, explicit reason).

    An independently known center permits local angular interpolation. A visible
    shaft base is never promoted to a center. Without a center, only a verified
    short segment of a densely marked physical arc permits a chord approximation.
    """
    if not evidence or evidence.get('version') != 1:
        return None, 'no_supported_scale_geometry'
    if list(shape[:2]) != evidence.get('frame_shape'):
        return None, 'scale_geometry_frame_mismatch'
    marks = evidence.get('marks') or []
    if len(marks) < 2 or not evidence.get('physical_marks'):
        return None, 'physical_ticks_required'
    if len({m.get('ring_id') for m in marks}) != 1:
        return None, 'mixed_scale_rings'
    h, w = shape[:2]
    matrix = np.asarray(evidence.get('image_to_scale', np.diag([w, h, 1.])), dtype=float)
    try:
        points = _project([m['xy_normalized'] for m in marks], matrix)
        base, end = _project([origin, tip], matrix)
        values = np.asarray([m['value'] for m in marks], dtype=float)
        factor = float(evidence.get('multiplier', 1.))
    except (ValueError, KeyError, TypeError):
        return None, 'invalid_scale_evidence'
    if not np.isfinite(values).all() or not math.isfinite(factor) or factor <= 0:
        return None, 'invalid_scale_values_or_multiplier'
    direction = end-base
    length = float(np.linalg.norm(direction))
    if length < 1e-9:
        return None, 'zero_length_needle'
    direction /= length
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.any(distances < 1e-9):
        return None, 'duplicate_tick_locations'
    options = []
    center = None
    if evidence.get('center_reliable') and evidence.get('center_xy_normalized') is not None:
        center = _project([evidence['center_xy_normalized']], matrix)[0]
        radii = np.linalg.norm(points-center, axis=1)
        if np.any(radii < 1e-9):
            return None, 'tick_at_scale_center'
        # This is a geometric compatibility bound, not a learned confidence or
        # a tuned reading tolerance. Do not force a trustworthy shaft through
        # an incompatible inferred center.
        offset = abs(_cross(center-base, direction))
        if offset > .04*float(np.median(radii)):
            return None, 'shaft_disagrees_with_independent_center'
        if (end-center) @ direction <= 0:
            return None, 'needle_direction_points_toward_center'
        delta = np.arctan2((points-center)[:, 0]*(-direction[1]) + (points-center)[:, 1]*direction[0],
                           (points-center) @ direction)
        for i in range(len(points)-1):
            a, b = float(delta[i]), float(delta[i+1])
            # Same-side neighbours are forbidden, including at the +/-pi seam.
            if a*b > 1e-12 or not 1e-8 < abs(b-a) < math.pi:
                continue
            fraction = -a/(b-a)
            if not -1e-9 <= fraction <= 1+1e-9:
                continue
            options.append((i, min(1., max(0., fraction)), 'local_angle_about_independent_center', abs(b-a)))
    else:
        if len(points) < 4:
            return None, 'independent_center_or_dense_short_arc_required'
        total = float(distances.sum())
        for i, (a, b) in enumerate(zip(points, points[1:])):
            edge = b-a
            denom = _cross(direction, edge)
            if abs(denom) < 1e-10:
                continue
            along = _cross(a-base, edge)/denom
            fraction = _cross(a-base, direction)/denom
            if along < 0 or not -1e-9 <= fraction <= 1+1e-9:
                continue
            # No guessed subdivision: these are independently valued physical
            # marks. Require a short interval and a gently varying local tangent.
            if distances[i] > .15*total or i == 0 or i == len(points)-2:
                continue
            tangents = np.diff(points[i-1:i+3], axis=0)
            tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
            turn = np.arccos(np.clip(np.sum(tangents[:-1]*tangents[1:], axis=1), -1, 1))
            if np.max(turn) > .25:
                continue
            options.append((i, min(1., max(0., fraction)), 'verified_short_arc_chord', float(np.max(turn))))
    if not options:
        return None, 'no_same_ring_ticks_flank_needle'
    readings = [values[i]+f*(values[i+1]-values[i]) for i, f, _, _ in options]
    if np.ptp(readings) > 1e-7*max(1., float(np.ptp(values))):
        return None, 'multiple_incompatible_crossings'
    i, fraction, method, angular_span = min(options, key=lambda q:q[3])
    printed = float(values[i]+fraction*(values[i+1]-values[i]))
    return dict(value=printed*factor, printed_value=printed, unit=evidence.get('unit'), multiplier=factor,
                anchor_values=(values[i:i+2]*factor).tolist(),
                anchor_xy_normalized=[marks[i]['xy_normalized'], marks[i+1]['xy_normalized']],
                anchor_indices=[i, i+1], fraction=float(fraction), method=method,
                closer_observed_ticks=any(m.get('native_minor_tick') for m in marks[i:i+2]),
                angular_span=angular_span, source=evidence.get('source'),
                selection='adjacent_physical_ticks_on_opposite_sides',
                limitations=('short_arc_chord_approximation' if center is None else None)), None


_AUTO_BODY = object()


def review_candidate(image, candidate, reader, *, body=_AUTO_BODY):
    """One final public-entry review; never change a ray without its reading."""
    if (candidate.get('kind') != 'pointer' or candidate.get('channels') or candidate.get('scale_selection_uncertain')
            or candidate.get('reason')=='undivided_scale_interval'):
        return candidate
    faces=(candidate.get('localization') or {}).get('face_boxes') or []
    selected=(candidate.get('selected_channel') is not None or bool((candidate.get('target_face') or {}).get('bbox')))
    if candidate.get('value') is None and not selected and (
            candidate.get('reason')=='multiple_dials' or len(faces)>1):
        # A classifier crop is a family hypothesis, not a selected measurement
        # target. Never manufacture a scalar by choosing one unresolved dial.
        return candidate
    # The selected registration's face belongs to its geometry, but publishing
    # it earlier as bbox adds new crops to legacy readers. Promote ownership
    # only here, after the full upstream path has finished. It cannot resolve
    # a multiple-target scene or override an explicitly selected face.
    registered = candidate.get('registered_face_bbox')
    unresolved = (candidate.get('reason') == 'multiple_dials' or
                  candidate.get('electrical_recheck') == 'multiple_faces' or len(faces) > 1)
    if registered is not None and not unresolved and not (candidate.get('target_face') or {}).get('bbox'):
        bounds = np.asarray(registered, dtype=float)
        if bounds.shape == (4,) and np.isfinite(bounds).all() and np.all(bounds[2:] > bounds[:2]):
            candidate = dict(candidate, bbox=bounds.tolist())
    origin = candidate.get('pivot_xy_normalized')
    tip = candidate.get('tip_xy_normalized')
    evidence = candidate.get('scale_evidence')
    if evidence is None and candidate.get('value') is None:
        evidence = (candidate.get('localization') or {}).get('scale_evidence')
    if (origin is None or tip is None) and not evidence:
        return candidate
    # Explicit body=None is the ticks-only replay. A supplied observation reuses
    # the very same neural result, so paired evaluation need not repeat OCR or
    # either model. Omitting body performs the production body observation.
    if body is _AUTO_BODY:
        from .needle_body_review import review_body
        body = review_body(image, candidate, reader)
    if evidence:
        from .physical_minor_ticks import refine_native_ticks
        evidence = refine_native_ticks(image, evidence)
    unit_conflict = bool(evidence and candidate.get('unit') not in (None, evidence.get('unit')))
    if unit_conflict:
        measured, reason = None, 'scale_unit_conflict'
    elif origin is not None and tip is not None:
        measured, reason = interpolate(evidence, origin, tip, image.shape)
    else:
        measured, reason = None, 'existing_needle_geometry_missing'
    body_reason = None
    usable_body = bool(body and body.get('direction_reliable'))
    if body and not usable_body and body.get('axis_reliable'):
        if not evidence or not evidence.get('center_reliable'):
            body_reason = 'unoriented_body_requires_independent_center'
        else:
            a, b = body['origin_xy_normalized'], body['tip_xy_normalized']
            valid = []
            for base, end in ((a, b), (b, a)):
                trial, _ = interpolate(evidence, base, end, image.shape)
                if trial is not None:
                    valid.append((base, end))
            if len(valid) != 1:
                body_reason = 'ambiguous_or_unmatched_body_direction'
            else:
                a, b = valid[0]
                body = dict(body, origin_xy_normalized=a, tip_xy_normalized=b,
                            origin_kind='visible_base', direction_reliable=True,
                            direction_resolution='unique_ray_through_independently_calibrated_arc')
                usable_body = True
    use_body = False
    if usable_body and not unit_conflict:
        new_origin, new_tip = body['origin_xy_normalized'], body['tip_xy_normalized']
        trial, body_reason = interpolate(evidence, new_origin, new_tip, image.shape)
        if trial is not None:
            measured, reason, origin, tip, use_body = trial, None, new_origin, new_tip, True
    if measured is None:
        if not body:
            return candidate
        return dict(candidate, needle_body_evidence=body,
                    local_scale_review=dict(status='unchanged', reason=body_reason or reason,
                                            note='No geometry or value update without supported local interpolation.'))
    if not use_body and candidate.get('value') is not None and not measured['closer_observed_ticks']:
        # Re-expressing the same major ticks in a different center/coordinate
        # estimate is not new measurement evidence. Keep an established value
        # unless genuinely closer current-image ticks or an independent shaft
        # support an update. Preserve the proposed local pair for inspection.
        result=dict(candidate, scale_evidence=evidence, local_scale_proposal=measured,
                    local_anchor_values=measured['anchor_values'],
                    local_anchor_xy_normalized=measured['anchor_xy_normalized'],
                    local_scale_review=dict(status='kept_calibrated_value',
                        reason=body_reason or 'no_new_shaft_or_closer_observed_ticks'))
        if body:result['needle_body_evidence']=body
        return result
    # With no newly verified body, retaining the old ray is essential: the scale
    # evidence checks interpolation, not whether that old line is a true needle.
    result = dict(candidate, status='candidate', value=measured['value'], printed_value=measured['printed_value'],
                  unit=measured['unit'], multiplier=measured['multiplier'],
                  local_scale_interpolation=measured,
                  scale_evidence=evidence,
                  local_anchor_values=measured['anchor_values'],
                  local_anchor_xy_normalized=measured['anchor_xy_normalized'])
    if use_body:
        result.update(pivot_xy_normalized=list(origin), tip_xy_normalized=list(tip),
                      pivot_kind=('verified_pivot' if body.get('origin_kind') in ('pivot','mechanical_pivot') else 'visible_needle_base'),
                      tip_kind='visible_shaft_endpoint',
                      needle_body_evidence=body, source_read_path=candidate.get('read_path'),
                      read_path='needle_body_local_scale')
        if evidence.get('center_reliable'):
            result['angular_center_xy_normalized']=evidence['center_xy_normalized']
    elif body:
        result.update(needle_body_evidence=body,
                      local_scale_review=dict(status='kept_existing_ray',
                          reason=body_reason or 'new_body_direction_not_reliable',
                          fallback='supported_existing_local_interpolation'))
    result.pop('measurements', None)
    result.pop('reason', None)
    result.update(confidence=None, confidence_calibrated=False, acceptance_passed=False, estimate_only=True, alarm=None)
    from .measurement_units import UNIT_QUANTITY
    quantity=UNIT_QUANTITY.get(result.get('unit'))
    if quantity:
        from .auto_reader import INSTRUMENTS
        result.update(quantity=quantity,instrument_type=INSTRUMENTS.get(quantity,'pointer_unspecified'))
    return result
