"""Refine a registered linear scale only when its ticks can be counted on the photo."""

import cv2
import numpy as np

from .closed_arc import _chains


def _cell_rows(gray):
    """Find enclosed subdivisions. Opposite polarities are one observation."""
    for size in (51, 101):
        for offset in (-7, 0, 7, 15):
            mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                         cv2.THRESH_BINARY, size, offset)
            for binary in (mask, 255 - mask):
                cells = []
                for c in cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
                    area = cv2.contourArea(c)
                    if not 40 < area < 3500:
                        continue
                    center, shape, _ = cv2.minAreaRect(c)
                    w, h = sorted(shape)
                    if w < 9 or h > 2*w or area < .67*w*h:
                        continue
                    cells.append((*center, w, h))
                if len(cells) > 1200:
                    continue
                for seq in _chains(np.asarray(cells)):
                    yield (size, offset), seq[:, :2]


def _major_contrast(gray, edges, tangent):
    # Sample the extensions above the shared border. Dark strokes must be
    # darker than adjacent paper at the same distance from the border.
    normal = np.c_[tangent[:, 1], -tangent[:, 0]]
    u = np.linspace(-.45, .45, 19)
    v = np.linspace(.57, 1.17, 13)
    xy = (edges[:, None, None] + tangent[:, None, None]*u[None, :, None, None]
          + normal[:, None, None]*v[None, None, :, None])
    samples = cv2.remap(gray, xy.reshape(-1, len(v), 2).astype('f'), None,
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    vals = samples.reshape(len(edges), len(u), -1)
    dark = np.median(vals, axis=1, keepdims=True) - vals
    return np.max(np.mean(dark[:, 3:-3], axis=2), axis=1)


def _locate(gray, centers, anchors, numbers, base, tip, pair):
    # All cells must be present between at least three numbered graduations.
    spacing = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    pitch = np.median(spacing)
    if np.max(np.abs(spacing/pitch - 1)) > .27:
        return
    edges = np.vstack([centers[0] - .5*(centers[1] - centers[0]),
                       .5*(centers[1:] + centers[:-1]),
                       centers[-1] + .5*(centers[-1] - centers[-2])])
    tangent = np.gradient(edges, axis=0)
    left, right = [int(np.argmin(np.linalg.norm(anchors - edge, axis=1)))
                   for edge in (edges[0], edges[-1])]
    if right - left < 2 or len(centers) % (right-left):
        return
    count = len(centers) // (right-left)
    if count < 4 or count % 2 or count > 20:
        return
    delta = anchors[left:right+1] - edges[::count]
    direction = tangent[::count]
    offsets = np.abs((delta*direction).sum(1) / (direction**2).sum(1))
    if np.max(np.linalg.norm(delta, axis=1)) > 1.75*pitch or np.max(offsets) > 1.6:
        return
    # Only repair a displaced endpoint, anchored by two or more reliable marks.
    if np.count_nonzero(offsets > .55) != 1 or np.max(offsets[1:-1]) > .55:
        return
    scores = _major_contrast(gray, edges, tangent)
    major = scores[::count//2]
    strong = max(9., 2.5*np.median(scores))
    if np.count_nonzero(major > strong) < len(major)-1 or major[np.argmax(offsets)*2] < strong:
        return

    # Intersect the observed shaft with the actual neighboring boundaries.
    ray = tip - base
    length = np.linalg.norm(ray)
    if length < 2*pitch:
        return
    d = (edges - base) @ np.array([ray[1], -ray[0]]) / length
    hits = np.where((d[:-1] >= 0) & (d[1:] < 0))[0]
    if len(hits) != 1:
        return
    i = int(hits[0])
    if d[i] - d[i+1] < .63*pitch:
        return
    t = float(d[i] / (d[i] - d[i+1]))
    crossing = (1-t)*edges[i] + t*edges[i+1]
    if np.linalg.norm(crossing-tip) > 2.4*pitch:
        return
    j = left + i//count
    if not np.allclose(numbers[j:j+2], pair):
        return
    step = (numbers[j+1] - numbers[j]) / count
    low = numbers[j] + (i % count)*step
    return float(low + t*step), float(step), edges[i:i+2], float(low), t


def review(image, prior):
    if (prior.get('read_path') != 'segmented_registered_graduations'
            or prior.get('status') != 'candidate' or prior.get('value') is None
            or prior.get('scale_selection_uncertain') or prior.get('ambiguous_scale')
            or prior.get('channels') or prior.get('active_terminal')
            or len(prior.get('measurements') or []) > 1
            or (prior.get('local_scale_review') or {}).get('status') != 'unchanged'):
        return prior
    shaft = prior.get('needle_body_evidence') or {}
    scale = prior.get('scale_evidence') or {}
    marks = scale.get('marks') or []
    pair = prior.get('anchor_values') or []
    if (not shaft.get('direction_reliable') or not shaft.get('axis_reliable')
            or not scale.get('physical_marks') or scale.get('multiplier') != 1
            or scale.get('unit') != prior.get('unit') or len(marks) < 3 or len(pair) != 2
            or any(m.get('ring_id') != scale.get('ring_id') for m in marks)):
        return prior
    try:
        numbers = np.array([m['value'] for m in marks], float)
        points = np.array([m['xy_normalized'] for m in marks]
                          + [prior['pivot_xy_normalized'], prior['tip_xy_normalized']], float)
    except (KeyError, TypeError, ValueError):
        return prior
    if (points.shape != (len(marks)+2, 2) or not np.isfinite(points).all()
            or not np.isfinite(numbers).all() or not np.all(np.diff(numbers) > 0)
            or not np.allclose(np.diff(numbers), numbers[1]-numbers[0])):
        return prior
    h, w = image.shape[:2]
    if not .45 <= h/w <= 2.5 or w < 440:
        return prior
    size = np.array([1000, round(1000*h/w)])
    anchors = points[:-2]*size
    base, tip = points[-2:]*size
    gray = cv2.cvtColor(cv2.resize(image, tuple(size)), cv2.COLOR_BGR2GRAY)
    matches = []
    for source, row in _cell_rows(gray):
        answer = _locate(gray, row, anchors, numbers, base, tip, pair)
        if answer:
            matches.append((source, *answer))
    if len({m[0] for m in matches}) < 2:
        return prior
    matches.sort(key=lambda m: m[1])
    _, value, step, boundaries, low, fraction = matches[len(matches)//2]
    if (any(abs(m[1]-value) > .18*step or not np.isclose(m[2], step) for m in matches)
            or abs(value-prior['value']) > min(1.5*step, .045*np.ptp(numbers))):
        return prior
    out = dict(prior, value=value, read_path='verified_registered_tick_cells',
               adjacent_tick_values=[low, low+step], fraction_between_ticks=fraction,
               tick_xy_normalized=(boundaries/size).tolist(),
               local_scale_review=dict(status='corrected', reason='displaced_endpoint',
                                       previous_value=prior['value'],
                                       observations=len({m[0] for m in matches})),
               alarm=None, acceptance_passed=False, estimate_only=True)
    if prior.get('measurements'):
        out['measurements'] = [dict(prior['measurements'][0], value=value)]
    return out
