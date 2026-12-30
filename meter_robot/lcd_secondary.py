"""Recheck an unassigned glass or a rotary switch mistaken for a second LCD."""

from collections import defaultdict
import cv2
import numpy as np

from . import lcd_outline, lcd_register_evidence as register
from .fast_match import over_deadline


def _rotary(frame, detections, screen):
    """Require both a verified LCD and a separate circular lower control."""
    if len(detections) != 2:
        return False
    (score, main), (score2, other) = sorted(detections, key=lambda v: -v[0])
    if score < .75 or score2 > .58:
        return False
    w, h = main[2:] - main[:2]
    x, y, r, b = np.rint(other).astype(int)
    if (not (w > 1.3*h and y > main[3] and .78 < (r-x)/max(1, b-y) < 1.24)
            or abs(x+r-main[0]-main[2]) > .56*w or min(r-x,b-y) < 70):
        return False
    glass = np.asarray(screen)*np.tile(frame.shape[1::-1], 2)
    inside = np.minimum(main[2:], glass[2:]) - np.maximum(main[:2], glass[:2])
    if np.min(inside) < 0 or np.prod(inside) < .82*np.prod(glass[2:]-glass[:2]):
        return False
    roi = frame[max(0, y):b, max(0, x):r]
    if min(roi.shape[:2]) < 70:
        return False
    gray = cv2.cvtColor(cv2.resize(roi, (256, 256)), cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(cv2.GaussianBlur(gray, (9, 9), 2), cv2.HOUGH_GRADIENT,
                               1.2, 96, param1=70, param2=32, minRadius=80, maxRadius=135)
    return circles is not None and any(np.linalg.norm(c[:2]-128) < 32 for c in circles[0])


def _points(ink, cells, level):
    """A faint point needs a compact isolated footprint at three contrast levels."""
    hits = defaultdict(list)
    for cut in (.38, .41, .44, .47, .50, .53, .56, .59, .62):
        _, _, stats, centers = cv2.connectedComponentsWithStats(np.uint8(ink > level*cut))
        for i in range(1, len(cells)):
            x, y, w, h = cells[i-1]
            xx, yy, _, hh = cells[i]
            base = .5*(y+h+yy+hh)
            cap = .5*(h+hh)
            for (_, _, dw, dh, area), (cx, cy) in zip(stats[1:], centers[1:]):
                if min(dw,dh) < .026*cap or max(dw,dh) > min(.15*cap, 2.5*min(dw,dh)):
                    continue
                if area <= .51*dw*dh or not base-.1*cap < cy < base+.045*cap:
                    continue
                if x+w-.09*cap < cx < xx+.09*cap:
                    hits[i].append((cut, cx, cy))
    return [i for i, group in hits.items() if len({q[0] for q in group}) >= 3
            and np.ptp(np.array(group)[:, 1:], axis=0).max() < .04*np.median(cells[:, 3])]


def _faint(reader, frame, prior):
    screen = prior['screen_bbox']
    if not _rotary(frame, reader.locate(frame), screen):
        return
    l, t, r, b = np.rint(np.array(screen)*np.tile(frame.shape[1::-1], 2)).astype(int)
    glass = cv2.cvtColor(frame[t:b, l:r], cv2.COLOR_BGR2GRAY)
    h, w = glass.shape
    # Search modest roll and segment slant. Require both the row recognizer
    # and the individually classified electrodes to agree with the same dot.
    votes = defaultdict(set)
    for angle in (0, -3, 3, -6, 6):
        rot = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
        gray = cv2.warpAffine(glass, rot, (w, h), borderMode=cv2.BORDER_REPLICATE)
        for shear in (0, .08, .13):
            shift = np.float32([[1, shear, -h*shear/2], [0, 1, 0]])
            view = cv2.warpAffine(gray, shift, (w, h), borderMode=cv2.BORDER_REPLICATE)
            for aspect in (1.85, 2.1, 2.4):
                if over_deadline():
                    return
                g = cv2.resize(view, (round(170*aspect), 170))
                tile = np.clip((g-np.percentile(g, 74))*4+195, 0, 255).astype('uint8')
                for sign, base, ink, level in register.layers(cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)):
                    if sign < 0:
                        continue
                    for cut in (.39, .45, .50, .53, .57):
                        mask = np.uint8(ink > level*cut)*255
                        for digits, cells, confidence in register.digit_runs(mask, reader.display_ink):
                            if len(digits) < 3 or confidence < .8:
                                continue
                            box = register.bounds(cells)
                            row = np.asarray(prior['primary_row_bbox'])
                            expected = (row*np.tile(frame.shape[1::-1], 2) - [l,t,l,t])
                            expected *= np.tile([tile.shape[1]/w, tile.shape[0]/h], 2)
                            # A leading 1 has no left electrodes. A row box
                            # includes this blank half cell while ink does not.
                            diff = np.abs(box-expected)
                            if digits.startswith('1') and box[0] > expected[0]:
                                pitch = np.median(np.diff(cells[:, 0]+cells[:, 2]))
                                diff[0] = max(0., diff[0]-.75*pitch)
                            if np.max(diff) > .19*np.median(cells[:, 3]):
                                continue
                            if register.far_minus(ink, box, level):
                                continue
                            points = _points(ink, cells, level)
                            if len(points) != 1:
                                continue
                            i = points[0]
                            text = digits[:i]+'.'+digits[i:]
                            forms = register.sequence_words(reader, base, ink, cells, digits)
                            if forms.count(text) >= 2 and not any(v.startswith('-') for v in forms):
                                votes[text].add((angle, shear, aspect))
    if len(votes) != 1:
        return
    text, views = next(iter(votes.items()))
    if len({v[2] for v in views}) >= 2 and len({v[:2] for v in views}) >= 2:
        return text, prior['primary_row_bbox'], screen, len(views)


def _tilted(reader, frame):
    # Only a single physical pane may have several consistent outline proposals.
    panes = []
    for q in lcd_outline.glasses(frame):
        dx, dy = q[1] - q[0]
        if dx > 125 and .12*dx < abs(dy) < .85*dx and cv2.contourArea(q) > .012*frame.shape[0]*frame.shape[1]:
            panes.append(q)
    if not 2 <= len(panes) <= 8:
        return
    size = np.array(frame.shape[1::-1])
    if any(np.max(np.linalg.norm(p-panes[0], axis=1)) > .12*np.linalg.norm(p[1]-p[0]) for p in panes):
        return
    results = []
    for index, q in enumerate(panes):
        tile, warp = lcd_outline.rectify(frame, q)
        for aspect in (1.75, 2., 2.25):
            if over_deadline():
                return
            scaled = cv2.resize(tile, (round(180*aspect), 180))
            pane = register.pane_for(scaled, None, {})
            hit = register.focused_register(reader, pane)
            if not hit:
                continue
            text, row, _, polarity = hit
            if (polarity < 0 or text.count('.') != 1 or len(text.strip('-').replace('.', '')) < 3
                    or not text.strip('-').replace('.', '').isdigit()):
                continue
            l, t, r, b = np.array(pane.global_box(row))*[360, 128, 360, 128]
            points = np.float32([[[l,t], [r,t], [r,b], [l,b]]])
            xy = cv2.perspectiveTransform(points, np.linalg.inv(warp))[0] / size
            bbox = np.r_[xy.min(0), xy.max(0)].clip(0, 1)
            results.append((text, index, aspect, bbox))
    if (len({r[0] for r in results}) != 1 or len({r[1] for r in results}) < 2
            or len({r[2] for r in results}) < 2 or len(results) < 4):
        return
    boxes = np.stack([r[3] for r in results])
    if np.max(np.ptp(boxes, axis=0)) > .05:
        return
    q = panes[0] / size
    return results[0][0], np.median(boxes, axis=0).tolist(), np.r_[q.min(0), q.max(0)].tolist(), len(results)


def review(engine, image, prior):
    if (prior.get('status') != 'unreadable' or prior.get('value') is not None or over_deadline()
            or min(image.shape[:2]) < 175 or any(prior.get(k) for k in
                ('channels', 'measurements', 'active_terminal', 'target_face', 'adjacent_display_clipped',
                 'display_state', 'scale_selection_uncertain', 'unit', 'observed_unit', 'requested_quantity'))):
        return prior
    if (prior.get('kind') == 'digital' and prior.get('reason') == 'multiple_displays'
            and prior.get('displays_found') == 2 and prior.get('screen_bbox')
            and prior.get('primary_row_bbox') and (prior.get('screen_confidence') or 0) > .72
            and (prior.get('primary_row_confidence') or 0) > .45):
        method = 'glass_above_verified_rotary'
        hit = _faint(engine.digital, image, prior)
    elif (prior.get('kind') == 'pointer' and prior.get('reason') in
          ('Ambiguous scale span', 'need at least three visible scale labels', 'Uncertain dial keypoints')
          and (prior.get('distinct_numeric_labels_in_best_view') or 0) < 2
          and len((prior.get('localization') or {}).get('face_boxes') or []) <= 1):
        method = 'tilted_glass_register'
        hit = _tilted(engine.digital, image)
    else:
        return prior
    if not hit or over_deadline():
        return prior
    word, box, screen, votes = hit
    return dict(kind='digital', instrument_type='digital_meter', status='candidate', unit=None,
                text=word, value=float(word), digit_string=word.replace('.', '').lstrip('-'),
                bbox=box, screen_bbox=screen, reading_bbox=box, read_path=method,
                classification=dict(family='digital', source=method, initial_family=prior.get('kind')),
                original_refusal=prior.get('reason'), confirming_views=votes, estimate_only=True,
                alarm=None, acceptance_passed=False)
