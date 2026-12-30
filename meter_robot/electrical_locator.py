"""Secondary face localization and optical confirmation for unresolved dials.

Pose is a proposal, never a scale calibration. Only directly aligned, printed
graduations corroborated on both sides of the shaft can supply a reading.
"""
from itertools import combinations

import cv2
import numpy as np

from .dial_target import assigned_box, same_face
from .measurement_units import UNIT_QUANTITY, inspection_result, quantity_matches
from .scale_numeral import label_chips
from .unit_glyph import isolated_glyph


def eligible(prior):
    if prior.get('status') != 'unreadable' or prior.get('value') is not None:
        return False
    if prior.get('kind') not in ('unknown', 'pointer'):
        return False
    blocked = ('display_state', 'state', 'scale_selection_uncertain', 'active_range', 'active_terminal',
               'ambiguous_scale', 'value_bounds', 'measurements', 'channels', 'alarm')
    return not any(prior.get(k) for k in blocked) and prior.get('reason') not in (
        'undivided_scale_interval', 'multiple_dials', 'multiple_matching_measurements',
        'requested_quantity_not_visible', 'multiple_displays')


def proposals(model, image, device, *, resolution=512):
    from .fast_match import frame_proposals
    return frame_proposals(model, image, ("electrical", device, resolution),
                           lambda: _detect_faces(model, image, device, resolution))


def _detect_faces(model, image, device, resolution):
    result = model.predict(image, imgsz=resolution, conf=.25, device=device, verbose=False, max_det=12)[0]
    if not len(result.boxes) or result.keypoints is None:
        return []
    size = np.asarray(image.shape[1::-1])
    faces = []
    for box, score, kp in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(),
                              result.keypoints.data.cpu().numpy()):
        box = np.rint(np.clip(box, 0, np.tile(size, 2))).astype(int)
        w, h = box[2:] - box[:2]
        if min(w, h) < 40 or not .45 < w/h < 3.2:
            continue
        norm = (box/np.tile(size, 2)).tolist()
        if any(same_face(norm, f['bbox']) for f in faces):
            continue
        axis = kp[:2, :2]
        valid = (np.min(kp[:2, 2]) >= .5 and np.linalg.norm(axis[1]-axis[0]) > .12*min(w, h)
                 and np.all(axis >= box[:2]) and np.all(axis <= box[2:]))
        faces.append(dict(bbox=norm, score=float(score),
                          axis_hint=(axis/size).tolist() if valid else None))
    return faces


def pigment_axis(view, hint):
    """Fit a narrow red ridge, with local background subtraction on both sides."""
    h, w = view.shape[:2]
    if hint[0, 1] - hint[1, 1] < .18*h:
        return None
    mid = np.mean(hint, axis=0)
    slope = (hint[0, 0] - hint[1, 0])/(hint[0, 1] - hint[1, 1])
    if abs(slope) > 1.15:
        return None
    r = view[:, :, 2].astype('f') - view[:, :, 1]
    r = cv2.GaussianBlur(r, (5, 5), 1.2)
    d = round(.04*w)
    strength = r - np.maximum(np.roll(r, d, axis=1), np.roll(r, -d, axis=1))
    y = np.arange(round(.31*h), round(.89*h))
    positions = mid[0]+slope*(y-mid[1])
    x = np.arange(w)[None, :]
    allowed = (abs(x-positions[:, None]) < .16*w) & (x >= d) & (x < w-d)
    masked = np.where(allowed, strength[y], -1)
    best = masked.argmax(1)
    use = masked.max(1) > 7
    for _ in range(3):
        if use.sum() < .28*h or np.ptp(y[use]) < .42*h:
            return None
        vx, vy, px, py = cv2.fitLine(np.float32(np.c_[best[use], y[use]]), cv2.DIST_HUBER, 0, .01, .01).ravel()
        if abs(vy) < .60:
            return None
        m, c = float(vx/vy), float(px-py*vx/vy)
        use &= abs(best-(m*y+c)) < .016*w
    if (use.sum() < .28*h or np.count_nonzero(use & (y < .48*h)) < .06*h
            or np.count_nonzero(use & (y > .68*h)) < .09*h
            or abs(np.arctan(m)-np.arctan(slope)) > .38):
        return None
    return m, c


def printed_marks(gray, numeral, expired):
    """Rotate oblique labels into the text reader, preserving decimal points."""
    h,w = gray.shape
    result = []
    for angle in (0, -15, 15, -30, 30, -8, 8):
        if expired():
            return []
        mat = cv2.getRotationMatrix2D((w*.5, h*.8), angle, 1)
        rot = cv2.warpAffine(gray, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
        for word, conf, quad in label_chips(rot, lambda p: p[1] < .64, numeral):
            xy = np.r_[np.mean(quad, axis=0)*[w, h], 1.]
            x,y = cv2.invertAffineTransform(mat) @ xy
            if .04*w < x < .96*w and .04*h < y < .61*h:
                result.append((float(word), float(x), float(y), float(conf)))
    return result


def aligned_mark(marks, axis, size):
    """The same pitch in value per chord must hold on opposite sides.

    Constrain the result to a directly observed label. No global range,
    assumed zero, endpoint prediction or unbracketed extrapolation is used.
    """
    w,h = size
    m,c = axis
    possible = {}
    for center in marks:
        val,x,y,_ = center
        if abs(x-m*y-c) > .018*w:
            continue
        for a,b in combinations(sorted(marks, key=lambda t: t[1]), 2):
            if not a[1]+.085*w < x < b[1]-.085*w:
                continue
            if min(a[2], b[2]) < y-.12*h or max(a[2], b[2]) > y+.29*h:
                continue
            left = np.array([x-a[1], y-a[2]])
            right = np.array([b[1]-x, b[2]-y])
            if np.dot(left,right) < .63*np.linalg.norm(left)*np.linalg.norm(right):
                continue
            low = (val-a[0])/np.linalg.norm(left)
            high = (b[0]-val)/np.linalg.norm(right)
            if low*high <= 0 or not .85 < low/high < 1.18:
                continue
            # Among consistent supports, prefer the closest printed neighbors.
            old = possible.get(val)
            if old is None or b[1]-a[1] < old[-1][1]-old[0][1]:
                possible[val] = [a,center,b]
    return next(iter(possible.values())) if len(possible) == 1 else None


def review(reader, image, prior, model):
    if not eligible(prior) or reader._over_budget():
        return prior
    faces = proposals(model, image, reader.device)
    if not faces:
        return prior
    result = dict(prior, electrical_face_proposals=faces)
    owner = assigned_box(prior)
    chosen = [f for f in faces if owner is None or same_face(f['bbox'], owner)]
    if len(chosen) != 1 or reader._over_budget():
        return result
    face = chosen[0]
    if face['axis_hint'] is None or face['score'] < .4:
        return result
    size = np.asarray(image.shape[1::-1])
    x,y,r,b = np.rint(np.asarray(face['bbox'])*np.tile(size,2)).astype(int)
    w,h = 520, round(520*(b-y)/(r-x))
    view = cv2.resize(image[y:b,x:r], (w,h), interpolation=cv2.INTER_CUBIC)
    hint = (np.array(face['axis_hint'])*size-[x,y])*[w/(r-x),h/(b-y)]
    axis = pigment_axis(view, hint)
    if axis is None or reader._over_budget():
        return result
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    letter = isolated_glyph(gray, [])
    if not letter or letter[1] < .78:
        return result
    unit = letter[0]
    if any(u and u != unit for u in (prior.get('unit'), prior.get('observed_unit'),
                                    (prior.get('target_face') or {}).get('unit'))):
        return result
    if reader.target_quantity and not quantity_matches(UNIT_QUANTITY[unit], reader.target_quantity):
        return result
    optical = reader.optical_dial
    if optical is None:
        return result
    marks = printed_marks(gray, optical.numeral, reader._over_budget)
    triple = aligned_mark(marks, axis, (w,h))
    if not triple or reader._over_budget():
        return result
    def project(point):
        return ((np.array(point)*[(r-x)/w,(b-y)/h]+[x,y])/size).tolist()
    shaft = [project([axis[0]*v+axis[1],v]) for v in (.83*h,.34*h)]
    evidence = [dict(value=t[0], xy=project(t[1:3]), confidence=t[3]) for t in triple]
    reading = dict(kind='pointer', status='candidate', value=triple[1][0], unit=unit, observed_unit=unit,
                   unit_source='isolated_face_glyph', quantity=UNIT_QUANTITY[unit], estimate_only=True,
                   instrument_type={'V':'voltmeter', 'A':'ammeter'}[unit], classification=prior.get('classification'),
                   read_path='pigment_axis_printed_mark', confidence_calibrated=False,
                   acceptance_passed=False, alarm=None, electrical_face_proposals=faces,
                   target_face=dict(bbox=face['bbox'], source='electrical_face_pose', unit=unit),
                   visible_shaft_xy_normalized=shaft, printed_bracket=evidence)
    return inspection_result(reading, reader.target_quantity)
