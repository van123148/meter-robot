"""Estimate a pointer reading from two printed values on opposite sides of the needle."""
import math
import re

import cv2
import numpy as np

from .dial_labels import printed_unit, read_labels
from .dial_scene import face_geometry
from .needle_geometry import refine_needle
from .pointer_mask import SIZE, dial_geometry
from .sector_print import gradients, graduation_geometry, scale_numbers
from .sector_ray import sweep_sector
from .sector_stroke import find_stroke
from .sector_trace import scales_agree


def local_dimensions(tokens, view, center, matrix, edge):
    """Only consider writing on this face, in rectified scale coordinates.

    A whole-frame crop can contain additional dials. The distance here is
    measured in tick radii relative to this pivot, never in screen pixels.
    """
    limit = min(1.52, max(1.18, edge + .24))
    delta = np.array([SIZE, SIZE]) / np.asarray(view.shape[1::-1])
    selected = []
    for box, word, score in tokens:
        polygon = np.asarray(box, float)
        if polygon.shape != (4,2) or not np.isfinite(polygon).all():
            continue
        q = (polygon * delta - center) @ matrix.T
        if np.linalg.norm(q.mean(0)) > limit:
            continue
        if np.median(np.linalg.norm(q,axis=1)) > limit+.105:
            continue
        selected.append((box, word, score))
    return selected


def local_sources(tokens, unit, scale, scene_point, view):
    centers = []
    if unit is None and scale == 1.:
        return centers
    for box, word, conf in tokens:
        u,f,_ = printed_dimensions([(box,word,conf)])
        if (u is not None and u==unit) or (f!=1 and f==scale):
            centers.append(scene_point(np.mean(box,axis=0)*SIZE/np.array(view.shape[1::-1])))
    return centers


def printed_positions(center, matrix, pair):
    """Centroids of the characters, not asserted tick locations."""
    try:
        offsets = np.array([[p.radius*math.cos(p.angle),p.radius*math.sin(p.angle)] for p in pair])
        pts = np.linalg.solve(matrix, offsets.T).T + center
    except np.linalg.LinAlgError:
        return
    if np.isfinite(pts).all() and np.all(pts>=0) and np.all(pts<=SIZE):
        return pts


def plausible_neighbors(a, b):
    """An odometer/serial number cannot calibrate a dial against a small label.

    Keep genuine high-valued adjacent ticks. A scale spanning a zero and
    a five-digit value needs an independently supported scale, outside
    this two-word fallback.
    """
    lo, hi = sorted([abs(a), abs(b)])
    if not np.isfinite([lo,hi]).all():
        return False
    if hi >= 10000 and (lo == 0 or hi >= 100 * lo):
        return False
    return True


def bracketing_pair(labels, needle_angle):
    sides = []
    for label in labels:
        if label.value is None or label.confidence < .38 or not .33 < label.radius < 1.48:
            continue
        delta = (label.angle - needle_angle + math.pi) % math.tau - math.pi
        sides.append((delta, label))
    best = None
    for left_angle, left in sides:
        if left_angle > 1e-9:
            continue
        for right_angle, right in sides:
            gap = right_angle - left_angle
            if right_angle < -1e-9 or not .055 < gap < math.pi or left.value == right.value:
                continue
            if not plausible_neighbors(left.value, right.value):
                continue
            radial_gap = abs(left.radius - right.radius)
            if left.ink != right.ink or radial_gap > .36:
                continue
            # A stronger OCR score must not let a distant pair skip a closer
            # observed number on this ring. The two marks must really flank the
            # needle locally, rather than merely have a cheap global pair cost.
            if any(left_angle+1e-7 < theta < right_angle-1e-7 and
                   mark.ink == left.ink and abs(mark.radius-(left.radius+right.radius)/2) < .18
                   for theta,mark in sides):
                continue
            # Prefer nearby, similarly printed marks, with stronger OCR breaking ties.
            cost = gap + 2.2 * radial_gap + .55 * (2 - left.confidence - right.confidence)
            if best is None or cost < best[0]:
                fraction = float(np.clip(-left_angle/gap, 0., 1.))
                best = (cost, left, right, fraction)
    if best is None:
        return None
    _, left, right, fraction = best
    return left, right, fraction


def printed_dimensions(tokens):
    units = set()
    factors = set()
    for _, word, confidence in tokens:
        if confidence < .38:
            continue
        text = word.strip().replace(' ', '')
        mult = re.fullmatch(r'[×xX✕](\d+(?:[.,]\d+)?)([^\d\s]*)', text)
        if mult:
            factor = float(mult[1].replace(',', '.'))
            if factor > 0:
                factors.add(factor)
            text = mult[2]
        unit = printed_unit(text)
        if unit:
            units.add(unit)
    unit = next(iter(units)) if len(units) == 1 else None
    return unit, next(iter(factors)) if len(factors) == 1 else 1., len(units)>1 or len(factors)>1


def _rotated_tokens(ocr, view, angle):
    h,w=view.shape[:2]
    transform=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),angle,1.)
    rotated=cv2.warpAffine(view,transform,(w,h),borderMode=cv2.BORDER_REPLICATE)
    tokens=ocr.readtext(rotated,detail=1,paragraph=False,text_threshold=.38,
                        low_text=.20,min_size=7,mag_ratio=1.35)
    undo=cv2.invertAffineTransform(transform)
    return [(cv2.transform(np.asarray([box],dtype='float32'),undo)[0],word,conf)
            for box,word,conf in tokens]


def _corroborated_unit(tokens, size):
    # If a low-confidence OCR box joins the unit and a scale numeral, look for
    # the same letters at the same location in another view before using it.
    matches=set()
    for box,word,score in tokens:
        for part in word.split():
            unit=printed_unit(part)
            if not unit or len(part)<2 or score<.05:
                continue
            pos=np.mean(box,axis=0)/size
            for other,text,confidence in tokens:
                if text==word or confidence<.32 or len(text)!=len(part):
                    continue
                if np.linalg.norm(np.mean(other,axis=0)/size-pos)>.16:
                    continue
                if sum(a!=b for a,b in zip(part.casefold(),text.casefold()))<=1:
                    matches.add(unit)
    return next(iter(matches)) if len(matches)==1 else None


def _consensus(candidates):
    """Select an observed needle geometry supported by other optical measurements."""
    def score(candidate):
        span=abs(np.diff(candidate['anchor_values'])[0])
        distances=[abs(other['printed_value']-candidate['printed_value'])/max(span,1e-12)
                   for other in candidates]
        support=[d for d in distances if d<=.25]
        return (-len(support),sum(support),candidate['geometry_method']=='estimated_pose')
    return min(candidates,key=score)


def _region_geometry(reader, pose, crop, view, tokens):
    ticks, needle = reader.mask.probabilities(crop)
    measured = dial_geometry(ticks, needle)
    if measured is not None:
        yield 'rectified_tick_ring', measured
    hub = face_geometry(crop, needle)
    if hub is not None:
        yield 'visible_needle_and_hub', hub
    observations = [(word,float(c),np.mean(box,axis=0)/view.shape[1::-1]) for box,word,c in tokens]
    features = gradients(crop)
    if features is not None:
        size = np.array(features[0].shape[::-1])
        numbers = scale_numbers(observations, size)
        fan = graduation_geometry(crop, features, numbers)
        if fan is not None:
            center, radius, ray = fan[:3]
            # Map the square segmentation coordinates back to the physical aspect ratio.
            matrix = np.diag(size / (SIZE*radius))
            yield 'converging_graduations', (center/size*SIZE, matrix, ray[2]/size*SIZE, ray[1])
    if reader.scene is not None:
        measured = reader.scene.geometry(crop, ticks, needle)
        if measured is not None:
            yield 'detected_needle_mask', measured
    pred = pose.predict(crop,conf=.25,imgsz=416,verbose=False)[0]
    if pred.keypoints is None or len(pred.keypoints.xy)!=1:
        return
    points,_ = refine_needle(crop,pred.keypoints.xy[0].cpu().tolist())
    start,center,end,tip = np.asarray(points)
    radius = (np.linalg.norm(start-center)+np.linalg.norm(end-center))/2
    if radius < 4 or np.linalg.norm(tip-center) < 3:
        return
    size = np.array(crop.shape[1::-1])
    angle = math.atan2(*(tip-center)[::-1])
    yield 'estimated_pose', (center/size*SIZE, np.diag(size/(SIZE*radius)), tip/size*SIZE, angle)


def _regions(shape, localization):
    h,w = shape[:2]
    boxes = list(localization.get('face_boxes', []))
    if localization.get('scale_window') is not None:
        boxes.append(localization['scale_window'])
    boxes.append([0,0,1,1])
    used = []
    for box in boxes:
        a = np.clip(np.asarray(box,dtype=float),0.,1.)
        if any(np.max(abs(a-b))<.045 for b in used):
            continue
        used.append(a)
        x,y,r,b = np.rint(a*[w,h,w,h]).astype(int)
        if min(r-x,b-y)>=32:
            yield x,y,r,b


def registered_local_bracket(tracer, image):
    """Read the current shaft against graduations registered to the current printed face."""
    if tracer is None:
        return None
    matches=tracer.candidates(image)
    if not matches:
        return None
    score,marks,counter,unit_ok,_,ink,_,unit_box=matches[0]
    line=find_stroke(image,marks,(counter,unit_box))
    if line is None:
        line=sweep_sector(image,marks,counter,unit_box,allow_estimate=True)
    if line is None:
        return None
    # The measured shaft ends on the polyline between printed graduations.
    # Compute angles in pixel space around the fitted arc centre.
    size=np.array(image.shape[1::-1],float)
    points=marks[:,1:]*size
    centered=points-points.mean(axis=0)
    system=np.column_stack((2*centered,np.ones(len(marks))))
    fit,_,rank,_=np.linalg.lstsq(system,(centered**2).sum(axis=1),rcond=None)
    if rank<3:
        return None
    pivot=points.mean(axis=0)+fit[:2]
    relative=points-pivot
    angles=np.unwrap(np.arctan2(relative[:,1],relative[:,0]))
    if not (np.all(np.diff(angles)>0) or np.all(np.diff(angles)<0)):
        return None
    tip=np.asarray(line['tip'])*size-pivot
    theta=math.atan2(tip[1],tip[0])
    theta+=round((angles.mean()-theta)/math.tau)*math.tau
    bracket=next((i for i in range(len(marks)-1)
                  if min(angles[i:i+2])-1e-7<=theta<=max(angles[i:i+2])+1e-7),None)
    if bracket is None:
        return None
    a,b=marks[bracket:bracket+2,0].tolist()
    fraction=float(np.clip((theta-angles[bracket])/(angles[bracket+1]-angles[bracket]),0.,1.))
    value=a+fraction*(b-a)
    unit_ok=unit_ok or any(other[3] and other[0]>=.4*score and scales_agree(marks,other[1]) for other in matches[1:])
    uncertain=any(other[0]>=.7*score and not scales_agree(marks,other[1]) for other in matches[1:])
    return dict(kind='pointer',status='candidate',read_path='local_angular_bracket',estimate_only=True,
                value=value,printed_value=value,unit='mA' if unit_ok else None,multiplier=1.,
                reading_basis='with_unit' if unit_ok else 'printed_scale',scale_selection_uncertain=uncertain,
                geometry_method='registered_print_and_visible_shaft',anchor_source='matched_print',
                anchor_values=[a,b],anchor_xy_normalized=marks[bracket:bracket+2,1:].tolist(),
                angular_fraction=fraction,numeral_agreement=float(ink),observed_scale_interval=[min(a,b),max(a,b)],
                pivot_xy_normalized=(pivot/size).tolist(),tip_xy_normalized=line['tip'],
                bbox=[0.,0.,1.,1.],confidence=None,confidence_calibrated=False,experimental=True,
                acceptance_passed=False,alarm=None)


def estimate_local_bracket(reader, pose, image, localization):
    if len(localization.get('face_boxes', []))>1:
        return None
    registered=registered_local_bracket(reader.traced_sector,image)
    if registered is not None:
        return registered
    h,w = image.shape[:2]
    pose_result = None
    uncovered_geometry = None
    for x,y,r,b in _regions(image.shape,localization):
        crop = image[y:b,x:r]
        scale = 720/max(crop.shape[:2])
        view = cv2.resize(crop,(max(1,round((r-x)*scale)),max(1,round((b-y)*scale))),
                          interpolation=cv2.INTER_CUBIC if scale>1 else cv2.INTER_AREA)
        tokens = reader.ocr.readtext(view,detail=1,paragraph=False,text_threshold=.4,
                                     low_text=.22,mag_ratio=1.25,width_ths=.20)
        alternatives = None
        if sum(bool(re.fullmatch(r"[' ]*[+-]?[\d.,]+[' ]*",t[1])) for t in tokens)<3:
            alternatives=_rotated_tokens(reader.ocr,view,-12)
            tokens=tokens+alternatives
        candidates=[]
        geometries = {}
        for method, (center, matrix, tip, angle) in _region_geometry(reader, pose, crop, view, tokens):
            labels = read_labels(view,tokens,center,matrix,SIZE)
            pair = bracketing_pair(labels,angle)
            edge = max(q.radius for q in pair[:2]) if pair else 1.
            nearby = local_dimensions(tokens,view,center,matrix,edge)
            unit, multiplier, uncertain = printed_dimensions(nearby)
            if pair is None:
                if uncovered_geometry is None and method!='estimated_pose' and not uncertain:
                    shift=np.array([x,y]);size=np.array([r-x,b-y]);frame=np.array([w,h])
                    uncovered_geometry=dict(kind='pointer',status='unreadable',value=None,unit=unit,
                        multiplier=multiplier,read_path='local_angular_bracket',bbox=[x/w,y/h,r/w,b/h],
                        pivot_xy_normalized=((np.asarray(center)/SIZE*size+shift)/frame).tolist(),
                        tip_xy_normalized=((np.asarray(tip)/SIZE*size+shift)/frame).tolist(),
                        estimate_only=True,experimental=True,confidence=None,confidence_calibrated=False,
                        acceptance_passed=False,alarm=None)
                continue
            a,z,f = pair
            coords = printed_positions(center, matrix, (a,z))
            if coords is None:
                continue
            marks = [float(a.value),float(z.value)]
            raw = marks[0]+f*(marks[1]-marks[0])
            def scene_point(point):
                return ((np.asarray(point)/SIZE*[r-x,b-y]+[x,y])/[w,h]).tolist()
            result = dict(kind='pointer',status='candidate',read_path='local_angular_bracket',
                          value=float(raw*multiplier),unit=unit,estimate_only=True,
                          scale_selection_uncertain=uncertain,printed_value=raw,
                          multiplier=multiplier,anchor_values=marks,angular_fraction=f,
                          anchor_text=[a.text,z.text],anchor_ocr_confidence=[a.confidence,z.confidence],
                          bracket_numerals_xy=[scene_point(pt) for pt in coords],
                          bracket_radius=[round(float(pt.radius),5) for pt in (a,z)],
                          bracket_unit_scope='rectified_face',
                          bracket_unit_xy=local_sources(nearby,unit,multiplier,scene_point,view),
                          geometry_method=method,bbox=[x/w,y/h,r/w,b/h],
                          pivot_xy_normalized=scene_point(center),tip_xy_normalized=scene_point(tip),
                          confidence=None,confidence_calibrated=False,experimental=True,
                          acceptance_passed=False,alarm=None)
            if method != 'estimated_pose':
                candidates.append(result)
                geometries[method] = (center,matrix,edge)
                if len(candidates)>=3:
                    break
            elif pose_result is None:
                pose_result = result
        if candidates:
            best=_consensus(candidates)
            if best['unit'] is None and not best['scale_selection_uncertain']:
                extra=_rotated_tokens(reader.ocr,view,12)
                all_tokens=tokens+extra
                if alternatives is None:
                    all_tokens+=_rotated_tokens(reader.ocr,view,-12)
                all_tokens = local_dimensions(all_tokens,view,*geometries[best['geometry_method']])
                unit,multiplier,uncertain=printed_dimensions(all_tokens)
                if unit is None and not uncertain:
                    unit=_corroborated_unit(all_tokens,np.array(view.shape[1::-1]))
                best['bracket_unit_xy']=local_sources(all_tokens,unit,multiplier,scene_point,view)
                best.update(unit=unit,multiplier=multiplier,value=best['printed_value']*multiplier,
                            scale_selection_uncertain=uncertain)
            best['reading_basis']='printed_scale' if best['unit'] is None else 'with_unit'
            best['observed_scale_interval']=[v*best['multiplier'] for v in sorted(best['anchor_values'])]
            return best
    if pose_result is not None:
        pose_result['reading_basis']='printed_scale' if pose_result['unit'] is None else 'with_unit'
        pose_result['observed_scale_interval']=[v*pose_result['multiplier'] for v in sorted(pose_result['anchor_values'])]
    elif uncovered_geometry is not None:
        from .occluded_scale import recover_occluded_scale
        recovered=recover_occluded_scale(image,uncovered_geometry,reader.ocr)
        if recovered.get('value') is not None or recovered.get('occlusion'):
            return recovered
    return pose_result
