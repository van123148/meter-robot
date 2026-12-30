"""Read a pressure scale on one detected face using a segmented hub and a tip ray."""
import cv2
import numpy as np

from .dial_labels import PASCALS, read_labels, read_scale, printed_unit
from .pointer_mask import SIZE
from .pressure_ticks import physical_tick_values
from .pressure_bracket import pressure_bracket
from .pressure_rings import dual_pressure_scale
from .needle_geometry import refine_needle


def ambiguous_scale_decimal(labels, marks):
    """Check whether a decimal numeral and the integer fit describe the same ring."""
    if any(not float(v).is_integer() for v in marks):
        return False
    anchors = [s for s in labels if s.value in marks and s.confidence >= .48]
    for label in labels:
        if not .46 < label.radius < 1.30 or label.confidence < .46:
            continue
        ring = [s for s in anchors if s.ink == label.ink and abs(s.radius - label.radius) < .19]
        if len({s.value for s in ring}) < 2:
            continue
        if label.value and not label.value.is_integer():
            for anchor in ring:
                distance = abs((anchor.angle - label.angle + np.pi) % (2 * np.pi) - np.pi)
                if distance < .13 and any(abs(label.value * k - anchor.value) < 1e-6 for k in (10, 100)):
                    return True
        word = label.text.strip(" '()[]=~_")
        if (0 in marks and len(word) > 1 and word.startswith('0')
                and word.isdecimal() and int(word) > 0):
            return True
    return False


def recover_decimal_scale(observations, angle):
    """Recover a decimal grid only when OCR saw the point and the same cell without it."""
    period = 2 * np.pi
    units = {printed_unit(s.text) for s in observations if s.confidence >= .55}
    units.intersection_update(PASCALS)
    if len(units) != 1:
        return None
    cells = {}
    exemplars = []
    for label in observations:
        if not .45 < label.radius < 1.34 or label.confidence < .48:
            continue
        word = label.text.strip(" '()[]=~_").replace(",", ".")
        if 1 <= len(word) <= 2 and word.isdecimal():
            cells.setdefault(word, []).append(label)
        elif len(word) == 3 and word[1] == "." and label.value and not label.value.is_integer():
            exemplars.append((word, label))
    hypotheses = []
    for word, exemplar in exemplars:
        def same_cell(label):
            return (abs((label.angle - exemplar.angle + np.pi) % period - np.pi) < .09
                    and abs(label.radius - exemplar.radius) < .13)
        if not any(same_cell(s) for s in cells.get(word.replace(".", ""), [])):
            continue
        for index in range(1, 6):
            step = exemplar.value / index
            anchors = []
            for i in range(8):
                value = i * step
                if abs(value * 10 - round(value * 10)) > .001:
                    break
                digits = format(value, ".1f").replace(".", "") if i else "0"
                choices = [s for s in cells.get(digits, [])
                           if abs(s.radius - exemplar.radius) < .17 and s.ink == exemplar.ink]
                if not choices:
                    break
                anchors.append(max(choices, key=lambda s: s.confidence))
            if len(anchors) < 4 or index >= len(anchors) or not same_cell(anchors[index]):
                continue
            angles = np.array([s.angle for s in anchors])
            values = [round(i * step, 4) for i in range(len(anchors))]
            for sign in (1, -1):
                gaps = (sign * np.diff(angles)) % period
                positions = np.r_[0., np.cumsum(gaps)]
                needle = (sign * (angle - angles[0])) % period
                if (min(gaps) < .22 or max(gaps) > 1.8 or max(gaps) > 1.65 * min(gaps)
                        or positions[-1] > 5.85 or needle > positions[-1]):
                    continue
                estimate = float(np.interp(needle, positions, values))
                hypotheses.append((len(anchors), estimate, values))
    if not hypotheses:
        return None
    count, estimate, values = max(hypotheses, key=lambda entry: entry[0])
    if any(abs(other - estimate) > .02 * np.ptp(values) for n, other, _ in hypotheses if n == count):
        return None
    return round(estimate, 3), units.pop(), values


def repeated_decimal_labels(labels, angle):
    """Use two different explicit decimal marks confirmed by separate undotted views."""
    units={printed_unit(s.text) for s in labels if s.confidence>.65 and printed_unit(s.text) in PASCALS}
    if len(units)!=1:return None
    clean=lambda s:s.text.strip(" '\"()[]=~_").replace(",",".")
    decimal=[s for s in labels if s.value and not s.value.is_integer() and len(clean(s))==3
             and clean(s)[0:2]=='0.' and s.confidence>=.49 and .36<s.radius<1.25]
    best={}
    for mark in decimal:
        same=[s for s in labels if clean(s)==clean(mark).replace('.','') and s.confidence>.48
              and abs(s.radius-mark.radius)<.10
              and abs((s.angle-mark.angle+np.pi)%(2*np.pi)-np.pi)<.09]
        if same:best[mark.value]=mark
    if len(best)<2:return None
    exemplar=next(iter(best.values()))
    for mark in labels:
        word=clean(mark)
        if (len(word)==2 and word[0]=='0' and word.isdigit() and int(word)>0
                and mark.confidence>.79 and .36<mark.radius<1.25
                and mark.ink==exemplar.ink and abs(mark.radius-exemplar.radius)<.14):
            best.setdefault(int(word)/10,mark)
    if len(best)<3:return None
    values=np.array(sorted(best))
    if np.ptp([best[v].radius for v in values])>.17:return None
    positions=np.unwrap([best[v].angle for v in values])
    increments=np.diff(positions)
    slopes=increments/np.diff(values)
    if min(slopes)<=0 or max(slopes)>1.20*min(slopes) or np.ptp(positions)>5.60:return None
    theta=positions.mean()+(angle-positions.mean()+np.pi)%(2*np.pi)-np.pi
    if not positions[0]<=theta<=positions[-1]:return None
    return round(float(np.interp(theta,positions,values)),4),units.pop(),values.tolist()


def needle_axis(image, segmenter, device):
    h,w=image.shape[:2]
    pred=segmenter.predict(image,device=device,imgsz=640,conf=.34,verbose=False)[0]
    if pred.masks is None:return None
    candidates=[]
    for poly,confidence in zip(pred.masks.xy,pred.boxes.conf.cpu().numpy()):
        if len(poly)<3:continue
        mask=np.zeros((SIZE,SIZE),np.uint8)
        cv2.fillPoly(mask,[np.round(poly/[w,h]*SIZE).astype('int32')],1)
        y,x=np.nonzero(mask)
        if len(x)<28:continue
        xy=np.column_stack((x,y)).astype('float32')
        axis=cv2.fitLine(xy,cv2.DIST_HUBER,0,.01,.01).ravel()
        vec,origin=axis[:2],axis[2:];perp=np.array([-vec[1],vec[0]])
        radius=cv2.distanceTransform(mask,cv2.DIST_L2,5)
        pos=((xy-origin)@vec)
        lo,hi=np.percentile(pos,[1,99]);length=hi-lo
        if not .24*SIZE<length<.93*SIZE:continue
        # Wide counterweights are common. Score radius maxima close to the
        # face centre instead of assuming the thinner end starts at image centre.
        near=np.linalg.norm(xy-SIZE*.5,axis=1)
        score=radius[y,x]*np.exp(-(near/(.15*SIZE))**2)
        hub=xy[score>=.93*score.max()].mean(0)
        if np.linalg.norm(hub-SIZE*.5)>.15*SIZE:continue
        hub_ax=float((hub-origin)@vec)
        a,b=hub_ax-lo,hi-hub_ax
        if min(a,b)<-.04*SIZE or max(a,b)<.21*SIZE:continue
        # A measuring pointer tapers towards its tick; the opposite end
        # typically terminates in a much wider counterweight.
        ends=[]
        for near_end in (pos<=lo+.18*length,pos>=hi-.18*length):
            thickness=(xy[near_end]-origin)@perp
            ends.append(np.ptp(thickness))
        sign=1 if b>a else -1
        far_width,short_width=ends[1 if sign==1 else 0],ends[0 if sign==1 else 1]
        if min(a,b)>.8*max(a,b) or far_width>max(5,1.2*short_width):continue
        tip=origin+(hi if sign==1 else lo)*vec
        if abs((hub-origin)@perp)>6:continue
        candidates.append((float(confidence),hub.astype(float),tip.astype(float)))
    candidates.sort(key=lambda c:-c[0])
    if not candidates or (len(candidates)>1 and candidates[1][0]>.60*candidates[0][0]):return None
    return candidates[0][1:]


def inverse_text_tokens(view,ocr,rotation):
    height,width=view.shape[:2]
    matrix=cv2.getRotationMatrix2D((width*.5,height*.5),rotation,1.)
    angle=np.deg2rad(rotation)
    shape=(int(np.ceil(abs(width*np.cos(angle))+abs(height*np.sin(angle)))),
           int(np.ceil(abs(width*np.sin(angle))+abs(height*np.cos(angle)))))
    matrix[:,2]+=(np.array(shape)-[width,height])/2
    rotated=cv2.warpAffine(view,matrix,shape,borderMode=cv2.BORDER_REPLICATE)
    tokens=ocr.readtext(rotated,detail=1,paragraph=False,text_threshold=.40,low_text=.22,
                        mag_ratio=1.3,canvas_size=1440)
    inverse=cv2.invertAffineTransform(matrix)
    return [(cv2.transform(np.asarray(box,np.float32)[None],inverse)[0],word,conf)
            for box,word,conf in tokens]


def local_printed_pair(labels,angle,reference,observations=()):
    """Bracket a second, independently segmented needle with nearby printed labels."""
    values=np.unique(reference[2])
    if len(values)<3:return None
    steps=np.diff(values)
    spacing=steps.min()
    ratios=steps/spacing
    if np.max(np.abs(ratios-np.round(ratios)))>.03:return None
    allowed_units={printed_unit(s.text) for s in labels if s.confidence>.38}
    if reference[1] not in allowed_units and len(allowed_units- {None})>0:return None
    candidates=[]
    for ink in {s.ink for s in labels}:
        def repeated(s):
            return s.confidence>=.52 and sum(
                o.value==s.value and o.confidence>.40 and abs(o.radius-s.radius)<.09
                and abs((o.angle-s.angle+np.pi)%(2*np.pi)-np.pi)<.08 for o in observations)>=2
        band=[s for s in labels if s.ink==ink and s.value is not None and (s.confidence>=.68 or repeated(s))
              and .47<s.radius<1.32 and min(values)<=s.value<=max(values)
              and abs((s.value-values[0])/spacing-round((s.value-values[0])/spacing))<.02]
        for first in band:
            rel=lambda s:(s.angle-angle+np.pi)%(2*np.pi)-np.pi
            ring=[s for s in band if abs(s.radius-first.radius)<.19]
            left=max((s for s in ring if -.9<rel(s)<=0),key=rel,default=None)
            right=min((s for s in ring if 0<rel(s)<.9),key=rel,default=None)
            if left is None or right is None or abs((right.value-left.value)/spacing-1)>.01:continue
            anchors={s.value for s in ring}
            if sum(any(abs(v-w)<1e-5 for w in anchors) for v in values)<2:continue
            a,b=rel(left),rel(right)
            if not .18<b-a<1.55:continue
            candidates.append(float(left.value-a/(b-a)*spacing))
    if not candidates or np.ptp(candidates)>.08*spacing:return None
    estimate=float(np.median(candidates))
    if abs(estimate-reference[0])>.65*spacing:return None
    return estimate


def read_pressure_face(image,ocr,scene,fit,reference=None):
    geometry=needle_axis(image,scene.segmenter,scene.device)
    if geometry is None:return None
    hub,tip=geometry
    h,w=image.shape[:2]
    if min(h,w)<54:return None
    # Normalize the detected face in both axes before reading circular text.
    # Angular bracketing still uses the original anisotropic pixel transform.
    native=cv2.resize(image,(680,680),interpolation=cv2.INTER_CUBIC)
    transform=np.eye(2)/(.40*SIZE)
    angle=float(np.arctan2(*(tip-hub)[::-1])%(2*np.pi))
    all_tokens=[]
    observations=[]
    rotations=(0,35,-35,180,90,-90)
    for rotation in rotations:
        extra=inverse_text_tokens(native,ocr,rotation)
        observations.extend(read_labels(native,extra,hub,transform,SIZE))
        for box,word,conf in extra:
            if not word or conf<.40:continue
            loc=np.mean(box,axis=0)
            key=next((i for i,(b,_,_) in enumerate(all_tokens)
                      if np.linalg.norm(loc-np.mean(b,axis=0))<14),None)
            if key is None:all_tokens.append((box,word,conf))
            elif conf>all_tokens[key][2]:all_tokens[key]=(box,word,conf)
        labels=read_labels(native,all_tokens,hub,transform,SIZE)
        if reference is not None:
            local=local_printed_pair(labels,angle,reference,observations)
            if local is not None:
                value=round(local,3-int(np.floor(np.log10(np.ptp(reference[2])))))
                return dict(kind='pointer',status='candidate',value=value,unit=reference[1],
                            read_path='segmented_local_printed_pair',anchor_values=reference[2],
                            observed_scale_interval=[min(reference[2]),max(reference[2])],
                            pivot_xy_normalized=(hub/SIZE).tolist(),tip_xy_normalized=(tip/SIZE).tolist(),
                            evidence_count=len(reference[2]),confidence=None,confidence_calibrated=False,
                            experimental=True,acceptance_passed=False,alarm=None)
        decimal=repeated_decimal_labels(observations,angle)
        if decimal:
            value,unit,marks=decimal
            return dict(kind='pointer',status='candidate',value=value,unit=unit,
                        read_path='cross_checked_decimal_ring',anchor_values=marks,
                        observed_scale_interval=[min(marks),max(marks)],
                        pivot_xy_normalized=(hub/SIZE).tolist(),tip_xy_normalized=(tip/SIZE).tolist(),
                        evidence_count=len(marks),confidence=None,confidence_calibrated=False,
                        experimental=True,acceptance_passed=False,alarm=None)
        units={printed_unit(s.text) for s in labels}
        if not units.intersection(PASCALS):continue
        decoded=read_scale(labels,angle,fit)
        if decoded is None:decoded=pressure_bracket(labels,angle)
        if decoded is None:continue
        value,unit,marks=decoded
        if unit not in PASCALS or len(set(marks))<3:continue
        if ambiguous_scale_decimal(observations,marks):
            recovered=recover_decimal_scale(observations,angle)
            if recovered is None:continue
            value,unit,marks=recovered
        # Stacked neutral-ink legends beside a hub do not identify which
        # concentric ring is psi or bar. Require a unique ink-to-unit match.
        pressure_units=[(s,printed_unit(s.text)) for s in labels if printed_unit(s.text) in PASCALS]
        inks={s.ink for s in labels if s.value in marks}
        if len({u for _,u in pressure_units})>1 and any(
                s.ink in inks and u!=unit for s,u in pressure_units):
            continue
        if any('=' in s.text and any(w in s.text.lower() for w in ('pa','bar','psi')) for s in labels):continue
        # A fit with a stray value substituted for a missing decimal often
        # looks monotone but its major values do not belong to one grid.
        steps=np.diff(sorted(set(marks)))
        multiples=steps/min(steps)
        if max(multiples)>5 or max(abs(multiples-np.round(multiples)))>.025:continue
        snapped=physical_tick_values(native,hub,tip,labels,marks)
        if snapped is not None:value=snapped
        return dict(kind='pointer',status='candidate',value=value,unit=unit,
                    read_path='segmented_pressure_scale',anchor_values=marks,
                    observed_scale_interval=[min(marks),max(marks)],
                    pivot_xy_normalized=(hub/SIZE).tolist(),tip_xy_normalized=(tip/SIZE).tolist(),
                    evidence_count=len(marks),needle_on_visible_tick=snapped is not None,
                    confidence=None,confidence_calibrated=False,
                    experimental=True,acceptance_passed=False,alarm=None)
    # Two concentric tracks with neutral unit legends can still be verified
    # against each other using the slope and absolute pressure on each track.
    axis,evidence=refine_needle(native,np.array([hub,hub,tip,tip])*680/SIZE)
    if not evidence['applied'] or evidence['contrast']<14:return None
    refined=np.asarray(axis[3])*SIZE/680
    verified=dual_pressure_scale(observations,float(np.arctan2(*(refined-hub)[::-1])))
    if not verified:return None
    value,unit,marks=verified
    return dict(kind='pointer',status='candidate',value=value,unit=unit,
                read_path='dual_pressure_conversion',anchor_values=marks,
                observed_scale_interval=[min(marks),max(marks)],
                pivot_xy_normalized=(hub/SIZE).tolist(),tip_xy_normalized=(refined/SIZE).tolist(),
                evidence_count=len(marks),confidence=None,confidence_calibrated=False,
                experimental=True,acceptance_passed=False,alarm=None)
