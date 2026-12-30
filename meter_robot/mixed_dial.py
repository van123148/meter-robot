"""Distinguish an angular speed/revolution scale from an embedded digit register."""
import re

import cv2
import numpy as np

from .circular_reading import SIZE, hub_candidates, numbers_from, tracks, visible_ray
from .drive_graduations import isolated_numerals, local_graduations, radial_segments, shaft_direction


def drive_units(words):
    units = set()
    factors = set()
    for _, word, confidence in words:
        if confidence < .42:
            continue
        text = re.sub(r'[\s.,]', '', word.casefold()).replace('×','x')
        if ('rpm' in text or re.search(r'(?:r|1|u)/min',text)
                or 'min-1' in text or 'min⁻¹' in text):
            units.add('rpm')
        if 'km/h' in text or text == 'kmh':
            units.add('km/h')
        if 'mph' in text:
            units.add('mph')
        # Match either order, e.g. RPM x100 or x1000 r/min; a bare number on the ring is insufficient.
        factor_text = re.sub(r'(?<=[x*])i(?=[0o])','1',text).replace('o','0')
        factor = re.search(r'(?:[x*](10{1,3})(?![0-9])|(?<![0-9])(10{1,3})[x*])', factor_text)
        if factor:
            factors.add(int(factor.group(1) or factor.group(2)))
    return units, next(iter(factors)) if len(factors) == 1 else None


def inside_ring_words(image, words, ocr):
    """Read the legend inside the numeric ring at the camera's original aspect ratio."""
    marks=numbers_from(words)
    if len(marks)<3:return []
    small=cv2.resize(image,(SIZE,SIZE),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    rings=[(n,span,center,radius) for center in hub_candidates(gray,marks)
           for n,span,_,_,radius in tracks(marks,center)]
    if not rings:return []
    _,_,center,radius=max(rings,key=lambda row:(row[0],row[1]))
    h,w=image.shape[:2]
    a=np.maximum(0,np.floor((center+radius*np.array([-.86,-.98]))*[w/SIZE,h/SIZE])).astype(int)
    b=np.minimum([w,h],np.ceil((center+radius*np.array([.86,.74]))*[w/SIZE,h/SIZE])).astype(int)
    l,t=a;r,bottom=b
    if min(r-l,bottom-t)<16:return []
    view=image[t:bottom,l:r].max(axis=2)
    lo,hi=np.percentile(view,[3,98])
    if hi-lo<12:return []
    view=np.uint8(np.clip((view.astype('f')-lo)*255/(hi-lo),0,255))
    if np.median(view)<127:view=255-view
    zoom=min(3.5,640/max(view.shape))
    view=cv2.resize(view,None,fx=zoom,fy=zoom,interpolation=cv2.INTER_CUBIC)
    options=dict(detail=1,paragraph=False,min_size=5,width_ths=.12,
                 text_threshold=.37,low_text=.19,mag_ratio=1.45)
    return [((np.asarray(box)/zoom+a)*[SIZE/w,SIZE/h],word,score)
            for box,word,score in ocr.readtext(view,**options)]


def colored_shaft(image, center, radius):
    """Score continuous saturated pixels inside the printed scale, along rays from the hub."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, saturation, brightness = cv2.split(hsv)
    # The outer warning band and printed numerals are outside most sampled radii.
    ink = np.float32(((hue < 26) | (hue > 162)) & (saturation > 105) & (brightness > 75))
    theta = np.linspace(-np.pi, np.pi, 720, endpoint=False,dtype=np.float32)
    axis = np.column_stack([np.cos(theta),np.sin(theta)])
    distance = np.linspace(.21,.89,40,dtype=np.float32) * radius
    xy = (center + axis[:,None,:] * distance[None,:,None]).astype(np.float32)
    samples = cv2.remap(ink,xy[...,0],xy[...,1],cv2.INTER_LINEAR)
    bands = np.stack([s.mean(axis=1) for s in np.array_split(samples,4,axis=1)])
    scores = .65 * bands.min(0) + .35 * bands.mean(0)
    peak = int(scores.argmax())
    separated = abs((theta-theta[peak]+np.pi)%(2*np.pi)-np.pi) > .15
    if scores[peak] < .58 or scores[peak]-scores[separated].max() < .22:
        return None
    near = abs((theta-theta[peak]+np.pi)%(2*np.pi)-np.pi) < .075
    weights = np.maximum(scores[near] - .28, 0)
    angle = np.angle(np.sum(weights * np.exp(1j*theta[near])))
    return float(angle), float(scores[peak])


def readable_drive_scale(image, words, units, factor, register_center=None, recovered=(), printed_factor_only=False):
    if len(units) > 1 or (not units and register_center is None and not printed_factor_only):
        return None
    unit = next(iter(units),None)
    marks = numbers_from(words)
    if len(marks) < 3:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    segments = radial_segments(image) if unit or printed_factor_only else None
    choices = []
    for center in hub_candidates(gray, marks):
        for n, _, angles, values, radius in tracks(marks, center):
            if n < 4 or min(values)<0:
                continue
            if register_center is not None and (np.linalg.norm(register_center-center)>1.13*radius or n<5):
                continue
            multiplier = 1
            if printed_factor_only or (unit=='rpm' and max(values)<100):
                if not factor:
                    continue
                multiplier = factor
            ray = shaft_direction(segments,center,radius)
            if ray is None:
                ray = colored_shaft(image,center,radius)
            if ray is None:
                mono = visible_ray(image,center,radius)
                if mono is None or mono[2] < 1.65:
                    continue
                angle, quality = mono[0], .6
            else:
                angle, quality = ray
            direction = np.sign(angles[-1]-angles[0]); arc = direction*(angles-angles[0]); span = arc[-1]
            position = direction*(angle-angles[0]) % (2*np.pi)
            if position > 2*np.pi-.025:
                position = 0
            local = local_graduations(marks+list(recovered),center,angles,values,radius,angle,segments)
            if position > span+.025 and local is None:
                continue
            value = float(np.interp(position,arc,values)*multiplier)
            tip = center+radius*np.array([np.cos(angle),np.sin(angle)])
            score = n+quality
            if local is not None:
                value = local['value']*multiplier
                values = np.asarray(local['marks'])
                score += .35*len(values)
            choices.append((score,value,values*multiplier,center,tip,multiplier,local))
    if not choices:
        return None
    choices.sort(key=lambda a:-a[0]);score,value,marks,center,tip,multiplier,local = choices[0]
    if any(s>score-.32 and abs(v-value)>.025*np.ptp(marks) for s,v,*_ in choices[1:]):
        return None
    details = {}
    if register_center is not None:
        # Match the numerical scale around the selected hub, including adjacent
        # printed tracks, even when another instrument is visible in the frame.
        extent=1.55*np.linalg.norm(tip-center)
        details['bbox']=np.clip(np.r_[center-extent,center+extent]/SIZE,0,1).tolist()
    if local is not None:
        pitch = np.diff(local['offsets'])/np.diff(local['marks'])
        details.update(scale_basis='adjacent_printed_ticks',
                       local_anchor_values=[v*multiplier for v in local['bracket']],
                       angular_offsets=local['offsets'],
                       observed_pitch_ratio=round(float(max(pitch)/min(pitch)),3))
    return dict(kind='pointer',status='candidate',value=value,unit=unit,read_path='drive_print_and_shaft',
                anchor_values=marks.tolist(),observed_scale_interval=[float(marks[0]),float(marks[-1])],
                pivot_xy_normalized=(center/SIZE).tolist(),tip_xy_normalized=(tip/SIZE).tolist(),
                multiplier=multiplier,estimate_only=True,acceptance_passed=False,alarm=None,**details)


def embedded_register(prior):
    value,unit = prior.get('value'),prior.get('unit')
    text = str(prior.get('text') or '')
    return (prior.get('kind')=='digital' and unit is None and value is not None and
            len(text)>=5 and text.isdecimal() and prior.get('read_path')!='led_row_color_ctc')


def needs_review(prior):
    return embedded_register(prior) or (prior.get('instrument_type') in ('tachometer','speedometer') and
                                        prior.get('unit') not in ('rpm','km/h','mph'))


def review(reader,image,prior):
    register=embedded_register(prior)
    text=str(prior.get('text') or '')
    face = cv2.resize(image,(SIZE,SIZE),interpolation=cv2.INTER_AREA if max(image.shape[:2])>SIZE else cv2.INTER_CUBIC)
    gray = cv2.cvtColor(face,cv2.COLOR_BGR2GRAY)
    if np.median(gray)<105:
        gray=255-gray
    options=dict(detail=1,paragraph=False,width_ths=.13,text_threshold=.35,low_text=.20,mag_ratio=1.6)
    words=reader.ocr.readtext(gray,**options)
    # Light-on-dark dashboard print and a backlit register can need opposite polarities.
    words=words+reader.ocr.readtext(face,**options)
    units,factor=drive_units(words)
    if not units or (units=={'rpm'} and factor is None):
        zoom=inside_ring_words(image,words,reader.ocr)
        legend_words=words+zoom
        units,factor=drive_units(legend_words)
        if not units or (units=={'rpm'} and factor is None):
            legend_words+=reader.drive_legend.read(image,legend_words)
            units,factor=drive_units(legend_words)
    else:
        legend_words=words
    # A clear multiplier can support a number even when the minute legend is ambiguous.
    # A visible V/min is a different physical dimension and must not be normalized to rpm.
    minute_text=[w.casefold().strip() for _,w,c in legend_words if c>=.65]
    if not units and factor and any(re.fullmatch(r'r[l|\\]min',w) for w in minute_text):
        units={'rpm'}
    factor_only=(not units and bool(factor) and prior.get('instrument_type')=='tachometer'
                 and any(re.fullmatch(r'[1uv]min',w) for w in minute_text)
                 and not any('/min' in w for w in minute_text))
    if not units and not register and not factor_only:
        return prior
    box=prior.get('bbox') if register else None
    register_center=(np.array(box[:2])+box[2:])*(SIZE/2) if box is not None else None
    if register:
        numbers=numbers_from(words)
        if register_center is None or len(numbers)<3:return prior
        spans=[row for c in hub_candidates(gray,numbers) for row in tracks(numbers,c)
               if np.linalg.norm(c-register_center)<1.13*row[4]]
        if not spans or max(row[0] for row in spans)<(3 if units else 5):return prior
    recovered=isolated_numerals(face,words,reader.ocr) if units or factor_only else []
    reading=readable_drive_scale(face,words,units,factor,register_center,recovered,factor_only)
    if reading is None and (factor_only or len(units)==1 and (units!={'rpm'} or factor is not None)):
        from .local_bracket import _rotated_tokens
        expanded=list(words)
        for tilt in (65,90):
            expanded.extend(_rotated_tokens(reader.ocr,face,tilt))
            expanded.extend(_rotated_tokens(reader.ocr,face,-tilt))
            reading=readable_drive_scale(face,expanded,units,factor,register_center,recovered,factor_only)
            if reading is not None:
                break
    if reading is None and not register:
        return prior
    if reading is None:
        reading=dict(kind='pointer',status='unreadable',value=None,unit=None,
                     reason='embedded_register_and_unresolved_pointer_scale',alarm=None,acceptance_passed=False)
    family='tachometer' if units=={'rpm'} or factor_only else 'speedometer' if units and 'rpm' not in units else 'pointer_unspecified'
    origin='dial_appearance' if factor_only else 'printed_legend' if units else 'angular_print_and_embedded_register'
    reading.update(instrument_type=family,instrument_type_source=origin,
                   quantity={'tachometer':'rotation_speed','speedometer':'speed'}.get(family),
                   classification=prior.get('classification'))
    if register:
        classification=dict(prior['classification'],family='pointer',frame_family='digital',source='printed_dial_with_register')
        # The detector localized the odometer. Its box belongs to the register
        # channel; the pointer and printed scale were measured on the full frame.
        classification.pop('bbox',None)
        reading['classification']=classification
        reading['channels']=[{'role':'embedded_register','text':text,'bbox':prior.get('bbox')}]
    return reading
