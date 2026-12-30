"""Re-read a weak two-label bracket on a round dial by straightening its printed scale."""
from itertools import combinations
import math
import re

import cv2
import numpy as np

from .dial_labels import PASCALS, printed_unit
from .electrical_legends import text_groups


def eligible(result):
    return (result.get('kind') == 'pointer' and result.get('status') == 'candidate'
            and result.get('read_path') == 'local_angular_bracket'
            and result.get('geometry_method') in ('visible_needle_and_hub', 'rectified_tick_ring', 'detected_needle_mask')
            and result.get('unit') is None and result.get('multiplier', 1) == 1
            and len(result.get('anchor_values') or []) == 2
            and result.get('pivot_xy_normalized') is not None and result.get('tip_xy_normalized') is not None)


# Strip pixels measure angle from the existing shaft, at 250 px per radian.
PX_PER_RAD = 250
NEEDLE_X = 625


def unwrap(gray, center, vector):
    angle = math.atan2(vector[1], vector[0])
    columns = angle + (np.arange(2*NEEDLE_X+1)-NEEDLE_X) / PX_PER_RAD
    radial = np.linspace(1.42, .66, 191)[:, None]*np.linalg.norm(vector)
    xs = (center[0]+radial*np.cos(columns)).astype('float32')
    ys = (center[1]+radial*np.sin(columns)).astype('float32')
    return cv2.remap(gray, xs, ys, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=245)


def scale_words(strip, ocr, numeral):
    boxes = [(l,t,r,b) for l,t,r,b in text_groups(strip)
             if 10 < b-t < 48 and 0 < t < b < len(strip)-2 and 4 < l < r < strip.shape[1]-4]
    # Some adjacent legends merge into a valid-looking number. Keep the complete
    # proposal as well as parts separated by a visibly larger inter-word gap.
    mask = cv2.adaptiveThreshold(strip,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,41,8)
    split = []
    for l,t,r,b in boxes:
        height = b-t
        if r-l < 1.8*height:
            continue
        empty = ~np.any(mask[t:b,l:r],axis=0)
        edges = np.flatnonzero(np.diff(np.r_[False,empty,False].astype(int)))
        gaps = [(start,end) for start,end in zip(edges[::2],edges[1::2])
                if end-start >= .30*height and min(start,r-l-end) >= .42*height]
        if len(gaps)==1:
            start,end=gaps[0]
            split.extend(((l,t,l+start,b),(l+end,t,r,b)))
    boxes = list(dict.fromkeys(boxes+split))
    if not 5 <= len(boxes) <= 90:
        return []
    words = []
    if numeral is not None:
        chips = [strip[max(0,t-2):b+2,l-2:r+2] for l,t,r,b in boxes]
        for box, answer in zip(boxes, numeral.read(chips)):
            if answer is not None:
                l,t,r,b = box
                words.append(((l+r)/2, (t+b)/2, *answer))
    else:
        bounds = [[int(l)-3, int(r)+3, max(0,int(t)-3), int(b)+3] for l,t,r,b in boxes]
        for poly, word, confidence in ocr.recognize(strip, horizontal_list=bounds, free_list=[],
                                                    detail=1, batch_size=1, reformat=False):
            x,y = np.mean(poly,axis=0)
            words.append((x,y,word.strip(),confidence))
    return [(float(x),float(y),float(w),float(c)) for x,y,w,c in words
            if c >= .8 and re.fullmatch(r'-?(?:0|[1-9][0-9]{0,3})(?:[.][0-9]{1,3})?',w)]


def bracket(words):
    """Require five distinct denominations on the same radial row and two on each side."""
    candidates = {}
    for a,b in combinations(words,2):
        if abs(a[0]-b[0]) < 60 or abs(a[1]-b[1]) > 29 or a[2] == b[2]:
            continue
        dx_dv = (b[0]-a[0])/(b[2]-a[2])
        support = {}
        for x,y,v,c in words:
            error = abs(x-(a[0]+(v-a[2])*dx_dv))
            if error > 9 or abs(y-(a[1]+b[1])/2) > 24:
                continue
            if v not in support or error < support[v][0]:
                support[v] = (error,x,y,v,c)
        if len(support) < 5:
            continue
        marks = sorted((x,y,v,c) for _,x,y,v,c in support.values())
        left = [m for m in marks if m[0] <= NEEDLE_X]
        right = [m for m in marks if m[0] > NEEDLE_X]
        if min(len(left),len(right)) < 2:
            continue
        lo,hi = left[-1],right[0]
        pitch = np.diff([m[0] for m in marks])
        step = np.median(pitch)
        # Extra OCR hits at a shared x and gaps across different scales cannot anchor a reading.
        if min(pitch)<17 or max(NEEDLE_X-lo[0],hi[0]-NEEDLE_X)>min(145,1.45*step):
            continue
        values = np.array([m[2] for m in marks])
        if not (np.all(np.diff(values)>0) or np.all(np.diff(values)<0)):
            continue
        fraction = (NEEDLE_X-lo[0])/(hi[0]-lo[0])
        value = float(lo[2]+fraction*(hi[2]-lo[2]))
        key = tuple(m[0:3] for m in marks)
        candidates[key] = (len(marks),value,fraction,lo,hi,marks)
    if not candidates:
        return None
    options = sorted(candidates.values(),key=lambda q:(-q[0],q[4][0]-q[3][0]))
    n,v,_,lo,hi,_ = options[0]
    if any(count >= n-1 and abs(value-v) > .18*abs(hi[2]-lo[2])
           for count,value,*_ in options[1:]):
        return None
    return options[0]


def center_unit(gray, center, radius, ocr):
    half = int(.95*radius)
    cx,cy = np.rint(center).astype(int)
    if cx-half<0 or cy-half<0 or cx+half>gray.shape[1] or cy+half>gray.shape[0]:
        return None
    patch = cv2.resize(gray[cy-half:cy+half,cx-half:cx+half], (300,300), interpolation=cv2.INTER_CUBIC)
    observations = {}
    for angle in (0,-45,45,-75,75):
        affine = cv2.getRotationMatrix2D((150,150),angle,1.)
        view = cv2.warpAffine(patch,affine,(300,300),borderValue=244)
        tokens = ocr.readtext(view, text_threshold=.40, low_text=.23, min_size=5, width_ths=.15, detail=1)
        for poly,word,confidence in tokens:
            unit = printed_unit(word)
            if unit in PASCALS and confidence>=.78 and np.linalg.norm(np.mean(poly,axis=0)-150) < 137:
                observations.setdefault(unit,set()).add(angle)
    if len(observations)==1:
        unit,angles = next(iter(observations.items()))
        if len(angles)>=2:
            return unit
    return None


def review(image, result, ocr, numeral=None):
    if not eligible(result):
        return result
    size = np.array(image.shape[1::-1])
    center = np.asarray(result['pivot_xy_normalized'])*size
    vector = np.asarray(result['tip_xy_normalized'])*size-center
    radius = np.linalg.norm(vector)
    if not np.all(np.isfinite(center)) or not 36<=radius<=min(size)*.61:
        return result
    # Keep the entire sampled area inside the selected meter's crop on multi-instrument images.
    box = np.asarray(result.get('bbox') or [0,0,1,1])*np.tile(size,2)
    if not np.all((center-box[:2]>.94*radius)&(box[2:]-center>.94*radius)):
        return result
    l,t,r,b = np.clip(np.rint(box),0,np.tile(size,2)).astype(int)
    gray = cv2.cvtColor(image[t:b,l:r],cv2.COLOR_BGR2GRAY)
    center_crop = center-[l,t]
    candidate = bracket(scale_words(unwrap(gray,center_crop,vector),ocr,numeral))
    if candidate is None:
        return result
    unit = center_unit(gray,center_crop,radius,ocr)
    if unit is None:
        return result
    _,value,fraction,lo,hi,marks = candidate
    angle = math.atan2(vector[1],vector[0])
    def point(mark):
        theta = angle+(mark[0]-NEEDLE_X)/PX_PER_RAD
        distance = radius*(1.42-.76*mark[1]/190)
        return ((center+distance*np.array([math.cos(theta),math.sin(theta)]))/size).tolist()
    values = [m[2] for m in marks]
    out = dict(result, value=value, unit=unit, quantity='pressure', instrument_type='pressure_gauge',
               instrument_type_source='printed_pressure_unit', read_path='unwrapped_pressure_bracket',
               printed_value=value, anchor_values=[lo[2],hi[2]], scale_values=values,
               source_read_path=result['read_path'], anchor_xy_normalized=[point(lo),point(hi)],
               anchor_ocr_confidence=[lo[3],hi[3]], angular_fraction=float(fraction),
               observed_scale_interval=[min(values),max(values)], unit_source='rotated_center_print',
               pressure_scale_evidence=[dict(value=m[2],label_xy_normalized=point(m),confidence=m[3]) for m in marks])
    out.pop('measurements',None)
    out.pop('anchor_text',None)
    return out
