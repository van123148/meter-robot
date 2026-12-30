"""Read one scale at a time using printed numerals, radius, ink and unit."""
from dataclasses import dataclass
from itertools import combinations
import re
import cv2
import numpy as np


UNIT_NAMES = {
    'mpa':'MPa','kpa':'kPa','pa':'Pa','hpa':'hPa','mbar':'mbar','bar':'bar','psi':'psi',
    'kg/cm2':'kg/cm²','kgf/cm2':'kg/cm²','mmhg':'mmHg','inhg':'inHg','mmh2o':'mmH2O',
    'a':'A','ma':'mA','ua':'µA','v':'V','mv':'mV','kv':'kV','hz':'Hz','rpm':'rpm',
}
UNIT_NAMES.update({'bars':'bar','lbs/in2':'psi','lb/in2':'psi','kglcm2':'kg/cm²',
                   'kgf/cm²':'kg/cm²','psig':'psi','volts':'V','amps':'A',
                   'atm':'atm','inh2o':'inH2O','inchesofwater':'inH2O'})
PASCALS = {'Pa':1.,'hPa':100.,'mbar':100.,'kPa':1000.,'MPa':1e6,'bar':1e5,
           'psi':6894.7573,'kg/cm²':98066.5,'mmHg':133.3224,'inHg':3386.389,'mmH2O':9.80665}
SCALE_NUMBER = re.compile(r'[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)')


def printed_unit(text):
    word=text.strip(' \t()[]:').casefold().replace(' ','').replace('²','2').replace('^','')
    word=word.replace('μ','u').replace('µ','u')
    # Raised "2" on a small kg/cm² legend is frequently decoded as a
    # question mark. Only allow this confusion inside the complete unit.
    if re.fullmatch(r'kg[ft]?[li/]cm[2?]',word):return 'kg/cm²'
    return UNIT_NAMES.get(word)


def ink_colour(image, polygon):
    pts=np.asarray(polygon,dtype=int)
    x,y=np.maximum(0,pts.min(0));r,b=np.minimum(image.shape[1::-1],pts.max(0)+1)
    if r<=x or b<=y:return 'neutral'
    blue,green,red=cv2.split(image[y:b,x:r].astype(float))
    low=np.minimum(np.minimum(blue,green),red)
    dark=low<=np.percentile(low,36)
    red_print=(red-green>17)&(red-blue>17)
    blue_print=(blue-red>21)&(blue-green>8)
    if red_print[dark].mean()>.39:return 'red'
    if blue_print[dark].mean()>.43:return 'blue'
    return 'neutral'


@dataclass
class Label:
    text: str
    confidence: float
    angle: float
    radius: float
    ink: str
    value: float | None = None


def read_labels(image, tokens, center, matrix, size):
    h,w=image.shape[:2]
    found=[]
    for box,word,confidence in tokens:
        word=word.strip().replace('−','-').replace('–','-')
        if not word or confidence<.24:continue
        xy=np.mean(box,axis=0)*[size/w,size/h]
        direction=(xy-center)@matrix.T
        theta=float(np.arctan2(direction[1],direction[0])%(2*np.pi))
        radius=float(np.linalg.norm(direction))
        if radius>1.48:continue
        numeric=word.strip(' \'"~_|[]{}').rstrip(' =-_').strip()
        value=None
        if 0<len(numeric)<=6 and SCALE_NUMBER.fullmatch(numeric):
            digits=numeric.lstrip('+-')
            # "02", "04" on a scale can be OCR dropping a point. It takes
            # visible punctuation to treat such marks as engineering values.
            if not (len(digits)>1 and digits[0]=='0' and digits[1].isdigit()):
                value=float(numeric.replace(',','.'))
        found.append(Label(word,float(confidence),theta,radius,ink_colour(image,box),value))
    return found


def piecewise_scale(labels, needle_angle):
    """Bracket the needle between printed ticks of a regular scale on a mildly oblique face."""
    by_value={}
    for label in sorted(labels,key=lambda s:-s.confidence):
        if label.confidence>=.58:by_value.setdefault(label.value,label)
    ordered=sorted(by_value.values(),key=lambda s:s.value)
    if not 3<=len(ordered)<=12:return None
    proposals=[]
    for n in range(len(ordered),2,-1):
        for subset in combinations(ordered,n):
            values=np.array([s.value for s in subset]);steps=np.diff(values)
            multiples=steps/min(steps)
            if max(multiples)>5 or np.max(abs(multiples-multiples.round()))>.025:continue
            raw=np.array([s.angle for s in subset])
            for sign in (1,-1):
                increments=(sign*np.diff(raw))%(2*np.pi)
                offsets=np.r_[0.,np.cumsum(increments)]
                if min(increments)<.16 or not .60<offsets[-1]<5.72:continue
                slopes=steps/increments
                if max(slopes)>1.31*min(slopes):continue
                pos=(sign*(needle_angle-raw[0]))%(2*np.pi)
                if pos>offsets[-1]:continue
                value=float(np.interp(pos,offsets,values))
                score=(offsets[-1],float(np.mean([s.confidence for s in subset])))
                proposals.append((score,value,values.tolist()))
        if proposals:break
    if not proposals:return None
    proposals.sort(reverse=True)
    _,value,marks=proposals[0]
    if any(abs(v-value)>.036*np.ptp(marks) for _,v,_ in proposals):return None
    return value,marks


def read_scale(labels, needle_angle, fit, tick_angles=None):
    units=[(s,printed_unit(s.text)) for s in labels if printed_unit(s.text) and
           s.confidence>=(.86 if len(s.text.strip())==1 else .42)]
    if not units:return None
    numerals=[s for s in labels if s.value is not None and .40<s.radius<1.31 and s.confidence>=.49]
    unit_names={u for _,u in units}
    candidates=[]
    for ink in {s.ink for s in numerals}:
        series=sorted((s for s in numerals if s.ink==ink),key=lambda s:s.radius)
        for index,first in enumerate(series):
            band=[s for s in series[index:] if s.radius-first.radius<=.245]
            if len(band)<2:continue
            marks_in=[(s.angle,s.value,s.confidence) for s in band]
            hit=fit(marks_in,needle_angle) if len(band)>2 else (
                fit(marks_in,needle_angle,tick_angles) if tick_angles is not None else None)
            if hit is None and len(band)>=3:hit=piecewise_scale(band,needle_angle)
            if hit is None:continue
            value,marks=hit
            anchors=[s for s in band if s.value in marks]
            radians=np.median([s.radius for s in anchors])
            colour_units={unit for s,unit in units if s.ink==ink}
            if len(colour_units)==1:
                unit=colour_units.pop()
            elif len(unit_names)>1:
                nearby={unit for s,unit in units if abs(s.radius-radians)<.13 and s.ink==ink}
                if len(nearby)!=1:continue
                unit=nearby.pop()
            else:unit=next(iter(unit_names))
            opposite=[s for s in numerals if s not in anchors and
                      (s.ink!=ink or abs(s.radius-radians)>.22)]
            if len(unit_names)==1 and len(opposite)>=2:
                printed=[s for s,u in units if u==unit and s.ink==ink]
                if not printed or min(abs(s.radius-radians) for s in printed)>.20:continue
            if any('=' in s.text for s in labels) and len(unit_names)==1:
                continue
            candidates.append((len(set(marks)),np.mean([s.confidence for s in anchors]),
                               value,unit,marks))
    if not candidates:return None
    candidates.sort(key=lambda c:(c[0],c[1]),reverse=True)
    count,_,value,unit,marks=candidates[0]
    for n,_,other,unit2,_ in candidates[1:]:
        if n<count-1:continue
        if unit2!=unit:
            if unit2 not in PASCALS or unit not in PASCALS:return None
            other*=PASCALS[unit2]/PASCALS[unit]
        if abs(value-other)>.035*np.ptp(marks):return None
    # A photograph with printed major values has finite display resolution.
    # Preserve at least ten intermediate steps per observed major interval.
    spacing=min(np.diff(sorted(set(marks))))
    places=-int(np.floor(np.log10(spacing/10)))
    return float(round(value,places)),unit,marks
