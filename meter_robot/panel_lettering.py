"""Spot-check one proposed physical label, including stacked range legends.

The two alphabets are fixed at training. Evidence is collected only from the
optical crop passed to the reader. Different resamplings are not new photos.
"""
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from . import microprint as micro, dial_landmarks as dl

BASE = micro.LEGENDS + (
    "Volts Amps VOLTAGE CURRENT VOLTS AMPS VOLT AMP mAmps mVolts kVolts kAmps VOLTMETER "
    "AMMETER AMPERES MILLIAMPERES MILLIVOLTS PSI BAR "
    "x1 x2 x2.5 x3 x4 x5 x10 x15 x20 x25 x30 x40 x50 x60 x100 x200 x250 x300 x500 x1000 x0.1 x0.01 x0.5"
).split()
FULL = BASE + (
    "VDC VAC ADC AAC mVDC mVAC mADC mAAC µADC µAAC kVDC kVAC DCV ACV DCA ACA kHz µA MΩ kΩ DC AC "
    "WATT °F RPM V~ A~ Vdc Vac Adc Aac mVdc mAdc mVac mAac DCmV ACmV DCmA ACmA AUX MAX RMS HOLD "
    "AUTO REL MIN Peak LOW AVG 0L OL mv V/A A/V"
).split()
SMALL="scale_caption.torchscript"
LARGE="panel_legend.torchscript"

def pose(rect):
    x,y,r,b=rect
    return dict(xy=np.array([(x+r)*.5,(y+b)*.5]),axes=np.diag([float(r-x),float(b-y)]))

# All text chips have the same size. Recover the linearly interpolated
# percentiles from a 256-bin histogram, without repeatedly sorting pixels.
_CHIP_RANKS = np.array([.03, .96]) * (72 * 40 - 1)
_CHIP_INDICES = np.floor(_CHIP_RANKS).astype(int)
_CHIP_BINS = np.column_stack((_CHIP_INDICES, _CHIP_INDICES + 1))


def _chip_limits(gray):
    if gray.dtype != np.uint8 or gray.size != 72 * 40:
        return np.percentile(gray, [3, 96])
    cdf = np.bincount(gray.ravel(), minlength=256).cumsum()
    low, high = cdf.searchsorted(_CHIP_BINS, side="right").T
    return low + (high - low) * (_CHIP_RANKS - _CHIP_INDICES)


def crops(image,tag):
    # Use fractional glyph boundaries, even for characters just a few sensor pixels high.
    xy=np.array(tag["xy"],float)
    axes=np.array(tag["axes"],float)
    u,v=axes
    w,h=np.linalg.norm(axes,axis=1)
    if not (np.all(np.isfinite(xy)) and min(w,h)>=2.15 and .10<w/h<11
            and u[0]*v[1]-u[1]*v[0]>.56*w*h):return
    for mw,mh,s,t in ((1.16,1.31,0,0),(1.39,1.53,0,0),(1.57,1.73,0,0),(1.8,1.87,0,0),
                      (1.36,1.47,-.069,0),(1.36,1.47,.069,0),(1.58,1.71,0,-.063),(1.58,1.71,0,.063)):
        anchor=xy+s*u+t*v
        mat=np.column_stack([mw*u/72,mh*v/40,anchor-mw*u*.5-mh*v*.5])
        chip=cv2.warpAffine(image,mat,(72,40),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REPLICATE)
        gray=cv2.cvtColor(chip,cv2.COLOR_BGR2GRAY)if chip.ndim==3 else chip
        lo,hi=_chip_limits(gray)
        if hi-lo<9:continue
        bright=np.median(np.concatenate((gray[0],gray[-1],gray[:,0],gray[:,-1])))>(lo+hi)*.5
        x=np.clip((gray.astype('f')-lo)*255/(hi-lo),0,255)
        yield np.uint8(255.-x if bright else x)

def vote(items):
    if not items:return
    sums=Counter()
    counts=Counter()
    for text,quality in items:
        if text and text!='?':
            s=text.replace("μ","µ")
            sums[s]+=quality
            counts[s]+=1
    if not sums:return
    word,score=sums.most_common(1)[0]
    return dict(word=word,hits=counts[word],score=round(score/len(items),4),views=len(items),
                runner=round((sums.most_common(2)[1:]+[('',0.)])[0][1]/len(items),4))

def inspect_many(image,tags,folder,expired,extended=False):
    path=Path(folder)/(LARGE if extended else SMALL)
    if not path.is_file() or expired():return []
    arrays=[];offsets=[0]
    for tag in tags:
        arrays.extend(crops(image,tag))
        offsets.append(len(arrays))
    if not arrays:return [None]*len(tags)
    net=dl.load(path,"cpu");legs=FULL if extended else BASE
    data=[]
    for ix in range(0,len(arrays),64):
        if expired():return []
        data.extend(micro.decode(net,arrays[ix:ix+64],"cpu",legs))
    return [vote(data[a:b]) for a,b in zip(offsets,offsets[1:])]

def inspect(image,tag,folder,expired,extended=False):
    return next(iter(inspect_many(image,[tag],folder,expired,extended)),None)

def blobs(layer,lower=.4):
    """Segment printing lighter than its background. Caller picks the polarity."""
    lo,hi=np.percentile(layer,[24,98])
    if hi-lo<12:return []
    mask=np.uint8(layer>lo+lower*(hi-lo))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    stats=cv2.connectedComponentsWithStats(mask)[2]
    return [tuple(map(int,z))for z in stats[1:]if z[4]>5]
