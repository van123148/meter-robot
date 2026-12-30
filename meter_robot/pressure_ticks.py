"""Measure the pitch and phase of repeated physical graduations in a polar strip."""
import numpy as np
import cv2
from scipy.signal import find_peaks
from .pointer_mask import SIZE


def physical_tick_values(face,hub,tip,labels,marks):
    subset=[s for s in labels if s.value in marks and .4<s.radius<1.34]
    if len(subset)<3:return None
    center=hub/SIZE*face.shape[0];side=face.shape[0]
    angle=np.arctan2(tip[1]-hub[1],tip[0]-hub[0])
    rel=lambda t:(t-angle+np.pi)%(2*np.pi)-np.pi
    left=sorted([s for s in subset if rel(s.angle)<=0],key=lambda s:-rel(s.angle))
    right=sorted([s for s in subset if rel(s.angle)>0],key=lambda s:rel(s.angle))
    if not left or not right:return None
    a,b=left[0],right[0];start,end=rel(a.angle),rel(b.angle)
    if not .22<end-start<1.75 or a.value==b.value:return None
    bins=1440;theta=np.arange(bins)*2*np.pi/bins
    dark=cv2.cvtColor(face,cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Subtract the local background, retaining both dark and light tick strokes.
    dark=abs(dark-cv2.GaussianBlur(dark,(0,0),4.5))
    options=[]
    for mid in np.linspace(.30,.475,8):
        radius=np.linspace(mid-.013,mid+.013,13)*side
        x=center[0]+radius[:,None]*np.cos(theta);y=center[1]+radius[:,None]*np.sin(theta)
        profile=cv2.remap(dark,x.astype('float32'),y.astype('float32'),cv2.INTER_LINEAR).mean(0)
        p=np.tile(profile,3)
        peak=find_peaks(p,prominence=max(4.,np.percentile(profile,84)*.34),distance=4)[0]
        offsets=np.sort(rel((peak[(peak>=bins)&(peak<2*bins)]-bins)*2*np.pi/bins))
        section=offsets[(offsets>start-.09)&(offsets<end+.09)]
        if len(section)<5:continue
        pitch=np.median(np.diff(section))
        if not .016<pitch<.16:continue
        # Recover integer tick indices despite a missing fine graduation.
        t0=section[np.argmin(abs(section-start))]
        indexed=np.rint((section-t0)/pitch)
        unique,indices=np.unique(indexed,return_index=True)
        if len(unique)<5:continue
        slope,intercept=np.polyfit(unique,section[indices],1)
        if slope<.014:continue
        residual=abs(section[indices]-(unique*slope+intercept))/slope
        if max(residual)>.28 or np.mean(residual)>.125:continue
        ia,ib=np.rint((np.array([start,end])-intercept)/slope)
        parts=ib-ia
        if not 3<=parts<=30 or abs(start-(ia*slope+intercept))>.48*slope or abs(end-(ib*slope+intercept))>.48*slope:continue
        minor=abs(b.value-a.value)/parts
        ratio=minor/10**np.floor(np.log10(minor))
        if min(abs(ratio-r) for r in (1.,2.,2.5,5.,10.))>.08:continue
        idx=-intercept/slope
        if abs(idx-round(idx))>.22:continue
        value=a.value+(b.value-a.value)*(round(idx)-ia)/parts
        options.append((float(value),minor))
    if len(options)<2:return None
    vals=[o[0] for o in options]
    if np.ptp(vals)>.2*min(o[1] for o in options):return None
    return float(round(np.median(vals),8))
