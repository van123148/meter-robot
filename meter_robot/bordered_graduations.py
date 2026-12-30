"""Calibrate a bounded row of physical electrical graduations in polar coordinates."""
import cv2
import numpy as np
from scipy.signal import find_peaks


def _long_grid(peaks):
    """Find the longest uninterrupted run of single-pitch strokes."""
    if len(peaks)<15:
        return []
    gaps=np.diff(peaks)
    best=[]
    for pitch in range(5,23):
        valid=abs(gaps-pitch)<.26*pitch
        edges=np.diff(np.r_[False,valid,False].astype(int))
        for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            if b-a>=14 and b-a+1>len(best):
                best=peaks[a:b+1]
    return best


def _bounded_row(gray):
    """A run ends only where both band borders end or one of them continues alone."""
    best=None
    for y in range(49,125,4):
        row=gray[y].astype('f')
        peaks=find_peaks(-row,distance=4,prominence=23)[0]
        ticks=np.asarray(_long_grid(peaks))
        if len(ticks)<15 or (best and len(ticks)<=len(best[0])):
            continue
        pitch=float(np.median(np.diff(ticks)))
        blanks=((ticks[1:]+ticks[:-1])//2).astype(int)
        profile=np.median(gray[:,blanks].astype('f'),axis=1)
        # Look for parallel dark borders on both sides of the observed crossbars.
        rails=find_peaks(-profile,prominence=32,distance=5)[0]
        above=rails[rails<y-2];below=rails[rails>y+2]
        if not len(above) or not len(below):
            continue
        top,bottom=above[-1],below[0]
        if top<2 or bottom>len(profile)-3 or not .6*pitch < bottom-top < 3.6*pitch:
            continue
        if np.median(gray[y,blanks].astype('f')-.5*(gray[top,blanks].astype('f')+gray[bottom,blanks]))<35:
            continue
        # At a clipped interior run both printed rails continue beyond the last
        # detected tick. Such a run cannot establish a lower or upper bound.
        ends=[]
        for end,sign in ((ticks[0],-1),(ticks[-1],1)):
            xs=end+sign*np.rint(pitch*np.linspace(.55,1.5,7)).astype(int)
            if xs.min()<0 or xs.max()>=gray.shape[1]:
                break
            # One bar may end against a bezel or a single horizontal leader.
            at_rails=[gray[rail-2:rail+3,xs].min(0).astype('f') for rail in (top,bottom)]
            both_dark=(gray[y,xs].astype('f')-np.maximum(*at_rails))>32
            if np.mean(both_dark)>.60:
                break
            ends.append(end)
        if len(ends)==2:
            best=ticks,pitch,y
    return best


def calibrate(photo, output, observations):
    """Use one continuous tick row and a consensus of printed values. No assumed zero."""
    if output.get('geometry_method')!='graduation_fan' or len(set(output['scale_values']))<4:
        return None
    size=np.array(photo.shape[1::-1]);base=np.asarray(output['base'])*size
    tip=np.asarray(output['tip'])*size;vec=tip-base;radius=np.linalg.norm(vec)
    if radius<40:
        return None
    angles=np.linspace(-1.55,1.55,1150)
    distances=radius*np.linspace(1.28,.70,175)[:,None]
    x=(base[0]+distances*np.sin(angles)).astype('f')
    y=(base[1]-distances*np.cos(angles)).astype('f')
    strip=cv2.remap(cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY),x,y,cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,borderValue=235)
    grid=_bounded_row(strip)
    if grid is None:return None
    ticks,pitch,row=grid
    if not np.all((x[row,ticks]>3)&(x[row,ticks]<size[0]-3)&(y[row,ticks]>3)&(y[row,ticks]<size[1]-3)):
        return None
    values=output['scale_values'];candidates=[]
    for word,confidence,point in observations:
        try:value=float(word.replace(',','.'))
        except ValueError:continue
        if confidence<.78 or value not in values:continue
        v=np.asarray(point)*size-base
        if not .65<np.linalg.norm(v)/radius<1.25:continue
        a=np.arctan2(v[0],-v[1]);col=(a-angles[0])/(angles[1]-angles[0])
        i=int(np.argmin(abs(ticks-col)))
        if abs(ticks[i]-col)<.48*pitch:candidates.append((i,value))
    marks=sorted(set(candidates))
    if len(marks)<4 or len(set(v for _,v in marks))!=len(marks):return None
    idx,labels=np.asarray(marks).T
    if min(np.diff(idx))<=0 or np.ptp(idx)<.48*(len(ticks)-1):return None
    steps=np.diff(labels)/np.diff(idx)
    if not np.allclose(steps,steps[0],rtol=.008,atol=1e-9):return None
    start=float(labels[0]-idx[0]*steps[0])
    end=float(start+(len(ticks)-1)*steps[0])
    col=(np.arctan2(vec[0],-vec[1])-angles[0])/(angles[1]-angles[0])
    if not ticks[0]<=col<=ticks[-1]:return None
    j=int(np.clip(np.searchsorted(ticks,col)-1,0,len(ticks)-2))
    bounds=start+np.array([j,j+1])*steps[0]
    reading=float(np.interp(col,ticks[j:j+2],bounds))
    if abs(reading-output['printed_value'])>max(abs(steps[0]),.025*abs(end-start)):return None
    def locations(columns):
        return (np.column_stack((x[row,columns],y[row,columns]))/size).tolist()
    return dict(scale_spacing='uniform',scale_start='counted_nonzero_start' if min(start,end)>0
                else 'counted_zero_start' if min(start,end)==0 else 'signed_range',
                counted_bounds=sorted([start,end]),tick_count=len(ticks),printed_anchors=labels.tolist(),
                end_ticks_in_crop=locations(ticks[[0,-1]]), adjacent_ticks_in_crop=locations(ticks[j:j+2]),
                interpolation_bounds=bounds.tolist(),angular_fraction=float((col-ticks[j])/(ticks[j+1]-ticks[j])),
                printed_reading=reading)
