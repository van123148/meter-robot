"""Local angular reading checked against the photographed graduation arc.

The four nearest printed anchors fix a smooth projection. A near stop,
a missing printed number, and a real change in pitch are different cases.
A non-uniform scale cannot use this correction.
"""
import cv2
import numpy as np


def arc(ticks,values,i,phase):
    """Interpolate in *printed units*. The gap around a covered label can be twice as wide."""
    a=max(0,min(i-1,len(values)-4))
    unit=values[i+1]-values[i]
    if unit<=0:return
    t=(values[a:a+4]-values[i])/unit
    pts=ticks[a:a+4]
    if len(pts)!=4 or min(np.diff(t))<.22 or max(np.diff(t))>3.1:return
    coeff=np.linalg.solve(np.vander(t,4,increasing=True),pts)
    return np.vander(phase,4,increasing=True)@coeff


def dense_ticks(image,origin,curve,phase,chord,dark):
    """Check a dense period at the sensor's native resolution and verify the valleys.

    A short sequence can alias at an integer multiple of its real frequency.
    Only use the spectrum to challenge a coarse grid when nearly every stroke
    and both flanks are visible. Do not infer small subdivisions from one spike.
    """
    highest=min(32,int(chord/2.15))
    if highest<8:return
    ray=curve-origin
    axis=ray/np.maximum(1.,np.linalg.norm(ray,axis=1,keepdims=True))
    grid=curve[None]+axis[None]*np.linspace(-.30,.30,71)[:,None,None]*min(chord,255)
    if np.any(grid<0) or np.any(grid>=np.array(image.shape[1::-1])-1):return
    band=cv2.remap(image,grid.astype('f'),None,cv2.INTER_CUBIC)
    grey=cv2.cvtColor(band,cv2.COLOR_BGR2GRAY).astype('f')
    keep=np.clip((.506-abs(phase-.5))*25,0,1.)
    signal=cv2.blur(grey,(1,7))
    ink=cv2.GaussianBlur(signal,(121,1),13.)-signal
    if not dark:ink=-ink
    ink=ink/(1+abs(ink)/95.)
    # Short DFT at integer numbers of ticks per numbered interval.
    n=np.arange(3,highest+1)
    basis=np.exp(2j*np.pi*phase[None]*n[:,None])*(keep*2./keep.sum())
    response=ink@basis.T
    power=np.abs(response)
    profile=np.percentile(power,82,axis=0)
    j=int(profile.argmax()); count=int(n[j])
    if count<8 or profile[j]<6 or profile[j]<1.28*np.partition(profile,-2)[-2]:return
    pos=power[:,j]
    z=int(pos.argmax())
    shift=float(np.angle(response[z,j])/(2*np.pi))
    if abs(shift)>.29 or pos[z]<9:return
    support=np.flatnonzero(pos>max(6.,pos[z]*.54))
    if len(support)<6:return
    # Each mark must be darker/brighter than both of its adjacent spaces.
    slots=(np.arange(1,count)+shift)/count
    def sample(t):
        k=np.clip(np.rint((t-phase[0])/(phase[1]-phase[0])).astype(int),0,len(phase)-1)
        return ink[z,k]
    contrast=sample(slots)-np.maximum(sample(slots-.5/count),sample(slots+.5/count))
    valid=contrast>4.
    if np.mean(valid)<.82 or valid[:3].sum()<2 or valid[-3:].sum()<2:return
    return dict(divisions=count,hits=int(valid.sum()),response=round(float(pos[z]),3),
        phase_ticks=round(shift,4),bands=int(len(support)))


def inspect(image,p,origin,tip,ticks,values,angles,g,debug=None):
    """Use projected contact only when it agrees with the physical shaft."""
    if (p.get("kind")!="pointer" or p.get("unit") not in ("A","mA","µA","V","mV","kA","kV")
        or p.get('geometry_method') not in ("circle","hub","ellipse_rectified","hub_rectified")
        or not g.get('anchors') or g.get("endpoint_alignment") or g.get("mirrored_half")
        or g.get('leading_point_votes') or g.get('stuck_labels') or g.get('observed_stop')
        or g.get('shaft_support',0)<.87 or g.get('agreement',0)<3
        or (g.get("shaft_ink")or{}).get("connected",0)<.85
        or len(ticks)<4 or not np.all(np.diff(values)>0) or not np.all(np.diff(angles)>0)):
        return
    i=int(np.searchsorted(angles,0)-1)
    if not 0<=i<len(ticks)-1:return
    step=np.diff(values);delta=step[i]
    left=(p["value"]-values[i])/delta
    if not .03<left<.97:return
    gap=np.diff(angles);pitch=np.linalg.norm(np.diff(ticks,axis=0),axis=1)
    chord=float(pitch[i])
    if chord<28 or min(pitch)<12:return
    # Angular and projected pitch guard the two main failure modes:
    # compressed endpoints and perspectives too steep for a stable arc.
    if max(pitch/step)>1.21*min(pitch/step) or max(gap/step)>1.27*min(gap/step):return
    if any(m.get("ocr_votes",0)<2 or m.get("views",0)<2 for m in g['anchors'][i:i+2]):return
    sub=g.get("subdivisions") or {}
    if sub and (sub.get("method") or sub.get('padded') or sub.get('support',0)>2 or
            np.shape(sub.get('limits'))!=(2,) or not np.allclose(values[i:i+2],sub['limits'])):return
    phase=np.linspace(-.09,1.09,473)
    line=arc(ticks,values,i,phase)
    if line is None:return
    v=tip-origin
    reach=float(np.linalg.norm(v))
    if reach<27:return
    offset=(line-origin)@np.array([-v[1],v[0]])/reach
    if not (np.all(np.diff(offset)>0) or np.all(np.diff(offset)<0)):return
    if offset[0]*offset[-1]>=0:return
    angular=float(-angles[i]/gap[i])
    radial=int(np.argmin(abs(offset)))
    physical=float(np.interp(0,offset,phase) if offset[0]<0 else np.interp(0,-offset,phase))
    nearest=float(phase[np.argmin(np.linalg.norm(line-tip,axis=1))])
    if (not .02<physical<.98 or abs(physical-nearest)>.037 or abs(physical-angular)>.033
            or np.linalg.norm(line[radial]-tip)>.14*chord or abs(physical-left)>.132):return
    result=dict(reason="projected_shaft_contact",source_fraction=float(left),
                contact_fraction=physical,sensor_fraction=angular,nearest_fraction=nearest,
                pitch_ratio=round(float(np.ptp(pitch/step)/np.mean(pitch/step)),4))
    ink=g['shaft_ink']
    if sub:
        if abs(physical-left)<.028 or abs(angular-left)<.026:return
        grid=dense_ticks(image,origin,line,phase,chord,ink.get('dark',1)>=.35)
        if not grid or grid['divisions']<1.45*sub.get('n',0):return
        result.update(reason="undersampled_tick_grid",tick_train=grid)
    else:
        # At a highly magnified stop, a scale fitted to the full face
        # can shift by a small fraction of a subdivision. Confirm the count.
        if (i not in (0,len(values)-2) or min(physical,1.-physical)>.23 or chord<43 or
            max(pitch/step)>1.14*min(pitch/step) or abs(physical-left)*chord<1.0
            or abs(physical-angular)>.023 or abs(left-angular)*chord<1.0):return
        from .scale_contact import _marks
        choices=_marks(image,origin,ticks,i,ink.get("dark",1)>=.35,debug)
        if not choices or choices[0]["hits"]!=choices[0]["count"]-1 or choices[0]["strength"]<14:return
        if len(choices)>1 and choices[1]["strength"]>.72*choices[0]['strength']:return
        result["observed_marks"]=choices[:2]
    return i,physical,result
