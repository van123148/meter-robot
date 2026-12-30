"""Find a scale fan by looking for a row of radial ticks around a measured pointer."""
import math
import cv2
import numpy as np
from .electrical_bracket import cross


def scale_fans(gray,axis):
    """Vote for a hub on the shaft centreline, then for a radius carrying many radial lines."""
    h,w=gray.shape
    edges=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if edges is None:return []
    seg=edges.reshape(-1,2,2);delta=np.diff(seg,axis=1)[:,0]
    length=np.linalg.norm(delta,axis=1);good=(length>3.5)&(length<max(16,.092*max(w,h)))
    delta,length,mid=delta[good],length[good],seg[good].mean(1)
    if len(mid)<9:return []
    u=delta/length[:,None];normal=np.c_[-u[:,1],u[:,0]]
    choices=[]
    for line in (axis,axis[::-1]):
        base,end=line;d=end-base;L=np.linalg.norm(d)
        if L<23:continue
        direction=d/L;perp=np.array([-direction[1],direction[0]])
        # Each graduation line intersects the pointer line at a separate vote for the true hub.
        den=normal@direction
        informative=abs(den)>.16
        offset=((mid-base)*normal).sum(1)/np.where(informative,den,1.)
        off=offset[informative&(offset>-.98*L)&(offset<.20*L)]
        if len(off)<7:continue
        binw=max(2.,.032*L);hist,breaks=np.histogram(off,bins=np.arange(-1.06*L,.31*L+binw,binw))
        if len(hist)<3:continue
        occupancy=np.convolve(hist,[1,2,1],'same')
        for idx in np.argsort(-occupancy)[:5]:
            t=(breaks[idx]+breaks[idx+1])/2;center=base+t*direction
            if np.any(center<-.27*np.array([w,h])) or np.any(center>1.29*np.array([w,h])):continue
            residual=abs(((mid-center)*normal).sum(1));radius=np.linalg.norm(mid-center,axis=1)
            ref=np.linalg.norm(end-center)
            select=(residual<max(3.,.029*ref))&(radius>.64*ref)&(radius<1.47*ref)&(length>.018*ref)&(length<.18*ref)
            if select.sum()<9:continue
            for rad in np.arange(.70*ref,1.43*ref,max(4.,.038*ref)):
                chosen=select&(abs(radius-rad)<max(3.5,.055*rad))
                if chosen.sum()<9:continue
                angles=np.arctan2((mid[chosen]-center)@perp,(mid[chosen]-center)@direction)
                ids=abs(angles)<1.8
                unique=np.unique(np.rint(angles[ids]/.034))
                if len(unique)<7 or np.ptp(unique)<12:continue
                strength=len(unique)+.22*sum(ids)-3*abs(1-rad/ref)
                mark=mid[chosen][ids]
                choices.append((strength,center,float(np.median(np.linalg.norm(mark-center,axis=1))),mark,line))
    best=[]
    for c in sorted(choices,key=lambda o:-o[0]):
        if any(np.linalg.norm(c[1]-p[1])<.12*p[2] and abs(c[2]-p[2])<.17*p[2] for p in best):continue
        best.append(c)
        if len(best)==2:break
    return best


def read_fan(ocr,view,axis,unit,full_box,size):
    from .electrical_arc_text import arc_numerals
    from .electrical_needle import read_print,legend_unit
    h,w=view.shape[:2];shape=np.array([w,h])
    gray=cv2.createCLAHE(2.,(6,6)).apply(view[:,:,2])
    result=[]
    for evidence,center,rad,ticks,line in scale_fans(gray,axis*shape):
        if evidence<11:continue
        _,tok=read_print(ocr,view)
        shown=legend_unit(tok)
        if shown and unit and shown!=unit:continue
        if not (shown or unit):continue
        extracted=arc_numerals(ocr,view,gray,{},np.array([0,0,w,h]),shape,[(center,rad)])
        numbers=[(e['value'],np.array(e['center']),e['confidence']) for e in extracted if e['confidence']>=.88 and
                 (e['explicit'] or e['value'] not in (1,4)) and not .94<e['arc_radius']<1.055]
        import re
        for raw,conf,xy in tok:
            word=raw.strip(' `"\'~_').replace(',','.')
            if conf>=.70 and re.fullmatch(r'-?(?:0|[1-9]\d{0,3})(?:\.\d+)?|-?\.\d+',word):
                numbers.append((float(word),xy*shape,conf))
        if len({a for a,_,_ in numbers})<3:continue
        d=line[1]-line[0];d/=np.linalg.norm(d);n=np.array([-d[1],d[0]])
        phi=lambda xy:np.arctan2((xy-center)@n,(xy-center)@d)
        tick_angles=phi(ticks);candidates=[]
        for val,pos,cf in numbers:
            depth=np.linalg.norm(pos-center)/rad;angle=phi(pos)
            if not .57<depth<1.54 or abs(angle)>1.65:continue
            j=np.argmin(abs(tick_angles-angle))
            if abs(tick_angles[j]-angle)>.080:continue
            # At this radius, angle zero means the *measured shaft* reaching the graduated arc.
            candidates.append((tick_angles[j],val,depth,cf,ticks[j]))
        for ia,a in enumerate(candidates):
            for b in candidates[ia+1:]:
                if abs(b[0]-a[0])<.17 or a[1]==b[1] or abs(a[2]-b[2])>.11:continue
                slope=(b[1]-a[1])/(b[0]-a[0])
                aligned={}
                for c in candidates:
                    residual=abs((c[1]-a[1])/slope-(c[0]-a[0]))
                    if abs(c[2]-.5*(a[2]+b[2]))>.13 or residual>.065:continue
                    if c[1] not in aligned or residual<aligned[c[1]][0]:aligned[c[1]]=(residual,c)
                if len(aligned)<3:continue
                marks=sorted((pair[1] for pair in aligned.values()),key=lambda c:c[0])
                ray_target=center+rad*d
                left=[m for m in marks if m[0]<=0];right=[m for m in marks if m[0]>=0]
                if not left or not right:continue
                l,r=left[-1],right[0]
                if not .06<r[0]-l[0]<1.05:continue
                v=l[1]-l[0]*(r[1]-l[1])/(r[0]-l[0])
                to_frame=lambda pts:((np.array(pts)/shape*(full_box[2:]-full_box[:2])+full_box[:2])/size).tolist()
                result.append(dict(value=float(v),unit=shown or unit,anchor_values=[l[1],r[1]],
                    anchor_xy_normalized=to_frame([l[4],r[4]]),observed_scale_interval=[min(aligned),max(aligned)],
                    pivot_xy_normalized=to_frame([center])[0],tip_xy_normalized=to_frame([ray_target])[0],
                    label_count=len(aligned),radial_strokes=len(ticks),rank=len(aligned)+.016*min(60,evidence)-
                    .4*(r[0]-l[0])-sum(x[0] for x in aligned.values())))
    return sorted(result,key=lambda c:-c['rank'])
