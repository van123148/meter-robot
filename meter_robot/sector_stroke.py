"""Verify the ray using the two physical edges of a thin needle, independently of its ink contrast."""
import cv2
import numpy as np


def find_stroke(image, anchors, excluded=()):
    h,w=image.shape[:2]; tick=anchors[:,1:]*[w,h]
    chord=np.linalg.norm(tick[-1]-tick[0])
    if chord<60:return None
    # Center a bounded-resolution view on the graduated arc. Retain both sides of its centre line.
    lo=np.maximum([0,0],np.floor(tick.min(0)-.54*chord)).astype(int)
    hi=np.minimum([w,h],np.ceil(tick.max(0)+.54*chord)).astype(int)
    f=min(2.25,410/chord);small=cv2.resize(image[lo[1]:hi[1],lo[0]:hi[0]],None,fx=f,fy=f,
                         interpolation=cv2.INTER_AREA if f<1 else cv2.INTER_CUBIC)
    g=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    pts=(tick-lo)*f;unit=chord*f
    mask=np.zeros(g.shape,'uint8')
    for region in excluded:
        if region is not None:
            vertices=(np.asarray(region)*[w,h]-lo)*f
            cv2.fillPoly(mask,[np.rint(vertices).astype(int)],1)
    sharpen=cv2.createCLAHE(3.,(6,6)).apply(g)
    found=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD,.8,.6,1.5).detect(sharpen)[0]
    if found is None:return None
    # A piecewise quadratic supplies the local physical intersection under perspective.
    points=[];vals=[]
    for idx in range(len(pts)-1):
        prev=pts[max(0,idx-1)];a=pts[idx];b=pts[idx+1];nxt=pts[min(len(pts)-1,idx+2)]
        t=np.arange(24)/24
        tangent1=(b-prev)/(2 if idx else 1);tangent2=(nxt-a)/(2 if idx+2<len(pts) else 1)
        points.extend((2*t**3-3*t**2+1)[:,None]*a+(t**3-2*t**2+t)[:,None]*tangent1
                      +(-2*t**3+3*t**2)[:,None]*b+(t**3-t**2)[:,None]*tangent2)
        vals.extend(anchors[idx,0]+t*(anchors[idx+1,0]-anchors[idx,0]))
    points=np.asarray(points+[pts[-1]]);vals=np.r_[vals,anchors[-1,0]]
    mid=pts.mean(0);sys=np.c_[2*(pts-mid),np.ones(len(pts))];center=mid+np.linalg.lstsq(sys,((pts-mid)**2).sum(1),rcond=None)[0][:2]
    ranked=[]
    g=g.astype('float32')
    for coords in found[:,0]:
        a,b=coords.reshape(2,2);u=b-a;length=np.linalg.norm(u)
        if length<.085*unit:continue
        u=u/length;side=np.array([-u[1],u[0]])
        if np.dot(u,center-(a+b)/2)<0:u=-u;a,b=b,a
        dist=(points-a)@side;k=int(abs(dist).argmin())
        if abs(dist[k])>2.:continue
        end=points[k];offset=np.dot(b-end,u);start=np.dot(a-end,u)
        if offset<.087*unit or offset>.79*unit or start<-.09*unit or start>.15*unit:continue
        towards=center-end
        if np.dot(towards,u)<.58*np.linalg.norm(towards):continue
        # Sample both parallel flanks. A lit/dark boundary or the edge of a counter
        # has no narrow centre trough; dark pointer strokes do.
        loc=end+np.linspace(.024,.245,44)[:,None]*unit*u
        for shift in (-2.,0.,2.):
            loc1=loc+shift*side
            xy=np.rint(loc1).astype(int)
            if (xy.min(0)<0).any() or (xy.max(0)>=[g.shape[1],g.shape[0]]).any():continue
            visible=mask[xy[:,1],xy[:,0]]==0
            if visible.sum()<22:continue
            def sample(d):
                positions=(loc1+d*side).astype('float32')
                return cv2.remap(g,positions[:,0,None],positions[:,1,None],cv2.INTER_LINEAR).ravel()
            central=sample(0);contrast=np.maximum.reduce([np.minimum(sample(s),sample(-s))-central for s in [2.,4.,6.]])
            vals1=contrast[visible]
            q=np.quantile(vals1,.40);strength=np.median(vals1)
            if q<2.8 or strength<5.:continue
            score=float(strength*np.clip(length/unit,.065,.4)) * (1. if abs(start)<.05*unit else .65)
            ranked.append((score,vals[k],(end/f+lo)/[w,h],((end+.22*unit*u)/f+lo)/[w,h]))
    if not ranked:return None
    ranked.sort(key=lambda v:-v[0]);s,v,tip,base=ranked[0]
    secondary=next((x[0] for x in ranked if abs(x[1]-v)>.045*np.ptp(anchors[:,0])),0)
    if secondary>.73*s:return None
    return dict(value=float(v),tip=tip.tolist(),base=base.tolist(),line_signal=round(s,2),alternative_signal=round(secondary,2))
