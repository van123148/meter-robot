"""Read a printed sector scale from converging graduations and a visible needle."""
from itertools import combinations
import math
import re

import cv2
import numpy as np

from .electrical_scale import _electrical_unit
from .graduation_pitch import count_graduations


def gradients(image):
    h,w=image.shape[:2]
    scale=520/max(h,w)
    tile=cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))),
                    interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if lines is None:return None
    lines=lines.reshape(-1,2,2)
    delta=lines[:,1]-lines[:,0]
    length=np.linalg.norm(delta,axis=1)
    mid=lines.mean(1)
    direction=delta/np.maximum(length[:,None],.01)
    normal=np.column_stack((-direction[:,1],direction[:,0]))
    return gray,mid,direction,normal,length


def scale_numbers(tokens,shape):
    values=[]
    for text,conf,xy in sorted(tokens,key=lambda item:-item[1]):
        t=text.strip(" '~`").replace(',','.')
        if conf<.65 or not re.fullmatch(r'-?(0|[1-9]\d{0,3})(\.\d{1,2})?',t):continue
        p=np.asarray(xy)*shape
        if any(np.linalg.norm(p-pos)<10 or (val==float(t) and np.linalg.norm(p-pos)<13)
               for val,pos in values):continue
        values.append((float(t),p))
    return values


def needle_lines(gray,mid,normal,direction,length,center,radius):
    """Require a long stroke coming from the hub and reaching the graduation ring."""
    distance=np.linalg.norm(mid-center,axis=1)
    offset=np.abs(np.sum((center-mid)*normal,axis=1))
    take=(length>.26*radius)&(distance>.22*radius)&(distance<1.02*radius)&(offset<.065*radius)
    candidates=[]
    for m,d,n,L in zip(mid[take],direction[take],normal[take],length[take]):
        endpoints=np.linalg.norm(np.array([m-d*L/2,m+d*L/2])-center,axis=1)
        if min(endpoints)>.70*radius or max(endpoints)<.76*radius:continue
        d=d if np.dot(m-center,d)>0 else -d
        # Sample both sides of the detected edge. A real needle stays darker than
        # its surroundings along a substantial part of the whole radius.
        along=m+np.outer(np.linspace(-.37,.37,37)*L,d)
        def sample(shift):
            pts=(along+shift*n).astype(np.float32).reshape(-1,1,2)
            return cv2.remap(gray,pts,None,cv2.INTER_LINEAR).ravel().astype(float)
        left,right=sample(-1.8),sample(1.8)
        sign=1 if np.median(right-left)<0 else -1
        best=0.;best_shift=0.
        for width in (.012,.024,.042,.065):
            shift=sign*max(1.,width*radius*.5)
            shaft=sample(shift)
            flank=np.minimum(sample(-sign*max(2.,width*radius*.45)),sample(sign*max(4.,width*radius*1.5)))
            q=float(np.percentile(flank-shaft,35))
            if q>best:best=q;best_shift=shift
        if best<6:continue
        on_axis=m+n*best_shift
        t=float(np.dot(on_axis-center,d))
        closest=on_axis-t*d
        along_radius=math.sqrt(max(0.,radius**2-np.sum((closest-center)**2)))
        target=closest+along_radius*d
        angle=math.atan2(*(target-center)[::-1])
        candidates.append((min(100.,best)*min(1.,L/radius),angle,target,closest))
    return sorted(candidates,key=lambda r:-r[0])


def radial_needle(gray,center,radius,mark_angles):
    """Find a dark measuring shaft from the hub towards the numbered arc."""
    phi=np.linspace(-np.pi,np.pi,1080,endpoint=False)
    ray=np.column_stack((np.cos(phi),np.sin(phi))).astype('f')
    offsets=np.column_stack((-ray[:,1],ray[:,0]))
    depths=np.linspace(.38,.94,49,dtype='f')
    grid=(center+ray[:,None]*radius*depths[None,:,None]).astype('f')
    def sample(delta):
        points=grid+offsets[:,None]*delta
        return cv2.remap(gray,points[:,:,0],points[:,:,1],cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype('f')
    core=sample(0)
    scores=np.maximum.reduce([np.minimum(sample(d),sample(-d))-core for d in (2.2,4.,6.,9.)])
    bands=np.stack([np.median(a,axis=1) for a in np.array_split(scores,3,axis=1)])
    signal=np.maximum(0,bands.min(0))*.65+np.maximum(0,bands.mean(0))*.35
    close=np.min(np.abs(np.angle(np.exp(1j*(phi[:,None]-mark_angles)))),axis=1)
    signal[close>1.10]=0
    inside=((grid>=0)&(grid<np.array(gray.shape[::-1])-1)).all(axis=(1,2))
    signal[~inside]=0
    i=int(signal.argmax());distance=np.abs(np.angle(np.exp(1j*(phi-phi[i]))))
    if signal[i]<15 or signal[i]<1.60*np.max(signal[distance>.115]):return None
    return (float(signal[i]),float(phi[i]),center+radius*ray[i],center)


def standalone_unit(gray,tokens,unit):
    """An A/V OCR token alone cannot exclude a dropped metric prefix beside it."""
    if unit not in ('A','V'):return True
    size=np.array(gray.shape[::-1])
    for text,confidence,xy in sorted(tokens,key=lambda t:-t[1]):
        if confidence<.67 or text.strip().upper()!=unit:continue
        cx,cy=np.asarray(xy)*size
        l,t=np.maximum(0,np.floor([cx-43,cy-35])).astype(int)
        r,b=np.minimum(size,np.ceil([cx+42,cy+35])).astype(int)
        patch=gray[t:b,l:r]
        if min(patch.shape)<12:continue
        mask=cv2.threshold(patch,0,1,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
        _,_,stats,_=cv2.connectedComponentsWithStats(mask)
        for x,y,w,h,area in stats[1:]:
            if min(x,y)<1 or x+w>=r-l or y+h>=b-t or not (6<=h<=55 and .34<w/h<1.25):continue
            if abs(x+w*.5-(cx-l))>.30*h or abs(y+h*.5-(cy-t))>.30*h:continue
            if area<.13*w*h or area>.84*w*h:continue
            # Look for ink directly to the left of the letter. A unit crossed
            # by a pointer is also unsafe to complete from an isolated letter.
            left=max(0,x-round(1.25*h));top=max(0,y-round(.06*h))
            prefix=mask[top:min(mask.shape[0],y+h+round(.10*h)),left:x]
            if prefix.size and np.count_nonzero(prefix)>.057*h*h:
                # A bezel outside the letter or the nearby needle can contribute
                # ink to the far side. A clear gap immediately before the glyph
                # distinguishes those from a cropped metric prefix.
                near=mask[y:y+h,max(0,x-round(.66*h)):x]
                if near.shape[1]<.45*h or np.count_nonzero(near)>.053*h*h:continue
            return True
    return False


def visible_unit(image,tokens,unit):
    if unit not in ('A','V'):
        return True
    h,w=image.shape[:2]
    scale=520/max(h,w)
    gray=cv2.cvtColor(cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale)))),
                      cv2.COLOR_BGR2GRAY)
    if standalone_unit(gray,tokens,unit):return True
    from .unit_glyph import isolated_glyph
    glyph=isolated_glyph(gray,tokens)
    return bool(glyph and glyph[0]==unit and any(
        text.strip().upper()==unit and np.linalg.norm(np.asarray(xy)-glyph[2])<.055
        for text,conf,xy in tokens if conf>.68))


def major_tick_angles(label_angles, label_values, tick_angles, lengths):
    """Snap legends to the longer graduations only when their spacing confirms the bank."""
    typical=float(np.median(lengths))
    strong=tick_angles[lengths>1.27*typical]
    if len(strong)<3:return None
    strong=np.sort(strong)
    centres=np.array([np.mean(group) for group in np.split(strong,np.where(np.diff(strong)>.025)[0]+1)])
    indices=np.argmin(abs(label_angles[:,None]-centres),axis=1)
    matched=centres[indices]
    if len(np.unique(indices))!=len(indices) or np.max(abs(matched-label_angles))>.073:return None
    if min(np.diff(matched))<.12 or matched[0]>.004 or matched[-1]<-.004:return None
    ratios=np.abs(np.diff(label_values)/np.diff(matched))
    if max(ratios)>1.33*min(ratios):return None
    return matched


def read_graduations(image,tokens):
    """Locate a radial fan supported by physical tick edges and three scale numerals."""
    unit=_electrical_unit(tokens)
    features=gradients(image)
    if features is None:return None
    gray=features[0]
    if unit is None:
        # Preserve OCR conflicts, range-selector and multiplier evidence.
        if any(_electrical_unit([t]) or re.search(r'\d\s*(?:[µumk]?[av])\b',t[0],re.I)
               for t in tokens if t[1]>.65):return None
        from .unit_glyph import isolated_glyph
        glyph=isolated_glyph(gray,tokens)
        if glyph is None:return None
        unit=(glyph[0],1.)
        tokens=[t for t in tokens if np.linalg.norm(np.asarray(t[2])-glyph[2])>.035]
    elif not visible_unit(image,tokens,unit[0]):return None
    size=np.array(gray.shape[::-1],float)
    numbers=scale_numbers(tokens,size)
    geometry=graduation_geometry(image,features,numbers,min_labels=3)
    if geometry is None:return None
    center,radius,ray,angles,ratio,numbered,tick_angles,tick_lengths=geometry
    num_values=np.array([v for v,p in numbers])
    return _read_numbered_arc(gray,size,unit,numbers,num_values,center,radius,ray,
                              angles,ratio,numbered,tick_angles,tick_lengths)


def graduation_ring(features,numbers,min_labels):
    """Locate a concentrated ring of converging graduation edges."""
    gray,mid,dirs,normal,length=features
    size=np.array(gray.shape[::-1],float)
    if not min_labels<=len(numbers)<=24:return None
    num_values=np.array([v for v,p in numbers]);num_xy=np.asarray([p for v,p in numbers]).reshape(-1,2)
    use=(length>4.5)&(length<36)&(mid[:,1]<.90*size[1])
    pos=mid[use];norm=normal[use];rhs=(pos*norm).sum(1);edge_length=length[use]
    if len(pos)<12:return None
    # Fixed upper bound on line pairs keeps memory use independent of dial texture.
    if len(pos)>420:
        idx=(np.argsort(np.min(np.linalg.norm(pos[:,None]-num_xy[None],axis=2),axis=1))[:420]
             if len(num_xy) else np.linspace(0,len(pos)-1,420).astype(int))
        pos,norm,rhs,edge_length=pos[idx],norm[idx],rhs[idx],edge_length[idx]
    i,j=np.triu_indices(len(pos),1);det=norm[i,0]*norm[j,1]-norm[j,0]*norm[i,1]
    keep=abs(det)>.26;i,j,det=i[keep],j[keep],det[keep]
    xx=(rhs[i]*norm[j,1]-rhs[j]*norm[i,1])/det
    yy=(norm[i,0]*rhs[j]-norm[j,0]*rhs[i])/det
    valid=(xx>-.2*size[0])&(xx<1.2*size[0])&(yy>.19*size[1])&(yy<1.35*size[1])
    bins=np.column_stack((np.rint(xx[valid]/6),np.rint(yy[valid]/6))).astype(int)
    if not len(bins):return None
    centers,votes=np.unique(bins,axis=0,return_counts=True)
    candidates=[]
    for b in centers[np.argsort(votes)[-14:]]:
        center=6.*b
        aligned=np.abs(norm@center-rhs)<5
        ring=np.linalg.norm(pos-center,axis=1)
        rnums=np.linalg.norm(num_xy-center,axis=1)
        for probe in np.unique(np.rint(ring[aligned]/8))*8:
            if probe<45 or probe>.95*np.linalg.norm(size):continue
            ix=aligned&(abs(ring-probe)<max(4,.052*probe))
            if ix.sum()<10:continue
            angles=np.arctan2((pos[ix]-center)[:,1],(pos[ix]-center)[:,0])
            count=len(np.unique(np.rint(angles/.045)))
            if count<8:continue
            nc=(rnums>.73*probe)&(rnums<1.33*probe)
            if len(np.unique(num_values[nc]))<min_labels:continue
            support=ix.sum()*.37+count+np.count_nonzero(nc)*1.8
            candidates.append((support,center,probe,ix))
    if not candidates:return None
    best=max(candidates,key=lambda c:c[0]);score,center,probe,ix=best
    fitted=np.linalg.lstsq(norm[ix],rhs[ix],rcond=None)[0]
    if np.linalg.norm(fitted-center)<10:center=fitted
    ring=np.linalg.norm(pos[ix]-center,axis=1)
    radius=float(np.median(ring))
    return center,radius,pos[ix],edge_length[ix]


def graduation_geometry(image,features,numbers,min_labels=2):
    """Fit a scale fan and find its needle without assigning values to the arc ends."""
    ring=graduation_ring(features,numbers,min_labels)
    if ring is None:return None
    gray,mid,dirs,normal,length=features
    center,radius,tick_positions,tick_lengths=ring
    num_xy=np.asarray([p for v,p in numbers])
    delta=num_xy-center
    ratio=np.linalg.norm(delta,axis=1)/radius
    around=np.arctan2(delta[:,1],delta[:,0])
    numbered=(ratio>.63)&(ratio<1.33)
    if numbered.sum()<min_labels:return None
    rays=needle_lines(gray,mid,normal,dirs,length,center,radius)
    radial=radial_needle(gray,center,radius,around[numbered])
    if radial is None:
        b,g,r=cv2.split(cv2.resize(image,gray.shape[::-1]).astype(np.int16))
        red=np.maximum(0,r-np.maximum(b,g))
        if np.count_nonzero(red>40)>.0006*gray.size:
            color_needle=radial_needle(np.clip(255-2*red,0,255).astype('uint8'),
                                      center,radius,around[numbered])
            if color_needle is not None and color_needle[0]>35:radial=color_needle
    if radial is not None:
        ray=radial
        nearby=[r for r in rays if abs(np.angle(np.exp(1j*(r[1]-ray[1]))))<.075]
        if nearby:ray=nearby[0]
    elif rays:
        ray=rays[0]
        if any(v[0]>.64*ray[0] and abs(np.angle(np.exp(1j*(v[1]-ray[1]))))>.065 for v in rays[1:]):return None
    else:return None
    # Express the numeral angles relative to the needle so that crossing -pi/pi
    # does not reverse an interval. A local interpolation needs both neighbours.
    angles=np.angle(np.exp(1j*(around-ray[1])))
    ticks=tick_positions-center
    tick_angles=np.angle(np.exp(1j*(np.arctan2(ticks[:,1],ticks[:,0])-ray[1])))
    return center,radius,ray,angles,ratio,numbered,tick_angles,tick_lengths


def _read_numbered_arc(gray,size,unit,numbers,num_values,center,radius,ray,angles,ratio,
                       numbered,tick_angles,tick_lengths):
    # A centre-zero scale can print unsigned magnitudes to either side of zero.
    # A pair of repeated nonzero numerals at distinct angles cannot select a sign.
    for val in np.unique(num_values[numbered]):
        ph=angles[(num_values==val)&numbered]
        if len(ph)>1 and np.ptp(ph)>.28:return None
    # Parallel banks of numbers near the same angular positions indicate multiple ranges.
    parallel=set()
    for i,j in combinations(np.flatnonzero(numbered),2):
        if num_values[i]!=num_values[j] and abs(angles[i]-angles[j])<.11 and abs(ratio[i]-ratio[j])>.16:
            parallel.add(round(angles[i]/.18))
    if len(parallel)>=2:return None
    values=[]
    for ids in combinations(range(len(numbers)),3):
        ids=np.array(ids);ids=ids[np.argsort(angles[ids])]
        phi=angles[ids];v=num_values[ids];dr=ratio[ids]
        if min(dr)<.65 or max(dr)>1.31:continue
        if np.ptp(dr)>.16:
            # Endpoint legends on small voltmeters are often printed inside the
            # ring, with all the interior numerals outside. Require two adjacent
            # interior legends at the same depth to support such an endpoint.
            if not (v[0]==0 and dr[0]<min(dr[1:]) and abs(dr[1]-dr[2])<.075
                    and np.ptp(dr)<.33):continue
        if phi[0]>.025 or phi[-1]<-.025:continue
        gaps=np.diff(phi);steps=np.diff(v)
        if min(gaps)<.12 or max(gaps)>2.12 or not (min(steps)>0 or max(steps)<0):continue
        rates=steps/gaps
        if max(abs(rates))>1.72*min(abs(rates)):continue
        if max(gaps)>1.62 and max(abs(rates))>1.12*min(abs(rates)):continue
        physical_phi=major_tick_angles(phi,v,tick_angles,tick_lengths)
        val=float(np.interp(0.,phi if physical_phi is None else physical_phi,v))
        support=len([k for k in range(len(numbers)) if min(phi)-.03<=angles[k]<=max(phi)+.03 and
                     min(dr)-.06<=ratio[k]<=max(dr)+.06 and
                     abs(np.interp(angles[k],phi,v)-num_values[k])<.035*np.ptp(v)])
        bracket=0 if phi[1]>=0 else 1
        values.append((support,gaps[bracket],val,v,physical_phi is not None,phi))
    if not values:return None
    values.sort(key=lambda v:(-v[0],not v[4],v[1]))
    support,_,value,anchors,_,legend_angles=values[0]
    if any(c[0]>=support and c[1]<values[0][1]*1.45 and abs(c[2]-value)>.04*np.ptp(anchors) for c in values[1:]):return None
    fine=count_graduations(gray,center,radius,ray[1],legend_angles,anchors)
    if fine is not None:
        if abs(fine-value)>.07*np.ptp(anchors):return None
        value=fine
    return dict(value=float(value*unit[1]),unit=unit[0],anchors=(anchors*unit[1]).tolist(),
                pivot=(center/size).tolist(),tip=(ray[2]/size).tolist(),
                tick_edges=len(tick_lengths),needle_signal=round(float(ray[0]),2),minor_ticks_verified=fine is not None)
