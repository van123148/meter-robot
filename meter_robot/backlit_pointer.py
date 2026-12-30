"""Read a luminous scale when the needle and graduations have separate colours."""
from itertools import combinations
import re

import cv2
import numpy as np
from scipy.signal import find_peaks


def _periodic_peaks(trace, minimum):
    n=len(trace)
    peaked=np.tile(trace,3)
    hits,_=find_peaks(peaked,height=minimum,prominence=.14,distance=max(3,n//105))
    return hits[(hits>=n)&(hits<2*n)]-n


def _printed_stops(ink,center,plane):
    n=720
    angles=2*np.pi*np.arange(n)/n
    unit=np.column_stack((np.cos(angles),np.sin(angles))) @ np.linalg.inv(plane).T
    def samples(radii):
        xy=(center+unit[:,None]*np.asarray(radii)[None,:,None]).astype("float32")
        return cv2.remap(ink,xy[...,0],xy[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).mean(axis=1)
    # Long graduations protrude past the intervening shorter ones.
    first=_periodic_peaks(samples(np.linspace(1.085,1.17,12)),.46)
    second=_periodic_peaks(samples(np.linspace(1.10,1.185,12)),.44)
    small=_periodic_peaks(samples(np.linspace(.966,1.026,15)),.40)
    # Letter strokes move tangentially between radii. A long radial graduation
    # retains its angle at its inner and outer ends.
    common=[i for i in first if np.any(abs((second-i+n/2)%n-n/2)<=4)
            and np.any(abs((small-i+n/2)%n-n/2)<=3)]
    if not 5<=len(common)<=22:
        return None
    angles=2*np.pi*np.array(common)/n
    gaps=np.diff(np.r_[angles,angles[0]+2*np.pi])
    end=int(gaps.argmax())
    if gaps[end]<1.55*np.median(gaps):
        return None
    arc=np.unwrap(np.roll(angles,-end-1))
    pitch=np.diff(arc)
    if pitch.max()>1.35*np.median(pitch) or pitch.min()<.70*np.median(pitch):
        return None
    minor=small*2*np.pi/n
    return arc, minor


def _number_track(words,center,plane,ticks,green):
    # A label must be inside a long graduation and point to the same angle.
    stamps={}
    for w in words:
        label=w["text"].strip(" '").replace(",",".")
        if not re.fullmatch(r"-?(?:0|[1-9]\d{0,3})(?:\.\d{1,2})?",label) or w["confidence"]<.38:
            continue
        box=np.asarray(w["box"],dtype=float)
        if box.shape!=(4,2) or not np.isfinite(box).all():
            continue
        size=np.array(green.shape[::-1])
        x,y=np.clip(np.floor(box.min(axis=0)).astype(int),0,size)
        u,v=np.clip(np.ceil(box.max(axis=0)).astype(int),0,size)
        patch=green[y:v,x:u]
        if patch.size<6 or patch.mean()<.035:
            continue
        p=plane@(np.asarray(w["xy"])-center)
        if not .54<np.linalg.norm(p)<.96:
            continue
        distances=abs(np.angle(np.exp(1j*(np.arctan2(p[1],p[0])-ticks))))
        index=int(distances.argmin())
        if distances[index]>.22*np.median(np.diff(ticks)):
            continue
        key=(index,float(label))
        if key not in stamps or stamps[key]["confidence"]<w["confidence"]:
            stamps[key]=w
    lines={}
    for (i,a),(j,b) in combinations(stamps,2):
        if i==j or a==b:
            continue
        step=(b-a)/(j-i);zero=a-i*step
        selected=[(k,v,w) for (k,v),w in stamps.items() if abs(zero+k*step-v)<1e-5*abs(step)]
        if len(selected)<3 or sum(w["confidence"]>=.65 for _,_,w in selected)<2:
            continue
        key=(round(zero,7),round(step,7))
        lines[key]=(sum(w["confidence"] for _,_,w in selected),selected,zero,step)
    fits=sorted(lines.values(),key=lambda t:-t[0])
    if not fits or len(fits)>1 and fits[0][0]-fits[1][0]<.60:
        return None
    return fits[0][1:]


def _red_axis(mask,center,plane,radius):
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype("uint8"))
    found=[]
    for i in range(1,n):
        if not .0008*radius**2<stats[i,4]<.28*radius**2:
            continue
        x,y,w,h=stats[i,:4]
        yy,xx=np.where(labels[y:y+h,x:x+w]==i)
        pts=np.column_stack((xx+x,yy+y)).astype("float32")
        direction,perp,ox,oy=cv2.fitLine(pts,cv2.DIST_HUBER,0,.01,.01).ravel()
        d=np.array([direction,perp])
        base=np.array([ox,oy]);loc=(pts-base)@d
        low,high=np.percentile(loc,[2,98])
        width=np.ptp((pts-base)@[-d[1],d[0]])
        if high-low<.48*radius or high-low<3.3*max(width,1.):
            continue
        axis=base+np.array([low,high])[:,None]*d
        normal=(axis-center)@plane.T
        order=np.argsort(np.linalg.norm(normal,axis=1));near,far=normal[order]
        if np.linalg.norm(near)>.53 or not .72<np.linalg.norm(far)<1.40:
            continue
        line=far-near
        distance=abs(line[0]*near[1]-line[1]*near[0])/np.linalg.norm(line)
        if distance>.16:
            continue
        line=line/np.linalg.norm(line)
        t=-near@line+np.sqrt(max(0.,1.-distance**2))
        xy=near+t*line
        found.append((axis[order],np.arctan2(xy[1],xy[0])))
    return found[0] if len(found)==1 else None


def read_luminous_scale(photo,views,words):
    if not views:
        return None
    blue,green,red=cv2.split(photo[::5,::5].astype("int16"))
    if (np.mean(green-np.maximum(blue,red)>30)<.001 or
            np.mean(red-np.maximum(green,blue)>45)<.0007 or
            np.mean(np.maximum(red,np.maximum(blue,green))<77)<.25):
        return None
    blue,green,red=cv2.split(photo.astype("int16"))
    red_mask=(red-np.maximum(green,blue)>45)&(red>85)
    green_mask=(green-np.maximum(blue,red)>30)&(green>75)
    if (not .002<green_mask.mean()<.25 or not .001<red_mask.mean()<.16 or
            np.mean(np.maximum(red,np.maximum(blue,green))<77)<.30):
        return None
    for view in views:
        center=np.asarray(view["center"]);plane=np.asarray(view["plane"])
        if not np.isfinite(plane).all() or abs(np.linalg.det(plane))<1e-10:
            continue
        shaft=_red_axis(red_mask,center,plane,view["radius"])
        if shaft is None:
            continue
        stops=_printed_stops(green_mask.astype("float32"),center,plane)
        if stops is None:
            continue
        major,minor=stops
        fit=_number_track(words,center,plane,major,green_mask)
        if fit is None:
            continue
        printed,first,step=fit
        axis,theta=shaft
        t=(theta-major[0])%(2*np.pi)+major[0]
        j=int(np.searchsorted(major,t))
        if not 0<j<len(major) or min(k for k,_,_ in printed)>j-1 or max(k for k,_,_ in printed)<j:
            continue
        pitch=major[j]-major[j-1]
        phases=np.sort((minor-major[j-1])%(2*np.pi))
        inside=phases[(phases>.06*pitch)&(phases<.94*pitch)]/pitch
        # Infer the division count from actual lit small marks, permitting one
        # missing stroke where the moving needle covers the luminous graduation.
        divisions=[]
        for count in range(max(2,len(inside)+1),min(12,len(inside)+2)+1):
            idx=np.rint(inside*count).astype(int)
            if (len(idx)>=2 and len(set(idx))==len(idx) and min(idx)>=1 and max(idx)<count and
                    np.max(abs(inside*count-idx))<.25):
                divisions.append((count,idx))
        if len(divisions)!=1:
            continue
        count,idx=divisions[0]
        fraction=(t-major[j-1])/pitch
        positions=np.r_[0.,inside,1.]
        labels=first+(j-1+np.r_[0,idx,count]/count)*step
        k=int(np.clip(np.searchsorted(positions,fraction),1,len(positions)-1))
        value=float(np.interp(fraction,positions,labels))
        return dict(value=value,method="separate_luminous_needle_and_ticks",shaft="red_shaft_on_green_scale",
                    axis=axis,marks=[dict(v=v,xy=w["xy"]) for _,v,w in printed],
                    span=abs(step)*(len(major)-1),bounds=sorted(labels[k-1:k+1].tolist()),
                    counted_minor_step=abs(step)/count)
    return None
