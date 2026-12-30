"""Locate a complete row of light ticks with broad major marks on a dark dial."""

import cv2
import numpy as np
from scipy.signal import find_peaks

from . import field_review as fr
from .measurement_units import inspection_result,live_reading


def batteries(image,hub,radius,*,wide=False):
    """A battery legend has two posts, an outlined case and separate '-' and '+'."""
    wh=np.array(image.shape[1::-1])
    reach,above=(1.37,.67) if wide else (1.04,.24)
    x,y,r,b=np.clip(np.r_[hub-[reach*radius,above*radius],hub+[reach*radius,.85*radius]],
                           0,np.tile(wh,2)).astype(int)
    if x>=r or y>=b:return
    g=cv2.cvtColor(image[y:b,x:r],cv2.COLOR_BGR2GRAY)
    levels=[190,212,165]
    if wide:
        lo,hi=np.percentile(g,(28,99))
        if hi-lo<32:return
        levels.extend([lo+frac*(hi-lo)for frac in (.56,.69,.82)])
    for threshold in levels:
        _,ids,components,_=cv2.connectedComponentsWithStats(np.uint8(g>=threshold))
        for i,(l,t,w,h,n)in enumerate(components[1:],1):
            if not (.25*radius<w<.65*radius and 1.23<w/h<2.09 and .13<n/(w*h)<.49 and h>=12):continue
            case=cv2.resize(np.uint8(ids[t:t+h,l:l+w]==i),(72,48),interpolation=cv2.INTER_NEAREST)
            if min(case[10:40,:11].any(1).mean(),case[10:40,-11:].any(1).mean(),
                   case[:14,3:-3].any(0).mean(),case[-10:,3:-3].any(0).mean())<.83:continue
            if case[16:37,14:58].mean()>.05:continue
            if min(case[:5,6:29].sum(),case[:5,43:66].sum())<10:continue
            inside=components[1:]
            shapes=[(a,c,dx,dy)for a,c,dx,dy,area in inside if l+.08*w<a and a+dx<l+.92*w and t+.22*h<c
                    and c+dy<t+.9*h and area>.004*h*w and .1*w<dx<.35*w]
            if len(shapes)!=2:continue
            minus,plus=sorted(shapes,key=lambda z:z[3]/z[2])
            if minus[3]>.51*minus[2] or not .63<plus[3]/plus[2]<1.5:continue
            if abs(plus[0]-minus[0])<.34*w or abs(plus[1]+.5*plus[3]-minus[1]-.5*minus[3])>.14*h:continue
            return (np.array([x+l,y+t,x+l+w,y+t+h])/np.tile(wh,2)).tolist()


def stepped_voltage(image,p):
    """Dimension hint from a polarity icon and a positive graduated scale.

    A charge percentage, centre-zero ammeter or stand-alone battery lamp
    is insufficient. Do not change any scale values or needle angles.
    """
    from .inscriptions import allowed
    if not allowed(p) or p.get("unit") or p.get("quantity") not in (None,"voltage"):return p
    if p.get("geometry_method") not in ("visible_shaft_and_three_labels","colored_shaft",
                                          "graduation_fan"):return p
    lohi=p.get("observed_scale_interval") or []
    if len(lohi)!=2 or not p.get("bbox"):return p
    lo,hi=lohi
    nums=sorted(set((p.get("scale_values")or [])+(p.get("anchor_values") or [])+[lo,hi]))
    if (len(nums)!=3 or min(nums)!=lo or max(nums)!=hi or not np.isfinite(nums).all()
        or not np.isclose(nums[1],.5*(lo+hi)) or not 3.<lo<p["value"]<hi<70.
        or not 1.1<hi/lo<2.65):return p
    nominal=6.*round(nums[1]/6.)
    if nominal<=0 or not (.6<lo/nominal<.96 and 1.07<hi/nominal<1.61):return p
    wh=np.float64(image.shape[1::-1])
    o,t=np.float64([p["pivot_xy_normalized"],p["tip_xy_normalized"]])*wh
    d=t-o
    r=np.linalg.norm(d)
    if r<75 or -d[1]<.56*r:return p
    rect=batteries(image,o,r,wide=True)
    if not rect:return p
    box=np.array(p["bbox"])
    if (np.any(rect[:2]<box[:2])or np.any(rect[2:]>box[2:])):return p
    delta=(np.mean(np.array(rect).reshape(2,2),0)*wh-o)/r
    if not (.29<abs(delta[0])<1.12 and -.50<delta[1]<.76):return p
    q=fr.publish_unit(p,"V","battery_symbol_and_voltage_span",rect,
               dict(inferred=True,source="battery_polarity_symbol",printed_limits=lohi,
                    visible_numbers=nums,rescaled=False))
    return dict(q,unit_inferred=True,measurements=[],review_required=True,
                instrument_type_source="battery_polarity_symbol")


def regular_marks(profile,labels):
    """Fit both edges and the midpoint, rejecting missing ticks and duplicated fine marks."""
    peaks,q=find_peaks(profile,distance=20,prominence=27,width=3.3)
    points=(q['left_ips']+q['right_ips'])*.05-75.
    widths=q['widths']
    for n in range(len(points),9,-1):
        if n%2==0:continue
        for start in range(len(points)-n+1):
            ticks=points[start:start+n]
            size=widths[start:start+n]
            gaps=np.diff(ticks);pitch=np.median(gaps)
            if (pitch<2.9 or pitch>12 or np.max(abs(gaps/pitch-1.))>.24 or
                np.ptp(ticks)<.67*np.ptp(labels) or np.ptp(ticks)>1.11*np.ptp(labels)):continue
            if max(abs(labels[[0,2]]-ticks[[0,-1]]))>2.8*pitch or abs(labels[1]-ticks[n//2])>.65*pitch:continue
            major=np.flatnonzero(size>1.65*np.median(size))
            if (len(major)<3 or major[0]!=0 or major[-1]!=n-1 or n//2 not in major or
                np.ptp(np.diff(major))>0 or not np.all(size[major]<9*pitch)):continue
            return ticks


def review(image,p):
    """Always interpolate between adjacent observed ticks. A legend confirming
    voltage must be present before accepting a battery dial without printed V."""
    if (not live_reading(p) or p.get("kind")!="pointer" or p.get("unit")not in (None,"V")
        or p.get("channels") or p.get("active_range")or p.get("station_id")or p.get("acceptance_passed")
        or p.get("multiplier")not in (None,1) or p.get('observed_unit')or p.get("alarm")
        or not p.get("tip_xy_normalized")or not p.get("pivot_xy_normalized")):return p
    ev=p.get("graduation_evidence")or{}
    ink=ev.get("shaft_ink")or{}
    refs=ev.get("anchors")or[]
    if (len(refs)!=3 or min(a.get("ocr_votes",0)for a in refs)<3 or ink.get("colored",0)<.44
        or ink.get("connected",0)<.72 or ev.get("shaft_support",0)<.77):return p
    vals=np.array([a["value"]for a in refs])
    if vals[0]<=0 or vals[2]<=vals[0] or not np.isclose(vals[1],(vals[0]+vals[2])/2.):return p
    wh=np.array(image.shape[1::-1])
    origin=wh*p["pivot_xy_normalized"]; tip=wh*p["tip_xy_normalized"]
    radius=np.linalg.norm(tip-origin)
    if radius<73:return p
    def angle(v):
        return np.degrees(np.arctan2(v[...,0],-v[...,1]))
    target=angle(tip-origin)
    labels=angle(np.array([a['tick']for a in refs])*wh-origin)
    if not (-78<labels[0]<-23 and -17<labels[1]<17 and 23<labels[2]<78 and labels[0]<target<labels[2]):return p
    rect=batteries(image,origin,radius)
    if not rect:return p
    phi=np.deg2rad(np.arange(-75,75,.10))
    distance=radius*np.linspace(.9,1.18,53)
    ring=cv2.remap(image,(origin[0]+np.outer(distance,np.sin(phi))).astype('f'),
        (origin[1]-np.outer(distance,np.cos(phi))).astype('f'),cv2.INTER_LINEAR)
    tracks=[]
    for i,j in [(4,26),(13,34),(22,45),(19,38)]:
        profile=ring[i:j].mean(0).max(1)
        ticks=regular_marks(profile,labels)
        if ticks is not None:tracks.append(ticks)
    if len(tracks)<2 or len({len(t)for t in tracks})!=1:return p
    points=np.median(tracks,axis=0)
    if np.max(abs(tracks-points))>1.1 or not points[0]<target<points[-1]:return p
    levels=np.linspace(vals[0],vals[2],len(points))
    j=np.searchsorted(points,target)
    fraction=float((target-points[j-1])/(points[j]-points[j-1]))
    value=float(levels[j-1]+fraction*(levels[j]-levels[j-1]))
    if abs(value-p["value"])>.124*np.ptp(vals):return p
    info=dict(visible_ticks=len(points),confirming_bands=len(tracks),step=float(levels[1]-levels[0]),
        angles=points.round(3).tolist(),at=float(target),nearest=levels[j-1:j+1].tolist(),
        previous=p["value"],source="bright_divisions_on_dark_arc")
    new=inspection_result(dict(p,read_path="bright_minor_graduations",value=value,printed_value=value,
        angular_fraction=fraction,graduation_evidence=dict(ev,near_values=info["nearest"],bright_ticks=info)))
    # A battery icon on an arbitrary meter can also mean state of charge or
    # current. Infer voltage only for a unipolar, stepped scale around the
    # nominal voltage of a string of lead-acid cells. Retain the visual basis.
    if p.get("unit") is None:
        if not (1.1<vals[2]/vals[0]<2.65 and vals[0]>3. and vals[2]<70.):return new
        nominal=6.*round(vals[1]/6.)
        if nominal<=0 or not (.60<vals[0]/nominal<.96 and 1.07<vals[2]/nominal<1.61):return new
        new=fr.publish_unit(new,"V","battery_symbol_and_voltage_span",rect,
            dict(inferred=True,source="battery_polarity_symbol",printed_limits=[float(vals[0]),float(vals[2])]))
        new.update(unit_inferred=True,measurements=[],review_required=True,
                   instrument_type_source="battery_polarity_symbol")
    return new
