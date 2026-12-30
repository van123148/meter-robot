"""Verify a clipped half of a centre-zero moving-coil instrument.

The calibrated arc is allowed to expand only when the same magnitude can be
read beyond zero, in precisely the mirrored location. Never manufacture the
missing ticks or infer the instrument's electrical connection from geometry.
"""
import cv2
import numpy as np

from . import field_review as fr, numeral_check


def _grid(gray,origin,axis,rate,extent):
    radius=np.linalg.norm(axis)
    if extent<7 or rate*radius<3.45:return
    normal=axis/radius
    across=np.array([-normal[1],normal[0]])
    margin=extent+1+int(.06*extent)
    steps=np.arange(-margin,margin+.01,.05)
    directions=np.cos(rate*steps)[:,None]*normal+np.sin(rate*steps)[:,None]*across
    paths=origin+directions[None,:,:]*radius*np.linspace(.968,1.048,21)[:,None,None]
    if (paths<0).any() or (paths>=np.array(gray.shape[1::-1])-1).any():return
    profile=cv2.remap(gray,np.float32(paths),None,cv2.INTER_LINEAR).astype('f').mean(0)
    # Dark dashes, with light valleys on either side. Reject solid bands,
    # shadows and a single mirrored digit on an otherwise empty face.
    trough=np.minimum(np.roll(profile,8),np.roll(profile,-8))-profile
    centres=[]
    for sign in [-1,1]:
        best=None
        for stride in np.linspace(.944,1.056,29):
            ix=np.arange(1,extent+1)
            m=np.rint((margin+sign*stride*ix)*20).astype(int)
            local=m[:,None]+np.arange(-4,5)
            z=local[np.arange(extent),np.argmax(trough[local],axis=1)]
            strong=trough[z]>14.
            score=float(np.minimum(70,np.maximum(trough[z],0)).sum()-.75*abs(m-z).sum())
            if best is None or score>best[0]:best=(score,strong,stride,z)
        _,strong,stride,z=best
        if (np.mean(strong)<.59 or np.mean(strong[:5])<.6 or
                np.mean(strong[-5:])<.6):return
        spacing=np.diff(steps[z])
        pairs=strong[1:]&strong[:-1]
        if pairs.sum()<3 or np.median(np.abs(abs(spacing[pairs])-stride))>.135:return
        centres.append(dict(direction=int(sign),ticks=int(strong.sum()),slots=int(extent),
                         pitch_deg=round(float(np.degrees(stride*rate)),4)))
    return centres


def _agree(z,xy,value,rad):
    for point in z:
        if np.linalg.norm(point["center"]-xy)>.115*rad:continue
        votes=[]
        for s,conf in point["opinions"]:
            if conf<.53:continue
            try:v=float(s)
            except (TypeError,ValueError):continue
            if np.isfinite(v):votes.append(v)
        n=sum(v==value for v in votes)
        if n>=3 and n>.65*len(votes):return n,point["center"]


def review(reader,image,p):
    if (p.get('kind')!='pointer' or p.get('status')!='candidate' or p.get('channels')
        or p.get('quantity')not in ('current','voltage') or p.get('multiplier')!=1
        or p.get('active_range') or p.get('configured_range') or p.get('terminal_range')
        or p.get('unit_conflict') or p.get('polarity') or p.get('centre_zero_check')
        or p.get('value') is None or p.get('value')<=0
        or not p.get('pivot_xy_normalized') or not p.get('tip_xy_normalized')
        or reader._over_budget()):return p
    g=p.get('graduation_evidence')or{}
    marks=g.get('anchors')or[]
    traced=g.get('subdivisions')or{}
    count=traced.get('n',0)
    if (len(marks)<3 or len(marks)>12 or g.get("shaft_support",0)<.82
        or g.get('shaft_ink',{}).get("connected",0)<.7 or not 3<=count<=32
        or not all(m.get('numeral') and m.get('tick') and m.get('ocr_votes',0)>=2 for m in marks)
        or not all(m.get('value')is not None for m in marks)):return p
    vals=np.asarray([m["value"]for m in marks],float)
    if (vals[-1]!=0 or np.any(np.diff(vals)>=0) or p['value']>.42*vals[-2]
        or traced.get("limits")!=vals[-2:].tolist() or not np.isclose(traced.get("result",0),p["value"])
        or not np.isclose(p["value"],p.get("printed_value",0))):return p
    span=count*vals[0]/vals[-2]
    if not 7<=span<=60 or abs(round(span)-span)>.02:return p
    wh=np.array(image.shape[1::-1])
    o,t=np.float64([p["pivot_xy_normalized"],p["tip_xy_normalized"]])*wh
    ticks,nums=[np.float64([m[k]for m in marks])*wh for k in ("tick","numeral")]
    axis=ticks[-1]-o
    radius=np.linalg.norm(axis)
    if radius<56 or axis[1]>-.92*radius:return p
    right=np.array([-axis[1],axis[0]])/radius
    delta=np.arctan2((ticks-o)@right,(ticks-o)@(axis/radius))
    step=-delta[-2]/count
    if (step<=0 or delta[0]<-1.35 or (t-o)@right>0 or
        np.max(abs(delta-delta[0]*vals/vals[0]))>.072 or abs(delta[0]+step*span)>.062):return p
    other=nums-2*np.outer((nums-o)@right,right)
    if np.any(other<=0)or np.any(other>=wh):return p
    grid=_grid(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),o,axis,step,round(span))
    if not grid:return p
    hull=np.vstack([nums,other,ticks,ticks-2*np.outer((ticks-o)@right,right),o])
    box=np.clip(np.r_[hull.min(0)-.15*radius,hull.max(0)+.15*radius]/np.tile(wh,2),0,1)
    root=reader.root/'models'
    if not all((root/w).is_file() for w in (fr.DIAL,fr.NUMBER)) or reader._over_budget():return p
    dl=fr.landmarks
    device=reader.device
    views=dl.predict(dl.load(root/fr.DIAL,device),device,image,box,expired=reader._over_budget)
    z=numeral_check.inspect_numbers(dl.load(root/fr.NUMBER,device),image,views,device,reader._over_budget)
    check=[_agree(z,pt,v,radius)for pt,v in [(nums[-1],0),(nums[0],vals[0]),(other[0],vals[0])]]
    if not all(check) or reader._over_budget():return p
    left,zero,right_label=check[1][1],check[0][1],check[2][1]
    if (abs((left+right_label-2*zero)@right)>.102*radius or
        abs(np.linalg.norm(left-o)-np.linalg.norm(right_label-o))>.09*radius):return p
    # Keep the printed (unsigned) magnitude. Left-negative is a convention,
    # not an independent observation of wiring or polarity.
    value=-p['value']
    check_result=dict(polarity="left_negative_inferred_from_symmetric_electrical_scale",
            polarity_verified=False, unsigned_magnitude=p['value'], check_bbox=box.tolist(),
            other_endpoint=dict(printed_value=float(vals[0]),numeral=(right_label/wh).tolist(),votes=check[2][0]),
            measured_spacing=grid, alternative_value=p['value'])
    signed=[-float(v) if v else 0.0 for v in vals]
    sub=dict(traced,limits=signed[-2:],result=value,step=abs(traced.get('step',vals[-2]/count)))
    evidence=dict(g,near_values=signed[-2:],subdivisions=sub,
                  anchors=[dict(m,value=v,printed_magnitude=m['value'])for m,v in zip(marks,signed)])
    if g.get("angular_value")is not None:evidence['angular_value']=-abs(g['angular_value'])
    if len(p.get('measurements')or[])!=1:return p
    measured=dict(p['measurements'][0],value=value,estimate_only=True,polarity_verified=False)
    from .signed_travel import centered_indication
    return centered_indication(dict(p,value=value,measurements=[measured],graduation_evidence=evidence,
        anchor_values=signed,observed_scale_interval=[signed[0],float(vals[0])],
        centre_zero_check=check_result,estimate_only=True,acceptance_passed=False,
        polarity=check_result["polarity"],polarity_verified=False))
