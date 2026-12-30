"""Distinguish the long, indicating end of a two-sided needle from its tail."""
import math
import cv2
import numpy as np

from . import dial_landmarks as dl
from .measurement_units import inspection_result, live_reading


def align(image, hub, tip, mult=1., bias=0., delta=0.):
    u=np.subtract(tip,hub)
    v=np.array([-u[1],u[0]])
    mat=np.column_stack((u+v*delta,v-u*delta))*(mult/72)
    f=np.column_stack([mat,np.array(hub)+bias*v-mat@[95.5,31.5]])
    return cv2.warpAffine(image,f,(192,64),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)


def votes(net,image,hub,tip):
    """Return per-view [towards proposed tip, towards opposite end, neither]."""
    import torch
    offsets=[(1.,0.,0.),(.93,0.,0.),(1.08,0.,0.),(1.,-.01,.055),(1.,.01,-.055),(.88,.014,.03),(.88,-.014,-.03)]
    xs=[align(image,hub,tip,s,off,d)for s,off,d in offsets]
    batch=np.array(xs+[cv2.flip(z,1)for z in xs])
    with torch.inference_mode():
        a=net(torch.from_numpy(batch).permute(0,3,1,2).float()/255).softmax(1).cpu().numpy()
    return (a[:len(xs)]+a[len(xs):,[1,0,2]])*.5


def shaft_profile(image,hub,theta,r):
    """Verify extension of a thin shaft into the graduation band.

    Measure symmetric local contrast along rays. The point can be much narrower
    than the body. A terminal black tick on its own cannot pass this check.
    """
    steps=np.linspace(-.158,.158,65)
    direction=theta+steps
    d=np.stack([np.cos(direction),np.sin(direction)],1)
    t=np.linspace(.16,1.03,100)
    side=np.array([-1.,-.63,-.25,0.,.25,.63,1.])*np.clip(.061*r,3.,14.)
    points=hub+d[:,None,None,:]*t[None,:,None,None]*r+np.stack([-d[:,1],d[:,0]],1)[:,None,None,:]*side[None,None,:,None]
    x,y=points.reshape(len(d),-1,2).astype(np.float32).transpose(2,0,1)
    strip=cv2.remap(image,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    a=cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY).reshape(len(d),len(t),len(side)).astype('f')
    mid=.58*a[:,:,3]+.42*np.mean(a[:,:,2:5],2)
    left=np.mean(a[:,:,:2],2)
    right=np.mean(a[:,:,-2:],2)
    both=np.maximum(np.minimum(left,right)-mid,mid-np.maximum(left,right))
    s=np.clip((both-4)/50,0.,1.)
    outer=s[:,t>.69];inner=s[:,t<.72]
    score=.51*np.mean(inner,1)+.49*np.mean(outer,1)-.26*abs(steps)
    k=int(score.argmax())
    return dict(angle=float(direction[k]),quality=float(score[k]),inner=float(np.mean(inner[k]>.17)),
        outer=float(np.mean(outer[k]>.14)),correction_deg=float(np.degrees(steps[k])))


def interpolate(hub,angle,anchors,wh):
    """Interpolate on the observed ordered tick sequence, including wraparound."""
    marks=sorted(anchors,key=lambda a:a['value'])
    raw=np.asarray([a["tick"] for a in marks])*wh-hub
    values=np.asarray([a['value']for a in marks],dtype=float)
    if len(values)<3 or not np.all(np.isfinite(raw)) or not np.all(np.diff(values)>0):
        return
    ticks=np.unwrap(np.arctan2(raw[:,1],raw[:,0]))
    orient=1 if ticks[-1]>ticks[0]else -1
    pos=(ticks-ticks[0])*orient
    if pos[-1]<np.pi*.94 or pos[-1]>np.pi*1.99 or np.min(np.diff(pos))<.025:
        return
    x=(angle-ticks[0])*orient
    x=(x-pos[-1]/2+np.pi)%(2*np.pi)-np.pi+pos[-1]/2
    # Allow at most a small localization error at an actual, observed stop.
    if not -.085<=x<=pos[-1]+.085:
        return
    i=int(np.clip(np.searchsorted(pos,x)-1,0,len(pos)-2))
    f=(x-pos[i])/(pos[i+1]-pos[i])
    if pos[i+1]-pos[i]>np.deg2rad(105):return
    if f<0 and marks[0].get("views",0)<2:return
    if f>1 and marks[-1].get("views",0)<2:return
    f=float(np.clip(f,0.,1.))
    radius=np.linalg.norm(raw[i:i+2],axis=1)
    if np.min(radius)<20 or np.max(radius)>1.9*np.min(radius):return
    return dict(value=float((1-f)*values[i]+f*values[i+1]),limits=values[i:i+2].tolist(),fraction=f,
        radial_distance=float((1-f)*radius[0]+f*radius[1]),arc_position=float(np.clip(x/pos[-1],0.,1.)))


def review(reader,image,prior):
    if (prior.get("kind")!="pointer" or not live_reading(prior) or
        prior.get("multiplier") not in (None,1) or prior.get("active_range") or prior.get('alarm')
        or prior.get("acceptance_passed") or prior.get("channels") or prior.get("ambiguous_scale")
        or prior.get('unit_conflict') or prior.get('value_bounds') or reader._over_budget()):
        return prior
    g=prior.get('graduation_evidence')or{}
    anchors=g.get('anchors')or[]
    if (len(anchors)<3 or (g.get("sweep_deg")or 0)<170 or not prior.get('tip_xy_normalized')
        or not prior.get('pivot_xy_normalized') or any(not a.get('tick') or a.get('value')is None for a in anchors)):
        return prior
    path=reader.root/'models'/'needle_end.torchscript'
    if not path.is_file():return prior
    wh=np.array(image.shape[1::-1])
    hub,tip=np.asarray([prior['pivot_xy_normalized'],prior['tip_xy_normalized']])*wh
    r=float(np.linalg.norm(tip-hub))
    if not np.isfinite(r) or r<27:return prior
    score=votes(dl.load(path,'cpu'),image,hub,tip)
    if np.mean(score[:,1])<.82 or np.count_nonzero(score[:,1]>.76)<5 or reader._over_budget():return prior
    reverse=math.atan2(*(hub-tip)[::-1])
    test=interpolate(hub,reverse,anchors,wh)
    if not test:return prior
    prof=shaft_profile(image,hub,reverse,test['radial_distance'])
    if min(prof['inner'],prof['outer'])<.22 or prof["quality"]<.145:return prior
    q=interpolate(hub,prof["angle"],anchors,wh)
    if not q:return prior
    endpoint=(hub+np.array([np.cos(prof["angle"]),np.sin(prof["angle"])])*q["radial_distance"])/wh
    if np.any(endpoint<0) or np.any(endpoint>1) or reader._over_budget():return prior
    v=q['value']
    revised={k:o for k,o in g.items() if k not in ('visible_shaft_start','shaft_ink','shaft_support','shaft_contrast','subdivisions','prior_estimate','angular_value')}
    revised.update(near_values=q['limits'],tip_position=q['arc_position'],angular_value=v,
        direction_check=dict(reversed=True,tail_probability=round(float(np.mean(score[:,1])),4),
            prior_tip=prior['tip_xy_normalized'],previous_value=prior['value'],inner_support=round(prof['inner'],3),
            outer_support=round(prof['outer'],3),refinement_deg=round(prof['correction_deg'],3)))
    result=dict(prior,read_path='verified_needle_direction',value=v,printed_value=v,tip_xy_normalized=endpoint.tolist(),
        angular_fraction=q['fraction'],graduation_evidence=revised,geometry_method='local_confirmed_ray',
        estimate_only=True,alarm=None,confidence=None,confidence_calibrated=False,acceptance_passed=False)
    return inspection_result(result)
