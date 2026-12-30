"""Reread a suspect short bracket using the complete visible single-ring scale."""
import math

import cv2
import numpy as np

from . import needle_end as ne,field_review as fr
from .measurement_units import live_reading,inspection_result, UNIT_QUANTITY


def eligible(prior):
    if (not live_reading(prior) or prior.get('kind')!='pointer' or prior.get('multiplier')not in(None,1)
        or not prior.get('bbox') or not prior.get('pivot_xy_normalized') or not prior.get('tip_xy_normalized')
        or any(prior.get(k)for k in ('channels','active_range','terminal_range','configured_range','value_bounds',
           'scale_selection_uncertain','station_id','unit_conflict','confidence_calibrated','acceptance_passed',
           'ambiguous_scale','alarm','requested_quantity','requested_quantities','ambiguous_target'))):return False
    path=prior.get('read_path')
    a=prior.get('anchor_values')or[]
    if path in ('local_angular_bracket','optical_dial_review','segmented_pressure_scale'):
        return len(a) in (2,3) and (not prior.get('unit')or UNIT_QUANTITY.get(prior.get('unit'))=='pressure')
    # A bare A can be the last letter of MPa. Check only unlocalized units.
    if path=='trained_face_numbered_grid' and not prior.get('unit_bbox')and prior.get('unit')=='A':
        return len(a)>=3
    return False

def angle(p,wh):
    u=(np.asarray(p['tip_xy_normalized'])-p['pivot_xy_normalized'])*wh
    return math.atan2(u[1],u[0]),np.linalg.norm(u)

def diff(a,b):
    return abs((a-b+math.pi)%(2*math.pi)-math.pi)

def near_peak(image,hub,theta,r):
    """Contrast of a line through the hub, including the shaft's narrow outer half.
    A parallel displaced reflection has weaker support close to the spindle."""
    t=theta+np.linspace(-.095,.095,45)
    d=np.stack([np.cos(t),np.sin(t)],1)
    pos=np.linspace(.20,.96,73)
    offsets=np.array([-1.,-.73,-.2,0.,.2,.73,1.])*np.clip(.098*r,4.5,17.)
    a=hub+np.einsum('ij,k->ikj',d,pos)[:,:,None]*r
    a=a+np.stack([-d[:,1],d[:,0]],1)[:,None,None]*offsets[None,None,:,None]
    x,y=a.reshape(len(d),-1,2).astype('f').transpose(2,0,1)
    colors=cv2.remap(image,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    mono=cv2.cvtColor(colors,cv2.COLOR_BGR2GRAY).astype('f').reshape(len(d),len(pos),-1)
    side=np.minimum(np.mean(mono[:,:,:2],2),np.mean(mono[:,:,-2:],2))
    center=np.mean(mono[:,:,2:5],2)
    ink=np.maximum(0,side-center)
    coverage=np.clip((ink-5)/52,0.,1.)
    index=np.argmax(coverage.mean(1)-.9*abs(t-theta))
    return dict(theta=float(t[index]),score=float(coverage[index].mean()),
        inner=float(coverage[index,:30].mean()),outer=float(coverage[index,-26:].mean()),
        ink=float(np.median(center[index])),contrast=float(np.median(ink[index])))

def replace(p,prior,v,why,tip=None,pivot=None,detail=None):
    """Keep old and fresh hypotheses separate, remove stale interpolation and unit metadata."""
    g=p.get('graduation_evidence')or{}
    span=p['observed_scale_interval']
    if not min(span)<=v<=max(span):return prior
    prior_summary=dict(read_path=prior.get("read_path"),value=prior["value"],unit=prior.get("unit"),
                       anchors=prior.get('anchor_values'),tip=prior.get('tip_xy_normalized'))
    changed=tip is not None or pivot is not None or v!=p['value']
    trimmed=dict(g)
    if changed:
        filtered=('subdivisions','shaft_ink','shaft_support','visible_shaft_start','shaft_contrast',
            'tip_position','angular_value','endpoint_alignment','observed_stop')
        trimmed={k:v for k,v in g.items()if k not in filtered}
        trimmed['before_line_check']=dict(value=p['value'],tip=p['tip_xy_normalized'])
    out=dict(p,read_path="verified_whole_arc",value=v,printed_value=v,confidence_calibrated=False,
             acceptance_passed=False,estimate_only=True,alarm=None,confidence=None,graduation_evidence=trimmed,
             arc_review=dict(method=why,prior=prior_summary,checks=detail or {}))
    if changed:
        out.pop('angular_fraction',None)
        if tip is not None:out['tip_xy_normalized']=tip
        if pivot is not None:out['pivot_xy_normalized']=pivot
        if detail and 'bounds' in detail:trimmed['near_values']=detail['bounds']
    if prior.get("classification") is not None:out['classification']=prior["classification"]
    out.pop("target_face",None)
    if not out.get('unit')and prior.get('unit'):
        if not prior.get('unit_bbox')or UNIT_QUANTITY.get(prior['unit'])!='pressure':return prior
        out=fr.publish_unit(out,prior['unit'],prior.get('unit_evidence'),prior['unit_bbox'],prior.get('unit_checks'))
    return inspection_result(out)


def agree(reader,image,prior,p):
    if not p or not live_reading(p):return
    g=p.get('graduation_evidence')or{}
    marks=g.get('anchors',[])
    if (len(marks)<4 or g.get('sweep_deg',0)<181 or g.get('agreement',0)<2 or g.get('shaft_support',0)<.48
        or g.get('shaft_contrast',0)<18 or p.get("active_range") or p.get('multiplier')not in (None,1)
        or p.get('unit') and UNIT_QUANTITY.get(p.get('unit'))!='pressure'
        or min(m.get('views',0)for m in marks)<2):return
    span=abs(marks[-1]['value']-marks[0]['value'])
    if span<=0 or not p.get('observed_scale_interval'):return
    pivot=np.array(p['pivot_xy_normalized'])
    wh=np.array(image.shape[1::-1])
    origin=pivot*wh;hub=np.array(prior['pivot_xy_normalized'])*wh
    r=np.median(np.linalg.norm(np.asarray([m['tick']for m in marks])*wh-origin,axis=1))
    if r<37 or np.linalg.norm(hub-origin)>.63*r:return
    anchors=sorted([m['value']for m in marks])
    old=prior['anchor_values']
    v=prior['value'];q=p['value']
    ad,dist=angle(prior,wh);nd,nr=angle(p,wh)
    ink=g.get('shaft_ink')or{}
    support=g.get('confirming_views',0)
    match=(p.get('unit_checks')or{}).get('matches_dial_head')
    if prior.get('unit')and p.get('unit')and prior['unit']!=p['unit']:
        if (prior.get('unit_bbox') or prior.get('unit_evidence') or not match or support<1
            or g.get('agreement',0)<5 or diff(ad,nd)>.21 or abs(q-v)>.04*span):return
        return replace(p,prior,q,'localized_pressure_legend')
    # A bracket spanning the blank arc between the ends is not a real interval.
    if len(old)==2 and old[0]>old[1] and abs(old[1]-old[0])>.58*span and len(marks)>=5:
        corrected=ne.review(reader,image,p)
        if corrected is p:return
        theta,_=angle(corrected,wh)
        if diff(theta,ad)<.15 and all(any(np.isclose(x,y)for x in anchors)for y in old):
            return replace(corrected,prior,corrected['value'],'reverse_end_and_blank_arc')
    if not match or not p.get('unit')or g['sweep_deg']<212:return
    if ((v>max(anchors)+.05*span or v<min(anchors)-.05*span)and len(marks)>=5 and
         g.get('shaft_support',0)>.84 and support>=1 and ink.get('connected',0)>.81 and
         (dist<.5*r or diff(ad,nd)<.25)and
         any(z!=0 and any(np.isclose(z,10*t) or np.isclose(10*z,t) for t in anchors)for z in old)):
        return replace(p,prior,q,'fraction_and_full_scale')
    if any(not any(np.isclose(x,y)for x in anchors)for y in old):return
    if abs(q-v)>.12*span:return
    if len(old)==3 and min(np.diff(sorted(old)))>0:
        delta=np.diff(sorted(old))
        if max(delta)>2.6*min(delta) and len(marks)>=5 and support>=1 and g['shaft_support']>.86 and diff(ad,nd)<.1:
            return replace(p,prior,q,'missing_intermediate_labels')
    if len(old)!=2 or support<1:return
    # On oblique faces a shaded parallel edge can resemble a second needle.
    # Keep the original, genuinely darker ray if it passes through the pivot
    # and is aligned with the regular sequence on both sides of the missing digit.
    if .125<diff(ad,nd)<.48 and np.linalg.norm(hub-origin)<.19*r:
        primary=near_peak(image,hub,ad,dist);other=near_peak(image,origin,nd,nr)
        local=ne.interpolate(hub,primary["theta"],marks,wh)
        if (local and primary['score']>.61 and primary['inner']>.59 and primary['outer']>.45
            and primary['contrast']>32 and primary['score']>other['score']+.2 and primary['ink']+15<other['ink']
            and abs(local['value']-v)<.053*span and min(old)<=local['value']<=max(old)):
            ticks=sorted(marks,key=lambda x:x['value'])
            angles=np.unwrap(np.arctan2(*((np.asarray([m['tick']for m in ticks])*wh-hub).T[::-1])))
            values=np.asarray([m['value']for m in ticks])
            slopes=np.diff(angles)/np.diff(values)
            if np.max(abs(slopes-np.median(slopes)))>.24*abs(np.median(slopes)):return
            # Use the fitted pitch of the observed arc to reduce endpoint bias.
            deg=primary['theta']+2*math.pi*round((np.mean(angles)-primary['theta'])/(2*math.pi))
            fit=np.polyfit(angles,values,1)
            estimate=float(np.polyval(fit,deg))
            if abs(estimate-local['value'])>.021*span or not min(old)<=estimate<=max(old):return
            tip=((hub+dist*np.array([math.cos(deg),math.sin(deg)]))/wh).tolist()
            return replace(p,prior,estimate,'shaft_over_shadow',tip,prior['pivot_xy_normalized'],
                  dict(shaft=primary,secondary=other,bounds=local['limits'],local=local['value']))
    # A short radial run on an oblique face can be a subset of the minor marks.
    # Retain the angular solution only if the number of divisions implied by
    # that subset conflicts with other visible strokes.
    sub=g.get('subdivisions') or {}
    if (g.get('angular_value')is not None and len(marks)>=5 and g['agreement']>=4 and support>=2
        and sub.get('n',100)<=4 and diff(ad,nd)<.57 and g['shaft_support']>.76):
        angle_value=float(g['angular_value'])
        ray=near_peak(image,origin,nd,nr)
        if (ray['outer']>.80 and ray['score']>.4 and .01*span<abs(q-angle_value)<.055*span
            and min(old)<angle_value<max(old) and abs(angle_value-v)<.087*span):
            return replace(p,prior,angle_value,'partial_minor_run',detail=dict(bounds=g['near_values'],shaft=ray))
    return

def review(reader,image,p,boxes):
    if not eligible(p) or reader._over_budget() or reader.optical_dial is None:return p
    folder=reader.root/'models'
    if not all((folder/k).is_file() for k in [fr.DIAL,fr.LETTER,fr.CHECK]):return p
    pair=tuple(fr.lettering.detector(folder/x,reader.device)for x in (fr.LETTER,fr.CHECK))
    for b in boxes[:2]:
        if reader._over_budget():return p
        prior=dict(kind='pointer',value=None,unit=None,status='unreadable',bbox=b,
            reason='unverified_shaft_or_scale',_enclosed_face=True,target_face=dict(bbox=b))
        q=fr.read_dial(image,prior,folder,pair,reader.optical_dial.numeral,reader.device,reader._over_budget,lambda:reader.pointer.ocr)
        if reader._over_budget():return p
        result=agree(reader,image,p,q)
        if result is not None and result is not p:return result
    return p
