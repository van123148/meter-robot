"""Check scale letters and tick counts against contact with the photographed shaft.

Only modifies unconverted face readings. Do this before electrical range selection.
"""
import cv2
import numpy as np

from .measurement_units import inspection_result


def _polyline(ticks,index,fraction):
    """Smooth the arc through the two numbered ticks, with tangents from their neighbours."""
    a,b=ticks[index:index+2]
    d=b-a
    left=.5*(b-ticks[index-1]) if index else d+.5*(d-(ticks[index+2]-b))
    right=.5*(ticks[index+2]-a) if index+2<len(ticks) else d+.5*(d-(a-ticks[index-1]))
    u=np.asarray(fraction).reshape(-1,1)
    return a+u*d+u*(1-u)*((1-u)*(left-d)-u*(right-d))


def _marks(image,pivot,ticks,index,dark,debug):
    """Look for a regular series of tick strokes at several depths along an interval.

    Depth is unknown (the landmark may fall at either end of each mark).
    Do not count one shaft edge, text or a bezel as many subdivisions.
    """
    arc=_polyline(ticks,index,np.linspace(-.06,1.06,225))
    ray=arc-pivot
    span=float(np.linalg.norm(ticks[index+1]-ticks[index]))
    if span<23:return []
    depth=np.linspace(-.41,.41,63)
    grid=arc[None,:,:]+(depth[:,None,None]*span)*ray[None,:,:]/np.maximum(1,np.linalg.norm(ray,axis=1))[None,:,None]
    band=cv2.remap(image,grid.astype(np.float32),None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    gray=cv2.cvtColor(band,cv2.COLOR_BGR2GRAY).astype('f')
    if not dark:gray=255.-gray
    # Along the curved baseline, compare the stroke to both shoulders.
    delta=max(3,round(200*1.6/span))
    profile=(np.minimum(np.roll(gray,delta,axis=1),np.roll(gray,-delta,axis=1))-gray)
    profile=cv2.blur(profile,(3,8))
    if debug is not None:debug['preview']=cv2.resize(band,(675,189))
    result=[]
    for n in range(3,min(16,int(span/2.7))+1):
        centres=np.arange(1,n)/n
        # Endpoints have a subpixel localization error which can shift all ticks a little.
        x=12+200*centres[None,:]+np.arange(-8,9)[:,None]
        x=np.clip(x.round().astype(int),0,224)
        high=profile[:,x]
        low=profile[:,(x+round(100/n)).clip(0,224)]
        present=(high>5)&(high>low+6)
        energy=np.clip(high-low,-16.,44.).mean(-1)
        metric=energy*present.mean(-1)
        a,b=np.unravel_index(metric.argmax(),metric.shape)
        score=float(metric[a,b])
        if present[a,b].mean()<.7 or score<6.5:continue
        result.append(dict(count=n,strength=round(score,2),hits=int(present[a,b].sum())))
    return sorted(result,key=lambda d:-d['strength'])


def _letter_collision(p,anchors):
    if p.get("unit_evidence")!="verified_panel_caption" or not p.get("unit"):return []
    bb=p.get('unit_bbox')
    if np.shape(bb)!=(4,):return []
    checks=p.get("unit_checks")or{}
    for name in ("primary","check"):
        vote=checks.get(name)or{}
        if vote.get('score',0)<.78 or vote.get('hits',0)<5 or vote.get('word')!=p['unit']:return []
    return [i for i,a in enumerate(anchors) if np.shape(a.get('numeral'))==(2,)
            and bb[0]<=a['numeral'][0]<=bb[2] and bb[1]<=a['numeral'][1]<=bb[3]]


def _resolve_collision(values,angles,anchors,j):
    """Use neighbouring confirmed graduations when a letter was read as a number."""
    if j<=0 or j>=len(anchors)-1 or abs(angles[j])>8:return
    if not angles[j-1]<0<angles[j+1] or min(a.get('views',0) for a in anchors)<2:return
    good=np.arange(len(values))!=j
    if min(anchors[i].get("ocr_votes",0)for i in (j-1,j+1))<2:return
    if (values[j-1]*values[j+1]>=0 or abs(values[j-1]+values[j+1])>1.e-6) and (
        min(anchors[i].get("ocr_votes",0)for i in np.flatnonzero(good))<2):return
    step=.5*(values[j+1]-values[j-1])
    if not step or not np.allclose(np.diff(values[good]),np.diff(np.flatnonzero(good))*step,rtol=.02):return
    distances=np.diff(angles)
    if min(distances)<=0 or max(distances)>1.56*min(distances):return
    middle=.5*(values[j-1]+values[j+1])
    if abs(middle-values[j])<.03*abs(step):return
    # Position on either side of the observed, partly covered central tick.
    on_left=angles[j]>0
    k=j-1 if on_left else j
    part=float(-angles[k]/distances[k])
    out=middle+(part-int(on_left))*step
    return out,middle,k,part


def _consistent_angle(image,pivot,ticks,values,angles,g,debug):
    """Challenge an optical sub-count only on a demonstrably uniform scale."""
    sub=g.get("subdivisions")or{}
    if (not sub or sub.get('padded',True) or sub.get('method') or
        sub.get('support',0)<3 or not sub.get('n') or np.shape(sub.get('limits'))!=(2,)
        or g.get("angular_value") is None or sub.get("result") is None):return
    diff=np.diff(values)
    if not np.allclose(diff,diff[0],rtol=.018) or not diff[0]:return
    gaps=np.diff(angles)
    if min(gaps)<=0 or max(gaps)>1.22*min(gaps):return
    radius=np.linalg.norm(ticks-pivot,axis=1)
    if max(radius)>1.14*min(radius):return
    i=int(np.searchsorted(angles,0)-1)
    if i<0 or i>=len(diff)or not np.allclose(values[i:i+2],sub['limits']):return
    # Require agreement between local contact, the independently rectified
    # angle, and an approximately uniform sequence of printed numbers.
    physical=float(-angles[i]/gaps[i])
    angular=float((g['angular_value']-values[i])/diff[i])
    subcount=float((sub['result']-values[i])/diff[i])
    discrepancy=abs(subcount-angular)
    if not (0<=angular<=1 and abs(physical-angular)<.036 and
            .05<discrepancy<.35 and abs(physical-subcount)>.034):return
    chord=ticks[i+1]-ticks[i]
    ink=g['shaft_ink']
    actual=_marks(image,pivot,ticks,i,ink.get('dark',1)>=.35,debug)
    if debug is not None:debug.update(marks=actual,angle=angular,physical=physical,subcount=subcount)
    # A half-sized count or a spurious tick at the stop moves the reading.
    # Respect a directly observed consistent grid, especially on a nonlinear dial.
    if (actual and actual[0]['count']==sub['n'] and actual[0]['strength']>11 and discrepancy<.09
            and (actual[0]['hits']==sub['n']-1 or (abs(physical-angular)>.017 or
              abs(physical-subcount)<.054 or g.get('agreement',0)<4))):return
    if not actual and np.linalg.norm(chord)<29:return
    return i,angular,dict(reason="grid_angle_disagreement",angle_fraction=angular,
         sensor_fraction=physical,observed_marks=actual[:3],counted_fraction=subcount)


def reassemble(image,p,debug=None):
    g=p.get('graduation_evidence')or{}
    anchors=g.get('anchors')or[]
    ink=g.get('shaft_ink')or{}
    if (len(anchors)<4 or g.get("agreement",0)<2 or ink.get("connected",0)<.79 or
        g.get("shaft_support",0)<.75 or g.get('shaft_contrast',0)<16 or p.get('value')is None
        or p.get('terminal_range') or p.get('multiplier_evidence') or p.get('channels')
        or p.get('multiplier',1)!=1 or g.get('local_contact')
        or any(a.get('value')is None or np.shape(a.get('tick'))!=(2,) for a in anchors)
        or any(np.shape(p.get(key))!=(2,)for key in ('pivot_xy_normalized','tip_xy_normalized'))):return p
    wh=np.asarray(image.shape[1::-1])
    pivot,tip=np.asarray([p['pivot_xy_normalized'],p['tip_xy_normalized']],float)*wh
    ticks=np.asarray([a['tick']for a in anchors],float)*wh
    values=np.asarray([a['value']for a in anchors],float)
    ray=tip-pivot
    if (not np.isfinite(np.r_[pivot,tip,ticks.ravel(),values]).all()or
        np.linalg.norm(ray)<22 or not np.all((ticks>=0)&(ticks<wh))):return p
    lines=ticks-pivot
    angles=np.rad2deg(np.arctan2(ray[0]*lines[:,1]-ray[1]*lines[:,0],lines@ray))
    if angles[-1]<angles[0]:angles=-angles
    if not (angles[0]<0<angles[-1] and angles[-1]-angles[0]<153):return p
    collision=_letter_collision(p,anchors)
    changed=dict(p)
    if collision:
        if len(collision)!=1:return p
        j=collision[0]
        decision=_resolve_collision(values,angles,anchors,j)
        if decision is None:return p
        out,middle,i,part=decision
        proof=dict(reason="unit_in_numeric_anchors",discarded=anchors[j],inferred=float(middle),
                   from_labels=[float(values[j-1]),float(values[j+1])])
        values[j]=middle
        anchors=list(anchors)
        anchors[j]=dict(anchors[j],value=float(middle),label=None,numeral=None,ocr_votes=0,
                        source="flanking_tick_interpolation")
        changed['anchor_values']=values.tolist()
    else:
        decision=_consistent_angle(image,pivot,ticks,values,angles,g,debug)
        if not decision:
            from . import arc_projection
            decision=arc_projection.inspect(image,p,pivot,tip,ticks,values,angles,g,debug)
        if not decision:return p
        i,part,proof=decision
        out=values[i]+part*(values[i+1]-values[i])
    evidence=dict(g,local_contact=dict(proof,previous_value=p['value']),anchors=anchors,
                  near_values=values[i:i+2].tolist(),angular_value=float(out))
    if 'subdivisions'in evidence:evidence['local_contact']['previous_divisions']=evidence.pop('subdivisions')
    changed.update(value=float(out),printed_value=float(out),angular_fraction=part,graduation_evidence=evidence)
    return inspection_result(changed)
