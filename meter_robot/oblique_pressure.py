"""Independent shaft, arc and lettering observations for single pressure faces.

Only weak initial geometries, disputed directions and unlocalized unit words
are revisited. All geometry is in original frame coordinates except for the
local 320-pixel views used to solve each candidate.
"""
import math
import cv2
import numpy as np

from . import dial_landmarks as dl, face_units, field_review as fr, needle_end as ne
from .measurement_units import UNIT_QUANTITY, inspection_result, live_reading

MODEL='oblique_pressure.torchscript'


def eligible(p):
    if p.get("kind")!="pointer" or p.get("status") not in ("candidate","unreadable"):return False
    if p.get('multiplier') not in (None,1) or any(p.get(k) for k in (
        'station_id','configured_range','active_range','active_terminal','alarm','acceptance_passed',
        'ambiguous_target','ambiguous_scale','scale_selection_uncertain','requested_quantity','requested_quantities',
        'value_bounds','unit_conflict','confidence_calibrated','selected_channel','instruments','terminal_range')):return False
    if p.get('selected_channel') is not None:return False
    if p.get("channels"):return p.get("reason")=="multiple_dials" and len(p['channels'])==2
    unit=p.get('unit')or p.get('observed_unit')
    if unit and UNIT_QUANTITY.get(unit)!='pressure':return False
    if not live_reading(p):
        if p.get("reason")=="need at least three visible scale labels":
            # Perspective can merge the two far numerals. The weak category
            # proposal must not stop a fresh read of an isolated face.
            target=p.get("target_face")or{}
            if (len((p.get("localization")or{}).get("face_boxes",()))!=1 or
                target.get("visible_rpm") or target.get("visible_multiplier") or
                (p.get("classification")or{}).get("score",0)<.83):return False
        elif p.get("reason") not in ('unverified_shaft_or_scale','Pointer outside scale','Need one isolated dial'):return False
        test=(p.get("target_face")or{}).get('unit')
        if test and UNIT_QUANTITY.get(test)!='pressure':return False
        return (p.get('classification')or{}).get('score',0)>.69
    if not p.get('bbox'):return False
    if p.get('read_path')is None and p.get('anchors') and p.get('needle_geometry'):return True
    g=p.get("graduation_evidence")or{}
    if not unit and ((g.get("sweep_deg")or 0)>185 or p.get('read_path')=='local_angular_bracket'):return True
    if p.get("read_path") in ("optical_dial_review","local_angular_bracket","segmented_pressure_scale"):
        return len(p.get('anchor_values')or[])<=3
    return unit in ('inHg','mmHg','inH2O','mmH2O') and len(p.get('anchor_values')or[])>=4


def fitted_ellipse(views):
    """Fit the *printed arc*, not the bezel or the projected pointer hub."""
    if not views:return
    known=dl.geometry(views)
    if not known["hub"] or known["hub"][0][1]<.24:return
    hub=known["hub"][0][0]
    arc,_=dl.field(views)
    y,x=np.where(arc>.27)
    pts=np.column_stack([x,y]).astype('f')
    pts=pts[np.linalg.norm(pts-hub,axis=1)>39]
    if len(pts)<145:return
    try:center,(d1,d2),theta=cv2.fitEllipse(pts)
    except cv2.error:return
    if not 68<d1<=d2<334 or d1/d2<.41:return
    angle=math.radians(theta)
    u=np.array([math.cos(angle),math.sin(angle)])
    mat=np.stack([u,dl.ortho(u)])
    affine=mat.T@np.diag([d1*.5,d2*.5])@mat
    if not np.all(np.isfinite(affine))or not np.all(np.isfinite(center)):return
    inside=(pts-center)@np.linalg.inv(affine)
    residual=np.abs(np.linalg.norm(inside,axis=1)-1)
    if np.median(residual)>.094 or np.linalg.norm(hub-center)>.16*d1:return
    theta=np.arctan2(inside[:,1],inside[:,0])
    if len(np.unique(np.floor(theta*18/np.pi)))<19:return
    rot=0.
    if known['start']and known['end']:
        delta=known['end'][0][0]-known['start'][0][0]
        axis=np.linalg.solve(affine,delta)
        rot=np.arctan2(axis[1],axis[0])
    inv=views[0]['inv']
    return dict(center=dl.transform(inv,center),ellipse=inv[:,:2]@affine,angle=rot,ratio=d1/d2,fit=float(np.median(residual)))


def rectify(image,fit,net,device,numeral,expired,align=True):
    pairs=[]
    for zoom,deg,_,enhance in dl.TILES:
        if expired():return []
        angle=(fit['angle']if align else 0.)+math.radians(deg)
        c,s=math.cos(angle),math.sin(angle)
        mat=fit['ellipse']@np.array([[c,-s],[s,c]])/(113.*zoom)
        inv=np.column_stack([mat,fit['center']-mat@[160,160]])
        cut=cv2.warpAffine(image,inv,(320,320),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=1)
        if enhance:
            tile=cv2.cvtColor(cut,cv2.COLOR_BGR2Lab)
            tile[:,:,0]=cv2.createCLAHE(2.,(5,5)).apply(tile[:,:,0])
            cut=cv2.cvtColor(tile,cv2.COLOR_Lab2BGR)
        pairs.append((cut,inv))
    out=[dict(items=x,mask=m,patch=patch,inv=inv)for (x,m),(patch,inv) in zip(dl.locate(net,device,pairs),pairs)]
    if expired():return []
    dl.read_tokens(image,out,numeral)
    return out


def regular_chain(marks,reverse):
    """Only derive spacing from actual, ordered values. A missing origin has no assumed value."""
    ordered=sorted(marks,key=lambda w:w['at'],reverse=reverse)
    groups=[]
    for m in ordered:
        if m['score']<.55 or m['direct']<2 or m['votes']<1:continue
        if groups and abs(m['at']-groups[-1]['at'])<.035:
            if m['score']>groups[-1]['score']:groups[-1]=m
        else:groups.append(m)
    if len(groups)<4:return []
    steps=np.diff([m['value']for m in groups]);step=float(np.median(steps))
    if abs(step)<1.e-9:return []
    if not np.allclose(steps,step,rtol=1.e-4,atol=1.e-9):
        # A single token touching the needle can be misread. Do not discard an
        # unambiguous printed endpoint, even if the interval is nonlinear.
        m=groups[0]
        if not (m['score']<.82 and m['votes']<2 and np.allclose(steps[1:],step)):return []
        groups=groups[1:]
    if len(groups)<4:return []
    # A partly obscured penultimate label is usable only when it extends
    # four consecutive stronger marks, has multiple views, and is in order.
    next_number=groups[0]['value']-step
    gap=abs(groups[1]['at']-groups[0]['at'])
    for m in ordered:
        if ((m['at']-groups[0]['at'])*(1 if reverse else -1)>0 and abs(m["value"]-next_number)<abs(step)*.0001
            and m['views']>=2 and m['votes']>=1 and m['score']>=.29 and .48*gap<abs(m['at']-groups[0]['at'])<1.55*gap):
            groups.insert(0,m);break
    return groups


def projected_step(marks,ray):
    """Test constant angular pitch after fitting an affine image of a circle.

    The direction of the shaft is measured independently. On oblique views
    the projected spindle can sit above the plane of the numbered markings.
    Use the direction vector, not the displaced apparent point of contact.
    """
    n=len(marks)
    if n<5 or n>26:return
    points=np.stack([m['tick']for m in marks])
    t=np.linspace(2.3,5.96,170)
    phase=t[:,None]*np.linspace(0,1,n)
    design=np.stack([np.cos(phase),np.sin(phase),np.ones_like(phase)],2)
    coefs=np.linalg.pinv(design)@points
    errors=np.linalg.norm(design@coefs-points,axis=2)
    which=int(np.argmin(errors.mean(1)));mat=coefs[which]
    scale=np.linalg.svd(mat[:2],compute_uv=False)
    if scale.min()<27 or scale.max()>187 or scale.min()<.4*scale.max():return
    residual=float(errors[which].mean()/scale.mean())
    pitch=float(t[which]/(n-1))
    if residual>.037 or np.max(errors[which])>.095*scale.mean() or pitch*n>6.04:return
    raw=np.linalg.solve(mat[:2].T,ray)
    offset=math.atan2(raw[1],raw[0])
    units=offset/pitch
    if units< -1.17 or units>-.29:return
    return dict(offset=units,pitch=math.degrees(pitch),fit_error=residual,axis_ratio=float(scale.min()/scale.max()),
            center=mat[-1],sizes=scale)


def covered_edge(views,d,o):
    if not o or not 206<d.get("sweep",0)<341 or not o.get("marks"):return
    target=o['angle']
    if min(abs(target),abs(1-target))>.046 or d['shaft']<.475 or d.get("ring_score",0)<.51:return
    reverse=target>.5
    side="end"if reverse else"start"
    known=dl.geometry(views)
    if not known["hub"]or not known[side]or not known['cross']:return
    stop,s,hits=known[side][0]
    if hits<2 or s<.14 or np.linalg.norm(stop-known['cross'][0][0])>7.5:return
    if min(abs(target),abs(1-target))>.022 and (
          hits<3 or np.linalg.norm(stop-known['cross'][0][0])>3.5 or known['end' if not reverse else 'start']):return
    seq=regular_chain(o['marks'],reverse)
    if len(seq)<5 or abs(seq[0]['at']-target)<.036 or abs(seq[-1]['at']-target)<.65:return
    step=seq[1]['value']-seq[0]['value']
    if abs(step)<1.e-9 or not np.allclose(np.diff([w['value']for w in seq]),step,rtol=.0001):return
    if sum(w['votes']>=2 and w['direct']>=2 for w in seq)<len(seq)-1:return
    end=seq[0]['value']-step
    if end*step<0 and min(m['value']*step for m in seq)>=0:return
    if any(abs(m['at']-target)<.03 and m['score']>.72 and m["votes"]>=2 and m["direct"]>=2 for m in o["marks"]):return
    aff=cv2.invertAffineTransform(o["inv"])
    ray=aff[:,:2]@(o['tip']-o['origin'])
    fit=projected_step(seq,ray)
    if not fit or np.linalg.norm(fit['center']-known['hub'][0][0])>.22*fit['sizes'].min():return
    # Require either a complete interval at the terminal OR a shifted contact
    # on a foreshortened dial with a long sequence of printed graduations.
    frac=fit['offset']
    if frac>-.7 and not (len(seq)>=8 and fit['axis_ratio']<.83 and frac<-.39):return
    gap=abs(seq[0]['at']-target)
    width=float(np.median(np.abs(np.diff([m['at']for m in seq]))))
    if not .32<gap/width<1.43:return
    # Do not extend a sequence into a compressed/unprinted first sector.
    # The output is a bounded estimate of the projected direction, reported
    # separately from the list of real OCR anchors.
    delta=float(np.clip(frac,-1.,0.))
    v=float(seq[0]['value']+delta*step)
    details=dict(side=side,step=float(step),observed_marks=len(seq),pitch_deg=round(fit['pitch'],2),
        residual=round(fit['fit_error'],4),steps_from_nearest=round(frac,4),
        projected_value=v,nearest_printed=float(seq[0]['value']),estimated_boundary=float(end),
        axis_ratio=round(fit['axis_ratio'],4),measured_gap=round(float(gap),4))
    anchors=seq[::-1] if reverse else seq
    return dict(origin=o["origin"],tip=o["tip"],start_of_visible=o['start_of_visible'],value=v,
        method='parallel_shaft_under_affine_projection',quality=1.2*len(seq),anchors=anchors,projected=details,
        near=tuple(anchors[-2:] if reverse else anchors[:2]),alpha=None,span=abs(step)*len(seq),
        direct=sum(m["direct"]>=2 for m in anchors),dispersion=fit["fit_error"])



def option(image,views,b,reader,aligned=False):
    if not views or reader._over_budget():return
    d={};o={}
    raw=dl.solve(views,d,image,o)
    if reader._over_budget() or not o or d.get("sweep",0)<174 or d.get("contrast",0)<14 or d.get('length',0)<36:return
    q=covered_edge(views,d,o)
    if not q:q=raw
    if not q or q['direct']<3 or q['quality']<4 or q['dispersion']>.36 or len(q['anchors'])<4:return
    if d['shaft']<.47 or d['cross_support']<.22 or d['ring_score']<.48:return
    if not q.get('projected') and any(m["score"]<.40 or max(m['direct'],m['votes'])<2 for m in q["near"]):return
    if not q.get('projected') and q.get('centre_zero'):return
    q.update(box=b,inv=views[0]["inv"],diagnostics=d,tile_views=views,rotation=0.,corroboration=0,
             other_visible_shaft=False,aligned=aligned)
    fr.evidence.shaft_colors(image,q)
    if q['ink']['connected']<.59 or q["ink"]["reach"]<31 or reader._over_budget():return
    path=reader.root/'models'/'needle_end.torchscript'
    if not path.is_file():return
    votes=ne.votes(dl.load(path,'cpu'),image,q['origin'],q['tip'])
    if votes[:,0].mean()<.84 or np.sum(votes[:,0]>.69)<5:return
    q['facing']=float(votes[:,0].mean())
    # A contact gauge can have several coloured limit markers on the same hub.
    # Screen out their shorter coloured bodies when a second, achromatic shaft
    # reaches the ring. Never discard a red reading needle by colour alone.
    q['axis']=dl.direction(q["tip"]-q["origin"])
    q['rating']=q['facing']+q["ink"]['connected']*.52+q['ink']['dark']*.36+.075*min(q['quality'],10)+.19*d['shaft']
    return q


def compatible(a,b):
    length=max(a["ink"]["reach"],b["ink"]["reach"])
    return (np.linalg.norm(a["origin"]-b["origin"])<.24*length and
        np.linalg.norm(a["tip"]-b["tip"])<.17*length and abs(a['value']-b['value'])<.033*max(a['span'],b['span']))


def confirmed(q,opts):
    q['corroboration']=sum(o is not q and compatible(q,o)for o in opts)
    return q['corroboration']>=1


def attached_word(image,views,folder,expired):
    tags=list(face_units.proposals(views))
    out=[]
    for z,tag in zip(face_units.words(image,tags,folder,expired),tags):
        if not z or z.get('hits',0)<5 or z['score']<.54 or not z['unit']:continue
        if UNIT_QUANTITY.get(z['unit'])!='pressure':continue
        if tag["support"]<3 or tag['heat']<.2:continue
        bounds=face_units.bbox(image.shape[1::-1],tag)
        if min(bounds[2]-bounds[0],bounds[3]-bounds[1])<=0:continue
        out.append(dict(z,bbox=bounds,support=tag['support'],heat=round(tag['heat'],3)))
    return out


def select_word(words,prior):
    if not words:return
    top=max(words,key=lambda w:w["score"])
    if top['score']<.81 or top['hits']<6 or top['runner']>.17:return
    if any(w["unit"]!=top["unit"] and w['score']>.77 for w in words):return
    if prior.get('observed_unit') and prior["observed_unit"]!=top['unit']:return
    return top


def annotate(p,word):
    if not word or p.get('unit') or not live_reading(p):return p
    return fr.publish_unit(p,word["unit"],'independent_face_word',word['bbox'],
        {k:x for k,x in word.items()if k not in ('bbox','unit')})


def as_result(image,p,q,unit,reason):
    result=fr.pointer_output(image,p,q)
    if result is p:return p
    result["read_path"]="inclined_pressure_face"
    g=result['graduation_evidence']
    g["verification"]=dict(reason=reason,projection_corrected=q['aligned'],
          shaft_end_probability=round(q['facing'],4),previous_method=p.get("read_path")or p.get("reason"))
    if q.get("projected"):
        g['projected_boundary']=q['projected']
        # The marked pair is internal to the scale. Do not present it to
        # callers as bracketing the pointer or as a measured endpoint.
        g['nearest_printed_values']=g.pop('near_values')
        g['interpolation']="projected_terminal_estimate"
        result['angular_fraction']=None
    if p.get('reason'):result["original_refusal"]=p['reason']
    return annotate(result,unit)


def recover_channel(reader,image,p,net):
    """Collapse an unverified duplicate only in a single, independently resolved face."""
    regions=(p.get("localization")or{}).get("face_boxes")or[]
    good=[a for a in p['channels']if live_reading(a)and a.get("role")=="instrument"]
    lost=[a for a in p['channels']if a.get('reason')=='unverified_shaft_or_scale' and a.get('value')is None]
    if not(len(regions)==len(good)==len(lost)==1):return p
    ch,other=good[0],lost[0]
    if (UNIT_QUANTITY.get(ch.get("unit"))!="pressure" or other.get("unit")!=ch["unit"] or
        ch.get("unit")!=p.get("observed_unit") or ch.get("active_range") or other.get("active_range")
        or not ch.get("pivot_xy_normalized") or not ch.get('tip_xy_normalized') or not ch.get('anchor_xy_normalized')
        or other.get('pivot_xy_normalized')or other.get('tip_xy_normalized')or not other.get('bbox')or not ch.get('bbox')):return p
    box=regions[0]
    a=np.asarray(box);b=np.asarray(other["bbox"])
    if np.max(np.abs(a-np.array(ch["bbox"])))>.045 or np.min(a[2:]-a[:2])<.08:return p
    overlap=np.prod(np.maximum(0.,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    if overlap/np.prod(a[2:]-a[:2])<.37:return p
    if reader._over_budget():return p
    # A second coherent dial in the disputed region keeps the frame ambiguous.
    views=dl.predict(net,reader.device,image,b,expired=reader._over_budget)
    if not views or reader._over_budget():return p
    landmarks=dl.geometry(views)
    for point,s,_ in landmarks['hub']:
        x=dl.transform(views[0]['inv'],point)/image.shape[1::-1]
        if s>.25 and (np.any(x<a[:2]) or np.any(x>a[2:])):return p
    views=dl.measure_views(net,reader.device,image,box,reader.optical_dial.numeral,reader._over_budget)
    opt=option(image,views,box,reader)
    if not opt or reader._over_budget():return p
    unit=select_word(attached_word(image,views,reader.root/'models',reader._over_budget),p)
    if not unit or unit['unit']!=ch['unit']:return p
    wh=np.asarray(image.shape[1::-1])
    ubox=np.asarray(unit['bbox'])
    center=(ubox[:2]+ubox[2:])*.5
    if not np.all((center>b[:2])&(center<b[2:])):return p
    if (max(np.linalg.norm(opt[k]-np.asarray(ch[field])*wh)for k,field in (
        ('origin','pivot_xy_normalized'),('tip','tip_xy_normalized')))>.195*opt['ink']['reach']
        or abs(opt['value']-ch['value'])>.022*opt['span'] or reader._over_budget()):return p
    return inspection_result(dict(ch,kind="pointer",estimate_only=True,confidence_calibrated=False,
        alarm=None,acceptance_passed=False,experimental=True,classification=p.get('classification'),
        instrument_type="pressure_gauge",original_refusal=p['reason'],unit_bbox=unit['bbox'],
        duplicate_check=dict(same_unit_location=True,independent_estimate=opt['value'],rejected_box=other['bbox'],
            face_bbox=box,matched_direction=round(opt["facing"],4))))


def review(reader,image,p):
    if not eligible(p) or reader._over_budget():return p
    folder=reader.root/"models"
    path=folder/MODEL
    if not path.is_file()or reader.optical_dial is None:return p
    net=dl.load(path,reader.device)
    if p.get('channels'):return recover_channel(reader,image,p,net)
    boxes=fr.candidate_face_boxes(p)
    if not boxes:return p
    if p.get("reason")=="Pointer outside scale" and not (p.get("localization")or{}).get("face_boxes"):
        if len(boxes)==1 and np.max(np.subtract(boxes[0][2:],boxes[0][:2]))<.4:boxes.append([0.,0.,1.,1.])
    active=live_reading(p)
    unit=p.get('unit')
    if not active:
        faces=(p.get('localization')or{}).get('face_boxes')or[]
        if len(faces)>1 and not (p.get('target_face')or{}).get('unit'):
            from . import isolated_round_face
            return isolated_round_face.review(reader,image,p,net)
    words=[];opts=[];fits=[]
    for b in boxes:
        views=dl.measure_views(net,reader.device,image,b,reader.optical_dial.numeral,reader._over_budget)
        if reader._over_budget():return p
        fit=fitted_ellipse(views)
        if not fit:continue
        fits.append((b,fit))
        words+=attached_word(image,views,folder,reader._over_budget)
        q=option(image,views,b,reader)
        if q:opts.append(q)
    if not fits or reader._over_budget():return p
    picked=select_word(words,p)
    if active and not unit and picked and p.get("pivot_xy_normalized"):
        center=np.array(p['pivot_xy_normalized'])*image.shape[1::-1]
        if any(np.linalg.norm(np.linalg.solve(f["ellipse"],center-f["center"]))<.25 for _,f in fits):
            if (p.get('graduation_evidence')or{}).get("sweep_deg",0)>180:
                return annotate(p,picked)
    if active and unit and picked and picked['unit']!=unit:
        water=unit in ('inHg','mmHg','inH2O','mmH2O')and picked['unit']in('inHg','mmHg','inH2O','mmH2O')
        if not water or p.get('observed_unit'):return p
    if active and not unit and not picked and (p.get("graduation_evidence")or{}).get("sweep_deg",0)>180:return p
    for b,fit in fits[:2]:
        if reader._over_budget():return p
        views=rectify(image,fit,net,reader.device,reader.optical_dial.numeral,reader._over_budget)
        if not views or reader._over_budget():return p
        more=attached_word(image,views,folder,reader._over_budget)
        words.extend(more)
        q=option(image,views,b,reader,True)
        if q:opts.append(q)
    if reader._over_budget() or not opts:return p
    picked=select_word(words,p)
    if unit and picked and unit!=picked['unit']:
        if (unit in ('inHg','mmHg','inH2O','mmH2O')and picked['unit']in('inHg','mmHg','inH2O','mmH2O')
            and sum(w['unit']==picked["unit"]and w["score"]>.9 for w in words)>=2 and not p.get('observed_unit')):
            p=annotate({k:v for k,v in p.items()if k not in('unit','unit_source','unit_evidence','unit_checks','unit_bbox','quantity')},picked)
            unit=p.get('unit')
        else:return p
    if not unit and not picked and (active or len(opts)<2):return p
    if not active and not picked and not all(x['ink']['dark']>.55 and x['direct']>=3 for x in opts):return p
    # Only verified shaft ends may outvote the initial reading. Do not infer
    # the unit from another meter or from the sequence of scale labels.
    if active and unit and not picked:return p
    if not active and picked and (p.get('target_face')or{}).get('unit')not in (None,picked["unit"]):return p
    verified=[x for x in opts if confirmed(x,opts)]
    if not verified and not active and picked and len(opts)>1:
        from . import overprinted_mark
        restored=overprinted_mark.resolve(opts)
        if restored:return as_result(image,p,restored,picked,"projected_mark_under_shaft")
    if not verified and unit in ('inHg','mmHg','inH2O','mmH2O') and picked and len(opts)>1:
        # An isolated token overlapped by the physical pointer is less
        # reliable than five or more regularly spaced, visible imprints.
        endings=[t for t in opts if t.get("projected")and t['projected']['side']=="end" and
            t['projected']['residual']<.022 and t['projected']["observed_marks"]>=6 and
            t["facing"]>.95 and t['ink']['connected']>.90]
        if len(endings)==1:
            near=endings[0]
            if all(np.linalg.norm(near['tip']-x['tip'])<.045*near['ink']['reach'] and
                   np.linalg.norm(near['origin']-x['origin'])<.055*near['ink']['reach'] and
                   (x is near or (x["anchors"][-1]['score']<.82 and
                    abs(x["anchors"][-1]['value']-near['value'])<abs(near['projected']['step'])))
                   for x in opts):verified=[near]
    if verified:
        q=max(verified,key=lambda x:x['rating'])
        if any(not compatible(q,t) for t in verified):return p
        if q.get("projected"):
            consistent=[o for o in verified if o.get("projected")and
                 o['projected']['side']==q['projected']['side'] and
                 np.isclose(o['projected']['step'],q['projected']['step']) and
                 np.isclose(o['projected']['nearest_printed'],q['projected']['nearest_printed'])]
            if len(consistent)>=2:
                estimates=[float(o["value"])for o in consistent]
                q["value"]=float(np.median(estimates))
                q["projected"].update(view_estimates=estimates,projected_value=q['value'])
    else:
        if not picked:return p
        if active and p.get("read_path")not in ('local_angular_bracket','segmented_pressure_scale','measured_minor_graduations'):return p
        strong=[x for x in opts if x['ink']['dark']>.62 and x['ink']['connected']>.83 and x['facing']>.91
               and x['direct']>=4 and not x.get('projected')and min(m['direct']for m in x['near'])>=2]
        if len(strong)!=1:return p
        q=strong[0]
        if len(opts)>1:
            if any(x is not q and (x['ink']['dark']>=q['ink']['dark']-.14 or x["facing"]>q['facing']) for x in opts):return p
            q['other_visible_shaft']=True
    if not active:
        if q['diagnostics']['runner']>.82 and (q['facing']<.9 or q['ink']['dark']<.62):return p
        if (len(boxes)>1 or p.get("reason")=="need at least three visible scale labels")and not picked:return p
        return as_result(image,p,q,picked,"independent_shaft_and_scale")
    high=max(a['value']for a in q['anchors']);low=min(a['value']for a in q['anchors'])
    if p.get('pivot_xy_normalized'):
        wh=np.asarray(image.shape[1::-1])
        reach=q['ink']['reach']
        if np.linalg.norm(np.asarray(p["pivot_xy_normalized"])*wh-q["origin"])>.27*reach:return p
    if not unit and picked:p=annotate(p,picked)
    change=abs(q["value"]-p["value"])/max(1.e-8,q["span"])
    if change<.0015:return p
    if not verified and not (q['facing']>.97 and q['ink']['connected']>.92):return p
    if p.get("read_path")is None and p.get("anchors")and p.get("needle_geometry"):
        if q["direct"]>=4 and q['facing']>.94 and change>.04 and verified:
            return as_result(image,p,q,picked,"corrected_sparse_arc")
        return p
    if p.get("unit")in ("inHg","mmHg","inH2O","mmH2O"):
        if (q.get('projected')and q['projected']["side"]=='end' and q['projected']['step']>0
            and abs(p['value']-q['projected']['estimated_boundary'])>
                abs(q['value']-q['projected']['estimated_boundary'])
            and q['facing']>.94 and q['projected']['residual']<.033):
            return as_result(image,p,q,picked,"descending_vacuum_scale")
        return p
    if p.get("read_path")in ('local_angular_bracket','optical_dial_review'):
        anchors=p.get('anchor_values')or[]
        if len(anchors)!=2 or not verified or q['direct']<4 or q['facing']<.94:return p
        if not all(low-.015*q['span']<=m<=high+.015*q['span']or
                   (q.get('projected') and q['projected']['estimated_boundary']<=m<=high) for m in anchors):return p
        unsupported=not all(any(abs(t['value']-m)<1.e-5*max(1,q['span'])for t in q["anchors"])for m in anchors)
        covered=(q.get('projected') and q['projected']['observed_marks']>=7 and
             q['projected']['residual']<.031 and q['projected']['side']=='start' and
             min(anchors)>=q['projected']['estimated_boundary'] and max(anchors)<=q['projected']['nearest_printed']
             and min(q['ink']['dark'],q['ink']['connected'])>.80 and all(t.get("projected")for t in verified))
        if unsupported and not covered:return p
        trouble=covered or abs(anchors[1]-anchors[0])>.42*q['span'] or (
            q["quality"]>7 and len(q["anchors"])>=6 and change<.038 and min(q['ink']['dark'],q['ink']['connected'])>.74)
        if trouble:
            return as_result(image,p,q,picked,"physical_ring_instead_of_remote_pair")
    return p
