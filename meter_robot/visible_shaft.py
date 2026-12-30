"""Recover a reading from a physical shaft and the graduation marks on a single face."""
import re
from itertools import combinations

import cv2
import numpy as np

from .circular_reading import legends, tracks, visible_ray
from .dial_labels import SCALE_NUMBER


def eligible(prior):
    loc = prior.get('localization') or {}
    reasons={'Pointer outside scale', 'interrupted_shaft_without_verified_scale',
             'need at least three visible scale labels', 'Uncertain dial keypoints'}
    if len(loc.get('face_boxes',[]))==1 and not loc.get('pose_boxes'):
        reasons.add('Need one isolated dial')
    if (prior.get('requested_quantity') or prior.get('requested_quantities')) and not prior.get('read_path'):
        reasons.add('requested_quantity_not_visible')
    unresolved=prior.get('value') is None and prior.get('reason') in reasons
    coarse=(prior.get('value') is not None and prior.get('read_path')=='local_angular_bracket'
            and len(prior.get('anchor_values') or [])==2 and prior.get('multiplier',1)==1
            and (prior.get('visible_tick_pair') or {}).get('agreeing_views',0)<2)
    return (prior.get('kind') == 'pointer' and (unresolved or coarse)
            and len(loc.get('face_boxes', [])) <= 1 and len(loc.get('pose_boxes', [])) <= 1
            and prior.get('selected_channel') is None and prior.get('active_range') is None
            and prior.get('active_terminal') is None
            and not any(prior.get(k) for k in ('channels','ambiguous_scale','display_state')))


def printed_decimal(gray, polygon, text):
    """Read a baseline dot *between* two full-height interior glyphs, ignoring cropped rim strokes."""
    if not text.isdigit() or not 2 <= len(text) <= 4:
        return None
    p = np.asarray(polygon)
    x,y = np.maximum(0, np.floor(p.min(0)).astype(int)-1)
    r,b = np.minimum(gray.shape[::-1], np.ceil(p.max(0)).astype(int)+2)
    tile = gray[y:b,x:r]
    if min(tile.shape) < 9:
        return None
    ink = cv2.threshold(tile,0,255,cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    h,w = tile.shape
    parts = [(cx,cy,cw,ch,a) for cx,cy,cw,ch,a in cv2.connectedComponentsWithStats(ink)[2][1:]
             if cx>0 and cy>0 and cx+cw<w and cy+ch<h]
    digits = sorted(q for q in parts if q[3]>.40*h and q[4]>.055*q[3]**2)
    if len(digits)!=len(text) or np.ptp([cy+ch for _,cy,_,ch,_ in digits])>.15*h:
        return None
    height = float(np.median([q[3] for q in digits]))
    baseline = float(np.median([q[1]+q[3] for q in digits]))
    observed = set()
    for i,(left,right) in enumerate(zip(digits,digits[1:]),1):
        for cx,cy,cw,ch,area in parts:
            if (left[0]+left[2]-.05*height<=cx and cx+cw<=right[0]+.05*height
                    and .055*height<=min(cw,ch)<=max(cw,ch)<=.26*height
                    and .5<=cw/ch<=2 and area>=.42*cw*ch
                    and abs(cy+ch-baseline)<.14*height):
                observed.add(i)
    if len(observed)==1:
        i=observed.pop()
        return float(text[:i]+'.'+text[i:])
    return None


def continuous_contrast(gray, hub, tip):
    """Fraction of the shaft with darker (or lighter) ink than both flanks, using one polarity."""
    axis=tip-hub
    length=np.linalg.norm(axis)
    if length<40:return None
    normal=np.array([-axis[1],axis[0]])/length
    points=hub+np.linspace(.12,.93,65)[:,None]*axis
    grid=points[:,None,:]+np.linspace(-.079,.079,61)[None,:,None]*length*normal
    strip=cv2.remap(gray,grid[:,:,0].astype('f'),grid[:,:,1].astype('f'),cv2.INTER_LINEAR).astype('f')
    left=np.median(strip[:,:13],1);right=np.median(strip[:,-13:],1)
    middle=strip[:,25:36]
    dark=np.minimum(left,right)-middle.min(1)
    light=middle.max(1)-np.maximum(left,right)
    support=max((dark>12,light>12),key=np.count_nonzero)
    coverage=float(support.mean())
    transitions=np.flatnonzero(np.diff(np.r_[False,~support,False].astype(int))).reshape(-1,2)
    gap=max((b-a for a,b in transitions),default=0)/len(support)
    if coverage>=.72 and gap<=.18:
        return coverage
    return None


def round_read(photo, ocr, prior, prior_axis=None):
    """Require a concentric rim and hub, a long continuous ray, and a calibrated ring of print."""
    h,w=photo.shape[:2]
    side=min(h,w)
    if side<130 or max(h,w)>1.65*side:
        return None
    gray=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY)
    rims=cv2.HoughCircles(cv2.GaussianBlur(gray,(7,7),1.7),cv2.HOUGH_GRADIENT,1.4,
                          .16*side,param1=100,param2=65,minRadius=round(.31*side),maxRadius=round(.5*side))
    if rims is None:
        return None
    hubs=cv2.HoughCircles(cv2.GaussianBlur(gray,(5,5),1.1),cv2.HOUGH_GRADIENT,1.15,
                          max(6,.016*side),param1=61,param2=23,minRadius=max(4,round(.009*side)),
                          maxRadius=round(.048*side))
    if hubs is None:
        return None
    axes=[]
    outside_rim=[]
    for x,y,radius in rims[0,:4]:
        if np.linalg.norm([x-w/2,y-h/2])>.18*side:
            continue
        near=hubs[0][np.linalg.norm(hubs[0,:,:2]-[x,y],axis=1)<.072*radius]
        for hx,hy,hr in near[:3]:
            if not .032*radius<hr<.122*radius:
                continue
            hub=np.array([hx,hy])
            if prior_axis is not None and prior.get('unit') and np.linalg.norm(prior_axis[0]-hub)<.14*radius:
                tip_ratio=float(np.linalg.norm(prior_axis[1]-hub)/radius)
                if tip_ratio>1.25:
                    outside_rim.append((hub,float(radius),tip_ratio))
            rays=[visible_ray(photo,hub,f*radius) for f in (.67,.76,.86)]
            observed=[ray for ray in rays if ray and ray[1]>=22 and ray[2]>=1.35]
            if len(observed)>=2 and all(abs(np.angle(np.exp(1j*(ray[0]-observed[0][0]))))<.05 for ray in observed):
                theta,strength,_=max(observed,key=lambda v:v[1])
                axes.append((hub,float(radius),theta,strength))
    if not axes and not outside_rim:
        return None
    view=cv2.createCLAHE(2.4,(8,8)).apply(gray)
    opts=dict(detail=1,paragraph=False,text_threshold=.36,low_text=.18,width_ths=.12,mag_ratio=1.25)
    raw=[*ocr.readtext(view,**opts),*ocr.readtext(photo,**opts)]
    unit,mult,_=legends(raw)
    if (mult!=1 or not unit or prior.get('observed_unit') not in (None,unit)):
        return None
    labels=[]
    restored=[]
    for p,text,confidence in sorted(raw,key=lambda t:-t[2]):
        text=text.strip(" '|").replace(',','.')
        if confidence<.52 or len(text)>5 or not SCALE_NUMBER.fullmatch(text):
            continue
        decimal=printed_decimal(gray,p,text)
        if decimal is None and re.match(r'^0\d',text):
            continue
        point=np.mean(p,axis=0)
        if decimal is not None:
            restored.append((float(text),decimal,point))
        if not any(np.linalg.norm(q-point)<7 for _,q in labels):
            labels.append((decimal if decimal is not None else float(text),point))
    if len(labels)<3:
        return None
    hits=[]
    for hub,radius,theta,strength in axes:
        ring=[(v,q) for v,q in labels if .46*radius<np.linalg.norm(q-hub)<.84*radius]
        for n,span,angles,vs,printed_r in tracks(ring,hub) if len(ring)>=3 else ():
            if span<2.1:
                continue
            sign=np.sign(angles[-1]-angles[0]); arc=sign*(angles-angles[0])
            offset=sign*(theta-angles[0])%(2*np.pi)
            if not arc[0]<=offset<=arc[-1]:
                continue
            i=int(np.clip(np.searchsorted(arc,offset)-1,0,n-2))
            u=np.array([np.cos(theta),np.sin(theta)])
            polar=round_ticks(gray,hub,radius,angles[i],angles[i+1],sign,theta,vs[i:i+2])
            if polar is None:
                continue
            value,xy,bounds=polar
            tip=hub+np.mean(np.linalg.norm(xy-hub,axis=1))*u
            coverage=continuous_contrast(gray,hub,tip)
            if coverage is None:continue
            hits.append(dict(value=float(value),unit=unit,axis=[hub,tip],shaft_contrast=float(strength),
                             shaft_coverage=coverage,
                             bounds=bounds,xy=xy,printed=vs.tolist(),scale_range=[float(vs[0]),float(vs[-1])],
                             method='round_hub_and_continuous_needle',pivot_kind='visible_pivot'))
    if hits:
        if any(abs(c['value']-hits[0]['value'])>.025*np.ptp(hits[0]['scale_range']) for c in hits[1:]):
            return None
        return hits[0]
    # An outside tip alone is inconclusive. Revoke a coarse reading only if a
    # second contradiction is visible: the OCR anchors lost a physical decimal
    # on the same long, calibrated ring. A faded needle alone cannot cause a veto.
    if prior.get('unit')==unit and restored:
        for hub,radius,ratio in outside_rim:
            ring=[(v,q) for v,q in labels if .46*radius<np.linalg.norm(q-hub)<.84*radius]
            for n,span,angles,vs,_ in tracks(ring,hub) if len(ring)>=4 else ():
                if n<4 or span<3.5:continue
                for raw_value,decimal,point in restored:
                    if (raw_value in prior['anchor_values'] and decimal in vs
                            and not vs[0]-.2*np.ptp(vs)<=raw_value<=vs[-1]+.2*np.ptp(vs)
                            and any(v==decimal and np.linalg.norm(q-point)<7 for v,q in ring)):
                        return dict(value=None,unit=unit,method='needle_tip_outside_rim_and_misread_decimal',
                                    printed=vs.tolist(),ratio=ratio,misread=raw_value,decimal=decimal)
    return None


def round_ticks(gray,hub,radius,start,end,sign,direction,values):
    """Resolve numbered marks to measured radial strokes and count visible divisions between them."""
    angles=start+sign*np.linspace(-.14,abs(end-start)+.14,round((abs(end-start)+.28)/.0035)+1)
    step=abs(angles[1]-angles[0])
    u=np.stack([np.cos(angles),np.sin(angles)],1)
    samples=hub+radius*np.linspace(.60,1.04,64)[:,None,None]*u
    strip=cv2.remap(gray,samples[:,:,0].astype('f'),samples[:,:,1].astype('f'),cv2.INTER_LINEAR).astype('f')
    # Circumferential contrast suppresses both circular border lines and background illumination.
    signal=cv2.GaussianBlur(strip,(0,0),4,1)-strip
    profiles=[np.median(signal[i:i+9],axis=0) for i in range(0,55,5)]
    expected=np.rint([.14/step,(abs(end-start)+.14)/step]).astype(int)
    window=round(.070/step)
    k=(sign*(direction-start)%(2*np.pi)+.14)/step
    results=[]
    for band,profile in enumerate(profiles):
        a,b=[int(k-window+np.argmax(profile[k-window:k+window+1])) for k in expected]
        if min(profile[a],profile[b])<7 or not a<=k<=b:
            continue
        options=[]
        for count in range(3,min(48,(b-a)//7)+1):
            pitch=(b-a)/count
            window_px=max(1,round(.19*pitch))
            if a-window_px<0 or b+window_px>=len(profile):continue
            nominal=np.linspace(a,b,count+1)
            centers=np.rint(nominal).astype(int)
            shifts=np.arange(-window_px,window_px+1)
            grid=centers+shifts[np.argmax(profile[centers[:,None]+shifts],axis=1)]
            j=int(np.clip(np.searchsorted(grid,k)-1,0,count-1))
            middle=(grid[1:]+grid[:-1])//2
            background=np.median(profile[middle])
            peak=profile[grid]-background
            if np.mean(peak>7)<.78 or min(peak[j:j+2])<6:continue
            # A divisor skips every second strong line. A multiple has weak
            # predicted strokes. Score the whole train rather than just its ends.
            unclaimed=np.ones(b-a+1,bool)
            for pt in grid:
                unclaimed[max(0,pt-a-window_px):min(b-a+1,pt-a+window_px+1)]=False
            missing=np.maximum(profile[a:b+1][unclaimed]-background,0)
            if not missing.size:continue
            score=(np.mean(np.clip(peak,0,35))-.78*np.percentile(missing,95)
                   -14*np.mean(abs(grid-nominal))/pitch)
            if score>5:
                levels=np.linspace(*values,count+1)
                options.append((score,count,float(np.interp(k,grid,levels)),grid[j:j+2],levels[j:j+2],band))
        if options:
            options.sort(key=lambda opt:-opt[0])
            if len(options)==1 or options[0][0]>options[1][0]+1:
                results.append(options[0])
    pairs=[(a,b) for a,b in combinations(results,2) if a[1]==b[1] and abs(a[2]-b[2])<.035*abs(values[1]-values[0])]
    if not pairs:return None
    agreed=max(pairs,key=lambda p:min(p[0][0],p[1][0]))[0]
    # Select the radius of the measured stroke rather than the housing edge.
    ix=agreed[3]
    radial=float(np.linspace(.60,1.04,64)[5*agreed[5]+4])
    return agreed[2],hub+radial*radius*u[ix],agreed[4].tolist()


def recover(image,prior,ocr):
    if not eligible(prior) or not callable(getattr(ocr,'readtext',None)) or not callable(getattr(ocr,'recognize',None)):
        return prior
    from .inset_needle import inset_read
    layout=prior.get('localization') or {}
    limits=(prior.get('target_face') or {}).get('bbox') or next(iter(layout.get('face_boxes',[])),None) or prior.get('bbox') or [0,0,1,1]
    limits=np.asarray(limits,dtype=float)
    if limits.shape!=(4,) or not np.isfinite(limits).all():return prior
    size=np.asarray(image.shape[1::-1]); box=np.rint(np.clip(limits,0,1)*np.tile(size,2)).astype(int)
    x,y,r,b=box
    if min(r-x,b-y)<96:return prior
    photo=image[y:b,x:r]
    if max(photo.shape[:2])>768:
        scale=768/max(photo.shape[:2])
        photo=cv2.resize(photo,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    candidate=inset_read(photo,ocr,prior)
    if candidate is None:
        old_axis=None
        if (prior.get('value') is not None and prior.get('pivot_xy_normalized') is not None
                and prior.get('tip_xy_normalized') is not None):
            ab=np.asarray([prior.get('pivot_xy_normalized'),prior.get('tip_xy_normalized')],dtype=float)
            if ab.shape==(2,2) and np.isfinite(ab).all():
                old_axis=(ab*size-box[:2])*photo.shape[1::-1]/(box[2:]-box[:2])
        candidate=round_read(photo,ocr,prior,old_axis)
    if candidate is None:return prior
    if candidate['value'] is None:
        return dict(kind='pointer',status='unreadable',value=None,unit=None,observed_unit=candidate['unit'],
                    reason=candidate['method'],bbox=limits.tolist(),acceptance_passed=False,alarm=None,
                    visible_shaft_evidence=dict(previous_value=prior['value'],previous_read_path=prior['read_path'],
                                                tip_to_rim_ratio=candidate['ratio'],misread_label=candidate['misread'],
                                                confirmed_decimal=candidate['decimal'],printed_values=candidate['printed']))
    if prior.get('value') is not None:
        if prior.get('unit') and candidate['unit']!=prior['unit']:return prior
        if (abs(candidate['value']-prior['value'])<=.0075*np.ptp(candidate['scale_range'])
                and candidate['unit']==prior.get('unit')):return prior
    return publish_shaft(prior,candidate,photo,limits,box,size,layout)


def publish_shaft(prior,candidate,photo,limits,box,size,layout):
    def normalized(points):
        return ((np.asarray(points)/photo.shape[1::-1]*(box[2:]-box[:2])+box[:2])/size).tolist()
    axis=normalized(candidate['axis']); ticks=normalized(candidate['xy'])
    if not np.all((np.asarray(axis+ticks)>=0)&(np.asarray(axis+ticks)<=1)):return prior
    # The previous fallback can have registered unrelated print outside this
    # scale. Publish only geometry supporting the newly measured value.
    result={k:prior[k] for k in ('kind','classification','instrument_type','instrument_type_source',
                                 'target_face','experimental') if k in prior}
    unit=candidate['unit']; method=candidate['method']
    evidence=dict(method=method,
                  printed_values=candidate['printed'],neighbouring_ticks=candidate['bounds'],
                  neighbouring_xy=ticks,shaft_contrast=round(candidate['shaft_contrast'],2),
                  shaft_axis=axis,unit_status='visible_on_scale' if unit else 'unconfirmed')
    if prior.get('reason'):
        evidence['original_refusal']=prior['reason']
    if prior.get('value') is not None:
        evidence.update(previous_value=prior['value'],previous_read_path=prior['read_path'])
    if 'shaft_coverage' in candidate:
        evidence['shaft_coverage']=round(candidate['shaft_coverage'],3)
    if 'visible_segment' in candidate:
        evidence['visible_segment']=normalized(candidate['visible_segment'])
    if unit:
        result['instrument_type_source']='printed_legend'
    elif prior.get('instrument_type_source')=='dial_appearance' and prior.get('instrument_type'):
        result['observed_instrument']=prior['instrument_type']
        if 'instrument_type_score' in prior:
            result['instrument_type_score']=prior['instrument_type_score']
    result.update(status='candidate',value=candidate['value'],unit=unit,observed_unit=unit,
                  confidence=None,confidence_calibrated=False,estimate_only=True,alarm=None,
                  acceptance_passed=False,read_path=method,bbox=limits.tolist(),
                  pivot_xy_normalized=axis[0],tip_xy_normalized=axis[1],pivot_kind=candidate['pivot_kind'],
                  anchor_values=candidate['bounds'],anchor_xy_normalized=ticks,
                  scale_values=candidate['printed'],visible_shaft_evidence=evidence,
                  localization={k:v for k,v in layout.items() if k in ('face_boxes','pose_boxes')})
    return result

def painted_border(image,a,b):
    """Check for the persistent paper/coloured-case boundary on opposite flanks."""
    v=b-a
    length=np.linalg.norm(v)
    if length<30:return False
    normal=np.array([-v[1],v[0]])/length
    distance=np.clip(.125*length,9.,18.)
    grid=(a+np.linspace(.09,.93,35)[:,None,None]*v+
          np.array([-1.,-.84,.84,1.])[None,:,None]*distance*normal)
    if np.any(grid<0)or np.any(grid>np.asarray(image.shape[1::-1])-1):return False
    patch=cv2.remap(image,grid.astype('f'),None,cv2.INTER_LINEAR)
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV).astype('f')
    sat,val=[hsv[:,:,i].reshape(len(grid),2,2).mean(2)for i in (1,2)]
    paper=(sat<52)&(val>125)
    coloured=(sat>72)&(val>55)
    return bool(np.max(((sat[:,::-1]-sat>52)&paper&coloured[:,::-1]).mean(0))>.66)


def validate_stop(reader,image,p):
    """Disambiguate a dark window edge from a weak line on the light paper."""
    body=p.get("needle_body_evidence")or{}
    if (p.get("read_path")!="registered_moving_shaft" or p.get('status')!="candidate" or
        p.get("value")is None or p.get("unit") or p.get("independent_edge_agreement")
        or np.shape(p.get('observed_scale_interval'))!=(2,) or body.get('confidence',0)<.53
        or body.get('coverage',0)<.92 or p.get("multiplier")not in (None,1)
        or p.get("selected_channel")is not None or getattr(reader,"target_quantity",None) is not None
        or any(p.get(k)for k in ("unit_conflict","active_range","active_terminal","channels",
             "instruments","observed_unit","alarm","target_face","station_id","acceptance_passed",
             "ambiguous_scale","scale_selection_uncertain","configured_range","requested_quantity"))):return p
    l,h=p['observed_scale_interval']
    if not h>l or min(p["value"]-l,h-p["value"])>.045*(h-l):return p
    keys=[obj.get(f)for obj,fs in ((p,("pivot_xy_normalized","tip_xy_normalized")),
          (body,("origin_xy_normalized","tip_xy_normalized")))for f in fs]
    if any(np.shape(v)!=(2,)for v in keys)or not np.isfinite(keys).all():return p
    wh=np.asarray(image.shape[1::-1])
    old,end,base,other=np.array(keys)*wh
    axis=other-base
    length=np.linalg.norm(axis)
    if (length<36 or np.linalg.norm(end-other)<1.15*length or reader._over_budget() or
          abs((end-old)@axis)>.78*length*np.linalg.norm(end-old)):return p
    if not painted_border(image,old,end):return p
    other_edge=painted_border(image,base,other)
    from . import inset_needle as ins
    z=min(1.,768/max(wh))
    photo=image if z==1. else cv2.resize(image,None,fx=z,fy=z,interpolation=cv2.INTER_AREA)
    hit=ins.inset_read(photo,reader.pointer.ocr,p)
    if (not hit or reader._over_budget() or len(hit["printed"])<4 or
         not l<=hit["value"]<=h or hit["shaft_contrast"]<6
         or not min(hit["bounds"])<=hit["value"]<=max(hit["bounds"])):return p
    a,b=np.asarray(hit["axis"])/photo.shape[1::-1]*wh
    direction=b-a
    if (np.linalg.norm(direction)<14 or abs(direction@axis)<.96*np.linalg.norm(direction)*length
            or np.linalg.norm(b-other)>.72*length):return p
    if other_edge:
        # The pose detector has used the opposite edge of the same cutout.
        # Its direction constrains the fan but cannot locate the actual needle.
        if (np.linalg.norm(a-base)>.25*length or len(hit['printed'])<5 or
            hit['shaft_contrast']<1.78*hit['alternative_contrast'] or
            min(hit['printed'])<l or max(hit['printed'])>h or
            np.ptp(hit['printed'])<.65*(h-l) or painted_border(image,a,b)):return p
    elif abs((b-base)@np.array([-axis[1],axis[0]]))>.083*length*length:return p
    from .measurement_units import inspection_result
    result=publish_shaft(p,hit,photo,np.array([0.,0.,1.,1.]),np.r_[0.,0.,wh],wh,{})
    if result is p:return p
    result["visible_shaft_evidence"].update(direction_check=(
        "two_window_edges_and_paper_ridge" if other_edge else "body_and_paper_ridge"))
    return inspection_result(result)
