"""Intersect a new needle mask with calibrated, visually registered physical marks."""
import cv2
import numpy as np
from .electrical_bracket import intersect
from .electrical_needle import segments, regions
from .sector_ticks import graduated_arc


def observe(image,prior,needle,matcher,window=None):
    if matcher is None:return []
    h,w=image.shape[:2]
    boxes=[(0,0,w,h)]
    if prior.get('read_path')!='learned_graduation_crossing':
        boxes.extend(box for box in regions(image,prior,window) if (box[2]-box[0])*(box[3]-box[1])<.86*w*h)
    matches=matcher.match(image,prior,regions=boxes)
    out=[]
    for m in matches[:6]:
        if m['n']<12 or m['unit']<.42 or m['ink']<.55 or m['quality']<max(.40,.42*matches[0]['quality']):continue
        i=m['i'];unit=str(matcher.data['units'][i]);mat=np.asarray(m['H'])
        if prior.get('unit') not in (None,unit):continue
        marks=matcher.data['detailed'][i]
        marks=marks[np.isfinite(marks[:,0])]
        if len(marks)<3:continue
        tile=cv2.warpPerspective(image,mat,(400,400),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        # Search both the calibrated face and a tighter box containing the engraved arc and visible shaft.
        marks_xy=marks[:,1:]
        span=np.linalg.norm(marks_xy[-1]-marks_xy[0])
        lo=np.maximum(0,np.floor(marks_xy.min(0)-[.17*span,.16*span])).astype(int)
        hi=np.minimum(400,np.ceil(marks_xy.max(0)+[.17*span,.54*span])).astype(int)
        curve=graduated_arc(marks_xy,12)
        vals=np.interp(np.arange(len(curve))/12,np.arange(len(marks)),marks[:,0])
        for index,(low,high) in enumerate(((lo,hi),(np.array([0,0]),np.array([400,400])))):
            if min(high-low)<42:continue
            roi=tile[low[1]:high[1],low[0]:high[0]];_,mask=needle.probabilities(roi)
            cs=segments(mask)
            if not cs:continue
            quality,points=cs[0]
            if quality<.64:continue
            q=low+points*(high-low)
            for line in (q,q[::-1]):
                if line[1,1]>line[0,1]+.07*span and unit=='mA':continue
                for j,(a,b) in enumerate(zip(curve,curve[1:])):
                    pos=intersect(line,a,b)
                    if pos is None or not 0<=pos[0]<=1 or not .65<pos[1]<1.9:continue
                    if np.linalg.norm(line[1]-(a+pos[0]*(b-a)))>.21*span:continue
                    value=float(vals[j]+pos[0]*(vals[j+1]-vals[j]))
                    project=lambda p:(cv2.perspectiveTransform(np.asarray(p,dtype='f')[None],mat)[0]/[w,h]).tolist()
                    corners=np.asarray(project([[0,0],[400,0],[400,400],[0,400]]))
                    face_box=np.clip(np.r_[corners.min(0),corners.max(0)],0,1).tolist()
                    k=min(j//12,len(marks)-2)
                    from .local_scale_interpolation import scale_evidence
                    pivot=np.asarray(matcher.data['pivot'][i])
                    center=project([pivot])[0] if np.isfinite(pivot).all() else None
                    evidence=scale_evidence(np.column_stack((marks[:,0],project(marks_xy))),image.shape,unit,
                        'registered_detailed_physical_graduations',center=center,center_reliable=center is not None,
                        image_to_scale=np.linalg.inv(mat)@np.diag([w,h,1.]))
                    out.append(dict(value=value,unit=unit,anchors=marks[k:k+2,0].tolist(),span=marks[[0,-1],0].tolist(),template_marks=marks[:,0].tolist(),
                        mark_xy=project(marks_xy[k:k+2]),axis=project(line),shaft_score=float(quality),
                        scale_evidence=evidence,
                        bbox=face_box,
                        template=int(i),view=index,inliers=m['n'],ink=m['ink'],unit_match=m['unit'],rank=m['quality']*quality))
                    break
    return out


def choose(prior,options):
    # Keep selected-H ownership off bbox: legacy readers use bbox to request
    # additional crops. Final geometry review publishes the auxiliary box.
    if not options:return prior
    old=prior.get('value')
    groups=[]
    if prior.get('read_path')=='learned_graduation_crossing':
        c=max(options,key=lambda r:r['rank'])
        span=np.ptp(c['span'])
        stable=[q for q in options if q['template']==c['template'] and abs(q['value']-c['value'])<.015*span]
        if c['inliers']>=28 and c['ink']>=.7 and c['unit_match']>=.54 and c['shaft_score']>=.78 and (len(stable)>=2 or c['inliers']>=75):
            v=float(np.mean([q['value'] for q in stable]))
            alternatives=[q for q in options if q['template']!=c['template'] and q['span']==c['span'] and
                          q['inliers']>=28 and q['ink']>=.68 and q['shaft_score']>=.75]
            if any(abs(q['value']-old)<.008*span and abs(q['value']-v)>.019*span for q in alternatives):
                return prior
            if abs(v-old)<=.065*span:
                return dict(prior,value=(v+old)/2,pivot_xy_normalized=c['axis'][0],tip_xy_normalized=c['axis'][1],
                    anchor_xy_normalized=c['mark_xy'],anchor_values=c['anchors'],read_path='segmented_registered_graduations',
                    shaft_score=c['shaft_score'],supporting_registration_inliers=c['inliers'],
                    scale_evidence=c.get('scale_evidence'),
                    registered_face_bbox=c.get('bbox'),
                    optical_estimates=[float(old),v])
        return prior
    known=prior.get('scale_values') or prior.get('anchor_values') or []
    adjusted=[]
    for o in options:
        vals=o.get('template_marks') or []
        if vals and len(known)>=3 and prior.get('read_path') in ('electrical_multiview_scale','numbered_tick_grid','electrical_scale_sequence'):
            ratios=[k for k in (.01,.1,1.,10.,100.) if len(set(known)&set(np.round(np.array(vals)*k,5)))>=3 and
                    abs(o['span'][-1]*k-max(known))<1e-6]
            if len(ratios)==1 and ratios[0]!=1:
                k=ratios[0];o=dict(o,value=o['value']*k,anchors=[n*k for n in o['anchors']],span=[n*k for n in o['span']],original_scale_factor=k)
                if o.get('scale_evidence'):
                    o['scale_evidence']=dict(o['scale_evidence'],multiplier=o['scale_evidence'].get('multiplier',1.)*k)
        adjusted.append(o)
    options=adjusted
    for opt in options:
        span=np.ptp(opt['span'])
        agree=[o for o in options if o['span']==opt['span'] and o['unit']==opt['unit'] and abs(o['value']-opt['value'])<.014*span]
        repeated=(len({a['view'] for a in agree})==2 and opt['inliers']>=18 and opt['shaft_score']>=.78 and
                  (opt.get('original_scale_factor') is not None or opt['inliers']>=48 and opt['ink']>=.72))
        if not repeated and len({a['template'] for a in agree})<2 or max(a['inliers'] for a in agree)<18:continue
        weight=sum(max(z['rank'] for z in agree if z['template']==k) for k in {z['template'] for z in agree})
        groups.append((weight,agree))
    if not groups:return prior
    weight,group=max(groups,key=lambda p:p[0]);c=max(group,key=lambda a:a['rank']);span=np.ptp(c['span'])
    value=float(np.median([a['value'] for a in group]))
    if any(w>.80*weight and (g[0]['span']!=c['span'] or abs(g[0]['value']-value)>.04*span) for w,g in groups):return prior
    if old is not None:
        if prior.get('unit') and abs(value-old)<.014*span:return prior
    from .auto_reader import INSTRUMENTS
    from .measurement_units import UNIT_QUANTITY
    quantity=UNIT_QUANTITY[c['unit']]
    return dict(kind='pointer',status='candidate',value=value,unit=c['unit'],read_path='segmented_registered_graduations',
        quantity=quantity,instrument_type=INSTRUMENTS[quantity],classification=prior.get('classification'),
        anchor_values=c['anchors'],observed_scale_interval=c['span'],anchor_xy_normalized=c['mark_xy'],
        scale_evidence=c.get('scale_evidence'),
        registered_face_bbox=c.get('bbox'),
        pivot_xy_normalized=c['axis'][0],tip_xy_normalized=c['axis'][1],pivot_kind='visible_needle_base',
        agreeing_prints=len({a['template'] for a in group}),shaft_score=c['shaft_score'],reading_basis='with_unit',
        instrument_type_source='matched_scale_print',experimental=True,acceptance_passed=False,estimate_only=True,confidence=None,alarm=None)
