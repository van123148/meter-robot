"""Re-read a matched electrical face's printed graduations before transferring its calibration."""
import re
import cv2
import numpy as np
from .dial_labels import printed_unit


def tokens(ocr,photo):
    rows=ocr.readtext(photo,detail=1,paragraph=False,width_ths=.1,text_threshold=.44,low_text=.23,mag_ratio=1.4)
    return [(np.mean(box,axis=0)/2,word.strip(),float(conf)) for box,word,conf in rows]


def numerals(words):
    return [(xy,float(word.replace(",",".")),conf) for xy,word,conf in words if conf>=.58 and
            re.fullmatch(r"[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)",word)]


def verified_scale(expected,located):
    """Require several *different* printed numerals consistent with one scale ratio."""
    if len(located)<3:return None
    fits=[]
    for i,(a,b) in enumerate(located):
        if abs(a)<1e-8 or abs(b)<1e-8:continue
        ratio=b/a
        if not .005<=ratio<=200:continue
        same=[(v,w) for v,w in located if abs(v*ratio-w)<max(.0001,abs(w)*.003)]
        if len({v for v,w in same})<3 or np.ptp([v for v,w in same])<.48*np.ptp(expected):continue
        fits.append((len(same),ratio,same))
    if not fits:return None
    fits.sort(key=lambda v:-v[0]);n,slope,points=fits[0]
    if any(count==n and not np.isclose(slope,k) for count,k,_ in fits):return None
    return slope,points


def recover(reader,image,prior,matches,proposals):
    if prior.get('value') is not None and prior.get('unit') and prior.get('read_path') not in ('local_angular_bracket','electrical_scale_sequence'):return None
    atlas=reader.electrical_feature_matcher.data
    for match,m in zip(matches,proposals):
        if m['unit'] not in ('A','V') or m['n']<20 or m['ink']<.55 or m['us']<.54:continue
        obs=[o for o in m['out'] if o['signal']>2 and o['method'] in (0,2)]
        if len(obs)<2 or abs(obs[0]['v']-obs[1]['v'])>.032*np.ptp(m['span']):continue
        i=match['i'];H=np.asarray(match['H'])
        mat=H@np.diag([.5,.5,1.])
        photo=cv2.warpPerspective(image,mat,(800,800),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        words=tokens(reader.ocr,photo);found=numerals(words)
        if len(found)<3:continue
        l,t,r,b=atlas['unit_box'][i]
        local_unit={printed_unit(w) for (x,y),w,c in words if l-8<x<r+8 and t-8<y<b+8 and c>=.5 and printed_unit(w)}
        if local_unit!={m['unit']} or any(re.search(r'[×xX*]\s*\d',w) for _,w,c in words if c>.25):continue
        keep=np.isfinite(atlas['values'][i]);expected=atlas['values'][i][keep]
        coords=atlas['numerals'][i][keep].copy();marks=atlas['marks'][i][keep]
        if not np.isfinite(coords).all():
            template_words=numerals(tokens(reader.ocr,cv2.resize(atlas['print'][i],(800,800))))
            for k,v in enumerate(expected):
                pts=[p for p,w,c in template_words if w==v and np.linalg.norm(p-marks[k])<52]
                if pts:coords[k]=min(pts,key=lambda p:np.linalg.norm(p-marks[k]))
        inferred=[]
        for v,xy in zip(expected,coords):
            if not np.isfinite(xy).all():continue
            near=[(np.linalg.norm(p-xy),w) for p,w,c in found if np.linalg.norm(p-xy)<16]
            if near:inferred.append((v,min(near)[1]))
        fit=verified_scale(expected,inferred)
        if not fit:continue
        ratio,pairs=fit;v=np.mean([o['v'] for o in obs])*ratio
        seen=sorted(float(b) for a,b in pairs)
        if not seen[0]<=v<=seen[-1]:continue
        return dict(kind='pointer',status='candidate',read_path='registered_visible_numerals',value=float(v),unit=m['unit'],
                    anchor_values=seen,observed_scale_interval=[seen[0],seen[-1]],calibration_ratio=float(ratio),
                    pivot_xy_normalized=obs[0]['xy'][0],tip_xy_normalized=obs[0]['xy'][1],pivot_kind='visible_needle_base',
                    exact_labels=len(seen),experimental=True,estimate_only=True,confidence=None,acceptance_passed=False,alarm=None)
    return None

def printed_crop(reader,photo,box,expected):
    """Verify the whole unit (including prefixes) as well as the letter area."""
    from . import panel_lettering as pl, mode_legend as ml
    from .fast_match import over_deadline
    l,t,r,b=np.array(box,dtype=float)*2
    if (not (0<=l<r<photo.shape[1] and 0<=t<b<photo.shape[0]) or min(b-t,r-l)<13
            or expected not in {"V","A"} or over_deadline()):return
    poses=[pl.pose([l,t,r,b]),pl.pose([l,t,r,b-.13*(b-t)]),
           pl.pose([l-.35*(r-l),t,r,b]),pl.pose([l-.23*(r-l),t,r+.08*(r-l),b])]
    first=ml.read(photo,poses,reader.root/"models",over_deadline)
    second=pl.inspect_many(photo,poses,reader.root/"models",over_deadline,True)
    for rows in (first,second):
        if len(rows)!=4:return
        if any(s and s["word"] not in ("?","#",expected) and s["score"]>.43 for s in rows):return
        if not all(s and s["word"]==expected and s["score"]>.87 and s["hits"]>=7 for s in rows[:2]):return
        if not any(s and s["word"]==expected and s["score"]>.66 and s["hits"]>=6 for s in rows[2:]):return
    return True


def conflict(p,wh):
    if (p.get("read_path")!="local_angular_bracket" or p.get("status")!="candidate"
        or p.get("unit")not in ("V","A") or p.get("multiplier")not in (1,None)
        or p.get("value")is None or len(p.get('anchor_values')or[])!=2
        or any(p.get(k) for k in ("unit_conflict","scale_selection_uncertain","active_terminal",
          "terminal_range","active_range","alarm","display_state","station_id","configured_range",
          "ambiguous_target","acceptance_passed","channels","instruments","requested_quantity",
          "requested_quantities"))):return
    body=p.get('needle_body_evidence')or{}
    if (not body.get("axis_reliable") or not body.get("direction_reliable")
        or body.get('coverage',0)<.86 or body.get("confidence",0)<.44
        or np.shape(p.get("bbox"))!=(4,)):return
    points=[source.get(key) for source in (p,body) for key in (
            "origin_xy_normalized" if source is body else "pivot_xy_normalized","tip_xy_normalized")]
    if any(np.shape(q)!=(2,)for q in points) or not np.isfinite(points).all():return
    a,b,c,d=np.array(points)*wh
    u=b-a;v=d-c
    if min(np.linalg.norm(u),np.linalg.norm(v))<16 or u@v>=-.84*np.linalg.norm(u)*np.linalg.norm(v):return
    if np.linalg.norm(b-c)+np.linalg.norm(a-d)>1.06*np.linalg.norm(u):return
    return c,d


def resolve(reader,image,p):
    """When two observed shaft directions oppose one another, re-register the
    dial in another crop and require physical support for the direction.
    """
    from . import electrical_feature_matching as features
    from .measurement_units import inspection_result
    wh=np.asarray(image.shape[1::-1])
    axis=conflict(p,wh)
    if not axis or reader._over_budget() or getattr(reader,"target_quantity",None) is not None:return p
    # This path is rare. Run small feature correspondences on one backend
    # to avoid highly device-dependent tie breaks before RANSAC.
    from .offline import OfflineReader
    from . import print_check
    host=OfflineReader(reader.root,gpu=False) if getattr(reader,"gpu",False) else reader.pointer
    matcher=host.electrical_feature_matcher
    if matcher is None:return p
    l,t,r,b=np.rint(np.asarray(p['bbox'])*np.tile(wh,2)).astype(int)
    if l<0 or t<0 or r>wh[0]or b>wh[1] or min(r-l,b-t)<89:return p
    regions=[]
    for factor in (0.,.055,.10,.035):
        x,y=np.rint(np.array([r-l,b-t])*factor).astype(int)
        regions.append((max(l-x,0),max(t-y,0),min(r+x,wh[0]),min(b+y,wh[1])))
    origin,tip=axis
    candidates=[]
    for box in regions:
        if reader._over_budget():return p
        opts=matcher.match(image,p,regions=[box])
        if not opts:continue
        best=opts[0]
        if best['n']<24 or best['ink']<.60 or best['unit']<.66 or best['quality']<1.4:continue
        if len(opts)>1 and opts[1]['quality']>.87*best["quality"]:continue
        m=features.measure_shaft(image,matcher.data,best)
        if m["unit"]!=p["unit"]:continue
        obs=[q for q in m["out"] if q["method"]in (0,2)and q['signal']>4]
        if len(obs)<2 or len({x["method"] for x in obs})<2:continue
        if np.ptp([x["v"] for x in obs])>.025*np.ptp(m["span"]):continue
        a,z=np.asarray(obs[0]['xy'])*wh
        if (np.linalg.norm(a-z)<16 or np.linalg.norm(a-origin)+np.linalg.norm(z-tip)>.6*np.linalg.norm(a-z)
            or (z-a)@(tip-origin)<.90*np.linalg.norm(z-a)*np.linalg.norm(tip-origin)):continue
        candidates.append((best,m,float(np.mean([q["v"]for q in obs]))))
    if len(candidates)<2 or reader._over_budget():return p
    best,m,v=max(candidates,key=lambda q:q[0]["quality"])
    supporting=[z for z in candidates if z[0]["i"]==best["i"] and abs(z[2]-v)<.018*np.ptp(m["span"])]
    if len(supporting)<2:return p
    q=print_check.evidence(reader,image,p,matcher.data,supporting)
    if not q or reader._over_budget() or q.get('exact_labels',0)<3:return p
    if not np.allclose(sorted(p["anchor_values"]),q["observed_scale_interval"]):return p
    return inspection_result(dict(q,bbox=p["bbox"],classification=p.get("classification"),
        quantity=p.get("quantity"),instrument_type=p.get("instrument_type"),
        reading_basis="with_unit",unit_source="registered_live_print",
        needle_body_evidence=p["needle_body_evidence"],shaft_resolution=dict(
            previous=float(p['value']),read_path=p['read_path'],overlapping_views=len(supporting),
            direction="visible_base_to_numbered_arc",labels=q["anchor_values"])))
