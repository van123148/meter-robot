"""Recognize optional leading points without confusing printed ticks with punctuation."""
from collections import Counter
import cv2
import numpy as np
from . import dial_landmarks as dl, numeral_check as nc, field_review as fr, leading_mark
from .measurement_units import inspection_result,live_reading


def snippet(a,center,axes,scale=1.):
    u,v=axes
    w,h=map(np.linalg.norm,axes)
    if min(w,h)<2. or h<5 or not .14<w/h<2 or np.linalg.det(axes)<.48*w*h:return
    mat=np.column_stack([u*h/w,v])*scale/27
    box=np.column_stack([mat,center-mat@[46.5,23.5]])
    chip=cv2.warpAffine(a,box,(80,48),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=1)
    return cv2.cvtColor(chip,cv2.COLOR_BGR2GRAY)


def printed(image,items,model,expired):
    import torch
    blocks=[];owners=[];labels=[]
    for item in items:
        center,axes=item['center'],item['axes']
        votes=Counter(t for t,c in item['opinions'] if c>.52)
        if not votes:continue
        text,n=votes.most_common(1)[0]
        if n<3 or n<.56*sum(votes.values()) or not (len(text)==1 and text.isdigit()):continue
        rec=dict(xy=center,digit=int(text),votes=n,points=[],physical=0)
        sizes=[(center,axes,s)for s in [.86,1.,1.12]]+[(r['xy'],r['axes'],1.)for r in item['group'][:5]]
        for pt,ax,scale in sizes:
            tile=snippet(image,pt,ax,scale)
            if tile is None:continue
            blocks.append(tile);owners.append(rec)
            if scale==1 and leading_mark.dot_on_left(image,pt,ax):rec['physical']+=1
        labels.append(rec)
    if not blocks or expired():return []
    with torch.inference_mode():
        data=torch.from_numpy(np.stack(blocks)).float()[:,None]/255
        predictions=model(data).softmax(1)[:,1].tolist()
    for v,rec in zip(predictions,owners):rec['points'].append(v)
    out=[]
    for rec in labels:
        scores=rec.pop('points')
        if len(scores)<4:continue
        out.append(dict(rec,confidence=float(np.median(scores)),agreement=sum(x>=.7 for x in scores)))
    return out

def supported(labels,hub,marks,wh):
    """Require both a legible final integer and multiple visible leading points."""
    zero=next((np.asarray(m['numeral'])*wh for m in marks if m['value']==0),None)
    if zero is None:return
    prior=np.asarray([m['numeral']for m in marks])*wh
    units=np.asarray([m['value'] for m in marks])
    if not np.all(np.diff(units)>0):return
    radius=np.median(np.linalg.norm(prior-hub,axis=1))
    if radius<32:return
    def angular(a):
        v=a-hub
        return np.arctan2(v[...,1],v[...,0])
    theta=np.unwrap(angular(prior))
    slope=np.median(np.diff(theta)/np.diff(units))
    if not .045<abs(slope)<.42 or np.max(abs(np.diff(theta)/np.diff(units)/slope-1))>.42:return
    if not .68<abs(slope)*10<3.3:return
    marks_used=[];decimals=[];last=None;start=None
    for x in labels:
        if abs(np.linalg.norm(x['xy']-hub)/radius-1)>.33:continue
        dn=angular(x['xy'])-theta[0]
        pos=((dn-5*slope+np.pi)%(2*np.pi)-np.pi)/slope+5
        x=dict(x,position=float(pos))
        if x['digit']==0 and abs(pos)<.43 and x['confidence']<.53:start=x
        elif x['digit']==1 and 8.55<pos<11.60 and x['votes']>=4 and x['confidence']<.42:last=x
        elif x['digit']>0 and abs(pos-x['digit'])<.87 and x['digit']<10:
            marks_used.append(x)
            if x['physical']>=2 or (x['confidence']>=.73 and x['agreement']>=3) or (
                x.get('with_component',0)>=2 and x['confidence']>=.43 and x.get('appearances',0)>=2
                ):decimals.append(x)
    if not start or not last or len({m['digit']for m in marks_used})<3:return
    if len({v['digit']for v in decimals})<2:return
    if not any(v['confidence']>.78 or v['physical']>=3 for v in decimals):return
    if not all(any(abs(row['digit']-val)<1e-5 for row in marks_used) for val in units[1:]):return
    return dict(factor=.1,terminal=last,origin=start,intermediate=marks_used,point_count=len(decimals))

def adjusted_scale(p,marks,check,method):
    """Update every published quantity and retain the raw printed tokens as provenance."""
    g=dict(p['graduation_evidence'])
    g['scale_decimal_check']=dict(check,previous=p['value'])
    g['anchors']=marks
    g['near_values']=[v/10 for v in g['near_values']]
    if 'angular_value'in g:g['angular_value']/=10
    if 'subdivisions'in g:
        sub=dict(g['subdivisions'])
        for k in ['result','step']:
            if k in sub:sub[k]/=10
        if sub.get("method")=="complete_tick_sequence" and isinstance(sub.get("interval"),(int,float)):
            sub['interval']/=10
        for k in ('limits','bracket_values'):
            if k in sub:sub[k]=[v/10 for v in sub[k]]
        g['subdivisions']=sub
    val=p['value']/10
    # A sparse detected grid can lock on the edge of the needle. Prefer
    # the bracket angle for a complete, consistent and nearly circular arc.
    sub=g.get("subdivisions") or {}
    angle=g.get("angular_value")
    if (method=="confirmed_internal_decimals" and sub.get('support',99)<=2 and
            angle is not None and sub.get('n',0)>=4 and sub.get('step') and
            abs(angle-val) <= abs(sub["step"])*.55 and
            min(g['near_values'])<=angle<=max(g['near_values'])):
        g['scale_decimal_check']['weak_grid_value']=val
        val=angle
        g['scale_decimal_check']['weak_grid']=g.pop('subdivisions')
    out=dict(p,value=val,printed_value=val,
      anchor_values=[v/10 for v in p['anchor_values']],observed_scale_interval=[v/10 for v in p['observed_scale_interval']],
      graduation_evidence=g,read_path=method,source_read_path=p.get('read_path'),
      alarm=None,acceptance_passed=False,estimate_only=True,confidence=None,confidence_calibrated=False)
    return inspection_result(out)


def adjust(p,evidence,wh):
    def description(item):
        return dict(box_center=(np.asarray(item['xy'])/wh).tolist(),digit=item['digit'],
                    dot_score=round(item['confidence'],4),point_votes=item['agreement'],
                    distinct_component_votes=item['physical'],number_votes=item['votes'])
    check=dict(terminal=description(evidence['terminal']),origin=description(evidence['origin']),
        marks=[description(x)for x in evidence['intermediate']],point_count=evidence['point_count'])
    marks=[dict(m,label=('.'+m['label']) if m['value'] else m['label'],value=m['value']/10)
           for m in p['graduation_evidence']['anchors']]
    return adjusted_scale(p,marks,check,'confirmed_leading_decimals')


def paired_digits(marks):
    """Suspect a missing dot. A printed leading zero alone is never sufficient."""
    if not 4 <= len(marks) <= 10 or marks[0].get("value")!=0:
        return False
    if any(not isinstance(m.get("value"),(int,float)) or not isinstance(m.get("label"),str) for m in marks):return False
    labels = [m['label'] for m in marks[1:]]
    if any(len(s)!=2 or not s.isdigit() or not s.isascii() for s in labels):
        return False
    nums = np.asarray([int(s) for s in labels])
    return bool(sum(s[0]=='0' for s in labels)>=1 and np.all(nums>0)
        and np.all(np.diff(nums)>0) and np.allclose(nums,[m.get('value') for m in marks[1:]]))


def internal_marks(image,items,model,marks,expired):
    """Align the second recognition pass spatially, checking both glyphs and the point."""
    import torch
    batch=[];owners=[];claims={}
    dims=np.array(image.shape[1::-1])
    for i,m in enumerate(marks):
        if expired() or np.shape(m.get('numeral'))!=(2,):return
        xy=np.array(m['numeral'])*dims
        item=min(items,key=lambda t:np.linalg.norm(t["center"]-xy),default=None)
        if item is None:continue
        w,h=np.linalg.norm(item['axes'],axis=1)
        if np.linalg.norm(item["center"]-xy)>max(w,h)*.38 or min(w,h)<6:continue
        if i==0:continue
        votes=Counter(t for t,c in item["opinions"] if c>=.65)
        label=m["label"]; want=label[0]+"."+label[1]
        if votes[label]>=3 or votes[str(int(label))]>=3:return
        if votes[want]<3 or votes[want]<.74*sum(votes.values()):continue
        claims[i]=dict(label=want,number_votes=votes[want],responded=[])
        poses=[(item["center"],item['axes'])]+[(t['xy'],t['axes'])for t in item['group'][:4]]
        for center,axes in poses:
            u,v=axes
            wu,hv=map(np.linalg.norm,(u,v))
            if wu<3. or hv<5 or not .44<wu/hv<2.4 or np.linalg.det(axes)<.60*wu*hv:continue
            for zoom in (.86,1.,1.15):
                transform=np.column_stack([u*hv/wu,v])*zoom/27
                inv=np.column_stack([transform,center-transform@[39.5,23.5]])
                patch=cv2.warpAffine(image,inv,(80,48),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=1)
                batch.append(cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY))
                owners.append(i)
    if len(claims)<3 or not batch or expired():return
    with torch.inference_mode():
        scores=model(torch.from_numpy(np.stack(batch))[:,None].float()/255.).softmax(1)[:,1].tolist()
    for i,c in zip(owners,scores):claims[i]['responded'].append(c)
    confirmed={}
    for i,d in claims.items():
        samples=d.pop("responded")
        if len(samples)<6:continue
        confidence=float(np.median(samples))
        if confidence<.31:return
        if confidence>=.78 and sum(v>.7 for v in samples)>=.64*len(samples):
            confirmed[i]=dict(d,dot_score=round(confidence,4))
    if (len(confirmed)<max(3,len(marks)-2) or
            not any(marks[i]['label'][0]=='0'for i in confirmed)):return
    # Do not rescale an unseen terminal at the opposite end of a possible range change.
    if len(marks)-1 not in confirmed:return
    return confirmed


def internal_review(reader,image,p,marks):
    folder=reader.root/'models'
    if not all((folder/k).is_file()for k in ('midpoint.torchscript',fr.DIAL,fr.NUMBER)):return p
    expired=reader._over_budget
    box=p.get('proposal_bbox') or p['bbox']
    views=dl.predict(dl.load(folder/fr.DIAL,reader.device),reader.device,image,box,
                     tweaks=dl.TILES,expired=expired)
    groups=nc.inspect_numbers(dl.load(folder/fr.NUMBER,reader.device),image,views,reader.device,expired)
    if expired():return p
    proof=internal_marks(image,groups,dl.load(folder/'midpoint.torchscript','cpu'),marks,expired)
    if not proof or expired():return p
    adjusted=[dict(m,label=(m["label"][0]+"."+m["label"][1]) if i else m['label'],
                   value=m["value"]/10)for i,m in enumerate(marks)]
    return adjusted_scale(p,adjusted,dict(marks=list(proof.values()),point_count=len(proof),
        original_labels=[m['label'] for m in marks]),"confirmed_internal_decimals")


def review(reader,image,p):
    if (p.get('kind')!='pointer'or not live_reading(p) or p.get("multiplier")not in(None,1)
        or p.get('read_path')not in ('measured_minor_graduations','joint_shaft_scale')
        or any(p.get(k)for k in ('active_range','alarm','acceptance_passed','terminal_range','channels',
             'ambiguous_scale','scale_selection_uncertain','unit_conflict','value_bounds','station_id'))
        or not p.get('pivot_xy_normalized')or not p.get('bbox') or reader._over_budget()):return p
    g=p.get('graduation_evidence')or{}
    marks=g.get('anchors',[])
    if (not g.get('leading_point_votes') and not g.get('mirrored_half') and not g.get('stuck_labels')
        and not p.get("multiplier_evidence") and not g.get('endpoint_alignment')
        and p.get("observed_scale_interval") and p.get('anchor_values') and len(g.get("near_values")or[])==2
        and paired_digits(marks)):
        return internal_review(reader,image,p,marks)
    if (not 3<=len(marks)<=9 or marks[0].get('value')!=0 or g.get('leading_point_votes') or
        any(len(m.get('label',''))!=1 or not m['label'].isdigit()or not m.get("numeral") for m in marks)
        or g.get('mirrored_half')or g.get('stuck_labels') or not p.get('observed_scale_interval')):return p
    folder=reader.root/'models'
    if not all((folder/k).is_file()for k in ('leading_dot.torchscript',fr.DIAL,fr.NUMBER)):return p
    def observe(model,zoom):
        tweaks=[(s*zoom,a,b,c)for s,a,b,c in dl.TILES]
        views=dl.predict(dl.load(folder/model,reader.device),reader.device,image,p.get('proposal_bbox') or p["bbox"],tweaks=tweaks,expired=reader._over_budget)
        groups=nc.inspect_numbers(dl.load(folder/fr.NUMBER,reader.device),image,views,reader.device,reader._over_budget)
        return printed(image,groups,dl.load(folder/'leading_dot.torchscript','cpu'),reader._over_budget)
    items=observe(fr.DIAL,1.)
    wh=np.asarray(image.shape[1::-1])
    evidence=supported(items,np.asarray(p['pivot_xy_normalized'])*wh,marks,wh)
    if not evidence and any(x['digit']>0 and (x["confidence"]>.46 or x["physical"]>0) for x in items):
        # Re-detect difficult glyphs at a different scale. Pool only detections
        # of the same character at the same physical position.
        allviews=[items]
        for model,zoom in [(fr.DIAL,1.18),(fr.VARIED,1.),(fr.VARIED,.82)]:
            if reader._over_budget():return p
            if (folder/model).is_file():allviews.append(observe(model,zoom))
        pool=[]
        radius=max(2.5,np.linalg.norm((np.array(p['tip_xy_normalized'])-p['pivot_xy_normalized'])*wh)*.08)
        for group in allviews:
            for t in group:
                match=next((d for d in pool if d[0]['digit']==t['digit'] and np.linalg.norm(d[0]['xy']-t['xy'])<radius),None)
                if match is None:pool.append([t])
                else:match.append(t)
        items=[dict(max(g,key=lambda t:t['confidence']),physical=max(x['physical']for x in g),
                 votes=max(x['votes']for x in g),appearances=len(g),
                 with_component=sum(x['physical']>0 for x in g)) for g in pool if len(g)>=2 or max(t['votes'] for t in g)>=5]
        evidence=supported(items,np.asarray(p['pivot_xy_normalized'])*wh,marks,wh)
    if not evidence or reader._over_budget():return p
    return adjust(p,evidence,wh)
