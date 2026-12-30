"""Whole-image multi-orientation proposals and optical evidence. Only pixels in."""
from collections import Counter
import re
import cv2
from meter_robot.measurement_units import inspection_result
import numpy as np
from meter_robot.lcd_screen_locator import area, intersection, iou, rectangle, read_primary, Screen
from meter_robot.row_ctc import prep, decode

def rotate(a, angle):
    h,w=a.shape[:2]
    mat=cv2.getRotationMatrix2D((w/2,h/2),angle,1.)
    dim=np.ceil(abs(mat[:,:2])@[w,h]).astype(int)
    mat[:,2]+=(dim-[w,h])/2
    view=cv2.warpAffine(a,mat,tuple(dim),borderMode=cv2.BORDER_CONSTANT,borderValue=(114,114,114))
    return view,cv2.invertAffineTransform(mat)

def panes(reader,a):
    for angle in (0,-15,15,-30,30,-60,60,-90,90):
        if reader._over_budget():break
        view,inv=rotate(a,angle)
        size=np.array(view.shape[1::-1])
        entries=reader.lcd_screen.detections(view)
        for c,s,gl in entries:
            if c or s<.35:continue
            group=[(conf,b) for tag,conf,b in entries if tag and conf>=.35 and area(b)>.08*area(gl)
                   and intersection(b,gl)>.90*area(b)]
            if len(group)!=1:continue
            cf,b=group[0]
            if (b[3]-b[1])*size[1]<11:continue
            yield view,inv,Screen(gl,b,s,cf),angle

def read_views(reader,a):
    import torch
    results=[]
    for view,inv,s,angle in panes(reader,a):
        if reader._over_budget():break
        scale=np.array(view.shape[1::-1])
        def project(p):
            return cv2.transform(np.float32([p*scale]),inv)[0]/a.shape[1::-1]
        def bounds(b):
            p=project(rectangle(b))
            return np.r_[p.min(0),p.max(0)].clip(0,1).tolist()
        entry=dict(angle=angle,screen=bounds(s.glass),row=bounds(s.row),glass_score=s.confidence,score=s.row_confidence)
        entry.update(straight_screen=(s.glass*np.tile(scale,2)).tolist(),straight_row=(s.row*np.tile(scale,2)).tolist())
        l,t,r,b=np.rint(s.row*np.tile(scale,2)).astype(int)
        margin=b-t
        patches=[]
        for factor in (0,.04,.1):
            pad=int(factor*margin)
            tile=view[max(0,t-pad):b+pad,max(0,l-pad):r+pad]
            patches.extend([prep(tile),1-prep(tile)])
        with torch.inference_mode():
            entry['ctc']=decode(reader.digital.rectified.net(torch.from_numpy(np.stack(patches))[:,None].to(reader.device)))
        p=read_primary(reader.digital,view,s)
        if p:
            word,box,point,exact,support=p
            entry.update(text=word,box=bounds(box),point=project(np.asarray([point]))[0].tolist() if point is not None else None,
                         exact=int(exact),support=int(support))
        results.append(entry)
    return results





def boxed_h(ink):
    # A solid reverse-video badge surrounding two vertical stems and one bridge.
    # Compensate a modest shear, then compare the internal cut-out with H and
    # common distractors. A rectangle or an internal battery symbol cannot vote.
    y,x=np.where(ink)
    if not len(x):
        return False
    h,w=ink.shape
    upper=x[y<h*.27];lower=x[y>h*.73]
    if not len(upper) or not len(lower):
        return False
    shear=(upper.mean()-lower.mean())/(.75*h)
    if abs(shear)>.4:
        return False
    corrected=cv2.warpAffine(ink.astype('f'),np.float32([[1,shear,-shear*h*.5],[0,1,0]]),(w,h))
    body=cv2.resize(corrected,(20,20),interpolation=cv2.INTER_AREA)
    if min(body[:3,3:17].mean(),body[-3:,3:17].mean(),body[3:17,:3].mean(),body[3:17,-3:].mean())<.66:
        return False
    hole=1-body[3:17,3:17]
    legs=np.r_[hole[:5],hole[-5:]].mean(axis=0)
    if min(legs[:6].max(),legs[-6:].max())<.62 or legs[6:8].mean()>.38:
        return False
    if np.max(hole[5:9,2:12].mean(1))<.68:
        return False
    return all(min(b[:,:6].mean(0).max(),b[:,-6:].mean(0).max())>.55 and
               b[:,6:8].mean()<.42 for b in (hole[:5],hole[-5:]))


def indicators(image,entry):
    """Read punctuation and status in a deskewed, original-resolution pane."""
    h,w=image.shape[:2]
    l,t,r,b=np.rint(np.asarray(entry['screen'])*[w,h,w,h]).astype(int)
    # Restrict the temporary rotated image to the original screen neighborhood.
    crop=image[t:b,l:r]
    if min(crop.shape[:2])<20:
        return [],False
    angle=entry['angle']
    mat=cv2.getRotationMatrix2D(((r-l)/2,(b-t)/2),angle,1.)
    dim=np.ceil(abs(mat[:,:2])@[r-l,b-t]).astype(int)
    mat[:,2]+=(dim-[r-l,b-t])/2
    gray=cv2.warpAffine(cv2.cvtColor(crop,6),mat,tuple(dim),borderValue=127)
    # Restore the axis-aligned geometry from the original detection in the rotated view.
    screen=np.array(entry['straight_screen'])
    row=np.array(entry['straight_row'])
    center=(screen[:2]+screen[2:])/2
    x,y,u,v=(row-np.tile(center,2))+np.tile(dim/2,2)
    height=v-y
    if height<16:return [],False
    f=120/height
    if max(dim)*f>1500:return [],False
    g=cv2.resize(gray,None,fx=f,fy=f,interpolation=cv2.INTER_CUBIC)
    x,y,u,v=np.array([x,y,u,v])*f
    dots=[];badges=[]
    low,high=np.percentile(g[max(0,int(y)):int(v),max(0,int(x)):int(u)],(10,72))
    for threshold in (6,11,.32,.48):
        if threshold<1:
            if high-low<18:continue
            mask=np.uint8(g<low+threshold*(high-low))
        else:
            mask=cv2.adaptiveThreshold(g,1,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,43,threshold)
        _,ids,stats,_=cv2.connectedComponentsWithStats(mask)
        for j,(a,b,c,d,n) in enumerate(stats[1:],1):
            cx,cy=a+c/2,b+d/2
            if (5<=d<=20 and .48<c/d<1.65 and n>.59*c*d and y+84<cy<v+10
                    and x+15<cx<u-15):
                dots.append(((cx-x)/(u-x),cx,cy,threshold))
            if (14<=d<=42 and .6<c/d<1.4 and .43*c*d<n<.85*c*d and (cx<x or cx>u)
                    and abs(cy-(v+y)/2)<102 and boxed_h(ids[b:b+d,a:a+c]==j)):
                badges.append((cx,cy,threshold))
    hold=any(k!=s and abs(cx-a)+abs(cy-b)<6 for cx,cy,k in badges for a,b,s in badges)
    points=[]
    for ratio,cx,cy,k in dots:
        if k not in (6,.32) or not any(s!=k and abs(cx-a)+abs(cy-b)<5 for _,a,b,s in dots):continue
        if any(abs(ratio-fraction)*(u-x)<5 for fraction,_ in points):continue
        pt=cv2.invertAffineTransform(mat)@np.array([cx/f,cy/f,1.])
        points.append((ratio,((pt+[l,t])/[w,h]).tolist()))
    return points,hold


def eligible(prior):
    if (prior.get('status') not in ('candidate','unreadable') or prior.get('kind') not in ('digital','pointer','unknown')
            or any(prior.get(k) for k in ('channels','display_state','state','active_range','active_terminal','alarm',
                                        'scale_selection_uncertain','value_bounds','ambiguous_scale','requested_quantity'))
            or prior.get('reason') in ('requested_quantity_not_visible','multiple_dials','multiple_displays',
                                       'multiple_matching_measurements','no_live_measurement_row','displayed_setting_or_stored_value')):
        return False
    if prior.get('kind')=='pointer':
        return prior.get('value') is None or (prior.get('estimate_only') and not prior.get('target_face')
                and not (prior.get('needle_body_evidence') or {}).get('direction_reliable'))
    return (not prior.get('unit') and 'led' not in (prior.get('read_path') or '') and
            (prior.get('value') is None or prior.get('primary_row_bbox') is not None))


def choose(image,prior,views):
    if not eligible(prior):return prior
    found=[]
    previous=prior.get('text') or ''
    for c in views:
        if min(c['score'],c['glass_score'])<.6:continue
        row=np.array(c['row'])
        if prior.get('kind')=='digital' and previous:
            oldbox=prior.get('bbox')
            if oldbox is None or iou(row,np.array(oldbox))<.48:continue
        dots,hold=indicators(image,c)
        if hold and c.get('text') and c.get('text')==previous:
            return dict(kind='digital',status='unreadable',reason='displayed_setting_or_stored_value',
                        value=None,unit=None,display_state='hold',display_text=previous,alarm=None,
                        measurements=[],bbox=c['row'],screen_bbox=c['screen'],read_path='lcd_inverse_hold')
        vote=Counter(word for word in c['ctc'] if re.fullmatch(r'-?\d+\.\d+',word)
                     and (not previous or word.replace('.','')==previous))
        if not vote or hold:continue
        word,n=vote.most_common(1)[0]
        if len(vote)>1 and vote.most_common(2)[1][1]>=n:continue
        if previous:
            # Preserve sign and every visible digit. Never infer a decimal from a mode setting.
            if not previous.lstrip('-').isdigit() or previous!=word.replace('.',''):continue
            if c.get('text') not in (previous,word) and not (c.get('point') and word.startswith(c['text'])):continue
        elif word!=c.get('text') or n<2 or c.get('exact',0)<2 or c.get('point') is None:
            continue
        raw=word.lstrip('-')
        gap=raw.index('.')/(len(raw)-1)
        if len(dots)!=1 or abs(dots[0][0]-gap)>.09:continue
        pt=dots[0][1]
        if c.get('point') is not None and np.linalg.norm((np.array(pt)-c['point'])*image.shape[1::-1]) > .14*np.linalg.norm((row[2:]-row[:2])*image.shape[1::-1]):
            continue
        found.append((word,c,pt))
    if not found or len(set(t[0] for t in found))!=1:return prior
    word,c,pt=max(found,key=lambda t:t[1]['score'])
    if any(iou(np.asarray(c['screen']),np.asarray(v['screen']))<.08 and min(v['score'],v['glass_score'])>.60 for v in views):
        return prior
    new=dict(kind='digital',status='candidate',unit=None,text=word,value=float(word),estimate_only=True,
             confidence_calibrated=False,acceptance_passed=False,instrument_type='digital_meter',
             bbox=c['row'],screen_bbox=c['screen'],primary_row_bbox=c['row'],decimal_point=pt,
             read_path='lcd_orientation_consensus',rotation_deg=c['angle'],alarm=None,
             classification=dict(family='digital',source='glass_primary_and_segment_agreement'))
    return inspection_result(new)

def review(reader, image, prior, kind='auto'):
    if (kind not in (None, 'auto', 'digital') or reader.pointer_reader is not None
            or reader.target_quantity is not None or reader._over_budget() or not eligible(prior)
            or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 40
            or reader.lcd_screen is None):
        return prior
    # Restrict very large frames to a bounded working size. Coordinates are normalized.
    scale=min(1.,1600/max(image.shape[:2]))
    view=image if scale==1 else cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    views=read_views(reader,view)
    if reader._over_budget():
        return prior
    return choose(view,prior,views)
