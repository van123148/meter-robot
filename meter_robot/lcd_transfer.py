"""Corroborate a full LCD register independently of a rotary knob or panel lettering."""
from collections import defaultdict, Counter
import numpy as np
import cv2
from .lcd_screen_locator import area, intersection, iou, rectangle
from .measurement_units import inspection_result
from .row_ctc import RowCTC,decode
from .lcd_orientation import rotate
import re
from .row_ctc import prep
def _sign(frame):
    """Isolated mid-height horizontal ink on the left, clear both above and below."""
    g=frame.astype(np.float32)
    dip=np.minimum(g[53:83],g[81:111])-g[67:97]
    band=dip[:,:101]
    contrast=np.percentile(g[45:122,52:-52],85)-np.percentile(g[45:122,52:-52],12)
    _,_,stats,_=cv2.connectedComponentsWithStats(np.uint8(band>max(12,.36*contrast)))
    for x,y,w,h,n in stats[1:]:
        if (16<=w<=47 and 3<=h<=15 and w>=2.1*h and n>.48*w*h and
                x+.5*w<80 and abs(y+.5*h-15)<8 and x+w<100):
            return [x+.5*w,67+y+.5*h]
    return None


def clean(view,box):
    l,t,r,b=box
    h=b-t;w=r-l
    if h<11 or not .8<w/h<5.8:return
    unit=88
    scale=h/unit
    ww=round(w/scale)
    xmid=(ww+104)*.5
    g=view
    affine=np.float32([[scale,0,l-52*scale],[0,scale,t-39*scale]])
    raw=cv2.warpAffine(g,affine,(ww+104,166),flags=cv2.INTER_CUBIC+cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    # Horizontal strokes and the bezel vote for a common inclination.
    lines=cv2.createLineSegmentDetector(0).detect(raw)[0]
    votes=[]
    if lines is not None:
        times=lines.reshape(-1,4);d=times[:,2:]-times[:,:2]
        for v in d[abs(d[:,0])>17]:
            angle=np.rad2deg(np.arctan(v[1]/v[0]))
            if abs(angle)<26:votes.append((angle,float(v[0]**2)))
    angles=[0.]
    if votes:
        ang,weight=np.transpose(votes)
        support=np.exp(-.5*((ang[:,None]-ang)/2.5)**2)@weight
        best=ang[np.argmax(support)]
        angles.insert(0,float(np.average(ang,weights=np.exp(-.5*((ang-best)/2.5)**2)*weight)))
    if abs(angles[0])<1.6:angles=angles[:1]
    for theta in angles:
        M=cv2.getRotationMatrix2D((xmid,83),theta,1.)
        frame=cv2.warpAffine(raw,M,raw.shape[::-1],borderMode=cv2.BORDER_REPLICATE)
        ctx=frame[45:118,58:-58]
        d,mx=np.percentile(ctx,(11,79))
        if mx-d<11:continue
        back=cv2.morphologyEx(frame,cv2.MORPH_CLOSE,np.ones((1,59),np.uint8))
        ink=back.astype('float32')-frame
        for j,img in enumerate([mx-frame.astype('float32'),ink]):
            strength=np.percentile(img[45:118,58:-58],90)
            if strength<9:continue
            mask=img>.43*strength
            binary=np.uint8(mask)
            n,ids,stats,centers=cv2.connectedComponentsWithStats(binary)
            usable=np.zeros_like(binary);bnds=[]
            for k,(x,y,dx,dy,mass) in enumerate(stats[1:],1):
                cx,cy=centers[k]
                if not (14<cx<ww+90 and 28<cy<138 and 0<x and x+dx<ww+104 and y>0 and y+dy<166):continue
                if dx>128 or dy>114 or dx>3.5*dy and (dx>57 or not 40<cy<122) or mass<16:continue
                if max(dx,dy)>19 and (cy<40 or cy>127 or x+dx<30 or x>ww+74):continue
                if 25<dy<110 and 32<cx<ww+80:bnds.append([x,y,x+dx,y+dy])
                usable[ids==k]=1
            if len(bnds)<2:continue
            boxes=np.array(bnds)
            x,y=boxes[:,:2].min(0);u,v=boxes[:,2:].max(0)
            if v-y<51 or u-x<ww*.55:continue
            # Include isolated horizontal strokes and punctuation.
            yy,xx=np.where(usable)
            good=(yy>y-8)&(yy<v+7)&(xx>x-20)&(xx<u+20)
            if not good.any():continue
            x,y,u,v=xx[good].min(),yy[good].min(),xx[good].max()+1,yy[good].max()+1
            if v-y<49 or v-y>116:continue
            clean=np.clip(1.-img/(strength*1.15),0.,1.)
            clean[cv2.dilate(usable,np.ones((5,5),np.uint8))==0]=1
            crop=np.uint8(clean*255.)
            # Isolated punctuation must sit in a baseline gap on this same row.
            dots=[];minus=False
            sign=_sign(frame)
            if sign is not None:
                sign=(affine@np.r_[cv2.invertAffineTransform(M)@np.r_[sign,1.],1.]).tolist()
            for sx,sy,sw,sh,size in stats[1:]:
                cx,cy=sx+sw/2,sy+sh/2
                if (x+.06*(u-x)<cx<u-.06*(u-x) and .72<(cy-y)/(v-y)<1.10
                        and .03<sh/(v-y)<.245 and .41<sw/sh<1.8 and size>=.54*sw*sh):
                    uv=cv2.invertAffineTransform(M)@np.array([cx,cy,1.])
                    dots.append(((cx-x)/(u-x),(affine@np.r_[uv,1.]).tolist()))
                if x-.6*(v-y)<cx<x+.15*(u-x) and abs(cy-(v+y)*.5)<.14*(v-y) and sw>1.8*sh and sw>.15*(v-y):
                    minus=True
            for pad in (4,11):
                cut=crop[max(0,y-pad):v+pad,max(0,x-pad):u+pad]
                yield cut,dict(theta=theta,channel=j,pad=pad,dots=dots,minus=bool(minus),sign=sign)

def eligible(p):
    if p.get('kind') not in ('digital','unknown','pointer') or p.get('status') not in ('unreadable','candidate'):
        return False
    if any(p.get(k) for k in ('channels','display_state','state','alarm','value_bounds','active_range',
                              'active_terminal','scale_selection_uncertain','ambiguous_scale','requested_quantity')):
        return False
    if p.get('reason') in ('requested_quantity_not_visible','multiple_dials','multiple_displays','multiple_matching_measurements',
                            'displayed_setting_or_stored_value','no_live_measurement_row','undivided_scale_interval'):
        return False
    if p.get('value') is None:
        return True
    return (p.get('kind')=='pointer' and p.get('estimate_only') and not p.get('unit')
            and not p.get('target_face') and not (p.get('needle_body_evidence')or{}).get('direction_reliable'))


def predict_panes(reader,a):
    """Angle sweep on the scene. A glass without a main register is not enough."""
    ranked=[]
    for angle in (0,-15,15,-30,30,-45,45):
        if reader._over_budget():return []
        view,_=rotate(a,angle)
        for s in (512,832):
            if reader._over_budget():return []
            result=reader.lcd_screen.model.predict(view,imgsz=s,verbose=False,device=reader.device,conf=.16,max_det=12)[0].boxes
            detections=list(zip(result.cls.cpu().tolist(),result.conf.cpu().tolist(),result.xyxy.cpu().numpy()))
            for cls,q,b in detections:
                if cls!=1 or q<.31 or b[3]-b[1]<12:continue
                containers=[(cf,box) for c,cf,box in detections if c==0 and cf>=.30 and
                            intersection(box,b)>.85*area(b) and area(b)>.08*area(box)]
                if not containers:continue
                g,glass=max(containers,key=lambda v:v[0])
                ranked.append(dict(a=angle,s=s,q=q,g=g,box=b,glass=glass))
    return sorted(ranked,key=lambda r:-(r['q']+r['g']))[:8]


def infer(net,patches,device):
    import torch
    with torch.inference_mode():
        for k in range(0,len(patches),48):
            batch=np.stack([prep(c)for c in patches[k:k+48]])
            logits=net(torch.from_numpy(batch)[:,None].to(device))
            prob,idx=logits.softmax(-1).max(-1)
            for text,p,c in zip(decode(logits),prob.cpu(),idx.cpu()):
                visible=(c!=0)&(c!=torch.roll(c,1))
                visible[0]=c[0]!=0
                score=float(p[visible].min()) if visible.any() else 0.
                yield text,score


def observe(a,panes,net,device,expired):
    patches=[];info=[]
    for angle in sorted(set(v['a']for v in panes)):
        if expired():return []
        view,inv=rotate(a,angle)
        gray=cv2.cvtColor(view,6)
        def project(points):
            return np.clip(cv2.transform(np.float32([points]),inv)[0]/a.shape[1::-1],0,1)
        def bounds(b):
            pts=project(rectangle(b))
            return np.r_[pts.min(0),pts.max(0)].tolist()
        for j,q in enumerate(panes):
            if q['a']!=angle:continue
            for cut,fields in clean(gray,q['box']):
                fields['dots']=[(float(pos),project([point])[0].tolist())for pos,point in fields['dots']]
                if fields['sign'] is not None:
                    fields['sign']=project([fields['sign']])[0].tolist()
                info.append(dict(fields,proposal=j,angle=angle,box=bounds(q['box']),glass=bounds(q['glass']),
                                 screen_score=q['g'],row_score=q['q']))
                patches.append(cut)
    if expired():return []
    return [dict(item,text=word,confidence=conf)for item,(word,conf)in zip(info,infer(net,patches,device))]


def load(path,device):
    import torch
    model=RowCTC()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.to(device).eval()

def match_dot(word,t):
    """Check the gap after a complete glyph. A leading 1 has little left-hand ink."""
    digits=word.replace('.','').lstrip('-')
    trim=.48 if digits.startswith('1') else 0.
    gaps=[(k-trim)/(len(digits)-trim)for k in range(1,len(digits))]
    usable=[]
    for fraction,xy in t['dots']:
        k=int(np.argmin(np.abs(np.array(gaps)-fraction)))
        if abs(gaps[k]-fraction)<min(.095,.37/len(digits)):
            usable.append((k+1,xy))
    return usable


def resolve(items):
    # Independent geometric proposals, not the raw number of padded copies,
    # must corroborate a string. Neighbouring cells may be cut off at either end.
    groups=defaultdict(list)
    for t in items:
        word=t['text']
        if t['confidence']<.5 or not re.fullmatch(r'-?\d+(?:\.\d+)?',word):continue
        digits=word.lstrip('-').replace('.','')
        if not 3<=len(digits)<=7:continue
        groups[digits].append(t)
    supported={}
    for digits,group in groups.items():
        proposals={t['proposal']for t in group}
        if len(proposals)<2 or len(group)<3:continue
        if max(t['confidence'] for t in group)<.77:continue
        if any(t['minus'] or t['text'].startswith('-')for t in group):
            # The legacy signed reader handles negatives. Never publish a magnitude alone.
            continue
        dots=defaultdict(list)
        for t in group:
            marks=match_dot(digits,t)
            for k,xy in marks:
                dots[k].append((t,xy))
        ranked=sorted(dots,key=lambda k:len(dots[k]),reverse=True)
        point=None
        if ranked:
            k=ranked[0]
            word=digits[:k]+'.'+digits[k:]
            support=dots[k]
            if len(support)<2 or len(ranked)>1 and len(dots[ranked[1]])>=.75*len(support):continue
            coords=np.asarray([p for t,p in support])
            if np.ptp(coords,axis=0).max()>.025:continue
            # A physical dot can repair a dropped decimal provided its position
            # is replicated in two detections or the text model also sees it.
            explicit=sum(t['text']==word for t in group)
            if explicit<2 and len({t['proposal'] for t,p in support})<2:continue
            if sum('.'in t['text'] and t['text']!=word for t in group)>explicit:continue
            point=np.median(coords,axis=0).tolist()
        else:
            if len(proposals)<3 or len(group)<7 or any('.' in t['text'] for t in group):continue
            word=digits
        quality=sum(max(t['confidence'] for t in group if t['proposal']==k) for k in proposals)
        supported[digits]=(word,point,group,quality)
    if not supported:return None
    # A clipped short read loses if the complete alternative is itself repeatable.
    for key in list(supported):
        for other in list(supported):
            if (len(key)+1==len(other) and (other.startswith(key) or other.endswith(key))
                    and len(supported[other][2])>=.48*len(supported[key][2])):
                del supported[key]
                break
    if not supported:return None
    best=max(supported,key=lambda w:supported[w][3])
    word,point,group,quality=supported[best]
    if any(x!=best and v[3]>=.65*quality for x,v in supported.items()):return None
    if any(len(k)>len(best) and k.endswith(best) and len(v)>=.3*len(group) for k,v in groups.items()):
        return None
    if any(t['text'].startswith('-') and t['text'][1:].replace('.','')==best for t in items):return None
    strongest=max(group,key=lambda t:t['screen_score']+t['row_score']+.4*t['confidence'])
    pane=np.array(strongest['glass'])
    # In an LCD the short leading digit 1 can touch a detached negative segment.
    # Require the same dip at two detection scales in original image coordinates.
    if word.startswith('1'):
        # A rotated view's axis-aligned box can be much wider than a deskewed
        # one. Require spatial containment and agreement in original pixels.
        votes={}
        for t in items:
            b=np.asarray(t['glass'])
            if t.get('sign') is not None and intersection(pane,b)>.80*min(area(pane),area(b)):
                votes[t['proposal']]=t['sign']
        if votes:
            if len(votes)<2 or np.max(np.ptp(list(votes.values()),axis=0)/(pane[2:]-pane[:2]))>.09:
                return None
            word='-'+word
    if any(iou(pane,np.array(t['glass']))<.10 and min(t['screen_score'],t['row_score'])>=.54 for t in items):return None
    return word,point,strongest,len({t['proposal']for t in group})


def review(reader,a,prior):
    if not eligible(prior) or reader._over_budget() or reader.lcd_screen is None:return prior
    path=reader.root/'models/lcd_transfer.pt'
    if not path.is_file():return prior
    panes=predict_panes(reader,a)
    if len(panes)<2 or reader._over_budget():return prior
    if not hasattr(reader,'_transfer_ocr'):
        reader._transfer_ocr=load(path,reader.device)
    items=observe(a,panes,reader._transfer_ocr,reader.device,reader._over_budget)
    answer=resolve(items)
    if not answer or reader._over_budget():return prior
    word,point,entry,count=answer
    if prior.get('value') is not None and (point is None or count<3):return prior
    out=dict(kind='digital',status='candidate',text=word,value=float(word),unit=None,estimate_only=True,
             read_path='deskewed_lcd_register',screen_bbox=entry['glass'],bbox=entry['box'],primary_row_bbox=entry['box'],
             rotation_deg=entry['angle'],agreeing_proposals=count,classification=dict(family='digital',source='deskewed_lcd_register'),
             instrument_type='digital_meter',confidence_calibrated=False,acceptance_passed=False,alarm=None)
    if point is not None:out['decimal_point']=point
    return inspection_result(out)

def localized_tft(reader,image,prior):
    """Look for the screen backing before testing the graphical-display hypothesis."""
    from .tft_register import color_display,light_registers,read_register
    if not eligible(prior) or prior.get('value') is not None:return prior
    h,w=image.shape[:2]
    s=min(1.,1000/max(w,h))
    v=cv2.resize(image,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
    g=cv2.cvtColor(v,6)
    boxes=[]
    for level in (50,74,96):
        mask=cv2.morphologyEx(np.uint8(g<level),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
        for l,t,bw,bh,mass in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if bh<25 or mass<.004*g.size or not 1.15<bw/bh<4.3 or mass<.65*bw*bh:continue
            if not color_display(v[t:t+bh,l:l+bw]):continue
            box=np.rint(np.array([l,t,l+bw,t+bh])/s).astype(int)
            if not any(iou(box,prev)>.8 for prev in boxes):boxes.append(box)
    if len(boxes)!=1 or reader._over_budget():return prior
    l,t,r,b=boxes[0]
    views=light_registers(image[t:b,l:r])
    if len(views)<2 or reader._over_budget():return prior
    ocr=getattr(reader.pointer,'ocr',None)
    if not callable(getattr(ocr,'recognize',None)):return prior
    item=read_register(views,ocr)
    if not item or reader._over_budget():return prior
    screen=boxes[0]/[w,h,w,h]
    box=(np.array(item['bbox'])*[r-l,b-t,r-l,b-t]+[l,t,l,t])/[w,h,w,h]
    item.update(screen_bbox=screen.tolist(),bbox=box.tolist(),primary_row_bbox=box.tolist(),
                estimate_only=True,instrument_type='digital_meter',
                classification=dict(family='digital',source='located_tft_register'))
    return inspection_result(item)
