"""Optional transfer check for emissive digits with a colored body or halo."""
import cv2
import numpy as np
from collections import Counter
from meter_robot.led_scene_recovery import deskew, mask_parts, decode_segments, isolated_unit
from meter_robot.measurement_units import inspection_result


def channels(a):
    b,g,r=cv2.split(a)
    halo=(cv2.subtract(b,r)>42)&(b>155)
    if halo.sum()>60:
        adjacent=cv2.dilate(np.uint8(halo),np.ones((15,15),np.uint8))
        yield 'blue',np.where((adjacent>0)&(b>185),r,0).astype(np.uint8)
    red=(r>128)&(cv2.subtract(r,b)>60)
    if red.sum()>60:
        yield 'red',np.where(red,r,0).astype(np.uint8)
        yield 'filtered',np.where(red,cv2.addWeighted(r,.36,g,.64,0),0).astype(np.uint8)


def windows(signal):
    for level in (175,215,135):
        active=np.uint8(signal>level)
        if np.count_nonzero(active)<45:
            continue
        for pitch in (15,33,65,125,165):
            mask=cv2.dilate(active,np.ones((max(3,pitch//3),pitch),np.uint8))
            regions=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
            for c in sorted(regions,key=cv2.contourArea,reverse=True)[:9]:
                l,t,w,h=cv2.boundingRect(c)
                if h<15 or not 1.25<w/h<7:continue
                y,x=np.nonzero(active[t:t+h,l:l+w])
                if not .045*w*h<len(x)<.65*w*h:continue
                pp=np.float32(np.c_[x+l,y+t])
                (cx,cy),(cw,ch),angle=cv2.minAreaRect(pp)
                if cw<ch:cw,ch,angle=ch,cw,angle+90
                angle=(angle+90)%180-90
                if ch<15 or abs(angle)>32 or not 1.18<cw/ch<6.2:continue
                if not ch*.13<pitch<ch*1.3:continue
                yield cx,cy,cw*1.08,ch*1.12,angle


def extract(tile):
    peak=np.percentile(tile,98)
    if peak<120:return []
    found=[]
    for t in (.62,.72,.81,.89,.94):
        m=mask_parts(tile,peak,t)
        if m is None:continue
        words=Counter(decode_segments(*m,sh)for sh in (-.16,-.08,0,.08,.16,.24))
        words.pop(None,None)
        if len(words)==1:
            word,n=words.most_common(1)[0]
            found.append((word,n,t,m[2]))
    return found

def body(tile):
    """Separate an aligned main line from small legends and indicators."""
    peak=np.percentile(tile,98)
    if peak<120:return
    yield tile
    _,ids,stats,_=cv2.connectedComponentsWithStats(np.uint8(tile>peak*.72))
    tall=[v for v in stats[1:] if v[3]>=22 and v[3]>1.4*v[2]]
    if len(tall)<5:return
    top=min(y for x,y,w,h,k in tall)
    bottom=max(y+h for x,y,w,h,k in tall)
    l=min(x for x,y,w,h,k in tall)
    r=max(x+w for x,y,w,h,k in tall)
    h=bottom-top
    if h<40 or bottom>108 or top<4:return
    same=np.zeros_like(tile)
    same[max(0,top-round(.18*h)):bottom+round(.18*h),max(0,l-round(.16*h)):r+round(.06*h)]=tile[max(0,top-round(.18*h)):bottom+round(.18*h),max(0,l-round(.16*h)):r+round(.06*h)]
    yield same

def candidates(image):
    scale=min(1.,1200/max(image.shape))
    a=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale<1 else image
    for name,s in channels(a):
        for j,rc in enumerate(windows(s)):
            if j>=30:break
            tile,inv=deskew(s,rc)
            for view in body(tile):
                readings=extract(view)
                if not readings:continue
                votes=Counter()
                for word,n,t,b in readings:
                    if n>=2:votes[word]+=1
                if not votes:continue
                word,count=votes.most_common(1)[0]
                if count<2:continue
                l,t,w,h=np.median([q[3] for q in readings if q[0]==word],axis=0)
                pts=np.float32([[l,t],[l+w,t],[l+w,t+h],[l,t+h]])
                quad=cv2.transform(pts[None],inv)[0]/scale/image.shape[1::-1]
                yield name,j,word,count,quad,view

def valid(prior):
    if prior.get('status') not in ('unreadable','candidate') or prior.get('kind') not in ('digital','unknown','pointer'):
        return False
    if any(prior.get(k)for k in ('channels','unit','target_face','alarm','display_state','state','active_range',
                  'requested_quantity','requested_quantities','value_bounds','scale_selection_uncertain')):
        return False
    if prior.get('reason') in ('multiple_dials','requested_quantity_not_visible','displayed_setting_or_stored_value',
                                'multiple_matching_measurements','multiple_displays','no_live_measurement_row'):
        return False
    if prior.get('value') is None:return True
    return prior.get('kind')=='digital' and prior.get('read_path')=='led_row_color_ctc' and bool(prior.get('text'))


def review(reader,image,prior):
    if not valid(prior) or reader.target_quantity or reader._over_budget() or image.ndim!=3 or image.shape[2]!=3:return prior
    old=prior.get('text') or ''
    entries=[]
    for mode,j,word,n,quad,view in candidates(image):
        if reader._over_budget():return prior
        if old and word.replace('.','')!=old.replace('.',''):continue
        if '.' not in word and (not old or '.' not in old):continue
        if word.startswith('0') and len(word.split('.')[0])>1 and n<3:continue
        entries.append((word,n,quad,mode,j))
    if not entries:return prior
    dotted={q[0] for q in entries if '.'in q[0]}
    if len(dotted)>1:return prior
    if dotted:
        word=dotted.pop()
        if any(q[0].replace('.','')!=word.replace('.','')for q in entries):return prior
    else:
        if len({q[0]for q in entries})>1:return prior
        word=entries[0][0]
    if word==old:return prior
    chosen=[q for q in entries if q[0]==word]
    if len({(q[3],q[4])for q in chosen})<2 or max(q[1]for q in chosen)<3:return prior
    if '.'not in word and not (any(q[3]=='filtered'for q in chosen) and any(q[3]=='red' and q[1]>=4 for q in chosen)):
        return prior
    sizes=image.shape[1::-1]
    quad=np.median(np.stack([q[2] for q in chosen]),axis=0)
    if quad.min()<0 or quad.max()>1:return prior
    center=np.mean(quad,axis=0)
    h=np.linalg.norm((quad[0]-quad[-1])*sizes)
    if any(np.linalg.norm((np.mean(q[2],axis=0)-center)*sizes)>.27*h for q in chosen):return prior
    if old:
        box=prior.get('bbox')
        if box is None or np.any(center<box[:2]) or np.any(center>box[2:]):return prior
    bbox=np.r_[quad.min(0),quad.max(0)].tolist()
    q=dict(kind='digital',status='candidate',value=float(word),text=word,unit=None,alarm=None,
           classification=dict(family='digital',source='multispectral_segment_cells'),
           instrument_type='digital_meter',read_path='multispectral_segment_cells',digit_string=word.replace('.',''),
           decimal_method='observed_component',bbox=bbox,emission_corners=quad.tolist(),estimate_only=True,
           confidence_calibrated=False,acceptance_passed=False,displays_found=1)
    unit=isolated_unit(image,quad)
    if unit:q.update(unit=unit[0],unit_bbox=unit[1],unit_source='isolated_emissive_bezel_glyph')
    return inspection_result(q)
