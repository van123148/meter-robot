"""Find lit rows in a control panel, rectify their print and read each row independently."""
from pathlib import Path
import re
from collections import Counter

import cv2
import numpy as np

from . import dial_landmarks as dl
from . import panel_lettering as lt
from . import led_rows
from .measurement_units import inspection_result, UNIT_QUANTITY
from .unit_print import letter

CORNERS="emitter_pose.pt"
READ="oblique_emitter.pt"
PIN="pin_emitter.pt"
TOKEN=re.compile(r'-?(?:\d{1,6}(?:\.\d{1,5})?|\.\d{1,6})')

def valid(pts, allow_letter=False):
    if np.shape(pts)!=(4,2) or not np.isfinite(pts).all():return False
    q=np.ascontiguousarray(pts,np.float32)
    if not cv2.isContourConvex(q) or cv2.contourArea(q,oriented=True)<(9 if allow_letter else 100):return False
    w,h,u,v=np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1)
    if min(h,v)<(4 if allow_letter else 8) or max(h/v,v/h,w/u,u/w)>1.95:return False
    if not allow_letter and not .69<(w+u)/(h+v)<6.4:return False
    return True

def overlap(a,b):
    qa=np.float32(a);qb=np.float32(b)
    common=cv2.intersectConvexConvex(qa,qb)[0]
    return common/max(1.,min(cv2.contourArea(qa),cv2.contourArea(qb)))

def bounds(a,wh):
    return np.clip(np.r_[a.min(0),a.max(0)]/np.tile(wh,2),0.,1.).tolist()

def locate(model,image,device,resolution=672):
    detected=model.predict(image,device=device,imgsz=resolution,conf=.26,iou=.74,max_det=18,verbose=False)[0]
    if not len(detected.boxes) or detected.keypoints is None:return []
    labels=detected.keypoints.data.cpu().numpy()
    result=[]
    classes=detected.boxes.cls.cpu().tolist() if getattr(detected.boxes,'cls',None) is not None else [0]*len(labels)
    for points,score,category in zip(labels,detected.boxes.conf.cpu().tolist(),classes):
        label=points[4:8,:2].copy();quad=points[:4,:2].copy()
        if score<.30 or min(points[:4,2])<.65 or not valid(quad):continue
        w,h=np.mean(np.linalg.norm(np.roll(quad,-1,axis=0)-quad,axis=1).reshape(2,2),axis=0)
        if not valid(label,True) or min(points[4:8,2])<.44:label=None
        if any(overlap(x["poly"],quad)>.5 for x in result):continue
        result.append(dict(poly=quad,category=int(category),conf=round(float(score),5),unit_quad=label,width=float(w),height=float(h),
            unit_score=round(float(np.min(points[4:8,2])),5),resolution=resolution))
    return result


def map_tile(image,det):
    quad=det['poly']
    w=int(np.clip(round(74.*det['width']/det['height']),68,410))
    rect=np.float32([[47,37],[47+w,37],[47+w,111],[47,111]])
    mat=cv2.getPerspectiveTransform(np.float32(quad),rect)
    tile=cv2.warpPerspective(image,mat,(w+187,148),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    return tile,w,mat

def visible_band(tile,w):
    local=tile[40:109,46:47+w].astype('f')
    outcomes=[]
    for i in range(3):
        intensity=local[:,:,i]
        rest=(local.sum(-1)-intensity)*.5
        tint=intensity-rest
        white=np.percentile(intensity,98)
        background=np.percentile(intensity,23)
        peak=np.percentile(tint,92)
        lo=np.percentile(tint,18)
        fraction=np.mean((intensity>background+.37*(white-background))&(tint>max(16,.28*peak)))
        if (white-background>38 and peak>22 and peak-lo>18 and .041<fraction<.67 and
                np.percentile(rest,40)<149):
            outcomes.append((float(peak-lo+.42*(white-background)),i))
    if outcomes:return max(outcomes)[1]


def band(patch,k):
    v=patch[:,:,k].astype('f')
    other=(patch.astype('f').sum(-1)-v)*.5
    low,high=np.percentile(v,[6,98])
    excess=v-other
    lo,hi=np.percentile(excess,[9,96])
    light=(v-low)/max(14.,high-low)
    diff=(excess-lo)/max(15.,hi-lo)
    active=cv2.dilate(np.float32(diff>.2),np.ones((5,5),np.uint8))
    return np.clip(np.stack((light,diff,light*(.52+.48*active)),2)*255,0,255).astype('u1')


def specimens(tile,w,k):
    for stretch,x,y,move in ((0,7,9,0),(0,15,13,0),(0,3,6,0),(0,12,15,-5),(0,12,15,5),
                            (-4,12,11,0),(4,12,11,0),(0,15,18,0),(0,19,6,0)):
        quad=np.float32([[47-x+move,37-y],[47+w+x+move,37-y+stretch],
                         [47+w+x+move,111+y+stretch],[47-x+move,111+y]])
        mat=cv2.getPerspectiveTransform(quad,np.float32([[0,0],[160,0],[160,40],[0,40]]))
        patch=cv2.warpPerspective(tile,mat,(160,40))
        yield band(patch,k)


def decode(predictions):
    ok=[(s,c)for s,c in predictions if c>.48 and TOKEN.fullmatch(s) and 2<=sum(char.isdigit()for char in s)<=6]
    if len(ok)<5:return
    word,n=Counter(s for s,c in ok).most_common(1)[0]
    high=sum(s==word and c>.86 for s,c in ok)
    if n<5 or high<3 or any(s!=word and c>.925 for s,c in ok) or n<.77*len(ok):return
    return word,dict(agree=n,high=high,variants=len(predictions),
          median=round(float(np.median([c for s,c in ok if s==word])),4))


def orientations(detector,image,device,expired):
    """Detect both tilted and upright lines. Keep distinct quadrilaterals across views."""
    wh=np.array(image.shape[1::-1])
    scale=min(1.,1060/max(wh))
    target=np.rint(wh*scale).astype(int)
    small=cv2.resize(image,tuple(target),interpolation=cv2.INTER_AREA)if max(wh)>1060 else image
    factor=wh/target
    for size,angle in ((640,0),(448,0),(544,31),(544,-31),(896,0),(800,39),(800,-39)):
        if expired():return
        if angle:
            H=cv2.getRotationMatrix2D(tuple(target*.5),angle,1.)
            dims=np.ceil(abs(H[:,:2])@target).astype(int)
            H[:,2]+=(dims-target)*.5
            plane=cv2.warpAffine(small,H,tuple(dims))
            inv=cv2.invertAffineTransform(H)
        else:plane=small;inv=np.eye(2,3)
        for d in locate(detector,plane,device,size):
            if d['conf']<.48 or d["width"]<1.29*d["height"]:continue
            for key in ["poly","unit_quad"]:
                if d[key]is not None:
                    d[key]=np.float32(dl.transform(inv,d[key])*factor)
            d.update(orientation=angle,width=float(factor.mean())*d["width"],height=float(factor.mean())*d["height"])
            if not np.all((d['poly']>=0)&(d['poly']<=wh)):continue
            yield d


def emission(tile,w,k):
    fg=tile[:,:,k].astype('f')
    bg=(tile.astype('f').sum(-1)-fg)*.5
    chroma=fg-bg
    result=[]
    for data,rel in ((fg+.28*bg,0),(fg+bg*2,1),(fg-.44*bg,2),(.16*fg+bg,3),(.10*fg+tile[:,:,1],4)):
        sub=data[37:111,47:47+w]
        lo,hi=np.percentile(sub,[20,98])
        if hi-lo<(26 if rel>=3 else 35):continue
        # Keep hotter, nearly white centres if their boundary is coloured.
        brighter=(fg>np.percentile(fg[40:106,47:47+w],22)+12)&(chroma>19)
        neighbors=cv2.dilate(brighter.astype('u1'),np.ones((13,13),np.uint8))
        heat=np.clip((data-lo-.10*(hi-lo))/(.85*(hi-lo)),0,1).astype('f')*neighbors
        result.append((heat,rel))
    return result

def observed(heat,w):
    """Bound by ink, including a minus or a narrow 1 outside the proposed window."""
    ref=heat[36:112,47:47+w]
    peak=np.percentile(ref,98)
    if peak<.66:return
    binary=np.uint8(heat>.52*peak)
    # Prefer connected strokes that actually lie in the band's vertical span.
    _,lab,stats,_=cv2.connectedComponentsWithStats(binary)
    parts=[]
    for idx,(x,y,width,height,area) in enumerate(stats[1:],1):
        if area<19 or height<4 or x>47+w+41 or y>115 or y+height<32 or height>124:continue
        if y+.5*height<27 or y+.5*height>118:continue
        if y<12 or y+height>136:continue
        if width<4 and height<11:continue
        parts.append((x,y,x+width,y+height,area,idx))
    if len(parts)<2:return
    a=np.array(parts)
    be=(a[:,4]>85)&(a[:,2]>38)&(a[:,0]<w+49)&(a[:,3]-a[:,1]>=6)
    if not be.any():return
    top=np.min(a[be,1]);bottom=np.max(a[be,3]);h=bottom-top
    if h<40 or h>116:return
    center=(top+bottom)*.5
    if abs(center-74)>.23*h:return
    # Keep matching full-height strokes. Cables, status lights and nearby
    # rows have to pass the two-dimensional support test below.
    used=[]
    for l,t,r,b,count,id0 in parts:
        if l>47+w+28 or b<top or t>bottom:continue
        if r<39 and (b-t<.25*h or r<4):continue
        if l>47+w+4 and b-t<.51*h:continue
        if b-t<.18*h and (b<top+.74*h or count<21):continue
        if t<top-.19*h or b>bottom+.20*h:continue
        used.append(id0)
    if not used:return
    mask=np.isin(lab,used)
    yy,xx=np.nonzero(mask)
    l,r=xx.min(),xx.max()+1
    if not 1.05*h<r-l<6.26*h or r-l<.49*w or l<1 or r>w+85:return
    if not .075<len(xx)/((r-l)*h)<.65:return
    line=mask[:,l:r].any(0)
    lo=np.diff(np.r_[1,line.astype(int),1])
    gaps=np.flatnonzero(lo>0)-np.flatnonzero(lo<0)
    if len(gaps) and max(gaps)>.87*h:return
    if np.mean(np.any(mask[top:bottom,l:r],axis=1))<.72:return
    return (int(l),int(top),int(r),int(bottom)),mask

def polished(tile,w,k):
    for heat,mode in emission(tile,w,k):
        q=observed(heat,w)
        if not q:continue
        (l,t,r,b),mask=q
        light=np.clip(heat*265,0,255).astype(np.uint8)
        for smooth in [False, True]:
            signal=light
            if smooth:
                signal=cv2.GaussianBlur(np.uint8(np.clip((heat-.37)*452,0,255)),(3,3),.7)
            for x,y in ((.11,.15),(.25,.09),(.49,.155)):
                margin=np.float32([x,y])*(b-t)
                quad=np.float32([[l,t],[r,t],[r,b],[l,b]])+np.float32([[-1,-1],[1,-1],[1,1],[-1,1]])*margin
                if x>.42:quad[[1,2],0]-=.31*(b-t)
                if x>.42:quad[[0,3],0]-=.06*(b-t)
                H=cv2.getPerspectiveTransform(quad,np.float32([[0,0],[160,0],[160,40],[0,40]]))
                view=cv2.warpPerspective(signal,H,(160,40))
                yield np.repeat(view[:,:,None],3,axis=2),(l,t,r,b),mode


def letter_areas(tile,w):
    """Find the printed unit on the same line. Preserve detached m/k prefixes."""
    lum=tile.min(2).astype('f')
    low,hi=np.percentile(lum[22:126,47+w:],[33,97.5])
    if hi-low<24:return []
    points=[]
    for f in [.29,.52,.69]:
        mask=np.uint8(lum>low+f*(hi-low))
        _,ids,stats,_=cv2.connectedComponentsWithStats(mask)
        for j,(x,y,dx,dy,area)in enumerate(stats[1:],1):
            if not (11<dy<65 and .28*dy<dx<2.28*dy and x>47+w-14 and
                    x+dx/2<47+w+90 and 32<y+dy/2<123 and area>=.11*dx*dy):continue
            x0=x;xx=x+dx;top=y;bottom=y+dy
            others=[(a,b,a+ww,b+hh)for p,(a,b,ww,hh,n)in enumerate(stats[1:],1)
                 if p!=j and n>=max(.022*dy*dy,6) and hh>=.28*dy and hh<1.45*dy
                 and -.21*dy<=b+.5*hh-y<=1.19*dy and
                 (0<=x-(a+ww)<=.47*dy or 0<=a-xx<=.47*dy)]
            for l,t,r,b in others:
                x0=min(l,x0);xx=max(xx,r);top=min(top,t);bottom=max(b,bottom)
            if xx-x0>3.45*dy or x0<w+32 or xx>=tile.shape[1]-1:continue
            rect=(int(x0),int(top),int(xx),int(bottom))
            if not any(np.max(abs(np.array(rect)-item))<=2 for item in points):
                points.append(rect)
    return points[:6]

def label_from_tile(tile,w,mat,wh,folder,expired):
    boxes=letter_areas(tile,w)
    if not boxes or expired():return
    tags=[lt.pose(box)for box in boxes]
    votes=[]
    for extended in (False,True):
        if expired():return
        for rect,item in zip(boxes,lt.inspect_many(tile,tags,folder,expired,extended)):
            if not item or item['score']<.58 or item['hits']<6 or item['runner']>.17:continue
            unit=item['word']
            if unit not in UNIT_QUANTITY:continue
            q=np.linalg.inv(mat)
            x,y,r,b=rect
            points=cv2.perspectiveTransform(np.float32([[[x,y],[r,y],[r,b],[x,b]]]),q)[0]
            if not valid(points,True) or np.min(points)<0 or np.max(points/wh)>1:continue
            votes.append((unit,item['score'],bounds(points,wh),extended))
    if not votes or len({word for word,_,_,_ in votes})>1:return
    unit,score,bb,_=max(votes,key=lambda row:row[1])
    if score<.78 and len(votes)<2:return
    return unit,score,bb,len({v[3] for v in votes})

def assemble(pred,pretty):
    # One detected quadrilateral is one vote, even when many chips are available.
    # Retain evidence for digits outside the nominal window in the second pass.
    ranked=Counter()
    stats={}
    for i,(s,c) in enumerate(pred):
        if (not TOKEN.fullmatch(s) or not 2<=sum(t.isdigit()for t in s)<=6 or c<.75):continue
        raw=i<9
        v=stats.setdefault(s,[0,0,set(),[]])
        if not raw:v[2].add(pretty[i-9][2])
        v[0 if raw else 1]+=1;v[3].append(c)
        ranked[s]+=float((1.22 if raw else 1.)*c*c)
    if not ranked:return
    word,top=ranked.most_common(1)[0]
    raw,polished,modes,c=stats[word]
    if top<4.95 or (raw<5 and polished<7) or (raw<3 and len(modes)<2):return
    second=ranked.most_common(2)[1:]
    if second and top<1.05*second[0][1]:return
    if np.median(c)<.84:return
    return dict(word=word,strength=float(top),share=float(top/sum(ranked.values())),
                raw=raw,refined=polished,modes=len(modes),median=float(np.median(c)),
                alt=(second[0][0]if second else None))

def collect(image,models,expired):
    detector,net,device=models
    for d in orientations(detector,image,device,expired):
        if expired():return
        tile,w,mat=map_tile(image,d)
        k=visible_band(tile,w)
        if k is None:continue
        chips=list(polished(tile,w,k))
        views=list(specimens(tile,w,k))+[a for a,_,_ in chips]
        if expired():return
        pred=led_rows.decode_runs(net(led_rows.tensor_images(views,device)))
        ballot=assemble(pred,chips)
        if not ballot:continue
        d.update(ballot)
        d['band']=k
        d['tile']=tile;d['tile_width']=w;d['mat']=mat
        yield d

def parallel(a,b):
    x=a[1]-a[0];y=b[1]-b[0]
    return x@y>.86*np.linalg.norm(x)*np.linalg.norm(y)

def clusters(detections):
    groups=[]
    for d in sorted(detections,key=lambda d:-(d['conf']+.002*d['strength'])):
        destination=None
        for g in groups:
            a,b=d['poly'],g[0]['poly']
            if (parallel(a,b) and overlap(a,b)>.54 and
                    np.linalg.norm(a.mean(0)-b.mean(0))<max(.96*g[0]['height'],.28*g[0]['width'])):
                destination=g;break
        if destination is None:groups.append([d])
        elif not any((d['orientation'],d['resolution'])==(x['orientation'],x['resolution'])for x in destination):
            destination.append(d)
    return groups

def line_vote(group):
    counts=Counter()
    for d in group:
        if d['share']>.42:
            counts[d['word']]+=d['conf']*min(1,d['strength']/13)*(.65+.35*d['share'])
    if not counts:return
    choice,weight=counts.most_common(1)[0]
    votes=[d for d in group if d['word']==choice]
    for rival,w in counts.items():
        if rival==choice or w<=weight*.55:continue
        # A leading 1 can lie just outside the detector's cropped window.
        # Require the extended string in both raw and optical paths three times.
        if not (choice.lstrip('-')=='1'+rival.lstrip('-') and choice.startswith('-')==rival.startswith('-')
                and w<weight*.79 and sum(d['raw']>=6 and d['refined']>=12 and d['modes']>=3 for d in votes)>=3):
            return
    proposal=max(votes,key=lambda d:d['conf']+.08*d['share']+.005*min(19,d['strength']))
    if (len({d['resolution'] for d in votes})<2 or weight<.78 or
                proposal['conf']<.57 or max(d['share']for d in votes)<.48):return
    if not any(d['raw']>=4 or d['modes']>=3 for d in votes):return
    if len(votes)==2 and any(d['share']<.49 for d in votes)and max(v['share']for v in votes)<.77:return
    return choice,proposal,votes

def read(image,models,folder,expired):
    """Publish distinct rows only after repeat localization and full-line recognition."""
    if not models or expired():return []
    import torch
    wh=np.array(image.shape[1::-1])
    rows=[]
    with torch.inference_mode():
        det=list(collect(image,models,expired))
        for cluster in clusters(det):
            if expired():break
            result=line_vote(cluster)
            if not result:continue
            s,d,support=result
            if any(overlap(d['poly'],q['display_corners']*wh)>.45 for q in rows):continue
            units=[]
            for pose in sorted(support,key=lambda z:-z['unit_score'])[:4]:
                unit=label_from_tile(pose['tile'],pose['tile_width'],pose['mat'],wh,folder,expired)
                if unit:units.append(unit)
            unit=None;info={}
            if units and len({v[0]for v in units})==1:
                u,score,box,n=max(units,key=lambda v:v[1])
                if len(units)>=2 or n==2 and score>.86:
                    unit=u
                    info=dict(unit_bbox=box,unit_evidence='rectified_adjacent_glyph',
                              unit_checks=dict(views=len(units),score=score))
            bbox=bounds(d['poly'],wh)
            vote=dict(row_views=len(cluster),consistent=len(support),body_checks=d['raw'],
                      optical_checks=d['refined'],spectrum_count=d['modes'],median=round(d['median'],4))
            row=inspection_result(dict(unit=unit,**info,bbox=bbox,screen_bbox=bbox,
                display_corners=(d['poly']/wh).tolist(),text=s,value=float(s),status="candidate",
                kind="digital",read_path='perspective_led_row',confidence=round(min(d['median'],d['conf']),4),
                object_detection='illuminated_quadrilateral',instrument_type='digital_meter',
                sequence_checks=vote,experimental=True,estimate_only=True,alarm=None,acceptance_passed=False))
            rows.append(row)
    return rows
