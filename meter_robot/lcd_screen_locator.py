"""Locate the visible LCD backing, then verify a complete main register inside that backing."""
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from .lcd_illumination import ink_image, window_rows
from .measurement_units import inspection_result
from .passive_glass import corroborated_word, glass_candidates, glass_pixel, row_location, warp_glass
from .row_ctc import decode, prep


def intersection(a,b):
    return np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()


def area(a):
    return np.maximum(0,a[2:]-a[:2]).prod()


def iou(a,b):
    shared=intersection(a,b)
    return shared/max(1e-9,area(a)+area(b)-shared)


def rectangle(box):
    l,t,r,b=box
    return np.float32([[l,t],[r,t],[r,b],[l,b]])


@dataclass
class Screen:
    glass: np.ndarray
    row: np.ndarray | None
    confidence: float
    row_confidence: float
    quad: np.ndarray | None = None

    def fields(self):
        result={'screen_bbox':self.glass.tolist(),'screen_confidence':round(self.confidence,4)}
        if self.row is not None:
            result.update(primary_row_bbox=self.row.tolist(),primary_row_confidence=round(self.row_confidence,4))
        return result


class ScreenLocator:
    def __init__(self,weights,device):
        from meter_robot.inference_yolo import YOLO
        self.model=YOLO(str(weights))
        self.device=device

    def detections(self,image):
        from .fast_match import frame_proposals
        return frame_proposals(self.model, image, ("glass", self.device),
                               lambda: self._detect_glass(image))

    def _detect_glass(self, image):
        pred=self.model.predict(image,imgsz=416,device=self.device,conf=.14,max_det=12,verbose=False)[0].boxes
        return [(int(c),float(s),b) for c,s,b in zip(pred.cls.cpu().tolist(),pred.conf.cpu().tolist(),pred.xyxyn.cpu().numpy())]

    def outlined_screen(self,image):
        """Recheck slanted physical windows after rectification, retaining coordinates on the camera frame."""
        h,w=image.shape[:2];size=np.array([w,h,w,h])
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        proposals=[]
        for quad in glass_candidates(gray):
            box=np.r_[quad.min(0),quad.max(0)]/size
            if not .006<area(box)<.60:continue
            tile=warp_glass(gray,quad,48)
            if tile.shape[1]<65:continue
            body=tile[5:-5,4:-4]
            low,high=np.percentile(body,[10,78])
            if high-low<13:continue
            mask=np.uint8(body<(low+.45*(high-low)))
            _,_,stats,_=cv2.connectedComponentsWithStats(mask)
            segments=sum(1 for x,y,sw,sh,a in stats[1:] if x>0 and x+sw<body.shape[1] and
                         3<=sw<=38 and 7<=sh<=37 and .13*sw*sh<a and a>=10)
            if segments<2:continue
            proposals.append((min(segments,8),quad))
        candidates=[]
        for _,quad in sorted(proposals,key=lambda z:-z[0])[:8]:
            outer=np.float32(quad.mean(0)+(quad-quad.mean(0))*1.35)
            tile=warp_glass(image,outer,144)
            det=self.detections(tile)
            expected=np.array([.13,.13,.87,.87])
            panes=[(s,b) for c,s,b in det if c==0 and s>=.48 and iou(b,expected)>=.56]
            if not panes:continue
            sc,glass=max(panes,key=lambda e:e[0])
            rows=[(s,b) for c,s,b in det if c==1 and s>=.54 and intersection(glass,b)>=.95*area(b)
                  and b[2]-b[0]>.22 and b[3]-b[1]>.16]
            if not rows:continue
            conf,row=max(rows,key=lambda e:e[0])
            transform=cv2.getPerspectiveTransform(rectangle([0,0,1,1]),outer)
            def project(box):
                return cv2.perspectiveTransform(rectangle(box)[None],transform)[0]
            q=project(glass);r=project(row)
            gbox=np.clip(np.r_[q.min(0),q.max(0)]/size,0,1)
            rbox=np.clip(np.r_[r.min(0),r.max(0)]/size,0,1)
            if intersection(gbox,rbox)<.97*area(rbox):continue
            candidates.append((sc*conf,Screen(gbox,rbox,sc,conf,q)))
        if not candidates:return None
        candidates.sort(key=lambda x:-x[0]);rank,best=candidates[0]
        if any(s>.75*rank and iou(best.glass,item.glass)<.15 for s,item in candidates[1:]):return None
        return best

    def tiled_detections(self,image):
        h,w=image.shape[:2]
        tw,th=round(.62*w),round(.62*h)
        candidates=[]
        for x,y in ((0,0),(w-tw,0),(0,h-th),(w-tw,h-th),((w-tw)//2,(h-th)//2)):
            detections=self.detections(image[y:y+th,x:x+tw])
            rows=[box for c,s,box in detections if c==1 and s>=.32]
            for cls,score,box in detections:
                if cls==0:
                    if ((x and box[0]<.02) or (y and box[1]<.02) or
                            (x+tw<w and box[2]>.98) or (y+th<h and box[3]>.98)):continue
                    if not any(intersection(box,q)>.91*area(q) for q in rows):continue
                bounds=(box*[tw,th,tw,th]+[x,y,x,y])/[w,h,w,h]
                candidates.append((cls,score,bounds))
        return candidates

    def locate(self,image):
        h,w=image.shape[:2]
        if min(h,w)<18:return None
        sample=image[::max(1,h//128),::max(1,w//128)]
        if np.ptp(sample)<4:return None
        detections=self.detections(image)
        if max(w,h)>=480 and not any(c==0 and s>=.35 for c,s,_ in detections):
            detections.extend(self.tiled_detections(image))
        visible=[b for c,s,b in detections if c==1 and s>=.52]
        def contains_primary(glass):
            return any(intersection(glass,row)>=.94*area(row) for row in visible)
        glasses=sorted(((s,b) for c,s,b in detections if c==0 and (s>=.35 or s>=.24 and contains_primary(b))),
                       key=lambda x:-(x[0]+.23*contains_primary(x[1])))
        if not glasses:return self.outlined_screen(image) if max(h,w)>=400 else None
        score,glass=glasses[0]
        if any(s>=max(.42,.62*score) and iou(glass,b)<.17 and
               (contains_primary(b) or not contains_primary(glass)) for s,b in glasses[1:]):return None
        coords=np.array([w,h,w,h]);l,t=np.floor(glass[:2]*coords[:2]).astype(int)
        r,b=np.ceil(glass[2:]*coords[2:]).astype(int);r=min(w,r);b=min(h,b)
        if min(r-l,b-t)<12:return None
        glass=np.array([l,t,r,b],float)/coords
        rows=[(s,box) for cls,s,box in detections if cls==1]
        # At close range the full frame and the second crop are effectively identical.
        if area(glass)<.90:
            for cls,s,local in self.detections(image[t:b,l:r]):
                if cls==1:
                    rows.append((s,(local*[r-l,b-t,r-l,b-t]+[l,t,l,t])/coords))
        eligible=[]
        for conf,box in rows:
            if conf<.28 or intersection(glass,box)<.94*area(box):continue
            row=np.r_[np.maximum(glass[:2],box[:2]),np.minimum(glass[2:],box[2:])]
            rel=(row[2:]-row[:2])/(glass[2:]-glass[:2])
            if rel[0]<.18 or not .11<rel[1]<.96:continue
            eligible.append((conf*(.60+.70*rel[1]),conf,row))
        if not eligible:return Screen(glass,None,score,0.)
        eligible.sort(key=lambda z:-z[0]);rank,conf,row=eligible[0]
        if any(s>.85*rank and iou(row,q)<.13 for s,_,q in eligible[1:]):
            return Screen(glass,None,score,0.)
        return Screen(glass,row,score,conf)


def matching_row(box,main):
    height=main[3]-main[1];bw=box[2]-box[0];mw=main[2]-main[0]
    vertical=abs((box[1]+box[3]-main[1]-main[3])/2)
    return (vertical<.32*height and .53*height<box[3]-box[1]<1.55*height
            and bw>.59*mw and intersection(box,main)>.46*min(area(box),area(main)))


def row_quads(gray,glass,main):
    h,w=gray.shape
    height=main[3]-main[1]
    quads=[]
    for mx,my in ((.16,.10),(.43,.24),(.70,.40)):
        pad=np.array([mx,my])*height
        bounds=np.r_[np.maximum(glass[:2],main[:2]-pad),np.minimum(glass[2:],main[2:]+pad)]
        quads.append(rectangle(bounds))
    quads.append(rectangle(glass))
    l,t=np.floor(glass[:2]).astype(int);r,b=np.ceil(glass[2:]).astype(int)
    nearby=[]
    for q in glass_candidates(gray[t:b,l:r]):
        q=q+[l,t];box=np.r_[q.min(0),q.max(0)];overlap=iou(box,glass)
        if overlap>=.66 and intersection(box,main)>.90*area(main):
            nearby.append((overlap,q.astype(np.float32)))
    for _,q in sorted(nearby,key=lambda e:-e[0])[:2]:quads.append(q)
    unique=[]
    for q in quads:
        if min(np.linalg.norm(q[1]-q[0]),np.linalg.norm(q[3]-q[0]))>=12 and not any(np.max(np.abs(q-v))<2 for v in unique):
            unique.append(q)
    return unique


def minus_bounds(gray,glass,body):
    """A detached minus must be a compact horizontal bar level with the digits on this glass."""
    left,top,right,bottom=body
    ht=bottom-top
    l,t=np.maximum(glass[:2],(left-1.65*ht,top+.13*ht)).astype(int)
    r,b=np.minimum(glass[2:],(left-.055*ht,bottom-.13*ht)).astype(int)
    if r-l<6 or b-t<4:return None
    band=gray[t:b,l:r]
    kernel=np.ones((1,max(5,int(.74*ht)|1)),np.uint8)
    smooth=cv2.morphologyEx(band,cv2.MORPH_CLOSE,kernel)
    x,y,right,base=np.rint(body).astype(int)
    digits=gray[y:base,x:right]
    if min(digits.shape)<5:return None
    digit_back=cv2.morphologyEx(digits,cv2.MORPH_CLOSE,kernel)
    backing=float(np.percentile(digit_back,70))
    contrast=np.percentile(cv2.subtract(digit_back,digits),91)
    ink=cv2.subtract(smooth,band)
    level=float(np.percentile(ink,99))
    if level<8:return None
    locations=[]
    for f in (.40,.55,.70):
        _,_,stats,centers=cv2.connectedComponentsWithStats(np.uint8(ink>f*level))
        points=[]
        for (x,y,dw,dh,a),center in zip(stats[1:],centers[1:]):
            if (0<x and x+dw<r-l and .17*ht<dw<.57*ht and .035*ht<dh<.17*ht and dw>2.5*dh
                    and a>=.58*dw*dh and abs(t+center[1]-(top+bottom)/2)<.26*ht):
                local_back=np.median(smooth[y:y+dh,x:x+dw])
                if (.67*(backing+4)<local_back+4<1.25*(backing+4) and
                        np.percentile(ink[y:y+dh,x:x+dw],70)>.61*contrast):
                    points.append((center,np.array([l+x,t+y,l+x+dw,t+y+dh])))
        locations.append(points)
    for q,bounds in locations[1]:
        if any(np.linalg.norm(q-v)<max(2,.045*ht) for v,_ in locations[2]):
            return bounds
    return None


def sign_on_glass(gray,glass,body):
    return minus_bounds(gray,glass,body) is not None


def reading_envelope(image,screen,box,word,point):
    """The ink actually used can extend past the YOLO proposal at either end of a line."""
    h,w=image.shape[:2];size=np.array([w,h,w,h])
    glass=screen.glass*size;body=box*size
    extents=[body,screen.row*size]
    if point is not None:
        xy=point*[w,h]
        extents.append(np.tile(xy,2))
    if word.startswith('-'):
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        minus=minus_bounds(gray,glass,body)
        if minus is not None:extents.append(minus)
    pad=.035*(body[3]-body[1])
    low=np.maximum(glass[:2],np.min(extents,axis=0)[:2]-pad)
    high=np.minimum(glass[2:],np.max(extents,axis=0)[2:]+pad)
    return (np.r_[low,high]/size).tolist()


def dotted_observation(observations,points,shape):
    """A camera-resolved point can validate CTC digits even when the sequence decoder omits its point."""
    h,w=shape
    groups=defaultdict(list)
    for item,strings in observations:
        point=points.get(id(item))
        if point is None or '.' not in item.text:continue
        bare=item.text.replace('.','')
        support=strings.count(bare)+strings.count(item.text)
        groups[item.text].append((item,support,strings.count(item.text),point))
    confirmed=[]
    for text,peers in groups.items():
        item,_,_,point=max(peers,key=lambda v:(v[2],v[1],v[0].votes))
        height=np.diff(np.array(row_location(item,shape))[[1,3]])[0]*h
        peers=[v for v in peers if np.linalg.norm((point-v[3])*[w,h])<=max(2,.09*height)]
        views={tuple(np.rint(v[0].quad.ravel()/2)) for v in peers}
        exact=max(v[2] for v in peers)
        digits=text.replace('.','')
        independent=max((ss.count(digits) for other,ss in observations if other.text==digits and
                        iou(np.array(row_location(item,shape)),np.array(row_location(other,shape)))>.78),default=0)
        support=sum(v[1] for v in peers)
        if (exact>=3 and max(v[1] for v in peers)>=5 or len(views)>=2 and support>=7 or
                len(views)>=3 and exact and independent>=3):
            confirmed.append((item,point,exact,support+independent))
    return confirmed[0] if len(confirmed)==1 else None


def joined_word(reader,gray,screen,previous,observations,points):
    """Verify opposite clipped ends against actual transcriptions of the wider native crop."""
    import torch
    old=previous.get('text') or ''
    if old.count('.')!=1 or len(old)<3 or previous.get('bbox') is None:return None
    h,w=gray.shape;size=np.array([w,h,w,h]);main=screen.row*size;glass=screen.glass*size
    prior=np.array(previous['bbox'])*size
    if iou(main,prior)<.35 or intersection(glass,prior)<.94*area(prior):return None
    options={}
    for item,strings in observations:
        word=item.text
        if id(item) not in points or strings.count(word)<2 or word.count('.')!=1 or word==old:continue
        for n in range(min(len(word),len(old))-1,2,-1):
            # The overlap includes the physical decimal. Only one character at either end may be missing.
            if word[-n:]!=old[:n] or '.' not in old[:n] or max(len(old)-n,len(word)-n)>1:continue
            full=word+old[n:]
            bounds=np.asarray(row_location(item,gray.shape))*size
            if not matching_row(bounds,main) or prior[2]<=bounds[2]:continue
            options[full]=(item,points[id(item)],bounds)
    if len(options)!=1:return None
    full,(item,point,bounds)=next(iter(options.items()))
    crops=[];height=main[3]-main[1]
    for margin in (.06,.16,.28,.43,.65):
        pad=np.array([margin,.06])*height
        l,t=np.maximum(glass[:2],np.rint(main[:2]-pad)).astype(int)
        r,b=np.minimum(glass[2:],np.rint(main[2:]+pad)).astype(int)
        tile=gray[t:b,l:r];ink=ink_image(tile)
        if ink is not None:crops.extend((prep(tile),prep(255-ink)))
    if not crops:return None
    with torch.inference_mode():
        words=decode(reader.rectified.net(torch.from_numpy(np.stack(crops))[:,None].to(reader.device)))
    exact=words.count(full);support=exact+words.count(full.replace('.',''))
    if full not in words[::2] or full not in words[1::2] or support<4:return None
    box=np.r_[np.minimum(prior[:2],bounds[:2]),np.maximum(prior[2:],bounds[2:])]/size
    return full,box,point,exact,support


def read_primary(reader,image,screen,previous=None):
    import torch
    h,w=image.shape[:2];size=np.array([w,h,w,h])
    glass=screen.glass*size;main=screen.row*size
    if main[3]-main[1]<9:return None
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    observations=[];points={}
    quads=row_quads(gray,glass,main)
    if screen.quad is not None:quads.insert(0,screen.quad)
    for quad in quads:
        for item,point,crops in window_rows(gray,quad,True):
            bounds=np.array(row_location(item,gray.shape))*size
            if not matching_row(bounds,main):continue
            with torch.inference_mode():
                strings=decode(reader.rectified.net(torch.from_numpy(np.stack(crops))[:,None].to(reader.device)))
            observations.append((item,strings))
            if point is not None:points[id(item)]=glass_pixel(item,point)/[w,h]
    joined=joined_word(reader,gray,screen,previous or {},observations,points)
    if joined is not None:return joined
    best=corroborated_word(observations)
    dotted=dotted_observation(observations,points,gray.shape)
    if dotted and (best is None or dotted[0].text.replace('.','')==best.text.replace('.','')):
        best,point,exact,support=dotted
    elif best is not None:
        exact=next(s.count(best.text) for item,s in observations if item is best)
        if exact<2:return None
        support=exact
        point=points.get(id(best))
    if best is None:return None
    box=np.asarray(row_location(best,gray.shape))
    word=best.text
    if '.' in word and point is None:return None
    if not word.startswith('-') and sign_on_glass(gray,glass,box*size):
        word='-'+word
    return word,box,point,exact,support


def consider(previous,screen):
    if (screen is None or previous.get('display_state') or previous.get('status') in ('error','stale')
            or previous.get('reason') in ('displayed_setting_or_stored_value','no_live_measurement_row','multiple_matching_measurements')
            or previous.get('read_path') in ('matrix_screen_ocr','tft_glyph_row','led_panel','led_panel_visible_window','verified_emitting_register')
            or previous.get('kind')=='linear'):return False
    if previous.get('kind')=='pointer':
        if previous.get('channels') or previous.get('active_range') is not None:return False
        if previous.get('value') is not None:
            ev=previous.get('needle_body_evidence') or {}
            return (previous.get('read_path')=='local_angular_bracket' and previous.get('estimate_only') and not ev.get('direction_reliable'))
    return True


def revise(reader,image,screen,previous,target=None):
    if not consider(previous,screen):return previous
    attrs=screen.fields()
    if screen.row is None:
        return dict(previous,**attrs) if previous.get('kind')=='digital' and previous.get('value') is None else previous
    old=previous.get('text') or '';oldbox=previous.get('bbox')
    same_area=oldbox is not None and intersection(np.asarray(oldbox),screen.row)>.47*min(area(np.asarray(oldbox)),area(screen.row))
    localized=previous
    if previous.get('kind')=='digital' and (same_area or previous.get('value') is None):
        localized=dict(previous,**attrs)
    channels=previous.get('channels') or []
    if target is not None and channels:return localized
    if previous.get('status')=='multi_display' and len(channels)>1:return localized
    result=read_primary(reader,image,screen,previous)
    if result is None:return localized
    word,box,point,exact,support=result
    if old==word:return dict(previous,**attrs,reading_bbox=reading_envelope(image,screen,box,word,point))
    if previous.get('read_path') in ('industrial_led','led_row_color_ctc') and old and same_area and len(old)>2:
        return localized
    old_box=np.asarray(oldbox) if oldbox is not None else None
    overlap=intersection(old_box,box) if old_box is not None else 0.
    same_line=old_box is not None and overlap>.45*min(area(old_box),area(box))
    if old and same_line:
        recovered_leader=(old.startswith('-.') and word.partition('.')[2]==old[2:] and
                          point is not None and exact>=2 and support>=7 and box[0]<old_box[0]-.15*(box[3]-box[1]))
        if old.startswith('-') and not word.startswith('-') and not recovered_leader:return localized
        if '.' in old and '.' not in word:return localized
        if len(word.lstrip('-').replace('.',''))<len(old.lstrip('-').replace('.','')):return localized
        incomplete=overlap<.84*area(box) or area(old_box)>2.25*area(box)
        missing_first=(word[1:]==old and word[0].isdigit() and exact>=2 and support>=4 and point is not None)
        if not incomplete and not (missing_first or recovered_leader or word=='-'+old or old.replace('.','')==word.replace('.','') and point is not None):
            return localized
    unit=None;unitbox=None
    if previous.get('kind')=='digital' and same_line and previous.get('unit'):
        unit=previous['unit'];unitbox=previous.get('unit_bbox')
    new=dict(kind='digital',status='candidate',text=word,value=float(word),unit=unit,bbox=box.tolist(),
             reading_bbox=reading_envelope(image,screen,box,word,point),
             read_path='lcd_glass_primary',digit_string=word.lstrip('-').replace('.',''),alarm=None,
             acceptance_passed=False,digit_evidence='primary_row_segments_and_ctc',ctc_agreement=exact,
             digit_ctc_agreement=support,**attrs)
    if point is not None:new.update(decimal_method='native_baseline_contact',decimal_point=point.tolist())
    if unitbox is not None:new['unit_bbox']=unitbox
    if previous.get('classification') is not None:
        new.update(instrument_type='digital_meter',classification={'family':'digital','source':'lcd_glass_and_primary_segments',
                   'initial_family':previous['classification'].get('family')})
    if channels:
        if not same_line:return localized
        idx=previous.get('selected_channel')
        if idx is None or idx>=len(channels):return localized
        new['channels']=[dict(new) if i==idx else ch for i,ch in enumerate(channels)]
        new['selected_channel']=idx
    return inspection_result(new,target)
