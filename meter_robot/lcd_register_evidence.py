"""Read isolated LCD electrodes and the SI legend of the same live register."""
from collections import defaultdict
from dataclasses import dataclass
import re

import cv2
import numpy as np

from .lcd_illumination import decimal_contacts, ink_image, sequence_crops
from .lcd_display_state import lamp_test, suspect
from .lcd_screen_locator import intersection, area, minus_bounds
from .measurement_units import UNIT_QUANTITY, inspection_result, screen_unit


GRAPHIC = ('matrix_screen_ocr','tft_glyph_row')
STATUS = {'displayed_setting_or_stored_value','no_live_measurement_row',
          'multiple_matching_measurements','multiple_displays'}


def eligible(previous):
    if (previous.get('unit') and not suspect(previous) or previous.get('display_state') or
            previous.get('kind') not in ('digital','unknown') or
            previous.get('status') in ('error','stale','multi_display') or
            previous.get('reason') in STATUS):
        return False
    path=previous.get('read_path') or ''
    return not ('led' in path or path in ('verified_emitting_register','display_status_text'))


def eligible_frame(image,screen,previous):
    if not eligible(previous):return False
    if screen is None and previous.get('screen_bbox') is None:
        h,w=image.shape[:2]
        if min(w,h)<22 or not 1.15<w/h<3.7:return False
        if previous.get('value') is not None and previous.get('read_path') not in GRAPHIC and not suspect(previous):return False
        sample=image[::max(1,h//100),::max(1,w//160)]
        if np.max(np.ptp(sample,axis=(0,1)))<10:return False
    return True


@dataclass
class Pane:
    image: np.ndarray
    origin: np.ndarray
    factor: np.ndarray
    size: np.ndarray

    def local(self,box):
        return (np.asarray(box)*self.size-self.origin)*self.factor

    def global_box(self,box):
        return ((np.asarray(box)/self.factor+self.origin)/self.size).tolist()


def pane_for(image,screen,previous):
    h,w=image.shape[:2]
    if min(h,w)<22:return None
    glass=screen.glass if screen is not None else previous.get('screen_bbox')
    size=np.array([w,h,w,h],float)
    if glass is None:
        if not 1.15<w/h<3.7:return None
        glass=[0,0,1,1]
    l,t,r,b=np.rint(np.clip(glass,0,1)*size).astype(int)
    if min(r-l,b-t)<19 or r-l<.80*(b-t):return None
    sc=min(1.6,590/(r-l),215/(b-t))
    tw,th=max(1,round((r-l)*sc)),max(1,round((b-t)*sc))
    tile=cv2.resize(image[t:b,l:r],(tw,th),interpolation=cv2.INTER_AREA if sc<1 else cv2.INTER_CUBIC)
    return Pane(tile,np.array([l,t,l,t]),np.tile([tw/(r-l),th/(b-t)],2),size)


def layers(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(max(5,round(.29*h))|1,)*2)
    for sign,tile in ((1,gray),(-1,255-gray)):
        backing=cv2.morphologyEx(tile,cv2.MORPH_CLOSE,kernel)
        raw=cv2.subtract(backing,tile)
        level=float(np.percentile(raw,95))
        if level<7:continue
        yield sign,tile,raw,level


def bounds(cells):
    cells=np.asarray(cells)
    return np.r_[cells[:,:2].min(0),(cells[:,:2]+cells[:,2:]).max(0)]


def digit_runs(mask,net):
    h,w=mask.shape
    _,ids,st,_=cv2.connectedComponentsWithStats(mask)
    useful=((st[:,3]>.093*h)|((st[:,2]>.095*h)&(st[:,3]>.023*h))) & (st[:,3]<.91*h)&(st[:,2]<.55*w)
    useful[0]=False
    strokes=np.uint8(useful[ids])*255
    kernel=(max(3,round(.017*h))|1,max(5,round(.072*h))|1)
    joined=cv2.dilate(strokes,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,kernel))
    _,tags,stats,_=cv2.connectedComponentsWithStats(joined)
    cells=[];crops=[]
    for i,(x,y,width,height,ink) in enumerate(stats[1:],1):
        if not (.17*h<height<.90*h and .048*height<width<1.05*height and x>0 and
                x+width<w and y>0 and y+height<h and ink>.09*height*width):continue
        sel=np.s_[y:y+height,x:x+width]
        crop=np.where(tags[sel]==i,strokes[sel],0).astype(np.uint8)
        dx,dy,cw,ch=cv2.boundingRect(crop)
        if cw==0:continue
        cells.append((x+dx,y+dy,cw,ch));crops.append(crop[dy:dy+ch,dx:dx+cw])
    labels=net.classify(crops)
    emitted=set()
    for anchor in cells:
        cap=anchor[3];base=anchor[1]+cap
        indices=sorted((i for i,(x,y,cw,ch) in enumerate(cells) if .76*cap<ch<1.28*cap and
                        abs(y+ch-base)<.21*cap),key=lambda i:cells[i][0])
        if not 2<=len(indices)<=7 or tuple(indices) in emitted:continue
        emitted.add(tuple(indices))
        row=np.array([cells[i] for i in indices])
        right=row[:,0]+row[:,2];gaps=row[1:,0]-right[:-1]
        if gaps.min()<-.12*cap or gaps.max()>.86*cap:continue
        pitch=np.diff(right)
        if pitch.min()<.25*cap or pitch.max()>1.75*pitch.min():continue
        chars=[labels[i] for i in indices]
        if any(not ch.isdecimal() or p<.66 for ch,p,_ in chars):continue
        yield ''.join(ch for ch,_,_ in chars),row,min(p for _,p,_ in chars)


def sequence_words(reader,gray,ink,row,text):
    import torch
    from .row_ctc import decode
    peak=max(1.,float(np.percentile(ink,95)))
    clean=255-np.uint8(np.minimum(235,ink.astype(float)*235/peak))
    views=sequence_crops(gray,clean,row,text)
    with torch.inference_mode():
        return decode(reader.rectified.net(torch.from_numpy(np.stack(views))[:,None].to(reader.device)))


def sequence_match(reader,gray,ink,row,text):
    words=sequence_words(reader,gray,ink,row,text)
    strip=lambda word:word.lstrip('+-').replace('.','')
    return sum(strip(word)==strip(text) for word in words),words.count(text)


def baseline_dot(ink,cells,level):
    """Inspect the native baseline between cap-width cells; a square may meet the lower bezel."""
    found=decimal_contacts(ink,cells)
    hits=defaultdict(list)
    for i in range(1,len(cells)):
        x,y,w,h=cells[i-1];xx,yy,ww,hh=cells[i]
        cap=(h+hh)/2
        base=.5*(y+h+yy+hh)
        left=max(0,int(x+w-.15*cap));right=min(ink.shape[1],int(xx+.12*cap))
        top=max(0,int(base-.27*cap));bottom=min(ink.shape[0],round(base+.025*cap))
        if right-left<4 or bottom-top<4:continue
        patch=ink[top:bottom,left:right]
        for cut in (.33,.46,.59,.72):
            _,_,stats,centers=cv2.connectedComponentsWithStats(np.uint8(patch>max(4,cut*level)))
            for (l,t,dw,dh,a),c in zip(stats[1:],centers[1:]):
                if (l==0 or l+dw==patch.shape[1] or t==0 or
                        not .033*cap<min(dw,dh)<=max(dw,dh)<.19*cap or
                        max(dw,dh)>2.35*min(dw,dh) or a<.61*dw*dh or
                        not base-.16*cap<c[1]+top<base+.045*cap):continue
                hits[i].append((cut,c+[left,top]))
    for i,peers in hits.items():
        if len({v[0] for v in peers})>=3:
            points=np.array([v[1] for v in peers])
            if np.max(np.ptp(points,axis=0))<max(2,.05*np.median(cells[:,3])):
                found[i]=np.median(points,axis=0)
    return found


def far_minus(ink,box,level):
    l,t,r,b=box;cap=b-t
    votes=[]
    for cut in (.38,.53,.68):
        _,_,stats,centers=cv2.connectedComponentsWithStats(np.uint8(ink>max(5,level*cut)))
        signs=[(x,y,w,h) for (x,y,w,h,a),(cx,cy) in zip(stats[1:],centers[1:])
               if 0<x and x+w<l-.07*cap and l-x<3.1*cap and
               abs(cy-(b+t)/2)<.15*cap and .20*cap<w<.59*cap and
               .042*cap<h<.17*cap and 2.3<w/h<6.8 and a>.72*w*h]
        if len(signs)==1:votes.append(signs[0])
    return len(votes)>=2 and np.max(np.ptp(votes,axis=0))<.075*cap


def physical_rows(reader,pane):
    options=defaultdict(list)
    for sign,gray,ink,level in layers(pane.image):
        per_text=defaultdict(list)
        horizontal=ink_image(gray)
        for idx,(response,scale) in enumerate(((ink,level),(horizontal,100))):
            if response is None:continue
            for cut in (.22,.29,.36,.43,.50,.57,.64,.71,.78):
                mask=np.uint8(response>max(5,scale*cut))*255
                for digits,row,conf in digit_runs(mask,reader.display_ink):
                    per_text[digits].append(((idx,cut),row,conf))
        for digits,views in per_text.items():
            if len({v[0] for v in views})<2:continue
            _,row,conf=max(views,key=lambda q:q[2])
            cap=float(np.median(row[:,3]))
            if len({v[0] for v in views if np.max(np.abs(v[1]-row))<.13*cap})<2:continue
            box=bounds(row)
            contacts=baseline_dot(ink,row,level)
            if not contacts and horizontal is not None:contacts=baseline_dot(horizontal,row,100)
            if len(contacts)!=1:continue
            pos,point=next(iter(contacts.items()))
            text=digits[:pos]+'.'+digits[pos:]
            minus=minus_bounds(gray,np.array([0,0,gray.shape[1],gray.shape[0]]),box)
            if minus is not None or far_minus(ink,box,level):text='-'+text
            votes,exact=sequence_match(reader,gray,ink,row,text)
            options[text].append((votes,exact,conf,box,point,sign,len(views),row))
    return options


def aligned(box,row):
    x,y,r,b=box;l,t,rr,bb=row;cap=bb-t
    cx=(x+r)/2;cy=(y+b)/2
    if rr-.16*cap<=x<=rr+1.10*cap and t-.45*cap<cy<bb+.28*cap:
        return True
    return ((l-.62*cap<cx<rr+.65*cap and t-.53*cap<cy<t+.065*cap) or
            (rr-1.15*cap<cx<rr+.65*cap and bb-.04*cap<cy<bb+.66*cap))


def legend_groups(mask,row):
    """Group a separated SI prefix and suffix before classifying the complete ink patch."""
    h,w=mask.shape;l,t,r,b=row;cap=b-t
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    glyphs=[]
    for x,y,cw,ch,ink in stats[1:]:
        box=np.array([x,y,x+cw,y+ch])
        if (max(3,.043*cap)<=ch<=.64*cap and 1<cw<1.9*ch and x>0 and y>0 and
                x+cw<w and y+ch<h and ink>=.15*ch*cw and aligned(box,row)):
            if intersection(box,row)>.18*area(box):continue
            glyphs.append(box)
    glyphs.sort(key=lambda box:box[0])
    for box in glyphs:
        group=[box]
        for q in glyphs:
            if q is box:continue
            sh=box[3]-box[1];oh=q[3]-q[1];mh=max(sh,oh)
            gap=max(q[0]-box[2],box[0]-q[2],0)
            if (.41<oh/sh<2.45 and gap<1.95*mh and
                    abs((q[1]+q[3]-box[1]-box[3])/2)<.46*mh):group.append(q)
        if any(q[0]<box[0] for q in group):continue
        x,y=np.min(group,axis=0)[:2];r,b=np.max(group,axis=0)[2:]
        if r-x>4.8*(b-y):continue
        crop=mask[y:b,x:r]
        if len(group)==2:
            first,second=sorted(group,key=lambda q:q[0])
            gap=second[0]-first[2]
            if gap>.40*(b-y):
                pad=max(1,round(.13*(b-y)))
                crop=np.hstack((crop[:,:first[2]-x],np.zeros((b-y,pad),np.uint8),crop[:,second[0]-x:]))
        yield np.array([x,y,r,b]),crop


def legend_observations(reader,pane,row,sign_hint=None):
    metas=[];masks=[]
    h,w=pane.image.shape[:2]
    row=np.clip(row,[0,0,0,0],[w,h,w,h])
    if row[3]-row[1]<9:return []
    for sign,gray,wide,level in layers(pane.image):
        if sign_hint and sign!=sign_hint:continue
        x,y,r,b=np.rint(row).astype(int)
        if min(r-x,b-y)<4:continue
        digit_level=np.percentile(wide[y:b,x:r],89)
        if digit_level<.32*level:continue
        k=max(5,round(.21*(b-y)))|1
        local=cv2.subtract(cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))),gray)
        small_k=max(5,round(.105*(b-y)))|1
        fine=cv2.subtract(cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(small_k,small_k))),gray)
        for k,ink in enumerate((wide,local,fine)):
            for cut in (.18,.27,.37,.48,.60,.70):
                reference=digit_level if k<2 else .68*digit_level
                mask=np.uint8(ink>max(5,cut*reference))*255
                for box,crop in legend_groups(mask,row):
                    if min(crop.shape)<3:continue
                    metas.append((sign,(k,cut),box));masks.append(crop)
    return [(*meta,token,p,margin) for meta,mask,(token,p,margin) in zip(metas,masks,reader.display_ink.classify(masks))
            if token in UNIT_QUANTITY and (token not in ('°C','°F') or degree_and_letter(mask,token[-1]))]


def degree_and_letter(mask,unit):
    """A temperature legend has a raised hollow ring beside a separately legible C or F."""
    from .unit_print import letter
    _,tags,stats,_=cv2.connectedComponentsWithStats(np.uint8(mask>0))
    h,w=mask.shape
    suffix=[(i,x,y,cw,ch) for i,(x,y,cw,ch,a) in enumerate(stats[1:],1)
            if ch>.65*h and x+cw>.82*w]
    if len(suffix)!=1:return False
    i,x,y,cw,ch=suffix[0]
    char,score,margin=letter(np.uint8(tags[y:y+ch,x:x+cw]==i))
    if char!=unit or score<.67 or margin<.012:return False
    for i,(l,t,dw,dh,a) in enumerate(stats[1:],1):
        if not (.17*ch<=dh<=.58*ch and .65*dh<dw<1.6*dh and l+dw<=x+1 and
                x-l-dw<.80*ch and t+dh<y+.58*ch):continue
        glyph=np.uint8(tags[t:t+dh,l:l+dw]==i)
        _,tree=cv2.findContours(glyph,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        if tree is not None and any(parent>=0 for parent in tree[0,:,3]):return True
    return False


def choose_legend(observations):
    choices=[]
    for sign,cut,box,u,p,margin in observations:
        if p<.91:continue
        ht=box[3]-box[1]
        matches=[(c,sc) for s,c,b,v,sc,_ in observations if s==sign and v==u and sc>=.78 and
                 np.max(np.abs(b-box))<max(2,.22*ht)]
        if (len(set(c[1] for c,_ in matches))>=3 and
                (u not in ('V','A','F') or any(c[0]<2 and sc>.84 for c,sc in matches))):
            choices.append((u,box,p,sign))
    if len({u for u,*_ in choices})!=1:return None
    return max(choices,key=lambda v:v[2])


def read_legend(reader,pane,row,sign):
    return choose_legend(legend_observations(reader,pane,row,sign))


def graphic_words(ocr,image,width):
    from .digital_quantity import box_ocr
    h,w=image.shape[:2]
    view=cv2.resize(image,(width,max(1,round(h*width/w))),interpolation=cv2.INTER_CUBIC)
    scale=np.tile([w/view.shape[1],h/view.shape[0]],2)
    return [(s,c,b*scale) for s,c,b in box_ocr(ocr,view)]


def graphical_register(words,shape,known=None):
    from .digital_quantity import historical_row,screen_state
    from .matrix_screen import graphic_page_state
    h,w=shape[:2]
    if graphic_page_state(words,h) or screen_state(words,shape):return None
    if any(c>.60 and re.search(r'\b(recording|duration|events|reset|calibration|hold)\b',s,re.I)
           and b[1]<.90*h for s,c,b in words):return None
    headers=[s.lower() for s,c,b in words if c>=.70 and b[1]<.32*h]
    rows=[]
    if known:
        # An independently decoded row supplies the sign and digits; only the unit needs OCR.
        words=[*words,(known[0],1.,known[1])]
    for token,c,box in words:
        word=token.replace(' ','').replace('−','-')
        if not re.fullmatch(r'[+\-]?\d+\.\d+',word) or c<.70:continue
        x,y,r,b=box;cap=b-y
        if not .105*h<cap<.81*h or r-x<.21*w or not .14*h<(b+y)/2<.82*h:continue
        if known and (word!=known[0] or not np.array_equal(box,known[1])):continue
        if historical_row(box,words):continue
        labels=[(screen_unit(s),q) for s,p,q in words if p>=.85 and
                re.fullmatch(r'[mµkM]?[VA](?:DC|AC)|[kM]?Hz|[kM]?Ω',s.strip())
                and r-.12*cap<q[0] and abs((q[1]+q[3]-y-b)/2)<.70*cap]
        if len(labels)!=1:continue
        unit,ubox=labels[0]
        quantity=UNIT_QUANTITY.get(unit)
        if not quantity or not any(quantity in s for s in headers):continue
        rows.append((word,box,unit,ubox))
    return rows[0] if len(rows)==1 else None


def review_state(reader,image):
    from .matrix_screen import graphic_page_state
    words=graphic_words(reader.matrix_ocr,image,550)
    return graphic_page_state(words,image.shape[0]) or any(c>.61 and
               re.fullmatch(r'(?:view\s*mem|recording|duration:?|setup|recall|hold)',s.strip(),re.I)
               for s,c,_ in words)


def select_word(options,pane):
    ranked=[]
    for word,peers in options.items():
        for votes,exact,conf,box,point,sign,n,row in peers:
            if len(row)<2 or box[3]-box[1]<.22*pane.image.shape[0]:continue
            # A sequence model may suppress the padding zero of an actual LCD. A separate
            # electrode-template match can corroborate *every* digit at a single threshold.
            supported=votes>=3 and conf>=.76
            if not supported and n>=4 and conf>.87:
                from .lcd_geometry import read_glyph
                digits=word.lstrip('-').replace('.','')
                for polarity,_,ink,level in layers(pane.image):
                    if polarity!=sign:continue
                    for fraction in (.32,.48,.64):
                        mask=np.uint8(ink>max(5,level*fraction))
                        scores=[read_glyph(mask[y:y+h,x:x+w]) for x,y,w,h in row]
                        if all(a==b and s>.66 and margin>.015 for (a,s,margin),b in zip(scores,digits)):
                            supported=True;break
            if supported:ranked.append((len(row),word,box,point,sign))
    if not ranked:return None
    ranked.sort(key=lambda r:-r[0])
    count,word,box,point,sign=ranked[0]
    for n,w,q,pt,_ in ranked[1:]:
        if w==word:continue
        if (n==count or intersection(box,q)<.86*area(q) or
                np.linalg.norm(pt-point)>.12*(box[3]-box[1]) or w.lstrip('-') not in word):return None
    return word,box,point,sign


def focused_register(reader,pane):
    """Use detected glyphs to find the height of a row on a photograph with a dark bezel."""
    h,w=pane.image.shape[:2]
    p=reader.digits.predict(pane.image,imgsz=640,conf=.22,agnostic_nms=True,max_det=22,verbose=False)[0].boxes
    boxes=p.xyxy.cpu().numpy()
    if len(boxes)<2:return None
    heights=boxes[:,3]-boxes[:,1];mid=(boxes[:,3]+boxes[:,1])/2
    bands=[]
    for k,ht in enumerate(heights):
        if not .16*h<ht<.81*h:continue
        ids=np.flatnonzero((heights>.75*ht)&(heights<1.32*ht)&(np.abs(mid-mid[k])<.16*ht))
        group=boxes[ids]
        if len(group)<2:continue
        if group[:,2].max()-group[:,0].min()<.85*ht:continue
        top=int(max(0,np.median(group[:,1])-.22*ht));bottom=int(min(h,np.median(group[:,3])+.23*ht))
        bands.append((len(group),float(ht),top,bottom,ids.tolist()))
    if not bands:return None
    _,ht,top,bottom,ids=max(bands)
    if any(n>=2 and (b<top or t>bottom) and hh>.67*ht for n,hh,t,b,_ in bands):return None
    ids=sorted(ids,key=lambda i:boxes[i,0])
    group=boxes[ids]
    pitch=np.diff(group[:,2])
    if pitch.min()<.25*ht or pitch.max()>1.60*pitch.min():return None
    cells=np.rint(group).astype(int);cells[:,2:]-=cells[:,:2]
    detections=''.join(str(int(i)) for i in p.cls.cpu().numpy()[ids])
    confidence=p.conf.cpu().numpy()[ids]
    options=[]
    if 3<=len(cells)<=7 and np.count_nonzero(confidence>.36)>=2:
        for sign,gray,ink,level in layers(pane.image):
            found=baseline_dot(ink,cells,level)
            if len(found)!=1:continue
            index,point=next(iter(found.items()))
            body=bounds(cells)
            signed=minus_bounds(gray,[0,0,w,h],body) is not None or far_minus(ink,body,level)
            forms=sequence_words(reader,gray,ink,cells,('-' if signed else '')+detections)
            bare=[s.lstrip('+-').replace('.','') for s in forms]
            for digits in sorted(set(bare)):
                if len(digits)!=len(cells) or not digits.isdecimal() or bare.count(digits)<4:continue
                if digits not in bare[:4] or digits not in bare[4:]:continue
                diff=[i for i,(a,b) in enumerate(zip(detections,digits)) if a!=b]
                if len(diff)>1:continue
                if diff:
                    i=diff[0]
                    if confidence[i]>.62 or bare.count(digits)<6:continue
                    x,y,cw,ch=cells[i];tile=gray[y:y+ch,x:x+cw]
                    k=max(5,round(.28*ch))|1
                    backing=cv2.morphologyEx(tile,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
                    contrast=cv2.subtract(backing,tile);power=np.percentile(contrast,89)
                    patches=[]
                    for cut in (.30,.42,.54,.65,.75):
                        mask=np.uint8(contrast>max(5,cut*power))*255
                        xx,yy,ww,hh=cv2.boundingRect(mask)
                        if hh>.65*ch and ww>0:patches.append(mask[yy:yy+hh,xx:xx+ww])
                    hits=reader.display_ink.classify(patches)
                    if sum(s==digits[i] and prob>.82 for s,prob,_ in hits)<3:continue
                text=('-' if signed else '')+digits[:index]+'.'+digits[index:]
                options.append((text,body,point,sign))
    if options:
        return options[0] if len({v[0] for v in options})==1 else None
    if bottom-top>.92*h:return None
    tile=pane.image[top:bottom]
    local=Pane(tile,pane.origin+np.tile([0,top],2)/pane.factor,pane.factor,pane.size)
    picked=select_word(physical_rows(reader,local),local)
    if not picked:return None
    word,box,pt,sign=picked
    if len(word.lstrip('-').replace('.',''))<len(cells):return None
    return word,box+[0,top,0,top],pt+[0,top],sign


def extend_pane(image,screen,previous):
    """Follow the LCD backing a short distance when a predicted glass edge cuts through a unit."""
    glass=screen.glass if screen is not None else previous.get('screen_bbox')
    if glass is None:return None
    h,w=image.shape[:2];size=np.array([w,h,w,h])
    original=np.rint(np.array(glass)*size).astype(int)
    l,t,r,b=original
    if min(r-l,b-t)<24:return None
    edges=list(original);limit=max(1,round(.18*(b-t)))
    for i in range(4):
        vertical=i in (0,2)
        start,end=(t,b) if vertical else (l,r)
        cross=np.linspace(start+.13*(end-start),end-.13*(end-start),35).astype(int)
        step=-1 if i<2 else 1
        def samples(pos):
            pos=np.clip(pos,0,(w if vertical else h)-1)
            return (image[cross,pos] if vertical else image[pos,cross]).astype(float)
        ref=np.median([samples(original[i]-step*d) for d in (1,max(2,limit//4),max(3,limit//2))],axis=0)
        for distance in range(1,limit+1,max(1,limit//8)):
            pos=original[i]+step*distance
            if not 0<=pos<(w if vertical else h):break
            if np.mean(np.max(np.abs(samples(pos)-ref),axis=1)<25)<.55:break
            edges[i]=pos
    if np.max(np.abs(edges-original))<2:return None
    return pane_for(image,None,{'screen_bbox':(np.asarray(edges)/size).tolist()})


def publish(previous,pane,row,word,legend,target,method=None,point=None):
    if method is None:
        result=dict(previous)
    else:
        result=dict(kind='digital',status='candidate',alarm=None,acceptance_passed=False,read_path=method,
                    text=word,value=float(word),digit_string=word.lstrip('+-').replace('.',''),
                    bbox=pane.global_box(row),unit=None)
        if point is not None:
            result.update(decimal_point=pane.global_box(np.tile(point,2))[:2],decimal_method='visible_baseline_contact')
        for k in ('screen_bbox','primary_row_bbox','screen_confidence','primary_row_confidence'):
            if k in previous:result[k]=previous[k]
        if previous.get('classification') is not None:
            result.update(instrument_type='digital_meter',classification=dict(family='digital',source=method,
                          initial_family=previous['classification'].get('family')))
    if legend:
        unit,box,source=legend
        result.update(unit=unit,quantity=UNIT_QUANTITY[unit],unit_bbox=pane.global_box(box),unit_evidence=source)
        channels=result.get('channels') or []
        if channels:
            matches=[i for i,ch in enumerate(channels) if ch.get('text')==word and ch.get('bbox') is not None
                     and intersection(np.asarray(ch['bbox']),np.asarray(result['bbox']))>.5*area(np.asarray(ch['bbox']))]
            if len(matches)!=1:return previous
            result['channels']=[dict(ch,unit=unit,quantity=result['quantity'],unit_bbox=result['unit_bbox'],
                                     unit_evidence=source) if i==matches[0] else ch for i,ch in enumerate(channels)]
    return inspection_result(result,target)


def test_state(result,pane,target):
    if not suspect(result) or result.get('bbox') is None or not lamp_test(pane.image,pane.local(result['bbox'])):
        return result
    from .digital_quantity import state_result
    state=state_result('segment_test')
    for key in ('classification','instrument_type','screen_bbox','primary_row_bbox'):
        if key in result:state[key]=result[key]
    return inspection_result(state,target)


def review(reader,image,screen,previous,target=None):
    if not eligible_frame(image,screen,previous):return previous
    pane=pane_for(image,screen,previous)
    if pane is None:return previous
    checked=test_state(previous,pane,target)
    if checked is not previous or previous.get('unit'):return checked
    from .tft_register import color_display
    old=previous.get('text') if previous.get('value') is not None else None
    path=previous.get('read_path')
    if color_display(pane.image) and (not old or path in GRAPHIC):
        known=(old,pane.local(previous['bbox'])) if old and previous.get('bbox') is not None else None
        first=graphical_register(graphic_words(reader.matrix_ocr,pane.image,610),pane.image.shape,known)
        if first and (not old or old==first[0]):
            second=graphical_register(graphic_words(reader.matrix_ocr,pane.image,480),pane.image.shape,known)
            if second and first[0]==second[0] and first[2]==second[2] and not review_state(reader,image):
                word,row,u,ubox=first
                return publish(previous,pane,row,word,(u,ubox,'graphical_row_unit_and_mode'),
                               target,None if old else 'graphical_live_register')
    if reader.display_ink is None:return previous
    if old:
        if previous.get('bbox') is None:return previous
        if screen is None and previous.get('screen_bbox') is None and path not in GRAPHIC:return previous
        row=pane.local(previous['bbox']);sign=None;method=None;word=old;point=None
    else:
        selected=select_word(physical_rows(reader,pane),pane)
        if selected is None:selected=focused_register(reader,pane)
        if selected is None:return previous
        word,row,point,sign=selected;method='lcd_electrode_register'
        from .digital_quantity import screen_state
        from .matrix_screen import graphic_page_state
        words=graphic_words(reader.matrix_ocr,pane.image,470)
        if screen_state(words,pane.image.shape) or graphic_page_state(words,pane.image.shape[0]):return previous
        if any(c>.70 and re.fullmatch(r'HOLD|MEM|SETUP|RECALL|MAX|MIN',s.strip(),re.I) for s,c,_ in words):return previous
    found=read_legend(reader,pane,row,sign)
    if found is None:
        wider=extend_pane(image,screen,previous)
        if wider is not None:
            remapped=wider.local(pane.global_box(row))
            choice=read_legend(reader,wider,remapped,sign)
            if choice:
                u,ext,p,s=choice
                found=u,pane.local(wider.global_box(ext)),p,s
    legend=(found[0],found[1],'complete_lcd_unit_glyph') if found else None
    if old and not legend:return previous
    return test_state(publish(previous,pane,row,word,legend,target,method,point),pane,target)
