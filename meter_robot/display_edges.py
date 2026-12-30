"""Confirm the first and last cells of the main reading in original screen coordinates."""
import re

import cv2
import numpy as np

from . import emissive_register
from .lcd_screen_locator import area, intersection, iou, rectangle
from .measurement_units import inspection_result,quantity_matches,UNIT_QUANTITY,unit_labels
from .passive_glass import glass_candidates,warp_glass


def possible_clipped_row(prior):
    box=prior.get('bbox')
    return (prior.get('read_path')=='measurement_row' and box is not None and
            .11<box[3]-box[1]<.56 and box[2]-box[0]>.27)


def electrode_bounds(stats,old):
    """Find a common upper and lower electrode on several columns of one digit row."""
    cap=old[3]-old[1]
    vertical=[(x+w*.5,y,w,h) for x,y,w,h,a in stats[1:] if .40*cap<h<1.18*cap and
              .08*h<w<.51*h and a>.46*w*h]
    pairs=[]
    for x,t,w,h in vertical:
        if not old[1]-.84*cap<t<old[1]+.62*cap:continue
        for xx,y,ww,hh in vertical:
            if abs(xx-x)<.25*h and .63*h<hh<1.45*h and -.02*h<y-t-h<.48*h:
                pairs.append((x,t,y+hh))
    if len(pairs)<3:return None
    votes=[]
    for x,t,b in pairs:
        group=[q for q in pairs if abs(q[1]-t)<.22*cap and abs(q[2]-b)<.19*cap]
        if len(group)>=3 and np.ptp([q[0] for q in group])>.83*cap:votes.append(group)
    if not votes:return None
    chosen=max(votes,key=len)
    if any(len(v)>=len(chosen)-1 and abs(np.median(v,axis=0)[1]-np.median(chosen,axis=0)[1])>.30*cap for v in votes):return None
    return np.median(chosen,axis=0)[1:]


def reflective_cells(ink,level,old):
    binary=np.uint8(ink>level)
    _,tags,stats,centers=cv2.connectedComponentsWithStats(binary)
    limits=electrode_bounds(stats,old)
    if limits is None:return None
    first,last=limits;cap=last-first
    x,y,w,h,mass=stats.T
    keep=((y>first-.16*cap)&(y+h<last+.16*cap)&(h<1.25*cap)&(w<1.05*cap)
          &((h>.23*cap)|(w>.18*cap))&(mass>.018*cap*cap))
    keep[0]=False
    digits=np.uint8(keep[tags])
    spans=emissive_register.runs(np.any(digits,axis=0))
    cells=[];glyphs=[]
    for l,r in spans:
        dx,dy,cw,ch=cv2.boundingRect(digits[:,l:r])
        if ch<.36*cap:continue
        if ch<.84*cap or cw>.82*cap:return None
        mask=digits[dy:dy+ch,l+dx:l+dx+cw]
        char=emissive_register.lit_segments(mask)
        if char is None:return None
        cells.append((l+dx,dy,cw,ch,char));glyphs.append(mask*255)
    if not 3<=len(cells)<=8:return None
    text=''.join(c[4] for c in cells)
    cells=np.array([c[:4] for c in cells]);pitch=np.diff(cells[:,0]+cells[:,2])
    if min(pitch)<.32*cap or max(pitch)>1.23*min(pitch):return None
    contacts=[]
    for (xx,yy,ww,hh,a),(cx,cy) in zip(stats[1:],centers[1:]):
        if not (.032*cap<ww<.20*cap and .034*cap<hh<.20*cap and .48<hh/ww<1.75 and a>.49*ww*hh):continue
        for j in range(len(cells)-1):
            x0,y0,w0,h0=cells[j]
            if x0+w0-.12*cap<cx<cells[j+1,0]+.012*cap and y0+.80*h0<cy<y0+1.055*h0:
                contacts.append((j+1,(cx,cy)))
    if len(contacts)!=1:return None
    at,point=contacts[0]
    from .lcd_register_evidence import bounds,far_minus
    box=bounds(cells)
    word=text[:at]+'.'+text[at:]
    if far_minus(ink,box,level):word='-'+word
    return word,box,cells,point,glyphs


def clipped_reflective_row(reader,image,prior):
    if not possible_clipped_row(prior) or reader.display_ink is None:return None
    h,w=image.shape[:2];sf=min(1.,620/max(h,w))
    gray=cv2.cvtColor(cv2.resize(image,(round(w*sf),round(h*sf))),cv2.COLOR_BGR2GRAY)
    ih,iw=gray.shape;old=np.array(prior['bbox'])*[iw,ih,iw,ih]
    ht=old[3]-old[1]
    if ht<17:return None
    l,t,r,b=np.rint(np.clip(old+[-1.65*ht,-1.25*ht,1.65*ht,1.65*ht],0,[iw,ih,iw,ih])).astype(int)
    if r<=l or b<=t:return None
    old=old-[l,t,l,t]
    crop=cv2.medianBlur(gray[t:b,l:r],3)
    k=max(7,round(.54*ht))|1
    backing=cv2.morphologyEx(crop,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    ink=cv2.subtract(backing,crop)
    x,y,rr,bb=np.rint(old).astype(int)
    peak=float(np.percentile(ink[y:bb,x:rr],86))
    if peak<18:return None
    proposals=[q for cut in (.26,.34,.43,.52,.60) if (q:=reflective_cells(ink,max(6,peak*cut),old)) is not None]
    if len(proposals)<2 or len({q[0] for q in proposals})!=1:return None
    word,box,cells,point,glyphs=proposals[len(proposals)//2]
    cap=box[3]-box[1]
    if (cap<1.40*ht or max(old[0]-box[0],box[2]-old[2])<.27*cap or
            intersection(old,box)<.82*area(old) or any(iou(box,q[1])<.90 for q in proposals)):return None
    confirmed=reader.display_ink.classify(glyphs)
    digits=word.lstrip('+-').replace('.','')
    if len(confirmed)!=len(digits) or any(c!=d or conf<.76 for (c,conf,_),d in zip(confirmed,digits)):return None
    return word,(box+[l,t,l,t])*np.tile([w/iw,h/ih],2),((np.asarray(point)+[l,t])/[iw,ih]).tolist()


def eligible(prior,shape=None):
    if prior.get('display_state') or prior.get('channels') or prior.get('status') not in ('candidate','unreadable'):return False
    if prior.get('reason') in ('multiple_displays','multiple_dials','undivided_scale_interval','displayed_setting_or_stored_value',
                                'multiple_matching_measurements','no_live_measurement_row','requested_quantity_not_visible'):return False
    if prior.get('active_range') or prior.get('active_terminal') or prior.get('scale_selection_uncertain'):return False
    if prior.get('value') is None:
        return prior.get('kind') in ('digital','unknown') or (
            prior.get('kind')=='pointer' and prior.get('distinct_numeric_labels_in_best_view',99)<2)
    if prior.get('kind')!='digital' or 'led' in (prior.get('read_path') or ''):return False
    bbox=prior.get('bbox');glass=prior.get('screen_bbox');row=prior.get('primary_row_bbox')
    if bbox is None or glass is None or row is None:return possible_clipped_row(prior)
    # Reopen an accepted string only if the independently located primary row
    # contains another substantial strip of pixels beyond an end of its digit box.
    h=bbox[3]-bbox[1]
    if shape is not None:h*=shape[0]/shape[1]
    return h>0 and (row[0]<bbox[0]-.30*h or row[2]>bbox[2]+.30*h)


def observed_words(reader,image,screen):
    from .lcd_register_evidence import Pane,focused_register,physical_rows,select_word
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    dimensions=np.tile(image.shape[1::-1],2)
    proposals=[]
    if screen.quad is not None:proposals.append((1.,screen.quad))
    for q in glass_candidates(gray):
        box=np.r_[q.min(0),q.max(0)]/dimensions
        agreement=iou(box,screen.glass)
        if agreement>.35 and not any(np.max(abs(q-a))<1 for _,a in proposals):
            proposals.append((agreement,q))
    views=[]
    for _,quad in sorted(proposals,key=lambda v:-v[0])[:5]:
        for height in (100,126):
            tile=warp_glass(image,quad,height);h,w=tile.shape[:2]
            pane=Pane(tile,np.zeros(4),np.ones(4),np.array([w,h,w,h]))
            vote=select_word(physical_rows(reader,pane),pane) or focused_register(reader,pane)
            if vote is None:continue
            word,body,point,_=vote
            if not re.fullmatch(r'-?\d+\.\d+',word):continue
            transform=cv2.getPerspectiveTransform(rectangle([0,0,w-1,h-1]),quad.astype('float32'))
            def project(points):
                return cv2.perspectiveTransform(np.asarray(points,dtype='float32')[None],transform)[0]
            polygon=project(rectangle(body));dot=project([point])[0]
            views.append((word,polygon,dot,quad,height))
    return views


def join_at_contact(views):
    """A shared physical decimal pins the overlapping cells to the same places on the glass."""
    if len(views)<2:return None
    longest_left=max((v[0].split('.')[0].lstrip('-') for v in views),key=len)
    longest_right=max((v[0].split('.')[1] for v in views),key=len)
    signs={s.startswith('-') for s,*_ in views}
    if len(signs)!=1:return None
    word=('-' if True in signs else '')+longest_left+'.'+longest_right
    joins=[]
    for i,(s,p,dot,q,h) in enumerate(views):
        a,b=s.lstrip('-').split('.')
        if not longest_left.endswith(a) or not longest_right.startswith(b):return None
        if a!=longest_left:continue
        for j,(t,other,point,quad,hh) in enumerate(views):
            c,e=t.lstrip('-').split('.')
            # At least one complete overlapping cell on either side of the dot.
            if i==j or e!=longest_right or not (len(a)>len(c) and len(e)>len(b)):continue
            axis=q[1]-q[0];axis=axis/max(1,np.linalg.norm(axis));normal=np.array([-axis[1],axis[0]])
            if np.dot(axis,quad[1]-quad[0])<.98*np.linalg.norm(quad[1]-quad[0]):continue
            left=(p-dot)@axis;right=(other-dot)@axis
            cross=(p-dot)@normal;second=(other-dot)@normal
            cap=min(np.ptp(cross),np.ptp(second))
            if cap<9 or np.linalg.norm(dot-point)>.085*cap or np.max(abs(np.sort(cross)-np.sort(second)))>.26*cap:continue
            if any(np.linalg.norm(observed[2]-(dot+point)*.5)>.16*cap for observed in views):continue
            gains=(right.min()-left.min(),right.max()-left.max())
            if not (.14*cap<gains[0]<1.32*(len(a)-len(c))*cap and .14*cap<gains[1]<1.32*(len(e)-len(b))*cap):continue
            if left.max()-right.min()<.75*cap:continue
            if not any(v[4]!=h or np.max(abs(v[3]-q))>1 for v in views if v[0]==s or v[0]==t):continue
            joined=np.vstack((p,other));box=np.r_[joined.min(0),joined.max(0)]
            joins.append((word,box,(dot+point)*.5))
    if not joins:return None
    return joins[0] if all(iou(joins[0][1],z[1])>.83 for z in joins) else None


def publish(reader,image,prior,word,box,path,**fields):
    from .lcd_register_evidence import review_state
    old=prior.get('text');size=np.tile(image.shape[1::-1],2)
    norm=np.clip(np.asarray(box)/size,0,1)
    if prior.get('value') is not None:
        old_box=prior.get('bbox')
        if old_box is not None:old_box=np.asarray(old_box,dtype=float)
        if ((path!='complete_reflective_register' and not emissive_register.extends_word(old,word)) or old_box is None or
            intersection(norm,old_box)<.60*min(area(norm),area(old_box))):return prior
    if review_state(reader.digital,image):return prior
    unit=fields.pop('unit',None)
    if prior.get('value') is not None:
        if unit and prior.get('unit') and unit!=prior['unit']:return prior
        unit=unit or prior.get('unit')
    result=dict(kind='digital',status='candidate',text=word,value=float(word),digit_string=word.lstrip('+-').replace('.',''),
                unit=unit,alarm=None,acceptance_passed=False,bbox=norm.tolist(),read_path=path,displays_found=1,
                classification=dict(family='digital',source=path,initial_family=prior.get('kind')),
                instrument_type='digital_meter',**fields)
    if unit:result['quantity']=UNIT_QUANTITY.get(unit)
    if not quantity_matches(result.get('quantity'),reader.target_quantity):return prior
    return inspection_result(result,reader.target_quantity)


def emission_legend(reader,image,box,glass):
    """Verify the lit unit next to this digit run without consulting the instrument model."""
    cap=box[3]-box[1]
    l,t=np.maximum(glass[:2],[box[2]+1,box[1]-.34*cap]).astype(int)
    r,b=np.minimum(glass[2:],[box[2]+4.6*cap,box[3]+.31*cap]).astype(int)
    if r-l<.35*cap or b-t<12:return {}
    blue,green,red=cv2.split(image[t:b,l:r].astype(np.int16))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(max(5,round(.23*cap))|1,)*2)
    green_ink=cv2.morphologyEx(green.astype('uint8'),cv2.MORPH_TOPHAT,kernel)
    chroma=np.maximum(0,green-red-np.percentile(green-red,25))
    views=(green_ink,np.minimum(green_ink,chroma))
    evidence=[]
    for src in views:
        peak=np.percentile(src,97)
        if peak<5:return {}
        background=255-np.uint8(np.clip(src*(235./peak),0,235))
        sf=115/background.shape[0]
        view=cv2.resize(background,None,fx=sf,fy=sf,interpolation=cv2.INTER_CUBIC)
        tokens=reader.matrix_ocr.readtext(view,detail=1,min_size=4,text_threshold=.34,low_text=.17,width_ths=.38)
        words=[(s,float(c),(np.r_[np.min(p,axis=0),np.max(p,axis=0)]/sf)+[l,t,l,t]) for p,s,c in tokens]
        labels=[(u,bb) for u,c,bb in unit_labels(words) if c>=.62 and
                abs((bb[1]+bb[3]-box[1]-box[3])*.5)<.38*cap]
        if len(labels)!=1:return {}
        evidence.append(labels[0])
    (unit,a),(other,z)=evidence
    if unit!=other or iou(a,z)<.58:return {}
    return dict(unit=unit,unit_bbox=(((a+z)*.5)/np.tile(image.shape[1::-1],2)).clip(0,1).tolist(),
                unit_evidence='segmented_legend_on_glass')


def review(reader,image,prior):
    if possible_clipped_row(prior) and prior.get('value') is not None:
        detected=clipped_reflective_row(reader.digital,image,prior)
        if detected is not None:
            word,box,point=detected
            return publish(reader,image,prior,word,box,'complete_reflective_register',
                           decimal_point=point,decimal_method='baseline_electrode',edge_readings=[prior['text'],word])
        if prior.get('screen_bbox') is None or prior.get('primary_row_bbox') is None:return prior
    fragment=prior.get('text') if prior.get('value') is not None else None
    if not re.fullmatch(r'-?\d{2,}',fragment or ''):fragment=None
    emitting=emissive_register.read(image,fragment)
    if emitting is not None:
        word,box,glass=emitting
        return publish(reader,image,prior,word,box,'complete_emitting_register',
                       screen_bbox=(glass/np.tile(image.shape[1::-1],2)).tolist(),
                       decimal_method='measured_baseline_punctuation' if '.' in word else 'clear_register_gaps',
                       **emission_legend(reader.digital,image,box,glass))
    screen=reader.lcd_screen.locate(image) if reader.lcd_screen is not None else None
    if screen is None or screen.row is None or screen.confidence<.43 or reader.digital.display_ink is None:return prior
    views=observed_words(reader.digital,image,screen);joined=join_at_contact(views)
    if joined is None:return prior
    word,box,point=joined
    full=np.tile(image.shape[1::-1],2);region=box/full
    if intersection(region,screen.glass)<.91*area(region) or intersection(region,screen.row)<.55*min(area(region),area(screen.row)):return prior
    return publish(reader,image,prior,word,box,'complete_rectified_register',**screen.fields(),
                   decimal_point=(point/full[:2]).tolist(),decimal_method='shared_physical_contact',
                   edge_readings=sorted({v[0] for v in views}))
