"""Read the complete LCD twice, from glass-aligned pixels and from a row.

This model receives only the full visible glass and no prior readout. Digits,
minus, decimal position and digit count are learned separately. Its spatial
heads allow checking the predicted punctuation in the original photograph.
"""
from collections import Counter
import math
import cv2
import numpy as np

from . import dial_landmarks as dl
from . import register_context as reg
from .dmm_rotary_unit import estimate_lcd_tilt_deg
from .measurement_units import inspection_result, live_reading

WEIGHT='complete_glass.torchscript'
N,H=192,80


def planes(img,rect,theta=None):
    """Keep a patch's inverse map so punctuation is checked in the source image."""
    if not reg.within(rect,[0.,0.,1.,1.]):return
    rows,cols=img.shape[:2]
    l,t,r,b=np.asarray(rect)*[cols,rows,cols,rows]
    center=np.array([(l+r)*.5,(t+b)*.5])
    w,h=(r-l),(b-t)
    if min(w,h)<14 or max(w,h)<40:return
    if theta is None:theta=estimate_lcd_tilt_deg(img,rect)
    phi=np.radians(theta)
    c,s=abs(math.cos(phi)),abs(math.sin(phi))
    if c<s:w,h=h,w;c,s=s,c
    if s>.06 and w>h:
        w0=max(.74*w,(w*c-h*s)/max(.06,c*c-s*s))
        h0=np.clip((h*c-w*s)/max(.06,c*c-s*s),.27*w0,.80*w0)
    else:w0=w;h0=h
    if not 1.12<=w0/h0<=5.6:return
    for scale,dy,dx,rot,enh in [
        (1.,0,0,0,False),(1.06,0,0,0,False),(.94,0,0,0,False),
        (1.02,.042,0,2,False),(1.04,-.05,0,-2,False),
        (.97,.032,.025,0,False),(.967,-.03,-.023,0,False),
        (1.04,.039,0,0,True),(.96,0,0,0,True),(1.,0,0,0,True),
        (1.02,0,0,0,False),(1.08,.077,0,0,False),
        (.962,-.032,.016,1,True),(1.045,.037,-.014,-1,True)]:
        ww,hh=scale*w0,scale*h0
        if scale==1.02 and dy==0:hh*=1.13
        if scale==1.08:hh*=1.09
        angle=np.radians(theta+rot)
        xaxis=np.array([np.cos(angle),np.sin(angle)])
        yaxis=np.array([-xaxis[1],xaxis[0]])
        mat=np.stack((ww*xaxis/N,hh*yaxis/H,center+ww*(dx-.5)*xaxis+hh*(dy-.5)*yaxis),axis=1)
        clip=cv2.warpAffine(img,mat,(N,H),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        gray=cv2.cvtColor(clip,cv2.COLOR_BGR2GRAY)
        if enh:
            gray=cv2.createCLAHE(clipLimit=2.4,tileGridSize=(6,3)).apply(gray)
        yield gray,mat,enh,float(theta)


def decode(model,patches,device):
    import torch
    arr=torch.from_numpy(np.stack([z[0] for z in patches])).to(device)
    with torch.inference_mode():
        y,sign,dot,number,spatial=[q.float().softmax(-1).cpu().numpy()for q in model(arr[:,None].float()/255)]
    anchor=np.mgrid[:10,:24].reshape(2,-1).T[:,::-1]*8+4.
    out=[]
    for i,(_,mat,enh,theta)in enumerate(patches):
        n=int(number[i].argmax());p=int(dot[i].argmax());m=int(sign[i].argmax())
        d=y[i].argmax(-1);word=''.join(str(c) for c in d[:n])
        if not n or p>n or (d[:n]==10).any() or (d[n:]!=10).any():continue
        if p:word=word[:p-1]+'.'+word[p-1:]
        if m:word='-'+word
        points=(spatial[i]@anchor)@mat[:,:2].T+mat[:,2]
        certainty=[float(y[i,:n].max(1).min()),float(sign[i,m]),float(dot[i,p]),float(number[i,n])]
        out.append(dict(text=word,centers=points[:n],sign=points[6],point=points[7],
                    n=n,idx=p,minus=bool(m),prob=certainty,weight=np.prod(certainty),theta=theta,enh=enh))
    return out


def consensus(net,image,rect,device='cpu',theta=None,debug=None):
    patches=list(planes(image,rect,theta))
    if not patches:return
    obs=decode(net,patches,device)
    if not obs:return
    mass=Counter()
    for v in obs:mass[v['text']]+=v['weight']
    if debug is not None:debug.update(votes=mass,obs=obs)
    word,score=mass.most_common(1)[0]
    hits=[q for q in obs if q['text']==word]
    def med(k):return np.median([z[k]for z in hits],axis=0)
    xy=med('centers')
    theta=hits[0]['theta']
    ang=np.deg2rad(theta)
    proj=np.array([np.cos(ang),np.sin(ang)])
    along=xy@proj
    if len(xy)>1 and np.min(np.diff(along))<1.:return
    return dict(text=word,score=float(score),dominance=float(score/max(1.e-9,mass.total())),
        hits=len(hits),original=sum(not v['enh']for v in hits),views=len(patches),
        centers=xy,sign=med('sign'),point=med('point'),angle=theta,
        quality=med('prob'),spread=np.median(np.std([z['centers']for z in hits],axis=0),axis=0),
        alternatives=mass.most_common(3))




def axes(z):
    """Pitch is measured between aligned digits. A 1 lights only the right-hand side."""
    centers=np.asarray(z['centers'],float)
    if len(centers)<2:return
    phi=np.deg2rad(z['angle'])
    forward=np.asarray([np.cos(phi),np.sin(phi)])
    normal=np.array([-forward[1],forward[0]])
    xs=centers@forward;ys=centers@normal
    spans=np.diff(xs)
    narrow=np.array([ch=='1'for ch in reg.body(z['text'])],float)
    pitch=np.median(spans/(1.+.25*np.diff(narrow)))
    if pitch<4 or min(spans)<.38*pitch or max(spans)>2.*pitch:return
    delta=math.atan2(ys[-1]-ys[0],xs[-1]-xs[0])
    if abs(delta)>.42:return
    phi+=delta
    forward=np.array([np.cos(phi),np.sin(phi)])
    normal=np.array([-forward[1],forward[0]])
    return centers,forward,normal,float(pitch),math.degrees(phi)


def ink_box(image,z,geom):
    locs,dx,dy,pitch,angle=geom
    points=np.concatenate([locs + (x*dx+y*dy)*pitch for x in [-.34,.34] for y in [-.75,.75]])
    if z['text'].startswith('-'):
        points=np.vstack((points,z['sign']-dx*.25*pitch,z['sign']+dx*.25*pitch))
    if '.' in z['text']:
        points=np.vstack((points,z['point']))
    xy=points/image.shape[1::-1]
    return np.clip(np.r_[xy.min(0),xy.max(0)],0.,1.).tolist()


def symbol_patch(image,center,geom):
    locs,dx,dy,pitch,angle=geom
    size=64
    grid=np.stack((dx*pitch/size,dy*pitch/size,center-pitch*(dx*.75+dy*.625)),axis=1)
    return cv2.cvtColor(cv2.warpAffine(image,grid,(96,80),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE),cv2.COLOR_BGR2GRAY).astype('f')


def short_bar(image,z,geom,checker,device,expired,diagnostic=None):
    """A minus is a filled horizontal segment. Reject AC, DC, ~ and diode symbols."""
    locs,dx,dy,pitch,angle=geom
    center=np.asarray(z['sign'])
    if not .35<(locs[0]-center)@dx/pitch<2.15 or abs((locs[0]-center)@dy/pitch)>.43:return
    gray=symbol_patch(image,center,geom)
    pen=gray[17:64,21:76]
    low,high=np.percentile(pen,[4,83])
    if high-low<9:return
    # Compare line geometry at two thresholds. AC crests have nearly the
    # same width as a minus but a different centerline and fill fraction.
    choices=[]
    for polarity in (1,-1):
        clip=gray if polarity==1 else 255-gray
        bg=np.median(clip[10:70,17:79])
        fg=np.percentile(clip[23:57,28:68],3)
        if bg-fg<10:continue
        for frac in (.26,.41,.57,.69):
            mask=np.uint8(clip<fg+(bg-fg)*frac)
            _,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
            for j,(x,y,w,h,area)in enumerate(stats[1:],1):
                if not 13<=w<=57 or not 3<=h<=22 or not 1.5<w/h<7.:continue
                cx,cy=centers[j]
                if abs(cx-48)>.34*w or abs(cy-40)>11 or x<2 or x+w>94:continue
                bar=labels[y:y+h,x:x+w]==j
                fill=area/(w*h)
                if fill<.65 or not bar[:,w//5:-w//5].sum(axis=0).min()>=.32*h:continue
                xx=slice(x+w//4,x+w-w//4)
                above=clip[max(0,y-6):y-1,xx];below=clip[y+h+1:y+h+6,xx]
                ink=np.median(clip[y+h//4:y+h-h//4,xx])
                contrast=min(np.median(above),np.median(below))-ink
                if contrast<10 or contrast<.57*(bg-fg):continue
                pos=center+pitch*((cx-48)*dx+(cy-40)*dy)/64
                choices.append((float(fill),float(contrast),pos,float(w),float(h),polarity))
    if len(choices)<2 or expired():return
    fill,contrast,pos,width,height,polarity=max(choices,key=lambda c:c[0])
    from .annunciators import dc_symbol
    if dc_symbol(image,pos,geom,contrast,polarity):
        if diagnostic is not None:diagnostic['dc_symbol']=True
        return
    if sum(np.linalg.norm(c[2]-pos)<.09*pitch and c[5]==polarity for c in choices)<2:return
    # Independent classifier operates on four crops, including the immediate
    # surroundings of the candidate mark.
    trials=[dict(angle=angle,words=[],sign=dict(xy=pos,size=pitch*np.array([width,height])*scale/64))
               for scale in (.82,1.,1.15)]
    reg.sc.verify(checker,image,trials,device,expired)
    hits=[v['sign']for v in trials if reg.sc.verified_sign(v)]
    if len(hits)<2 or expired():return
    patches=[symbol_patch(image,c,geom)for c in locs]
    dynamic=max(np.ptp(np.percentile(a[8:73,28:69],[7,91]))for a in patches)
    if contrast<.37*dynamic:return
    return dict(xy=pos.tolist(),contrast=round(contrast,2),fill=round(fill,3),
                shape_matches=len(hits),angle=angle,ratio=round(width/height,3))


def punctuation(image,z,geom):
    """Check the marked gap below the row against local background, with no decimal prior."""
    locs,dx,dy,pitch,angle=geom
    if '.'not in z['text']:return
    index=len(reg.body(z['text'].split('.')[0]))
    point=np.asarray(z['point'])
    if index>=len(locs):return
    rel=(locs[index]-point)@dx/pitch
    down=(point-locs[index])@dy/pitch
    if not .10<rel<1.21 or not .31<down<1.24:return
    if index>0 and (point-locs[index-1])@dx<-.15*pitch:return
    g=symbol_patch(image,point,geom)
    low,high=np.percentile(g,[5,84])
    if high-low<10:return
    best=None
    for pol in [1,-1]:
        gray=g if pol==1 else 255-g
        bg=np.percentile(gray[23:61,30:67],66)
        fg=np.percentile(gray[28:53,36:61],4)
        if bg-fg<8:continue
        for frac in (.38,.58):
            _,_,stats,centers=cv2.connectedComponentsWithStats(np.uint8(gray<fg+(bg-fg)*frac))
            for j,(x,y,w,h,area)in enumerate(stats[1:],1):
                cx,cy=centers[j]
                if abs(cx-48)>10 or abs(cy-40)>10 or min(h,w)<3 or max(w,h)>24 or w>2.*h or h>2.1*w:continue
                if area<.54*w*h or area<12:continue
                pt=point+((cx-48)*dx+(cy-40)*dy)*(pitch/64)
                score=abs(cx-48)+abs(cy-40)
                if best is None or score<best[0]:best=(score,pt,area,w,h)
    if best is None:return
    score,pt,area,w,h=best
    return dict(xy=pt.tolist(),index=index,offset=round(score/64,3),ink=round(float(area)/4096,4))




def angles(image,rect):
    """For a tall LCD the two upright rotations are hypotheses, not class labels."""
    w,h=(np.asarray(rect[2:])-rect[:2])*image.shape[1::-1]
    if w>h:return [None]
    if w<.47*h:
        # Estimate the angle of the long bezel using the sideways view.
        b=[rect[1],1-rect[2],rect[3],1-rect[0]]
        tilt=estimate_lcd_tilt_deg(cv2.rotate(image,cv2.ROTATE_90_COUNTERCLOCKWISE),b)
        return [90+tilt,-90+tilt] if abs(tilt)<3 else [90+tilt,-90+tilt,90,-90]
    return [60,-60,90,-90]


def local_alignment(image,rect,prior,geom):
    centers,dx,dy,pitch,theta=geom
    wh=np.array(image.shape[1::-1])
    loc=prior.get("primary_row_bbox") or prior.get("bbox")
    if not loc:return True
    l,t,r,b=loc
    if reg.coverage(loc,rect)<.68:return False
    corners=np.array([[l,t],[r,t],[l,b],[r,b]])*wh
    middle=(corners.mean(0)-centers.mean(0))
    # The old row must overlap the new string and its baseline.
    return bool(abs(middle@dy)<.65*pitch and abs(middle@dx)<1.32*pitch)


def glyphs_agree(z,detail,require_sign=False):
    if not detail:return False
    q=detail.get('summary')
    if not q or q['count']<8 or q['dominance']<.64 or q['quality']<.70:return False
    if q['text'].lstrip('-')!=z['text'].lstrip('-'):return False
    if require_sign and (q['text']!=z['text'] or q['minuses']<.68*q['count'] or detail['signed']<.43):return False
    return '.' not in z['text'] or q['marks']>=.54*q['count']


def late_segment(image,z,geom):
    """If 8/9 differ only in a partially saturated stroke, do not invent the last digit."""
    if not z['text'].endswith(('8','9')):return True
    locs,dx,dy,pitch,theta=geom
    tile=symbol_patch(image,locs[-1]+.31*dy*pitch,geom)
    # Highly specular pixels on the lower-left bar make the decision ambiguous.
    patch=tile[28:66,15:47]
    return bool((patch>=240).mean()<.026 or np.median(tile)>195)


def attempt(reader,img,p,rect,quality,pair,detail=None):
    """Verify an extension or a dropped separator using a second optical path."""
    from . import field_review as fr
    path=reader.root/'models'/WEIGHT
    if not path.is_file() or quality<.51 or reader._over_budget():return
    if not reg.permitted(p) or p.get('kind')!='digital':return
    old=p.get('text')or''
    if old.startswith('+') or p.get('displays_found',1) not in (1,None,0):return
    if not old and (not p.get('primary_row_bbox')or not reg.within(p['primary_row_bbox'],rect)):return
    model=dl.load(path,'cpu')
    verified=[]
    for theta in angles(img,rect):
        if reader._over_budget():return
        z=consensus(model,img,rect,'cpu',theta)
        if (not z or len(reg.body(z['text']))<3 or z['score']<7.5 or z['original']<7 or z['dominance']<.79 or
                np.min(z['quality'])<.84):continue
        geom=axes(z)
        if geom is None or not local_alignment(img,rect,p,geom):continue
        box=ink_box(img,z,geom)
        if reg.coverage(box,rect)<.73:continue
        verified.append((z,geom,box))
    if not verified or reader._over_budget():return
    z,geom,box=max(verified,key=lambda item:item[0]['score'])
    if any(q['text']!=z['text'] and q['score']>z['score']*.81 for q,_,_ in verified):return
    word=z['text'];new=reg.body(word);prev=reg.body(old)
    if word==old:return
    if '.' in old and '.'not in word:return
    # Already validated rows and active-range readings have a higher priority.
    if p.get("unit_evidence") in ('current_sector_and_wired_jack',) or p.get('unit_conflict'):return
    if p.get("screen_review") and p['screen_review'].get('consistent',0)>=12 and not glyphs_agree(z,detail):return
    sign_changed=word.startswith('-')!=old.startswith('-')
    cross=glyphs_agree(z,detail)
    trusted=z['hits']>=12 and z['score']>10.0 and z['dominance']>.88 and min(z['quality'])>.944
    if (abs(geom[-1])>48 and min(z['quality'])>.89 and z['score']>11 and z['dominance']>.95 and
        z['hits']>=13 and word.startswith('-') and '.'in word and sign_changed):
        trusted=True
    if not trusted and not cross:return
    if prev and new!=prev:
        if prev not in new or len(new)>len(prev)+1:
            if not (abs(geom[-1])>47 and trusted and quality>.66 and len(new)>len(prev)):return
        elif old and '.' in old and old.lstrip('-')not in word:return
        if not cross and new.startswith(prev) and not late_segment(img,z,geom):return
    if not prev:
        if (not trusted or len(new)<3 or '.'not in word or quality<.63 or
            not p.get('primary_row_bbox') or not p.get('primary_row_confidence')):return
    if prev and prev==new and '.'in old and '.'in word and not sign_changed:
        if not cross:return
    point=punctuation(img,z,geom)
    if '.'in word and ('.'not in old or prev!=new) and not point and not cross:
        # Some black LCDs meet the lower edge of the glass. A dot below the
        # leading digit can join the bezel. Verify at least two independent
        # rows with the same visible gap before accepting it.
        q=(detail or {}).get('summary')or{}
        if (not trusted or prev or not any(t.lstrip('-')==word.lstrip('-')for t,_ in q.get("alternatives",[]))
                or q.get("marks",0)<3 or not word.endswith(q.get("text",'?'))):return
        point=dict(method='partial_row_and_full_glass')
    bar=None
    if sign_changed or (not prev and word.startswith('-')):
        if word.startswith('-'):
            diagnostic={}
            bar=short_bar(img,z,geom,pair[1],reader.device,reader._over_budget,diagnostic)
            if diagnostic.get("dc_symbol"):return
            if not bar and glyphs_agree(z,detail,True):
                bar=dict(method='symbol_network_and_independent_ink')
            if not bar:return
        else:
            if not (trusted and old[1:]==word and cross and detail['summary']['dominance']>.80
                    and detail['summary']['count']>=14 and not p.get("screen_review")):return
            if short_bar(img,z,geom,pair[1],reader.device,reader._over_budget):return
            bar=dict(method='no_active_stroke_in_two_readers')
    if reader._over_budget():return
    # Do not retain a guessed range/suffix derived from the wrong decimal point.
    changed_gap=(old.lstrip('-')!=word.lstrip('-'))
    reset_unit=(p.get('unit_source')=='rotary_selector_scale' or
                p.get('unit_evidence')=='visible_selector_and_decimal') and changed_gap
    original=dict(p,unit=None)if reset_unit else p
    mark=dict(text=word,angle=round(geom[-1],2),box=box,count=z['hits'],valid=z['views'],
        marks=z['hits'] if '.'in word else 0,minuses=z['hits']if word.startswith('-')else 0)
    unit=detail.get('unit') if detail and cross and not original.get('unit')else None
    if not unit and not original.get('unit') and cross:
        unit=reg.upper_unit(detail['summary'],rect)
    result=reg.sc.refresh(original,mark,0.,unit,complete_margin=True)
    if not result or result.get('text')!=word or result is original:return
    review=result['screen_review']
    review.update(dominance=round(float(z['dominance']),4),second_symbol_read=cross,
        relative_quality=[round(float(v),4)for v in z['quality']],
        sign_check=bar,decimal_check=point,rotation_degrees=round(float(geom[-1]),2))
    result.update(screen_bbox=rect,screen_confidence=round(float(quality),4),
                  read_path='complete_glass_alignment',displays_found=1,
                  original_method=p.get('read_path'),decimal_method='full_display_alignment')
    if not result.get("unit")and not reader._over_budget():
        result=fr.read_selector(img,result,reader.root/'models',reader._over_budget)
    return inspection_result(result)


def review(reader,img,p,groups,pair,details):
    if p.get('kind')!='digital' or not reg.permitted(p) or reader._over_budget():return p
    pane=p.get('screen_bbox')
    if not pane:return p
    q=next((i for i,g in enumerate(groups)if reg.coverage(g['rect'],pane)>.71 and
        reg.coverage(pane,g['rect'])>.71),None)
    info=details.get(q)if q is not None else None
    result=attempt(reader,img,p,pane,p.get('screen_confidence')or 0,pair,info)
    return result if result and not reader._over_budget() else p
