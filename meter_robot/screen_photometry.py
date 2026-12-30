"""Resolve dark negative LCDs, low-contrast signs and split SI symbols in actual display coordinates."""
import math

import cv2
import numpy as np

from . import register_context as reg, display_symbols as sc
from .measurement_units import live_reading


def analyze(image,boxes,pair,device,expired):
    if not boxes or expired():return None,[]
    views=sc.read_views(pair[0],image,device,boxes,expired)
    if not views or expired():return None,[]
    sc.verify(pair[1],image,views,device,expired)
    if expired():return None,[]
    return sc.summarize(views),views


def neutral():
    return dict(kind='digital',value=None,unit=None,status='unreadable',reason='display_not_found')


def tiny_display(p,z,unit):
    return (len(reg.body(z['text']))==2 and '.'in z['text']and z['marks']>=.80*z['count']
        and not p.get('value')and unit and unit['matches']>=8 and unit['prob']>.88
        and z['count']>=13 and z['quality']>.68 and z['bottom']>.50 and z['dominance']>.9)


def blue_channel(image):
    b,g,r=cv2.split(image)
    return cv2.cvtColor(cv2.addWeighted(cv2.subtract(b,r),2.2,g,.18,-15),cv2.COLOR_GRAY2BGR)


def illuminated(image,rect):
    if not rect:return False
    l,t,r,b=np.rint(np.clip(rect,0,1)*np.tile(image.shape[1::-1],2)).astype(int)
    if min(b-t,r-l)<18:return False
    sub=image[t:b,l:r]
    step=max(1,max(sub.shape[:2])//300)
    sub=sub[::step,::step]
    sky=uint_blue(sub)
    return .021<sky.mean()<.64 and np.percentile(sub[:,:,1],45)<119


def uint_blue(a):
    return (cv2.subtract(a[:,:,0],a[:,:,2])>32)&(a[:,:,0]>63)


def prefix_with_base(z):
    """Separated m + A or m + V must geometrically contain the smaller bare unit."""
    for u in z['units']:
        symbol=u['recognized_unit']
        if (symbol not in ('mA','µA','mV','µV') or u['matches']<6 or u['prob']<.91 or
            u['matches']<.81*u['n']or not .45<abs(u['dy'])<.92):continue
        for v in z['units']:
            if (v['recognized_unit']!=symbol[-1] or v['matches']<5 or v['prob']<.88
                or abs(v['dy']-u['dy'])>.17 or reg.coverage(v['box'],u['box'])<.65):continue
            a,b=u['box'],v['box']
            if a[0]+.42*(a[2]-a[0])<b[0] and b[2]-b[0]<.66*(a[2]-a[0]):return u


def color_read(reader,image,p,groups):
    """Cross-check the same string in colour and on a dark background, including integers."""
    if p.get('kind')!='digital' or not live_reading(p) or not p.get('text') or not p.get('bbox'):return
    screen=p.get('screen_bbox')
    # Reject a spurious LED row spanning the casing; an ordinary localized
    # LED read remains authoritative unless a real LCD is observed.
    b=p['bbox'];size=(b[2]-b[0])*(b[3]-b[1])
    device=reader.device;expired=reader._over_budget
    suspect=(not screen and size>.32 and not p.get('unit')and len(reg.body(p['text']))<=2)
    if not (screen or suspect)or not illuminated(image,screen or b) or expired():return
    if len([g for g in groups if g['panescore']>.55 and g['rowscore']>.3])>1:return
    pair=reg.networks(reader)
    if not pair:return
    boxes=sc.scenes(image,p)+sc.scenes(image,{},reader.lcd_screen,expired)
    original,_=analyze(image,boxes,pair,device,expired)
    if (not original or original["count"]<7 or original["quality"]<.69 or original["dominance"]<.46
        or not 3<=len(reg.body(original['text']))<=7 or not illuminated(image,original['box'])
        or original['text']==p['text'] or original['text'].startswith('-') or p['text'].startswith('-')):return
    if not suspect:
        if not reg.within(original['box'],screen):return
        if not (original['text'].startswith(p['text']) or original['text'].endswith(p['text'])):return
        if len(original['text'])!=len(p['text'])+1:return
    h,w=image.shape[:2]
    if max(w,h)>2400:return
    separated=blue_channel(image)
    color_boxes=boxes+sc.scenes(separated,{},reader.lcd_screen,expired)
    z,_=analyze(separated,color_boxes,pair,device,expired)
    if (not z or z['text']!=original['text'] or z['dominance']<.89 or z['count']<13 or z['quality']<.72
        or z['bottom']<.52 or reg.coverage(z['box'],original['box'])<.82 or expired()):return
    if '.' in z['text']:
        if original['marks']<.5*original['count'] or z['marks']<.5*z['count']:return
    elif any('.'in a and reg.body(a)==z['text'] for a,b in original['alternatives']+z['alternatives']):return
    u=sc.unit_evidence(original,{})
    if suspect:
        u=prefix_with_base(original)
        second=prefix_with_base(z)
        if not u or not second or u['recognized_unit']!=second['recognized_unit']:return
        if reg.coverage(u['box'],second['box'])<.76:return
        screen=sc.union([u['box'],z['box']])
        l,t,r,b=screen;m=np.array([r-l,b-t])*.18
        screen=np.clip(np.r_[np.array([l,t])-m,np.array([r,b])+m],0,1).tolist()
    elif not u or u['matches']<6 or (p.get('unit')and p['unit']!=u['recognized_unit']) or not reg.within(u['box'],screen):
        return
    z['chroma_confirmed']=True
    out=sc.refresh(p,z,0.,u,complete_margin=True)
    return dict(out,read_path="emitting_screen_context",screen_bbox=screen,displays_found=1,
                color_review=dict(native_votes=original['count'],blue_votes=z['count'],
                separated_prefix=bool(suspect),previous=p['text']))


def glass_over_keys(reader,image,p):
    """Printed legends on buttons under a handheld display may look like LED zeros."""
    channels=p.get('channels')or[]
    if (p.get('kind')!='digital'or p.get('status')!='multi_display'or p.get('read_path')!='led_panel'
        or not 2<=len(channels)<=6 or p.get('value')is not None or
        any(x.get('unit')or len(reg.body(x.get('text')))>1 or x.get('display_state')or not x.get('bbox') for x in channels)):return p
    expired=reader._over_budget
    groups=reg.pane_groups(image,reader.lcd_screen,expired)
    groups=[g for g in groups if g['rowscore']>.51 and g['panescore']>.68]
    if len(groups)!=1:return p
    rect=groups[0]['rect']
    if any(q['bbox'][1]<rect[3] or (q['bbox'][3]-q['bbox'][1])>.45*(rect[3]-rect[1])
        or not rect[0]<np.mean(q['bbox'][::2])<rect[2] for q in channels):return p
    pair=reg.networks(reader)
    if not pair:return p
    q=reg.read_pane(reader,image,neutral(),groups[0],pair)
    if (not q or not q.get('unit') or len(reg.body(q.get('text')))<3 or q['screen_review']['dominance']<.86
        or q['screen_review']['consistent']<12 or (q.get('unit_checks')or{}).get('matched_crops',0)<7 or expired()):return p
    return dict(q,previous_detection='isolated_key_legends',ignored_legends=[c['bbox']for c in channels])


def sign_ink(image,center,size,angle):
    mat=cv2.getRotationMatrix2D(tuple(center),angle,28/size[0])
    mat[:,2]+=[33-center[0],24-center[1]]
    tile=cv2.warpAffine(image,mat,(66,48),flags=cv2.INTER_CUBIC,borderMode=1)
    g=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY).astype('f')
    profile=g[:,25:41].mean(1)
    level=np.minimum(np.median(profile[3:12]),np.median(profile[37:45]))
    stroke=profile[18:31].min()
    mid=18+int(profile[18:31].argmin())
    pixels=np.mean(g[mid-1:mid+2],axis=0)
    sides=min(np.median(pixels[9:15]),np.median(pixels[51:58]))
    return float(level-stroke),float(sides-stroke)


def low_contrast_sign(image,p,z,views,pane,boxes=None,pair=None,device="cpu",expired=lambda:False):
    """Verify a weak minus as a separate horizontal stroke on the original glass."""
    if (not live_reading(p)or p.get('value',0)<=0 or not p.get('unit') or p.get("text")!=z['text']
        or z['text'].startswith(('+','-')) or z['dominance']<.85 or z['count']<13 or z['quality']<.74
        or abs(z['angle'])>10 or z['bottom']<.55 or not reg.within(z['box'],pane)):return
    rows=[v for v in views if v.get('checked_text')==z['text']]
    signs=[q['sign']for q in rows if q.get('sign') and q['sign'].get('symbol')=='-'
          and q['sign'].get('matches',0)>=2 and q['sign'].get('support',0)>.29 and q['sign'].get('ac',1)<.05]
    if len(signs)<max(7,.41*len(rows)) or sum(q.get('sign')is not None for q in rows)<.9*len(rows):return
    size=np.median([q['size']for q in signs],0)
    coords=np.array([q['xy']for q in signs]);mid=np.median(coords,0)
    if np.max(np.std(coords,axis=0))>.1*size[0]or not .15<size[0]/z['height']<.36 or not 1.9<size[0]/size[1]<5:return
    w,h=image.shape[1::-1]
    rect=(np.r_[mid-size*.5,mid+size*.5]/[w,h,w,h]).tolist()
    if (not reg.within(rect,pane) or rect[2]>z['box'][0]+size[0]*.18/w
        or (z['box'][0]-rect[0])*w>.65*z['height']):return
    # Dashes on bright printed trim or an AC legend are not active LCD segments.
    peak,contrast=sign_ink(image,mid,size,z['angle'])
    if not (13<peak and contrast>10 and max(peak,contrast)<56):return
    u=sc.unit_evidence(z,{})
    if not u or u['recognized_unit']!=p['unit'] or u['matches']<8:return
    extra=0
    if len(signs)<max(9,.59*len(rows)):
        if not boxes or not pair or expired() or z['dominance']<.90 or peak<16 or contrast<13:return
        # LED ghosts and printed AC labels can be intermittent in multiple
        # crops. Require the same minus and digits after local re-lighting.
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        local=cv2.GaussianBlur(gray.astype('f'),(0,0),max(3,min(image.shape[:2])*.029))
        enhanced=np.uint8(np.clip((gray-local)*3+150,0,255))
        trial,visible=analyze(cv2.cvtColor(enhanced,cv2.COLOR_GRAY2BGR),boxes,pair,device,expired)
        if (not trial or trial['text'].lstrip('-')!=z['text'] or trial['dominance']<.77 or
            trial['count']<10 or expired()):return
        for row in visible:
            q=row.get('sign')or{}
            if (row.get('checked_text')==trial['text'] and q.get('symbol')=='-' and
                q.get('matches',0)>=2 and q.get('support',0)>.34 and q.get('ac',1)<.05 and
                np.linalg.norm(np.asarray(q['xy'])-mid)<.17*size[0]):extra+=1
        if extra<max(9,trial['count']*.82):return
    z=dict(z,text='-'+z['text'],minuses=len(signs),box=sc.union([rect,z['box']]))
    out=sc.refresh(p,z,peak/255.,u,complete_margin=True)
    return dict(out,read_path='verified_dim_minus',sign_check=dict(box=rect,views=len(signs),enhanced_views=extra,
                vertical_contrast=round(peak,2),edge_contrast=round(contrast,2)))


def faint_unit(image,z,pane,boxes,pair,device,expired):
    """For tiny inline units on a slanted display, require a second optical observation."""
    if (z["count"]<18 or z["dominance"]<.82 or max(image.shape[:2])>2000 or expired()):return
    def valid(u):
        return (u["recognized_unit"]in ("A","V","mA","mV","µA","µV") and
            u["matches"]>=2 and u["n"]>=8 and u["prob"]>.36 and u["verify"]>.74 and
            abs(u["dy"])<.4 and .30<u["edge"]<.90 and reg.within(u["box"],pane)
            and u["box"][0]>z['box'][2]-.004)
    opts=[u for u in z['units']if valid(u)]
    if len(opts)!=1:return
    u=opts[0]
    if any(v['recognized_unit']!=u['recognized_unit'] and v['rank']>.38*u['rank'] and
            abs(v["dy"])<.5 and v['matches']>=2 for v in z['units']):return
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    local=cv2.GaussianBlur(gray.astype("f"),(0,0),max(3,min(image.shape[:2])*.029))
    enhance=np.uint8(np.clip((gray-local)*3+150,0,255))
    alt,_=analyze(cv2.cvtColor(enhance,cv2.COLOR_GRAY2BGR),boxes,pair,device,expired)
    if not alt or alt["text"]!=z["text"] or alt["dominance"]<.79 or alt["count"]<15:return
    agree=[v for v in alt['units'] if valid(v)]
    if len(agree)!=1:return
    v=agree[0]
    if (v['recognized_unit']==u['recognized_unit'] and v['matches']>=4 and v['prob']>.45 and
        v['verify']>.85 and reg.coverage(v['box'],u['box'])>.59):
        return dict(u,relit=True)




def contrast_consensus(image,p,group,boxes,pair,z,views,signed,device,expired):
    """Distinguish dormant segments from ink by varying the local black point.
    A faint bar alone cannot turn a positive value into a negative one. For
    a rejected pane, compare only transcriptions supported by the original.
    """
    if (p.get('kind')!='digital' or p.get('value')is not None or p.get('unit')or p.get("observed_unit")
        or group["panescore"]<.51 or group["rowscore"]<.42 or abs(z["angle"])>12 or z["valid"]<11 or
        z["quality"]<.7 or not 3<=len(reg.body(z["text"]))<=6 or "."not in z["text"]
        or not reg.within(z["box"],group['rect']) or expired()):return
    if z["dominance"]>=.6 and z["marks"]>=.5*z["count"]:return
    h,w=image.shape[:2]
    l,t,r,b=np.rint(np.array(group["rect"])*[w,h,w,h]).astype(int)
    if min(b-t,r-l)<25 or max(b-t,r-l)>660 or h*w>4_000_000:return
    gray=cv2.cvtColor(image[t:b,l:r],cv2.COLOR_BGR2GRAY)
    lo,dark,mid,bg,high=np.percentile(gray,[2,6,16,50,91])
    if mid-dark<10 or not (dark+31<bg<201 and bg-dark<131 and high-bg<63):return
    source=[v for v in views if v.get('checked_text')and '.'in v['checked_text'] and reg.coverage(v['bbox'],z["box"])>.76]
    if len(source)<9:return
    # A broad, relatively stable digit row with one weak decimal calls for
    # gentle contrast. Ghost-filled '8' runs need the darker core instead.
    faint_point=z["dominance"]>=.7 and z['count']>=11
    if faint_point:
        if z['marks']<2 or z["bottom"]<.54:return
        settings=[(6,30),(9,30),(12,20)]
    else:
        if z["dominance"]>.53 or len(z["alternatives"])<3:return
        settings=[(2,20),(6,10),(6,20),(9,10)]
    candidates=[]
    for percentile,width in settings:
        if expired():return
        black=np.percentile(gray,percentile)
        lut=np.uint8(np.clip((np.arange(256)-black)*(180/width)+28,0,255))
        # Keep context consistent within the affine sampling margin while
        # leaving every other display untouched.
        pad=max(6,(b-t)//2)
        roi=np.s_[max(0,t-pad):b+pad,max(0,l-pad):r+pad]
        copy=image.copy()
        copy[roi]=cv2.cvtColor(cv2.LUT(cv2.cvtColor(image[roi],cv2.COLOR_BGR2GRAY),lut),cv2.COLOR_GRAY2BGR)
        alt,_=analyze(copy,boxes,pair,device,expired)
        del copy
        if not alt or alt["dominance"]<.80 or alt["count"]<9 or alt["marks"]<.8*alt["count"] or alt["quality"]<.72:
            continue
        if (reg.coverage(alt["box"],z["box"])<.78 or not reg.within(alt['box'],group['rect'])
            or not 3<=len(reg.body(alt['text']))<=6 or '.'not in alt["text"]):return
        candidates.append(alt)
    if len(candidates)<3 or len({q['text']for q in candidates})!=1:return
    best=max(candidates,key=lambda q:q['quality']*q['count'])
    txt=best["text"]
    native=[v for v in source if v['checked_text'].lstrip('+-')==txt.lstrip('+-')]
    if len(native)<2:return
    if faint_point:
        if txt!=z['text'] or (txt.startswith('-') and (signed<.58 or z['minuses']<.76*z['count'])):return
    else:
        # Negative signs confirmed as dark as the active bars must survive
        # binarisation. Never drop a confirmed sign for a cleaner number.
        if z['text'].startswith('-') and not txt.startswith('-'):
            if signed>.57:return
            minus=[v["sign"] for v in views if v.get("sign")and v["sign"].get("symbol")=="-"]
            if len(minus)<9:return
            x,y=np.median([m["xy"]for m in minus],0)
            half=max(2,round(np.median([m["size"][0]for m in minus])*.35))
            x,y=int(round(x))-l,int(round(y))-t
            if not (half<=x<gray.shape[1]-half and 2<=y<gray.shape[0]-2):return
            dash=gray[y-2:y+3,x-half:x+half+1]
            if np.percentile(dash,10)<dark+.33*(bg-dark):return
        elif txt.startswith('-') and signed<.62:return
    best["pane_consensus"]=True
    out=sc.refresh(p,best,signed,None,complete_margin=True)
    if out is p:return
    out["screen_review"].update(row_detector=round(float(group['rowscore']),4),
        dominance=round(float(best["dominance"]),4),black_levels=len(candidates),native_votes=len(native),
        weak_decimal=faint_point)
    return dict(out,read_path="segment_intensity_consensus",screen_bbox=group['rect'],
        screen_confidence=round(float(group["panescore"]),4),displays_found=1)



def _edge_symbol(z,pane):
    """Only one isolated annunciator may explain the primary row."""
    options=[]
    for u in z["units"]:
        if u['recognized_unit'] not in ("V","mV","A","mA","µA","µV") or not reg.within(u["box"],pane):
            continue
        inline=(abs(u["dy"])<.38 and .30<u["edge"]<.90 and u['box'][0]>=z['box'][2]-.004 and
            u["matches"]>=2 and u["n"]>=8 and u["prob"]>.36 and u["verify"]>.65)
        below=(.48<u['dy']<.72 and -1.55<u['edge']<-.28 and
            u["matches"]>=8 and u["matches"]>=.85*u["n"] and u["prob"]>.91 and u["verify"]>.94)
        if not inline and not below:continue
        # In particular do not silently turn a weak mV mark into V.
        if any(v['recognized_unit']!=u['recognized_unit'] and v['matches']>=2 and
                abs(v['dy']-u['dy'])<.36 and (v['rank']>=.60*u['rank'] or
                v["prob"]>.60 or v["matches"]>.54*u["matches"]) for v in z['units']):continue
        options.append(u)
    if len(options)==1:return options[0]


def oblique_symbol(reader,image,p):
    """Resolve rotated edge marks using normal and high-pass views *before* resampling."""
    if (p.get('unit') or not live_reading(p) or p.get('kind')!='digital' or not p.get('text')
        or not p.get('screen_bbox') or not p.get('primary_row_bbox') or p.get('displays_found',1) not in (1,None)
        or any(p.get(t) for t in ('unit_conflict','unit_source','channels','display_state','observed_unit',
            'active_range','station_id','alarm','acceptance_passed','configured_range','requested_quantity'))
        or max(image.shape[:2])>2600 or reader._over_budget()):return p
    x,y,u,v=p['screen_bbox'];h,w=image.shape[:2]
    angle=(p.get('screen_review') or {}).get('deskew_deg',0)
    if not angle and (u-x)*w>1.16*(v-y)*h:return p
    pair=reg.networks(reader)
    if not pair or reader.lcd_screen is None:return p
    for theta in ([angle] if angle else (60,-60,90,-90)):
        if reader._over_budget():return p
        img,inv=reg.rotated(image,theta)
        groups=reg.pane_groups(img,reader.lcd_screen,reader._over_budget)
        for g in groups[:2]:
            if g['panescore']<.49 or g['rowscore']<.28:continue
            pane=reg.reproject(g["rect"],inv,img.shape,image.shape)
            if min(reg.coverage(pane,p["screen_bbox"]),reg.coverage(p["screen_bbox"],pane))<.61:continue
            result=[]
            for mode in range(2):
                if reader._over_budget():return p
                if mode:
                    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                    local=cv2.GaussianBlur(gray.astype('f'),(0,0),max(3,min(h,w)*.029))
                    enhance=np.uint8(np.clip((gray-local)*3+150,0,255))
                    img,_=reg.rotated(cv2.cvtColor(enhance,cv2.COLOR_GRAY2BGR),theta)
                # Locate again in the enhanced image so a clipped symbol is
                # not lost twice to the same slightly short bounding box.
                gl=reg.pane_groups(img,reader.lcd_screen,reader._over_budget) if mode else [g]
                group=next((a for a in gl if min(reg.coverage(a['rect'],g['rect']),
                    reg.coverage(g['rect'],a['rect']))>.78),None)
                if not group:break
                z,_=analyze(img,group["boxes"],pair,reader.device,reader._over_budget)
                if (not z or z["text"]!=p["text"] or z["dominance"]<.81 or z['count']<15
                    or abs(z['angle'])>17 or z['quality']<.64):break
                row=reg.reproject(z['box'],inv,img.shape,image.shape)
                if min(reg.coverage(row,p['primary_row_bbox']),reg.coverage(p['primary_row_bbox'],row))<.56:break
                mark=_edge_symbol(z,group['rect'])
                if not mark:break
                result.append(mark)
            if len(result)!=2:continue
            a,b=result
            if (a['recognized_unit']!=b['recognized_unit'] or b['matches']<4 or b['prob']<.445 or b['verify']<.84
                or min(reg.coverage(a['box'],b['box']),reg.coverage(b['box'],a['box']))<.53):continue
            rect=reg.reproject(a["box"],inv,img.shape,image.shape)
            if not reg.within(rect,p['screen_bbox']):continue
            return reg.fr.publish_unit(p,a['recognized_unit'],'rotated_screen_symbol',rect,
                dict(orientation=theta,matches=[a['matches'],b['matches']],views=[a["n"],b["n"]]))
    return p
