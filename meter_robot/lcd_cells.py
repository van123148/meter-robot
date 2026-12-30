"""Two-scale LCD cell proposals and in-place reading on a rectified crop.

Four corners describe the visible numeric register, four more locate its
cell. The two are related by the measured homography, not a preset ratio.
"""
import math
from pathlib import Path
import cv2
import numpy as np

from . import emitting_rows as er, complete_glass as cg, register_context as reg
from . import screen_photometry as light
from .measurement_units import inspection_result

WEIGHT='lcd_cells.pt'

def angle(q):
    x,y=q[1]+q[2]-q[3]-q[0]
    return math.degrees(math.atan2(y,x))

def plausible(t):
    q=t['poly'];p=t['unit_quad']
    if p is None or not er.valid(p) or t['height']<10 or t['width']<25:return False
    ratio=t['width']/t['height']
    if not 1.04<ratio<5.75:return False
    if abs(angle(p)-angle(q))>16 or abs(angle(p))>61:return False
    frac=cv2.contourArea(q)/cv2.contourArea(p)
    return bool(.14<frac<1.05 and er.overlap(p,q)>=.78)

def locate(model,device,image,expired):
    """Reject print, buttons and other isolated responses to one resolution."""
    if model is None or expired():return []
    entries=[]
    for res in (576,896,1152):
        if expired():return []
        if res>900 and entries and not any(len(z)==1 and z[0]['conf']>.48 or z[0]["height"]<30 for z in entries):break
        for t in er.locate(model,image,device,res):
            if t['conf']<.39 or not plausible(t):continue
            other=next((g for g in entries if er.overlap(g[0]['poly'],t['poly'])>.60 and
                        er.overlap(g[0]['unit_quad'],t['unit_quad'])>.63),None)
            if other is None:entries.append([t])
            elif other[-1]['resolution']!=res:other.append(t)
    boxes=[]
    for g in entries:
        if len(g)<2 or max(x['conf']for x in g)<.63:continue
        mean=np.mean([x['conf']for x in g])
        if mean<.535:continue
        q=np.median([x['poly']for x in g],axis=0)
        p=np.median([x['unit_quad']for x in g],axis=0)
        wh=np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1)
        det=dict(poly=q,unit_quad=p,width=float(wh[::2].mean()),height=float(wh[1::2].mean()),
            conf=round(float(mean),4),support=len(g),angle=round(angle(p),3))
        if not plausible(det):continue
        boxes.append(det)
    return sorted(boxes,key=lambda t:-t["conf"])

def axis_shape(q):
    h=(q[1]+q[2]-q[0]-q[3])*.5
    v=(q[2]+q[3]-q[0]-q[1])*.5
    return h,v

def rectified(image,det,mode=0):
    cell=det['unit_quad']
    row=det['poly']
    a,b=axis_shape(cell);c,d=axis_shape(row)
    u=a+.5*c
    if mode==1:u=c
    phi=np.arctan2(u[1],u[0])
    f=np.array([np.cos(phi),np.sin(phi)])
    n=np.array([-f[1],f[0]])
    size=78./max(6.,float(d@n))
    if mode==2:
        w=int(np.clip(round(np.linalg.norm(c)*size),95,421))
        m=cv2.getPerspectiveTransform(row,np.float32([[0,0],[w,0],[w,78],[0,78]]))
        m=np.array([[1.,0,396-w/2],[0,1,219.],[0,0,1.]])@m
    else:
        mat=np.stack((f,n))*size
        m=np.eye(3)
        m[:2]=np.column_stack((mat,np.array([396.,258.])-mat@row.mean(0)))
    def mapped(q):return cv2.perspectiveTransform(q[None],m)[0]
    x,y=mapped(cell),mapped(row)
    if not (np.isfinite(x).all()and np.isfinite(y).all()):return
    def bbox(v,vec=None):
        if vec is None:return np.r_[v.min(0),v.max(0)]
        center=v.mean(0)
        aa,bb=axis_shape(v)
        return np.r_[center-.5*np.array([aa[0],bb[1]]),center+.5*np.array([aa[0],bb[1]])]
    rb=bbox(y,True)
    pb=bbox(x,True)
    pb[:2]=np.minimum(pb[:2],rb[:2]-[4.,2.])
    pb[2:]=np.maximum(pb[2:],rb[2:]+[4.,2.])
    if min(np.r_[pb[:2],np.array([792,516])-pb[2:]])<0:return
    if min(np.diff(rb.reshape(2,2),axis=0)[0])<44:return
    tile=cv2.warpPerspective(image,m,(792,516),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    group=dict(rect=(pb/[792,516,792,516]).tolist(),panescore=det['conf'],rowscore=det['conf'],
         boxes=[(pb,det['conf'],True),(rb,det['conf'],False)])
    return tile,group,np.linalg.inv(m)


def box_map(rect,inv,tile,source):
    x,y,r,b=np.multiply(rect,np.tile(tile.shape[1::-1],2))
    q=np.float32([[x,y],[r,y],[r,b],[x,b]])
    poly=cv2.perspectiveTransform(q[None],inv)[0]
    if not np.isfinite(poly).all():return
    box=er.bounds(poly,source.shape[1::-1])
    if box[2]>box[0]and box[3]>box[1]:return box

def raised_legend(tile, geom, h, sign):
    """Verify the centerline is empty and the raised mark has uneven stroke edges."""
    points,f,n,pitch,_=geom
    dx,dy=(sign-points[0])@f/pitch,(sign-points[0])@n/h
    if not -1.76<dx<-.55 or not -.37<dy<-.135 or not .44<pitch/h<.96:return False
    u=np.linspace(-.37,.37,63)
    v=np.linspace(-.49,.24,74)
    pos=np.float32(points[0]+f*(dx+u)[None,:,None]*pitch+n*v[:,None,None]*h)
    if (pos<0).any() or np.any(pos>=np.array(tile.shape[1::-1])-1):return False
    image=cv2.remap(cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY),pos,None,cv2.INTER_LINEAR)
    mark=image[np.abs(v-dy)<.079]
    blank=image[np.abs(v)<.049]
    bg=np.percentile(image,76)
    dark=np.percentile(mark,10)
    if bg-dark<27 or np.percentile(blank,8)<bg-.29*(bg-dark):return False
    # A horizontal stroke that fills its bounding rectangle is still a
    # possible real sign. Keep that case unresolved.
    mask=np.uint8(mark<bg-.56*(bg-dark))
    cols=np.where(mask.max(0))[0]
    if len(cols)<10 or cols.min()<2 or cols.max()>=mask.shape[1]-2:return False
    core=mask[:,cols.min():cols.max()+1]
    width=core.shape[1]
    baseline=np.count_nonzero(core,axis=0)
    return bool(.22*mask.shape[1]<width<.87*mask.shape[1] and
                np.std(baseline[2:-2])>1.3 and core.mean()<.74)


def separate_caption(tile,z,glass,geom,letter):
    if not letter or letter[2].get("small") or z["marks"]<.8*z["count"]:return
    if not z['text'].startswith('-') or z['text']!=glass['text']:return
    if z['dominance']>.86 or glass['dominance']>.88 or glass['hits']<9:return
    unsigned=z['text'][1:]
    if '.' not in unsigned or not cg.punctuation(tile,glass,geom):return
    for votes in [glass["alternatives"],z["alternatives"]]:
        if not any(t==unsigned and w>.13*votes[0][1]for t,w in votes):return
        if any(t.lstrip('-')!=unsigned and w>.08*votes[0][1] for t,w in votes):return
    if not raised_legend(tile,geom,z["height"],glass['sign']):return
    from . import segment_check as seg
    states=[seg.choose(seg.observe(tile,geom,z['height'],i))for i in range(len(geom[0]))]
    if ''.join(x or '?'for x in states)!=reg.body(unsigned):return
    if abs(z['angle']-geom[-1])>4. or min(glass['quality'])<.88:return
    return unsigned


def cross_check(tile,group,detail,glass,geom,checker,device,expired,unit,letter=None):
    """Return the visible text only with independently corroborated punctuation."""
    from . import segment_check as seg
    z=detail.get("summary")
    if not z or not geom or expired():return
    text=z['text']
    digits=reg.body(text)
    whole=glass['text']
    if (not 3<=len(digits)<=6 or '.'not in text or text.endswith('.') or z['count']<9
        or z['quality']<.698 or z['bottom']<.42 or abs(z['angle'])>13 or abs(geom[-1])>12
        or not reg.within(z['box'],group['rect'])):return
    if len(digits)!=len(geom[0]) or z['minuses'] and not text.startswith('-'):return
    if not reg.within(cg.ink_box(tile,glass,geom),group["rect"]):return
    if abs(z['angle']-geom[-1])>5.6 or glass["hits"]<6:return
    same=text==whole
    ink=cg.punctuation(tile,glass,geom)
    evidence=dict(point=bool(ink),whole=whole,matching_views=glass["hits"])
    if not ink:
        if (not same or glass['dominance']<.94 or glass["hits"]<12 or z['marks']<.72*z['count']
            or z['dominance']<.92 or min(glass['quality'])<.91):return
    elif z["marks"]<3 or z['marks']<.18*z["count"]:return
    if text.startswith("-"):
        if (not same or detail['signed']<.53 or z["minuses"]<.70*z['count'] or z["dominance"]<.80
            or not cg.short_bar(tile,glass,geom,checker,device,expired)):return
        evidence["signed"]=True
    if same:
        if (z['dominance']<.77 or glass["hits"]<10 or glass["dominance"]<.81 or min(glass['quality'])<.87):return
        if z["marks"]<.54*z["count"]:
            if not ink or z['dominance']<.94 or not (unit or letter):return
            states=[seg.choose(seg.observe(tile,geom,z['height'],i))for i in range(len(digits))]
            if ''.join(x or '?'for x in states)!=digits:return
            evidence['all_segments']=digits
    elif whole=="-"+text:
        # The abbreviation at the left of some displays is close to a dash.
        # Require a displaced glyph and a second, large, matching instrument
        # legend below the pane. A real minus on the midline must survive.
        if not letter or letter[2]['small'] or z["marks"]<.80*z["count"] or z["dominance"]<.43:return
        if any(t.lstrip('-')!=text and v>.13*z["alternatives"][0][1]for t,v in z["alternatives"]):return
        states=[seg.choose(seg.observe(tile,geom,z['height'],i))for i in range(len(digits))]
        if ''.join(x or '?'for x in states)!=digits:return
        dy=float((glass["sign"]-geom[0][0])@geom[2]/z["height"])
        if abs(dy)<.132 or abs(dy)>.36 or not any(t==text for t,_ in glass['alternatives']):return
        if detail['signed']>.2 or not ink or min(glass['quality'])<.88:return
        evidence['off_axis_glyph']=round(dy,4)
    elif text[:-1]==whole[:-1] and text[-1]!=whole[-1]:
        if (not unit or unit["matches"]<7 or unit["prob"]<.85 or z['dominance']<.42
                or z["marks"]<.38*z["count"] or not ink):return
        if min(glass['quality'])>.855 and glass['dominance']>.86:return
        states=[seg.choose(seg.observe(tile,geom,z['height']*s)) for s in (.94,1.,1.06)]
        if states.count(text[-1])<2 or any(x and x!=text[-1]for x in states):return
        evidence['last_digit_segments']=states
    else:return
    return evidence

def read_one(reader,image,det,pair,net,expired,mode=0):
    from . import cell_legends
    local=rectified(image,det,mode)
    if not local or expired():return
    tile,group,inv=local
    glass=cg.consensus(net,tile,group['rect'],'cpu',0.)
    if (not glass or glass['hits']<6 or '.' not in glass['text'] or
        not 3<=len(reg.body(glass['text']))<=6 or expired()):return
    geom=cg.axes(glass)
    if not geom:return
    z,views=light.analyze(tile,group['boxes'],pair,reader.device,expired)
    if not z or expired() or z["count"]<9 or z["quality"]<.69:return
    unit=reg.sc.unit_evidence(z,light.neutral())
    if unit and not reg.within(unit['box'],group['rect']):unit=None
    if not unit:unit=cell_legends.near_row(z,group)
    letter=None
    if not unit:
        letter=cell_legends.check_nearby(image,inv,group['boxes'][0][0],reader.root/'models',expired)
    signed=reg.sc.signed_ink(tile,[v for v in views if v.get("checked_text")==z['text']])
    detail=dict(summary=z,signed=signed)
    proof=cross_check(tile,group,detail,glass,geom,pair[1],reader.device,expired,unit,letter)
    if not proof and not expired() and not unit:
        corrected=separate_caption(tile,z,glass,geom,letter)
        if corrected and reg.within(z['box'],group['rect']) and z["bottom"]>=.55:
            proof=dict(raised_legend=True,point=True,whole=glass['text'],matching_views=glass['hits'])
            z=dict(z,text=corrected,minuses=0)
            signed=0.
    if not proof or expired():return
    box=z["box"]
    if z["text"].startswith("-") or z["text"].startswith("."):
        box=reg.sc.union([box,cg.ink_box(tile,glass,geom)])
    b=box_map(box,inv,tile,image)
    if not b:return
    if unit:
        ub=box_map(unit["box"],inv,tile,image)
        unit=dict(unit,box=ub) if ub else None
    # Keep only original camera coordinates in the result (including the
    # unit and the display's normalized measurement record).
    pane=er.bounds(det['unit_quad'],image.shape[1::-1])
    if not reg.within(b,pane):return
    primary=dict(z,box=b,angle=round(det['angle']+z['angle'],2))
    q=reg.sc.refresh(light.neutral(),primary,signed,unit,complete_margin=True)
    if not q or q.get('value') is None:return
    q.update(screen_bbox=pane,screen_confidence=det['conf'],read_path='rectified_lcd_cell',
             displays_found=1,object_detection='lcd_cell_and_digits')
    q["screen_review"].update(dominance=round(z["dominance"],4),independent_check=proof,
                   cell_detections=det['support'],rectification=mode)
    if letter:
        q=reg.fr.publish_unit(q,letter[0],"associated_face_letter",letter[1],letter[2])
    return inspection_result(q)


def search(reader,image,existing=()):
    from .instrument_scene import same,location
    expired=reader._over_budget
    model=getattr(reader,'cell_detector',None)
    if model is None or expired():return []
    path=reader.root/'models'/cg.WEIGHT
    if not path.is_file():return []
    detections=locate(model,reader.device,image,expired)[:8]
    if not detections or expired():return []
    pair=reg.networks(reader)
    if not pair or expired():return []
    net=cg.dl.load(path,'cpu')
    found=[]
    for t in detections:
        if expired():return []
        rect=er.bounds(t['poly'],image.shape[1::-1])
        if any(same(location(q),rect)and (q.get('unit')or q.get('kind')!='digital')for q in existing):continue
        if any(same(location(q),rect) for q in found):continue
        trials=[]
        for view in (0,1,2):
            if expired():return []
            q=read_one(reader,image,t,pair,net,expired,view)
            if q:
                trials.append(q)
                if len(trials)==2 and all(x.get("unit")for x in trials):break
            if view==0 and not trials and t['conf']<.58:break
        if len(trials)<2 or len({v['text'] for v in trials})!=1:continue
        units={q["unit"] for q in trials if q.get("unit")}
        if len(units)>1:continue
        chosen=max(trials,key=lambda x:(bool(x.get("unit")),x["screen_review"]["dominance"]))
        chosen['screen_review']['matching_rectifications']=len(trials)
        if chosen.get('unit_evidence')=='associated_face_letter':
            # A lower label must not pass through another physical row.
            ub=np.array(chosen["unit_bbox"]).reshape(2,2).mean(0)
            xy=np.mean(t['poly'],axis=0)/image.shape[1::-1]
            d=ub-xy
            near=False
            for d2 in detections:
                if d2 is t:continue
                other=np.mean(d2['poly'],axis=0)/image.shape[1::-1]
                along=(other-xy)@d/max(1.e-9,d@d)
                if .24<along<1.10 and np.linalg.norm(other-xy-along*d)<.41*np.linalg.norm(d):near=True
            if near:continue
        found.append(chosen)
    return found

def complementary(reader,image,prior):
    """Only rescue failed, unconfigured detections, never replace a known measurement."""
    if not isinstance(prior,dict) or reader._over_budget():return prior
    if prior.get("status")!="unreadable" or prior.get("value") is not None:return prior
    if prior.get('kind')not in ('unknown','digital','pointer')or prior.get("selected_channel")is not None:return prior
    if any(prior.get(k)for k in ("channels","instruments","unit","target_face","text","unit_conflict",
        "observed_unit","value_bounds","display_state","state","alarm","configured_range","active_range",
        "requested_quantity","requested_quantities","station_id","ambiguous_scale","acceptance_passed",
        "ambiguous_target","scale_selection_uncertain","active_terminal")):return prior
    if prior.get("reason") in ("multiple_displays","displayed_setting_or_stored_value",
        "unverified_terminal_range","requested_quantity_not_visible","multiple_matching_measurements"):return prior
    found=search(reader,image)
    if len(found)!=1 or reader._over_budget():return prior
    candidate=found[0]
    if not candidate.get('unit') or candidate['screen_confidence']<.63:return prior
    if prior.get("kind")=="pointer" and candidate["screen_review"]["dominance"]<.82:return prior
    return dict(candidate,previous_reason=prior.get('reason'),previous_family=prior.get('kind'))
