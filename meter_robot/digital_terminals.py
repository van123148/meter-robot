"""Check visible selector and input labels when the screen glyph is missing or off the glass."""
import math
import re

import cv2
import numpy as np

from . import field_review as fr
from .measurement_units import live_reading
from .side_terminals import red_zones


def red_lead(bgr,center,r):
    """Require a filled red plug and a continuous red cable beyond the socket."""
    x,y=center
    m=np.array([[r/100,0,x-r*.51],[0,r/100,y+.07*r]])
    img=cv2.warpAffine(bgr,m,(102,157),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=1)
    red=red_zones(img)
    mask=np.uint8(red*(img[:,:,2]>111))
    dist=cv2.distanceTransform(mask,cv2.DIST_L2,5)
    core=dist[11:63,19:82]
    iy,ix=np.unravel_index(np.argmax(core),core.shape);iy+=11;ix+=19
    if dist[iy,ix]<12 or abs(ix-51)>31:return
    num,ids=cv2.connectedComponents(mask)
    m=ids==ids[iy,ix]
    if not m[iy:, :].any() or m[iy:iy+78].sum(1).min()<7:return
    if m[iy+61:iy+92].sum()<225:return
    return dict(radius_ratio=round(float(dist[iy,ix]/100),3),extension=float(m[iy:,:].any(1).mean()))


def black_lead(bgr,center,r):
    x,y=center
    m=np.array([[r/100,0,x-r*.70],[0,r/100,y+.07*r]])
    g=cv2.warpAffine(bgr,m,(140,150),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=1)
    gray=cv2.cvtColor(g,cv2.COLOR_BGR2GRAY)
    middle=gray[21:55,50:88]
    if np.median(middle)>80 or red_zones(g)[21:55,50:88].mean()>.1:return False
    # A wire has two near-parallel edges and usually a narrow highlight.
    edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),1),12,35)
    seg=cv2.HoughLinesP(edges,1,np.pi/90,17,minLineLength=33,maxLineGap=9)
    if seg is None:return False
    for x0,y0,x1,y1 in seg[:,0]:
        if abs(y1-y0)<23 or min(y0,y1)>80 or max(y0,y1)<89:continue
        if abs((x1-x0)/(y1-y0))>1.44:continue
        if abs(x0+(x1-x0)/(y1-y0)*(57-y0)-70)<34:return True
    return False


def paired_contacts(reader,image,knob,p):
    """Only resolve an explicit current jack. A housing colour alone is never a unit."""
    if reader._over_budget() or not (reader.root/'models/ocr/english_g2.pth').is_file():return
    r=knob['r']
    cx,cy=knob['mid'];h,w=image.shape[:2]
    if r<26 or (h-cy)<2.5*r:return
    origin=np.maximum([0,0],np.floor([cx-2.35*r,cy+1.82*r])).astype(int)
    x,y=origin
    view=image[y:int(cy+4.3*r),x:int(cx+2.35*r)]
    if view.size==0:return
    s=min(2.5,600/max(view.shape[:2]))
    view=cv2.resize(view,None,fx=s,fy=s,interpolation=2)
    scale=r*s
    if np.mean(red_zones(view))<.017:return
    votes=[]
    for tile in [view,255-cv2.cvtColor(view,cv2.COLOR_BGR2GRAY)]:
        if reader._over_budget():return
        items=reader.pointer.ocr.readtext(tile,detail=1,paragraph=False,allowlist='0123456789.mAVCOTMDµ',
                   min_size=5,canvas_size=640,mag_ratio=1.2)
        contacts=[];commons=[]
        for box,raw,score in items:
            label=raw.strip()
            point=np.mean(box,axis=0)
            if label.upper()=='COM' and score>.64:commons.append(point)
            m=re.fullmatch(r'([1-9][0-9O]{0,2})A',label)
            if not m or score<.40:continue
            maximum=int(m.group(1).replace("O","0"))
            if abs(p['value'])>maximum:continue
            lead=red_lead(view,point,scale)
            if not lead:continue
            contacts.append((maximum,point,box,lead))
        if len(contacts)!=1 or len(commons)!=1:return
        upper,point,box,lead=contacts[0]
        common=commons[0]
        if abs(common[1]-point[1])>.34*scale or not .57*scale<abs(common[0]-point[0])<3.4*scale:return
        if not black_lead(view,common,scale):return
        votes.append((upper,point,box,common,lead))
    if votes[0][0]!=votes[1][0] or np.linalg.norm(votes[0][1]-votes[1][1])>.13*scale:return
    upper,point,box,common,lead=votes[0]
    b=(np.asarray(box)/s+origin)/[w,h]
    rect=np.clip(np.r_[b.min(0),b.max(0)],0,1).tolist()
    return dict(rated_input=upper,positive=(point/s+origin)/[w,h],common=(common/s+origin)/[w,h],
        unit_bbox=rect,positive_lead=lead)


def misplaced_selector(image,p,found,bar,folder,expired):
    """Reject an OCR range from a circle centred below the real knob.

    Require the physical handle, predicted dial centre, printed range and a
    neighbouring decade sequence to agree before changing an existing unit.
    """
    if expired() or not bar or bar[2]<4 or not p.get('rotary_knob_bbox'):return
    x,y,r,b=np.asarray(p['rotary_knob_bbox'])*np.tile(image.shape[1::-1],2)
    radius=found['r']
    if radius<18 or min(r-x,b-y)<=0:return
    delta=np.linalg.norm(np.array([x+r,y+b])*.5-found['mid'])/radius
    if not .52<delta<1.68 or not .73<(r-x+b-y)/4/radius<2.15:return
    # The estimated centre and the two ends must still lie on the same device.
    pane=p['screen_bbox']
    if not pane[0]<found['mid'][0]/image.shape[1]<pane[2]:return
    neutral={k:v for k,v in p.items()if k not in (
        'unit','unit_source','unit_evidence','unit_bbox','unit_checks','quantity','measurements','rotary_knob_bbox')}
    q=fr.read_selector(image,neutral,folder,expired,located=found)
    detail=q.get('unit_checks')or{}
    if (expired() or not q.get('unit') or q['unit']==p.get('unit') or
        detail.get('ring_support',0)<6 or detail.get('neighboring_labels',0)<2 or
        detail.get('angle_error_deg',90)>5. or detail.get('inferred_decade',True) or
        detail.get('opposite_contrast',0)<.28):return
    vector=(np.asarray(detail['range_center'])-detail['center'])*image.shape[1::-1]
    if fr.selector.distance(np.degrees(bar[0]),fr.selector.angle(vector))>6.:return
    return dict(q,unit_checks=dict(detail,superseded_unit=p['unit'],superseded_source=p.get('unit_source'),
                                   center_offset_radii=round(float(delta),3),confirmed_handle=True))


def review(reader,image,p):
    if (p.get('kind')!='digital' or not live_reading(p) or not p.get('screen_bbox') or
        p.get('display_state') or p.get('channels') or p.get('alarm') or p.get('acceptance_passed') or
        p.get('active_range')or p.get('observed_unit') or p.get('station_id')or p.get('unit_conflict')
        or reader._over_budget()):return p
    from .register_context import coverage
    folder=reader.root/'models'
    if not (folder/fr.SELECT).is_file():return p
    if (p.get('unit') in ('V','mV') and p.get('unit_source')=='rotary_selector_scale'
        and not p.get('unit_evidence') and p.get('rotary_knob_bbox') and p.get('text')):
        from .dmm_rotary_unit import _detect_bar_and_tip
        from . import selector_index
        model=fr.landmarks.load(folder/fr.SELECT,'cpu')
        found=fr.selector.locate(model,image,p,reader._over_budget)
        if not found or reader._over_budget():return p
        bar=_detect_bar_and_tip(image,*found['mid'],found['r']/.92)
        current=selector_index.check(reader,image,p,found,bar,override=True)
        if current or reader._over_budget():return current or p
        return misplaced_selector(image,p,found,bar,folder,reader._over_budget) or p
    if p.get('unit'):
        if p.get('unit_evidence')=='visible_selector_and_decimal':
            from . import dense_selector
            return dense_selector.opposite_sector(reader,image,p) or p
        if p.get('unit_evidence')!='screen_row_and_symbol' or not p.get('unit_bbox'):return p
        pane=p['screen_bbox']
        if coverage(p['unit_bbox'],pane)>.1:return p
        neutral={k:v for k,v in p.items()if k not in ('unit','unit_source','unit_evidence','unit_bbox','unit_checks','measurements','quantity')}
        trial=fr.read_selector(image,neutral,folder,reader._over_budget)
        checks=trial.get('unit_checks')or{}
        if (not trial.get('unit') or trial['unit']==p['unit'] or checks.get('ring_support',0)<5
            or checks.get('opposite_contrast',0)<.65 or checks.get('angle_error_deg',90)>8.
            or checks.get('neighboring_labels',0)<1 or reader._over_budget()):return p
        trial['unit_checks'].update(off_screen_symbol=p['unit'],off_screen_box=p['unit_bbox'])
        return trial
    if not p.get("text") or not p.get('primary_row_bbox') or fr.selector.pose(image,p) is None:return p
    if image.shape[0]*(1-p['screen_bbox'][3])<.47*(p['screen_bbox'][2]-p['screen_bbox'][0])*image.shape[1]:return p
    model=fr.landmarks.load(folder/fr.SELECT,'cpu')
    found=fr.selector.locate(model,image,p,reader._over_budget)
    if not found or reader._over_budget():return p
    # A previous row reader may have returned immediately with a number
    # alone. Reuse the very same switch observation without loading it twice.
    selected=fr.read_selector(image,p,folder,reader._over_budget,located=found)
    checks=selected.get('unit_checks') or {}
    confirmed=(bool(selected.get('unit')) and checks.get('opposite_contrast',0)>.55 and
        checks.get('angle_error_deg',90)<6 and checks.get('ring_support',0)>=5 and
        checks.get('neighboring_labels',0)>0 and not checks.get('inferred_decade'))
    if confirmed and selected.get('unit') not in ('A','mA','µA'):return selected
    if not confirmed and not reader._over_budget():
        from . import stacked_selector
        split=stacked_selector.review(reader,image,p,found)
        if split and split.get("unit"):
            selected=split
            confirmed=True
            if split["unit"] not in ('A','mA','µA'):return split
    from .dmm_rotary_unit import _detect_bar_and_tip
    bar=_detect_bar_and_tip(image,*found['mid'],found['r']/.92)
    if not confirmed:
        from . import selector_index
        directed=selector_index.check(reader,image,p,found,bar)
        if directed and directed.get('unit'):return directed
        from . import dense_selector
        parallel=dense_selector.review(reader,image,p,found)
        if parallel:return parallel
        from . import socket_legend
        corroborated=socket_legend.current(reader,image,p,found,bar)
        if corroborated:return corroborated
    if not bar or bar[1]<1.48 or bar[2]<5:return selected if confirmed else p
    bearing=math.degrees(bar[0])
    # On a shared A/mA position use the wired label only when the switch is
    # in a printed current sector. Require the selected mark and neighbours.
    nearby=[w for w in found['words']if 1.0<w['radial']<1.96 and fr.selector.distance(w['angle'],bearing)<27.
        and w['support']>=4 and w['symbol_conf']>.58 and w['symbol_text']=='A']
    if len(nearby)<2 or min(fr.selector.distance(w['angle'],bearing)for w in nearby)>7:return selected if confirmed else p
    port=paired_contacts(reader,image,found,p)
    if not port or reader._over_budget():return selected if confirmed else p
    detail=dict(angle=round(bearing,2),current_marks=len(nearby),views=2,
        jack=(port['positive']).tolist(),common=port['common'].tolist(),rated_input=port['rated_input'],
        occupied=port['positive_lead'])
    return fr.publish_unit(p,'A','current_sector_and_wired_jack',port['unit_bbox'],detail)


def isolated_switch(reader,image,p,groups):
    """Associate a switch directly below a single window in a multi-instrument frame."""
    if reader._over_budget() or p.get('unit') or not live_reading(p) or p.get('display_state'):return p
    pose=fr.selector.pose(image,p)
    folder=reader.root/'models'
    if not pose or not (folder/fr.SELECT).is_file():return p
    bottom,down,ww,theta=pose
    if abs(theta)>34 or ww<85:return p
    across=np.array([down[1],-down[0]])
    wh=np.array(image.shape[1::-1])
    for group in groups:
        if group['panescore']<.38:continue
        d=np.mean(np.reshape(group['rect'],(2,2)),0)*wh-bottom
        if .12<d@down/ww<1.48 and abs(d@across/ww)<.7:return p
    model=fr.landmarks.load(folder/fr.SELECT,'cpu')
    found=fr.selector.locate(model,image,p,reader._over_budget)
    if not found or reader._over_budget():return p
    off=(found['mid']-bottom)/ww
    if abs(off@across)>.14 or not .34<off@down<1.05 or not .18<found['r']/ww<.45:return p
    from .dmm_rotary_unit import _detect_bar_and_tip
    from . import selector_index
    bar=_detect_bar_and_tip(image,*found['mid'],found['r']/.92)
    directed=selector_index.check(reader,image,p,found,bar)
    if directed and directed.get('unit'):return directed
    trial=fr.read_selector(image,p,folder,reader._over_budget,located=found)
    checks=trial.get("unit_checks") or {}
    if (trial.get('unit') and checks.get("ring_support",0)>=5 and checks.get("angle_error_deg",90)<5 and
        checks.get("neighboring_labels",0)>0 and checks.get("opposite_contrast",0)>.68 and not
        checks.get("inferred_decade") and not reader._over_budget()):return trial
    from . import dense_selector
    from . import socket_legend
    return (dense_selector.review(reader,image,p,found)
            or socket_legend.current(reader,image,p,found,bar) or p)
