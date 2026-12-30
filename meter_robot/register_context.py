"""Read an LCD with its visible margins. The digit proposal may omit -1 or a final digit."""
import math
import re
from pathlib import Path

import cv2
import numpy as np

from . import display_symbols as sc
from . import field_review as fr
from .measurement_units import UNIT_QUANTITY, inspection_result, live_reading


def intersection(a,b):
    return max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))

def coverage(a,b):
    return intersection(a,b)/max(1.e-12,(a[2]-a[0])*(a[3]-a[1]))

def within(box,pane):
    return coverage(box,pane)>.85

def body(text):
    return re.sub('[^0-9]','',text or '')

def rotated(image,deg):
    """Keep the complete image and enough border to read a slanted glass."""
    h,w=image.shape[:2]
    mag=min(1.,1600/max(w,h))
    rot=cv2.getRotationMatrix2D((w/2,h/2),deg,mag)
    size=np.abs(rot[:,:2])@[w,h]
    rot[:,2]+=(size-[w,h])*.5
    out=cv2.warpAffine(image,rot,tuple(np.rint(size).astype(int)),borderValue=(137,137,137))
    return out,cv2.invertAffineTransform(rot)

def reproject(box,inv,old_shape,new_shape):
    l,t,r,b=np.array(box)*np.tile(old_shape[1::-1],2)
    q=np.array([[l,t],[r,t],[l,b],[r,b]])@inv[:,:2].T+inv[:,2]
    return np.clip(np.r_[q.min(0),q.max(0)]/np.tile(new_shape[1::-1],2),0.,1.).tolist()


def pane_groups(image,locator,expired,extra=None):
    if locator is None or expired():return []
    wh=np.tile(image.shape[1::-1],2)
    base=sc.scenes(image,{},locator,expired) if extra is None else extra
    panes=sorted([(b,c)for b,c,t in base if t and c>=.32],key=lambda v:-v[1])
    out=[]
    for pane,c in panes:
        rect=(np.asarray(pane)/wh).tolist()
        if any(coverage(rect,x['rect'])>.58 or coverage(x['rect'],rect)>.58 for x in out):continue
        rows=[(q,prob,False)for q,prob,t in base if not t and coverage(q,pane)>.75]
        out.append(dict(rect=rect,panescore=c,rowscore=max((x[1]for x in rows),default=0.),
            boxes=[(pane,c,True)]+rows))
    return out


def permitted(p):
    if p.get('status')not in ('candidate','unreadable') or p.get('kind')not in ('digital','unknown','pointer'):return False
    if any(p.get(k) for k in ('acceptance_passed','confidence_calibrated','alarm','state','display_state','channels',
            'observed_unit','requested_quantity','requested_quantities','station_id','value_bounds','ambiguous_scale',
            'active_range','unit_conflict','ambiguous_target','scale_selection_uncertain','configured_range','instruments')):return False
    if p.get('selected_channel')is not None or p.get('reason') in ('multiple_displays','multiple_dials',
            'multiple_matching_measurements','displayed_setting_or_stored_value','requested_quantity_not_visible'):return False
    if p.get('status')=='unreadable':
        return p.get('value') is None and not p.get('unit') and not p.get('target_face')
    if p.get('kind')!='digital' or not live_reading(p) or not p.get('text') or not p.get('bbox'):return False
    if 'led' in (p.get('read_path') or '').lower() or p.get('read_path')in ('complete_emitting_register','matrix_screen_ocr','graphical_live_register'):
        return False
    return bool(p.get('screen_bbox')or p.get('primary_row_bbox')or p.get('read_path')=='direct')


def consistent(p,z,signed,unit,group):
    """Only extend a known string at its physical ends. Never change arbitrary digits."""
    if not z or z['count']<8 or z['quality']<.701 or z['bottom']<.45 or z['dominance']<.724:return False
    txt=z['text'];new=body(txt)
    if not 3<=len(new)<=7 or not within(z['box'],group['rect']) or abs(z['angle'])>40:return False
    if not re.fullmatch(r'-?(?:\d+(?:\.\d+)?|\.\d+)',txt):return False
    if txt.startswith('-') and (z['minuses']<.69*z['count'] or signed<.44):return False
    if '.'in txt:
        if z['marks']<.48*z['count']:return False
    elif z['dominance']<.88 or any('.'in s and body(s)==new for s,v in z['alternatives'][1:]):
        return False
    if p.get('value')is None:
        if group['panescore']<.39:return False
        if unit and unit.get('matches',0)>=4 and unit['prob']>.73:
            return group['rowscore']>.38 or z['count']>=10
        return (z['count']>=13 and z['dominance']>.82 and z['quality']>.738 and z['bottom']>.52
            and group['panescore']>.53 and group['rowscore']>.39 and z['marks']>.68*z['count'])
    if p.get('kind')!='digital' or p.get('displays_found',1) not in (None,1):return False
    old=p.get('text')or'';prev=body(old)
    if not prev or old==txt or old.startswith('+') or (old.startswith('-') and not txt.startswith('-')):return False
    first=p.get('primary_row_bbox')or p.get('bbox')
    if not first or coverage(first,z['box'])<.50 or not within(first,group['rect']):return False
    if not (new.startswith(prev) or new.endswith(prev)):return False
    # One additional digit, a visible decimal at a previously missing gap or a minus.
    if not (len(prev)<=len(new)<=len(prev)+1 and len(prev)>=2):return False
    if '.' in old:
        if '.' not in txt:return False
        if old.lstrip('-') not in txt.lstrip('-'):return False
    if prev==new and '.' not in txt and not txt.startswith('-'):return False
    if not unit and group['rowscore']<.35:return False
    if z['count']<11 or z['bottom']<.50 or z['quality']<.73 or z['dominance']<.78:return False
    if '.'in txt and z['marks']<.66*z['count']:return False
    if prev==new and '.'not in old and '.'in txt and not unit:
        return bool(z['count']>=16 and z['dominance']>.92 and z['marks']>.86*z['count'])
    if new.endswith(prev) and new!=prev and not unit and not txt.startswith('-') and not new.startswith(('0','1')):
        return False
    return True


def upper_unit(z,pane):
    """Verify an annunciator above the primary row, common on low-height LCDs."""
    choices=[]
    for u in z.get('units',()):
        text=u["recognized_unit"]
        if (text not in ('V','A','mV','mA','µA','µV') or not within(u['box'],pane) or
                not -.85<u['dy']<-.48 or not -1.4<u['edge']<.33):continue
        if (u['matches']<7 or u['matches']<.82*u['n'] or u['verify']<.92 or u['prob']<.87 or
            u['peak']<.245 or u['rank']<3.2 or z['count']<13 or z['dominance']<.74):continue
        if any(t['recognized_unit']!=text and (t['matches']>=3 or t['n']>=5 and t['prob']>.44)
               for t in z['units']):continue
        choices.append(u)
    if len(choices)==1:return choices[0]


def marginal_unit(z,pane,p):
    # Corroborate only a complete inline glyph, never a legend below the glass.
    if p.get('unit') or p.get('observed_unit'):return
    opts=[]
    for u in z['units']:
        if (u['recognized_unit'] not in ('A','V','mA','µA','mV','µV','°C') or not within(u['box'],pane)
            or abs(u['dy'])>.42 or not .265<u['edge']<1.11 or u['box'][0]<z['box'][2]-.005):continue
        if (u['matches']>=3 and u['n']==u['matches'] and u['prob']>=.69 and u['verify']>=.72
              and u['peak']>=.20 and z['count']>=14 and z['dominance']>=.79):
            opts.append(u)
    if len(opts)==1:
        u=opts[0]
        if any(v['recognized_unit']!=u['recognized_unit'] and v['rank']>u['rank']*.55 and abs(v['dy'])<.45
            and v['matches']>=2 for v in z['units']):return
        return u


def screen_answer(image,p,group,net,check,device,expired,detail=None):
    from . import screen_photometry as light
    boxes=list(group['boxes']);pane=group['rect'];shape=image.shape
    for b,prob,t in sc.scenes(image,p):
        if within(b/np.tile(shape[1::-1],2),pane):boxes.append((b,prob,t))
    if expired():return
    views=sc.read_views(net,image,device,boxes,expired)
    if not views or expired():return
    sc.verify(check,image,views,device,expired)
    if expired():return
    z=sc.summarize(views)
    if not z:return
    signed=sc.signed_ink(image,[v for v in views if v.get("checked_text")==z['text']])
    unit=sc.unit_evidence(z,p)
    if unit and not within(unit['box'],pane):unit=None
    if detail is not None:detail.update(summary=z,unit=unit,signed=signed)
    sign=light.low_contrast_sign(image,p,z,views,pane,boxes,(net,check),device,expired)
    if sign:return sign
    if not consistent(p,z,signed,unit,group) and not (
            p.get("value")is None and within(z["box"],pane) and abs(z["angle"])<24
            and not z["text"].startswith("-") and light.tiny_display(p,z,unit)):
        if not unit:
            return light.contrast_consensus(image,p,group,boxes,(net,check),z,views,signed,device,expired)
        return
    if not unit:unit=marginal_unit(z,pane,p)
    if not unit and not p.get('unit'):
        unit=light.faint_unit(image,z,pane,boxes,(net,check),device,expired)
    if z['text'].startswith('-'):
        signs=[q['sign']for q in views if sc.verified_sign(q)and q.get('checked_text')==z['text']]
        if not signs:return
        center=np.median([q['xy']for q in signs],axis=0)
        size=.5*np.median([q['size']for q in signs],axis=0)
        mark=(np.r_[center-size,center+size]/np.tile(shape[1::-1],2)).tolist()
        if not within(mark,pane):return
        z['box']=sc.union([z['box'],mark])
    z['pane_consensus']=True
    answer=sc.refresh(p,z,signed,unit,complete_margin=True)
    if answer is p or answer.get('text')!=z['text']:return
    answer.update(screen_bbox=pane,screen_confidence=round(float(group['panescore']),4),displays_found=1,
            read_path='complete_screen_context')
    answer['screen_review']['row_detector']=round(float(group['rowscore']),4)
    answer['screen_review']['dominance']=round(float(z['dominance']),4)
    if unit and unit.get("relit"):answer["unit_checks"]["contrast_confirmed"]=True
    return answer


def networks(reader):
    folder=reader.root/'models'
    names=(folder/fr.GLASS,folder/fr.SYMBOL)
    if not all(x.is_file()for x in names):return
    return tuple(fr.landmarks.load(x,reader.device) for x in names)


def read_pane(reader,image,p,group,pair,orient=0,detail=None):
    expired=reader._over_budget
    result=screen_answer(image,p,group,*pair,reader.device,expired,detail=detail)
    if not result or expired():return
    if not result.get('unit') and not p.get('unit')and not orient:
        result=fr.read_selector(image,result,reader.root/'models',expired)
    return result


def oblique(reader,image,prior,pair,locator):
    """Confirm the same display on a near-horizontal baseline after a diagonal rotation."""
    choices=[]
    for theta in (60,-60,30,-30):
        if reader._over_budget():return
        a,inv=rotated(image,theta)
        groups=pane_groups(a,locator,reader._over_budget)
        if len([g for g in groups if g['panescore']>.55 and g['rowscore']>.4])>1:return
        for group in groups[:1]:
            if group['panescore']<.50 or group['rowscore']<.355:continue
            result=read_pane(reader,a,prior,group,pair,theta)
            if result is None or abs(result['rotation_deg'])>22:continue
            for k in ['bbox','primary_row_bbox','screen_bbox','unit_bbox']:
                if result.get(k):result[k]=reproject(result[k],inv,a.shape,image.shape)
            result['rotation_deg']+=theta
            review=result['screen_review']
            review['deskew_deg']=theta
            choices.append((review['dominance']*group['panescore']*group['rowscore'],result))
            if group['panescore']>.76 and group['rowscore']>.67 and review['dominance']>.83 and review['consistent']>=14:
                return inspection_result(result)
    if len(choices)>1 and len({p['text']for _,p in choices})==1:
        return inspection_result(max(choices,key=lambda x:x[0])[1])


def review(reader,image,p,kind):
    from . import screen_photometry as light
    if kind not in (None,'auto','digital') or reader._over_budget():return p
    # The selector itself looks like a dial. A printed unit on a rejected
    # switch must not suppress an independent, complete LCD above it.
    knob_only=(p.get('kind')=='pointer' and p.get('value') is None and
        p.get('status')=='unreadable' and p.get('observed_unit') and
        not p.get('target_face') and p.get('reason')=='Need one isolated dial' and
        not (p.get('localization')or{}).get('pose_boxes') and
        len((p.get('localization')or{}).get('face_boxes',[]))==1)
    allowed=permitted(dict(p,observed_unit=None) if knob_only else p)
    if knob_only and not allowed:return p
    if not allowed and not (p.get("read_path")=="led_row_color_ctc" and permitted(dict(p,read_path='direct'))):return p
    pair=networks(reader)
    if not pair or reader._over_budget():return p
    locator=reader.lcd_screen
    if locator is None:return p
    base=sc.scenes(image,{},locator,reader._over_budget)
    if (p.get("screen_confidence") or 0)>=.55 and p.get("screen_bbox"):
        for b,c,t in sc.scenes(image,p):
            if not any(t==tag and coverage(b,a)>.72 and coverage(a,b)>.72 for a,_,tag in base):
                base.append((b,c,t))
    groups=pane_groups(image,locator,reader._over_budget,extra=base)
    if knob_only:
        candidates=[g for g in groups if g['panescore']>.65 and g['rowscore']>.55]
        if len(candidates)!=1:return p
        g=candidates[0]
        l,t,r,b=g['rect'];left,top,right,bottom=p['localization']['face_boxes'][0]
        if (b>top+.022 or not t<top<bottom or abs(left+right-l-r)>.32*(r-l)
            or not .48<(right-left)/(r-l)<1.5):return p
        neutral=light.neutral()
        q=read_pane(reader,image,neutral,g,pair)
        if not q or not q.get('text') or q['screen_review']['consistent']<14 or reader._over_budget():return p
        from . import complete_glass
        path=reader.root/'models'/complete_glass.WEIGHT
        if not path.is_file():return p
        whole=complete_glass.consensus(fr.landmarks.load(path,'cpu'),image,g['rect'])
        if (not whole or whole['text']!=q['text'] or whole['dominance']<.92 or whole["hits"]<11
            or min(whole["quality"])<.91 or reader._over_budget()):return p
        return dict(q,preliminary_family="pointer",selector_proposal=[left,top,right,bottom])
    if len([g for g in groups if g['panescore']>.48 and g['rowscore']>.34])>1:
        # An unrelated patch of print can trigger the LCD locator. Never
        # select a different screen when verifying a known numerical row.
        if not (allowed and live_reading(p) and p.get('screen_bbox') and p.get('primary_row_bbox')
                and p.get('displays_found',1) in (1,None)):return p
        groups=[g for g in groups if coverage(g['rect'],p['screen_bbox'])>.80 and
            coverage(p['screen_bbox'],g['rect'])>.80 and within(p['primary_row_bbox'],g['rect'])]
        if len(groups)!=1:return p
    color=light.color_read(reader,image,p,groups)
    if color and not reader._over_budget():return color
    if not allowed:return p
    details={}
    for ix,group in enumerate(groups[:2]):
        if reader._over_budget():return p
        if p.get('value') is not None and not within(p.get('primary_row_bbox')or p['bbox'],group['rect']):continue
        details[ix]={}
        q=read_pane(reader,image,p,group,pair,detail=details[ix])
        if q and not reader._over_budget():return q
        from .annunciators import double_check
        verified=double_check(reader,image,p,group,pair,details[ix])
        if verified and not reader._over_budget():return verified
    from . import complete_glass
    checked=complete_glass.review(reader,image,p,groups,pair,details)
    if checked is not p and not reader._over_budget():return checked
    if p.get("value") is None and not reader._over_budget():
        from .matrix_screen import pale_register
        q=pale_register(reader,image,groups)
        if q and not reader._over_budget():return q
    if p.get('value') is None and not reader._over_budget():
        from . import graphic_window
        graphic=graphic_window.read(reader,image,p)
        if graphic and not reader._over_budget():return graphic
    if p.get('value')is None and p.get('kind')in ('unknown','digital') and not reader._over_budget():
        q=oblique(reader,image,p,pair,locator)
        if q and not reader._over_budget():return q
    return p


def secondary_check(reader,image,group,pair,detail):
    """Resolve an ambiguous decimal/sign on a separate pane using full-glass evidence.

    Both recognizers must recover the digits at the same location. A segment
    shadow cannot, by itself, remove a minus. A dashed DC line is positive
    evidence that it is an annunciator, not a sign.
    """
    from . import complete_glass as cg,annunciators as ac
    from . import screen_photometry as light
    z=detail.get('summary')
    if not z or reader._over_budget() or not pair:return
    if (z['count']<9 or z['quality']<.727 or z['bottom']<.53 or z['dominance']<.48
        or not 3<=len(body(z['text']))<=6 or '.' not in z['text']or z['marks']<.69*z['count']
        or group['panescore']<.58 or abs(z['angle'])>30 or not within(z['box'],group['rect'])):return
    if not re.fullmatch(r'-?\d+\.\d+',z['text']):return
    unit=detail['unit']
    if not unit:
        if z['count']<13 or z['marks']<.80*z['count'] or z['dominance']<.91 or group['panescore']<.65:return
    elif unit.get('matches',0)<6 or unit['prob']<.78:return
    if any(body(s)!=body(z['text'])and c>z['alternatives'][0][1]*.21 for s,c in z['alternatives']):return
    path=reader.root/'models'/cg.WEIGHT
    if not path.is_file():return
    glass=cg.consensus(cg.dl.load(path,'cpu'),image,group['rect'],'cpu')
    if (not glass or glass['hits']<11 or glass['dominance']<.86 or glass['score']<9.7 or
        min(glass['quality'])<.90 or z['text'].lstrip('-')!=glass['text'].lstrip('-')):return
    geom=cg.axes(glass)
    if not geom:return
    ink=cg.ink_box(image,glass,geom)
    if max(coverage(ink,z['box']),coverage(z['box'],ink))<.78:return
    point=cg.punctuation(image,glass,geom)
    if not point and not (z['marks']>=9 and z['marks']>.79*z['count'] and glass['hits']>=13
                          and glass['dominance']>.94 and glass['text']==z['text']):return
    signed=detail['signed']
    dc=False;bar=None
    if z['text'].startswith('-') or glass['text'].startswith('-'):
        if not z['text'].startswith('-') or z['minuses']<.7*z['count']:return
        first,views=light.analyze(image,group['boxes'],pair,reader.device,reader._over_budget)
        signs=[v['sign']for v in views if sc.verified_sign(v) and v.get('checked_text')==z['text']]
        if not first or len(signs)<7 or first['text']!=z['text']:return
        location=np.median([q['xy']for q in signs],axis=0)
        tile=cg.symbol_patch(image,location,geom)
        contrast=float(np.ptp(np.percentile(tile[30:51,30:66],[6,89])))
        dc=ac.dc_breaks(tile,contrast)
        if dc:
            if not any(t==z['text'][1:]for t,_ in z['alternatives']):return
            z=dict(z,text=z['text'][1:],minuses=0)
        else:
            if (signed<.48 or not glass['text'].startswith('-')or not unit):return
            bar=cg.short_bar(image,glass,geom,pair[1],reader.device,reader._over_budget)
            if not bar:return
            z=dict(z,box=sc.union([z['box'],ink]))
    if reader._over_budget():return
    ans=sc.refresh(light.neutral(),z,signed,unit,complete_margin=True)
    ans.update(screen_bbox=group['rect'],screen_confidence=round(float(group['panescore']),4),
               displays_found=1,read_path='glass_and_symbols')
    ans['screen_review'].update(whole_glass_matches=glass['hits'],dc_bars=bool(dc),
        checked_minus=bool(bar),localized_decimal=bool(point),dominance=round(z['dominance'],4))
    return ans
