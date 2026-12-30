"""Resolve a rotary range with a separate reading of the number and prefix.

A handle can have a bright stripe at the *back*. Only accept an index when
printing, digit capacity, neighbouring legends and physical direction agree.
"""
import math

import cv2
import numpy as np

from . import field_review as fr, panel_lettering as lt, selector_readout as sel
from .dmm_rotary_unit import _detect_bar_and_tip

WEIGHT='selector_split.torchscript'

def select_box(imu,xy,r):
    wh=np.array(imu.shape[1::-1],float)
    return np.clip(np.r_[(xy-[.275*r,.24*r])/wh,(xy+[.275*r,.24*r])/wh],0.,1.).tolist()

def range_view(image,z,word):
    theta=np.deg2rad(z["theta"])
    cos,sin=np.cos(theta),np.sin(theta)
    basis=np.array([[cos,-sin],[sin,cos]])*(z['r']/420.)
    affine=np.column_stack([basis,word['xy']-basis@np.array([112.,112.])])
    return cv2.warpAffine(image,affine,(224,224),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)

def stack_labels(gray):
    rect=[]
    for threshold in (.51,.61,.70):
        blobs=[(x,y,x+w,y+h)for x,y,w,h,area in lt.blobs(gray,threshold)
               if 18<=h<=65 and 4<=w<=70 and 26< x+w/2 <201 and area>.18*w*h]
        rows=[]
        for c in sorted(blobs,key=lambda z:z[1]+z[3]):
            cy=(c[1]+c[3])*.5
            row=next((g for g in rows if abs(cy-np.mean([(p[1]+p[3])*.5 for p in g]))<16),None)
            if row is None:rows.append([c])
            else:row.append(c)
        if len(rows)!=2:continue
        if any(not 1<=len(r)<=5 for r in rows):continue
        a,b=[(min(t[0]for t in g),min(t[1]for t in g),max(t[2]for t in g),max(t[3]for t in g))for g in rows]
        if (not 47<(a[1]+a[3])/2<106 or not 115<(b[1]+b[3])/2<182 or not -3<b[1]-a[3]<42
            or max(abs((l+r)*.5-112)for l,_,r,_ in [a,b])>32 or b[2]-b[0]<36
            or not .56<(a[3]-a[1])/(b[3]-b[1])<1.7):continue
        rect.append([a,b])
    if len(rect)<2:return
    return np.median(rect,axis=0)

def stacked(image,z,p,word,folder,expired):
    if not (folder/lt.SMALL).is_file() or expired():return
    chip=range_view(image,z,word)
    gray=cv2.cvtColor(chip,cv2.COLOR_BGR2GRAY)
    readings=[]
    for layer in (gray,255-gray):
        rect=stack_labels(layer)
        if rect is None:continue
        results=lt.inspect_many(chip,[lt.pose(b)for b in rect],folder,expired)
        if len(results)!=2 or not all(results):continue
        x,y=results
        if min(x['hits'],y['hits'])<6 or min(x["score"],y["score"])<.51:continue
        n,s=x['word'],y['word']
        if (not n.isdigit() or n not in sel.SIZE_CLASSES or s not in ('µA','mA','mV','kΩ','MΩ')
            or s!=word["prefix_text"].replace("μ","µ")+word["symbol_text"] or not sel.compatible(p,n,s[:-1],s[-1])):continue
        if word["number"][sel.SIZE_CLASSES.index(n)]<.075:continue
        readings.append((n,s,dict(upper=x,lower=y)))
    if len(readings)==1:return readings[0]

def embossed_index(image,z):
    """A small bright circular dimple, resolved at two contrast levels."""
    if z['r']<50:return
    ratio=z['r']/84
    mat=np.column_stack([np.eye(2)*ratio,z['mid']-ratio*100])
    tile=cv2.warpAffine(image,mat,(200,200),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    gray=cv2.GaussianBlur(cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY),(3,3),.8)
    if np.median(gray[35:165,35:165])>135:return
    shape=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17))
    strength=cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,shape)
    fits=[]
    for t in (24,42):
        dots=[]
        for c in cv2.findContours(np.uint8(strength>t),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            area=cv2.contourArea(c)
            if area<10 or area>165:continue
            per=cv2.arcLength(c,True)
            (x,y),r=cv2.minEnclosingCircle(c)
            if 4*math.pi*area/per**2<.58 or area/(math.pi*r*r)<.50 or not 2.1<r<7.5:continue
            d=np.array([x-100,y-100])
            a=sel.angle(d)
            if not .73<np.linalg.norm(d)/84<1.035:continue
            if min(sel.distance(a,sel.angle(z["axis"])+b)for b in (0,180))>9:continue
            dots.append(a)
        if len(dots)!=1:return
        fits.append(dots[0])
    if sel.distance(*fits)<2:return fits[0]

def review(reader,image,p,old):
    folder=reader.root/"models";expired=reader._over_budget
    if (not old or p.get('unit') or not (folder/WEIGHT).is_file() or expired()
        or not p.get('screen_bbox') or not p.get('primary_row_bbox') or not p.get('text')):return
    z=sel.locate(fr.landmarks.load(folder/WEIGHT,'cpu'),image,p,expired)
    if (not z or z["r"]<35 or old['weight']<2.5 or z['weight']<3.
        or np.linalg.norm(old['mid']-z['mid'])>.105*z['r'] or not .87<old['r']/z['r']<1.14
        or min(sel.distance(sel.angle(old['axis']),sel.angle(z['axis'])+b)for b in (0,180))>6 or expired()):return
    evidence=fr.read_selector(image,p,folder,expired,located=z)
    details=evidence.get("unit_checks")or{}
    if (evidence.get('unit') in ('V','mV','Ω','kΩ','MΩ') and details.get('ring_support',0)>=6
        and details.get('angle_error_deg',90)<5 and not details.get('inferred_decade')
        and details.get('opposite_contrast',0)>.62 and details.get('neighboring_labels',0)>0
        and not expired()):
        details['independent_switch_geometry']=True
        return evidence
    bar=_detect_bar_and_tip(image,*z['mid'],z['r']/.92)
    if not bar or bar[1]<1.5 or bar[2]<5:return
    bearing=math.degrees(bar[0])
    axis=sel.angle(z['axis'])
    if min(sel.distance(bearing,axis+b)for b in (0,180))>6:return
    words=sel.summarize_ring(z)
    sector=[w for w in words if w['symbol_text']=='A' and w['symbol_conf']>.76 and w['support']>=5]
    if len(sector)<2:return
    options=[]
    for w in sector:
        if (w['explicit']<.80 or w['prefix_conf']<.60 or w['number_conf']<.57
            or min(sel.distance(w['angle'],axis+b) for b in (0,180))>9.):continue
        if not any(7<sel.distance(v['angle'],w['angle'])<25 and v['number_conf']>.62 and
                   v['prefix_text']=='m' and v['prefix_conf']>.77 for v in sector):continue
        if sel.distance(w['angle'],bearing)<5.:
            read=stacked(image,z,p,w,folder,expired)
            if not read:continue
            n,s,checks=read
            checks.update(method='stacked_range_text',direction=round(bearing,2))
        else:
            dot=embossed_index(image,z)
            if dot is None or sel.distance(bearing,dot)<165 or sel.distance(dot,w['angle'])>9.:continue
            possible=sel.candidate_units(z,p,words)
            other=sel.candidate_units(old,p,sel.summarize_ring(old))
            if (len(possible)!=1 or possible[0]["imprint"]is not w or possible[0]['inferred'] or
                possible[0]["proof"]<.65 or len(other)!=1 or other[0]['inferred'] or
                other[0]['unit']!=possible[0]['unit'] or other[0]['range']!=possible[0]['range']
                or other[0]["proof"]<.56 or sel.distance(other[0]["direction"],w['angle'])>4.):continue
            n,s=possible[0]["range"],possible[0]["unit"]
            checks=dict(method='round_index_and_adjacent_decades',direction=round(dot,2))
        if not sel.compatible(p,n,s[:-1],s[-1]):continue
        checks.update(range_number=n,ring_support=int(w['support']),angle_error_deg=round(sel.distance(checks['direction'],w["angle"]),2))
        options.append((s,select_box(image,w["xy"],z["r"]),checks))
    if len(options)==1 and not expired():
        unit,box,proof=options[0]
        return fr.publish_unit(p,unit,'selector_imprint_and_index',box,proof)
