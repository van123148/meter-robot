"""Read older pressure legends, including a small square printed before INCH."""
import re

import numpy as np
import cv2

from . import field_review as fr
from .measurement_units import live_reading


def printed_square(gray):
    """Return square outlines with an enclosed, unprinted white centre."""
    dark=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
    paths,nesting=cv2.findContours(dark,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    if nesting is None:return []
    result=[]
    for i,contour in enumerate(paths):
        inner=nesting[0,i,2]
        if inner<0:continue
        x,y,w,h=cv2.boundingRect(contour)
        if min(w,h)<12 or max(w,h)>42 or not .76<w/h<1.32 or cv2.contourArea(contour)<.62*w*h:continue
        inside=cv2.contourArea(paths[inner])/cv2.contourArea(contour)
        if not .24<inside<.85:continue
        approx=cv2.approxPolyDP(contour,cv2.arcLength(contour,True)*.075,True)
        if len(approx)==4:result.append((x,y,w,h))
    return result


def nearby_lines(ocr,tile):
    words=ocr.readtext(tile,detail=1,min_size=6,paragraph=False,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz. ",canvas_size=580,mag_ratio=1.24)
    boxes=[]
    for b,s,c in words:
        if c<.27:continue
        t=re.sub("[^A-Z]","",s.upper())
        if not t:continue
        bx=np.array(b)
        bounds=np.r_[bx.min(0),bx.max(0)]
        boxes.append((bounds,t,c))
    return sorted(boxes,key=lambda x:x[0][0])


def check_line(ocr,tile):
    words=nearby_lines(ocr,tile)
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    squares=printed_square(gray)
    for start,(b,word,c)in enumerate(words):
        if not re.match("POUND|LB",word) or c<.43:continue
        matches=[(box,t)for box,t,s in words[start:]if
              abs((box[1]+box[3]-b[1]-b[3])*.5)<.68*(b[3]-b[1]) and s>.31]
        phrase="".join(m[1]for m in matches)
        if len(phrase)<8:continue
        if not re.match(r"(?:POUNDS?|LB[A-Z]?)(?:PER|PR)",phrase):continue
        unit_end=re.search(r"INC[HN]",phrase)
        if unit_end is None:continue
        q=np.stack([m[0]for m in matches])
        bounds=np.r_[q[:,:2].min(0),q[:,2:].max(0)]
        l,t,r,d=bounds
        square=any(l+.24*(r-l)<x+w*.5<l+.82*(r-l) and t<y+h*.5<d
              for x,y,w,h in squares)
        literal='SQ' in phrase[:unit_end.start()]
        if not (literal or square):continue
        if not re.search("INCH",phrase) and not square:continue
        return bounds,dict(transcription=phrase,printed_square=square,literal_sq=literal)


def crop_line(image,hub,radius,shift):
    origin=hub+np.array([0.,radius*shift])
    m=np.eye(2)*radius/330
    mat=np.column_stack([m,origin-m@[214,53]])
    tile=cv2.warpAffine(image,mat,(428,106),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=1)
    return tile,mat


def review(reader,image,p):
    if (p.get('kind')!='pointer' or not live_reading(p) or p.get('unit')not in (None,'A','V')
        or p.get("unit_bbox") or p.get("configured_range") or p.get("observed_unit")
        or p.get("active_range") or p.get('multiplier') not in (1,None) or p.get("channels") or p.get("alarm")
        or not p.get('pivot_xy_normalized')or not p.get("tip_xy_normalized") or not p.get("bbox")
        or p.get('unit_evidence') or p.get('acceptance_passed')or reader._over_budget()):return p
    span=(p.get('graduation_evidence')or{}).get("sweep_deg")
    if p.get("unit") and (not span or span<185):return p
    wh=np.array(image.shape[1::-1]);hub=np.array(p["pivot_xy_normalized"])*wh
    radius=np.linalg.norm(np.array(p["tip_xy_normalized"])*wh-hub)
    l,t,r,b=np.asarray(p["bbox"])*np.tile(wh,2)
    if (radius<65 or hub[1]+.85*radius>b or hub[1]-.7*radius<t or
        hub[0]-.76*radius<l or hub[0]+.76*radius>r or not (reader.root/'models/ocr/english_g2.pth').is_file()):return p
    tile,mat=crop_line(image,hub,radius,.83)
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    if np.median(gray)<123 or np.std(gray)<10:return p
    evidence=check_line(reader.pointer.ocr,tile)
    if not evidence or reader._over_budget():return p
    box,info=evidence
    # A second inscription must establish that the words refer to pressure.
    top,_=crop_line(image,hub,radius,-.38)
    title=next((s for _,s,c in nearby_lines(reader.pointer.ocr,top) if c>.49
                and re.search(r"PR[E]?SSUR[EF]",s)),None)
    if not title or reader._over_budget():return p
    xy=(box.reshape(2,2)@mat[:,:2].T+mat[:,2])/wh
    rect=np.clip(xy.ravel(),0.,1.).tolist()
    info.update(title=title,previous=p.get('unit'))
    out={k:v for k,v in p.items()if k not in ('unit_source','quantity','measurements','unit','printed_unit')}
    return fr.publish_unit(out,'psi','square_inch_face_legend',rect,info)
