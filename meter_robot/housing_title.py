"""Find a complete electrical title on the fascia attached to an arc meter."""
import re
from collections import Counter
import cv2
import numpy as np

from . import field_review as fr, panel_lettering as pl, face_units
from .measurement_units import UNIT_QUANTITY, live_reading


def baselines(image,box):
    wh=np.array(image.shape[1::-1])
    l,t,r,b=np.float64(box)*np.tile(wh,2)
    w=r-l
    if w<92 or b-t<40 or not 1.17<w/(b-t)<4.2:return
    # Stay within the same column. A label from a neighboring meter must
    # never be projected onto this one.
    top=max(0.,t-.63*w)
    bottom=t+.14*(b-t)
    if bottom-top<.18*w:return
    z=480./w
    a=cv2.warpAffine(image,np.float32([[z,0,-z*l],[0,z,-z*top]]),(480,round((bottom-top)*z)),flags=2)
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    sig=cv2.GaussianBlur(gray,(0,0),14.)
    keep=[]
    for data in (cv2.subtract(gray,sig),cv2.subtract(sig,gray)):
        for thresh in (24,49,11):
            ink=np.uint8(data>thresh)
            for k in (13,24,35):
                blobs=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((4,k),'u1'))
                for x,y,u,v,n in cv2.connectedComponentsWithStats(blobs)[2][1:]:
                    if (x<7 or x+u>473 or y<3 or y+v>len(a)-3 or not 124<=u<=422 or not 12<=v<=64 or
                        not 3.62<u/v<11 or abs(x+u*.5-240)>48 or not .33<n/(u*v)<=1 or
                        not .14<ink[y:y+v,x:x+u].mean()<.72):continue
                    if any(abs(x-x0)+abs(y-y0)+abs(u-u0)+abs(v-v0)<10 for x0,y0,u0,v0 in keep):continue
                    keep.append((x,y,u,v))
                    yield np.float64([x,y,x+u,y+v])/z+[l,top,l,top]
                    if len(keep)>=9:return


def transcription(gray,reader):
    opinions=[]
    for z in (1.16,1.47,1.78):
        if reader._over_budget():return
        pad=np.uint8(np.median(np.r_[gray[0,:],gray[-1,:]])).item()
        dx=round(gray.shape[0]*(z-1)*.5)
        a=cv2.copyMakeBorder(gray,dx,dx,dx,dx,cv2.BORDER_CONSTANT,value=pad)
        if pad<115:a=255-a
        a=cv2.resize(a,None,fx=56./len(a),fy=56./len(a),interpolation=2)
        rec=reader.pointer.ocr.recognize(a,detail=1,paragraph=False,allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
        if len(rec)!=1:continue
        _,text,conf=rec[0]
        if conf>.42:opinions.append((re.sub(r"\s+","",text).upper(),float(conf)))
    if len(opinions)<2:return
    label,n=Counter(t for t,c in opinions).most_common(1)[0]
    if n<2 or max(c for t,c in opinions if t==label)<.71:return
    if any(t!=label and c>.63 for t,c in opinions):return
    return label,opinions


def review(reader,image,p):
    if (p.get('kind')!='pointer' or not live_reading(p) or p.get('status')!='candidate'
        or not p.get("bbox") or p.get("quantity") not in (None,"voltage","current")
        or any(p.get(k)for k in ("channels","instruments","unit","unit_conflict","observed_unit","unit_bbox",
             "active_range","station_id","ambiguous_target","active_terminal","alarm","target_face"))
        or not (reader.root/'models/ocr/english_g2.pth').is_file() or reader._over_budget()):return p
    boxes=list(baselines(image,p['bbox']))
    if not boxes:return p
    titles=[]
    folder=reader.root/'models'
    for box in boxes:
        if reader._over_budget():return p
        l,t,r,b=np.rint(box).astype(int)
        if l<0 or t<0 or b-t<8:continue
        gray=cv2.cvtColor(image[t:b,l:r],cv2.COLOR_BGR2GRAY)
        rec=transcription(gray,reader)
        if not rec:continue
        word,opinions=rec
        label={"VOLTMETER":"V","AMMETER":"A","AMPEREMETER":"A","AMPMETER":"A",
               "MILLIVOLTMETER":"mV","MILLIAMMETER":"mA","MICROAMMETER":"µA",
               "KILOVOLTMETER":"kV","VOLTS":"V","AMPERES":"A"}.get(word)
        if not label:continue
        if p.get("quantity") and p["quantity"]!=UNIT_QUANTITY[label]:return p
        tag=pl.pose(box)
        a=pl.inspect(image,tag,folder,reader._over_budget)
        c=face_units.words(image,[tag],folder,reader._over_budget)
        if not c or not c[0] or c[0].get("unit")!=label or c[0]["score"]<.71 or c[0]["hits"]<6:continue
        if not a or a['word'].upper()!=word or a["score"]<.54 or a["hits"]<5:continue
        titles.append((label,box,dict(housing_word=word,ocr=opinions,recognition=c[0],caption=a)))
    if not titles or len({v[0]for v in titles})!=1 or reader._over_budget():return p
    u,b,d=max(titles,key=lambda item:item[2]['recognition']['score'])
    return fr.publish_unit(p,u,"aligned_housing_title",(b/np.tile(image.shape[1::-1],2)).tolist(),d)
