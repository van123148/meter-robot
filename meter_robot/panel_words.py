"""Check a horizontal unit on the face, including any written SI prefix."""
import re
from collections import Counter
import cv2
import numpy as np

from . import face_units, panel_lettering, written_units
from .measurement_units import UNIT_QUANTITY


def scale_labels(image,box,get_ocr,expired,detail=None):
    """Read whole words on this dial only, not text outside the instrument."""
    if expired():return
    wh=np.asarray(image.shape[1::-1])
    x,y,r,b=np.rint(box*np.tile(wh,2)).astype(int)
    if x<0 or y<0 or r>wh[0]or b>wh[1] or min(r-x,b-y)<49:return
    a=cv2.cvtColor(image[y:b,x:r],cv2.COLOR_BGR2GRAY)
    votes=[]
    for size,invert in [(448,False),(716,False),(672,True)]:
        if expired():return
        dims=(size,round(size*a.shape[0]/a.shape[1]))
        if dims[1]>810:break
        crop=cv2.resize(a,dims,interpolation=cv2.INTER_CUBIC)
        if invert:crop=255-crop
        parts=get_ocr().readtext(crop,detail=1,paragraph=False,min_size=6,text_threshold=.35,low_text=.17,mag_ratio=1.1)
        gain=np.asarray(a.shape[1::-1])/dims
        for points,text,conf in parts:
            if conf<.26:continue
            words=re.findall("[A-Z]+",text.upper())
            if not words:continue
            token=words[-1]
            if len(words)>1 and words[-2]in ('MILLI','MICRO','KILO'):
                token=words[-2]+token
            if token.startswith(('AC','DC')):token=token[2:]
            u=written_units.FILLED.get(token)
            if not u:continue
            corners=np.asarray(points,dtype=float)
            left,top=corners.min(0)/dims
            right,bottom=corners.max(0)/dims
            if (right-left<.115 or (right-left) < 1.5*(bottom-top) or
                abs(left+right-1.)>.59 or abs(top+bottom-1.)>.70):continue
            bb=np.clip((corners*gain+[x,y])/wh,0,1)
            votes.append((u,size,token,float(conf),np.r_[bb.min(0),bb.max(0)]))
        if len({v[1]for v in votes})>=2:break
    if detail is not None:detail['readings']=votes
    if len({v[0] for v in votes})!=1 or len({v[1] for v in votes})<2:return
    winner=max(votes,key=lambda v:v[3])
    if winner[3]<.56:return
    for v in votes:
        l,t,r,b=v[4]
        x,y,z,w=winner[4]
        if min(z,r)-max(x,l)<.55*(z-x) or min(b,w)-max(t,y)<.4*(w-y):return
    return winner[0],winner[-1].tolist(),dict(word=winner[2],method='whole_word',views=len(votes),
                  confidences=[round(v[3],4)for v in votes])


def check_prefix(reader,image,p):
    """A strong crop of AMPERES alone cannot disprove a written MICRO prefix."""
    unit=p.get('unit')
    if (unit not in ('A','V') or not p.get("unit_bbox")or p.get("active_range") or
        p.get("multiplier_evidence") or p.get('configured_range')or p.get('terminal_range')
        or p.get("unit_evidence")!='printed_face_and_unit_crops'
        or (p.get("unit_checks")or{}).get("matches_dial_head")or reader._over_budget()):return p
    wh=np.asarray(image.shape[1::-1])
    x,y,r,b=p['unit_bbox']*np.tile(wh,2)
    if (r-x)<1.77*(b-y) or r-x<18:return p
    full=scale_labels(image,p['bbox'],lambda:reader.pointer.ocr,reader._over_budget)
    if not full or len(full[0])<2 or not full[0].endswith(unit):return p
    l,t,u,v=full[1]*np.tile(wh,2)
    if min(v,b)-max(t,y)<.36*(b-y) or min(u,r)-max(l,x)<.49*(r-x):return p
    from .field_review import publish_unit
    return publish_unit(dict(p,unit=None),full[0],"verified_written_prefix",full[1],
                        dict(full[2],shorter_crop=p["unit_bbox"],previous_unit=unit))


def baselines(image,box):
    """Scan light and dark long labels within the face at several stroke widths."""
    wh=np.array(image.shape[1::-1])
    l,t,r,b=np.clip(box,0,1)*np.tile(wh,2)
    if r-l<65 or b-t<53 or (b-t)>1.55*(r-l):return []
    f=448/(r-l)
    M=np.float32([[f,0,-f*l],[0,f,-f*t]])
    tile=cv2.warpAffine(image,M,(448,round(f*(b-t))),flags=cv2.INTER_CUBIC)
    mono=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    found=[]
    for inverse in [False,True]:
        a=255-mono if inverse else mono
        base=cv2.GaussianBlur(a,(0,0),9)
        diff=cv2.subtract(a,base)
        for v in [31,72]:
            mask=np.uint8(diff>=v)
            for k in (7,14,23):
                comp=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((4,k),'u1'))
                _,_,data,_=cv2.connectedComponentsWithStats(comp)
                for x,y,w,h,n in data[1:]:
                    if (not 65<w<301 or not 8<h<55 or not 2.9<w/h<10.5 or not .29<n/(w*h)<.98
                        or abs(x+w/2-224)>86 or not .19*len(a)<y+h/2<.91*len(a)):continue
                    center=np.array([x+.5*w,y+.5*h])
                    if any(np.linalg.norm(q-center)<3 and abs(s-w)<4 for q,s,_ in found):continue
                    tag=dict(xy=center/f+[l,t],axes=np.diag([w,h])/f)
                    found.append((center,w,tag))
    return [z[2]for z in found[:27]]


def visual_caption(image,box,folder,expired,audit=None):
    tags=baselines(image,box)
    if expired()or not tags:return
    candidates=[];possible_bases=set()
    inspect=panel_lettering.inspect_many
    for tag,a,b,c in zip(tags,inspect(image,tags,folder,expired),
             inspect(image,tags,folder,expired,True),face_units.words(image,tags,folder,expired)):
        if audit is not None:audit.append((np.round(tag["xy"],1),np.diag(tag["axes"]).round(1),[(v["word"],v["score"])if v else None for v in (a,b,c)]))
        if not a or not b or a['word'].upper()!=b['word'].upper():continue
        u=written_units.FILLED.get(a["word"].upper())
        if u and len(u)==1 and min(a["score"],b["score"])>.58:possible_bases.add(u)
        if not u or u not in UNIT_QUANTITY or min(a["score"],b["score"])<.58 or min(a["hits"],b["hits"])<5:continue
        if max(a['score'],b['score'])<.85:continue
        if c and c["score"]>.74 and c.get("unit") and c["unit"]!=u:continue
        if len(u)==1 and a['word'].upper()in ('AMPERES','VOLTS') and np.diag(tag['axes'])[0]>7.4*np.diag(tag['axes'])[1]:continue
        support=a["score"]+b["score"]+(c["score"] if c and c.get("unit")==u else 0.)
        candidates.append((u,face_units.bbox(np.array(image.shape[1::-1]),tag),
                        dict(primary=a,check=b,views=a['hits']+b['hits'],baseline=True),support))
    if not candidates or len({v[0]for v in candidates})!=1:return
    top=max(candidates,key=lambda v:v[3])
    if len(top[0])>1 and top[0][-1]in possible_bases:
        # A split suffix may also be legible. A real prefix should survive
        # several tightly centred crops, unlike a separated AC/DC heading.
        stable=[a for a in candidates if a[3]>2.57 and a[0]==top[0]]
        if len(stable)<2:return
    if top[3]>1.81 or len(candidates)>1:return top[:3]
