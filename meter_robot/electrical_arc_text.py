"""Read isolated scale numerals after straightening their baseline along the graduation arc."""
import math
import re

import cv2
import numpy as np

from .dial_labels import ink_colour
from .sector_print import gradients,graduation_ring


def arc_geometry(photo,prior,box,full_size):
    size=np.array(photo.shape[1::-1])
    geometries=[]
    p=prior.get('pivot_xy_normalized');q=prior.get('tip_xy_normalized')
    if p is not None and q is not None:
        base,tip=(np.array([p,q])*full_size-box[:2])*size/(box[2:]-box[:2])
        length=np.linalg.norm(tip-base)
        if 25<length<1.3*max(size) and np.all(base>-.20*size) and np.all(base<1.20*size):
            geometries.append((base,length))
    edges=gradients(photo)
    if edges is not None:
        ring=graduation_ring(edges,[],0)
        if ring is not None:
            base,radius=ring[:2];scale=size/np.array(edges[0].shape[::-1])
            base=base*scale; radius=radius*scale.mean()
            if radius>=30 and not any(np.linalg.norm(base-b)<.08*radius and abs(r-radius)<.12*radius for b,r in geometries):
                geometries.append((base,radius))
    return geometries[:2]


def loose_text_boxes(gray):
    """Candidate glyph groups on a white baseline, allowing separated decimal points."""
    ink=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)))
    raw=cv2.threshold(ink,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)[0]
    saved={}
    for threshold in (max(4,min(13,.30*raw)),max(9,.56*raw),max(15,.94*raw)):
        stats=cv2.connectedComponentsWithStats(np.uint8(ink>threshold))[2][1:]
        chars=[(int(x),int(y),int(w),int(h)) for x,y,w,h,n in stats if
               8<=h<=36 and .15*h<=w<=3.4*h and .095*w*h<=n<.94*w*h and w>2]
        chars.sort()
        for x,y,w,h in chars:
            if any(xx<x and -.08*h<=x-xx-ww<=.50*h and abs(yy+hh/2-y-h/2)<.29*h and .66<hh/h<1.55 for xx,yy,ww,hh in chars):
                continue
            group=[(x,y,w,h)]
            for xx,yy,ww,hh in chars:
                end=group[-1][0]+group[-1][2]
                if xx<=group[-1][0] or xx-end<-.20*h:continue
                if xx-end>.50*h:break
                if .62<hh/h<1.64 and abs(yy+hh/2-y-h/2)<.33*h:group.append((xx,yy,ww,hh))
            if len(group)>5:continue
            l=min(c[0] for c in group); t=min(c[1] for c in group)
            r=max(c[0]+c[2] for c in group); b=max(c[1]+c[3] for c in group)
            if not .25<(r-l)/(b-t)<3.9:continue
            key=(round(l/3),round(t/3),round(r/3),round(b/3))
            saved[key]=(l,t,r,b)
    return list(saved.values())


def read_patches(ocr,gray,boxes):
    """Recognize locally normalized patches in one OCR image, preserving punctuation."""
    patches=[]
    for l,t,r,b in boxes:
        h=b-t;pad=max(2,round(.27*h))
        rect=(max(0,l-pad),max(0,t-2),min(gray.shape[1],r+2),min(gray.shape[0],b+2))
        left,top,right,bottom=rect
        tile=gray[top:bottom,left:right]
        lo,hi=np.percentile(tile,[8,87])
        if hi-lo<13:continue
        tile=np.uint8(np.clip((tile.astype('f')-lo)*255/(hi-lo),0,255))
        tile=cv2.resize(tile,(max(4,round(tile.shape[1]*36/tile.shape[0])),36),interpolation=cv2.INTER_CUBIC)
        patches.append((cv2.copyMakeBorder(tile,5,5,6,6,cv2.BORDER_CONSTANT,value=255),(l,t,r,b)))
    for start in range(0,len(patches),24):
        chunk=patches[start:start+24]
        sheet=np.full((len(chunk)*50,max(z[0].shape[1] for z in chunk)),255,np.uint8)
        rects=[]
        for j,(patch,_) in enumerate(chunk):
            h,w=patch.shape;sheet[50*j:50*j+h,:w]=patch;rects.append([0,w,50*j,50*j+h])
        out=ocr.recognize(sheet,horizontal_list=rects,free_list=[],allowlist='0123456789.,-',detail=1,reformat=False,batch_size=12)
        for poly,word,conf in out:
            j=int(np.mean(np.asarray(poly)[:,1])//50)
            if 0<=j<len(chunk) and conf>=.62 and re.fullmatch(r'-?(?:\d{1,4}(?:[.,]\d{1,2})?|[.,]\d{1,2})',word):
                if re.match(r'-?0\d',word):continue
                yield word,float(conf),chunk[j][1]


def arc_numerals(ocr,photo,gray,prior,box,full_size,geometries=None):
    from .electrical_bracket import dot_value
    found=[]
    if geometries is None:geometries=arc_geometry(photo,prior,box,full_size)
    for ring_index,(center,radius) in enumerate(geometries):
        # 270 samples/radian leaves the individual digits readable on small photographed faces.
        width=1380;height=267
        yy,xx=np.indices((height,width),dtype=np.float32)
        def map_points(x,y):
            a=(x-width/2)/270
            r=radius*(1.62-y/270)
            return np.stack([center[0]+np.sin(a)*r,center[1]-np.cos(a)*r],axis=-1)
        grid=map_points(xx,yy).astype('f')
        strip=cv2.remap(gray,grid[:,:,0],grid[:,:,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=240)
        boxes=loose_text_boxes(strip)
        # Remove long, regularly repeated 1-shaped tick strokes before recognition.
        filtered=[]
        for l,t,r,b in boxes:
            if r-l<.43*(b-t) and sum(abs(t-tt)<4 and abs(b-bb)<5 and abs(l-ll)<75 and rr-ll<.48*(bb-tt) for ll,tt,rr,bb in boxes)>2:
                continue
            filtered.append((l,t,r,b))
        if len(filtered)>240:
            filtered=sorted(filtered,key=lambda b:abs((b[1]+b[3])/2-144))[:240]
        for word,cf,(l,t,r,b) in read_patches(ocr,strip,filtered):
            bounds=np.array([[l,t],[r,t],[r,b],[l,b]],float)
            px=map_points(bounds[:,0],bounds[:,1]);pos=px.mean(0)
            if np.any(pos<0) or np.any(pos>=gray.shape[::-1]):continue
            val=float(word.replace(',','.'));alt=dot_value(strip,bounds,word)
            found.append(dict(value=val,alt=alt,explicit=('.' in word or ',' in word),
                              center=pos.tolist(),height=float((b-t)*radius/270),ink=ink_colour(photo,px),confidence=cf,
                              arc_angle=float(((l+r)*.5-width/2)/270),arc_radius=float(1.62-(t+b)*.5/270),
                              arc_view=ring_index))
    return found
