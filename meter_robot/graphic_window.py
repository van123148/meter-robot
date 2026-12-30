"""Rectify a tilted cyan graphical LCD when a switch was detected below the display."""
import re

import cv2
import numpy as np

from . import panel_lettering as lt
from .measurement_units import inspection_result, UNIT_QUANTITY
from .matrix_screen import graphic_page_state, NUMBER

def regions(image):
    scale=min(1.,1320/max(image.shape[:2]))
    a=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)if scale<1 else image
    hue,sat,val=cv2.split(cv2.cvtColor(a,cv2.COLOR_BGR2HSV))
    lab=(hue>71)&(hue<114)&(sat>19)&(val>=164)&(sat<153)
    if np.count_nonzero(lab)<800:return
    mask=cv2.morphologyEx(lab.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    boxes=[]
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        (x,y),(w,h),ang=cv2.minAreaRect(c)
        if min(w,h)<39 or max(w,h)>440 or max(w,h)>1.82*min(w,h):continue
        fill=cv2.contourArea(c)/(w*h)
        if fill<.72:continue
        # minAreaRect angle conventions vary across OpenCV builds.
        phi=(ang+45)%90-45
        if abs(phi-ang)>44 and abs(phi-ang)<136:w,h=h,w
        boxes.append((x,y,w,h,phi,fill))
    if len(boxes)!=1:return
    x,y,w,h,t,fill=boxes[0]
    span=488.
    m=cv2.getRotationMatrix2D((x/scale,y/scale),t,span/w*scale)
    m[:,2]+=[span*.5-x/scale,span*h/(2*w)-y/scale]
    b=cv2.warpAffine(image,m,(int(span),int(span*h/w)),flags=cv2.INTER_CUBIC)
    return b,cv2.invertAffineTransform(m),float(t),float(fill)

def layout(a):
    """Require physical digit cells, dotted decimal, adjoining short unit and a separate baseline."""
    h,w=a.shape[:2]
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    if np.percentile(gray,80)-np.percentile(gray,8)<60:return
    mask=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
    con=cv2.connectedComponentsWithStats(mask)[2][1:]
    cells=sorted([(x,y,x+dx,y+dy)for x,y,dx,dy,n in con if n>.0025*w*h and .11*h<dy<.35*h
                     and .10*h<y<.68*h and .12*dy<dx<.94*dy])
    if not 3<=len(cells)<=7:return
    cells=np.array(cells,dtype='f')
    ht=cells[:,3]-cells[:,1];H=np.median(ht)
    if ht.min()<.82*ht.max()or np.ptp(cells[:,3])>.36*H:return
    if np.any(cells[1:,0]<cells[:-1,2]-.045*H):return
    x,y=cells[:,:2].min(0);r,b=cells[:,2:].max(0)
    if x<.015*w or r-x<.39*w:return
    symbols=[(xx,yy,xx+dx,yy+dy)for xx,yy,dx,dy,n in con if
             .04*H<xx-r<.34*H and .30*H<dy<.89*H and .52<dx/dy<3.1 and
             y-.24*H<yy<y+.47*H and n>.17*dx*dy]
    if len(symbols)!=1:return
    # Check for a separate minus sign rather than dropping it as page decoration.
    if any(yy>=y-.08*H and yy+dy<b+.14*H and xx+dx<x and dx>.12*H and .045*H<dy<.48*H
           for xx,yy,dx,dy,n in con):return
    dots=[]
    for k,(u,v)in enumerate(zip(cells,cells[1:]),1):
        for xx,yy,dx,dy,n in con:
            if (u[2]<xx+dx/2<v[0]and .058*H<dy<.33*H and .58<dx/dy<1.52 and
                -.085*H<u[3]-(yy+dy)<.23*H and n>.36*dx*dy):dots.append(k)
    if len(dots)!=1:return
    if not any(dx>.40*w and dy<.54*H and b<yy+dy<b+1.63*H for xx,yy,dx,dy,n in con):return
    return cells.tolist(),symbols[0],dots[0],(x,y,r,b),H

def printed_unit(tile,rect,folder,expired):
    x,y,r,b=rect
    mid=np.array([x+r,y+b])*.5
    tags=[dict(xy=mid,axes=np.diag([k*(r-x),k*(b-y)]))for k in (.78,.85,.92,1.)]
    votes=lt.inspect_many(tile,tags,folder,expired,True)
    useful=[s for s in votes if s and s['hits']>=5 and s['score']>.46 and s['runner']<.24]
    if len(useful)<2 or len(set(s['word'].upper()for s in useful))!=1:return
    word=useful[0]["word"]
    match=re.fullmatch(r"([mkµ]?[VA])([aAdD][cC])",word)
    if not match or match[1] not in UNIT_QUANTITY:return
    return match[1],word,len(useful)

def read(reader,image,p):
    from .field_review import publish_unit
    from .digital_quantity import box_ocr
    folder=reader.root/'models';expired=reader._over_budget
    if (expired() or p.get('value')is not None or p.get('display_state')or p.get('unit')
        or p.get('target_face') or p.get('status')!='unreadable' or
        not (folder/lt.LARGE).is_file() or not (folder/'ocr/english_g2.pth').is_file()):return
    found=regions(image)
    if found is None:return
    tile,inv,theta,fill=found
    physical=layout(tile)
    if not physical:return
    cells,symbol,dot,rect,H=physical
    imprint=printed_unit(tile,symbol,folder,expired)
    if not imprint or expired():return
    unit,spelling,count=imprint
    x,y,r,b=rect
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    top=max(0,round(y-.31*H));bottom=round(b+.12*H)
    right=round(.5*(r+symbol[0]))
    roi=gray[top:bottom,:right]
    ocr=reader.pointer.ocr;readings=[]
    outer=gray[max(0,round(y-.43*H)):round(b+.09*H),:round(.35*r+.65*symbol[0])]
    for data in (roi,outer,cv2.resize(roi,None,fx=.79,fy=.79,interpolation=cv2.INTER_AREA),
                 cv2.GaussianBlur(roi,(3,3),.9)):
        if expired():return
        words=ocr.readtext(data,detail=1,min_size=7,paragraph=False,allowlist="0123456789+-.")
        if len(words)!=1:continue
        poly,word,c=words[0]
        if c<.61 or not re.fullmatch(NUMBER,word):continue
        if word.startswith(('-','+')) or '.' not in word or word.index('.')!=dot:return
        if len(word)-1!=len(cells):return
        readings.append((word,round(float(c),4)))
    if len(readings)<2 or max(c for _,c in readings)<.82 or len({word for word,_ in readings})>1:return
    words=box_ocr(ocr,tile)
    if graphic_page_state(words,tile.shape[0])or any(
        re.search(r'\b(?:hold|memory|recall|history|setup|stored|paused)\b',s,re.I)
        and conf>.4 for s,conf,box in words) or expired():return
    def project(b):
        l,t,r,d=b
        pts=np.array([[l,t],[l,d],[r,t],[r,d]])@inv[:,:2].T+inv[:,2]
        pts=pts/np.array(image.shape[1::-1])
        return np.clip(np.r_[pts.min(0),pts.max(0)],0,1).tolist()
    rect=project(rect)
    text=readings[0][0]
    result=dict(kind="digital",status="candidate",read_path="matrix_screen_ocr",
        text=text,value=float(text),unit=None,bbox=rect,primary_row_bbox=rect,screen_bbox=project(
        [0,0,tile.shape[1],tile.shape[0]]),displays_found=1,screen_confidence=None,experimental=True,
        confidence=None,confidence_calibrated=False,acceptance_passed=False,alarm=None,
        screen_review=dict(method="rectified_graphic_window",color_fill=round(fill,3),
        rotation_deg=round(theta,2),cells=len(cells),decimal_index=dot,passes=len(readings)))
    return publish_unit(inspection_result(result),unit,'graphical_row_and_symbol',project(symbol),
                        dict(reads=count,mark=spelling))
