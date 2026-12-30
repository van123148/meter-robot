"""Local scale interpolation when the physical shaft obscures a printed numeral."""
import math
import re
from itertools import combinations

import cv2
import numpy as np

from .dial_labels import printed_unit, PASCALS
from .interrupted_shaft import interrupted_ray


def optical_shaft(gray, center, tip):
    """Refine a proposed direction on a long visible shaft, including both edges of a wide needle."""
    d = tip-center
    length = np.linalg.norm(d)
    if length < 33:
        return None
    axis = d/length
    edges = cv2.Canny(cv2.GaussianBlur(gray,(3,3),0),38,110)
    lines = cv2.HoughLinesP(edges,1,np.pi/360,max(13,round(.13*length)),
                            minLineLength=max(20,.26*length),maxLineGap=max(4,.055*length))
    if lines is None:
        return None
    candidates = []
    for line in lines[:,0]:
        a,b = line.reshape(2,2).astype(float)
        size = np.linalg.norm(b-a)
        u = (b-a)/size
        if u@axis < 0:
            u = -u
        if u@axis < .912:
            continue
        normal = np.array([-u[1],u[0]])
        offset = (a-center)@normal
        if abs(offset) > .32*length:
            continue
        origin = center+normal*offset
        limits = sorted([(a-origin)@u,(b-origin)@u])
        if limits[0] > .66*length or limits[1] < .55*length or limits[0] < -.7*length:
            continue
        samples = origin+np.linspace(.17,.92,54)[:,None]*length*u
        offsets = np.linspace(-.037,.037,11)*length
        coords = (samples[:,None]+offsets[None,:,None]*normal).astype('f')
        values = cv2.remap(gray,coords[:,:,0],coords[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(float)
        flank = np.minimum(values[:,0],values[:,-1])
        idx = values[:,2:-2].argmin(1)+2
        contrast = flank-values[np.arange(len(idx)),idx]
        support = np.mean(contrast>14)
        if support < .55 or np.median(contrast)<19:
            continue
        shift = np.median(offsets[idx[contrast>14]])
        score = support+.15*min(1.,size/length)+.0015*min(100.,np.median(contrast))-.15*abs(offset)/length
        candidates.append((score,origin+shift*normal,u))
    if not candidates:
        return None
    candidates.sort(reverse=True,key=lambda c:c[0])
    best,origin,u=candidates[0]
    close=[q for q in candidates if q[0]>=best-.05 and q[2]@u>.994
           and np.linalg.norm(q[1]-origin)<.07*length]
    direction=np.mean([q[2] for q in close],axis=0)
    return np.mean([q[1] for q in close],axis=0),direction/np.linalg.norm(direction),length


def numeral_boxes(gray, center, length):
    """Find isolated, upright printed numerals on a light dial without merging either scale ring."""
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25))
    ink=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,kernel)
    threshold=max(18,cv2.threshold(ink,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)[0]*.75)
    boxes=[]
    for cut in (max(1.65*threshold,.53*np.percentile(ink,99)),threshold):
        stats=cv2.connectedComponentsWithStats(np.uint8(ink>cut))[2][1:]
        for box in _group_boxes(stats,center,length):
            l,t,r,b,minus=box
            idx=next((i for i,(x,y,u,v,sg) in enumerate(boxes) if max(abs(l-x),abs(r-u),abs(t-y),abs(b-v))<.25*(b-t)),None)
            if idx is None:boxes.append(box)
            elif minus:boxes[idx]=(*boxes[idx][:4],True)
    return boxes


def _group_boxes(stats,center,length):
    parts=[]
    for x,y,w,h,area in stats:
        mid=np.array([x+.5*w,y+.5*h])
        if (.40*length < np.linalg.norm(mid-center) < 1.55*length
                and max(7,.040*length)<h<.22*length and .15*h<w<3.2*h and .11*w*h<area):
            parts.append((x,y,w,h))
    if len(parts)>180:
        return []
    boxes=[]
    for x,y,w,h in sorted(parts):
        row=[(x,y,w,h)]
        for u,v,a,b in sorted(parts):
            prev=row[-1]
            if u <= prev[0] or u-(prev[0]+prev[2])> .34*min(b,h):
                continue
            if .71<h/b<1.42 and abs(v+.5*b-y-.5*h)<.27*h:
                row.append((u,v,a,b))
        if len(row)>4:
            continue
        if any(xx<x and abs(yy+.5*hh-(y+.5*h))<.27*h and .71<h/hh<1.42
               and x-(xx+ww)<.34*min(hh,h) for xx,yy,ww,hh in parts):
            continue
        x0,y0 = min(e[0] for e in row),min(e[1] for e in row)
        r,b = max(e[0]+e[2] for e in row),max(e[1]+e[3] for e in row)
        # A distinct dash immediately before the group establishes the sign even
        # if OCR ignores punctuation. Do not take inclined ticks for dashes.
        minus=[]
        for j,k,a,hh,area in stats:
            if (-.05*h <= x0-(j+a) <= .33*h and abs(k+.5*hh-(y0+b)*.5) < .18*h
                    and .12*h<=a<=.50*h and .045*h<=hh<=.25*h and a>=1.5*hh and area>=.58*a*hh):
                minus.append(j)
        boxes.append((x0,y0,r,b, bool(minus)))
    return boxes


def printed_minus(gray, box):
    """Confirm a detached, occasionally slanted minus just before a printed numeral."""
    l,t,r,b=box
    height=b-t
    x=max(0,l-round(.74*height))
    if l-x<5:return False
    tile=gray[t:b,x:l]
    low,high=np.percentile(gray[t:b,x:r],[13,84])
    if high-low<23:return False
    centers=[]
    for fraction in (.34,.47,.60,.72):
        stats=cv2.connectedComponentsWithStats(np.uint8(tile<low+fraction*(high-low)))[2][1:]
        candidates=[]
        for left,top,w,h,area in stats:
            cx,cy=left+.5*w,top+.5*h
            if (left>0 and .13*height<=w<=.55*height and .055*height<=h<=.27*height
                    and 1.45<=w/h<=5.5 and area>=.61*w*h and .29*height<cy<.76*height
                    and 0<=l-x-left-w<=.34*height):
                candidates.append((cx,cy))
        if len(candidates)==1:centers.append(candidates[0])
    return len(centers)>=2 and np.ptp(centers,axis=0).max()<.09*height


def read_numerals(gray, boxes, ocr):
    """Recognize isolated glyph patches with a white margin, batching in one OCR strip."""
    tiles=[];valid=[]
    for l,t,r,b,minus in boxes:
        piece=gray[t:b,l:r]
        lo,hi=np.percentile(piece,[12,88])
        if hi-lo<25:
            continue
        # Preserve punctuation printed within connected components.
        piece=np.uint8(np.clip((piece.astype('f')-lo)*255/(hi-lo),0,255))
        width=max(8,round((r-l)*42/(b-t)))
        patch=cv2.resize(piece,(width,42),interpolation=cv2.INTER_CUBIC)
        tiles.append(cv2.copyMakeBorder(patch,5,5,7,7,cv2.BORDER_CONSTANT,value=255))
        valid.append((l,t,r,b,minus))
    readings=[]
    for i in range(0,len(tiles),24):
        batch=tiles[i:i+24]
        sheet=np.full((len(batch)*56,max(t.shape[1] for t in batch)),255,np.uint8)
        rects=[]
        for k,tile in enumerate(batch):
            sheet[56*k:56*k+52,:tile.shape[1]]=tile
            rects.append([0,tile.shape[1],56*k,56*k+52])
        hits=ocr.recognize(sheet,horizontal_list=rects,free_list=[],allowlist="0123456789.-",
                           detail=1,reformat=False)
        for poly,word,conf in hits:
            k=int(np.asarray(poly)[:,1].mean()//56)
            if not (0<=k<len(batch)) or conf<.73 or not re.fullmatch(r'-?\d{1,4}(?:\.\d{1,2})?',word):
                continue
            l,t,r,b,minus=valid[i+k]
            value=float(word)
            if minus or (value>0 and printed_minus(gray,[l,t,r,b])):value=-abs(value)
            readings.append((value, float(conf), [l,t,r,b]))
    return readings


def _ink(photo, box):
    l,t,r,b=box
    patch=photo[t:b,l:r].astype('f')
    g=patch.mean(axis=2)
    chroma=patch[:,:,2]-patch[:,:,1]
    delta=np.median(chroma[g<=np.percentile(g,30)])-np.median(chroma[g>=np.percentile(g,78)])
    return 'red' if delta>14 else 'plain'


def shaft_interruption(gray,hub,u,length):
    """Require visible collinear portions on both sides of an observed gap."""
    normal=np.array([-u[1],u[0]])
    xy=hub+length*np.linspace(.16,.93,54)[:,None]*u
    coords=(xy[:,None]+length*np.array([-.036,-.012,0,.012,.036])[None,:,None]*normal).astype('f')
    vals=cv2.remap(gray,coords[:,:,0],coords[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(float)
    ink=np.maximum(vals[:,0],vals[:,-1])-vals[:,1:-1].min(axis=1)
    gaps=np.flatnonzero(np.diff(np.r_[False,ink<10,False].astype(int))).reshape(-1,2)
    return any(b-a>=5 and a>=7 and b<=len(ink)-7 and np.median(ink[a-7:a])>22
               and np.median(ink[b:b+7])>22 for a,b in gaps)


def hidden_print(gray, hub, u, radius, glyph):
    """Look for numeral-sized ink extending beyond the shaft inside the ring of printed values."""
    mid=hub+radius*u
    dx=round(.67*glyph)
    x,y=np.rint(mid).astype(int)
    if dx<3 or x-dx<0 or y-dx<0 or x+dx>=gray.shape[1] or y+dx>=gray.shape[0]:
        return False
    yy,xx=np.mgrid[-dx:dx+1,-dx:dx+1]
    normal=xx*(-u[1])+yy*u[0]
    along=xx*u[0]+yy*u[1]
    tile=gray[y-dx:y+dx+1,x-dx:x+dx+1]
    dark=tile<np.percentile(tile,80)-max(15,.26*float(np.percentile(tile,80)-np.percentile(tile,8)))
    wings=(abs(normal)>.18*glyph)&(abs(normal)<.66*glyph)&(abs(along)<.60*glyph)
    count=np.count_nonzero(dark & wings)
    return .045*glyph**2<=count<=.69*glyph**2


def neighbour_scale(photo, gray, hub, u, length, readings, broken, unit_ink=None):
    normal=np.array([-u[1],u[0]])
    marks=[]
    for value,quality,box in readings:
        l,t,r,b=box
        rel=np.array([(l+r)/2,(t+b)/2])-hub
        angle=math.atan2(rel@normal,rel@u)
        radius=np.linalg.norm(rel)
        height=b-t
        ink=_ink(photo,box)
        if unit_ink is not None and ink!=unit_ink:
            continue
        # Ignore labels intersecting the visible or projected shaft.
        half=(abs(normal[0])*(r-l)+abs(normal[1])*height)*.5
        if rel@u>0 and abs(rel@normal)<half+.012*length:
            continue
        marks.append((angle,value,radius,height,ink,quality,box))
    candidates=[]
    for left,right in combinations(sorted(marks,key=lambda item:item[0]),2):
        a,v,r,h,ink,_,_=left
        z,q,s,k,other,_,_=right
        width=z-a
        if not (-1.32<a<-.04 and .04<z<1.32 and .17<width<2.15 and v!=q
                and ink==other and abs(r-s)<.18*min(r,s) and .60<h/k<1.65):
            continue
        slope=(q-v)/width
        near=[m for m in marks if m[4]==ink and abs(m[2]-(r+s)/2)<.18*min(r,s)
              and .61<2*m[3]/(h+k)<1.64
              and abs((m[1]-v)/slope-(m[0]-a))<min(.16,.175*width)]
        unique={}
        for m in sorted(near,key=lambda m:-m[5]):unique.setdefault(m[1],m)
        if len(unique)<3 or not (any(m[0]<a-.09 or m[0]>z+.09 for m in unique.values())):
            continue
        if any(a+.065<m[0]<z-.065 and m[1] not in (v,q) for m in unique.values()):
            continue
        values=sorted(unique);diff=np.diff(values)
        step=float(np.min(diff))
        if step<=0 or np.max(abs(diff/step-np.rint(diff/step)))>.06:
            continue
        gap=abs(q-v)/step
        if not 1<=gap<=3.05:
            continue
        value=v-a*slope
        missing_level=(value-min(v,q))/step
        crosses_label=(gap>=1.9 and .65<missing_level<gap-.65
                       and abs(missing_level-round(missing_level))<.32
                       and hidden_print(gray,hub,u,(r+s)/2,(h+k)/2))
        if not crosses_label and not broken:
            continue
        candidates.append((len(unique),min(left[5],right[5]),value,step,left,right,sorted(unique),bool(crosses_label)))
    if not candidates:
        return None
    candidates.sort(key=lambda p:(-p[0],-p[1],p[5][0]-p[4][0]))
    best=candidates[0]
    if any(abs(p[2]-best[2])>.25*best[3] for p in candidates if p[0]==best[0]):
        return None
    return best


def recover_occluded_scale(image, prior, ocr):
    if prior.get('anchor_source')=='matched_print' or prior.get('channels'):
        return prior
    seeded=(prior.get('read_path') in ('local_angular_bracket','electrical_scale_sequence')
            and all(prior.get(k) is not None for k in ('bbox','pivot_xy_normalized','tip_xy_normalized')))
    if seeded:
        area=prior['bbox']
    else:
        faces=(prior.get('localization') or {}).get('face_boxes') or []
        if prior.get('value') is not None or len(faces)!=1:
            return prior
        area=faces[0]
    h,w=image.shape[:2]
    l,t,r,b=np.clip(np.rint(np.array(area)*[w,h,w,h]),[0,0,0,0],[w,h,w,h]).astype(int)
    if min(r-l,b-t)<58:
        return prior
    scale=min(1.5,720/max(r-l,b-t))
    face=cv2.resize(image[t:b,l:r],None,fx=scale,fy=scale)
    gray=cv2.cvtColor(face,cv2.COLOR_BGR2GRAY)
    center=tip=line=None
    if seeded:
        center=(np.array(prior['pivot_xy_normalized'])*[w,h]-[l,t])*scale
        tip=(np.array(prior['tip_xy_normalized'])*[w,h]-[l,t])*scale
        line=optical_shaft(gray,center,tip)
    broken=line is None
    if broken:
        line=interrupted_ray(gray,center,tip)
    if line is None:
        return prior
    hub,u,length=line
    broken=broken or shaft_interruption(gray,hub,u,length)
    unresolved=prior
    if broken:
        unresolved=dict(prior,occlusion={'shaft_interrupted':True,'scale_numeral':None,'neighbours_verified':False})
        if prior.get('value') is None:
            unresolved['reason']='interrupted_shaft_without_verified_scale'
    boxes=numeral_boxes(gray,hub,length)
    if not 3<=len(boxes)<=110:return unresolved
    # Some dual-ring pressure dials print outer and inner labels in different inks.
    # Bind the candidate to the photographed unit legend before comparing ring values.
    unit=prior.get('unit')
    unit_ink=None
    if unit in PASCALS:
        words=ocr.readtext(face,detail=1,paragraph=False,text_threshold=.4,low_text=.22,mag_ratio=1.25,width_ths=.20)
        legends=[]
        for quad,word,score in words:
            if printed_unit(word)!=unit or score<.36:continue
            pts=np.array(quad)
            a,c=np.clip(pts.min(0).astype(int),0,face.shape[1::-1])
            d,e=np.clip(np.ceil(pts.max(0)).astype(int),0,face.shape[1::-1])
            if d>a and e>c:legends.append(_ink(face,[a,c,d,e]))
        if len(set(legends))!=1:return unresolved
        unit_ink=legends[0]
    readings=read_numerals(gray,boxes,ocr)
    found=neighbour_scale(face,gray,hub,u,length,readings,broken,unit_ink)
    if not found:return unresolved
    _,_,value,_,left,right,marks,covered=found
    unit_factor=prior.get('multiplier',1.) or 1.
    anchors=[left[1],right[1]]
    def on_scene(xy):
        return ((xy/scale+[l,t])/[w,h]).tolist()
    def middle(box):
        return (np.asarray(box[:2])+box[2:])*.5
    result=dict(prior,status='candidate',value=round(value*unit_factor,5),printed_value=value,
                bbox=list(area),confidence=None,confidence_calibrated=False,estimate_only=True,
                read_path='occlusion_neighbour_ticks',geometry_method='interrupted_collinear_shaft' if broken else 'visible_collinear_shaft',
                anchor_values=anchors,anchor_text=[str(v) for v in anchors],anchor_ocr_confidence=[left[5],right[5]],
                anchor_xy_normalized=[on_scene(middle(m[6])) for m in (left,right)],evidence_count=len(marks),
                scale_values=marks,anchor_source='visible_neighbour_numerals',reading_basis='with_unit' if unit else 'printed_scale',
                angular_fraction=-left[0]/(right[0]-left[0]),
                observed_scale_interval=sorted(v*unit_factor for v in anchors),
                pivot_xy_normalized=on_scene(hub),tip_xy_normalized=on_scene(hub+length*u),
                occlusion={'scale_numeral':covered,'shaft_interrupted':bool(broken),'neighbours_verified':True})
    result.pop('reason',None)
    return result
