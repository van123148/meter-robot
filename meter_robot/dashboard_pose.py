"""Read a dashboard tachometer using physical shaft contrast and nearby printed graduations."""
from functools import cached_property
from pathlib import Path
import re

import cv2
import numpy as np

from .mixed_dial import drive_units
from .drive_legend import DriveLegend, LABELS, legend_pixels
from .drive_graduations import radial_segments, local_graduations
from .circular_reading import tracks


def text_strips(image,hub,radius,ocr,reader):
    """Locate short rows by their aligned character strokes, then read each row independently."""
    h,w=image.shape[:2];a=np.maximum(0,np.floor(hub-1.24*radius)).astype(int)
    b=np.minimum([w,h],np.ceil(hub+1.24*radius)).astype(int)
    crop=image[a[1]:b[1],a[0]:b[0]]
    if min(crop.shape[:2],default=0)<20:return []
    scale=225./radius
    gray=cv2.resize(crop.max(2),None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    if np.median(gray)>130:gray=255-gray
    low=cv2.GaussianBlur(gray,(0,0),7)
    detail=cv2.subtract(gray,low);threshold=max(10,int(np.percentile(detail,91)*.58))
    mask=np.uint8(detail>threshold)*255
    patches=[];boxes=[];glyphs=[]
    for width in (5,11):
        merged=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_RECT,(width,1)))
        _,_,stats,_=cv2.connectedComponentsWithStats(merged)
        for x,y,ww,hh,area in stats[1:]:
            if not (5<=hh<=38 and 2.2<ww/hh<19 and 19<ww<252 and area/(ww*hh)>.20):continue
            l=max(0,x+width//2-2);r=min(gray.shape[1],x+ww-width//2+2)
            t=max(0,y-2);bottom=min(gray.shape[0],y+hh+2)
            q=np.array([l,t,r,bottom])
            if any(np.max(abs(q-old))<max(4,.31*hh) for old in boxes):continue
            p=gray[t:bottom,l:r]
            ink=legend_pixels(p)
            if ink is None:continue
            boxes.append(q);patches.append(p);glyphs.append(ink)
    if not glyphs or reader.model is None:return []
    import torch
    with torch.inference_mode():
        prob=reader.model(torch.from_numpy(np.stack(glyphs))[:,None].float()/255).softmax(1).numpy()
    rows=[(i,LABELS[int(pp.argmax())],float(pp.max())) for i,pp in enumerate(prob)
          if pp.max()>=.78 and LABELS[int(pp.argmax())].startswith(('rpm','x'))]
    rows=sorted(rows,key=lambda e:-e[2])[:18]
    if not rows:return []
    strip=np.full((len(rows)*48,320),255,np.uint8);regions=[]
    for j,(i,_,_) in enumerate(rows):
        p=patches[i];lo,hi=np.percentile(p,[3,97])
        p=np.uint8(255-np.clip((p.astype('f')-lo)*255/max(1,hi-lo),0,255))
        width=min(310,max(10,round(34*p.shape[1]/p.shape[0])))
        strip[j*48+4:j*48+38,4:width+4]=cv2.resize(p,(width,34),interpolation=cv2.INTER_CUBIC)
        regions.append([0,width+8,j*48,j*48+42])
    out=[]
    for coords,text,confidence in ocr.recognize(strip,horizontal_list=regions,free_list=[],allowlist='xX×*0123456789IlOoDrRpPaAmMiInN/-',batch_size=8,detail=1):
        j=int(np.mean(np.asarray(coords)[:,1])//48)
        if not 0<=j<len(rows):continue
        i,label,probability=rows[j];l,t,r,bottom=boxes[i]
        box=np.array([[l,t],[r,t],[r,bottom],[l,bottom]],dtype=float)/scale+a
        hint=re.sub(r'\s+','',text.casefold())
        if re.search(r'[vlm]/min',hint):continue
        rpm=bool(re.search(r'rpm|[ra]pm|r[/il]mi[nm]|1/min|u/min',hint))
        numeric=hint.replace('o','0').replace('d','0').replace('i','1').replace('l','1')
        numeral=re.search(r'(?:[x*×t]|^)(10{1,3})(?![0-9])',numeric)
        factor=label.split('x')[-1] if 'x' in label else None
        confirmed=[]
        if 'rpm' in label and rpm:confirmed.append('rpm')
        if factor and numeral and factor==numeral[1] and (re.search(r'[x*×]',hint) or probability>=.97 and confidence>.23):
            confirmed.append('x'+factor)
        if confirmed:out.append((box,' '.join(confirmed),max(.5,float(confidence),probability)))
    return out


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def angle_of(vector):
    return np.arctan2(vector[..., 1], vector[..., 0])


def bezel_candidates(image):
    h,w=image.shape[:2];scale=min(1.,560/max(h,w))
    gray=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),None,fx=scale,fy=scale)
    d=min(gray.shape)
    circles=cv2.HoughCircles(cv2.GaussianBlur(gray,(5,5),1.2),cv2.HOUGH_GRADIENT,1.4,max(12,.13*d),
                             param1=84,param2=32,minRadius=max(8,int(.115*d)),maxRadius=int(.58*d))
    return [] if circles is None else circles[0,:4]/scale


def hub_circle(image,estimated,radius):
    h,w=image.shape[:2]
    a=np.maximum([0,0],np.floor(estimated-.39*radius)).astype(int)
    b=np.minimum([w,h],np.ceil(estimated+.39*radius)).astype(int)
    patch=image[a[1]:b[1],a[0]:b[0]]
    if min(patch.shape[:2],default=0)<12:return estimated
    factor=100/radius
    gray=cv2.resize(cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY),None,fx=factor,fy=factor)
    circles=cv2.HoughCircles(cv2.GaussianBlur(gray,(3,3),.8),cv2.HOUGH_GRADIENT,1.2,8,
                             param1=66,param2=16,minRadius=5,maxRadius=23)
    if circles is None:return estimated
    centers=circles[0,:,:2]/factor+a
    distances=np.linalg.norm(centers-estimated,axis=1)
    best=np.argmin(distances+.16*abs(circles[0,:,2]-13)/factor)
    return centers[best] if distances[best]<.18*radius else estimated


def shaft_ray(image, hub, radius, suggested):
    """Contrast the shaft against both flanks at four distances from the pivot."""
    angles = np.deg2rad(np.arange(-180, 180, .5, dtype='f'))
    axis = np.column_stack((np.cos(angles), np.sin(angles)))
    side = np.column_stack((-axis[:, 1], axis[:, 0]))
    distances = radius * np.linspace(.23, .88, 32, dtype='f')
    rays = hub + axis[:, None] * distances[None, :, None]
    def samples(offset):
        grid = np.float32(rays + side[:, None] * offset)
        return cv2.remap(image,grid[...,0],grid[...,1],cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype('f')
    middle = samples(0)
    profiles = []
    for width in (.039, .075):
        left, right = samples(max(1.5, width*radius)), samples(-max(1.5, width*radius))
        # Require a line distinct from both adjacent regions, including on a blue-lit dial.
        difference = np.minimum(np.linalg.norm(middle-left,axis=2), np.linalg.norm(middle-right,axis=2))
        bands = np.stack([np.mean(part,axis=1) for part in np.split(difference,4,axis=1)])
        profiles.append(.55*bands.min(0) + .45*bands.mean(0))
    strength = np.maximum(*profiles)
    rank = strength * (.76 + .24*np.exp(-.5*(wrap(angles-suggested)/.43)**2))
    top = int(np.argmax(rank))
    other = abs(wrap(angles-angles[top])) > np.deg2rad(15)
    if strength[top] < 18 or rank[top] < 1.08 * rank[other].max():
        return None
    close = abs(wrap(angles-angles[top])) < np.deg2rad(3.5)
    weights = np.maximum(rank[close]-.75*rank[top], 0)
    theta = np.angle(np.sum(weights*np.exp(1j*angles[close])))
    return float(theta), round(float(strength[top]),2)


def align_with_blade(image,hub,radius,shaft):
    """Project a slightly displaced pivot onto the long edges of the same physical needle."""
    angle,contrast=shaft;h,w=image.shape[:2]
    a=np.maximum(0,np.floor(hub-1.4*radius)).astype(int)
    b=np.minimum([w,h],np.ceil(hub+1.4*radius)).astype(int)
    scale=135/radius
    view=cv2.resize(image[a[1]:b[1],a[0]:b[0]],None,fx=scale,fy=scale,interpolation=cv2.INTER_LINEAR)
    segments=radial_segments(view)
    if segments is None:return hub,shaft
    mid,directions,length=segments;origin=(hub-a)*scale;diff=mid-origin
    theta=angle_of(directions);theta+=np.where(np.cos(theta-angle)<0,np.pi,0)
    unit=np.column_stack([np.cos(theta),np.sin(theta)]);norm=np.column_stack([-unit[:,1],unit[:,0]])
    along=(diff*unit).sum(1);perp=(diff*norm).sum(1)
    keep=(abs(wrap(theta-angle))<.31)&(length>39)&(along>.22*135)&(along<.91*135)&(abs(perp)<.20*135)
    ids=np.flatnonzero(keep)
    if not len(ids):return hub,shaft
    first=ids[np.argmax(length[ids])]
    group=ids[(abs(wrap(theta[ids]-theta[first]))<.105)&(abs(perp[ids]-perp[first])<.11*135)]
    if len(group)<2 and length[first]<.65*135:return hub,shaft
    offset=np.average(norm[group]*perp[group,None],weights=length[group],axis=0)/scale
    new=hub+offset
    aligned=shaft_ray(image,new,radius,angle)
    if (aligned and abs(wrap(aligned[0]-theta[first]))<.095 and aligned[1]>=.86*contrast):
        return new,aligned
    return hub,shaft


def face_tokens(image, hub, radius, ocr):
    h,w=image.shape[:2]
    low=np.maximum(0,np.floor(hub-1.34*radius)).astype(int)
    high=np.minimum([w,h],np.ceil(hub+1.34*radius)).astype(int)
    l,t=low; r,b=high
    if min(r-l,b-t)<32:return []
    crop=image[t:b,l:r]
    scale=640/max(crop.shape[:2])
    view=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC if scale>1 else cv2.INTER_AREA)
    gray=view.max(axis=2)
    lo,hi=np.percentile(gray,[2,99])
    gray=np.uint8(np.clip((gray.astype('f')-lo)*255/max(hi-lo,1),0,255))
    if np.median(gray)<120:gray=255-gray
    words=[]
    options=dict(detail=1,paragraph=False,width_ths=.13,text_threshold=.35,low_text=.17,mag_ratio=1.4,min_size=6)
    for source in (view,gray):
        for box,word,conf in ocr.readtext(source,**options):
            words.append((np.asarray(box,dtype=float)/scale+low,word,float(conf)))
    return words


def ring_glyphs(image,hub,radius,ocr):
    """Recognize isolated printed numerals which the scene text detector joined to a tick."""
    a=np.maximum(0,np.floor(hub-1.27*radius)).astype(int)
    b=np.minimum(image.shape[1::-1],np.ceil(hub+1.27*radius)).astype(int)
    scale=145/radius
    crop=cv2.resize(image[a[1]:b[1],a[0]:b[0]],None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    gray=crop.max(2)
    if np.median(gray)<125:gray=255-gray
    gray=cv2.normalize(gray,None,0,255,cv2.NORM_MINMAX)
    bw=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,29,11)
    _,_,stats,_=cv2.connectedComponentsWithStats(bw)
    candidates=[]
    for x,y,w,h,area in stats[1:]:
        pos=a+np.array([x+w/2,y+h/2])/scale
        dist=np.linalg.norm(pos-hub)/radius
        if not (.60<dist<1.30 and 8<=h<=39 and 4<=w<=43 and .22<=w/h<=1.47 and .16<=area/(w*h)<=.82):continue
        # A long thin tick can look exactly like a '1' when seen without its neighbors.
        score=abs(dist-1)+.45*abs(h/145-.15)
        candidates.append((score,x,y,w,h))
    ordered=sorted(candidates)[:24]; records=[];patches=[];positions=[]
    for _,x,y,w,h in ordered:
        piece=gray[max(0,y-2):y+h+2,max(0,x-2):x+w+2]
        width=max(8,round(34*piece.shape[1]/piece.shape[0]))
        fitted=cv2.resize(piece,(width,34),interpolation=cv2.INTER_CUBIC)
        pad=cv2.copyMakeBorder(fitted,4,4,4,4,cv2.BORDER_CONSTANT,value=255)
        patches.append(pad);positions.append(np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]],float)/scale+a)
    if not patches:return []
    strip=np.full((len(patches)*48,max(q.shape[1] for q in patches)),255,np.uint8);boxes=[]
    for i,patch in enumerate(patches):
        h,w=patch.shape;strip[i*48:i*48+h,:w]=patch;boxes.append([0,w,i*48,i*48+h])
    for coords,word,score in ocr.recognize(strip,horizontal_list=boxes,free_list=[],allowlist='0123456789',detail=1,batch_size=8):
        if score<.83 or not re.fullmatch(r'[023456789]',word):continue
        i=int(np.mean(np.asarray(coords)[:,1])//48)
        if 0<=i<len(positions):records.append((positions[i],word,float(score)*.78))
    return records


def calibrate(hub, landmarks, confidence, words, radius):
    """Assign each visible number to its learned position, retaining the actual printed coordinates."""
    values = {}
    for box,word,score in words:
        text=word.strip(" `'\u0022~_{}[]()|")
        if not re.fullmatch(r'[0-9]{1,5}',text) or score < .35:continue
        p=np.mean(box,axis=0); d=np.linalg.norm(p-hub)/radius
        if .48 < d < 1.46:
            val=int(text)
            if val==0 and len(text)>1:continue
            values.setdefault(val,[]).append((p,score))
    fits=[]
    for step in (1,5,10,100,500,1000,2000):
        matched={}
        for i,point in enumerate(landmarks):
            if confidence[i]<.4:continue
            for p,score in values.get(i*step,[]):
                d=np.linalg.norm(p-point)/radius
                angular=abs(wrap(angle_of(p-hub)-angle_of(point-hub)))
                if d>.52 or angular>.46:continue
                weight=score*np.exp(-1.8*d)
                if weight>matched.get(i,(0,None))[0]:matched[i]=(float(weight),p)
        fit=sum(q[0] for i,q in matched.items() if i>0)
        fits.append((fit,step,matched))
    fit,step,matches=max(fits,key=lambda row:row[0])
    result={i:p for i,(_,p) in matches.items()} if fit>=.30 else {}
    # Instruments can print 5,10,15 or extend past the last landmark the pose head knows.
    # Build an independent ring from actual OCR positions and compare its support.
    factor=140./radius
    observed=[]
    for value,positions in values.items():
        for p,score in sorted(positions,key=lambda item:-item[1]):
            q=(p-hub)*factor
            if score>=.47 and not any(v==value and np.linalg.norm(q-pos)<9 for v,pos in observed):
                observed.append((value,q))
    if len(observed)>=3:
        for n,_,angles,vals,rad in tracks(observed,np.zeros(2)):
            if angles[-1]<=angles[0] or n<max(3,len(result)) or not .60<rad/140<1.35:continue
            increments=np.diff(vals).astype(int)
            spacing=int(np.gcd.reduce(increments))
            if spacing<1 or max(increments)>4*spacing:continue
            ring={}
            for val,theta in zip(vals,angles):
                options=values[int(val)]
                pos,_=min(options,key=lambda pair:abs(wrap(angle_of(pair[0]-hub)-theta)))
                ring[int(round(val/spacing))]=pos
            if len(ring)>len(result) or not result:return spacing,ring
    return (step,result) if result else (None,{})


def legend_evidence(image, hub, radius, position, words, ocr, legend_reader):
    """Read a short legend again at native aspect ratio, including weak local text detections."""
    interior=[w for w in words if np.linalg.norm(w[0].mean(axis=0)-hub)<1.13*radius]
    candidates=list(interior)
    patches=[]
    for box,word,score in interior:
        hint=word.lower().replace(' ','')
        if len(hint)<3 or not re.search(r'min|rpm|[ra]pm|[0oOdD]{2}|^x.{2}',hint):continue
        a,b=box.min(0),box.max(0)
        if b[0]-a[0]>1.3*(b[1]-a[1]) and min(b-a)>3:
            patches.append((a,b,word))
    h,w=image.shape[:2]
    locations=[(position[:2],[.64,.31])] if position[2]>=.45 else []
    zero=next((b.mean(0) for b,s,c in words if s.strip()=='0' and c>.72 and
               .64*radius<np.linalg.norm(b.mean(0)-hub)<1.36*radius),None)
    if zero is not None:locations.append((zero+[0,.15*radius],[.31,.16]))
    for xy,half in locations:
        lo=np.maximum([0,0],np.floor(xy-radius*np.asarray(half))).astype(int)
        hi=np.minimum([w,h],np.ceil(xy+radius*np.asarray(half))).astype(int)
        crop=image[lo[1]:hi[1],lo[0]:hi[0]]
        if min(crop.shape[:2],default=0)>=8:
            gray=crop.max(2);bottom,top=np.percentile(gray,[3,98])
            gray=np.uint8(np.clip((gray.astype('f')-bottom)*255/max(1,top-bottom),0,255))
            if np.median(gray)<128:gray=255-gray
            scale=min(6.,440/crop.shape[1])
            view=cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
            for box,word,score in ocr.readtext(view,min_size=4,width_ths=.11,detail=1,paragraph=False,
                                                mag_ratio=1.5,text_threshold=.32,low_text=.16):
                pts=np.asarray(box)/scale+lo
                candidates.append((pts,word,float(score)))
                a,b=pts.min(0),pts.max(0)
                if b[0]-a[0]>1.45*(b[1]-a[1]):patches.append((a,b,word))
    unique=[];glyphs=[];hints=[]
    for a,b,hint in patches:
        if any(np.max(abs(np.r_[a,b]-p))<max(3,.12*(b[1]-a[1])) for p in unique):continue
        unique.append(np.r_[a,b])
        if len(unique)>6:break
        l,t=np.maximum(0,np.floor(a)).astype(int);r,bt=np.minimum([w,h],np.ceil(b)).astype(int)
        crop=image[t:bt,l:r]
        if min(crop.shape[:2],default=0)<4:continue
        glyph=legend_pixels(crop)
        if glyph is not None:glyphs.append(glyph);hints.append(hint.lower())
        gray=crop.max(2);lo,hi=np.percentile(gray,[2,98])
        gray=np.uint8(np.clip((gray.astype('f')-lo)*255/max(1,hi-lo),0,255))
        if np.median(gray)<128:gray=255-gray
        zoom=min(6.,max(1.,44/gray.shape[0]))
        gray=cv2.resize(gray,None,fx=zoom,fy=zoom,interpolation=cv2.INTER_CUBIC)
        for _,word,score in ocr.recognize(gray,allowlist='0123456789oOIxX*×rRpPmMiInNuU/lL-',detail=1):
            candidates.append((np.array([a,b]),word,float(score)))
    units,factor=drive_units(candidates)
    # A multiplier flanked by a legible rotation unit also disambiguates D/O/0 and I/l/1.
    # Require distinct recognitions of low-confidence text; never extend a missing zero.
    votes={}; rpm_votes=0; weak_spelling={}
    for _,word,score in candidates:
        s=re.sub(r'[\s.,]','',word.lower()).replace('×','x')
        if re.search(r'(?:[vml]/min)|km/h|mph',s):continue
        rotation=bool(re.search(r'rpm|r/min|1/min|u/min|min-1',s))
        if rotation and score>=.15:rpm_votes+=1
        hit=re.search(r'[x*]([1il][0od]{1,3})(?![a-z0-9])|[x*]([1il][0od]{1,3})(?=rpm|r/min|rimin|apm|1/min)',s)
        if hit and score>=.13:
            digits=hit.group(1) or hit.group(2);v=10**(len(digits)-1)
            votes[v]=votes.get(v,0)+(.95 if rotation and score>=.3 else min(.75,score+.15))
        standalone=re.fullmatch(r'[x*][1ilt]([o0]{1,3})',s)
        if standalone and score>=.055:
            v=10**len(standalone[1]);weak_spelling.setdefault(v,{})[s]=max(score,weak_spelling.get(v,{}).get(s,0))
    if rpm_votes>=2:units.add('rpm')
    for v,spellings in weak_spelling.items():
        if len(spellings)>=2 and max(spellings.values())>=.24:
            votes[v]=votes.get(v,0)+1.
    if votes:
        ranked=sorted(votes,key=votes.get,reverse=True)
        if votes[ranked[0]]>=1.0 and (len(ranked)==1 or votes[ranked[0]]>2*votes[ranked[1]]):
            factor=ranked[0]
    if glyphs and legend_reader.model is not None and ('rpm' not in units or not factor):
        import torch
        with torch.inference_mode():
            probs=legend_reader.model(torch.from_numpy(np.stack(glyphs))[:,None].float()/255).softmax(1).numpy()
        for hint,p in zip(hints,probs):
            label=LABELS[int(np.argmax(p))]
            if p.max()<.90 or not label.startswith(('rpm','x')):continue
            s=re.sub(r'\s+','',hint)
            if re.search(r'(?:v|l|m)/min',s):continue
            rotation=re.search(r'[ra]pm|r[/il|]mi?n|r[/il|]min|[1u]/min',s)
            power=re.search(r'[x*][t1ilr]([0ocd]{1,3})(?![0-9ocd])',s)
            if rotation and label.startswith('rpm'):units.add('rpm')
            if power and 'x' in label and int(label.split('x')[-1])==10**len(power[1]):
                if not factor:factor=int(label.split('x')[-1])
    if 'rpm' not in units or not factor:
        extra=text_strips(image,hub,radius,ocr,legend_reader)
        strip_units,strip_factor=drive_units(extra)
        units.update(strip_units)
        if not factor:factor=strip_factor
        candidates.extend(extra)
    return units,factor,[(w,round(c,2)) for _,w,c in candidates]


def read_arc(hub, ray, points):
    """Interpolate across the nearest clockwise neighbors, allowing unequal angular spacing."""
    inds=np.asarray(sorted(points),dtype=int)
    if len(inds)<3:return None
    angles=np.unwrap(angle_of(np.stack([points[i] for i in inds])-hub))
    # Reject folded or duplicated graduation rays.
    if np.any(np.diff(angles)<.035) or angles[-1]-angles[0]>2*np.pi-.03:return None
    pos=angles[0]+(ray-angles[0])%(2*np.pi)
    if pos>angles[0]+2*np.pi-.085:pos-=2*np.pi
    if pos<angles[0]-.085 or pos>angles[-1]+.085:return None
    k=int(np.clip(np.searchsorted(angles,pos,side='right')-1,0,len(inds)-2))
    if angles[k+1]-angles[k]>1.75:return None
    frac=float(np.clip((pos-angles[k])/(angles[k+1]-angles[k]),0,1))
    return float(inds[k]+frac*(inds[k+1]-inds[k])),[int(inds[k]),int(inds[k+1])]


def continuation(hub, ray, matched):
    """Extend by at most one graduation when three neighboring visible labels agree on pitch."""
    inds=np.array(sorted(matched))
    if len(inds)<3:return None
    a=np.unwrap(angle_of(np.stack([matched[i] for i in inds])-hub))
    for indices,angles in ((inds[:3],a[:3]),(inds[:-4:-1],a[:-4:-1])):
        diff=np.diff(angles)/np.diff(indices)
        if min(diff)<=.08 or max(diff)>1.22*min(diff) or np.max(abs(np.diff(indices)))>2:continue
        delta=wrap(ray-angles[0])/float(np.mean(diff))
        if delta*(indices[1]-indices[0])>=0 or abs(delta)>1.17:continue
        value=indices[0]+delta
        if -.12<=value<=max(inds)+1.17:
            return max(0,float(value)),[int(indices[0]),int(indices[1])]
    return None


def affine_arc(image,hub,radius,ray,matched):
    """Estimate foreshortening from confirmed numerals of one nearly equally spaced ring."""
    indices=np.array(sorted(matched))
    if len(indices)<5 or indices[-1]-indices[0]<4:return None
    coordinates=np.array([matched[i] for i in indices])
    phases=np.unwrap(angle_of(coordinates-hub))
    nominal=np.median(np.diff(phases)/np.diff(indices))
    if not .12<nominal<1.35:return None
    best=None
    for pitch in np.linspace(.78*nominal,1.22*nominal,23):
        if pitch*(indices[-1]-indices[0])>=5.98:continue
        theta=(indices-indices[0])*pitch
        design=np.column_stack([np.ones_like(theta),np.cos(theta),np.sin(theta)])
        if np.linalg.cond(design)>13:continue
        weights=np.linalg.lstsq(design,coordinates,rcond=None)[0];center=weights[0];axes=weights[1:].T
        singular=np.linalg.svd(axes,compute_uv=False)
        if singular[1]<.37*radius or singular[0]>1.75*radius or singular[0]/singular[1]>2.55:continue
        shift=np.linalg.norm(center-hub)/radius
        if shift>.24:continue
        # The leave-one-out residual penalizes fits supported by only one end mark.
        residual=coordinates-design@weights
        leverage=np.diag(design@np.linalg.pinv(design))
        loo=np.linalg.norm(residual,axis=1)/np.maximum(.08,1-leverage)/radius
        if np.max(loo)>.22 or np.median(loo)>.073:continue
        cost=np.mean(loo)+.12*shift
        if best is None or cost<best[0]:best=(cost,center,axes,singular[0]/singular[1])
    if best is None or best[3]<1.17:return None
    _,center,axes,_=best
    newshaft=shaft_ray(image,center,radius,ray)
    if newshaft is None or abs(wrap(newshaft[0]-ray))>.24:return None
    theta=newshaft[0];unit=np.array([np.cos(theta),np.sin(theta)])
    inverse=np.linalg.inv(axes)
    normmarks={int(i):inverse@(p-center) for i,p in zip(indices,coordinates)}
    direction=angle_of(inverse@unit)
    arc=read_arc(np.zeros(2),direction,normmarks)
    if arc is None:return None
    return arc,center,newshaft


class DashboardPose:
    def __init__(self,root,device='cpu'):
        self.weights=Path(root)/'models/dashboard_landmarks.pt'
        self.device=device
        self.legend=DriveLegend(root)

    @cached_property
    def model(self):
        from meter_robot.inference_yolo import YOLO
        return YOLO(str(self.weights)) if self.weights.is_file() else None

    def detect(self,image):
        if self.model is None:return None
        def on_crop(crop,origin):
            res=self.model.predict(crop,imgsz=448,device=self.device,conf=.30,verbose=False)[0]
            if not len(res.boxes):return None
            k=res.keypoints.data[0].cpu().numpy().copy();k[:,:2]+=origin
            return (float(res.boxes.conf[0]), k, res.boxes.xyxy[0].cpu().numpy()+np.tile(origin,2))
        det=on_crop(image,np.zeros(2))
        if det is not None:return det
        h,w=image.shape[:2]
        for x,y,r in bezel_candidates(image):
            low=np.maximum(0,np.floor([x-1.26*r,y-1.26*r])).astype(int)
            high=np.minimum([w,h],np.ceil([x+1.26*r,y+1.26*r])).astype(int)
            hit=on_crop(image[low[1]:high[1],low[0]:high[0]],low)
            if hit and hit[0]>=.57:return hit
        return None

    def measure(self,image,ocr,debug=None,proposal=None):
        det=proposal if proposal is not None else self.detect(image)
        learned={}
        if det is not None:
            result=self.read_face(image,ocr,*det,debug=learned)
            if debug is not None:debug.update(learned)
            if result is not None:return result
        # An unknown case shape may defeat the trained face detector. The fallback needs
        # an actual ordered printed ring and locally verified rotation text.
        h,w=image.shape[:2]
        for x,y,r in bezel_candidates(image)[:3]:
            center=np.array([x,y]);radius=.78*float(r)
            box=np.r_[np.maximum(0,center-r),np.minimum([w,h],center+r)]
            if det:
                main=det[1][0,:2];old_radius=np.linalg.norm(det[1][3:,:2]-main,axis=1)
                if np.linalg.norm(center-main)<.10*radius and abs(radius-np.median(old_radius))<.16*radius:continue
            trace={}
            points=np.zeros((14,3),dtype=float)
            points[0]=[x,y,1];points[1]=[x-radius,y,.7];points[2]=[x,y-.37*radius,.6]
            result=self.read_face(image,ocr,0,points,box,radius,trace)
            if debug is not None:debug.setdefault('bezel_attempts',[]).append(trace)
            if result and result['printed_number_count']>=3 and (result['unit']=='rpm' or result['multiplier']):
                result['face_source']='printed_ring_and_bezel'
                if (not result['unit'] and learned.get('units')==['rpm'] and learned.get('factor')==result['multiplier']
                        and np.linalg.norm(np.asarray(learned['hub'])-np.asarray(trace['hub']))<.21*radius):
                    result.update(unit='rpm',instrument_type_source='printed_legend')
                return result
        return None

    def read_face(self,image,ocr,score,keypoints,box,bezel_radius=None,debug=None,rectify=False):
        hub,tip=keypoints[:2,:2]; numbers=keypoints[3:,:2]; confidence=keypoints[3:,2]
        good=confidence>.68
        if not bezel_radius and (good.sum()<4 or min(keypoints[:2,2])<.55):return None
        radius=bezel_radius or float(np.median(np.linalg.norm(numbers[good]-hub,axis=1)))
        if radius<16:return None
        hub=hub_circle(image,hub,radius)
        predicted=angle_of(tip-hub)
        shaft=shaft_ray(image,hub,radius,predicted)
        if shaft:hub,shaft=align_with_blade(image,hub,radius,shaft)
        words=face_tokens(image,hub,radius,ocr)
        step,matched=calibrate(hub,numbers,confidence,words,radius)
        if len(matched)<4:
            glyphs=ring_glyphs(image,hub,radius,ocr)
            new_step,new_marks=calibrate(hub,numbers,confidence,words+glyphs,radius)
            if len(new_marks)>len(matched) and (step is None or step==new_step):
                step,matched=new_step,new_marks
        units,factor,legend_words=legend_evidence(image,hub,radius,keypoints[2],words,ocr,self.legend)
        if debug is not None:
            debug.update(detection=score,hub=hub.tolist(),radius=radius,pose_angle=float(predicted),
                         shaft=shaft, tokens=[[w,round(c,3),b.mean(axis=0).tolist()] for b,w,c in words],
                         factor=factor,units=sorted(units),step=step,matched={i:p.tolist() for i,p in matched.items()},
                         points=keypoints.tolist(),legend_words=legend_words)
        if shaft is None or step is None or (units and units!={'rpm'}):return None
        if step>=100 and factor is None and units=={'rpm'}:factor=1
        ray,contrast=shaft
        # Prefer the real printed labels if the needle is bracketed; predicted positions fill gaps.
        visible_arc=read_arc(hub,ray,matched)
        extra_arc=continuation(hub,ray,matched) if not visible_arc else None
        points={i:p for i,p in enumerate(numbers) if confidence[i]>.60}
        points.update(matched)
        arc=visible_arc or extra_arc or read_arc(hub,ray,points)
        if arc is None:return None
        idx,bracket=arc
        basis='printed_graduations' if visible_arc else 'local_pitch_continuation' if extra_arc else 'printed_step_with_predicted_graduations'
        if visible_arc:
            vals=np.array(sorted(matched));coordinates=np.stack([matched[i] for i in vals])
            ang=np.unwrap(angle_of(coordinates-hub))
            scale=min(1.,540/max(image.shape[:2]))
            small=cv2.resize(image,None,fx=scale,fy=scale) if scale<1 else image
            local=local_graduations(list(zip(vals,coordinates*scale)),hub*scale,ang,vals,radius*scale,ray,radial_segments(small))
            if local and abs(local['value']-idx)<.40:
                idx,bracket=local['value'],local['bracket'];basis='adjacent_printed_ticks'
        rectified=affine_arc(image,hub,radius,ray,matched) if rectify else None
        if rectified and basis!='adjacent_printed_ticks':
            (idx,bracket),hub,(ray,contrast)=rectified;basis='affine_printed_graduations'
        # Physical zero is invariant to the printed multiplier. Require the numeral itself
        # on this ring and a visible shaft aligned with it before using that identity.
        zero_on_print=(0 in matched and len(matched)>=3 and idx<=.105
                       and abs(wrap(ray-angle_of(matched[0]-hub)))<.080)
        if factor is None and not zero_on_print:return None
        value=0. if zero_on_print else round(idx*step*factor,2)
        if zero_on_print and factor is None:basis='observed_zero_graduation'
        h,w=image.shape[:2];end=hub+radius*np.array([np.cos(ray),np.sin(ray)])
        return dict(kind='pointer',status='candidate',value=value,unit='rpm' if units else None,
                    instrument_type='tachometer',instrument_type_source='printed_legend' if units else 'dial_appearance',
                    read_path='dashboard_landmarks_and_shaft',quantity='rotation_speed',
                    calibration_source=basis,
                    bbox=(box/[w,h,w,h]).tolist(),pivot_xy_normalized=(hub/[w,h]).tolist(),
                    tip_xy_normalized=(end/[w,h]).tolist(),local_anchor_values=[i*step*factor for i in bracket] if factor else [0],
                    printed_number_count=len(matched),printed_step=step,multiplier=factor,shaft_contrast=contrast,
                    face_source='learned_landmarks',estimate_only=True,acceptance_passed=False,alarm=None)

    def verify_existing_scale(self,image,prior,ocr):
        """Reuse the original reader's geometry after verifying the inscription on that same face."""
        h,w=image.shape[:2];size=np.array([w,h])
        pivot=prior.get('pivot_xy_normalized');tip=prior.get('tip_xy_normalized')
        if pivot is None or tip is None:return None
        pivot=np.asarray(pivot)*size;tip=np.asarray(tip)*size
        box=np.asarray(prior.get('bbox') or (0,0,1,1))*np.tile(size,2)
        extent=min(box[2:]-box[:2]);shaftlen=np.linalg.norm(tip-pivot)
        radius=float(np.clip(shaftlen,.29*extent,.55*extent))
        if radius<20:return None
        marks=np.zeros((14,3),float);marks[0]=[*pivot,1];marks[1]=[*tip,1]
        marks[2]=[*(pivot-[0,.40*radius]),.6]
        trace={};candidate=self.read_face(image,ocr,0,marks,box,radius,trace)
        if not trace:return None
        rpm=trace['units']==['rpm']
        factor=trace['factor']
        if not rpm and not (prior.get('instrument_type')=='tachometer' and factor):return None
        if candidate and candidate['printed_number_count']>=3:
            candidate['face_source']='existing_pointer_window'
            if candidate.get('calibration_source')=='adjacent_printed_ticks' or prior.get('read_path')!='local_angular_bracket':
                return candidate
        raw=prior.get('printed_value');anchors=prior.get('anchor_values') or []
        if (not factor or raw is None or not 0<=raw or prior.get('scale_selection_uncertain') or
                prior.get('read_path')!='local_angular_bracket' or len(anchors)!=2):
            return candidate
        if not all(0<=v<300 for v in anchors) or min(prior.get('anchor_ocr_confidence') or [0])<.68:
            return candidate
        # Require the printed anchor numbers to occur again in the targeted crop.
        printed={int(s.strip()) for s,c,_ in trace['tokens'] if c>.48 and s.strip().isascii() and s.strip().isdigit()}
        if not all(v in printed for v in anchors):return candidate
        if candidate and candidate['printed_number_count']>=3 and candidate['calibration_source']=='printed_graduations':
            local_width=np.ptp(candidate['local_anchor_values']) if len(candidate['local_anchor_values'])==2 else float('inf')
            if local_width<(anchors[1]-anchors[0])*factor:return candidate
        verified=dict(prior,value=round(raw*factor,2),unit='rpm' if rpm else None,quantity='rotation_speed',
                      instrument_type='tachometer',instrument_type_source='printed_legend' if rpm else 'dial_appearance',
                      read_path='printed_rotation_multiplier',multiplier=factor,
                      calibration_source='local_bracket_and_confirmed_multiplier',printed_anchors=anchors,
                      local_anchor_values=[v*factor for v in anchors],observed_scale_interval=[v*factor for v in anchors],
                      face_source='existing_pointer_window',estimate_only=True,acceptance_passed=False)
        return verified

    def separated_faces(self,image,prior,ocr):
        """Locate a rotation gauge inside a multi-instrument panel using its own unit and scale."""
        h,w=image.shape[:2];size=np.array([w,h]);bounds=[]
        detection=prior.get('classification') or {}
        if detection.get('bbox') is not None:bounds.append(detection['bbox'])
        bounds.extend((prior.get('localization') or {}).get('face_boxes') or [])
        found=[]
        for bounds_norm in bounds[:4]:
            l,t,r,b=np.array(bounds_norm)*np.tile(size,2)
            if (r-l)*(b-t)>.81*w*h or min(r-l,b-t)<45:continue
            pad=.06*np.array([r-l,b-t])
            low=np.maximum(0,np.floor([l,t]-pad)).astype(int);high=np.minimum(size,np.ceil([r,b]+pad)).astype(int)
            crop=image[low[1]:high[1],low[0]:high[0]];hh,ww=crop.shape[:2]
            candidate=self.measure(crop,ocr)
            if not candidate or candidate.get('unit')!='rpm' or candidate['printed_number_count']<3:continue
            for field in ('pivot_xy_normalized','tip_xy_normalized'):
                candidate[field]=((np.array(candidate[field])*[ww,hh]+low)/size).tolist()
            candidate['bbox']=((np.array(candidate['bbox'])*[ww,hh,ww,hh]+np.tile(low,2))/np.tile(size,2)).tolist()
            if any(np.linalg.norm(np.asarray(c['pivot_xy_normalized'])-candidate['pivot_xy_normalized'])<.08 for c in found):continue
            candidate['face_source']='localized_dashboard_instrument';found.append(candidate)
        return found[0] if len(found)==1 else None
