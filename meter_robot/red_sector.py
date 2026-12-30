"""Read a coloured moving shaft by counting photographed scale graduations."""
from itertools import combinations
import re

import cv2
import numpy as np
from scipy.signal import find_peaks

from .electrical_scale import _electrical_unit, _tokens
from .sector_print import scale_numbers, visible_unit
from .unit_glyph import isolated_glyph


def red_shafts(photo):
    blue,green,red=cv2.split(photo.astype('float32'))
    chroma=red-.52*green-.48*blue
    chroma-=cv2.GaussianBlur(chroma,(0,0),6)
    mask=(chroma>max(5.,float(np.quantile(chroma,.90)))).astype('uint8')
    h,w=mask.shape
    lines=cv2.HoughLinesP(mask,1,np.pi/360,21,minLineLength=max(15,.075*w),maxLineGap=5)
    gray=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY)
    edges=cv2.createLineSegmentDetector().detect(cv2.createCLAHE(3.,(5,5)).apply(gray))[0]
    candidates=[] if lines is None else list(lines[:,0])
    if edges is not None:
        candidates.extend(p for p in edges[:,0] if np.linalg.norm(p[:2]-p[2:])>.077*w)
    ranked=[]
    for line in candidates:
        tip,base=np.asarray(line,dtype=float).reshape(2,2)
        if tip[1]>base[1]:tip,base=base,tip
        axis=base-tip
        length=np.linalg.norm(axis)
        if axis[1]<.24*length or min(tip[0],base[0])<.04*w or max(tip[0],base[0])>.96*w:continue
        direction=axis/length
        side=np.array([-direction[1],direction[0]])
        positions=tip+np.linspace(.03,.97,41)[:,None]*axis
        offsets=np.arange(-5,6)
        grid=(positions[:,None]+offsets[None,:,None]*side).astype('f')
        samples=cv2.remap(chroma,grid[:,:,0],grid[:,:,1],cv2.INTER_LINEAR)
        background=np.maximum(samples[:,:1],samples[:,-1:])
        strength=np.maximum(0,samples-background)
        contrast=strength.max(1)
        if np.quantile(contrast,.30)<2.7:
            luma=cv2.remap(gray,grid[:,:,0],grid[:,:,1],cv2.INTER_LINEAR).astype('f')
            trough=np.minimum(luma[:,:1],luma[:,-1:])-luma
            core=trough.argmax(1)
            if np.quantile(trough.max(1),.30)<12 or np.median(samples[np.arange(len(core)),core])<1.1:continue
            strength=np.maximum(0,trough)
            contrast=np.minimum(trough.max(1)*.25,18.)
        xy=positions+((strength@offsets)/np.maximum(strength.sum(1),1))[:,None]*side
        middle=xy.mean(0)
        _,_,axes=np.linalg.svd(xy-middle,full_matrices=False)
        fitted=axes[0] if axes[0]@direction>0 else -axes[0]
        ranked.append((length*np.sqrt(max(0,np.median(contrast))),middle-fitted*length/2,middle+fitted*length/2))
    unique=[]
    for score,tip,base in sorted(ranked,key=lambda o:-o[0]):
        if any(np.linalg.norm(tip-a)+np.linalg.norm(base-b)<35 for _,a,b in unique):continue
        unique.append((score,tip,base))
        if len(unique)>=10:break
    return unique


PHI=np.arange(-1.37,1.371,.0022,dtype=np.float32)
COS=np.cos(PHI[:,None])
SIN=np.sin(PHI[:,None])
BAND=np.linspace(.965,1.04,9,dtype=np.float32)[None,:,None]


def polar_measure(gray,center,radius,direction,side,rays,labels,extend=False):
    xy=(center+rays*radius).astype('f')
    sampled=cv2.remap(gray,xy[:,:,0],xy[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    signal=-sampled.mean(1)
    peaks,_=find_peaks(signal,distance=4,prominence=max(3.,np.ptp(signal)*.038))
    if len(peaks)<8:return None
    angles=PHI[peaks]
    observations=[]
    for value,point in labels:
        vector=point-center
        if not .76<np.linalg.norm(vector)/radius<1.40:continue
        angle=np.arctan2(vector@side,-vector@direction)
        if abs(angle)>1.33:continue
        j=int(np.argmin(abs(angles-angle)))
        if abs(angles[j]-angle)<.086:observations.append((value,j,angle))
    if len(observations)<3:return None
    if any(a[0]==b[0] and abs(a[2]-b[2])>.15 for a,b in combinations(observations,2)):return None
    estimates=[]
    for trio in combinations(observations,3):
        vals,indices,_=np.asarray(sorted(trio,key=lambda e:e[1])).T
        indices=indices.astype(int)
        if min(np.diff(indices))<2 or min(vals)<0 or max(vals)==0:continue
        if not (min(np.diff(vals))>0 or max(np.diff(vals))<0):continue
        lo,hi=indices[0],indices[-1]
        if angles[lo]>.018 or angles[hi]<-.018:
            if not extend or angles[0]>=0 or angles[-1]<=0:continue
            gap=max(angles[lo],-angles[hi])
            if gap>min(.64,1.22*np.min(np.diff(angles[indices]))):continue
            lo=min(lo,int(np.searchsorted(angles,0))-1)
            hi=max(hi,int(np.searchsorted(angles,0)))
        local=angles[lo:hi+1]
        gaps=np.diff(local)
        pitch=np.median(gaps)
        if not .009<pitch<.13:continue
        count=np.rint(gaps/pitch)
        error=abs(gaps/pitch-count)
        if min(count)<1 or max(count)>2 or np.mean(error)>.14 or max(error)>.47 or (count>1).sum()>2:continue
        grid=np.r_[0,np.cumsum(count)]
        numbered=grid[indices-lo]
        steps=np.diff(vals)/np.diff(numbered)
        if not np.allclose(steps[0],steps[1],rtol=.04):continue
        step=abs(steps[0])
        mantissa=step/10**np.floor(np.log10(step))
        if np.min(abs(mantissa-np.array([1,2,2.5,5,10])))>.035:continue
        value=vals[0]+(np.interp(0.,local,grid)-numbered[0])*steps[0]
        estimates.append((len(local),value,step,vals))
    if not estimates:return None
    best=max(estimates,key=lambda q:q[0])
    if any(abs(row[1]-best[1])>.45*best[2] for row in estimates):return None
    return dict(value=float(best[1]),values=best[3].tolist(),minor_step=float(best[2]),tick_count=best[0])


def recover_bank(gray,tip,base,labels,extend=False,geometry=None):
    if len(labels)<3:return None
    axis=base-tip
    length=np.linalg.norm(axis)
    direction=axis/length
    side=np.array([-direction[1],direction[0]])
    loc=np.array([point for _,point in labels])
    near=loc[np.linalg.norm(loc-tip,axis=1)<gray.shape[1]*.58]
    if len(near)<3:return None
    width=(near-tip)@side
    if not extend and (max(width)<3 or min(width)>-3):return None
    rays=((-COS*direction+SIN*side)[:,None]*BAND).astype('f')
    answers=[]
    for depth in np.arange(max(48,length*.72),min(max(gray.shape)*1.18,length*9.5),7.):
        center=tip+direction*depth
        if geometry is not None and np.linalg.norm(center-geometry['center'])>.12*geometry['radius']:
            continue
        offsets=(-36,-28,-21,-16,-12,-8,-4,0,4,9,16,24) if extend else (-13,-9,-5,-3,2,6,11,19,28,38)
        for offset in offsets:
            result=polar_measure(gray,center,depth+offset,direction,side,rays,labels,extend)
            if result:answers.append((result,depth,offset))
    if len(answers)<2:return None
    peak=max(q[0]['tick_count'] for q in answers)
    top=[q for q in answers if q[0]['tick_count']>=max(8,peak-1)]
    if len({q[1] for q in top})<2:return None
    step=top[0][0]['minor_step']
    numbers=[q[0]['value'] for q in top]
    if any(abs(q[0]['minor_step']-step)>.03*step for q in top) or np.ptp(numbers)>.65*step:return None
    median=float(np.median(numbers))
    best=min(top,key=lambda q:abs(q[0]['value']-median))
    return dict(best[0],value=median,cross=tip-direction*best[2],
                hub=tip+direction*best[1],radius=best[1]+best[2])


def targeted_numbers(photo,ocr):
    """Rectify small printed numerals individually. Require two OCR views to agree."""
    gray=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    binary=cv2.adaptiveThreshold(gray,1,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,35,8)
    _,labels,stats,_=cv2.connectedComponentsWithStats(binary)
    pieces=[]
    for i,(x,y,b,hh,area) in enumerate(stats[1:],1):
        if not .021*h<=hh<=.118*h or not .15<=b/hh<=1.38 or not .10<area/(b*hh)<.87:continue
        if y<2 or y+hh>.67*h or x<3 or x+b>w-3:continue
        pieces.append((x,y,b,hh,i))
    if not 3<=len(pieces)<=110:return []
    groups=[]
    for item in sorted(pieces):
        x,y,b,hh,i=item
        possible=[g for g in groups if abs((g[-1][1]+g[-1][3]/2)-(y+hh/2))<.85*max(hh,g[-1][3]) and
                  -.15*hh < x-g[-1][0]-g[-1][2]<.53*hh and .57<g[-1][3]/hh<1.65]
        if possible:possible[-1].append(item)
        else:groups.append([item])
    if len(groups)>64:return []
    centers=[];cells=[];boxes=[]
    for group in groups:
        if len(group)>4:continue
        l=min(v[0] for v in group);t=min(v[1] for v in group)
        r=max(v[0]+v[2] for v in group);b=max(v[1]+v[3] for v in group)
        cx=(l+r)/2;cy=(t+b)/2
        # Any dot or sign adjacent to the tall components makes an integer crop ambiguous.
        margin=max(2,round((b-t)*.26))
        if any(.10*(b-t)<=sh<.36*(b-t) and sw<.52*(b-t) and area>=max(5,.016*(b-t)**2)
               and l-margin<=sx+sw/2<=r+margin and t+.23*(b-t)<=sy+sh/2<=b+.13*(b-t)
               and (sx<l or sx+sw>r or sh/sw<.55)
               for sx,sy,sw,sh,area in stats[1:]):continue
        observed=labels[t:b,l:r]
        glyph=np.isin(observed,[v[4] for v in group]).astype('uint8')*255
        padding=round(max(b-t,r-l)*.58)+2
        glyph=cv2.copyMakeBorder(glyph,padding,padding,padding,padding,cv2.BORDER_CONSTANT)
        centers.append(np.array([cx/w,cy/h]))
        for angle in (0.,float(np.clip(np.degrees(np.arctan2(cx-w*.52,h*.85-cy)),-39,39))):
            center=((glyph.shape[1]-1)/2,(glyph.shape[0]-1)/2)
            rotated=cv2.warpAffine(glyph,cv2.getRotationMatrix2D(center,angle,1),glyph.shape[::-1])
            gx,gy,gw,gh=cv2.boundingRect((rotated>70).astype('uint8'))
            cw=max(2,min(107,round(36*gw/gh)))
            tile=np.full((52,117),255,'uint8')
            tile[8:44,5:5+cw]=255-cv2.resize(rotated[gy:gy+gh,gx:gx+gw],(cw,36))
            cells.append(tile);boxes.append((5,5+cw+4,4,48))
    high={}
    for start in range(0,len(cells),28):
        batch=cells[start:start+28]
        rects=[[l,r,t+j*52,b+j*52] for j,(l,r,t,b) in enumerate(boxes[start:start+len(batch)])]
        raw=ocr.recognize(np.vstack(batch),horizontal_list=rects,free_list=[],detail=1,
                          allowlist='0123456789.AV-ABCDEFGHIJKLMNOPQRSTUVWXYZ',batch_size=1)
        for poly,word,confidence in raw:
            j=min(len(batch)-1,int(np.mean(np.asarray(poly),axis=0)[1]//52))
            if not word.isdigit() or confidence<.76 or len(word)>4:continue
            if len(word)>1 and word.startswith('0'):continue
            high.setdefault((start+j)//2,[]).append((word,confidence))
    words=[(hits[0][0],min(q[1] for q in hits),centers[i]) for i,hits in high.items()
           if len(hits)==2 and hits[0][0]==hits[1][0]]
    # Partial characters of a slanted multi-digit legend can land in separate boxes.
    return [word for i,word in enumerate(words) if all(i==j or
            np.linalg.norm((word[2]-other[2])*[w,h])>.045*w for j,other in enumerate(words))]


def read_red_sector(photo,tokens,ocr=None,shafts=None):
    gray=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY)
    size=np.array(gray.shape[::-1])
    shafts=red_shafts(photo) if shafts is None else shafts
    if not shafts:return None
    if any(conf>.68 and re.fullmatch(r'(?:[+-]?\d+(?:[.,]\d+)?(?:ma|µa|μa|ua|mv|kv|ka|a|v)|[x×]\d+|hz|kpa|bar|psi)',
                                     word.lower().replace(' ','').strip()) for word,conf,_ in tokens):return None
    unit=_electrical_unit(tokens)
    if unit and not visible_unit(photo,tokens,unit[0]):unit=None
    if unit is None:
        if any(conf>.65 and re.fullmatch(r'(?:[mkµuμ][av]|[x×].+)',word.lower().strip())
               for word,conf,_ in tokens):return None
        blue,green,red=cv2.split(photo.astype('f'))
        color=(red-np.maximum(blue,green)>7).astype('uint8')
        if np.mean(color)>.21:return None
        cleaned=cv2.inpaint(gray,cv2.dilate(color,np.ones((3,3),'uint8')),3,cv2.INPAINT_TELEA)
        glyph=isolated_glyph(cleaned,tokens) or isolated_glyph(gray,tokens)
        if glyph is None:return None
        unit=(glyph[0],1.)
    labels=scale_numbers(tokens,size)
    if len(labels)<3 and ocr is not None:
        labels=scale_numbers(tokens+targeted_numbers(photo,ocr),size)
    if not 3<=len(labels)<=20:return None
    from .shaft_alignment import scale_geometry, visible_shaft
    geometry=scale_geometry(photo,labels)
    if geometry is not None:
        # The fan centre comes from many printed ticks, never from the short
        # candidate itself. Recover a dark shaft even when red contrast failed.
        shafts=list(shafts)+geometry['recovered']
    options=[]
    for rank,(_,tip,base) in enumerate(shafts):
        support=None
        if geometry is not None:
            support=visible_shaft(photo,tip,base,geometry['center'],geometry['radius'])
            if support is None:continue
        estimate=recover_bank(gray,tip,base,labels,geometry=geometry)
        if estimate is None and rank==0 and np.linalg.norm(base-tip)<.19*size[0]:
            # A partially hidden short shaft is frequently only two pixels
            # across. Keep both admissible edges of its red ink in the fit.
            blue,green,red=cv2.split(photo.astype('f'))
            ink=red-.5*(blue+green)
            samples=tip+np.linspace(.12,.8,19)[:,None]*(base-tip)
            def strength(offset):
                points=(samples+[offset,0]).reshape(-1,1,2).astype('f')
                return np.median(cv2.remap(ink,points,None,cv2.INTER_LINEAR))
            central=strength(0)
            alternatives=[]
            if central>7:
                for shift in (-1.,1.):
                    if strength(shift)<max(5,.5*central):continue
                    observed=recover_bank(gray,tip+[shift,0],base,labels,geometry=geometry)
                    if observed:alternatives.append(observed)
            if alternatives:
                estimate=alternatives[0]
                if any(abs(q['value']-estimate['value'])>.4*estimate['minor_step'] for q in alternatives):return None
        if estimate is None:continue
        crossing=estimate.pop('cross')
        hub=estimate.pop('hub');radius=estimate.pop('radius')
        from .sector_print import radial_needle
        polar_angles=np.arctan2([p[1]-hub[1] for _,p in labels],[p[0]-hub[0] for _,p in labels])
        dark=radial_needle(gray,hub,radius,polar_angles)
        if dark is not None:
            colored_angle=np.arctan2(crossing[1]-hub[1],crossing[0]-hub[0])
            if dark[0]>24 and abs(np.angle(np.exp(1j*(dark[1]-colored_angle))))>.14:return None
        options.append(dict(estimate,unit=unit[0],value=estimate['value']*unit[1],
                            values=(np.asarray(estimate['values'])*unit[1]).tolist(),
                            minor_step=estimate['minor_step']*unit[1],
                            pivot=((support['base'] if support else base)/size).tolist(),
                            tip=(crossing/size).tolist()))
    if not options:
        if geometry is None:return None
        # Recover the visible dark needle on the independently fitted fan when
        # the coloured-line search only found ticks. This is angular reading,
        # not necessarily a verified count of every minor graduation.
        from .sector_print import read_graduations
        recovered=read_graduations(photo,tokens)
        if recovered is None:return None
        support=visible_shaft(photo,np.array(recovered['tip'])*size,
                              np.array(recovered['pivot'])*size,geometry['center'],geometry['radius'])
        if support is None:return None
        return dict(value=recovered['value'],unit=recovered['unit'],values=recovered['anchors'],
                    pivot=(support['base']/size).tolist(),tip=recovered['tip'],
                    tick_count=recovered['tick_edges'],minor_step=None,
                    minor_ticks_verified=recovered['minor_ticks_verified'],
                    agreement_tolerance=.02*np.ptp(recovered['anchors']),
                    geometry_method='independent_graduation_fan',
                    visible_radius_interval=support['visible_radius_interval'])
    best=max(options,key=lambda e:e['tick_count'])
    if any(abs(a['value']-best['value'])>best['minor_step']*.5 for a in options):return None
    return best


def read_colored_panel(image,ocr):
    """Accept a complete BGR frame or a window, returning geometry in input coordinates."""
    from .sector_face import rectangular_face
    h,w=image.shape[:2]
    if min(w,h)<45:return None
    flat=np.float32([[0,0],[479,0],[479,399],[0,399]])
    scene=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    identified=rectangular_face(image)
    windows=[(scene,False)] if identified is None else [(identified[0],True),(scene,False)]
    answers=[]
    for corners,rectify in windows:
        matrix=cv2.getPerspectiveTransform(corners,flat)
        photo=cv2.warpPerspective(image,matrix,(480,400)) if rectify else cv2.resize(
            image,(480,400),interpolation=cv2.INTER_AREA if w>=480 and h>=400 else cv2.INTER_LINEAR)
        shafts=red_shafts(photo)
        if not shafts or shafts[0][0]<130:continue
        tokens=[]
        hit=None
        for rotation in (0,-18,18):
            tokens.extend(_tokens(ocr,photo,660,rotation))
            if rotation==0:
                hit=read_red_sector(photo,tokens,ocr,shafts)
                if hit is not None:
                    break
        if hit is None:
            hit=read_red_sector(photo,tokens,ocr,shafts)
        if hit is None:continue
        inverse=np.linalg.inv(matrix)
        for key in ('pivot','tip'):
            p=inverse@np.r_[np.asarray(hit[key])*[480,400],1.]
            hit[key]=(p[:2]/p[2]/[w,h]).tolist()
        hit['rectified']=rectify
        answers.append(hit)
    if not answers:return None
    best=max(answers,key=lambda e:e['tick_count'])
    tolerance=best.get('agreement_tolerance',.5*(best['minor_step'] or 0.))
    if any(a['unit']!=best['unit'] or abs(a['value']-best['value'])>tolerance for a in answers):
        return None
    return best

def isolated_red_shaft(photo):
    """A single thin band with two visible ends inside the photograph."""
    b,g,r=cv2.split(photo.astype('int16'))
    mask=(r-np.maximum(g,b)>28).astype('uint8')
    if mask.mean()>.12:return None
    h,w=mask.shape
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    fits=[]
    for i,(x,y,ww,hh,area) in enumerate(stats[1:],1):
        if area<35 or hh<.13*h or min(x,y)<2 or x+ww>=w-2 or y+hh>=h-2:continue
        yy,xx=np.where(labels==i)
        points=np.column_stack((xx,yy))
        mid=points.mean(0)
        _,s,axes=np.linalg.svd(points-mid,full_matrices=False)
        if s[0]<15*max(s[1],1):continue
        extent=(points-mid)@axes[0]
        ends=sorted((mid+axes[0]*v for v in np.quantile(extent,[.015,.985])),key=lambda p:p[1])
        if np.ptp(extent)>.15*max(h,w):fits.append(ends)
    return fits[0] if len(fits)==1 else None


def read_extended_red_bank(image,ocr):
    """Count a visible, continuous tick sequence past the last legible numeral."""
    from .sector_print import radial_needle
    h,w=image.shape[:2]
    size=np.maximum(1,np.rint(np.array([w,h])*520/max(w,h))).astype(int)
    photo=cv2.resize(image,tuple(size),interpolation=cv2.INTER_AREA)
    shaft=isolated_red_shaft(photo)
    if shaft is None:return None
    tokens=[t for width,angle in [(680,0),(780,-18),(780,18)] for t in _tokens(ocr,image,width,angle)]
    unit=_electrical_unit(tokens)
    if unit is None or unit[1]!=1 or not visible_unit(image,tokens,unit[0]):return None
    labels=scale_numbers(tokens,size)
    if not 3<=len(labels)<=12:return None
    gray=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY)
    hit=recover_bank(gray,*shaft,labels,extend=True)
    if hit is None:return None
    hub=hit['hub'];cross=hit['cross']
    angles=np.array([np.arctan2(*(point-hub)[::-1]) for _,point in labels])
    competitor=radial_needle(gray,hub,hit['radius'],angles)
    if competitor is not None:
        angle=np.arctan2(*(cross-hub)[::-1])
        if competitor[0]>24 and abs(np.angle(np.exp(1j*(competitor[1]-angle))))>.14:return None
    return dict(kind='pointer',status='candidate',value=hit['value'],unit=unit[0],anchor_values=hit['values'],
                minor_ticks_verified=True,minor_step=hit['minor_step'],tick_count=hit['tick_count'],
                pivot_xy_normalized=(hub/size).tolist(),tip_xy_normalized=(cross/size).tolist(),
                read_path='continuous_red_tick_bank',experimental=True,confidence=None,confidence_calibrated=False,
                alarm=None,acceptance_passed=False)
