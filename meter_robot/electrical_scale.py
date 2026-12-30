"""Read a sector dial from visible numeral centres and a contiguous segmented needle."""
import math
import re
from itertools import combinations
import cv2
import numpy as np
from .dial_labels import printed_unit
from .pointer_mask import SIZE


def sector_scale(tokens):
    """Coordinates are normalized to the resized detection crop, with y increasing down."""
    units={printed_unit(word) for word,conf,_ in tokens if conf>=.78 and
           printed_unit(word) in {'A','mA','µA','V','mV','kV'}}
    if len(units)!=1:return None
    marks=[]
    for word,confidence,xy in tokens:
        candidate=word.strip(' "\'~_=[]').rstrip(' -_')
        if confidence<.80 or xy[1]>.80 or not re.fullmatch(r'(?:0|[1-9]\d*)(?:[.,]\d+)?',candidate):
            continue
        marks.append((float(candidate.replace(',','.')),*xy))
    if not 3<=len(marks)<=10:return None
    marks=np.array(sorted(marks))
    increments=np.diff(marks[:,0])
    if min(increments)<=0:return None
    steps=increments/min(increments)
    if max(steps)>4 or max(abs(steps-np.round(steps)))>.025:return None
    dx=np.diff(marks[:,1])
    if not (np.all(dx>.045) or np.all(dx<-.045)):return None
    if np.ptp(marks[:,1])<.27:return None
    spacing=np.linalg.norm(np.diff(marks[:,1:],axis=0),axis=1)/steps
    if max(spacing)>1.70*min(spacing):return None
    return marks,next(iter(units))


def intersect_sector(marks, mask):
    """Only use a long, narrow mask that physically reaches a numbered interval."""
    _,labels,stats,_=cv2.connectedComponentsWithStats((mask>.48).astype(np.uint8))
    choices=[]
    for index,area in enumerate(stats[1:,4],1):
        if area<12:continue
        y,x=np.where(labels==index)
        points=np.column_stack((x,y))/SIZE
        mid=points.mean(0)
        _,sv,axes=np.linalg.svd(points-mid,full_matrices=False)
        if sv[0]<5*max(sv[1],.002):continue
        axis=axes[0]
        extent=(points-mid)@axis
        length=np.ptp(extent)
        if length<.17:continue
        crossings=[]
        for a,b in zip(marks,marks[1:]):
            edge=b[1:]-a[1:]
            matrix=np.column_stack((axis,-edge))
            if abs(np.linalg.det(matrix))<.035:continue
            along,fraction=np.linalg.solve(matrix,a[1:]-mid)
            if not 0<=fraction<=1:continue
            cross=mid+along*axis
            if np.linalg.norm(points-cross,axis=1).min()>.11:continue
            # A live needle approaches the scale from its hub below the tick arc.
            base=mid+axis*(extent.max() if abs(extent.max()-along)>abs(extent.min()-along) else extent.min())
            if base[1]-cross[1]<.10:continue
            value=float(a[0]+fraction*(b[0]-a[0]))
            crossings.append((value,base,cross))
        if len(crossings)==1:choices.append((length,*crossings[0]))
    choices.sort(key=lambda hit:-hit[0])
    if not choices:return None
    if len(choices)>1 and choices[1][0]>.62*choices[0][0] and abs(choices[0][1]-choices[1][1])>.025*np.ptp(marks[:,0]):
        return None
    _,value,base,cross=choices[0]
    precision=-math.floor(math.log10(min(np.diff(marks[:,0]))/10))
    return float(round(value,precision)),base*SIZE,cross*SIZE


def _tokens(ocr,image,width,rotation=0):
    h,w=image.shape[:2]
    factor=width/max(h,w)
    view=cv2.resize(image,(max(1,round(w*factor)),max(1,round(h*factor))),interpolation=cv2.INTER_CUBIC)
    matrix=cv2.getRotationMatrix2D(((view.shape[1]-1)/2,(view.shape[0]-1)/2),rotation,1)
    if rotation:
        view=cv2.warpAffine(view,matrix,view.shape[1::-1],borderMode=cv2.BORDER_REPLICATE)
    tokens=ocr.readtext(view,detail=1,paragraph=False,text_threshold=.38,low_text=.20,
                        min_size=7,mag_ratio=1.35)
    inverse=cv2.invertAffineTransform(matrix)
    return [(s,float(conf),((inverse@np.r_[np.mean(poly,axis=0),1])/view.shape[1::-1]))
            for poly,s,conf in tokens]


def _electrical_unit(tokens):
    known={'a':'A','amp':'A','ampere':'A','v':'V','volt':'V','volts':'V',
           'ma':'mA','ka':'kA','ua':'µA','µa':'µA','μa':'µA','kv':'kV','mv':'mV'}
    found=set()
    for word,confidence,_ in tokens:
        if confidence<.67:continue
        folded=word.casefold().strip(' ~_:;').replace(' ','')
        if re.fullmatch(r'\d+(?:[.,]\d+)?(?:ma|µa|μa|ua|mv|kv|ka|a|v)',folded):
            # A unit beside a terminal or range value may select a different scale.
            return None
        mult=re.fullmatch(r'[×x](10|100|1000)(mv|v|ma|a)',folded)
        if mult:found.add((known[mult[2]],float(mult[1])))
        elif folded in known:found.add((known[folded],1.))
    return next(iter(found)) if len(found)==1 else None


def candidate_scales(tokens):
    """Find a contiguous physical sequence among legends and numerals read at several rotations."""
    pool=[]
    for word,conf,xy in sorted(tokens,key=lambda item:-item[1]):
        word=word.strip(' \t\'"~_=[]').rstrip(' -_')
        if not re.fullmatch(r'(?:0|[1-9]\d{0,3})(?:[.,]\d{1,2})?',word) or conf<.54:continue
        if min(xy)<.012 or max(xy)>.97:continue
        value=float(word.replace(',','.'))
        if any(value==other[0] and np.linalg.norm(xy-other[1:3])<.045 for other in pool):continue
        pool.append(np.array([value,*xy,conf]))
    if not 3<=len(pool)<=22:return []
    scale_groups=[]
    # At least three printed values in arithmetic progression and in spatial order.
    for trio in combinations(pool,3):
        group=np.array(sorted(trio,key=lambda entry:entry[0]))
        gaps=np.diff(group[:,0]);step=min(gaps)
        if step<=0 or max(gaps)/step>2 or abs(max(gaps)/step-round(max(gaps)/step))>.02:continue
        vectors=np.diff(group[:,1:3],axis=0)
        lengths=np.linalg.norm(vectors,axis=1)
        if min(lengths)<.055 or max(lengths)>.65 or sum(lengths)<.24:continue
        if vectors[0]@vectors[1]/np.prod(lengths)<-.14:continue
        per_tick=lengths/gaps
        if max(per_tick)>2.05*min(per_tick):continue
        # Two distinct scales in the same numeric interval must not silently agree by chance.
        scale_groups.append(group)
    return scale_groups


def _line(mask):
    _,labels,stats,_=cv2.connectedComponentsWithStats((mask>.48).astype(np.uint8))
    lines=[]
    for i,area in enumerate(stats[1:,4],1):
        if area<9:continue
        y,x=np.where(labels==i)
        pts=np.column_stack((x,y))/SIZE
        mid=pts.mean(0);_,s,axes=np.linalg.svd(pts-mid,full_matrices=False)
        if s[0]<4.7*max(s[1],.003):continue
        axis=axes[0];depth=(pts-mid)@axis
        a,b=np.quantile(depth,[.015,.985])
        if b-a>=.12:lines.append((b-a,mid,axis,a,b))
    return lines


def _image_lines(image,mask):
    """A long straight intensity edge must also be covered by the needle segmentation."""
    gray=cv2.cvtColor(cv2.resize(image,(SIZE,SIZE)),cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,40,110)
    expanded=cv2.dilate((mask>.45).astype(np.uint8),np.ones((5,5),np.uint8))
    lines=cv2.HoughLinesP(edges*expanded,1,np.pi/360,threshold=20,minLineLength=SIZE*.17,maxLineGap=5)
    if lines is None:return []
    result=[]
    for x,y,r,b in lines[:,0]:
        ends=np.array([[x,y],[r,b]],dtype=float)/SIZE
        delta=ends[1]-ends[0];length=np.linalg.norm(delta);axis=delta/length
        samples=np.linspace(ends[0]*SIZE,ends[1]*SIZE,35).round().astype(int)
        if np.mean(expanded[samples[:,1],samples[:,0]])<.90:continue
        result.append((length,ends.mean(0),axis,-length/2,length/2))
    return sorted(result,key=lambda l:-l[0])[:4]


def _intersections(groups,line):
    length,mid,axis,lo,hi=line;results=[]
    for group in groups:
        # A sector needle radiates from the centre of its scale. A projected
        # numeral arc with a centre far off the line is unsafe for interpolation.
        xy=group[:,1:3]
        slopes=2*np.diff(xy,axis=0)
        if abs(np.linalg.det(slopes))>.002:
            center=np.linalg.solve(slopes,np.diff(np.sum(xy**2,axis=1)))
            radius=np.linalg.norm(center-xy[0])
            distance=abs(np.array([-axis[1],axis[0]])@(center-mid))
            if radius<1.2 and distance>.34*radius:continue
        crossings=[]
        for a,b in zip(group,group[1:]):
            edge=b[1:3]-a[1:3]
            mat=np.column_stack((axis,-edge))
            if abs(np.linalg.det(mat))<.045:continue
            along,t=np.linalg.solve(mat,a[1:3]-mid)
            if not -.015<=t<=1.015:continue
            near=min(abs(along-lo),abs(along-hi))
            if near>min(.17,length*.68):continue
            base=mid+axis*(hi if abs(along-hi)>abs(along-lo) else lo)
            cross=mid+along*axis
            val=float(a[0]+t*(b[0]-a[0]))
            crossings.append((val,base,cross))
        if len(crossings)!=1:continue
        v,base,cross=crossings[0]
        step=min(np.diff(group[:,0]))
        score=np.mean(group[:,3])+.2*np.linalg.norm(group[0,1:3]-group[-1,1:3])
        results.append((v,step,base,cross,group,score))
    return results


def _mask_reading(tokens,first,second,image=None):
    unit=_electrical_unit(tokens)
    groups=candidate_scales(tokens)
    if not unit or not groups:return None
    # More than one credible numeric range implies that jack/selector state is required.
    if any(max(g[:,0])>=8*max(h[:,0]) and
           np.linalg.norm(g[0,1:3]-h[0,1:3])<.17 and np.linalg.norm(g[-1,1:3]-h[-1,1:3])<.17
           for g in groups for h in groups):return None
    options=[]
    first_lines=_line(first);second_lines=_line(second)
    if image is not None:
        first_lines+=_image_lines(image,first)
        second_lines+=_image_lines(image,second)
    for ln in first_lines:
        for other in second_lines:
            normal=np.array([-ln[2][1],ln[2][0]])
            if abs(ln[2]@other[2])<.989 or abs(normal@(other[1]-ln[1]))>.035:continue
            a=_intersections(groups,ln);b=_intersections(groups,other)
            for x in a:
                for y in b:
                    if not np.array_equal(x[4],y[4]) or abs(x[0]-y[0])>.10*x[1]:continue
                    options.append(x)
    if not options:return None
    best=max(options,key=lambda h:h[-1])
    # Distinct plausible rings, contradictory labels or alternate needle components.
    if any(abs(item[0]-best[0])>max(.20*min(best[1],item[1]),.006*np.ptp(best[4][:,0]))
           for item in options if item[-1]>=best[-1]-.12):return None
    value,step,base,cross,marks,_=best
    precision=-math.floor(math.log10(step/10))
    return float(round(value,precision)*unit[1]),unit[0],marks[:,0]*unit[1],base*SIZE,cross*SIZE


def read_electrical_face(reader,image):
    """Cross-check segmentation and independently visible graduated scale geometry."""
    from .sector_print import read_graduations,visible_unit
    tokens=_tokens(reader.ocr,image,680)
    physical=read_graduations(image,tokens)
    if physical is not None:
        return reader.graduation_result(physical)
    for angle in (-18,18):
        tokens+=_tokens(reader.ocr,image,780,angle)
    physical=read_graduations(image,tokens)
    if physical is not None:
        return reader.graduation_result(physical)
    _,first=reader.mask.probabilities(image)
    if not (_line(first) or _image_lines(image,first)):return None
    if reader.sector_mask is None:
        from .pointer_mask import NeedleMask
        reader.sector_mask=NeedleMask(device=reader.device,weights='pointer_mask_sector.pt',model_dir=reader.root/'models')
    _,second=reader.sector_mask.probabilities(image)
    if not (_line(second) or _image_lines(image,second)):return None
    hit=_mask_reading(tokens,first,second,image)
    if hit is None:return None
    value,unit,values,base,tip=hit
    if not visible_unit(image,tokens,unit):return None
    result=reader.result(value,unit,values,base,tip,'electrical_multiview_scale',len(values))
    result.update(pivot_kind='visible_needle_base',tip_kind='intersection_with_label_arc')
    return result
