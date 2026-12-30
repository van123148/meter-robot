"""Read a graduated dial from the printed numeric track and the visible radial shaft."""
from itertools import combinations
import re
import cv2
import numpy as np

from .dial_labels import printed_unit

SIZE=512
NUMBER=re.compile(r"[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)")
SPEED_UNITS={"km/h":"km/h","kmh":"km/h","mph":"mph","r/min":"rpm","1/min":"rpm","rpm":"rpm"}
WORDS={"sphygmomanometer":"sphygmomanometer","hygrometer":"hygrometer","humidity":"hygrometer","thermometer":"thermometer"}


def legends(tokens):
    units=set();multipliers=set();names=set()
    for _,word,conf in tokens:
        s=word.strip().casefold().replace(" ","").replace("×","x").replace("º","°")
        if conf<.38:continue
        for name,instrument in WORDS.items():
            if name in s:names.add(instrument)
        factor=re.search(r"[x*](10(?:0{0,3}))(?!\d)",s)
        if factor:
            multipliers.add(float(factor[1]))
            s=s[:factor.start()]+s[factor.end():]
        if conf<.54 or not s:continue
        unit=SPEED_UNITS.get(s) or {"°c":"°C","℃":"°C","°f":"°F","℉":"°F","%":"%","%rh":"%","kg":"kg","g":"g","lb":"lb","lbs":"lb","oz":"oz"}.get(s) or printed_unit(s)
        if unit:units.add(unit)
    if len(units)>1 or len(multipliers)>1:return None,1,None
    unit=next(iter(units),None)
    name=next(iter(names)) if len(names)==1 else None
    if not unit and name=="sphygmomanometer":unit="mmHg" if any("mmhg" in w.lower().replace(" ","") for _,w,_ in tokens) else None
    return unit,next(iter(multipliers),1.),name


def numbers_from(tokens):
    numbers=[]
    for box,word,conf in sorted(tokens,key=lambda t:-t[2]):
        word=word.strip().replace("−","-")
        if conf<.5 or not NUMBER.fullmatch(word):continue
        xy=np.mean(box,axis=0);v=float(word.replace(",","."))
        if any(abs(v-old)==0 and np.linalg.norm(xy-q)<12 for old,q in numbers):continue
        numbers.append((v,xy))
    return numbers[:24]


def hub_candidates(gray,numbers):
    coords=np.array([p for v,p in numbers])
    mid=np.array([SIZE/2,SIZE/2]);hubs=[mid]
    circles=cv2.HoughCircles(cv2.GaussianBlur(gray,(5,5),1),cv2.HOUGH_GRADIENT,1.4,20,param1=92,param2=30,minRadius=7,maxRadius=49)
    if circles is not None:
        ctr=circles[0,:,:2]
        hubs.extend(sorted((p for p in ctr if np.linalg.norm(p-mid)<145),key=lambda p:np.linalg.norm(p-mid))[:5])
    # Estimate the circle of printed numerals independently of the segmentation model.
    fits=[]
    for a,b,c in combinations(coords[:14],3):
        A=np.stack((b-a,c-a))
        if abs(np.linalg.det(A))<4000:continue
        center=np.linalg.solve(A,[(b@b-a@a)/2,(c@c-a@a)/2])
        radius=np.linalg.norm(center-a)
        if not 58<radius<256 or np.linalg.norm(center-mid)>165:continue
        dist=abs(np.linalg.norm(coords-center,axis=1)-radius)
        fits.append((np.sum(np.maximum(0,1-dist/17)),center))
    for _,center in sorted(fits,key=lambda s:-s[0]):
        if all(np.linalg.norm(center-c)>9 for c in hubs):hubs.append(center)
        if len(hubs)>=10:break
    return hubs


def tracks(numbers,center):
    vals=np.array([v for v,p in numbers]);xy=np.array([p for v,p in numbers])-center
    rad=np.linalg.norm(xy,axis=1)
    ph=np.arctan2(xy[:,1],xy[:,0])
    best={}
    for i,j in combinations(range(len(vals)),2):
        if vals[i]==vals[j] or abs(rad[i]-rad[j])>30 or min(rad[i],rad[j])<53:continue
        delta=(ph[j]-ph[i]+np.pi)%(2*np.pi)-np.pi
        if not .32<abs(delta)<2.9:continue
        slope=(vals[j]-vals[i])/delta
        ref=(vals-vals[i])/slope
        residual=(ph-ph[i]-ref+np.pi)%(2*np.pi)-np.pi
        valid=np.flatnonzero((abs(residual)<.125)&(abs(ref)<5.95)&(abs(rad-(rad[i]+rad[j])/2)<30))
        distinct={}
        for k in valid[np.argsort(abs(residual[valid]))]:distinct.setdefault(vals[k],k)
        if len(distinct)<3:continue
        ids=tuple(distinct[v] for v in sorted(distinct))
        vs=vals[list(ids)]
        inc=np.diff(vs);multi=inc/min(inc)
        if max(multi)>6 or max(abs(multi-np.rint(multi)))>.04:continue
        angles=ph[i]+ref[list(ids)]+residual[list(ids)]
        gaps=np.diff(angles)
        if not np.all(gaps>0) and not np.all(gaps<0):continue
        span=abs(angles[-1]-angles[0])
        ratios=abs(gaps)/inc
        if not .85<span<6.15 or ratios.max()>1.47*ratios.min():continue
        key=ids
        value=(len(ids),span-.9*np.mean(abs(residual[list(ids)])),angles,vs,np.median(rad[list(ids)]))
        if key not in best or value[1]>best[key][1]:best[key]=value
    return sorted(best.values(),key=lambda s:(s[0],s[1]),reverse=True)[:3]


def visible_ray(image,center,radius):
    theta=np.linspace(-np.pi,np.pi,720,endpoint=False,dtype='f')
    axis=np.c_[np.cos(theta),np.sin(theta)]
    normal=np.c_[-axis[:,1],axis[:,0]]
    distance=radius*np.linspace(.20,.98,42,dtype='f')
    positions=(center+axis[:,None,:]*distance[None,:,None]).astype('f')
    def at(offset):
        point=positions+normal[:,None,:]*np.float32(offset)
        return cv2.remap(image,point[...,0],point[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype('f')
    middle=at(0);strength=0
    for width in (.026,.048,.072):
        a=at(width*radius)-middle;b=at(-width*radius)-middle
        # Require consistent contrast on *both* sides of the hand. This also
        # finds a bright hand on a dark dial and chromatic hands of either polarity.
        ridge=np.max(np.maximum(np.minimum(a,b),np.minimum(-a,-b)),axis=2)
        strength=np.maximum(strength,ridge)
    bands=np.stack([np.quantile(b,.56,axis=1) for b in np.array_split(strength,4,axis=1)])
    score=.56*np.quantile(bands,.29,axis=0)+.26*bands.mean(0)+.18*bands[-1]
    i=int(np.argmax(score));far=abs((theta-theta[i]+np.pi)%(2*np.pi)-np.pi)>.16
    runner=float(score[far].max());peak=float(score[i])
    if peak<14 or peak<1.26*max(1,runner) or bands[-1,i]<5:return None
    return float(theta[i]),peak,peak/max(1.,runner)


def printed_dial(image,tokens,known_unit=None):
    unit,mult,instrument=legends(tokens)
    if known_unit and unit and known_unit!=unit:return None
    numbers=numbers_from(tokens)
    if len(numbers)<3:return None
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    candidates=[]
    for hub in hub_candidates(gray,numbers):
        for n,span,angles,vs,radius in tracks(numbers,hub):
            if n<4 and not unit:continue
            ray=visible_ray(image,hub,radius)
            if ray is None:continue
            theta,contrast,ratio=ray
            sign=np.sign(angles[-1]-angles[0])
            offset=(sign*(theta-angles[0]))%(2*np.pi)
            arc=sign*(angles-angles[0])
            if offset>arc[-1]+.018:continue
            value=float(np.interp(offset,arc,vs))
            tip=hub+radius*np.array([np.cos(theta),np.sin(theta)])
            quality=(min(n,8)+.4*min(ratio,3)+.22*span+.25*min(contrast/35,2))
            candidates.append((quality,value,vs,hub,tip,n,contrast))
    if not candidates:return None
    candidates.sort(key=lambda h:-h[0])
    strength,value,vs,hub,tip,n,contrast=candidates[0]
    if any(q>strength-.28 and abs(other-value)>.04*np.ptp(vs) for q,other,*_ in candidates[1:]):return None
    return dict(value=value*mult,unit=unit or known_unit,observed_instrument=instrument,anchor_values=(vs*mult).tolist(),
                distinct_numbers=n,multiplier=mult,shaft_contrast=round(contrast,2),hub=hub/SIZE,tip=tip/SIZE)


def enhance(reader,image,prior):
    if prior.get('value') is not None and (prior.get('unit') or prior.get('read_path')!='local_angular_bracket'):return prior
    loc=prior.get('localization') or {};found=loc.get('face_boxes',[])
    if len(found)>1 or prior.get('reason')=='multiple_dials':return prior
    size=np.array(image.shape[1::-1])
    boxes=[prior.get('bbox'),*found,loc.get('scale_window'),[0,0,1,1]]
    tried=[]
    for box in boxes:
        if box is None or any(np.max(abs(np.asarray(box)-b))<.06 for b in tried):continue
        tried.append(np.asarray(box))
        l,t,r,b=np.rint(np.clip(box,0,1)*np.tile(size,2)).astype(int)
        if min(r-l,b-t)<45:continue
        face=cv2.resize(image[t:b,l:r],(SIZE,SIZE),interpolation=cv2.INTER_AREA if max(r-l,b-t)>SIZE else cv2.INTER_CUBIC)
        gray=cv2.cvtColor(face,cv2.COLOR_BGR2GRAY)
        if np.median(gray)<94:gray=255-gray
        gray=cv2.createCLAHE(2.,(8,8)).apply(gray)
        tokens=reader.ocr.readtext(gray,detail=1,paragraph=False,width_ths=.12,text_threshold=.46,low_text=.27,mag_ratio=1.35)
        unit,_,name=legends(tokens)
        if unit or name:
            prior=dict(prior,observed_unit=unit,observed_instrument=name)
        hit=printed_dial(face,tokens,prior.get('unit'))
        if not hit:continue
        if prior.get('value') is not None and (not hit['unit'] or hit['distinct_numbers']<4):continue
        if hit['unit'] is None and (hit['distinct_numbers']<5 or hit['shaft_contrast']<25):continue
        tip=hit.pop('tip');hub=hit.pop('hub')
        def scene(p):return (([l,t]+p*[r-l,b-t])/size).tolist()
        return dict(hit,kind='pointer',status='candidate',read_path='circular_print_and_shaft',
                    pivot_xy_normalized=scene(hub),tip_xy_normalized=scene(tip),bbox=list(box),
                    observed_scale_interval=[min(hit['anchor_values']),max(hit['anchor_values'])],
                    estimate_only=True,experimental=True,confidence=None,alarm=None,acceptance_passed=False)
    return prior
