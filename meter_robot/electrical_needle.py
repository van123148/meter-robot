"""Read a segmented electrical needle against the observed physical scale in the photograph."""
from itertools import combinations
import math
import re

import cv2
import numpy as np

from .dial_labels import printed_unit
from .electrical_bracket import UNITS, cross, intersect
from .electrical_sequence import panel_proposals
from .sector_print import gradients, graduation_ring


def eligible(prior):
    if prior.get('kind')!='pointer' or prior.get('unit') not in UNITS|{None}:return False
    if prior.get('channels') or prior.get('scale_selection_uncertain') or prior.get('multiplier',1)!=1:return False
    if prior.get('instrument_type') not in (None,'ammeter','voltmeter','pointer_unspecified'):return False
    return (prior.get('value') is None or not prior.get('unit') or prior.get('read_path') in
            ('electrical_scale_sequence','numbered_tick_grid','colored_needle_counted_graduations','electrical_multiview_scale'))


def segments(prob):
    mask=(prob>.35).astype('uint8')
    n,indices,stats,_=cv2.connectedComponentsWithStats(mask)
    candidates=[]
    for k in np.argsort(-stats[1:,4])[:5]+1:
        if stats[k,4]<17:continue
        ys,xs=np.where(indices==k);points=np.column_stack((xs,ys))
        weights=prob[ys,xs]**2
        center=np.average(points,axis=0,weights=weights)
        _,v=np.linalg.eigh(((points-center)*weights[:,None]).T@(points-center))
        along=(points-center)@v[:,-1];side=abs((points-center)@v[:,0])
        lo,hi=np.percentile(along,[1,99]);length=hi-lo
        if length<19 or np.percentile(side,80)>max(3.3,.075*length):continue
        bins=np.histogram(along,10,range=(lo,hi))[0]
        if min(bins[1:-1])<1:continue
        strength=float(np.percentile(prob[ys,xs],65))
        if strength<.50:continue
        pts=np.array([center+lo*v[:,-1],center+hi*v[:,-1]])/prob.shape[::-1]
        quality=strength*min(1.,length/52)
        candidates.append((quality,pts))
    return sorted(candidates,key=lambda x:-x[0])


def regions(image,prior,detector):
    h,w=image.shape[:2];size=np.array([w,h,w,h]);boxes=[]
    if detector is not None:
        hit=detector.locate(image)
        if hit is not None:
            b=hit[0].reshape(2,2);pad=.12*np.ptp(b,axis=0)
            boxes.append(np.r_[b[0]-pad,b[1]+pad])
    if prior.get('bbox'):boxes.append(np.array(prior['bbox'])*size)
    boxes.extend(panel_proposals(image))
    boxes.append(size*np.array([0,0,1,1]))
    seen=[]
    for b in boxes:
        b=np.rint(np.clip(b,0,size)).astype(int)
        if min(b[2:]-b[:2])<38 or any(np.max(abs((b-s)/size))<.055 for s in seen):continue
        seen.append(b);yield b
        if len(seen)>=4:return


def legend_unit(tokens):
    found=set()
    for txt,conf,_ in tokens:
        if conf<.60:continue
        txt=txt.strip().replace('μ','µ')
        unit=printed_unit(txt)
        if txt.upper() in ('VOLTS','VOLT'):unit='V'
        if txt.upper() in ('AMPERES','AMPERE','AMPS'):unit='A'
        if txt.upper()=='MILLIAMPERES':unit='mA'
        if re.fullmatch(r'(?:\d[\d.,]*\s*[~～\-]\s*)?\d[\d.,]*\s*mA',txt):unit='mA'
        if unit in UNITS:found.add(unit)
    return next(iter(found)) if len(found)==1 else None


def read_print(ocr,crop):
    h,w=crop.shape[:2];scale=min(5.,740/max(w,h))
    view=cv2.resize(crop,(max(2,round(w*scale)),max(2,round(h*scale))),interpolation=cv2.INTER_CUBIC if scale>1 else cv2.INTER_AREA)
    gray=cv2.createCLAHE(2.3,(6,6)).apply(view[:,:,2])
    found=ocr.readtext(gray,detail=1,paragraph=False,min_size=5,text_threshold=.36,low_text=.17,
                       width_ths=.12,mag_ratio=1.25)
    tokens=[(t,float(c),np.mean(box,axis=0)/gray.shape[::-1]) for box,t,c in found]
    return view,tokens


def real_marks(features,tokens):
    gray=features[0];size=np.array(gray.shape[::-1])
    numbers=[]
    for t,c,xy in tokens:
        word=t.strip(' `"\'~_').replace(',','.').replace('−','-')
        if c<.54 or not re.fullmatch(r'-?(?:0|[1-9]\d{0,3})(?:\.\d{1,2})?|-?\.\d{1,2}',word):continue
        numbers.append((float(word),np.array(xy)*size))
    if len(numbers)<2:return
    ring=graduation_ring(features,numbers,2) or graduation_ring(features,[],0)
    if ring is None:return
    base,radius,stroke_xy,lengths=ring
    angles=np.arctan2((stroke_xy-base)[:,1],(stroke_xy-base)[:,0])
    marks=[]
    for value,xy in numbers:
        v=xy-base;depth=np.linalg.norm(v)/radius
        if not .60<depth<1.51:continue
        phi=math.atan2(v[1],v[0]);da=abs(np.angle(np.exp(1j*(angles-phi))))
        candidates=np.flatnonzero(da<.080)
        if not len(candidates):continue
        merit=da[candidates]-.015*np.minimum(lengths[candidates]/np.median(lengths),2.2)
        idx=candidates[np.argmin(merit)];t=angles[idx]
        nearby=np.abs(np.angle(np.exp(1j*(angles-t))))<.012
        tick=np.average(stroke_xy[nearby],axis=0,weights=lengths[nearby])
        marks.append((value,tick,depth,phi))
    return base,radius,marks


def values_at_shaft(axis,fit,size):
    if fit is None:return []
    center,radius,marks=fit
    if len(marks)<2:return []
    axes=axis*size; scores=[]
    for q in (axes,axes[::-1]):
        base,tip=q;length=np.linalg.norm(tip-base);d=(tip-base)/length
        if length<.25*radius or np.linalg.norm(tip-center)<.63*radius:continue
        if abs(cross(d,center-base))>.17*radius or (tip-center)@d<.65*radius:continue
        ph=math.atan2(d[1],d[0]);relative=lambda p:np.angle(np.exp(1j*(math.atan2(p[1]-center[1],p[0]-center[0])-ph)))
        candidates=sorted([(relative(m[1]),*m) for m in marks],key=lambda x:x[0])
        for a,b in combinations(candidates,2):
            gap=b[0]-a[0]
            if not .065<gap<1.35 or a[1]==b[1] or abs(a[3]-b[3])>.25:continue
            # Line/chord intersection also works for foreshortened faces and off-centre pivots.
            hit=intersect(q,a[2],b[2])
            if hit is None:continue
            frac,t=hit
            if not -.035<=frac<=1.035 or not .74<t<1.85:continue
            others=[]
            for m in candidates:
                if m is a or m is b or abs(m[3]-(a[3]+b[3])/2)>.22:continue
                pos=(m[0]-a[0])/gap
                step=(m[1]-a[1])/(b[1]-a[1])
                if abs(step-pos)<.20*max(1,abs(pos)):others.append(m[1])
            support=2+len(set(others)-{a[1],b[1]})
            if support<3:
                if gap>.69 or abs(a[3]-b[3])>.12:continue
            v=a[1]+np.clip(frac,0.,1.)*(b[1]-a[1])
            vals=[a[1],b[1],*others]
            scores.append(dict(value=float(v),anchors=[a[1],b[1]],mark_xy=[a[2]/size,b[2]/size],
                levels=support,span=[min(vals),max(vals)],axis=q/size,frac=float(np.clip(frac,0,1)),
                rank=support-.48*gap-.65*abs(1-t)-.75*abs(a[3]-b[3])))
    return scores


def labelled_stop(axis,ring,size,tokens):
    if ring is None:return None
    center,radius,ticks,_=ring
    positives=[];zeros=[]
    for text,c,pos in tokens:
        word=text.strip(' "`\'~_').replace(',','.')
        if c<.65 or not re.fullmatch(r'(?:0|[1-9]\d{0,3})(?:\.\d+)?',word):continue
        v=float(word);p=np.asarray(pos)*size
        if not .58<np.linalg.norm(p-center)/radius<1.53:continue
        (positives if v else zeros).append((v,p))
    if not zeros or len(set(v for v,_ in positives))<2:return None
    for seg in (axis*size,axis[::-1]*size):
        base,end=seg;u=end-base;length=np.linalg.norm(u);u/=length
        if length<.31*radius or abs(cross(u,center-base))>.115*radius or (end-center)@u<.65*radius:continue
        for _,p in zeros:
            if abs(cross(u,p-base))>.052*radius or (p-base)@u<.6*length:continue
            sides=np.array([cross(u,(q-center)/np.linalg.norm(q-center)) for _,q in positives])
            if not (np.all(sides>.06) or np.all(sides<-.06)):continue
            # There must be a graduated arc on the numbered side and a real stroke on the ray.
            delta=ticks-center;along=(ticks-base)@u
            near=(np.abs((ticks-base)@np.array([-u[1],u[0]]))<.033*radius)&(along>.62*length)
            if not np.any(near):continue
            mark=ticks[near][np.argmin(np.linalg.norm(ticks[near]-p,axis=1))]
            if np.linalg.norm(mark-end)>.34*radius:continue
            return dict(value=0.,anchors=[0.,min(v for v,_ in positives)],mark_xy=[mark/size,next(q/size for v,q in positives if v==min(x for x,_ in positives))],
                levels=1+len({v for v,_ in positives}),span=[0.,max(v for v,_ in positives)],axis=seg/size,
                frac=0.,rank=6.1,printed_stop=True)


def observe(image,prior,needle,ocr,window):
    h,w=image.shape[:2];size=np.array([w,h]);opts=[]
    for bi,box in enumerate(regions(image,prior,window)):
        x,y,r,b=box;crop=image[y:b,x:r]
        _,prob=needle.probabilities(crop)
        axes=segments(prob)
        if (not axes or axes[0][0]<.55) and prior.get('value') is not None and bi>0:continue
        view,tokens=read_print(ocr,crop)
        unit=legend_unit(tokens)
        if unit and prior.get('unit') not in (None,unit):continue
        features=gradients(view)
        if features is None:continue
        ring=graduation_ring(features,[],0)
        if ring is not None and (not axes or axes[0][0]<.55):
            from .sector_print import needle_lines
            gray,mid,direction,normal,length=features
            possible=needle_lines(gray,mid,normal,direction,length,*ring[:2])
            if possible and possible[0][0]>10:
                cand=possible[0];base=np.asarray(cand[3]);tip=np.asarray(cand[2])
                axes=[(.80,np.array([base+.19*(tip-base),tip])/gray.shape[::-1])]
        if not axes or axes[0][0]<.55:continue
        if not unit:
            from .unit_glyph import isolated_glyph
            glyph=isolated_glyph(cv2.cvtColor(view,cv2.COLOR_BGR2GRAY),tokens)
            if glyph:unit=glyph[0]
        fit=real_marks(features,tokens)
        if ring is not None and (prior.get('value') is None or fit is None or len(fit[2])<4) and bi<2:
            from .electrical_arc_text import arc_numerals
            scale=np.array(view.shape[1::-1])/features[0].shape[::-1]
            center,rad=ring[:2]
            extracted=arc_numerals(ocr,view,cv2.cvtColor(view,cv2.COLOR_BGR2GRAY),{},np.array([0,0,*view.shape[1::-1]]),
                np.array(view.shape[1::-1]),[(center*scale,rad*scale.mean())])
            for item in extracted:
                if item['confidence']<.80 or .94<item['arc_radius']<1.04 or item['value'] in (1,4) and not item['explicit']:continue
                xy=np.array(item['center'])/view.shape[1::-1]
                if not any(abs(q-xy).sum()<.035 for _,_,q in tokens):tokens.append((str(item['value']).removesuffix('.0'),item['confidence'],xy))
            fit=real_marks(features,tokens)
        for confidence,axis in axes[:2]:
            values=values_at_shaft(axis,fit,np.array(features[0].shape[::-1]))
            stopped=labelled_stop(axis,ring,np.array(features[0].shape[::-1]),tokens)
            if stopped:values.append(stopped)
            if unit is None and (values or prior.get('value') is not None and prior.get('unit') is None):
                from .electrical_red_line import local_unit
                roi=np.asarray(axis)*view.shape[1::-1]
                unit=local_unit(ocr,view,roi) or local_unit(ocr,view,roi[::-1])
            absaxis=(axis*(box[2:]-box[:2])+box[:2])/size
            if unit and not prior.get('unit') and prior.get('value') is not None:
                opts.append(dict(unit=unit,unit_only=True,axis=absaxis.tolist(),bbox=(box/np.tile(size,2)).tolist()))
            for v in sorted(values,key=lambda o:-o['rank'])[:2]:
                for key in ('axis','mark_xy'):
                    v[key]=((np.asarray(v[key])*(box[2:]-box[:2])+box[:2])/size).tolist()
                v.update(unit=unit or prior.get('unit'),explicit_unit=bool(unit),shaft_score=confidence,
                         bbox=(box/np.tile(size,2)).tolist())
                opts.append(v)
    return opts


def same_line(a,b,size):
    a=np.array(a)*size;b=np.array(b)*size
    u=a[1]-a[0];v=b[1]-b[0]
    lu=np.linalg.norm(u);lv=np.linalg.norm(v)
    if min(lu,lv)<4:return False
    return abs((u@v)/(lu*lv))>.985 and abs(cross(u/lu,b.mean(0)-a[0]))<max(3.,.053*max(lu,lv)) and np.linalg.norm(a.mean(0)-b.mean(0))<max(lu,lv)*.72


def choose(image,prior,options):
    old=prior.get('value');size=np.array(image.shape[1::-1])
    ray=[prior.get('pivot_xy_normalized'),prior.get('tip_xy_normalized')]
    matched=all(x is not None for x in ray)
    candidates=[c for c in options if not c.get('unit_only') and c['unit'] and c['shaft_score']>=.59]
    candidates.sort(key=lambda c:-(c['rank']+.7*c['shaft_score']+.24*c['explicit_unit']))
    if candidates:
        c=candidates[0];span=np.ptp(c['span']);v=c['value']
        conflict=any(q['rank']>=c['rank']-.50 and (q['unit']!=c['unit'] or abs(v-q['value'])>.038*span) for q in candidates[1:])
        accept=(old is None and (c['levels']>=3 or c['explicit_unit'] and len([q for q in candidates if abs(q['value']-v)<.022*span])>=2)
                or c.get('printed_stop') and c['explicit_unit'] or
                old is not None and prior.get('read_path')=='colored_needle_counted_graduations' and c['levels']>=3 and c['explicit_unit'])
        if not conflict and accept and (old is None or abs(old-v)>.001*span):
            from .auto_reader import INSTRUMENTS
            from .measurement_units import UNIT_QUANTITY
            quantity=UNIT_QUANTITY[c['unit']]
            res={k:prior[k] for k in ('classification','localization') if k in prior}
            res.update(kind='pointer',status='candidate',value=v,unit=c['unit'],quantity=quantity,instrument_type=INSTRUMENTS[quantity],
                instrument_type_source='visible_scale',read_path='segmented_needle_tick_intersection',bbox=c['bbox'],
                anchor_values=c['anchors'],anchor_xy_normalized=c['mark_xy'],observed_scale_interval=c['span'],
                pivot_xy_normalized=c['axis'][0],tip_xy_normalized=c['axis'][1],pivot_kind='visible_needle_base',
                interpolation_fraction=c['frac'],scale_support=c['levels'],shaft_score=c['shaft_score'],
                reading_basis='with_unit',estimate_only=True,experimental=True,confidence=None,acceptance_passed=False,alarm=None)
            return res
    units={r['unit'] for r in options if r.get('unit_only') and matched and same_line(ray,r['axis'],size)}
    if old is not None and not prior.get('unit') and len(units)==1:
        from .auto_reader import INSTRUMENTS
        from .measurement_units import UNIT_QUANTITY
        unit=next(iter(units));quantity=UNIT_QUANTITY[unit]
        return dict(prior,unit=unit,quantity=quantity,instrument_type=INSTRUMENTS[quantity],instrument_type_source='visible_scale',
                    unit_source='legend_on_segmented_needle_face',reading_basis='with_unit')
    return prior
