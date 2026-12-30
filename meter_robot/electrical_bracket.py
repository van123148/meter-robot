"""Measure the visible shaft against physical graduations on one printed electrical scale."""
from itertools import combinations
import math
import re

import cv2
import numpy as np

from .dial_labels import SCALE_NUMBER, printed_unit, ink_colour
from .electrical_sequence import panel_proposals
from .local_bracket import printed_dimensions

UNITS = {'A','mA','µA','kA','V','mV','kV'}


def cross(a,b):
    return a[0]*b[1]-a[1]*b[0]


def intersect(shaft,left,right):
    """Return fractional position on the tick chord and along the directed shaft."""
    origin,tip=np.asarray(shaft,float)
    direction=tip-origin
    chord=np.asarray(right)-left
    denominator=cross(direction,chord)
    if abs(denominator)<1e-5:return None
    offset=np.asarray(left)-origin
    return cross(offset,direction)/denominator,cross(offset,chord)/denominator


def dot_value(gray,box,word):
    """Inspect the baseline for a separate decimal point omitted by the text recognizer."""
    if not word.isdigit() or not 1<=len(word)<=4:return None
    left,top=np.floor(box.min(0)).astype(int)
    right,bottom=np.ceil(box.max(0)).astype(int)
    height=bottom-top
    if height<7 or right-left<3:return None
    pad=max(2,round(.44*height))
    left=max(0,left-pad);top=max(0,top-1)
    tile=gray[top:min(gray.shape[0],bottom+1),left:min(gray.shape[1],right+2)]
    if min(tile.shape)<5:return None
    ink=cv2.threshold(tile,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
    stats=cv2.connectedComponentsWithStats(ink)[2][1:]
    glyphs=sorted((x,y,w,h) for x,y,w,h,area in stats if h>=.48*height and w>=1 and .08*height**2<area<height**2)
    if len(glyphs)!=len(word):return None
    base=np.median([y+h for x,y,w,h in glyphs])
    for x,y,w,h,area in stats:
        if not (.068*height<=h<=.30*height and .05*height<=w<=.31*height and .48<=w/max(h,1)<=1.9 and area>=2):
            continue
        if not -.12*height<=base-y-h<=.19*height:continue
        idx=sum(gx+gw<=x+.12*w for gx,gy,gw,gh in glyphs)
        if idx==len(word):continue
        gap=glyphs[idx][0]-(x+w)
        if not -.02*height<=gap<=.36*height:continue
        if idx and x-glyphs[idx-1][0]-glyphs[idx-1][2]>.42*height:continue
        return float((word[:idx] or '0')+'.'+word[idx:])
    return None


def optical_lines(gray):
    found=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if found is None:return np.empty((0,2,2),float)
    return found.reshape(-1,2,2).astype(float)


def read_view(ocr,image,box):
    x,y,r,b=box
    crop=image[y:b,x:r]
    h,w=crop.shape[:2]
    factor=min(2.5,880/max(w,h))
    view=cv2.resize(crop,(max(2,round(w*factor)),max(2,round(h*factor))),interpolation=cv2.INTER_CUBIC if factor>1 else cv2.INTER_AREA)
    gray=cv2.cvtColor(view,cv2.COLOR_BGR2GRAY)
    contrast=cv2.createCLAHE(2.,(8,8)).apply(gray)
    tok=ocr.readtext(contrast,detail=1,paragraph=False,text_threshold=.36,low_text=.18,
                     width_ths=.12,min_size=6,mag_ratio=1.25)
    items=[]; units=[]; unit_tokens=[]
    for polygon,raw,confidence in tok:
        p=np.asarray(polygon,dtype=float);confidence=float(confidence)
        word=raw.strip().replace('−','-').replace('–','-')
        unit=printed_unit(word)
        if word.casefold()=='ka':unit='kA'
        unit_tokens.append((polygon,word,confidence))
        if unit and confidence>=.40:units.append((unit,confidence))
        if confidence<.40 or len(word)>6 or not SCALE_NUMBER.fullmatch(word):continue
        if re.match(r'[+-]?0\d',word):continue
        value=float(word.replace(',','.'))
        alt=dot_value(gray,p,word)
        items.append(dict(value=value,alt=alt,explicit=('.' in word or ',' in word),
                          center=p.mean(0).tolist(),height=float(np.ptp(p[:,1])),ink=ink_colour(view,p),confidence=confidence))
    dimension,factor,mixed=printed_dimensions(unit_tokens)
    if dimension in UNITS and factor!=1 and not mixed and not any(u==dimension for u,_ in units):
        units.append((dimension,1.0))
    return view,gray,items,units,float(factor),mixed


def candidate_axes(lines,prior,shape,crop_box,original_size,profile,photo):
    h,w=shape;scale=np.array([w,h])/(crop_box[2:]-crop_box[:2])
    axes=[]
    p=prior.get('pivot_xy_normalized');t=prior.get('tip_xy_normalized')
    if p is not None and t is not None:
        line=(np.asarray([p,t])*original_size-crop_box[:2])*scale
        if np.all(line>=-2) and np.all(line<=[w+2,h+2]) and np.linalg.norm(line[1]-line[0])>=14:
            axes.append((line,True))
    delta=lines[:,1]-lines[:,0]
    lengths=np.linalg.norm(delta,axis=1)
    for j in np.argsort(-lengths)[:120]:
        if lengths[j]<max(24,.13*min(w,h)):break
        if lengths[j]>.92*max(w,h):continue
        q=lines[j]
        if np.any(np.all((q<4)|(q>np.array([w,h])-5),axis=0)):continue
        axes.append((q,False))
        # The dark blade often has two bright edge detections. Use their centerline.
        u=delta[j]/lengths[j]; normal=np.array([-u[1],u[0]])
        mid=(lines.mean(1)-q.mean(0))
        side=mid@normal
        good=(np.abs(delta@u)>.985*lengths)&(lengths>.5*lengths[j])&(np.abs(mid@u)<.28*lengths[j])&(abs(side)>1.1)&(abs(side)<.055*lengths[j])
        idx=np.flatnonzero(good)
        if len(idx):
            k=idx[np.argmin(abs(side[idx]))]
            axes.append((q+normal*side[k]*.5,False))
    if not axes:return []
    probabilities=profile.probability(photo,[a[0] for a in axes])
    ranked=sorted(zip(axes,probabilities),key=lambda a:-(a[1]+.18*a[0][1]))
    result=[]
    for (q,prior_axis),pr in ranked:
        if pr<.48 and not prior_axis:continue
        if any(np.mean(np.abs(q-prev[0]))<2 for prev in result):continue
        result.append((q,float(pr),prior_axis))
        if len(result)==24:break
    return result


def neighboring_marks(items,lines,base,tip):
    """Associate a printed number with a nearby radial stroke, then select a single ring."""
    d=tip-base;length=np.linalg.norm(d)
    u=d/length; normal=np.array([-u[1],u[0]])
    mids=lines.mean(axis=1);delta=lines[:,1]-lines[:,0]
    lens=np.linalg.norm(delta,axis=1)
    votes=[]
    for item in items:
        pos=np.array(item['center']);char=item['height']
        direction=pos-base;radius=np.linalg.norm(direction)
        if not .48*length<radius<2.3*length or char<5:continue
        ray=direction/radius;side=np.array([-ray[1],ray[0]])
        diff=mids-pos
        lateral=np.abs(diff@side)
        along=diff@ray
        valid=(lens>max(2,.18*char))&(lens<2.1*char)&(abs(delta@ray)>.78*lens)
        valid &= (lateral<.70*char)&(abs(along)>.43*char)&(abs(along)<2.5*char)
        ids=np.flatnonzero(valid)
        if not len(ids):continue
        cost=(lateral[ids]/char+.17*abs(abs(along[ids])/char-1.1)-
              .10*np.minimum(lens[ids]/char,1.4))
        k=ids[np.argmin(cost)]
        point=mids[k]
        angle=math.atan2((point-base)@normal,(point-base)@u)
        if abs(angle)>1.95:continue
        votes.append(dict(item,xy=point,angle=angle,radius=np.linalg.norm(point-base),
                          sign=np.sign(along[k]),snap=float(np.min(cost))))
    return votes


def bracket(shaft,marks,prior_axis,prob):
    proposals=[]
    length=np.linalg.norm(shaft[1]-shaft[0])
    for a,b in combinations(marks,2):
        if a['angle']>b['angle']:a,b=b,a
        gap=b['angle']-a['angle']
        if not .065<gap<1.30 or a['sign']!=b['sign'] or a['ink']!=b['ink']:continue
        if a['angle']>.035 or b['angle']<-.035:continue
        ratio=a['radius']/b['radius']
        if not .72<ratio<1.39 or abs(a['height']-b['height'])>.6*min(a['height'],b['height']):continue
        hit=intersect(shaft,a['xy'],b['xy'])
        if hit is None:continue
        f,t=hit
        # A measured end stop can coincide with the first/last numbered mark.
        edge=max(1.8,.012*length)/max(1,np.linalg.norm(a['xy']-b['xy']))
        if not -edge<=f<=1+edge or not .67<t<1.65:continue
        if a['value']==b['value']:continue
        other=[]
        for m in marks:
            if m is a or m is b or m['ink']!=a['ink'] or m['sign']!=a['sign']:continue
            if not .71<m['radius']/math.sqrt(a['radius']*b['radius'])<1.42:continue
            if m['height']<.55*a['height'] or m['height']>1.65*a['height']:continue
            if a['angle']+.035<m['angle']<b['angle']-.035:
                # An intervening observed numeral invalidates this purported neighboring pair.
                if min(a['value'],b['value'])<m['value']<max(a['value'],b['value']):break
            elif (m['angle']<a['angle']-.045 and (m['value']-a['value'])*(b['value']-a['value'])<0 or
                  m['angle']>b['angle']+.045 and (m['value']-b['value'])*(b['value']-a['value'])>0):
                near=a if m['angle']<a['angle'] else b
                dv=abs(m['value']-near['value'])/abs(b['value']-a['value'])
                da=abs(m['angle']-near['angle'])/gap
                if .28<dv/da<3.5:other.append(m)
        else:
            support=len(set(m['value'] for m in other))
            if support<1:continue
            val=a['value']+np.clip(f,0,1)*(b['value']-a['value'])
            quality=(1.7*min(support,4)+.9*prior_axis+1.45*prob+
                     a['confidence']+b['confidence']-.9*abs(1-t)-.4*gap-
                     .35*(a['snap']+b['snap'])-.5*abs(math.log(ratio)))
            proposals.append(dict(value=float(val),anchors=[a['value'],b['value']],mark_xy=[a['xy'],b['xy']],
                                  span=[min(m['value'] for m in other+[a,b]),max(m['value'] for m in other+[a,b])],
                                  support=support,quality=float(quality),shaft=shaft,prior_axis=prior_axis,
                                  shaft_probability=prob,fraction=float(np.clip(f,0,1)),angle_gap=gap))
    return proposals


def scope(prior):
    if prior.get('kind')!='pointer' or prior.get('unit') not in UNITS|{None}:return False
    if prior.get('scale_selection_uncertain') or prior.get('channels') or prior.get('status')=='multi_display':return False
    if len((prior.get('localization') or {}).get('face_boxes',[]))>1 and not prior.get('bbox'):return False
    if prior.get('unit') is None and prior.get('instrument_type') not in (None,'pointer_unspecified','ammeter','voltmeter'):return False
    if prior.get('read_path')=='learned_graduation_crossing':return False
    if prior.get('value') is not None and not prior.get('printed_matches') and prior.get('read_path') not in {
            'numbered_tick_grid','electrical_scale_sequence','local_angular_bracket','registered_electrical_estimate'}:return False
    return prior.get('unit') in UNITS or prior.get('value') is None or prior.get('read_path') in {
        'numbered_tick_grid','electrical_scale_sequence','local_angular_bracket','registered_electrical_estimate'}


def _views(image,prior):
    h,w=image.shape[:2];full=np.array([0,0,w,h])
    supplied=[prior.get('bbox')]+list((prior.get('localization') or {}).get('face_boxes',[]))
    options=[]
    for roi in supplied:
        if roi is not None and len(roi)==4:
            options.append(np.clip(np.rint(np.array(roi)*[w,h,w,h]),0,[w,h,w,h]).astype(int))
    options.append(full)
    options.extend(panel_proposals(image))
    selected=[]
    for box in options:
        l,t,r,b=box
        if min(r-l,b-t)<42 or any(np.max(abs((box-old)/[w,h,w,h]))<.10 for old in selected):continue
        selected.append(box)
        if len(selected)==3:break
    return selected


def verified_decimal(tokens,prior,unit):
    printed=prior.get('printed_matches') or []
    if len(printed)<3 or prior.get('value') is None:return None
    values=np.asarray([p[0] for p in printed])
    angles=np.asarray([p[1] for p in printed])
    if np.any(np.diff(values)<=0) or np.any(np.diff(angles)<=0):return None
    options=[]
    for scale in (.01,.1):
        seen=[]
        for item in tokens:
            if 'arc_angle' not in item:continue
            v=item['alt'] if item['alt'] is not None else item['value']
            if v<=0 or not values[0]<v/scale<=values[-1]:continue
            theta=np.interp(v/scale,values,angles)
            if abs(theta-item['arc_angle'])>.17:continue
            decimal=(item['alt'] is not None or item['explicit']) and v!=int(v)
            seen.append((v,item['arc_angle']-theta,item['arc_radius'],item['arc_view'],decimal))
        for v,delta,radius,view,marked in seen:
            if not marked:continue
            confirmed={x for x,d,r,i,_ in seen if i==view and abs(d-delta)<.095 and abs(r-radius)<.14}
            if len(confirmed)>=2:
                options.append((len(confirmed),dict(decimal_scale=scale,matching=sorted(confirmed),unit=unit,
                                                     value=prior['value']*scale)))
    if not options or len({o[1]['decimal_scale'] for o in options})!=1:return None
    return max(options,key=lambda o:o[0])[1]


def at_observed_tick(shaft,marks,prob,geometries):
    """Read a labelled mark, including zero, when the real shaft physically lands on it."""
    base,tip=shaft;length=np.linalg.norm(tip-base);direction=(tip-base)/length
    for center,radius in geometries:
        if not (.32*radius<length<1.37*radius and abs(cross(direction,center-base))<.10*radius
                and (tip-center)@direction>.64*radius and np.linalg.norm(base-center)<.67*radius):continue
        for m in marks:
            position=m['xy']; distance=abs(cross(direction,position-base))
            if distance>.016*radius or np.linalg.norm(position-tip)>.29*radius:continue
            if not .77<np.linalg.norm(position-center)/radius<1.24 or m['confidence']<.73:continue
            neighbours=[n for n in marks if n['value']!=m['value'] and n['ink']==m['ink'] and
                        .10<abs(n['angle']-m['angle'])<1.12 and
                        abs(n['radius']-m['radius'])<.105*radius and .63<n['height']/m['height']<1.6]
            if not neighbours:continue
            neighbor=min(neighbours,key=lambda n:abs(n['angle']-m['angle']))
            hit=intersect(shaft,m['xy'],neighbor['xy'])
            if hit is None or abs(hit[0])>.065 or not .64<hit[1]<1.5:continue
            frac=float(np.clip(hit[0],0,1));v=m['value']+frac*(neighbor['value']-m['value'])
            return dict(value=float(v),anchors=[m['value'],neighbor['value']],mark_xy=[position,neighbor['xy']],
                        span=sorted([m['value'],neighbor['value']]),support=1,quality=5.3+prob-distance/radius,
                        shaft=shaft,prior_axis=False,shaft_probability=prob,fraction=frac,on_printed_tick=True)
    return None


def observe(image,prior,ocr,profile):
    if not scope(prior) or profile is None:return []
    h,w=image.shape[:2];all_options=[]
    for box in _views(image,prior):
        view,gray,tokens,units,factor,mixed=read_view(ocr,image,box)
        electric={u for u,c in units if u in UNITS}
        if mixed or len(electric)>1:continue
        from .electrical_arc_text import arc_geometry,arc_numerals
        from .electrical_red_line import local_unit,red_axis
        size=np.array([w,h]);geometries=arc_geometry(view,prior,box,size)
        p,t=prior.get('pivot_xy_normalized'),prior.get('tip_xy_normalized')
        proposed=None
        if p is not None and t is not None:
            proposed=(np.asarray([p,t])*size-box[:2])*gray.shape[::-1]/(box[2:]-box[:2])
        if not electric and (len(tokens)>=2 or prior.get('value') is None) and geometries:
            if proposed is not None:reference=proposed
            else:
                base,radius=geometries[0];reference=np.asarray([base,base+[0,-radius]])
            identified=local_unit(ocr,view,reference)
            if identified in UNITS:electric.add(identified)
        if not electric and prior.get('unit') not in UNITS:continue
        unit=next(iter(electric),prior.get('unit'))
        if prior.get('unit') not in (None,unit) or any(u not in UNITS for u,_ in units):continue
        if factor==1 and prior.get('multiplier',1)!=1:continue
        lines=optical_lines(gray)
        if not len(lines):continue
        from .electrical_end import terminal_observation
        if unit==prior.get('unit'):
            terminal=terminal_observation(prior,gray,tokens,lines,box,size)
            if terminal:all_options.append(terminal)
        arc=arc_numerals(ocr,view,gray,prior,box,size,geometries)
        decimal=verified_decimal(arc,prior,unit)
        if decimal:all_options.append(decimal)
        # Expand with printed groups; lone ambiguous strokes on the tick band must
        # not be treated as a row of printed ones.
        for item in sorted(arc,key=lambda z:-z['confidence']):
            if item['value'] in (1,4) and not item['explicit']:continue
            if .92<item['arc_radius']<1.05:continue
            if any(np.linalg.norm(np.subtract(item['center'],old['center']))<.65*item['height'] for old in tokens):continue
            tokens.append(item)
        if len(tokens)<2:continue
        axes=candidate_axes(lines,prior,gray.shape,box,np.array([w,h]),profile,view)
        if proposed is not None and len(tokens)>=3 and prior.get('value') is not None:
            red=red_axis(view,proposed)
            if red:
                revised=red[0]
                axes.insert(0,(revised,float(profile.probability(view,[revised])[0]),True))
        options=[]
        for axis,prob,known in axes:
            for q in ([axis] if known else [axis,axis[::-1]]):
                marks=neighboring_marks(tokens,lines,*q)
                options.extend(bracket(q,marks,known,prob))
                if prior.get('value') is None and prob>=.79 and electric:
                    landed=at_observed_tick(q,marks,prob,geometries)
                    if landed:options.append(landed)
        for opt in sorted(options,key=lambda r:-r['quality'])[:8]:
            for key in ('shaft','mark_xy'):
                opt[key]=((np.asarray(opt[key])/[gray.shape[1],gray.shape[0]]*(box[2:]-box[:2])+box[:2])/[w,h]).tolist()
            opt.update(unit=unit,multiplier=factor,explicit_unit=bool(electric),bbox=(box/[w,h,w,h]).tolist())
            all_options.append(opt)
    return all_options


def select(prior,options):
    if not options:return prior
    scales={r['decimal_scale'] for r in options if 'decimal_scale' in r}
    if len(scales)>1:return prior
    decimal=next((r for r in options if 'decimal_scale' in r),None)
    if decimal:
        scale=decimal['decimal_scale']
        changed=dict(prior,value=decimal['value'],read_path='verified_scale_decimal',
                     decimal_evidence=decimal['matching'],decimal_correction_factor=scale)
        for key in ('anchor_values','observed_scale_interval'):
            if prior.get(key):changed[key]=[v*scale for v in prior[key]]
        if prior.get('printed_matches'):
            changed['printed_matches']=[[v*scale,angle,exact,raw] for v,angle,exact,raw in prior['printed_matches']]
        if 'printed_value' in prior:changed['printed_value']=prior['printed_value']*scale
        return changed
    ends=[o for o in options if o.get('terminal')]
    if ends and len({o['anchors'][1] for o in ends})==1:
        e=ends[0]
        result=dict(prior,value=e['value'],printed_value=e['value'],read_path='occluded_end_tick',
                    anchor_values=e['anchors'],anchor_xy_normalized=e['mark_xy'],interpolation_fraction=e['fraction'],
                    interpolation_method='shaft_intersection_with_tick_chord',terminal_numerals=e['verified_by'],
                    occluded_ocr_value=e['read_character'])
        result['observed_scale_interval']=[min(e['verified_by']),max(e['anchors'])]
        result['source_printed_matches']=result.pop('printed_matches',[])
        result.pop('angular_fraction',None)
        return result
    options=[o for o in options if 'quality' in o]
    if not options:return prior
    best=max(options,key=lambda r:r['quality'])
    if best['quality']<5.25 or best['shaft_probability']<.52 and not best['prior_axis']:return prior
    v=best['value']*best['multiplier']
    width=np.ptp(best['span'])*best['multiplier']
    competitors=[r for r in options if r['quality']>best['quality']-.65 and abs(r['value']*r['multiplier']-v)>.13*width]
    if competitors:return prior
    if prior.get('value') is not None:
        # Established readings are replaced only when three other graduations confirm
        # the new scale, or when the input needle ray and two other graduations confirm it.
        if best['support']<3 and not (best['prior_axis'] and best['support']>=2):return prior
        previous=prior.get('anchor_values') or []
        if prior.get('exact_labels',0)>=3 and any(a not in previous for a in best['anchors']):return prior
        if not best['explicit_unit'] or prior.get('read_path') not in {'numbered_tick_grid','electrical_scale_sequence','local_angular_bracket','registered_electrical_estimate'}:return prior
        if abs(v-prior['value'])<.008*width:return prior
    result=dict(prior,kind='pointer',status='candidate',read_path='electrical_neighbor_ticks',
                value=float(v),printed_value=best['value'],unit=best['unit'],multiplier=best['multiplier'],
                anchor_values=best['anchors'],anchor_xy_normalized=best['mark_xy'],
                pivot_xy_normalized=best['shaft'][0],tip_xy_normalized=best['shaft'][1],
                pivot_kind='visible_needle_base',interpolation_fraction=best['fraction'],interpolation_method='shaft_intersection_with_tick_chord',
                bbox=best['bbox'],
                observed_scale_interval=[s*best['multiplier'] for s in best['span']],scale_support=best['support']+2,
                shaft_probability=best['shaft_probability'],reading_basis='with_unit',
                experimental=True,confidence=None,estimate_only=True,acceptance_passed=False,alarm=None)
    for key in ('reason','angular_fraction','scale_values','printed_matches','scale_selection_uncertain','measurements'):
        result.pop(key,None)
    return result
