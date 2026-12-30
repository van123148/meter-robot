"""Read current dial numerals at registered positions before using the photographed scale."""
import re

import cv2
import numpy as np

from .electrical_needle import regions,segments
from .electrical_registration import band_shaft
from .electrical_bracket import cross,intersect
from .electrical_red_line import red_axis
from .sector_ticks import graduated_arc


def verify_legend(ocr,photo,centres,values):
    # Rectifying patches first keeps small rotated numerals on a common baseline.
    gray=cv2.createCLAHE(2.,(6,6)).apply(photo[:,:,2])
    hypotheses=[]
    for scale in (.84,1.20):
        sheet=np.full((64*len(values),144),255,np.uint8);boxes=[]
        for k,(pos,value) in enumerate(zip(centres,values)):
            height=int(13*scale)
            width=int(scale*(8+6*len(f'{value:g}')))
            x,y=np.rint(pos).astype(int)
            a,b=max(0,y-height),min(400,y+height+1);l,r=max(0,x-width),min(400,x+width+1)
            if min(b-a,r-l)<5:continue
            z=gray[a:b,l:r]
            lo,hi=np.percentile(z,[7,90])
            if hi-lo<12:continue
            z=np.uint8(np.clip((z.astype('f')-lo)*255/(hi-lo),0,255))
            z=cv2.resize(z,(min(132,round(45*z.shape[1]/z.shape[0])),45),interpolation=cv2.INTER_CUBIC)
            sheet[64*k+8:64*k+53,5:5+z.shape[1]]=z
            boxes.append([0,10+z.shape[1],64*k+2,64*k+60])
        if not boxes:continue
        for poly,word,conf in ocr.recognize(sheet,horizontal_list=boxes,free_list=[],detail=1,reformat=False,batch_size=8,allowlist='0123456789.-'):
            if conf<.64 or not re.fullmatch(r'-?(?:0|[1-9]\d{0,3})(?:\.\d{1,2})?|-?\.\d{1,2}',word):continue
            i=int(np.mean(np.asarray(poly)[:,1])//64)
            if 0<=i<len(values):hypotheses.append((i,float(word)))
    options=[]
    for k in (.001,.01,.1,1.,10.,100.,1000.):
        found={i for i,v in hypotheses if abs(v-k*values[i])<1e-6}
        if len(found)>=2 and np.ptp(values[list(found)])>=.26*np.ptp(values):
            options.append((len(found),k,sorted(found)))
    options.sort(reverse=True)
    if not options or len(options)>1 and options[0][0]==options[1][0]:return None
    return options[0]


def crossings(photo,needle,marks,values,center):
    curve=graduated_arc(marks,20);unit=np.arange(len(curve))/20
    vals=np.interp(unit,np.arange(len(values)),values)
    extent=np.linalg.norm(marks[-1]-marks[0])
    candidates=[]
    def add(axis,confidence,method):
        p,q=np.asarray(axis)
        if np.linalg.norm(p-center)>np.linalg.norm(q-center):p,q=q,p
        d=q-p;length=np.linalg.norm(d)
        if length<.20*extent:return
        if abs(cross(d/length,center-p))>.12*extent:return
        for j,(a,b) in enumerate(zip(curve,curve[1:])):
            hit=intersect([p,q],a,b)
            if hit is None or not 0<=hit[0]<=1 or not .60<hit[1]<1.91:continue
            pt=a+hit[0]*(b-a)
            if np.linalg.norm(pt-q)>.31*extent:continue
            candidates.append((float(vals[j]+hit[0]*(vals[j+1]-vals[j])),confidence,method,p,pt,j//20))
            return
    _,prob=needle.probabilities(photo)
    for strength,axis in segments(prob)[:2]:
        if strength<.56:continue
        axis=axis*400
        add(axis,strength,'mask')
        red=red_axis(photo,axis)
        if red is not None:add(red[0],min(1.,red[1]/28),'red')
    ridge=band_shaft(photo,marks,values,center)
    if ridge is not None and ridge['line_signal']>=12:
        add(400*np.array([ridge['base'],ridge['tip']]),min(1.,ridge['line_signal']/32),'ridge')
    if not candidates:return None
    # Separate optical traces must reach the same graduation on the current photo.
    for c in sorted(candidates,key=lambda x:-(x[1]+.12*(x[2]=='red'))):
        agree=[o for o in candidates if abs(o[0]-c[0])<=.025*np.ptp(values)]
        if len({o[2] for o in agree})>=2 or c[1]>.94 and len(candidates)==1:
            return c,len({o[2] for o in agree})


def read(image,prior,matcher,needle,ocr,window):
    h,w=image.shape[:2];size=np.array([w,h]);options=[]
    for match in matcher.match(image,prior,regions=list(regions(image,prior,window)))[:4]:
        if match['n']<12 or match['ink']<.54 or match['unit']<.48:continue
        i=match['i'];unit=str(matcher.data['units'][i]);mat=np.asarray(match['H'])
        if prior.get('unit') not in (None,unit):continue
        tile=cv2.warpPerspective(image,mat,(400,400),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        keep=np.isfinite(matcher.data['values'][i])
        values=matcher.data['values'][i,keep];marks=matcher.data['marks'][i,keep]
        checked=verify_legend(ocr,tile,matcher.data['numerals'][i,keep],values)
        if checked is None:continue
        n,k,indices=checked
        if n==2 and (match['n']<24 or match['ink']<.67 or match['unit']<.53):continue
        obs=crossings(tile,needle,marks,values,matcher.data['pivot'][i])
        if obs is None:continue
        (v,quality,method,p,q,j),support=obs
        if support<2 and n<3:continue
        project=lambda pts:(cv2.perspectiveTransform(np.array(pts,dtype='f').reshape(1,-1,2),mat)[0]/size).tolist()
        pairs=values[j:j+2]*k
        if len(pairs)!=2:continue
        options.append(dict(value=float(v*k),unit=unit,anchor_values=pairs.tolist(),anchor_xy_normalized=project(marks[j:j+2]),
            observed_scale_interval=(values[[0,-1]]*k).tolist(),printed_labels_checked=(values[indices]*k).tolist(),
            axis=project([p,q]),rank=match['quality']*n*(1+.18*support),reading_evidence=method,shaft_methods=support,
            n_inliers=match['n'],registered_print=str(matcher.data['keys'][i])))
    if not options:return prior
    options.sort(key=lambda o:-o['rank']);best=options[0];span=np.ptp(best['observed_scale_interval'])
    if any(o['rank']>.67*best['rank'] and (o['unit']!=best['unit'] or abs(o['value']-best['value'])>.045*span) for o in options[1:]):return prior
    nearby=prior.get('value') is not None and abs(prior['value']-best['value'])<.024*span
    if prior.get('value') is not None and prior.get('unit') and nearby:return prior
    if prior.get('value') is not None and not nearby and (best['shaft_methods']<2 or len(best['printed_labels_checked'])<3):return prior
    v=prior['value'] if nearby else best['value']
    p,q=best.pop('axis');best.pop('rank')
    best.update(kind='pointer',value=v,status='candidate',quantity='voltage',instrument_type='voltmeter',
        instrument_type_source='matched_and_reread_print',classification=prior.get('classification'),read_path='verified_voltage_print',
        pivot_xy_normalized=p,tip_xy_normalized=q,pivot_kind='visible_needle_base',reading_basis='with_unit',
        confidence=None,experimental=True,estimate_only=True,acceptance_passed=False,alarm=None)
    return best
