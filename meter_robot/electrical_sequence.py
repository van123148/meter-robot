"""Resolve a sector needle against a sequence of printed graduations."""
from collections import Counter
import re

import cv2
import numpy as np

from .dial_labels import printed_unit
from .electrical_scale import candidate_scales
from .local_bracket import _regions
from .sector_print import gradients, graduation_geometry, graduation_ring, radial_needle, scale_numbers


def eligible(prior):
    if prior.get('unit') not in (None,'V','A','mA','µA','mV','kV','kA'):
        return False
    return (prior.get("value") is None or
            (prior.get("read_path") == "local_angular_bracket" and
             prior.get("anchor_source") != "matched_print"))


def views(image, prior):
    localization = dict(prior.get("localization") or {})
    if len(localization.get("face_boxes", [])) > 1:
        return
    if prior.get("bbox") is not None:
        localization.setdefault("scale_window", prior["bbox"])
    regions=list(_regions(image.shape, localization))
    yield from regions
    for proposal in panel_proposals(image):
        scale=np.array([image.shape[1],image.shape[0]]*2)
        if all(np.max(abs((np.array(box)-proposal)/scale))>.05 for box in regions):
            regions.append(proposal)
            yield proposal


def panel_proposals(image):
    """Find a pale dial surrounded by a darker enclosure, including small dials."""
    h,w=image.shape[:2]
    s=600/max(w,h)
    small=cv2.resize(image,(max(1,round(w*s)),max(1,round(h*s))))
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    scored=[]
    for level in set(int(np.percentile(gray,p)) for p in (49,68,83)):
        mask=cv2.morphologyEx((gray>level).astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),'uint8'))
        contours=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        for contour in contours:
            x,y,a,b=cv2.boundingRect(contour)
            area=cv2.contourArea(contour)
            if not (.008*gray.size<area<.66*gray.size and min(a,b)>24 and .75<a/b<3.8 and area>.50*a*b):
                continue
            roi=gray[y:y+b,x:x+a]
            if np.mean(roi>level)<.5:
                continue
            edges=cv2.Canny(roi,35,100)
            density=(edges[b//10:9*b//10,a//12:11*a//12]>0).mean()
            if not .026<density<.28:
                continue
            score=area**.30*min(.13,density)*(area/(a*b))
            box=np.rint(np.array([x-.07*a,y-.10*b,x+1.07*a,y+1.12*b])/s)
            scored.append((score,np.clip(box,0,[w,h,w,h]).astype(int)))
    chosen=[]
    for _,box in sorted(scored,key=lambda c:-c[0]):
        if any(np.max(abs((box-a)/[w,h,w,h]))<.085 for a in chosen):
            continue
        chosen.append(box)
        if len(chosen)==2:
            break
    return chosen


def observe(ocr, crop):
    # The red channel preserves black numerals under an adjacent red pointer.
    # Local contrast makes the same pass usable on underexposed black needles.
    h, w = crop.shape[:2]
    factor = 810 / max(w, h)
    image = cv2.resize(crop, (max(1, round(w*factor)), max(1, round(h*factor))))
    gray = cv2.createCLAHE(2.5, (8, 8)).apply(image[:, :, 2])
    found = ocr.readtext(gray, detail=1, paragraph=False, min_size=6, text_threshold=.35,
                         low_text=.18, mag_ratio=1.30, width_ths=.10)
    tokens=[(str(word), float(score), (np.asarray(box)/gray.shape[::-1]).tolist())
            for box, word, score in found]
    verified=list(multiplier_tokens(ocr,crop,tokens))
    tokens.extend(verified)
    tokens.extend(unroll_labels(ocr,crop,tokens))
    return tokens


def unroll_labels(ocr,crop,tokens):
    """Read tilted numerals upright along the arc, then map boxes back to the photograph."""
    features=gradients(crop)
    if features is None:
        return []
    size=np.array(features[0].shape[::-1])
    centered=[(s,c,np.mean(box,axis=0)) for s,c,box in tokens]
    numbers=scale_numbers(centered,size)
    ring=graduation_ring(features,numbers, min(2,len(numbers)))
    if ring is None:
        return []
    center,radius,marks,_=ring
    angles=np.arctan2(marks[:,0]-center[0],center[1]-marks[:,1])
    angles=angles[abs(angles)<1.52]
    if len(angles)<9 or np.ptp(angles)<.36:
        return []
    lo,hi=np.quantile(angles,[.025,.975])+[-.15,.15]
    width=min(1080,max(280,round(365*(hi-lo))))
    height=184
    def mapping(x,y):
        theta=lo+x/(width-1)*(hi-lo)
        distance=radius*(1.44-.68*y/(height-1))
        return (np.stack((center[0]+np.sin(theta)*distance,center[1]-np.cos(theta)*distance),axis=-1)/size)
    y,x=np.indices((height,width),dtype='f')
    coords=(mapping(x,y)*crop.shape[1::-1]).astype('f')
    strip=cv2.remap(crop[:,:,2],coords[:,:,0],coords[:,:,1],cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_CONSTANT,borderValue=238)
    strip=cv2.createCLAHE(2.,(9,3)).apply(strip)
    found=ocr.readtext(strip,detail=1,paragraph=False,min_size=5,text_threshold=.33,low_text=.18,width_ths=.10)
    out=[]
    for box,s,conf in found:
        if conf<.42 or not re.fullmatch(r'[+-]?\d{1,4}(?:[.,]\d{1,2})?',s):
            continue
        xy=np.array(box)
        if np.ptp(xy[:,1])>.55*height or xy[:,1].min()<=1 or xy[:,1].max()>=height-2:
            continue
        p=mapping(xy[:,0],xy[:,1])
        if np.all((p>=0)&(p<=1)):
            out.append((s,float(conf),p.tolist()))
    return out


def multiplier_tokens(ocr,crop,tokens):
    """Reread the suffix of a central multiplier legend, including its unit."""
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    for word,conf,box in tokens:
        if conf<.36 or not re.fullmatch(r'[x×m][0-9oiIhl]{1,4}[av]',word,re.I):
            continue
        points=np.asarray(box)*gray.shape[::-1]
        l,t=np.maximum(0,np.floor(points.min(0))).astype(int)
        r,b=np.minimum(gray.shape[::-1],np.ceil(points.max(0))).astype(int)
        patch=gray[t:b,l:r]
        if min(patch.shape)<8:
            continue
        # A shaft over the multiplication sign can look like M. In that case
        # require rising and falling diagonals in the prefix, as well as two
        # agreeing independent crops of the digits and engineering letter.
        if word[0].lower()=='m':
            left=gray[t:b,max(0,l-round(.30*(r-l))):l+max(6,round(.32*patch.shape[1]))]
            lines=cv2.createLineSegmentDetector().detect(left)[0]
            if lines is None:
                continue
            diff=lines[:,0,2:]-lines[:,0,:2]
            diag=diff[(abs(diff[:,0])>.055*patch.shape[0]) & (abs(diff[:,1])>.05*patch.shape[0])]
            slopes=diag[:,1]/diag[:,0]
            if not (np.any((slopes>.4)&(slopes<3)) and np.any((slopes<-.4)&(slopes>-3))):
                continue
        votes=Counter()
        for cut in (.10,.16,.22):
            part=patch[:,round(cut*patch.shape[1]):]
            part=cv2.resize(part,None,fx=64/part.shape[0],fy=64/part.shape[0],interpolation=cv2.INTER_CUBIC)
            for _,text,score in ocr.recognize(part,allowlist='0123456789AV',detail=1):
                if score>.76 and re.fullmatch(r'(10|100|1000)[AV]',text):
                    votes[text]+=1
        if votes and votes.most_common(1)[0][1]>=2:
            yield 'x'+votes.most_common(1)[0][0],.95,box


def _scale_fit(numbers, center, tip, radius):
    """Vote for a locally linear scale using distinct positions, then interpolate on its two nearest inliers."""
    if len(numbers) < 3:
        return None
    values = np.array([v for v, _ in numbers])
    pts = np.array([p for _, p in numbers])
    delta = pts-center
    angles = np.arctan2(delta[:, 0], -delta[:, 1])
    theta = np.arctan2(tip[0]-center[0], center[1]-tip[1])
    radii = np.linalg.norm(delta,axis=1)
    valid = (abs(angles)<1.56) & (radii>.55*radius) & (radii<1.48*radius)
    best = None
    for i, j in zip(*np.triu_indices(len(numbers),1)):
        gap = angles[j]-angles[i]
        if not (valid[i] and valid[j]) or abs(gap)<.28 or values[j]==values[i]:
            continue
        slope = (values[j]-values[i])/gap
        residual = abs((values-values[i])/slope+angles[i]-angles)
        indices = np.flatnonzero(valid & (residual<.042+.035*abs(gap)) &
                                 (np.abs(radii - (radii[i]+radii[j])*.5)<.23*radius))
        indices = sorted(indices,key=lambda idx: angles[idx])
        if len(indices)<3 or len(set(values[indices]))!=len(indices):
            continue
        ph, vs = angles[indices], values[indices]
        steps = np.diff(vs)
        if not (np.all(steps>0) or np.all(steps<0)):
            continue
        multiples = steps/min(abs(steps))
        if max(abs(multiples))>6 or max(abs(multiples-np.round(multiples)))>.04:
            continue
        if theta<ph[0]-.028 or theta>ph[-1]+.028:
            continue
        k = np.clip(np.searchsorted(ph,theta)-1,0,len(ph)-2)
        f = float(np.clip((theta-ph[k])/(ph[k+1]-ph[k]),0.,1.))
        score = (len(ph), float(np.ptp(ph)), -float(np.mean(residual[indices])))
        if best is None or score>best[0]:
            best = (score,vs.tolist(),[float(vs[k]),float(vs[k+1])],f)
    return best


def _optical_rays(crop, observations, old_ray):
    features=gradients(crop)
    if features is None:
        return
    gray=features[0]
    size=np.array(gray.shape[::-1])
    numbers=scale_numbers(observations,size)
    if not 3<=len(numbers)<=24:
        return
    fan=graduation_geometry(crop,features,numbers)
    if fan is not None:
        yield 'graduation_fan', numbers, fan[0],fan[2][2],fan[1],size
    if old_ray is not None:
        center,tip=old_ray*size
        yield 'previous_ray',numbers,center,tip,np.linalg.norm(tip-center),size
    # A cropped sector may hide the pivot. Infer it from the arc of printed
    # numbers and check for a thin physical stroke directed into that arc.
    for group in sorted(candidate_scales(observations),key=lambda g:-np.ptp(g[:,1]))[:8]:
        pts=group[:,1:3]*size
        if not (np.all(np.diff(pts[:,0])>0) or np.all(np.diff(pts[:,0])<0)):
            continue
        system=2*(pts[1:]-pts[0])
        if np.linalg.cond(system)>15:
            continue
        center=np.linalg.solve(system, np.sum(pts[1:]**2-pts[0]**2,axis=1))
        radius=np.linalg.norm(pts[0]-center)
        if center[1]<max(pts[:,1]) or not .21*size[0]<radius<1.5*size[0]:
            continue
        angles=np.arctan2(pts[:,1]-center[1],pts[:,0]-center[0])
        ray=radial_needle(gray,center,radius,angles)
        if ray is not None:
            yield 'printed_arc_and_stroke',numbers,center,ray[2],radius,size


def _line_against_legends(crop,tokens,unit):
    """Locate an exposed needle and intersect it with the polyline through the legends."""
    h,w=crop.shape[:2]
    scale=520/max(h,w)
    tile=cv2.resize(crop,(max(1,round(w*scale)),max(1,round(h*scale))))
    H,W=tile.shape[:2]
    cleaned=[(s.strip(' "`~\''),c,p) for s,c,p in tokens]
    groups=candidate_scales(cleaned)
    if not groups and unit:
        numbers=scale_numbers(cleaned,np.ones(2)*520)
        from itertools import combinations
        for (v1,p1),(v2,p2) in combinations(numbers,2):
            if v1==v2 or min(v1,v2)<0:
                continue
            pts=np.array([p1,p2])/520
            span=abs(pts[1,0]-pts[0,0])
            if not .20<span<.89 or abs(pts[1,1]-pts[0,1])>.38*span:
                continue
            groups.append(np.column_stack(([v1,v2],pts,[.75,.75])))
    if not groups:
        return
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    contrast=cv2.createCLAHE(2.5,(6,6)).apply(gray)
    blue,green,red=cv2.split(tile.astype('int16'))
    redness=np.maximum(0,red-np.maximum(green,blue))
    red_mask=(redness>np.maximum(16,.15*red)).astype('uint8')
    _,regions,stats,_=cv2.connectedComponentsWithStats(red_mask)
    lines=[]
    for idx,stat in enumerate(stats[1:],1):
        if stat[4]<15:
            continue
        yy,xx=np.where(regions==idx)
        xy=np.column_stack([xx,yy]).astype('float32')
        mid=xy.mean(0);local=xy-mid
        _,sing,axis=np.linalg.svd(local,full_matrices=False)
        if sing[0]<7*max(sing[1],1):
            continue
        length=np.ptp(local@axis[0])
        if length>.075*max(W,H):
            lines.append((mid,axis[0],length,3.0))
    found=cv2.createLineSegmentDetector().detect(contrast)[0]
    if found is not None:
        for p,q in found[:,0].reshape(-1,2,2):
            length=np.linalg.norm(q-p)
            if length<.10*max(W,H):
                continue
            axis=(q-p)/length
            if abs(axis[1])<.46:
                continue
            normal=np.array([-axis[1],axis[0]])
            sample=p+np.linspace(.14,.86,21)[:,None]*(q-p)
            def intensities(offset):
                pos=(sample+offset*normal).astype('f')
                return cv2.remap(gray,pos[:,0:1],pos[:,1:2],cv2.INTER_LINEAR).ravel().astype(float)
            best=None
            for shift in (-2.,0.,2.):
                valley=np.minimum(intensities(shift-4),intensities(shift+4))-intensities(shift)
                q25=np.percentile(valley,25)
                if q25>4 and (best is None or q25>best[0]):
                    best=(q25,shift)
            if best:
                lines.append(((p+q)*.5+best[1]*normal,axis,length,min(1.8,.55+best[0]/65)))
    options=[]
    for group in groups:
        g=group[np.argsort(group[:,1])]
        pts=g[:,1:3]*[W,H]
        dx=pts[-1,0]-pts[0,0]
        if dx<.18*W or (np.abs(np.diff(pts[:,1]))>1.1*np.diff(pts[:,0])).any():
            continue
        # A fan arches towards the scale labels. Axis and curve are in pixels.
        for mid,axis,length,weight in lines:
            if abs(axis[1])<.40 or length<.20*dx or mid[1]<pts[:,1].min():
                continue
            normal=np.array([-axis[1],axis[0]]);signed=(pts-mid)@normal
            hits=np.flatnonzero(signed[:-1]*signed[1:]<=0)
            if len(hits)!=1:
                continue
            i=hits[0];f=abs(signed[i])/(abs(signed[i])+abs(signed[i+1])+1e-9)
            tip=pts[i]+f*(pts[i+1]-pts[i])
            if abs(abs((tip-mid)@axis)-length/2)>.31*dx or tip[1]>mid[1]+.07*dx:
                continue
            if axis[1]<0:
                axis=-axis
            base=mid+length*.45*axis
            # A measuring shaft points back towards the interior of its own scale.
            below=tip+axis*.6*dx
            if abs(below[0]-pts[:,0].mean())>.57*dx:
                continue
            score=weight*min(1.,length/dx)*(.7+.30*np.mean(g[:,3]))
            options.append((score,len(g),g[:,0].tolist(),g[i:i+2,0].tolist(),float(f),
                            base/[W,H],tip/[W,H],weight==3.))
    if options:
        return max(options,key=lambda a:(a[1],a[0]))


def read_sequence(image, prior, observations):
    from .local_bracket import printed_dimensions
    h,w=image.shape[:2]
    best=None
    scaled_prior=None
    for (x,y,r,b), tokens in observations:
        crop=image[y:b,x:r]
        centered=[(word,conf,np.mean(box,axis=0)) for word,conf,box in tokens]
        units=[printed_unit(word) for word,conf,_ in tokens if conf>.55]
        if any(u and u not in ('V','A','mA','µA','mV','kV','kA') for u in units):
            continue
        formatted=[(box,word,conf) for word,conf,box in tokens]
        unit,factor,conflict=printed_dimensions(formatted)
        if conflict:
            continue
        if unit and prior.get('unit') and unit!=prior['unit']:
            continue
        if not unit:
            unit=prior.get('unit')
        if unit and unit not in ('V','A','mA','µA','mV','kV','kA'):
            continue
        old=None
        if 'pivot_xy_normalized' in prior and 'tip_xy_normalized' in prior:
            old=(np.array([prior['pivot_xy_normalized'],prior['tip_xy_normalized']])*[w,h]-[x,y])/[r-x,b-y]
        if factor!=1 and prior.get('printed_value') is not None and prior.get('multiplier',1.)==1.:
            # The legend must belong to the already measured dial.
            if np.max(abs(np.array(prior.get('bbox',[0,0,1,1]))-[x/w,y/h,r/w,b/h]))<.06:
                scaled_prior=dict(prior,unit=unit,multiplier=factor,value=prior['printed_value']*factor,
                                  reading_basis='with_unit',multiplier_verified=True,
                                  observed_scale_interval=[v*factor for v in sorted(prior['anchor_values'])])
        hits=[]
        line=_line_against_legends(crop,centered,unit)
        if line is not None:
            strength,n,scale,anchors,f,base,tip,red=line
            if (n>=3 or unit) and (red or strength>.20):
                hits.append(((n,2 if red else 0,.4,strength),scale,anchors,f,
                             'colored_shaft' if red else 'dark_shaft',base,tip,np.ones(2)))
        for method,numbers,center,tip,radius,size in _optical_rays(crop,centered,old):
            fit=_scale_fit(numbers,center,tip,radius)
            if fit is None:
                continue
            quality,scale,anchors,f=fit
            score=(quality[0],1 if method=='graduation_fan' else 0,quality[1],quality[2])
            hits.append((score,scale,anchors,f,method,center,tip,size))
        for score,scale,anchors,f,method,center,tip,size in hits:
            if best is not None and best[0]>=score:
                continue
            raw=anchors[0]+f*(anchors[1]-anchors[0])
            def scene(pt):
                return ((pt/size*[r-x,b-y]+[x,y])/[w,h]).tolist()
            best=(score,dict(kind='pointer',status='candidate',read_path='electrical_scale_sequence',
                    estimate_only=True,experimental=True,acceptance_passed=False,alarm=None,confidence=None,
                    value=float(raw*factor),printed_value=float(raw),unit=unit,multiplier=factor,
                    scale_values=scale,anchor_values=anchors,angular_fraction=f,geometry_method=method,
                    reading_basis='with_unit' if unit else 'printed_scale',bbox=[x/w,y/h,r/w,b/h],
                    observed_scale_interval=[min(scale)*factor,max(scale)*factor],
                    pivot_xy_normalized=scene(center),tip_xy_normalized=scene(tip)))
            band_input=crop,centered,center/size,tip/size
    if scaled_prior:
        return scaled_prior
    if best:
        proposal=best[1]
        from .bordered_graduations import calibrate
        crop,observed,base,tip=band_input
        band=calibrate(crop,dict(proposal,base=base,tip=tip),observed)
        if band:
            factor=proposal['multiplier']
            low=band['counted_bounds'][0]
            origin='nonzero_start' if low>0 else 'zero_start' if low==0 else 'signed_range'
            proposal.update(scale_spacing=dict(status='approximately_uniform_in_image',method='bounded_graduation_row'),
                            scale_origin=dict(status=origin,first_value=low*factor,method='counted_from_printed_marks'),
                            graduation_band=band,printed_value=band['printed_reading'],
                            anchor_values=band['interpolation_bounds'],angular_fraction=band['angular_fraction'],
                            value=band['printed_reading']*factor,
                            observed_scale_interval=[v*factor for v in band['counted_bounds']],
                            interpolation_bounds=[v*factor for v in band['interpolation_bounds']])
            return proposal
        if (prior.get('value') is not None and prior.get('unit')==proposal['unit']
                and sorted(prior.get('anchor_values',[]))==sorted(proposal['anchor_values'])
                and abs(prior['value']-proposal['value'])<.025*np.ptp(proposal['anchor_values'])):
            return None
        return proposal
    return None


def recheck(reader,image,prior):
    if not eligible(prior):
        return prior
    from .fast_match import over_deadline
    boxes=list(views(image,prior))
    if not boxes:
        return dict(prior,electrical_recheck='multiple_faces') if prior.get('value') is None else prior
    observations=[]
    for box in boxes:
        if over_deadline():
            break
        observations.append((box,observe(reader.ocr,image[box[1]:box[3],box[0]:box[2]])))
    if not observations:
        return prior
    sequence=read_sequence(image,prior,observations)
    if sequence is not None and sequence.get('multiplier_verified'):
        return sequence
    matcher=reader.scale_reader.electrical_registration
    if matcher is not None and not over_deadline():
        for x,y,r,b in boxes:
            if over_deadline():
                break
            calibrated=matcher.read(image[y:b,x:r])
            if calibrated is None:
                continue
            def scene(xy):
                return ((np.asarray(xy)*[r-x,b-y]+[x,y])/image.shape[1::-1]).tolist()
            bounds=calibrated['values']
            return dict(kind='pointer',status='candidate',read_path='registered_electrical_estimate',
                        value=calibrated['value'],unit=calibrated['unit'],anchor_values=bounds,
                        observed_scale_interval=[min(bounds),max(bounds)],estimate_only=True,
                        experimental=True,confidence=None,acceptance_passed=False,alarm=None,
                        reading_basis='with_unit',bbox=[x/image.shape[1],y/image.shape[0],r/image.shape[1],b/image.shape[0]],
                        pivot_xy_normalized=scene(calibrated['pivot']),tip_xy_normalized=scene(calibrated['tip']),
                        pivot_kind='visible_needle_base',numeral_agreement=calibrated['ink_score'])
    if sequence is not None:
        return sequence
    if prior.get('value') is not None:
        return prior
    count=max(len(set(v for v,_ in scale_numbers([(s,c,np.mean(p,axis=0)) for s,c,p in tokens],np.array([520,520]))))
              for _,tokens in observations)
    return dict(prior,electrical_recheck='insufficient_numeric_labels' if count<2 else 'unresolved_scale_or_needle',
                distinct_numeric_labels_in_best_view=count)
