"""Cross-check a questionable electrical scale against printed labels and measured tick positions."""
import re
from itertools import combinations

import cv2
import numpy as np
from scipy.signal import find_peaks

from .optical_dial import face_view, tokens
from .electrical_legends import text_groups


def eligible(prior):
    if (prior.get('kind')!='pointer' or prior.get('value') is None or prior.get('channels')
            or prior.get('scale_selection_uncertain') or prior.get('multiplier',1)!=1
            or prior.get('read_path') not in ('numbered_tick_grid','trained_face_numbered_grid','rectified_electrical_face')
            or prior.get('unit') not in (None,'A','V','µA','mA','kA','mV','kV')):
        return False
    matches=prior.get('printed_matches') or []
    if len(matches)<3:return False
    values,angles=np.asarray([m[:2] for m in matches],float).T
    if np.any(np.diff(values)<=0) or np.any(np.diff(angles)<=0):return False
    rate=np.diff(angles)/np.diff(values)
    return bool(max(rate)>1.38*min(rate) or any(not m[2] for m in matches)
                or prior.get('source_read_path')=='numbered_tick_grid' and prior.get('rectified_corners'))


def numeral_boxes(gray):
    """Include small baseline dots between digit components in the OCR crop."""
    mask=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,41,7)
    _,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    boxes=[(x,y,x+w,y+h) for x,y,w,h,a in stats[1:] if 6<=h<=49 and 2<=w<=3.5*h and .10*w*h<a<.94*w*h]
    words=set()
    for a in boxes:
        x,y,r,b=a; height=b-y
        line=sorted(q for q in boxes if abs(q[3]-b)<.35*height and .55*height<q[3]-q[1]<1.65*height)
        start=line.index(a)
        if start and x-line[start-1][2]<.80*height:continue
        group=[a]
        for q in line[start+1:]:
            if q[0]-group[-1][2]>.8*height:break
            group.append(q)
        if not 1<=len(group)<=5:continue
        l=min(v[0] for v in group); top=min(v[1] for v in group)
        rr=max(v[2] for v in group); bot=max(v[3] for v in group)
        if rr-l>5.2*(bot-top):continue
        words.add((l,top,rr,bot))
    return sorted(words)


def read_legends(photo,axis,ocr,numeral=None):
    gray=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY)
    base,tip=axis;radius=np.linalg.norm(tip-base);h,w=gray.shape
    words=[]
    for contrast in (False,True):
        for word in tokens(photo,ocr,contrast):
            if word['value'] is None or word['confidence']<.65:continue
            d=np.asarray(word['xy'])-base
            words.append((word['value'],float(np.arctan2(d[0],-d[1])),np.linalg.norm(d)/radius,
                          word['h'],'detected'+str(contrast),0,word['confidence']))
    for rot in (0,30,60,-30,-60):
        matrix=cv2.getRotationMatrix2D((w/2,h/2),rot,1)
        view=cv2.warpAffine(gray,matrix,(w,h),borderMode=cv2.BORDER_REPLICATE)
        inv=cv2.invertAffineTransform(matrix); boxes=[]; centers=[]
        rectangles=sorted(set(numeral_boxes(view)).union(text_groups(view)))
        for x,y,r,b in rectangles:
            pos=inv@[(x+r)/2,(y+b)/2,1];rel=pos-base
            rad=np.linalg.norm(rel)/radius
            angle=float(np.arctan2(rel[0],-rel[1]))
            if not (.57<rad<.92 or 1.06<rad<1.49) or abs(angle)>2.5:continue
            pad=max(1,round(.08*(b-y)))
            boxes.append([max(0,x-pad),min(w,r+pad),max(0,y-pad),min(h,b+pad)])
            centers.append((angle,rad,b-y))
        if not boxes:continue
        selection=np.argsort([-z[2] for z in centers])[:65]
        boxes=[boxes[i] for i in selection]; centers=[centers[i] for i in selection]
        if numeral is not None:
            crops=[cv2.resize(view[t:b,x:r],None,fx=2.5,fy=2.5,interpolation=cv2.INTER_CUBIC) for x,r,t,b in boxes]
            for variant in range(2):
                batch=crops if variant==0 else [cv2.threshold(p,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1] for p in crops]
                for word,meta in zip(numeral.read(batch),centers):
                    if word and word[1]>=.88:words.append((float(word[0]),*meta,'glyph'+str(variant),rot,float(word[1])))
        raw=ocr.recognize(view,horizontal_list=boxes,free_list=[],detail=1,reformat=False,batch_size=12,
                          allowlist='0123456789.',contrast_ths=.06)
        for poly,s,cf in raw:
            if cf<.78 or not re.fullmatch(r'(?:0|[1-9]\d{0,3})(?:\.\d{1,3})?',s):continue
            p=np.asarray(poly);xy=inv@[*p.mean(0),1];d=xy-base
            words.append((float(s),float(np.arctan2(d[0],-d[1])),np.linalg.norm(d)/radius,
                          float(np.ptp(p[:,1]))/1.36,'ocr',rot,float(cf)))
    return words


def merge_words(words):
    groups=[]
    for word in sorted(words,key=lambda w:-w[-1]):
        value,a,r,h,source,rotation,confidence=word
        group=next((g for g in groups if g[0][0]==value and abs(g[0][1]-a)<.055 and abs(g[0][2]-r)<.065),None)
        if group is None:groups.append([word])
        else:group.append(word)
    marks=[]
    for group in groups:
        votes={(w[4],w[5]) for w in group}
        if len(votes)<2 and not any(w[0]%1 and w[4].startswith('detected') and w[-1]>.75 for w in group):continue
        v=group[0][0];coords=np.median([w[1:4] for w in group],axis=0)
        marks.append((v,*coords,len(votes)))
    return marks


def stroke_tracks(gray,axis):
    """Extract the physical strokes in independent narrow ribbons around the scale."""
    a,b=axis
    radius=np.linalg.norm(b-a)
    if radius<36:return []
    phi=np.arange(-2.55,2.55,.0025)
    rays=np.column_stack((np.sin(phi),-np.cos(phi)))
    radii=np.arange(.76,1.265,.0075)
    xy=(a+rays[:,None]*(radius*radii[None,:,None])).astype('f')
    polar=cv2.remap(gray,xy[:,:,0],xy[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype('f')
    shift=max(3,round(1.7/(radius*.0025)))
    ink=np.minimum(np.roll(polar,shift,0),np.roll(polar,-shift,0))-polar
    support=cv2.dilate((ink>4.5).astype('B'),np.ones((5,1),'B')).sum(axis=1)
    tracks=[]
    for i in range(3,len(radii)-3,2):
        if not .89<=radii[i]<=1.13:continue
        line=polar[:,i-2:i+3].mean(1)
        peaks,stats=find_peaks(-line,distance=6,prominence=9.)
        if len(peaks)>=5:
            tracks.append((phi[peaks],support[peaks].astype(float),float(radii[i])))
    return tracks


def snap(angles,support,angle):
    ix=np.flatnonzero(abs(angles-angle)<.085)
    if not len(ix):return None
    rank=support[ix] - 95*abs(angles[ix]-angle)
    return int(ix[rank.argmax()])


def counted_pairs(track,marks,theta):
    """Return only observed enclosing strokes; a missing tick invalidates that view."""
    angles,support,rad=track
    points=sorted(((m,snap(angles,support,m[1])) for m in marks),key=lambda z:z[0][1])
    answers=[]
    for (first,i),(last,j) in combinations(points,2):
        if i is None or j is None or i>=j:continue
        if (first[0]>=last[0] or angles[j]-angles[i]>1.75 or abs(first[2]-last[2])>.21
                or max(first[3],last[3])>1.95*min(first[3],last[3])):continue
        count=j-i
        if not 4<=count<=32:continue
        local=angles[i:j+1];gaps=np.diff(local)
        if max(gaps)>2.2*min(gaps) or max(gaps)>.19:continue
        # A double or missing stroke would change the count; compare each gap to its own neighbours.
        ratios=gaps[1:]/gaps[:-1]
        if np.any(ratios>1.56) or np.any(ratios<1/1.56):continue
        step=(last[0]-first[0])/count
        mantissa=step/10**np.floor(np.log10(step))
        if min(abs(mantissa-v) for v in (1,2,2.5,4,5,10))>.025:continue
        k=int(np.clip(np.searchsorted(angles,theta)-1,0,len(angles)-2))-i
        if not 0<=k<count:
            # Walk at most two explicitly photographed minor strokes from an adjacent
            # numbered interval. Another *printed* number must bracket the shaft on
            # its other side, and a missing or interrupted scale stops the walk.
            before=k<0
            other=first if before else last
            # Never infer values past the last independently observed numbered anchor.
            proposed=first[0]+(k+.5)*step
            evidence=[m for m,n in points if n is not None and abs(m[2]-other[2])<.15 and
                      (angles[n]<theta and m[0]<proposed if before else angles[n]>theta and m[0]>proposed)]
            if not evidence or not -2<=k<=count+1:continue
            ds=np.diff(angles[i+k:i+1] if before else angles[j:i+k+2])
            pitch=gaps[0 if before else -1]
            if not len(ds) or min(ds)<.52*pitch or max(ds)>1.45*pitch:continue
        bounds=angles[i+k:i+k+2]
        if len(bounds)!=2 or not bounds[0]<=theta<=bounds[1]:continue
        frac=float((theta-bounds[0])/(bounds[1]-bounds[0]))
        minor=first[0]+step*np.array([k,k+1])
        answers.append(dict(value=float(minor[0]+frac*step),bounds=minor.tolist(),fraction=frac,
                            angles=bounds.tolist(),labels=[first[0],last[0]],major_angles=local[[0,-1]].tolist(),
                            step=float(step),ribbon=rad,raw_pitch_ratio=float(max(gaps)/min(gaps))))
    return answers


def review(image,prior,ocr,numeral=None):
    if not eligible(prior):return prior
    view=face_view(image,prior)
    if view is None:return prior
    photo,axis,box=view
    words=read_legends(photo,axis,ocr,numeral)
    result=from_words(photo,axis,prior,words)
    if result.get('value')==prior['value']:
        from .extended_fan_ticks import extended_reading
        extended=extended_reading(image,prior,merge_words(words))
        if extended is not None:
            values=np.asarray(extended['labels'])
            angles=np.asarray(extended['major_angles'])
            spacing=measured_spacing(values,angles)
            result=publish_reading(prior,extended,spacing)
            result['anchor_xy_normalized']=extended['tick_xy_normalized'][:2]
            return result
    if result is not prior and result.get('read_path')=='locally_counted_electrical_graduations':
        evidence=result['graduation_layout_evidence']
        angles=np.asarray(evidence['angles'])
        radius=np.linalg.norm(axis[1]-axis[0])*evidence['ribbon']
        xy=axis[0]+radius*np.column_stack((np.sin(angles),-np.cos(angles)))
        full=(box[:2]+xy/photo.shape[1::-1]*(box[2:]-box[:2]))/image.shape[1::-1]
        result['anchor_xy_normalized']=full.tolist()
    return result


def spacing_evidence(best,track,marks,prior):
    """Characterise angular spacing per unit in this photograph, not mechanical linearity."""
    angles,support,_=track
    v0,v1=best['labels'];a0,a1=best['major_angles']
    base=[m for m in marks if m[0] in (v0,v1) and min(abs(m[1]-a0),abs(m[1]-a1))<.09]
    if not base:return dict(status='undetermined')
    radius=np.mean([m[2] for m in base])
    extra={}
    for value,a,r,h,votes in marks:
        if abs(r-radius)>.18 or votes<2 or not (value<v0 and a<a0-.13 or value>v1 and a>a1+.13):continue
        k=snap(angles,support,a)
        if k is None:continue
        direct=any(m[0]==m[3]==value and m[2] and abs(m[1]-a)<.10 for m in prior['printed_matches'])
        extra.setdefault(value,[]).append((direct,votes,angles[k]))
    options=[]
    for v,obs in extra.items():
        obs.sort(reverse=True)
        if len(obs)>1 and obs[0][:2]==obs[1][:2]:continue
        options.append((v,float(obs[0][-1])))
    left=max((p for p in options if p[0]<v0),default=None)
    right=min((p for p in options if p[0]>v1),default=None)
    neighbours=[p for p in (left,(v0,a0),(v1,a1),right) if p is not None]
    values,angles=np.asarray(neighbours).T
    if len(values)<3:return dict(status='undetermined',major_marks=neighbours)
    return measured_spacing(values,angles)


def measured_spacing(values,angles):
    neighbours=np.column_stack((values,angles)).tolist()
    pitch=np.diff(angles)/np.diff(values)
    if min(pitch)<=0:return dict(status='undetermined',major_marks=neighbours)
    ratio=float(max(pitch)/min(pitch))
    status='nonuniform_in_image' if ratio>=1.30 else 'approximately_uniform_in_image' if ratio<=1.15 else 'undetermined'
    return dict(status=status,major_marks=neighbours,angular_pitch_per_unit=pitch.tolist(),pitch_ratio=ratio)


def publish_reading(prior,best,spacing):
    updated=dict(prior,value=best['value'],read_path='locally_counted_electrical_graduations',
                 graduation_layout_evidence=best,source_read_path=prior['read_path'],anchor_values=best['bounds'],
                 scale_spacing=spacing)
    for key in ('printed_matches','scale_evidence','anchor_xy_normalized','measurements','visible_tick_pair',
                'scale_values','printed_value','angular_fraction','exact_labels','local_scale_proposal'):
        updated.pop(key,None)
    return updated


def from_words(photo,axis,prior,words):
    direction=axis[1]-axis[0]; theta=np.arctan2(direction[0],-direction[1])
    marks=merge_words(words)
    raw=prior['printed_matches'];maximum=max(m[0] for m in raw)
    # OCR on tilted three-digit numbers also sees a trailing single digit in isolation.
    # Require two known denominations on the correct ring, independently reread from pixels.
    known={m[0] for m in raw if m[2] and m[0]==m[3]}
    valid=[]
    for m in marks:
        if not 0<=m[0]<=1.6*maximum or 0<m[0]<.05*maximum:continue
        # A repeated denomination at distinct positions is ambiguous. Resolve it only
        # when the original grid's literal OCR independently reported the same position.
        dup=[n for n in marks if n[0]==m[0] and abs(n[1]-m[1])>.12 and abs(n[2]-m[2])<.22]
        if m[0]!=0 and dup and not any(q[2] and q[3]==m[0] and abs(q[1]-m[1])<.10 for q in raw):
            continue
        if m[0]==0 and any(n[0]>=10 and abs(n[1]-m[1])<.10 and abs(n[2]-m[2])<.11 for n in marks):continue
        valid.append(m)
    corroborated=[]
    for m in valid:
        ring=[n for n in valid if abs(m[2]-n[2])<=.24 and max(n[3],m[3])<1.95*min(n[3],m[3])]
        anchors={n[0] for n in ring}
        if len(anchors&known)<2 and not (len(anchors&known)>=1 and sum(v%1!=0 for v in anchors)>=2):continue
        # Use the sequence supporting this numeral rather than assuming equal angular gaps.
        seq=[n for n in ring if (n[0]-m[0])*(n[1]-m[1])>0 and abs(n[1]-m[1])>.12]
        if not any((a[0]-b[0])*(a[1]-b[1])>0 and abs(a[1]-b[1])>.12 for a,b in combinations(seq,2)):continue
        corroborated.append(m)
    if len(corroborated)<3:return prior
    gray=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY)
    options=[]
    tracks=stroke_tracks(gray,axis)
    for t in tracks:options.extend(counted_pairs(t,corroborated,theta))
    groups={}
    for opt in options:groups.setdefault((*opt['labels'],opt['step']),[]).append(opt)
    usable=[]
    for (lo,hi,step),opts in groups.items():
        if len({q['ribbon'] for q in opts})<3:continue
        vals=np.array([q['value'] for q in opts])
        if np.ptp(vals)>.50*step:continue
        result=min(opts,key=lambda q:abs(q['value']-np.median(vals))).copy()
        result['supporting_ribbons']=len({q['ribbon'] for q in opts});usable.append(result)
    if not usable:return prior
    usable.sort(key=lambda q:(-q['supporting_ribbons'],q['labels'][1]-q['labels'][0]))
    best=usable[0]
    if any(abs(a['value']-best['value'])>max(a['step'],best['step'])*.65 for a in usable[1:]):return prior
    track=next(t for t in tracks if t[2]==best['ribbon'])
    spacing=spacing_evidence(best,track,corroborated,prior)
    if abs(best['value']-prior['value'])<.015*maximum:
        return dict(prior,scale_spacing=spacing)
    best['method']='count_between_visible_printed_marks'
    best['coordinate_system']='radians_clockwise_from_up_about_shaft_base_in_face_crop'
    return publish_reading(prior,best,spacing)
