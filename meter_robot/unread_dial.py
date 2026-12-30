"""Recover an abstention only when a visible shaft and its own graduation train agree."""
from itertools import combinations
import re

import cv2
import numpy as np

from . import inset_needle, painted_arc, sector_print
from .electrical_legends import recognize_labels, scan
from .electrical_scene import proposals
from .measurement_units import inspection_result, unit_labels


def misplaced_axis(prior):
    decision=prior.get('classification') or {}
    target=decision.get('bbox');region=prior.get('bbox');pivot=prior.get('pivot_xy_normalized')
    scores=prior.get('anchor_ocr_confidence') or []
    body=prior.get('needle_body_evidence') or {}
    if not (prior.get('kind')=='pointer' and prior.get('status')=='candidate' and prior.get('value') is not None
            and prior.get('read_path')=='local_angular_bracket' and not prior.get('unit') and not prior.get('channels')
            and not prior.get('scale_selection_uncertain') and prior.get('active_range') is None
            and prior.get('active_terminal') is None and prior.get('selected_channel') is None
            and decision.get('source')=='electrical_scale_window.pt' and decision.get('score',0)>.65
            and target is not None and region is not None and pivot is not None and scores and min(scores)<.58
            and body.get('axis_reliable') is False):
        return False
    l,t,r,b=target;x,y,rr,bb=region
    return ((r-l)*(b-t)<.22*(rr-x)*(bb-y) and
            not (l-.05<=pivot[0]<=r+.05 and t-.05<=pivot[1]<=b+.05))


def eligible(prior):
    loc=prior.get('localization') or {}
    return misplaced_axis(prior) or (prior.get('kind') in ('pointer','unknown') and prior.get('value') is None
            and prior.get('status')=='unreadable' and prior.get('reason') in
            ('need at least three visible scale labels','Need one isolated dial','Pointer outside scale',
             'interrupted_shaft_without_verified_scale','Uncertain dial keypoints','non-monotonic scale',
             'unsupported_or_uncertain_meter_family')
            and len(loc.get('face_boxes',[]))<=1 and len(loc.get('pose_boxes',[]))<=1
            and prior.get('active_range') is None and prior.get('selected_channel') is None
            and not any(prior.get(k) for k in ('channels','display_state','scale_selection_uncertain',
                                                'ambiguous_scale','active_terminal')))


def tilted_band(image,ocr):
    h,w=image.shape[:2]
    tile=cv2.resize(image,None,fx=600/max(h,w),fy=600/max(h,w))
    green,red=painted_arc.paint_masks(tile)
    if min(green.mean(),red.mean())<.001:return None
    size=np.array(tile.shape[1::-1])
    readings=[]
    for degrees in (25,38,-25,-38):
        mat=cv2.getRotationMatrix2D(tuple(size/2),degrees,1.)
        face=cv2.warpAffine(tile,mat,tuple(size),borderMode=cv2.BORDER_REPLICATE)
        arc=inset_needle.inset_arc(face)
        if arc is None:
            arcs=painted_arc.painted_arcs(face)
            if not arcs or (len(arcs)>1 and arcs[1]['score']>.86*arcs[0]['score']):continue
            arc=arcs[0]
        strip,curve,normal,depth=painted_arc.arc_strip(face,arc)
        shaft=inset_needle.paper_shaft(strip,depth,arc)
        if shaft is None:continue
        span=arc['hi']-arc['lo']
        marks=painted_arc.scale_track(painted_arc.printed_numbers(strip,depth,arc,ocr),span)
        if len(marks)<4:continue
        profiles=inset_needle.band_profiles(strip,depth,arc['thickness'])
        ticks=painted_arc.tick_track(profiles,depth,painted_arc.fill_gaps(strip,depth,marks,ocr))
        if len(ticks)<4:continue
        other=painted_arc.tapered_shaft(face,curve,normal,arc,ticks)
        if other is None or abs(other['s']-shaft['s'])>.019*span:continue
        s=(shaft['s']+other['s'])*.5
        pair=inset_needle.neighbouring_grid(profiles,ticks,s)
        if pair is None:continue
        value,indices,bounds=pair
        base_idx=round(shaft['s']+shaft['end']*shaft['slope'])
        if not 0<=base_idx<len(curve):continue
        axis=[curve[base_idx]-shaft['end']*normal[base_idx],curve[round(s)]]
        inv=cv2.invertAffineTransform(mat)
        def undo(xy):
            return (np.asarray(xy)@inv[:,:2].T+inv[:,2])/size
        measured=[float(m['v']) for m in ticks]
        unit=painted_arc.end_unit(face,curve,arc,ticks,ocr)
        candidate=dict(value=float(value),unit=unit,axis=undo(axis),points=undo(curve[indices]),
                       bounds=list(map(float,bounds)),printed=measured,method='tilted_paper_shaft',
                       pivot='visible_needle_base')
        for old in readings:
            if (np.max(abs(old['axis'][-1]-candidate['axis'][-1]))<.018 and
                    old['bounds']==candidate['bounds'] and abs(old['value']-value)<.04*np.ptp(measured)):
                if old['unit'] and unit and old['unit']!=unit:return None
                candidate['unit']=unit or old['unit']
                return candidate
        readings.append(candidate)
    return None


# In the unwrapped annulus the ray crosses column ORIGIN. Distances are pixels per radian.
ORIGIN=1005
DENSITY=320


def annulus(gray,c,r,theta):
    phi=theta+(np.arange(2*ORIGIN+1)-ORIGIN)/DENSITY
    radii=1.47-np.arange(272)/300
    direction=np.column_stack((np.cos(phi),np.sin(phi)))
    xy=(c+r*radii[:,None,None]*direction).astype('f')
    return cv2.remap(gray,xy[:,:,0],xy[:,:,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=222)


def numerals(ocr,gray,center,radius,ticks,theta,strip):
    h,w=gray.shape
    fan=dict(center=center,radius=radius,ticks=ticks,size=np.array([w,h]),box=(0,0,w,h))
    native=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    words=scan(ocr,native,fan)
    labels=[]
    def add(text,score,x,depth):
        t=text.strip(" '\x22").replace(',','.')
        if (score>=.60 and .60<depth<1.42 and 0<x<2*ORIGIN and
                re.fullmatch(r'-?(?:0|[1-9]\d{0,3})(?:\.\d{1,2})?',t)):
            labels.append((float(x),float(t),float(depth),float(score)))
    for text,score,poly in recognize_labels(ocr,native,fan)+words:
        delta=np.mean(poly,axis=0)*[w,h]-center
        phi=np.angle(np.exp(1j*(np.arctan2(delta[1],delta[0])-theta)))
        add(text,score,ORIGIN+DENSITY*phi,np.linalg.norm(delta)/radius)
    for top,bot in ((53,126),(169,263)):
        view=strip[top:bot]
        for poly,text,score in ocr.readtext(view,allowlist='0123456789.,-',text_threshold=.32,
                                             low_text=.16,min_size=5,width_ths=.15,mag_ratio=1.4):
            x,y=np.mean(poly,axis=0)
            add(text,score,x,1.47-(y+top)/300)
    unique=[]
    for row in sorted(labels,key=lambda r:-r[3]):
        if not any(row[1]==q[1] and abs(row[0]-q[0])<14 for q in unique):unique.append(row)
    return sorted(unique),words


def tick_profiles(band):
    # The signed top-hat enhances narrow dark radial strokes. Taking two depths
    # prevents a numeral or a scratch in just one part of the annulus forming a grid.
    response=cv2.morphologyEx(band,cv2.MORPH_BLACKHAT,np.ones((1,17),np.uint8))
    return [np.percentile(response[a:b],65,axis=0) for a,b in ((122,143),(141,160))]


def tick_positions(profile):
    signal=profile.astype('f')[None]
    maxima=cv2.dilate(signal,np.ones((1,9),np.uint8))
    floor=cv2.erode(signal,np.ones((1,17),np.uint8))
    idx=np.flatnonzero((signal[0]>=maxima[0]-.01)&(signal[0]-floor[0]>=5)&(signal[0]>8))
    peaks=np.array([int(np.median(group)) for group in np.split(idx,np.flatnonzero(np.diff(idx)>1)+1)
                   if len(group)],dtype=int)
    keep=[p for p in peaks if profile[p]>=.28*np.percentile(profile[peaks[abs(peaks-p)<110]],78)]
    return np.asarray(keep,dtype=int)


def physical_interval(peaks,a,b):
    line=peaks[(peaks>=a)&(peaks<=b)]
    if len(line)<3 or line[0]!=a or line[-1]!=b:return None
    gaps=np.diff(line)
    pitch=np.median(gaps)
    variation=abs(gaps/pitch-1)
    if len(gaps)>42 or max(variation)>.56 or np.mean(variation<.30)<.83:return None
    return line


def measured_grid(peaks,xs,vs,pair):
    a,b=xs[pair:pair+2].astype(int)
    grid=physical_interval(peaks,a,b)
    if grid is None:return None
    pitch=(b-a)/(len(grid)-1)
    step=(vs[pair+1]-vs[pair])/(len(grid)-1)
    levels=list(np.linspace(vs[pair],vs[pair+1],len(grid)))
    points=grid.tolist()
    if a<=ORIGIN<=b:return points,levels
    # A covered endpoint can be reached by *counting* visible strokes back
    # from a printed interval. A second numbered interval must set the same pitch.
    other=1-pair
    ratio=(vs[other+1]-vs[other])/step
    count=round(ratio)
    if count<2 or abs(ratio-count)>.02 or abs((xs[other+1]-xs[other])/count/pitch-1)>.18:return None
    direction=-1 if ORIGIN<a else 1
    edge=0 if direction<0 else -1
    limit=min(xs[0],ORIGIN) if direction<0 else max(xs[-1],ORIGIN)
    if min(abs(ORIGIN-xs))>1.14*max(np.diff(xs)):return None
    for _ in range(2*count+2):
        pred=points[edge]+direction*pitch
        choices=peaks[abs(peaks-pred)<.28*pitch]
        if len(choices)!=1:return None
        p=int(choices[0]);v=levels[edge]+direction*step
        if direction<0:points.insert(0,p);levels.insert(0,v)
        else:points.append(p);levels.append(v)
        if points[0]<=ORIGIN<=points[-1] or abs(ORIGIN-p)<=.17*pitch:return points,levels
        if (p-limit)*direction>pitch:return None
    return None


def scale_read(labels,profile):
    peaks=tick_positions(profile)
    if len(peaks)<5:return None
    marks=[]
    for x,value,radius,score in labels:
        near=peaks[abs(peaks-x)<=15]
        if len(near):
            k=int(near[np.argmin(abs(near-x))])
            marks.append((k,value,radius,score))
    choices=[]
    for triple in combinations(marks,3):
        xs,vs,rs,cs=np.array(triple).T
        if min(np.diff(xs))<45:continue
        if np.ptp(rs)>.15 and not (vs[0]==0 and np.ptp(rs)<.26 and abs(rs[1]-rs[2])<.10):continue
        rates=np.diff(vs)/np.diff(xs)
        if rates[0]*rates[1]<=0 or abs(rates[0]/rates[1]-1)>.19:continue
        # Allow a missed numeral only if the remaining printed intervals share a scale.
        span=np.ptp(vs)
        for j in sorted((0,1),key=lambda k:abs(np.clip(ORIGIN,*xs[k:k+2])-ORIGIN)):
            train=measured_grid(peaks,xs,vs,j)
            if train is None:continue
            grid,levels=map(np.asarray,train)
            n=int(np.clip(np.searchsorted(grid,ORIGIN)-1,0,len(grid)-2))
            if (min(vs)==0 and min(levels[n:n+2])<0) or (max(vs)==0 and max(levels[n:n+2])>0):
                continue
            agree=[q for q in marks if xs[0]-3<=q[0]<=xs[-1]+3 and abs(q[2]-rs.mean())<.16
                   and abs(np.interp(q[0],xs,vs)-q[1])<.036*span]
            support=len(set(q[1] for q in agree))
            choices.append((support,float(min(cs)),float(np.interp(ORIGIN,grid,levels)),grid[n:n+2],
                            levels[n:n+2],sorted(set(q[1] for q in agree)),float(span)))
            break
    if not choices:return None
    choices.sort(key=lambda q:(-q[0],-q[1]))
    best=choices[0]
    if any(q[0]>=best[0] and abs(q[2]-best[2])>.035*min(q[-1],best[-1]) for q in choices[1:]):return None
    return best


def unresolved_face(prior):
    ranks=prior.get('classification') or {}
    regions=prior.get('localization') or {}
    return (prior.get('value') is None and prior.get('kind')=='pointer' and prior.get('reason')=='Need one isolated dial'
            and ranks.get('family')=='pointer' and ranks.get('score',0)>=.80
            and not regions.get('face_boxes') and not regions.get('pose_boxes'))


def fractional_marks(tile,ocr,gray,center,radius,theta,labels):
    from .local_bracket import _rotated_tokens
    if not any(v==0 for _,v,_,_ in labels) or not any(0<abs(v)<1 for _,v,_,_ in labels):return labels
    # The screen-facing camera sees tilted font on the sides of a small circular scale.
    # A decimal must recur at the same place after rotating the original colour crop.
    face=cv2.resize(tile,(512,512),interpolation=cv2.INTER_CUBIC)
    records=[];extra=[]
    for deg in (0,-28,28):
        for poly,text,confidence in _rotated_tokens(ocr,face,deg):
            if confidence<.60 or not re.fullmatch(r'-?0[.,]\d{1,2}',text):continue
            value=float(text.replace(',','.'))
            delta=np.mean(poly,axis=0)/512*np.array(gray.shape[::-1])-center
            r=float(np.linalg.norm(delta)/radius)
            if not .60<r<1.4:continue
            x=ORIGIN+DENSITY*np.angle(np.exp(1j*(np.arctan2(delta[1],delta[0])-theta)))
            for previous,old_v,old_r,prob,other_deg in records:
                if other_deg!=deg and old_v==value and abs(x-previous)<15 and abs(r-old_r)<.055:
                    extra.append(((previous+x)*.5,value,(r+old_r)*.5,min(confidence,prob)))
            records.append((x,value,r,float(confidence),deg))
    return sorted([*labels,*extra])


def corroborate_local_ticks(answers,profiles):
    """Validate the same two measured strokes at another radius, without a second OCR fit."""
    if sum(q is not None for q in answers)!=1:return None
    primary=0 if answers[0] is not None else 1
    q=answers[primary]
    support,confidence,_,edges,values,_,_=q
    left,right=edges
    if support<3 or confidence<.68 or not left<ORIGIN<right:return None
    peaks=tick_positions(profiles[1-primary])
    k=np.searchsorted(peaks,ORIGIN)
    if k==0 or k==len(peaks):return None
    other=peaks[k-1:k+1]
    # A shaft centred on a thick graduation can produce two dark edges.
    # Demand two enclosing, separately resolved peaks in both radial slices.
    width=right-left
    if width<6 or np.max(abs(edges-other))>min(4.,.26*width):return None
    nearby=tick_positions(profiles[primary])
    gaps=np.diff(nearby)
    mid=(nearby[:-1]+nearby[1:])*.5
    clean=gaps[(abs(mid-ORIGIN)>1.6*width)&(abs(mid-ORIGIN)<8*width)]
    if len(clean)>=4 and not .68*np.median(clean)<=width<=1.45*np.median(clean):return None
    if min(profiles[1-primary][other])<12:return None
    estimate=float(np.interp(ORIGIN,other,values))
    if abs(estimate-q[2])>.22*abs(np.diff(values)[0]):return None
    return q,(support,confidence,estimate,other,values,q[5],q[6])


def separate_shaft_from_ticks(answers,profiles,labels,strip):
    """Remove a shaft edge splitting a subdivision, using two printed intervals and visible strokes."""
    present=[(i,q) for i,q in enumerate(answers) if q is not None]
    if len(present)!=1:return None
    i,fit=present[0]
    support,conf,_,_,_,printed,span=fit
    if support<3 or conf<.68:return None
    peaks=tick_positions(profiles[i])
    observations=sorted((x,v,d) for x,v,d,c in labels if v in printed and c>=.68)
    intervals=[]
    for a,b in zip(observations,observations[1:]):
        if a[1]>=b[1] or b[0]-a[0]<45 or abs(b[2]-a[2])>.18:continue
        start,end=[peaks[np.argmin(abs(peaks-k))] for k in (a[0],b[0])]
        line=peaks[(peaks>=start)&(peaks<=end)]
        if len(line)<4:continue
        gaps=np.diff(line)
        away=abs((line[:-1]+line[1:])*.5-ORIGIN)>18
        if not np.any(away):continue
        pitch=np.median(gaps[away])
        if pitch<6 or max(abs(start-a[0]),abs(end-b[0]))>.45*pitch:continue
        count=round((end-start)/pitch)
        if not 3<=count<=43:continue
        expected=np.linspace(start,end,count+1)
        observed=line[np.argmin(abs(line[:,None]-expected),axis=0)]
        if len(np.unique(observed))!=len(expected) or np.max(abs(observed-expected))>.33*pitch:continue
        intervals.append((a[1],b[1],observed,(b[1]-a[1])/count))
    confirmed=[]
    response=cv2.morphologyEx(strip,cv2.MORPH_BLACKHAT,np.ones((1,17),np.uint8))
    bands=((102,116),(107,121),(144,158)) if i==0 else ((107,121),(122,136),(161,175))
    for first,last,observed,step in intervals:
        if not observed[0]<ORIGIN<observed[-1]:continue
        if not any((u==last or v==first) and np.isclose(s,step,rtol=.025) for u,v,_,s in intervals):continue
        j=int(np.searchsorted(observed,ORIGIN)-1);pair=observed[j:j+2];width=pair[1]-pair[0]
        values=first+step*np.array([j,j+1])
        for a,b in bands:
            other_profile=np.percentile(response[a:b],67,axis=0)
            other_ticks=tick_positions(other_profile)
            if not len(other_ticks):continue
            other=other_ticks[np.argmin(abs(other_ticks[:,None]-pair),axis=0)]
            if (np.max(abs(other-pair))>min(4,.24*width) or min(other_profile[other])<10
                    or not other[0]<ORIGIN<other[1]):continue
            results=[(support,conf,float(np.interp(ORIGIN,p,values)),p,values,printed,span) for p in (pair,other)]
            confirmed.append(results)
    if not confirmed or np.ptp([q[0][2] for q in confirmed])>.10*abs(np.diff(confirmed[0][0][4])[0]):return None
    return confirmed[0]


def aligned_printed_tick(answers,profiles):
    """A shaft may cover an end graduation. Verify its printed value and the adjacent stroke."""
    available=[(i,q) for i,q in enumerate(answers) if q is not None]
    if len(available)!=1:return None
    i,q=available[0]
    support,confidence,_,edges,values,printed,span=q
    width=edges[1]-edges[0];j=int(np.argmin(abs(edges-ORIGIN)))
    if support<3 or confidence<.68 or width<6 or abs(edges[j]-ORIGIN)>min(2,.13*width):return None
    if not any(np.isclose(values[j],v) for v in printed):return None
    secondary=profiles[1-i];peaks=tick_positions(secondary)
    if len(peaks)<2:return None
    indexes=[int(np.argmin(abs(peaks-k))) for k in edges]
    if indexes[1]!=indexes[0]+1:return None
    other=peaks[indexes]
    if (abs(other[j]-ORIGIN)>min(2,.13*width) or np.max(abs(other-edges))>min(4,.23*width)
            or np.min(secondary[other])<12):return None
    value=float(values[j])
    return (support,confidence,value,edges,values,printed,span),(support,confidence,value,other,values,printed,span)


def interrupted_ray(gray,center,radius,theta):
    """Corroborate an interrupted radial-contrast peak with collinear edge segments."""
    direction=np.array([np.cos(theta),np.sin(theta)])
    normal=np.array([-direction[1],direction[0]])
    edges=cv2.Canny(gray,40,108)
    lines=cv2.HoughLinesP(edges,1,np.pi/360,max(12,round(.14*radius)),
                          minLineLength=max(9,round(.18*radius)),maxLineGap=max(2,round(.07*radius)))
    if lines is None:return None
    radii=np.linspace(.25,.99,63);covered=np.zeros(len(radii),bool);farthest=0.
    for p in lines[:,0].reshape(-1,2,2):
        tangent=p[1]-p[0];length=np.linalg.norm(tangent)
        if abs(tangent@direction)<.998*length or max(abs((p-center)@normal))>.045*radius:continue
        near,far=np.sort((p-center)@direction/radius)
        if far<.37 or near>1.01:continue
        covered|=(radii>=near)&(radii<=far)
        farthest=max(farthest,min(1.,far))
    if (not np.any(covered[radii<.55]) or not np.any(covered[radii>.82])
            or covered.mean()<.53):return None
    return (float(covered.mean()),theta,center+farthest*radius*direction)


def counted_end_tick(labels,strip,axis):
    """Verify a covered end numeral by counting uninterrupted ticks to three printed values."""
    if abs(axis-ORIGIN)>15:return None
    response=cv2.morphologyEx(strip,cv2.MORPH_BLACKHAT,np.ones((1,17),np.uint8))
    results=[];trains=[]
    for lo,hi in ((128,141),(140,153),(153,166),(164,177)):
        profile=np.percentile(response[lo:hi],66,axis=0);peaks=tick_positions(profile)
        if len(peaks)<12:continue
        end=int(peaks[np.argmin(abs(peaks-axis))])
        for direction in (-1,1):
            ordered=peaks[(peaks-end)*direction>0][::direction]
            if len(ordered)<8:continue
            pitch=abs(ordered[0]-end)
            if not 7<=pitch<=53 or abs(axis-end)>min(4,.15*pitch) or abs(ORIGIN-end)>.37*pitch:continue
            # A real end lacks another tick in the continuation of the same train.
            if np.any(abs(peaks-(end-direction*pitch))<.28*pitch):continue
            train=[end];current=float(pitch)
            for _ in range(75):
                gaps=(ordered-train[-1])*direction
                choices=ordered[(gaps>.63*current)&(gaps<1.39*current)]
                if len(choices)!=1:break
                following=int(choices[0]);gap=abs(following-train[-1])
                if not .56*pitch<=gap<=1.55*pitch:break
                current=.65*current+.35*gap;train.append(following)
            if len(train)<8:continue
            train=np.asarray(train);observed=[]
            for x,value,depth,score in labels:
                if score<.70:continue
                for k in np.argsort(abs(train-x))[:2]:
                    if k==0:continue
                    local_pitch=np.median(abs(np.diff(train[max(0,k-2):k+3])))
                    if abs(train[k]-x)<=.76*local_pitch:observed.append((int(k),value,depth,score))
            best={}
            for item in observed:
                key=item[:2]
                if key not in best or item[3]>best[key][3]:best[key]=item
            observed=sorted(sorted(best.values(),key=lambda item:-item[3])[:48])
            trains.append((lo,train,observed))
            for a,b,c in combinations(observed,3):
                if b[0]-a[0]<3 or c[0]-b[0]<3 or a[0]>1.20*(b[0]-a[0]):continue
                if max(a[2],b[2],c[2])-min(a[2],b[2],c[2])>.18:continue
                step=(b[1]-a[1])/(b[0]-a[0])
                if not step or not np.isclose(step,(c[1]-b[1])/(c[0]-b[0]),rtol=.004):continue
                value=a[1]-a[0]*step
                if min(a[1],b[1],c[1])>=0 and value<-.001*abs(step):continue
                pair=train[:2];vals=np.array([value,value+step])
                if direction<0:pair=pair[::-1];vals=vals[::-1]
                results.append((lo,float(value),pair,vals,[a[1],b[1],c[1]],min(a[3],b[3],c[3]),
                                train,[(a[0],a[1]),(b[0],b[1]),(c[0],c[1])]))
    verified=[]
    for a in results:
        for layer,train,seen in trains:
            if abs(a[0]-layer)<12 or np.sign(train[1]-train[0])!=np.sign(a[6][1]-a[6][0]):continue
            agreed=[k for k,v in a[7] if any(j==k and val==v for j,val,_,_ in seen)]
            if len(agreed)<2:continue
            n=max(agreed)+1;pitch=abs(a[2][1]-a[2][0])
            if np.max(abs(train[:n]-a[6][:n]))>min(5.,.23*pitch):continue
            pair=train[:2] if train[0]<train[1] else train[:2][::-1]
            verified.append((a,(layer,a[1],pair,a[3],a[4],a[5])))
    if not verified:return None
    if any(not np.allclose(a[3],verified[0][0][3]) for a,b in verified):return None
    return tuple((3,v[5],v[1],v[2],v[3],v[4],float(np.ptp(v[4]))) for v in verified[0])


def fan_read(tile,ocr,check_fraction=False,*,local_confirmation=False,face_marks=()):
    raw=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    lo,hi=np.percentile(raw,[5,94])
    if hi-lo<7:return None
    lut=np.uint8(((np.arange(256)-lo)*245/(hi-lo)+6).clip(0,255))
    gray=cv2.LUT(raw,lut)
    features=sector_print.gradients(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR))
    ring=sector_print.graduation_ring(features,[],0) if features else None
    if ring is None:return None
    gray,mid,dirs,norm,length=features
    center,radius,ticks,_=ring
    angles=np.arctan2((ticks-center)[:,1],(ticks-center)[:,0])
    rays=sector_print.needle_lines(gray,mid,norm,dirs,length,center,radius)
    radial=sector_print.radial_needle(gray,center,radius,angles)
    if radial is None:return None
    if not rays:
        if not local_confirmation or np.min(abs(np.angle(np.exp(1j*(angles-radial[1])))))>.11:return None
        checked=interrupted_ray(gray,center,radius,radial[1])
        if checked is None:return None
        rays=[checked]
    ray=rays[0]
    if abs(np.angle(np.exp(1j*(ray[1]-radial[1]))))>.075:
        if not local_confirmation or np.min(abs(np.angle(np.exp(1j*(angles-ray[1])))))<=.11:return None
        alternatives=[r for r in rays[1:4] if abs(np.angle(np.exp(1j*(r[1]-radial[1]))))<=.075 and
                      np.min(abs(np.angle(np.exp(1j*(angles-r[1])))))<.065]
        if not alternatives:return None
        ray=alternatives[0]
    theta=ray[1]
    strip=annulus(gray,center,radius,theta)
    profiles=tick_profiles(strip)
    if min(len(tick_positions(p)) for p in profiles)<5:return None
    labels,words=numerals(ocr,gray,center,radius,ticks,theta,strip)
    for value,xy,confidence in face_marks:
        delta=np.asarray(xy)*gray.shape[::-1]-center
        depth=np.linalg.norm(delta)/radius
        at=ORIGIN+DENSITY*np.angle(np.exp(1j*(np.arctan2(delta[1],delta[0])-theta)))
        if .58<depth<1.45 and not any(v==value and abs(x-at)<12 for x,v,_,_ in labels):
            labels.append((float(at),value,float(depth),confidence))
    if face_marks:labels.sort()
    answers=[scale_read(labels,p) for p in profiles]
    if check_fraction and any(q is None for q in answers):
        more=fractional_marks(tile,ocr,gray,center,radius,theta,labels)
        if len(more)>len(labels):answers=[scale_read(more,p) for p in profiles]
    method='shaft_and_unwrapped_printed_ticks'
    if any(q is None for q in answers):
        agreed=corroborate_local_ticks(answers,profiles) if local_confirmation else None
        if agreed is None and local_confirmation:agreed=separate_shaft_from_ticks(answers,profiles,labels,strip)
        if agreed is None and local_confirmation:
            agreed=aligned_printed_tick(answers,profiles)
            if agreed is not None:method='shaft_on_verified_printed_tick'
        elif agreed is not None:method='shaft_between_verified_local_ticks'
        if agreed is None and local_confirmation:
            axis=ORIGIN+DENSITY*np.angle(np.exp(1j*(radial[1]-theta)))
            agreed=counted_end_tick(labels,strip,axis)
            if agreed is not None:method='shaft_on_counted_end_graduation'
        if agreed is None:return None
        answers=agreed
    a,b=answers
    if abs(a[2]-b[2])>.018*min(a[-1],b[-1]):return None
    if np.allclose(a[4],b[4]):
        if np.max(abs(a[3]-b[3]))>6:return None
    else:
        # The shaft can cover a graduation. Two sections through the same bold
        # stroke can legitimately bracket it on opposite sides of the shaft.
        shared=[v for x,v in zip(a[3],a[4]) for y,z in zip(b[3],b[4])
                if np.isclose(z,v) and max(abs(x-ORIGIN),abs(y-ORIGIN))<=3]
        if not shared:return None
    unit_boxes=[]
    for word,score,poly in words:
        points=np.asarray(poly)
        unit_boxes.append((word,score,np.r_[points.min(0),points.max(0)]))
    units={u for u,score,_ in unit_labels(unit_boxes) if score>.65}
    unit=next(iter(units)) if len(units)==1 else None
    xy=np.array(gray.shape[::-1])
    phi=theta+(a[3]-ORIGIN)/DENSITY
    endpoint=radial[2] if method=='shaft_on_counted_end_graduation' else ray[2]
    return dict(value=(a[2]+b[2])*.5,unit=unit,axis=np.array([center,endpoint])/xy,
                points=(center+radius*np.column_stack((np.cos(phi),np.sin(phi))))/xy,
                bounds=a[4].tolist(),printed=a[5],method=method,pivot='graduation_center')


def round_face(tile,ocr):
    from . import circular_reading
    from .local_bracket import _rotated_tokens
    from .pointer_recovery import visible_contrast
    face=cv2.resize(tile,(circular_reading.SIZE,)*2,interpolation=cv2.INTER_CUBIC)
    contrast=visible_contrast(face)
    words=[]
    for deg in (0,-28,28):words.extend(_rotated_tokens(ocr,contrast,deg))
    if len(circular_reading.numbers_from(words))<5:return None
    a=circular_reading.printed_dial(face,words)
    b=circular_reading.printed_dial(contrast,words)
    if not a or not b or min(a['distinct_numbers'],b['distinct_numbers'])<5:return None
    if (min(a['shaft_contrast'],b['shaft_contrast'])<25 or a['multiplier']!=1 or b['multiplier']!=1
            or np.max(abs(a['hub']-b['hub']))>.045 or np.max(abs(a['tip']-b['tip']))>.055
            or abs(a['value']-b['value'])>.015*min(np.ptp(a['anchor_values']),np.ptp(b['anchor_values']))):
        return None
    center=a['hub']*circular_reading.SIZE
    for _,_,angles,values,radius in circular_reading.tracks(circular_reading.numbers_from(words),center):
        if values.tolist()!=a['anchor_values']:continue
        i=int(np.clip(np.searchsorted(values,a['value'])-1,0,len(values)-2))
        phi=angles[i:i+2]
        xy=(center+radius*np.column_stack((np.cos(phi),np.sin(phi))))/circular_reading.SIZE
        return dict(value=a['value'],unit=a['unit'],axis=np.array([a['hub'],a['tip']]),points=xy,
                    bounds=values[i:i+2].tolist(),printed=a['anchor_values'],
                    method='localized_round_print_and_shaft',pivot='graduation_center')
    return None


def face_unit(tile,ocr):
    from .circular_reading import legends
    from .local_bracket import _rotated_tokens
    from .pointer_recovery import visible_contrast
    face=visible_contrast(cv2.resize(tile,(512,512),interpolation=cv2.INTER_CUBIC))
    readings=[]
    for angle in (0,-28,28):
        tokens=_rotated_tokens(ocr,face,angle)
        unit,mult,_=legends(tokens)
        if mult!=1:return None
        if unit:
            if unit in ('A','V'):
                centered=[(t,c,np.mean(poly,axis=0)/512) for poly,t,c in tokens]
                if not sector_print.standalone_unit(cv2.cvtColor(face,cv2.COLOR_BGR2GRAY),centered,unit):continue
            readings.append(unit)
    return readings[0] if len(readings)>=2 and len(set(readings))==1 else None


def review(reader,image,prior):
    if not eligible(prior):return prior
    ocr=getattr(reader.pointer,'ocr',None)
    if not callable(getattr(ocr,'recognize',None)) or not callable(getattr(ocr,'readtext',None)):return prior
    size=np.array(image.shape[1::-1])
    if min(size)<65:return prior
    box=np.r_[0,0,size]
    displaced=misplaced_axis(prior)
    q=None if displaced else tilted_band(image,ocr)
    if q is None:
        reviewer=reader.electrical_reviewer
        detected=proposals(image,reviewer.face,reader.device,False) if reviewer is not None else []
        if len([s for s,_ in detected if s>.40])>1:return prior
        boxes=[] if displaced else [box]
        if detected and detected[0][0]>.35:
            other=detected[0][1]
            if np.max(abs((other-box)/np.tile(size,2)))>.045:boxes.append(other)
        for box in boxes:
            x,y,r,b=box
            if displaced:
                from .lcd_screen_locator import iou
                if iou(box/np.tile(size,2),np.asarray(prior['classification']['bbox']))<.40:continue
            check_fraction=unresolved_face(prior) and (r-x)*(b-y)<.35*np.prod(size)
            q=None if displaced else fan_read(image[y:b,x:r],ocr,check_fraction)
            if q is None and (displaced or prior.get('reason')=='non-monotonic scale') and detected and np.array_equal(box,detected[0][1]):
                q=round_face(image[y:b,x:r],ocr)
            if q is not None:break
    if q is None:return prior
    if np.prod(box[2:]-box[:2])<.55*np.prod(size):
        # A wide shot can hide a second small panel in a single-pass detection.
        from .lcd_screen_locator import iou
        faces=proposals(image,reader.electrical_reviewer.face,reader.device,True)
        if any(score>=.52 and iou(box,other)<.12 for score,other in faces):return prior
    unit=q['unit']
    seen=prior.get('observed_unit')
    if unit is None and seen is None and q['method']=='shaft_and_unwrapped_printed_ticks':
        x,y,r,b=box
        unit=face_unit(image[y:b,x:r],ocr)
    if unit and seen and unit!=seen:return prior
    def place(coords):
        return (coords*(box[2:]-box[:2])+box[:2])/size
    axis=place(q['axis']);points=place(q['points'])
    if not np.all((np.r_[axis,points]>=0)&(np.r_[axis,points]<=1)):return prior
    from .auto_reader import describe
    result=dict(kind='pointer',value=q['value'],unit=unit or seen,observed_unit=unit or seen,
                status='candidate',estimate_only=True,confidence_calibrated=False,acceptance_passed=False,
                alarm=None,read_path=q['method'],bbox=(box/np.tile(size,2)).tolist(),
                pivot_xy_normalized=axis[0].tolist(),tip_xy_normalized=axis[1].tolist(),pivot_kind=q['pivot'],
                anchor_values=q['bounds'],anchor_xy_normalized=points.tolist(),scale_values=q['printed'],
                original_refusal=prior.get('reason'))
    if displaced:
        result.pop('original_refusal')
        result['superseded_reading']=dict(value=prior['value'],anchor_values=prior.get('anchor_values'),
                                          reason='unverified_axis_outside_selected_dial')
    decision=dict(family='pointer',source=q['method'],initial_family=(prior.get('classification') or {}).get('family'))
    checked=inspection_result(describe(result,decision),reader.target_quantity)
    return checked if checked.get('value') is not None else prior
