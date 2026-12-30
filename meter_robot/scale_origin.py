"""Verify the start of the photographed graduation track before extending a scale."""
import cv2
import numpy as np
from scipy.signal import find_peaks


def eligible_origin(prior):
    if prior.get('kind') != 'pointer' or prior.get('value') is None or prior.get('multiplier',1) not in (None,1):
        return False
    if prior.get('read_path') not in ('numbered_tick_grid', 'trained_face_numbered_grid', 'electrical_scale_sequence'):
        return False
    values = prior.get('scale_values') or prior.get('anchor_values') or []
    return bool(len(values) >= 2 and min(values) >= 0 and max(values)>0
                and prior.get('pivot_xy_normalized') is not None and prior.get('tip_xy_normalized') is not None)


def classify_origin(marks, ticks, visible_start):
    """Marks (value, angle) increase in value. Tick angles share their unwrapped axis.

    visible_start requires observable paper on the low side of the first physical
    stroke. A cropped or missing OCR zero cannot establish an omitted scale.
    """
    unknown = {'status': 'unresolved'}
    marks = np.asarray(marks, dtype=float)
    if marks.ndim != 2 or marks.shape[1] != 2 or len(marks) < 2 or not np.isfinite(marks).all():
        return unknown
    values, angles = marks.T
    if min(np.diff(values)) <= 0:
        return unknown
    sign = np.sign(angles[-1]-angles[0]); locations = sign*angles
    ticks = np.unique(sign*np.asarray(ticks, dtype=float))
    if not sign or len(ticks) < 4 or not np.isfinite(ticks).all() or min(np.diff(locations)) <= 0:
        return unknown
    pitch = np.median(np.diff(ticks[:min(8, len(ticks))]))
    near = np.argmin(abs(ticks - locations[0]))
    if abs(ticks[near]-locations[0]) > .50*pitch:
        return unknown
    if values[0] == 0:
        return dict(status='printed_zero', first_value=0., first_angle=float(sign*ticks[near]))
    if not visible_start or values[0] < 0 or near != 0:
        return unknown
    return dict(status='nonzero_start', first_value=float(values[0]), first_angle=float(sign*ticks[0]))


def _sample(gray, xy):
    return cv2.remap(gray, xy[...,0].astype('f'), xy[...,1].astype('f'),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def _covered_zero(image, base, tip, numeral):
    """Read an isolated zero bisected by the shaft at the low end of a sector.

    Keep the ink caps above and below the shaft, and reconnect only the two
    vertical walls confirmed by the visible hollow cap and the opposite cap.
    """
    if numeral is None:return None
    delta = tip-base; radius = np.linalg.norm(delta)
    if radius < 75:return None
    unit = delta/radius
    # This recognizer reads upright lettering on nearly horizontal lower stops.
    if unit[0] > -.86:return None
    normal = np.array([unit[1], -unit[0]])
    y,x = np.indices((145,240))
    xy = base + (1.18-x[...,None]/420)*radius*unit + (y[...,None]-71)/420*radius*normal
    gray = _sample(image,xy)
    # Estimate the darkness of the shaft away from the numeral. Refuse a
    # poorly separated shaft, frame edge, or pointer outside this search band.
    baseline = np.median(gray[:,155:199],axis=1)
    paper = np.median(np.r_[baseline[31:45],baseline[98:112]])
    low = np.min(baseline[62:80]); ink = baseline < paper-.70*(paper-low)
    if paper-low<35:return None
    runs = np.split(np.flatnonzero(ink),np.flatnonzero(np.diff(np.flatnonzero(ink))>1)+1)
    bands = [v for v in runs if len(v) and v[0]<=74 and v[-1]>=68 and 3<=len(v)<=32]
    if len(bands)!=1:return None
    top,bottom = bands[0][[0,-1]]+[-2,4]
    # A horizontal shadow on the lower flank can be darker than the surrounding
    # page but the glyph is darker still. Preserve vertical ink relative to its row.
    ref = cv2.dilate(gray,np.ones((1,35),np.uint8)).astype(float)
    strength = ref-gray
    binary = strength > np.maximum(19., .21*(ref-low))
    lower = binary[bottom+1:bottom+32,88:195].astype('B')
    upper = binary[max(0,top-31):top,88:195].astype('B')
    caps=[]
    for band in (lower,upper[::-1]):
        # Keep caps abutting the line, with dark sidewalls around a light counter.
        cleaned=cv2.morphologyEx(band,cv2.MORPH_OPEN,np.ones((3,2),'B'))
        _,_,stats,_ = cv2.connectedComponentsWithStats(cleaned)
        caps.append([(x+88,w,h) for x,y,w,h,area in stats[1:] if y<=2 and 8<=w<=34 and 3<=h<=27
                     and area>=.22*w*h and h<=1.5*w])
    pairs=[]
    for x1,w1,h1 in caps[0]:
        for x2,w2,h2 in caps[1]:
            left=max(x1,x2);right=min(x1+w1,x2+w2);width=right-left
            if width<.57*max(w1,w2) or abs(x1+w1/2-x2-w2/2)>.26*max(w1,w2):continue
            if max(h1,h2)<.44*width:continue
            lower_cap=lower[:h1,max(0,x1-88):x1-88+w1]
            upper_cap=upper[::-1][:h2,max(0,x2-88):x2-88+w2]
            def has_counter(cap):
                hh,ww=cap.shape
                sides = np.any(cap[:,:max(2,ww//3)],axis=1)&np.any(cap[:,-max(2,ww//3):],axis=1)
                open_mid = cap[:,ww//2]==0
                return sum(sides&open_mid)>=max(2,.20*hh) and cap[-max(3,hh//3):,ww//2].any()
            if not (has_counter(lower_cap) or has_counter(upper_cap)):continue
            xmid=(x1+w1/2+x2+w2/2)/2
            if max(w1,w2)>.84*(bottom-top+1+h1+h2):continue
            # The first-number annulus must contain one digit, with real ruled
            # strokes on the high side, and blank paper below this end tick.
            band_x=int(xmid-.145*420);slice_=gray[:,max(0,band_x-9):band_x+9]
            if slice_.shape[1]<12:continue
            profile=-np.median(slice_,axis=1);peaks,_=find_peaks(profile,prominence=max(12.,.12*(paper-low)),distance=4)
            if np.count_nonzero((peaks<top-2)&(peaks>4))<2 or np.any((peaks>bottom+10)&(peaks<126)):continue
            if any(lo+w < xmid-.52*width and lo+w>xmid-2*width or lo>xmid+.52*width and lo<xmid+2*width
                   for group in caps for lo,w,h in group):continue
            # Restore the two ink walls across the measured occluder only.
            xlo=min(x1,x2); xhi=max(x1+w1,x2+w2)
            ylo=top-h2; yhi=bottom+h1+1
            clean=np.full((yhi-ylo+6,xhi-xlo+6),255,'B');mask=binary[ylo:yhi,xlo:xhi].copy()
            wall=max(2,round(.21*width));mask[top-ylo:bottom-ylo+1]=False
            for yy in range(top,bottom+1):
                t=(yy-top)/max(1,bottom-top); lo=round(x2*(1-t)+x1*t)-xlo;hi=round((x2+w2)*(1-t)+(x1+w1)*t)-xlo
                mask[yy-ylo,lo:lo+wall]=True;mask[yy-ylo,hi-wall:hi]=True
            clean[3:-3,3:-3]=np.where(mask,0,255)
            rec=numeral.read([clean])[0]
            if rec and rec[0]=='0' and rec[1]>=.88:
                pairs.append(dict(status='printed_zero', first_value=0., method='terminal_numeral_behind_shaft',
                                  numeral_xy=xy[round((top+bottom)/2),round(xmid)].tolist(),confidence=float(rec[1])))
    return pairs[0] if len(pairs)==1 else None


def _read_end_label(strip, col, expected, numeral):
    """Check an actual endpoint number, removing only disconnected bezel ink.

    A predicted digit string based on counting marks cannot itself establish an
    endpoint. Both the image-derived stroke count and the text must agree.
    """
    chips=[];levels=[];nchar=len(str(expected))
    for top,bot in ((23,91),(121,201)):
        left=col-31
        if left<0 or col+32>strip.shape[1]:continue
        tile=strip[top:bot,left:col+32]
        lo,hi=np.percentile(tile,(4,82))
        if hi-lo<44:continue
        for level,threshold in enumerate(np.linspace(lo+.10*(hi-lo),lo+.57*(hi-lo),11)):
            _,label,stats,_=cv2.connectedComponentsWithStats((tile<threshold).astype('B'))
            glyphs=[(x,y,w,h,i) for i,(x,y,w,h,area) in enumerate(stats) if i and 1<x and x+w<tile.shape[1]-1
                    and y>0 and y+h<tile.shape[0]-1 and 10<=h<=43 and .09*h<=w<1.16*h and .14*w*h<area]
            for x,y,w,h,i in glyphs:
                group=sorted((a for a in glyphs if abs(a[1]+a[3]-y-h)<.22*max(h,a[3]) and .49*h<a[3]<1.95*h),key=lambda a:a[0])
                if len(group)!=nchar or any(b[0]-a[0]-a[2]>.50*max(a[3],b[3]) for a,b in zip(group,group[1:])):continue
                x0,y0=min(a[0] for a in group),min(a[1] for a in group)
                x1,y1=max(a[0]+a[2] for a in group),max(a[1]+a[3] for a in group)
                if abs((x0+x1)/2-31)>8:continue
                ink=np.isin(label[y0:y1,x0:x1],[a[4] for a in group]);chip=np.pad(np.where(ink,0,255).astype('B'),3,constant_values=255)
                chips.append(chip);levels.append((top,level));break
    if not chips:return False
    good={level for level,result in zip(levels,numeral.read(chips)) if result and result[0]==str(expected) and result[1]>.77}
    return any(len({i for row,i in good if row==top})>=2 for top,_ in good)


def _nonzero_terminal(gray, center, tip, known, numeral):
    """Measure a bounded run of minor strokes ending at an explicit positive numeral."""
    if numeral is None or not known:return None
    from .scale_numeral import label_chips
    radius=np.linalg.norm(tip-center)
    if radius<50:return None
    px=320.; angle=np.arange(-2.8,2.8,1/px); rad=np.arange(1.32,.62,-1/px)
    dirs=np.column_stack((np.sin(angle),-np.cos(angle)))
    xy=center+rad[:,None,None]*radius*dirs[None,:,:]
    strip=_sample(gray,xy)
    # A run of dark radial strokes must end, and the dial must be visible
    # beyond it. An OCR crop boundary does not count as a scale endpoint.
    band=(rad>.96)&(rad<1.035)
    line=strip[band].astype('f');flanks=np.minimum(np.roll(line,3,axis=1),np.roll(line,-3,axis=1))
    score=np.quantile(flanks-line,.65,axis=0)
    peaks,_=find_peaks(score,prominence=12,distance=3,height=12)
    def on_label(p):
        r=rad[min(len(rad)-1,int(p[1]*len(rad)))];return .64<r<.93 or 1.05<r<1.30
    tokens=label_chips(strip,on_label,numeral)
    labels=[]
    for word,confidence,poly in tokens:
        if confidence<.93:continue
        value=float(word);x=np.mean(poly,axis=0)[0]*len(angle)
        if value<0:continue
        labels.append((value,x,confidence))
    # At a cropped-looking bezel or an oblique sector edge a numeral can touch
    # the rim. Recover it only if count and independently segmented text agree.
    ends=np.flatnonzero(np.diff(peaks)>32)
    candidates=np.unique(np.r_[peaks[:1],peaks[-1:],peaks[ends],peaks[ends+1]]).astype(int)
    for first in candidates:
        if any(abs(p-first)<8 for _,p,_ in labels):continue
        for direction in (1,-1):
            run=peaks[direction*(peaks-first)>=0][::direction]
            if len(run)<10:continue
            ds=abs(np.diff(run));stop=np.flatnonzero(ds>max(18,1.65*np.median(ds[:6])))
            if len(stop):run=run[:stop[0]+1]
            if len(run)<10:continue
            pitch=np.median(abs(np.diff(run)))
            if np.max(abs(abs(np.diff(run))/pitch-1))>.45:continue
            seq=[]
            for v,p,_ in labels:
                idx=np.argmin(abs(run-p))
                if idx>2 and abs(run[idx]-p)<.47*pitch and v>0:seq.append((int(idx),v))
            seq=sorted(set(seq))
            shared={v for _,v in seq}&set(known)
            if len(seq)<3 or not shared:continue
            ii,vv=np.array(seq).T;step,offset=np.polyfit(ii,vv,1);expected=round(offset)
            if step<=0 or expected<=0 or expected>min(known) or max(abs(vv-(ii*step+expected)))>.09*step:continue
            if len(shared)<2:
                for v in known:
                    idx=round((v-expected)/step)
                    if v in shared or v!=int(v) or not 2<idx<len(run) or abs(expected+idx*step-v)>.09*step:continue
                    if _read_end_label(strip,run[idx],int(v),numeral):
                        labels.append((float(v),float(run[idx]),1.));shared.add(v);break
            if len(shared)>=2 and _read_end_label(strip,first,expected,numeral):labels.append((float(expected),float(first),1.))
    answers=[]
    # A positive endpoint must have independent two-sided context: several
    # consecutive fine strokes on the measured side and blank paper before it.
    for v,p,confidence in labels:
        if v<=0 or v>min(known):continue
        near=peaks[abs(peaks-p)<9]
        for first in near:
            for side in (1,-1):
                distances=side*(peaks-first);positive=np.sort(distances[distances>0]);negative=-distances[distances<0]
                if len(positive)<6:continue
                gaps=np.diff(np.r_[0,positive[:6]]);pitch=np.median(gaps)
                if not 4<=pitch<=23 or np.max(abs(gaps/pitch-1))>.47:continue
                width=round(max(28,3.5*pitch));outside=int(first-side*width)
                if not 0<=outside<len(angle) or np.any(negative<width):continue
                a,b=sorted((first,outside));segment=slice(a+2,b-1);coords=xy[band][:,segment]
                if min(coords[...,0].min(),coords[...,1].min())<2 or coords[...,0].max()>=gray.shape[1]-2 or coords[...,1].max()>=gray.shape[0]-2:continue
                # A continuous curved baseline may extend into the ungraduated
                # sector. It does not supply radial graduation strokes.
                if np.quantile(strip[band][:,segment],.35)<.70*np.median(line[:,first+side*2]):continue
                # Trace the rise in printed values along this same arc. Require
                # at least two values independently seen in the previous scale fit.
                seq=sorted((side*(x-first),val) for val,x,cf in labels if val in known and side*(x-first)>12)
                matched=[]
                for d,val in seq:
                    if val>v and (not matched or val>matched[-1][1]):matched.append((d,val))
                if len(matched)<2 or matched[0][0]>max(160,17*pitch):continue
                if any(val<v and -max(120,5*width)<side*(x-first)<15 for val,x,_ in labels):continue
                arc=[(v,0.)]+[(val,d/px) for d,val in matched]
                info=classify_origin(arc,np.r_[0,positive[:6]]/px,True)
                if info['status']!='nonzero_start':continue
                theta=np.arctan2((tip-center)[0],-(tip-center)[1]);start=angle[first]
                phase=np.angle(np.exp(1j*(theta-start)))*side
                local={}
                # Read from two observed neighbouring numbers. Fine subdivisions
                # are used only within a continuous, fairly regular sequence.
                track=np.r_[0,positive]; marked=[(0.,v)]+[(side*(x-first),val) for val,x,_ in labels if side*(x-first)>4 and val>v]
                arranged=[]
                for d,val in sorted(marked):
                    k=int(np.argmin(abs(track-d)))
                    if abs(track[k]-d)<.50*pitch and (not arranged or (val>arranged[-1][1] and k>arranged[-1][0])):
                        arranged.append((k,val))
                s=phase*px
                for (ka,va),(kb,vb) in zip(arranged,arranged[1:]):
                    ticks=track[ka:kb+1];gaps=np.diff(ticks)
                    if not ticks[0]<=s<=ticks[-1] or len(gaps)<2 or max(abs(gaps/np.median(gaps)-1))>.42:continue
                    idx=float(np.interp(s,ticks,np.arange(len(ticks))));inc=(vb-va)/(kb-ka)
                    j=min(int(idx),kb-ka-1)
                    local=dict(local_value=float(va+idx*inc),local_bounds=[float(va+j*inc),float(va+(j+1)*inc)])
                    break
                answers.append(dict(status='nonzero_start',first_value=v,first_angle=float(start),
                                    first_xy=(center+dirs[first]*radius).tolist(),direction=side,
                                    next_values=[val for _,val in matched],minor_pitch_rad=float(pitch/px),
                                    before_start=bool(-.65<phase<-.55*pitch/px),method='number_at_physical_tick_run_start',**local))
    if answers and len({(a['first_value'],a['direction']) for a in answers})==1:return answers[0]
    return None


def review_origin(image, prior, numeral=None):
    if not eligible_origin(prior):return prior
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
    size=np.array(gray.shape[::-1]);base,tip=np.array([prior['pivot_xy_normalized'],prior['tip_xy_normalized']])*size
    center=np.array(prior.get('angular_center_xy_normalized',prior['pivot_xy_normalized']))*size
    known=prior.get('scale_values') or prior['anchor_values']; value=prior['value']
    matches=prior.get('printed_matches') or []
    exact=[v for v,_,ok,_ in matches if ok]
    evidence=None
    if value<min(known) and len(set(exact))>=3:
        evidence=_covered_zero(gray,base,tip,numeral)
    if evidence is None:
        evidence=_nonzero_terminal(gray,center,tip,[v for v in known if v>0],numeral)
    if evidence is None:
        if min(known)==0 or prior.get('scale_origin') or prior.get('graduation_band'):
            return prior
        return dict(prior,scale_origin={'status':'unresolved','lowest_observed_value':min(known)})
    for key in ('first_xy','numeral_xy'):
        if key in evidence:evidence[key+'_normalized']=(evidence.pop(key)/size).tolist()
    result=dict(prior,scale_origin=evidence)
    if evidence['status']=='printed_zero':
        result.update(value=0.,printed_value=0.,read_path='verified_low_scale_origin',scale_basis='observed_terminal_zero',
                      source_read_path=prior.get('read_path'),anchor_values=[0.]+prior['anchor_values'],
                      observed_scale_interval=[0.,max(known)])
    elif evidence['before_start']:
        result.update(value=None,status='unreadable',reason='below_first_graduation',value_bounds=[None,evidence['first_value']],
                      read_path='verified_low_scale_origin',source_read_path=prior.get('read_path'))
        result.pop('printed_value',None)
    elif (min(known)==0 or value<evidence['first_value']) and not prior.get('graduation_band'):
        # A confirmed positive start contradicts a zero assumed by an earlier
        # reconstruction. Use only the measured local pair on the printed arc.
        result.update(read_path='verified_low_scale_origin',source_read_path=prior.get('read_path'))
        if 'local_value' in evidence:
            result.update(value=evidence['local_value'],printed_value=evidence['local_value'],status='candidate',
                          scale_basis='adjacent_printed_ticks',anchor_values=evidence['local_bounds'],local_anchor_values=evidence['local_bounds'],
                          observed_scale_interval=[evidence['first_value'],max(evidence['next_values'])])
        else:
            result.update(value=None,status='unreadable',reason='no_bracket_on_nonzero_scale')
            result.pop('printed_value',None)
    else:return result
    for key in ('measurements','local_scale_review','angular_fraction','local_scale_interpolation','text'):
        result.pop(key,None)
    return result
