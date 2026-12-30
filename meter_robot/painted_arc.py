"""Measure a fine pointer crossing a multicoloured printed scale on paper."""
import cv2
import numpy as np


def paint_masks(photo):
    # A grey needle can be much fainter than brown oxidation. Separate the
    # inks before contrast enhancement, so oxidation cannot set the black level.
    blue, green, red = cv2.split(cv2.GaussianBlur(photo, (3, 3), 0).astype(np.float32))
    rg, gb = red - green, green - blue
    green_ink = (rg < -4) & (gb > 1) & (green > 28)
    red_ink = (rg > 4) & (gb < .62 * rg + 1) & (red > 36)
    return green_ink, red_ink


def stripes(mask):
    binary = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5)))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    parts = []
    for i, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if width < 30 or height < 4 or area < 130 or height > max(2 * width, 50):
            continue
        roi = (labels[y:y+height, x:x+width] == i) & mask[y:y+height, x:x+width]
        cols = []
        for col in range(0, width, 3):
            ys = np.flatnonzero(roi[:, col])
            if len(ys) >= 3:
                cols.append((col+x, y+np.median(ys), 1+np.ptp(ys)))
        if len(cols) < 9:
            continue
        cols = np.array(cols)
        if 3 < np.median(cols[:, 2]) < 42:
            parts.append(cols)
    return parts


def painted_arcs(photo, masks=None):
    green, red = map(stripes, paint_masks(photo) if masks is None else masks)
    options = []
    width = photo.shape[1]
    for left in green:
        for right in red:
            if right[:, 0].mean() < left[:, 0].mean():
                first, last = right, left
            else:
                first, last = left, right
            span = last[-1, 0] - first[0, 0]
            gap = last[0, 0] - first[-1, 0]
            if not max(75, .21*width) < span or not -.16*span < gap < .67*span:
                continue
            if min(np.ptp(left[:,0]), np.ptp(right[:,0])) < .12*span:
                continue
            both = np.concatenate((first, last))
            coeff = np.polyfit(both[:, 0], both[:, 1], 2)
            for _ in range(2):
                residual = abs(both[:,1] - np.polyval(coeff, both[:,0]))
                keep = residual < max(2.7, .38*np.median(both[:, 2]))
                if keep.sum() < 12:
                    break
                coeff = np.polyfit(both[keep, 0], both[keep, 1], 2)
            thickness = float(np.median(both[:,2]))
            error = [np.quantile(abs(p[:,1]-np.polyval(coeff,p[:,0])), .72) for p in (first,last)]
            mid = .5*(first[0,0]+last[-1,0])
            slope = np.polyval(np.polyder(coeff),mid)
            curvature = span*coeff[0]/(1+slope*slope)**1.5
            if not .045 < curvature < 1.4 or max(error) > max(2.6, .37*thickness):
                continue
            if not .009*span < thickness < .17*span:
                continue
            score = (len(both)*3 / span) * min(1., span/(.6*width)) / (1.+max(error)/thickness)
            options.append(dict(coef=coeff, lo=first[0,0], hi=last[-1,0],
                                thickness=thickness, score=score))
    return sorted(options,key=lambda z:-z['score'])


def arc_strip(photo, arc):
    co = arc['coef']
    span = arc['hi']-arc['lo']
    xs = np.linspace(arc['lo']-.25*span, arc['hi']+.25*span, 901)
    points = np.column_stack((xs,np.polyval(co,xs)))
    distances = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    s = np.arange(int(distances[-1])+1)
    x = np.interp(s,distances,xs)
    curve = np.column_stack((x,np.polyval(co,x)))
    slope = np.polyval(np.polyder(co),x)
    normal = np.column_stack((slope,-np.ones_like(slope)))/np.hypot(slope,1)[:,None]
    depth = int(np.clip(.24*span,55,115))
    offsets = np.arange(depth,-depth-1,-1)
    grid = (curve[None,:,:]+offsets[:,None,None]*normal[None,:,:]).astype(np.float32)
    strip = cv2.remap(photo,grid[:,:,0],grid[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return strip,curve,normal,depth


def neutral_contrast(photo):
    # A rust spot absorbs much more blue than red. The red-channel residual
    # retains neutral ink; robust local illumination removal also reduces haze.
    blue,green,red = cv2.split(photo.astype(np.float32))
    recovered = np.maximum((green+red)*.5, red)
    background = cv2.GaussianBlur(recovered,(0,0),8)
    residual = recovered-background
    scale = np.maximum(2.4, cv2.GaussianBlur(abs(residual),(0,0),14))
    return np.clip(174+29*residual/scale,0,255).astype(np.uint8)


def printed_numbers(strip,depth,arc,ocr):
    """Read separated glyph groups above the band, retaining visible decimal points."""
    from .electrical_legends import text_groups
    from .dial_labels import SCALE_NUMBER
    gray=cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY)
    thickness=arc['thickness']
    stop=round(depth-.38*thickness)
    span=arc['hi']-arc['lo']
    boxes=[]
    for x,y,r,b in text_groups(gray[:stop]):
        h=b-y
        if max(8,.024*span)<=h<=.17*span and .17*h<r-x<4*h and b>depth-.17*span and y<stop-4:
            boxes.append(tuple(map(int,(x,y,r,b))))
    merged=set(boxes)
    for i,(x,y,r,b) in enumerate(boxes):
        for xx,yy,rr,bb in boxes[i+1:]:
            h=min(b-y,bb-yy)
            if abs((y+b)-(yy+bb))>.58*h or abs(y-yy)>.42*h:
                continue
            gap=max(xx-r,x-rr)
            if 0<=gap<1.05*h:
                merged.add((min(x,xx),min(y,yy),max(r,rr),max(b,bb)))
    proposals=sorted(merged,key=lambda q:(q[0],q[1]))
    if not 3<=len(proposals)<=85:return []
    result=[]
    for source,v in [('gray',gray),('red_contrast',neutral_contrast(strip))]:
        rects=[]
        for x,y,r,b in proposals:
            pad=max(2,round(.13*(b-y)))
            rects.append([max(0,x-pad),min(v.shape[1],r+pad),max(0,y-pad),min(depth,b+pad)])
        hits=ocr.recognize(v,horizontal_list=rects,free_list=[],detail=1,paragraph=False,
                           allowlist='0123456789.,-',batch_size=4)
        for bb,s,confidence in hits:
            if len(s)>8 or not SCALE_NUMBER.fullmatch(s) or confidence<.41:continue
            p=np.asarray(bb)
            result.append(dict(text=s,v=float(s.replace(',','.')),confidence=float(confidence),
                               s=float(p[:,0].mean()),width=float(np.ptp(p[:,0])),
                               y=float(p[:,1].mean()),h=float(np.ptp(p[:,1])),view=source))
    return result


def scale_track(words,span):
    """Fit a regular printed sequence, keeping independent positions on one arc."""
    from itertools import combinations
    decimal=[w for w in words if ('.' in w['text'] or ',' in w['text']) and w['confidence']>=.55]
    candidates=[w for w in words if w['confidence']>=.55 and not any(
        z['width']>w['width']*1.18 and abs(z['s']-w['s'])+.27*w['width']<.58*z['width']
        for z in decimal)]
    tracks=[]
    for a,b in combinations(candidates,2):
        if abs(a['s']-b['s'])<.23*span or a['v']==b['v']:continue
        slope=(a['s']-b['s'])/(a['v']-b['v'])
        offset=a['s']-slope*a['v']
        selected={}
        for w in candidates:
            err=abs(w['s']-slope*w['v']-offset)
            if err>min(.035*span,.43*w['h']):continue
            merit=w['confidence']+.23*(w in decimal)-err/span*4
            if w['v'] not in selected or merit>selected[w['v']][0]:
                selected[w['v']]=merit,w
        if len(selected)<3:continue
        marks=sorted((row[1] for row in selected.values()),key=lambda w:w['s'])
        gaps=np.diff([w['s'] for w in marks])
        if min(gaps)<max(.042*span,.80*np.median([w['width'] for w in marks])):continue
        if marks[-1]['s']-marks[0]['s']<.52*span:continue
        dv=np.abs(np.diff([w['v'] for w in marks]));multiples=dv/min(dv)
        if max(multiples)>4 or max(abs(multiples-np.round(multiples)))>.025:continue
        score=(len(marks),sum(w in decimal for w in marks),sum(w['confidence'] for w in marks))
        tracks.append((score,marks))
    if not tracks:return []
    tracks.sort(key=lambda t:t[0],reverse=True)
    score,marks=tracks[0]
    for other,alt in tracks[1:]:
        if other[:2]!=score[:2]:break
        if other[2]<score[2]-.35:break
        x=np.array([w['s'] for w in marks]);y=np.array([w['v'] for w in marks])
        overlap=[w for w in alt if x[0]<=w['s']<=x[-1]]
        if any(abs(np.interp(w['s'],x,y)-w['v'])>.09*np.ptp(y) for w in overlap):return []
    return marks


def tick_profiles(strip, depth, thickness):
    g=cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY).astype(np.float32)
    center=g.shape[1]
    grid=np.arange(center)[None,:]
    t=np.linspace(-.87,.96,25)[:,None]*thickness
    rows=np.broadcast_to(depth+t,(len(t),center)).astype(np.float32)
    smooth=cv2.GaussianBlur(g,(0,0),4.5,.8)
    residual=smooth-g
    noise=cv2.GaussianBlur(abs(residual),(0,0),10,3)
    ink=np.clip(residual/np.maximum(1.1,noise),-2,5)
    curves=[];inner=[]
    tilts=np.arange(-.72,.73,.09)
    for slope in tilts:
        xx=(grid+t*slope).astype(np.float32)
        v=cv2.remap(ink,xx,rows,cv2.INTER_LINEAR)
        regions=np.array([a.mean(axis=0) for a in np.array_split(v,3,axis=0)])
        curves.append(.55*np.median(regions,axis=0)+.45*v.mean(axis=0))
        inner.append(regions[-1])
    return np.array(curves),np.array(inner),tilts


def tick_track(profiles, depth, marks):
    """Attach printed labels to measured radial strokes in the coloured band."""
    curves,_,tilts=profiles
    center=curves.shape[1]
    result=[]
    for w in marks:
        limit=min(.26*min(np.diff([m['s'] for m in marks])),1.2*w['h'])
        candidates=np.arange(max(0,round(w['s']-limit)),min(center,round(w['s']+limit)+1))
        if not len(candidates):continue
        delta=candidates[None,:]+tilts[:,None]*(w['y']-depth)-w['s']
        scores=curves[:,candidates]-.62*abs(delta)/max(6.,.48*w['h'])
        i,j=np.unravel_index(np.argmax(scores),scores.shape)
        if curves[i,candidates[j]]<.33 or abs(delta[i,j])>max(7.,.74*w['h']):continue
        result.append(dict(w,tick=int(candidates[j]),tick_strength=float(curves[i,candidates[j]])))
    return result


def fill_gaps(strip, depth, marks, ocr):
    """Reread a missing intermediate numeral in an isolated crop of the print."""
    if len(marks)<4:return marks
    values=np.array([m['v'] for m in marks]);step=min(abs(np.diff(values)))
    gray=cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY)
    result=list(marks)
    for a,b in zip(marks,marks[1:]):
        count=round(abs(b['v']-a['v'])/step)
        if not 2<=count<=4:continue
        for j in range(1,count):
            f=j/count
            s=(1-f)*a['s']+f*b['s']; y=(1-f)*a['y']+f*b['y']
            width=max(a['width'],b['width']);height=max(a['h'],b['h'])
            box=[max(0,round(s-.58*width)),min(gray.shape[1],round(s+.58*width)),
                 max(0,round(y-.60*height)),min(depth,round(y+.58*height))]
            hits=ocr.recognize(gray,horizontal_list=[box],free_list=[],allowlist='0123456789.,-',
                               detail=1,paragraph=False)
            from .dial_labels import SCALE_NUMBER
            for _,text,confidence in hits:
                if confidence<.70 or not SCALE_NUMBER.fullmatch(text):continue
                value=float(text.replace(',','.'))
                if abs(value-((1-f)*a['v']+f*b['v']))>step*1e-4:continue
                result.append(dict(v=value,s=s,y=y,width=width,h=height,text=text,
                                   confidence=float(confidence),view='isolated_glyph'))
    return sorted(result,key=lambda w:w['s'])


def end_unit(photo, curve, arc, ticks, ocr):
    from .dial_labels import printed_unit
    import re
    span=arc['hi']-arc['lo']
    w,h=round(.23*span),round(.16*span)
    confirmed=set()
    for m in (ticks[0],ticks[-1]):
        x,y=np.rint(curve[m['tick']]).astype(int)
        crop=photo[max(0,y-h//2):y+2*h,max(0,x-w):x+round(1.5*w)]
        if min(crop.shape[:2])<12:continue
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        hits=ocr.readtext(crop,detail=1,paragraph=False,mag_ratio=1.7,width_ths=.14,
                          text_threshold=.35,low_text=.18)
        for bb,word,confidence in hits:
            exact=printed_unit(word)
            if exact and confidence>=.87:
                confirmed.add(exact);continue
            # Keep all alphabetic prefixes until the unit itself is identified.
            # Two fresh, unrestricted reads of its glyphs must support removing
            # a leading artefact. This keeps mA distinct from A.
            clean=re.sub(r'[^A-Za-zµμΩ°]+','',word)
            if not clean or len(clean)>6:continue
            possible={printed_unit(clean[i:]) for i in (0,1) if len(clean[i:])>=2}
            possible.discard(None)
            if exact:possible &= {exact}
            if len(possible)!=1:continue
            unit=possible.pop()
            left,top=np.maximum(0,np.floor(np.min(bb,axis=0))).astype(int)
            right,bottom=np.minimum(gray.shape[::-1],np.ceil(np.max(bb,axis=0))).astype(int)
            if min(right-left,bottom-top)<6:continue
            boxes=[[round(left+z*(right-left)),right,max(0,top-1),min(len(gray),bottom+1)]
                   for z in (0,.08,.13,.19)]
            agreement=[]
            for v in (gray,neutral_contrast(crop)):
                observations=ocr.recognize(v,horizontal_list=boxes,free_list=[],detail=1,
                                           paragraph=False,batch_size=4)
                agreement.append(max((float(cf) for _,s,cf in observations if s.strip()==unit),default=0.))
            if min(agreement)>=.48 and max(agreement)>=.8:confirmed.add(unit)
    return confirmed.pop() if len(confirmed)==1 else None


def tapered_shaft(photo,curve,normal,arc,ticks):
    """Trace a neutral ridge at several optical widths across independent shaft sections."""
    span=arc['hi']-arc['lo']
    ss=np.arange(ticks[0]['tick'],ticks[-1]['tick']+1,max(1,round(span/300)))
    p,ns=curve[ss],-normal[ss]
    tangents=np.column_stack((-ns[:,1],ns[:,0]))
    t=np.linspace(.025,.34,45)*span
    widths=span*(.008+.024*t/t.max())
    blue,green,red=cv2.split(photo.astype(np.float32))
    channel=np.maximum(red,(green+red)*.5)
    blurs=[cv2.GaussianBlur(channel,(0,0),max(1.,min(4.5,k*span))) for k in (.003,.007,.011)]
    field=np.stack(blurs,axis=-1)
    def sample(x):
        return cv2.remap(field,x[:,:,0].astype(np.float32),x[:,:,1].astype(np.float32),
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    scores=[]; units=[]
    for angle in np.deg2rad(np.arange(-36,37,3)):
        u=ns*np.cos(angle)+tangents*np.sin(angle)
        side=np.column_stack((-u[:,1],u[:,0]))
        mid=p[:,None]+u[:,None]*t[None,:,None]
        flank=side[:,None]*widths[None,:,None]
        signal=np.minimum(sample(mid+flank),sample(mid-flank))-sample(mid)
        bands=np.stack([np.median(v,axis=1) for v in np.array_split(signal,5,axis=1)],axis=1)
        # Favour an extended ridge with consistent illumination on both sides.
        # Splitting the radial support tolerates a section hidden by the hub.
        bands.sort(axis=1)
        scores.append(.8*bands[:,1]+.4*bands[:,2])
        units.append(u)
    scores=np.array(scores)
    winners=[]
    for k,s in enumerate(np.moveaxis(scores,2,0)):
        hit=np.unravel_index(np.argmax(s),s.shape)
        if s[hit]>=1.05:winners.append((k,*hit))
    if len(winners)<2 or not any(k==1 for k,_,_ in winners):return None
    idx=np.array([ss[j] for _,_,j in winners])
    if np.ptp(idx)>.035*span or np.ptp([i for _,i,_ in winners])>5:return None
    middle=scores[:,:,1]
    _,i,j=next(w for w in winners if w[0]==1);strength=middle[i,j]
    distant=np.abs(ss-ss[j])>.065*span
    other=middle[:,distant].max(initial=0.)
    if strength<1.05 or strength<1.38*other:return None
    cross=int(np.median(idx))
    # The stop edge and the unit printed beside it can form a radial streak.
    # The local maxima must have measured support on both sides within the
    # calibrated domain. Leave terminal readings to the existing stop reader.
    if min(cross-ss[0],ss[-1]-cross)<max(4,.018*span):return None
    direction=np.mean([units[i][j] for _,i,j in winners],axis=0)
    direction/=np.linalg.norm(direction)
    # Measure the shaft width in the same photograph. A diffuse shaft cannot
    # justify the same number of decimal places as a sharp hairline.
    tip=curve[cross]
    side=np.array([-direction[1],direction[0]])
    offsets=np.arange(-max(7,round(.046*span)),max(7,round(.046*span))+1)
    positions=tip+(.25*span*direction)+offsets[:,None]*side
    profiles=[]
    for delta in np.linspace(-.055,.055,13)*span:
        xy=positions+delta*direction
        v=cv2.remap(blurs[0],xy[:,0,None].astype('f'),xy[:,1,None].astype('f'),cv2.INTER_LINEAR).ravel()
        profiles.append(v)
    profile=np.median(profiles,axis=0);mid=len(offsets)//2
    k=mid-2+int(np.argmin(profile[mid-2:mid+3]))
    base=min(np.median(profile[:4]),np.median(profile[-4:]))
    edge=(profile[k]+base)*.5
    a=b=k
    while a>0 and profile[a-1]<edge:a-=1
    while b<len(offsets)-1 and profile[b+1]<edge:b+=1
    width=max(1,b-a+1)
    return dict(s=cross,axis=[(tip+.30*span*direction).tolist(),tip.tolist()],
                scale_crossings=idx.tolist(),strength=float(strength),runner_up=float(other),
                width_px=width)


def minor_grid(profiles, left, right):
    """Count periodic *visible* subdivisions between two numbered ticks."""
    choices=[]
    for v in profiles:
        # With fewer than three interior strokes, isolated stains can imitate
        # an entire grid. The numbered pair still supplies the interpolation.
        for count in range(4, min(12,(right-left)//6)+1):
            step=(right-left)/count
            margin=max(1,int(.23*step))
            indices=[left];signals=[]
            for target in np.linspace(left,right,count+1)[1:-1]:
                k=round(target)
                j=k-margin+int(v[k-margin:k+margin+1].argmax())
                flank=max(2,round(.35*step))
                contrast=v[j]-max(np.min(v[j-flank:j]),np.min(v[j+1:j+flank+1]))
                if v[j]<.32 or contrast<.22:break
                indices.append(j);signals.append(float(contrast))
            if len(indices)!=count:continue
            indices.append(right)
            # A divisor of the true number of intervals leaves prominent,
            # unexplained strokes halfway between its putative graduations.
            extra=[]
            for a,b in zip(indices,indices[1:]):
                k=(a+b)//2;radius=max(1,(b-a)//5)
                crown=max(v[k-radius:k+radius+1])
                extra.append(max(0.,crown-min(v[a+1:b])))
            penalty=float(np.median(extra))
            strength=min(2.5,float(np.median(signals)))
            score=strength-.85*penalty
            if score>.18:
                choices.append((score,count,indices))
    if not choices:return None
    choices.sort(reverse=True)
    score,count,indices=choices[0]
    if any(c!=count and s>=.84*score for s,c,_ in choices[1:]):return None
    return indices


def eligible(prior):
    from .optical_dial import applicable
    return applicable(prior) and prior.get('unit') in (None,'mA','A','µA','V','mV','kV','kA')


def review_painted_arc(image, prior, ocr):
    from .optical_dial import face_view, publish
    if not eligible(prior) or ocr is None:
        return prior
    face=face_view(image,prior,max_side=768)
    if face is None:
        return prior
    photo,_,box=face
    candidates=painted_arcs(photo)
    if not candidates:
        return prior
    arc=candidates[0]
    if len(candidates)>1 and candidates[1]['score']>.90*arc['score']:
        return prior
    strip,curve,normal,depth=arc_strip(photo,arc)
    span=arc['hi']-arc['lo']
    marks=scale_track(printed_numbers(strip,depth,arc,ocr),span)
    if len(marks)<3:
        return prior
    marks=fill_gaps(strip,depth,marks,ocr)
    profiles=tick_profiles(strip,depth,arc['thickness'])
    ticks=tick_track(profiles,depth,marks)
    positions=np.array([m['tick'] for m in ticks])
    if len(ticks)<3 or np.any(np.diff(positions)<4):
        return prior
    shaft=tapered_shaft(photo,curve,normal,arc,ticks)
    if shaft is None:
        return prior
    points=np.vstack((curve[positions],shaft['axis']))
    if (points<0).any() or (points>=photo.shape[1::-1]).any():
        return prior
    s=shaft['s']
    i=int(np.clip(np.searchsorted(positions,s,side='right')-1,0,len(ticks)-2))
    a,b=ticks[i:i+2]
    left,right=a['tick'],b['tick']
    full,inside,_=profiles
    grid=minor_grid([full.max(0),np.quantile(full,.75,axis=0),inside.max(0)],left,right)
    landmarks=np.array(grid if grid else [left,right])
    values=np.linspace(a['v'],b['v'],len(landmarks))
    raw=float(np.interp(s,landmarks,values))
    value=raw
    resolution=None
    if grid:
        # Report to a marked division only when that is the unique graduation
        # covered by the observed width of a diffuse pointer.
        covered=np.flatnonzero(abs(landmarks-s)<=.5*shaft['width_px'])
        pitch=float(np.median(np.diff(landmarks)))
        if len(covered)==1 and shaft['width_px']>=.45*pitch:
            value=float(values[covered[0]])
            resolution=float(abs(values[1]-values[0]))
    span_value=abs(ticks[-1]['v']-ticks[0]['v'])
    if abs(value-prior['value'])<=.025*span_value:
        return prior
    unit=end_unit(photo,curve,arc,ticks,ocr)
    opt=dict(method='colour_band_and_verified_graduations',shaft='multiscale_tapered_ridge',
             bounds=[a['v'],b['v']],marks=[dict(v=m['v'],xy=curve[m['tick']]) for m in ticks],
             value=value,axis=shaft['axis'],span=span_value,verified_unit=unit)
    result=publish(image.shape,photo.shape,box,prior,opt,[])
    if result is prior:
        return prior
    j=int(np.clip(np.searchsorted(landmarks,s,side='right')-1,0,len(landmarks)-2))
    def coords(xy):
        return ((np.asarray(xy)/photo.shape[1::-1]*(box[2:]-box[:2])+box[:2])/image.shape[1::-1]).tolist()
    evidence=result['optical_dial_evidence']
    evidence.update(prior_anchor_text=prior.get('anchor_text'),prior_anchor_values=prior.get('anchor_values'),
                    printed_text=[m['text'] for m in ticks],numbered_bounds=[a['v'],b['v']],
                    neighbouring_ticks=values[j:j+2].tolist(),neighbouring_xy=coords(curve[landmarks[j:j+2]]),
                    divisions=len(landmarks)-1 if grid else None,continuous_value=raw,
                    resolution=resolution,shaft_width_px=shaft['width_px'],face_size=list(photo.shape[1::-1]),
                    scale_crossings=shaft['scale_crossings'],verified_unit=unit)
    result.update(read_path='painted_scale_and_shaft',pivot_kind='visible_needle_base',
                  anchor_values=values[j:j+2].tolist(),anchor_xy_normalized=evidence['neighbouring_xy'])
    for key in ('anchor_text','anchor_ocr_confidence','geometry_method','print_matches','supporting_prints',
                'numeral_agreement','instrument_type_score'):
        result.pop(key,None)
    return result
