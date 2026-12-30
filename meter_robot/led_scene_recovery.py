"""Find unassigned luminous register rows on inclined faces and behind red filters."""
from collections import Counter
import cv2
import numpy as np

from .fast_match import over_deadline
from .led_rows import MARGINS, row_input, tensor_images, decode_runs
from .row_ctc import prep
from .measurement_units import inspection_result


def regions(image):
    factor = min(1., 1600/max(image.shape[:2]))
    a = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA) if factor < 1 else image
    blue, green, red = cv2.split(a)
    excess = cv2.subtract(red, cv2.max(blue, green))
    step = max(2, round(max(a.shape)/300))
    kernel = np.ones((step*2+1, step*2+1), np.uint8)
    groups = []
    for level in (50, 90, 130, 25):
        mask = np.uint8((excess > level) & (red > 100))
        if mask.sum() < 60:
            continue
        connected = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:16]:
            (x,y),(w,h),angle = cv2.minAreaRect(c)
            if w < h:
                angle += 90
                w,h = h,w
            angle = (angle+90)%180-90
            if h < 14 or not 1.28 < w/h < 6 or abs(angle) > 50:
                continue
            if cv2.contourArea(c) < .54*w*h:
                continue
            groups.append((x/factor,y/factor,w/factor,h/factor,angle))
    return groups


def deskew(image, rect):
    x,y,w,h,angle=rect
    shape=(round(w*112/h),112)
    mat=cv2.getRotationMatrix2D((x,y),angle,102/h)
    mat[:,2]+=np.array(shape)*.5-[x,y]
    return cv2.warpAffine(image,mat,shape,flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE),cv2.invertAffineTransform(mat)

def emission(tile):
    # Saturated cores are often white or yellow. The green channel still has
    # dynamic range when a red diffuser makes the entire red channel clip.
    blue, green, red = cv2.split(tile.astype(np.float32))
    rim = (green-blue>30) & (red>200) & (green>95)
    white = (red>227) & (green>205) & (cv2.dilate(np.uint8(rim),np.ones((11,11),np.uint8))>0)
    return np.where(white | (red-blue>40), np.minimum(green,red), 0)


def mask_parts(signal, peak, fraction):
    active=np.uint8(signal>fraction*peak)
    _, ids, stats, _ = cv2.connectedComponentsWithStats(active)
    usable = [j for j,(x,y,w,h,n) in enumerate(stats[1:],1) if h>3 and n>=15 and w<9*h]
    if not usable or len(usable)>48:
        return None
    mask=np.uint8(np.isin(ids,usable))
    l,t,w,h=cv2.boundingRect(mask)
    if h<24 or not 1.1<w/h<6.5 or min(t,l,mask.shape[0]-h-t,mask.shape[1]-w-l)<1:
        return None
    points=[]
    for j in usable:
        x,y,c,d,n=stats[j]
        if (.045*h<d<.19*h and .55<c/d<1.6 and n>.43*c*d and y+d/2>t+.80*h):
            points.append((x+c*.5,y+d*.5))
            mask[ids==j]=0
    if len(points)>1:
        return None
    return mask,points,(l,t,w,h)


def decode_segments(mask, points, bounds, shear):
    """Read a complete sequence of physically separated, co-height segment cells."""
    from .led_rows import SEGMENT_PATTERNS
    l,t,w,h=bounds
    transform=np.float32([[1,shear,24-shear*(t+h/2)],[0,1,0]])
    plane=cv2.warpAffine(mask,transform,(mask.shape[1]+48,mask.shape[0]),flags=cv2.INTER_NEAREST)
    edges=np.where(np.diff(np.r_[False,plane.sum(axis=0)>.055*h,False]))[0]
    spans=[]
    for x,u in edges.reshape(-1,2):
        if spans and x-spans[-1][1]<.064*h:
            spans[-1][1]=u
        else:
            spans.append([x,u])
    if not 3<=len(spans)<=8:
        return None
    text=''
    anchors=[]
    for x,u in spans:
        glyph=plane[:,x:u]
        _,top,_,height=cv2.boundingRect(glyph)
        if not .65*h<=height<=h or not .06*h<=u-x<=.86*h:
            return None
        if u-x<.32*h:
            if np.mean(glyph[top:top+height])<.35:return None
            digit='1'
        else:
            roi=cv2.resize(glyph[top:top+height].astype('f'),(48,72))
            levels=[]
            for cx,cy in ((24,5),(7,18),(41,18),(24,36),(7,54),(41,54),(24,67)):
                area=roi[cy-5:cy+5,cx-7:cx+7]
                levels.append(area.mean())
            code=''.join('1' if n>.26 else '0'for n in levels)
            if code not in SEGMENT_PATTERNS or code==SEGMENT_PATTERNS[1]:
                return None
            if min(v for v,c in zip(levels,code)if c=='1')<.34 or any(v>.20 for v,c in zip(levels,code)if c=='0'):
                return None
            digit=str(SEGMENT_PATTERNS.index(code))
        anchors.append(u)
        text+=digit
    pitch=np.diff(anchors)
    if min(pitch)<.45*h or max(pitch)>1.25*h or min(pitch)<.70*max(pitch):
        return None
    if points:
        x,y=points[0]
        pos=x+shear*(y-t-h/2)+24
        gaps=[j+1 for j in range(len(spans)-1) if spans[j][1]-.02*h<=pos<spans[j+1][0]]
        if len(gaps)!=1:
            return None
        idx=gaps[0]
        text=text[:idx]+'.'+text[idx:]
    return text

def _local_candidate(tile):
    signal=emission(tile)
    peak=float(np.percentile(signal,99))
    if peak<140:
        return None
    candidates=[]
    for fraction in (.68,.73,.77,.80,.84,.88,.91):
        parts=mask_parts(signal,peak,fraction)
        if parts is None:
            continue
        counts=Counter(decode_segments(*parts,shear) for shear in (-.16,-.08,0.,.08,.16))
        counts.pop(None,None)
        if len(counts)>1:
            return None
        if counts and max(counts.values())>=2:
            candidates.append((next(iter(counts)),parts[2],fraction))
    if len(candidates)<2 or len({c[0] for c in candidates})!=1:
        return None
    boxes=np.array([c[1] for c in candidates])
    if np.max(np.ptp(boxes,axis=0))>.19*np.median(boxes[:,3]):
        return None
    word=candidates[0][0]
    bounds=np.median(boxes,axis=0)
    if '.' not in word:
        # A dim point may disappear long before the much brighter segments.
        # Do not publish an integer while such an isolated light is visible.
        l,t,w,h=bounds
        hits=[]
        for k in (.42,.5,.6):
            for x,y,c,d,n in cv2.connectedComponentsWithStats(np.uint8(signal>k*peak))[2][1:]:
                if (.045*h<d<.19*h and .55<c/d<1.6 and n>.43*c*d and
                        t+.80*h<y+d/2<t+1.13*h and l<x+c/2<l+w):
                    if any(a!=k and abs(x+c/2-u)+abs(y+d/2-v)<.09*h for a,u,v in hits):
                        return None
                    hits.append((k,x+c/2,y+d/2))
    return word,bounds,signal


def _confirm(industrial, observations, text):
    """The independent CTC networks must transcribe the full optical string."""
    import torch
    crops=[]
    for tile,bounds,signal in observations:
        x,y,w,h=bounds
        for mx,my in MARGINS:
            ext=np.array([w*mx,h*my])
            l,t=np.maximum((x,y)-ext,0).astype(int)
            r,b=np.minimum((x+w,y+h)+ext,tile.shape[1::-1]).astype(int)
            region=signal[t:b,l:r]
            binary=np.uint8(region>.76*np.percentile(region,99))*255
            crops.extend((tile[t:b,l:r], cv2.cvtColor(binary,cv2.COLOR_GRAY2BGR)))
    lit=industrial.lit_rows
    with torch.inference_mode():
        colour=decode_runs(lit.recognizer(tensor_images([row_input(c)for c in crops],lit.device)))
        gray=decode_runs(industrial.led(torch.from_numpy(np.stack([prep(c)for c in crops]))[:,None].to(lit.device)))
    votes=[score for word,score in colour+gray if score>=.50 and word==text]
    return len(votes)>=2 and max(votes)>=.60


def eligible(prior):
    return (prior.get('status')=='unreadable' and prior.get('value') is None
            and prior.get('kind') in ('pointer','digital','unknown')
            and not any(prior.get(k) for k in ('display_state','channels','unit','requested_quantity',
                'requested_quantities','adjacent_display_clipped','scale_selection_uncertain',
                'state','active_range','active_terminal','alarm','target_face','value_bounds'))
            and (prior.get('displays_found') or 0)<=1
            and prior.get('reason') not in ('requested_quantity_not_visible','multiple_dials','multiple_displays',
                'displayed_setting_or_stored_value','no_live_measurement_row','multiple_matching_measurements'))


def review(reader,image,prior):
    if (not eligible(prior) or reader.target_quantity is not None or reader._over_budget()
            or image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<40):
        return prior
    found=[]
    for rect in regions(image):
        if reader._over_budget():
            return prior
        tile,inv=deskew(image,rect)
        entry=_local_candidate(tile)
        if entry is None:
            continue
        word,bounds,signal=entry
        l,t,w,h=bounds
        quad=np.float32([[l,t],[l+w,t],[l+w,t+h],[l,t+h]])
        pts=cv2.transform(quad[None],inv)[0]
        if found:
            distance=np.linalg.norm(found[0][0].mean(0)-pts.mean(0))
            if found[0][1]!=word or distance>.22*rect[3]:
                return prior
        found.append((pts,word,(tile,bounds,signal),rect[4]))
    if len(found)<2 or reader._over_budget():
        return prior
    text=found[0][1]
    if not _confirm(reader.digital,[f[2] for f in found],text) or reader._over_budget():
        return prior
    quad=np.median(np.array([item[0] for item in found]),axis=0)/image.shape[1::-1]
    if np.any(quad<0) or np.any(quad>1):
        return prior
    bbox=np.r_[quad.min(0),quad.max(0)].tolist()
    result=dict(status='candidate',kind='digital',instrument_type='digital_meter',unit=None,
                text=text,value=float(text),digit_string=text.replace('.',''),bbox=bbox,displays_found=1,
                read_path='emissive_segment_consensus',emission_corners=quad.tolist(),
                contrast_views=len(found),classification=dict(family='digital',source='emissive_segment_consensus'),
                decimal_method='visible_component_and_ctc',confidence_calibrated=False,
                estimate_only=True,acceptance_passed=False,alarm=None)
    unit=isolated_unit(image,quad)
    if unit:
        result.update(unit=unit[0],unit_bbox=unit[1],unit_source='isolated_emissive_bezel_glyph')
    return inspection_result(result)

def isolated_unit(image,quad):
    """Look for stand-alone electric legends in the adjacent rectified bezel."""
    from .unit_print import letter
    p=np.float32(quad)*np.float32(image.shape[1::-1])
    w,h=np.linalg.norm(p[1]-p[0]),np.linalg.norm(p[2]-p[1])
    if h<15 or not 1.1<w/h<6.5:
        return None
    end=96+round(96*w/h)
    rect=np.float32([[96,96],[end,96],[end,192],[96,192]])
    mat=cv2.getPerspectiveTransform(p,rect)
    ctx=cv2.warpPerspective(image,mat,(end+168,305),flags=cv2.INTER_CUBIC)
    gray=cv2.cvtColor(ctx,6)
    votes=[]
    for polarity in [gray,255-gray]:
        signal=cv2.morphologyEx(polarity,cv2.MORPH_TOPHAT,np.ones((23,23),np.uint8))
        for threshold in range(18,97,6):
            _,ids,stats,_=cv2.connectedComponentsWithStats(np.uint8(signal>threshold))
            for idx,(x,y,w,h,area) in enumerate(stats[1:],1):
                if not (end-10<x<end+86 and 80<y<194 or end-110<x<end and 200<y<264):
                    continue
                if not 11<=h<=47 or not .45<w/h<1.32 or not .12*w*h<area<.79*w*h:
                    continue
                # A neighboring small character could change V to mV or A to kA.
                if any(j!=idx and x-.85*h<a+cw<x+.23*w and y<t+ch*.5<y+h
                       and .28*h<ch<1.4*h and cw>.10*h for j,(a,t,cw,ch,_) in enumerate(stats[1:],1)):
                    continue
                glyph=ids[y:y+h,x:x+w]==idx
                # Remove residual shear by aligning the top and bottom centroids.
                yy,xx=np.where(glyph)
                top,bottom=xx[yy<h*.29],xx[yy>h*.71]
                if not len(top) or not len(bottom):continue
                slope=np.clip((top.mean()-bottom.mean())/(.72*h),-.34,.34)
                warp=cv2.warpAffine(np.float32(glyph),np.float32([[1,slope,.5*h],[0,1,0]]),(w+h,h))
                l,t,c,d=cv2.boundingRect(np.uint8(warp>.4))
                if min(c,d)==0:continue
                ch,score,margin=letter(warp[t:t+d,l:l+c])
                if ch in ('A','V') and score>.75 and margin>.045:
                    votes.append((ch,score,np.array([x+w/2,y+h/2]),np.array([x,y,x+w,y+h])))
    if len(votes)<3 or len({v[0] for v in votes})!=1 or max(v[1] for v in votes)<.8:
        return None
    if max(np.ptp([v[2] for v in votes],axis=0))>5:
        return None
    x,y,r,b=np.median([v[3] for v in votes],axis=0)
    points=cv2.perspectiveTransform(np.float32([[[x,y],[r,y],[r,b],[x,b]]]),np.linalg.inv(mat))[0]/image.shape[1::-1]
    if np.min(points)<0 or np.max(points)>1:return None
    return votes[0][0],np.r_[points.min(0),points.max(0)].tolist()
