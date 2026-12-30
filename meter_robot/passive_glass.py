"""Recover a segmented measurement on the glass of a handheld meter in a full photograph."""
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from .lcd_segment_row import bar_digit
from .lcd_geometry import read_glyph
from .measurement_rows import _punctuation


@dataclass
class GlassReading:
    text: str
    quad: np.ndarray
    cells: np.ndarray
    votes: int
    size: tuple


def ordered_quad(points):
    pts = np.asarray(points, np.float32)
    sides = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
    if sides[1] + sides[3] > sides[0] + sides[2]:
        pts = np.roll(pts, -1, axis=0)
    if pts[:2,1].mean() > pts[2:,1].mean():
        pts = np.roll(pts, 2, axis=0)
    if pts[0,0] > pts[1,0]:
        pts = pts[[1,0,3,2]]
    return pts


def glass_candidates(gray):
    height, width = gray.shape
    if min(height, width) < 16:
        return []
    scale = min(1., 720/max(height,width))
    small = cv2.resize(gray, (max(1,round(width*scale)),max(1,round(height*scale))), interpolation=cv2.INTER_AREA)
    smooth = cv2.GaussianBlur(small, (3,3), .8)
    area = small.size
    kernel = np.ones((3,3), np.uint8)
    outlines = cv2.morphologyEx(cv2.Canny(smooth,24,78), cv2.MORPH_CLOSE, kernel)
    proposals = []
    for level in (None, 50, 73, 93, 112, 135, 163, 198, 223):
        mask = outlines if level is None else np.uint8(smooth <= level)
        for contour in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            ink_area = cv2.contourArea(contour)
            if not max(145,.0014*area) < ink_area < .99*area:
                continue
            center, dims, angle = cv2.minAreaRect(contour)
            short,long = sorted(dims)
            if short < 10 or not 1.20*short < long < 5.5*short:
                continue
            fill = ink_area/(short*long)
            if fill < .75:
                continue
            pts = cv2.approxPolyDP(contour, .029*cv2.arcLength(contour,True), True)
            if len(pts)==4 and cv2.isContourConvex(pts):
                quad = ordered_quad(pts[:,0])
            else:
                quad = ordered_quad(cv2.boxPoints((center,dims,angle)))
            proposals.append((fill, short, long, quad))
    # Favor sound rectangular outlines. Keep the glass and its surround when
    # they cover materially different areas, even if their centers coincide.
    candidates = []
    for fill, short, long, quad in sorted(proposals, key=lambda p:-(p[0]*min(1,p[1]/26))):
        if any(np.max(np.linalg.norm(quad-other,axis=1)) < .14*short for other in candidates):
            continue
        candidates.append(quad)
        if len(candidates) >= 34:
            break
    windows = [quad/scale for quad in candidates]
    if 1.05 <= width/height <= 5.5:
        windows.append(np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]]))
    return windows


def warp_glass(gray, quad, height=96):
    top,right,bottom,left = np.linalg.norm(quad-np.roll(quad,-1,axis=0),axis=1)
    width = int(np.clip(round(height*(top+bottom)/max(1,right+left)), 32, 640))
    target = np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    transform = cv2.getPerspectiveTransform(quad.astype(np.float32), target)
    return cv2.warpPerspective(gray, transform, (width,height), borderMode=cv2.BORDER_REPLICATE)


def measured_digit(signal, mask, peak):
    physical = bar_digit(signal, peak)
    template,score,margin = read_glyph(mask)
    if template == physical and score >= .65:
        return physical
    if score >= .77 and margin >= .016 and (physical is None or margin >= .075):
        return template
    return physical if score >= .64 and (template == physical or margin < .035) else None


def projected_row(signal, mask, top, base, peak):
    height=base-top
    y0=max(0,round(top-.055*height))
    y1=min(mask.shape[0],round(base+.055*height))
    cols=mask[max(0,round(top)):min(mask.shape[0],round(base))].sum(0)
    edges=np.flatnonzero(np.diff(np.r_[0,cols>.055*height,0].astype(np.int8)))
    cells=[]
    for left,right in edges.reshape(-1,2):
        if not .05*height <= right-left <= .91*height:
            continue
        clipped=mask[y0:y1,left:right]
        _,labels,stats,_=cv2.connectedComponentsWithStats(clipped)
        valid=(stats[:,3]>.17*height) | ((stats[:,2]>.17*height)&(stats[:,3]>.034*height))
        valid &= stats[:,4]>=4
        valid[0]=False
        ink=valid[labels].astype(np.uint8)
        dx,dy,cw,ch=cv2.boundingRect(ink)
        x,y=left+dx,y0+dy
        if not .83*height<ch<1.13*height or min(cw,ch)<3:
            continue
        glyph=ink[dy:dy+ch,dx:dx+cw]
        char=measured_digit(signal[y:y+ch,x:x+cw],glyph,peak)
        cells.append((x,y,cw,ch,char,1.))
    return cells


def row_words(candidates, parts, shape, skew):
    h,w=shape
    results = []
    for cell in candidates:
        x,y,cw,ch,_,_ = cell
        row = sorted((c for c in candidates if abs(c[1]-y)<.21*ch and
                      abs(c[1]+c[3]-y-ch)<.21*ch and .76*ch<c[3]<1.30*ch),key=lambda c:c[0])
        if not 3<=len(row)<=9 or any(c[4] is None for c in row) or all(c[4]=='1' for c in row):
            continue
        rights=np.array([c[0]+c[2] for c in row])
        pitch=np.diff(rights)
        median_height=np.median([c[3] for c in row])
        if (min(pitch)<.29*median_height or max(pitch)>1.19*median_height
                or min(pitch)<.70*max(pitch) or rights[-1]-row[0][0]<.34*w):
            continue
        word = _punctuation(parts,row)
        if word is None:
            continue
        cells = np.array([c[:4] for c in row],dtype=float)
        cells[:,0] -= skew*(cells[:,1]+.5*cells[:,3]-.5*h)
        if not any(s==word for s,_ in results):
            results.append((word,cells))
    return results


def cell_readings(strength, peak, threshold, skew):
    h,w = strength.shape
    affine = np.float32([[1,skew,-.5*skew*h],[0,1,0]])
    signal = cv2.warpAffine(strength,affine,(w,h)) if skew else strength
    mask = np.uint8(signal > threshold)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    parts = stats[1:]
    # Punctuation is inspected on the original ink. Joining the digit bars first
    # would otherwise attach a real point to the next slanted glyph.
    used = (stats[:,4] >= 5) & ((stats[:,3] > .105*h) | ((stats[:,2] > .12*h) & (stats[:,3] > .026*h)))
    used &= (stats[:,2] < .9*w) & (stats[:,3] < .98*h)
    used[0] = False
    strokes = used[labels].astype(np.uint8)
    joined = cv2.dilate(strokes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,5)))
    _, groups, group_stats, _ = cv2.connectedComponentsWithStats(joined)
    candidates = []
    for i,(x,y,width,height,area) in enumerate(group_stats[1:],1):
        if not .32*h < height < 1.04*h or width > .99*height or width < .055*height:
            continue
        region = (groups[y:y+height,x:x+width] == i) & (strokes[y:y+height,x:x+width] != 0)
        dx,dy,cw,ch = cv2.boundingRect(region.astype(np.uint8))
        x += dx
        y += dy
        if cw < .055*ch or cw > .85*ch or y==0 or y+ch>=h:
            continue
        char = measured_digit(signal[y:y+ch,x:x+cw], mask[y:y+ch,x:x+cw], peak)
        candidates.append((x,y,cw,ch,char,1.))
    results=row_words(candidates,parts,mask.shape,skew)
    bands=[(y,y+ch) for x,y,cw,ch,char,_ in candidates if ch>.45*h]
    bands.extend([(h*.07,h*.81),(h*.14,h*.94),(h*.20,h*.79),(h*.15,h*.71)])
    seen=[]
    for top,base in bands:
        if any(abs(t-top)+abs(b-base)<.08*h for t,b in seen):
            continue
        seen.append((top,base))
        projected=projected_row(signal,mask,top,base,peak)
        for word,cells in row_words(projected,parts,mask.shape,skew):
            if not any(s==word for s,_ in results):
                results.append((word,cells))
    return results


def inspect_glass(tile):
    h,w=tile.shape
    core=tile[5:-5,5:-5]
    if not core.size or np.median(core)<38:
        return []
    backing=cv2.morphologyEx(tile,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25)))
    middle=tile[h//7:-h//7,max(1,w//10):-max(1,w//10)]
    backing=np.minimum(backing,int(np.percentile(middle,79)))
    signal=cv2.subtract(backing,tile)
    peak=float(np.percentile(signal[10:-10,max(1,w//12):-max(1,w//12)],92))
    if peak<13:
        return []
    hits=defaultdict(list)
    for fraction in (.37,.49,.61,.73):
        for skew in (0.,.12,-.10):
            for word,cells in cell_readings(signal,peak,max(6,peak*fraction),skew):
                hits[word].append((fraction,cells))
    answers=[]
    for word,views in hits.items():
        votes=len({f for f,_ in views})
        if votes>=2:
            cells=np.median([c for _,c in views],axis=0)
            answers.append((word,cells,votes))
    return answers


def observations(image, display_box=None, outlines=None):
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
    found=[]
    quads=list(outlines) if outlines is not None else glass_candidates(gray)
    if display_box is not None:
        h,w=gray.shape
        l,t,r,b=np.clip(np.asarray(display_box),0,1)*[w,h,w,h]
        if r-l>=32 and b-t>=15 and 1.15 < (r-l)/(b-t) < 6:
            quads.append(np.float32([[l,t],[r,t],[r,b],[l,b]]))
    for quad in quads:
        tile = warp_glass(gray,quad)
        for word,cells,votes in inspect_glass(tile):
            found.append(GlassReading(word,quad,cells,votes,(tile.shape[1],tile.shape[0])))
    return found


def sequence_views(gray, item, net, device):
    """An independently trained sequence model reads several paddings of the optical row."""
    import torch
    from .row_ctc import decode, prep
    tile=warp_glass(gray,item.quad)
    h,w=tile.shape
    left,top=item.cells[:,:2].min(axis=0)
    right,base=(item.cells[:,:2]+item.cells[:,2:]).max(axis=0)
    cap=base-top
    crops=[]
    for dx,dy in ((.04,.035),(.10,.08),(.21,.10),(.35,.18)):
        signed_pad=.65 if item.text.startswith('-') and dx>=.21 else dx
        x=max(0,int(left-signed_pad*cap)); y=max(0,int(top-dy*cap))
        r=min(w,int(np.ceil(right+dx*cap))); b=min(h,int(np.ceil(base+dy*cap)))
        crops.append(prep(tile[y:b,x:r]))
    with torch.inference_mode():
        logits=net(torch.from_numpy(np.stack(crops))[:,None].to(device))
        return decode(logits)


def corroborated_word(observed):
    """Count supporting thresholds and distinct glass outlines; keep decimal disagreements visible."""
    groups=defaultdict(list)
    for item,strings in observed:
        exact=strings.count(item.text)
        digits=item.text.lstrip('-').replace('.','')
        bare=strings.count(digits) if digits!=item.text else 0
        if item.text.startswith('-') and '.' in item.text:
            bare += strings.count(item.text[1:])
        if exact and '.' in item.text:
            bare += strings.count(item.text+'.')
        if exact or bare:
            groups[item.text].append((item,exact,bare))
    ranked=[]
    for word,rows in groups.items():
        exact=sum(e for _,e,_ in rows)
        compatible=sum(e+b for _,e,b in rows)
        max_exact=max(e for _,e,_ in rows)
        if not (max_exact>=2 or (exact and compatible>=2 and (len(rows)>=2 or compatible>=3)) or
                ('.' in word and len(rows)>=2 and compatible>=2 and sum(r.votes for r,_,_ in rows)>=4)):
            continue
        best=max(rows,key=lambda e:(e[1],e[0].votes,e[2]))[0]
        score=(2*min(5,exact)+min(3,len(rows))+.45*min(6,compatible)+.35*best.votes)
        ranked.append((score,best))
    ranked.sort(key=lambda v:-v[0])
    if not ranked or (len(ranked)>1 and ranked[0][0]-ranked[1][0]<2):
        return None
    # Two spatially separate, independently corroborated displays are a multi-channel scene.
    winner=ranked[0][1]
    for item,strings in observed:
        if strings.count(item.text)>=2:
            x0,y0=winner.quad.min(0);x1,y1=winner.quad.max(0)
            center=item.quad.mean(0)
            if not (x0<=center[0]<=x1 and y0<=center[1]<=y1):
                return None
    return winner


def aligned_unit(reader, image, item):
    """Read a legend inside the glass, separately from labels printed around the selector."""
    from .digital_quantity import box_ocr, crop_units
    from .measurement_rows import Register
    from .measurement_units import assign_units, unit_labels
    from .unit_print import check_prefix, printed_labels
    readings=defaultdict(list)
    for height in (192,224,256):
        tile=warp_glass(image,item.quad,height)
        h,w=tile.shape[:2]
        scale=np.array([w/item.size[0],h/item.size[1]])
        cells=item.cells*np.tile(scale,2)
        cells[:,2:]+=cells[:,:2]
        box=np.r_[cells[:,:2].min(0),cells[:,2:].max(0)]
        row=Register(item.text,box,box[3]-box[1],1.,item.votes,'dark')
        printed,risks=printed_labels(tile,row)
        words=box_ocr(reader.matrix_ocr,tile)
        ocr=unit_labels(words)+crop_units(reader.matrix_ocr,tile,row)
        def outside_digits(bounds):
            area=np.prod(bounds[2:]-bounds[:2])
            overlap=np.maximum(0,np.minimum(cells[:,2:],bounds[2:])-np.maximum(cells[:,:2],bounds[:2]))
            return area>0 and np.max(np.prod(overlap,axis=1)) < .12*area
        labels=[(u,c,b) for u,c,b in printed+ocr if outside_digits(b)]
        entry=assign_units([row],labels)[0]
        if entry is None:
            continue
        unit,bounds=check_prefix(tile,row,*entry)
        if not unit or not outside_digits(bounds):
            continue
        if unit in ('A','V') and any(np.max(abs(bounds-q))<.22*row.height for q in risks):
            continue
        # Independent OCR or a separate optical prefix and OCR suffix must support the label.
        matched=any(unit==u and np.max(abs(bounds-b))<.30*row.height for u,c,b in ocr)
        if not matched and len(unit)>1:
            # Some annunciators leave a full letter-width between prefix and suffix.
            # Both printed characters must be seen inside the independently measured group.
            def inside(b):
                center=(b[:2]+b[2:])/2
                return np.all(center>=bounds[:2]-.07*row.height) and np.all(center<=bounds[2:]+.07*row.height)
            for u,c,b in ocr:
                if u==unit or not unit.endswith(u) or not inside(b):
                    continue
                prefix=unit[:-len(u)].replace('μ','µ')
                if any(txt.strip().replace('μ','µ')==prefix and conf>=.65 and inside(bb) and
                       (bb[0]+bb[2])/2<b[0] for txt,conf,bb in words):
                    matched=True
                    break
        if not matched:
            continue
        readings[unit].append(bounds/np.tile(scale,2))
    supported=[u for u,b in readings.items() if len(b)>=2]
    if len(supported)!=1:
        return None
    unit=supported[0]
    return unit,np.median(readings[unit],axis=0)


def row_location(item, image_shape):
    width,height=item.size
    target=np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    inverse=cv2.getPerspectiveTransform(target,item.quad)
    x,y=item.cells[:,:2].min(0)
    r,b=(item.cells[:,:2]+item.cells[:,2:]).max(0)
    if item.text.startswith(('.', '-')):
        x=max(0,x-(b-y)*(.85 if item.text.startswith('-') else .32))
    contour=np.float32([[x,y],[r,y],[r,b],[x,b]])
    mapped=cv2.perspectiveTransform(contour[None],inverse)[0]
    h,w=image_shape[:2]
    bounds=np.r_[mapped.min(0),mapped.max(0)]/[w,h,w,h]
    return np.clip(bounds,0,1).tolist()


def glass_pixel(item,point):
    w,h=item.size
    corners=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    return cv2.perspectiveTransform(np.float32([[point]]),cv2.getPerspectiveTransform(corners,item.quad))[0,0]


def inside_detected_window(row_box, previous):
    """A fallback must read the detected display, not digits printed on its range switch."""
    if previous.get('read_path')!='display_search' or previous.get('displays_found')!=1 or previous.get('bbox') is None:
        return True
    glass=np.asarray(previous['bbox'],dtype=float)
    row=np.asarray(row_box,dtype=float)
    size=glass[2:]-glass[:2]
    if np.any(size<=0):
        return True
    margin=.10*size
    overlap=np.maximum(0,np.minimum(glass[2:]+margin,row[2:])-np.maximum(glass[:2]-margin,row[:2]))
    area=np.prod(row[2:]-row[:2])
    return area>0 and np.prod(overlap)>=.5*area


def review(reader, image, previous, cross_family=False, observations_and_gray=None):
    path=previous.get('read_path')
    if (previous.get('unit') or previous.get('display_state') or previous.get('status')=='multi_display' or
            any(ch.get('unit') for ch in (previous.get('channels') or ())) or
            path in ('industrial_led','led_panel','led_panel_visible_window','matrix_screen_ocr','tft_glyph_row') or
            previous.get('reason') in ('displayed_setting_or_stored_value','no_live_measurement_row') or
            (path=='led_row_color_ctc' and (min(image.shape[:2])<240 or len(previous.get('text') or '')>2))):
        return previous
    outlines=[]
    if observations_and_gray is None:
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        box=previous.get('bbox') if previous.get('displays_found')==1 else None
        outlines=glass_candidates(gray)
        observed=observations(gray,box,outlines)
    else:
        observed,gray=observations_and_gray
    if not observed and cross_family:
        return previous
    verified=[(r,sequence_views(gray,r,reader.rectified.net,reader.device)) for r in observed]
    item=corroborated_word(verified)
    compensated=False
    point=None
    if not cross_family and previous.get('bbox') is not None and (item is None or item.text==previous.get('text')):
        from .lcd_illumination import checked_row
        enhanced,point=checked_row(reader,gray,previous,outlines)
        if enhanced is not None:
            item=enhanced
            compensated=True
    unit=None
    if cross_family:
        # A selector can look like a needle. Cross-family corrections need both
        # a witnessed engineering unit and the same characters from the sequence model.
        candidates=defaultdict(list)
        for candidate,strings in verified:
            if candidate.text in strings:
                candidates[candidate.text].append((candidate,strings))
        confirmed=[]
        for peers in candidates.values():
            candidate=corroborated_word(peers)
            if candidate is not None:
                legend=aligned_unit(reader,image,candidate)
                if legend:
                    confirmed.append((candidate,legend))
        if len(confirmed)!=1:
            return previous
        item,unit=confirmed[0]
    if item is None:
        return previous
    word=item.text
    old=previous.get('text') or ''
    digits=word.lstrip('-').replace('.','')
    old_digits=old.lstrip('-').replace('.','')
    if old_digits and len(digits)<len(old_digits) and digits in old_digits:
        return previous
    if (old.startswith('-') and not word.startswith('-')) or (old_digits==digits and '.' in old and '.' not in word):
        return previous
    if '8' in digits and set(digits)<=set('18') and not unit:
        return previous
    bounds=row_location(item,image.shape)
    if not inside_detected_window(bounds,previous):
        return previous
    from .digital_quantity import box_ocr, clock_row, historical_row, screen_state
    from .measurement_rows import Register
    h,w=image.shape[:2]
    xy=np.array(bounds)*[w,h,w,h]
    row=Register(word,xy,xy[3]-xy[1],1.,item.votes,'dark')
    if clock_row(image,row):
        return previous
    result=dict(kind='digital',status='candidate',text=word,value=float(word),unit=None,quantity=None,
                bbox=bounds,polygon=(item.quad/[w,h]).tolist(),digit_string=digits,
                read_path='passive_glass_row',digit_evidence='segment_geometry_and_rectified_ctc',
                decimal_method='rectified_native_ink',alarm=None,acceptance_passed=False)
    if compensated:
        result.update(digit_evidence='illumination_corrected_segments_and_ctc',preprocessing='scanline_background')
        if point is not None:
            pixel=glass_pixel(item,point)
            result.update(decimal_method='native_baseline_contact',decimal_point=(pixel/[w,h]).clip(0,1).tolist())
    if unit is None:
        unit=aligned_unit(reader,image,item)
    if old==word and unit is None:
        return previous
    if unit:
        from .measurement_units import UNIT_QUANTITY
        label,local_box=unit
        width,height=item.size
        corners=np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
        x,y,r,b=local_box
        ink=np.float32([[[x,y],[r,y],[r,b],[x,b]]])
        points=cv2.perspectiveTransform(ink,cv2.getPerspectiveTransform(corners,item.quad))[0]
        unit_box=np.r_[points.min(0),points.max(0)]/[w,h,w,h]
        result.update(unit=label,quantity=UNIT_QUANTITY[label],unit_bbox=np.clip(unit_box,0,1).tolist(),
                      unit_evidence='rectified_glass_legend')
    scene=box_ocr(reader.matrix_ocr,image)
    if historical_row(xy,scene) or screen_state(scene,image.shape,result):
        return previous
    return result


def review_family(engine, image, previous):
    if previous.get('kind') not in ('pointer','unknown') or previous.get('unit') or previous.get('channels'):
        return previous
    if previous.get('value') is not None and previous.get('read_path') not in ('local_angular_bracket','electrical_scale_sequence'):
        return previous
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    observed=observations(gray)
    if not observed:
        return previous
    result=review(engine.digital,image,previous,cross_family=True,observations_and_gray=(observed,gray))
    if result is not previous and engine.target_quantity:
        from .measurement_units import quantity_matches
        if not quantity_matches(result.get('quantity'),engine.target_quantity):
            return previous
    return result
