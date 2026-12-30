"""Verify missing punctuation on the original numeric row at its own glyph scale."""
import re
from collections import defaultdict

import cv2
import numpy as np


def _body(ink, left, right, top, height):
    """Isolate the continuous digit band from smaller legends above and below it."""
    profile = ink[:, left:right].mean(axis=1) >= .13
    edges = np.flatnonzero(np.diff(np.r_[False, profile, False].astype(int))).reshape(-1, 2)
    bands = []
    for start, end in edges:
        if bands and start - bands[-1][1] <= .065 * height:
            bands[-1][1] = end
        else:
            bands.append([start, end])
    return next(((a,b) for a,b in bands if a <= top+.49*height <= b
                 and .53*height <= b-a <= 1.18*height), None)


def _digit_gaps(gray, low, high, band, left, right, count):
    """Measure inter-digit spaces when narrow 1s or uneven contrast distort the average pitch."""
    if band is None:
        return []
    a,b=band
    height=b-a
    region=gray[a:b-round(.15*height),left:right]
    layouts=[]
    for fraction in (.46,.50,.54,.58,.62):
        ink=region < low+fraction*(high-low)
        occupied=ink.sum(0)>=max(2,.04*height)
        spans=np.flatnonzero(np.diff(np.r_[False,occupied,False].astype(int))).reshape(-1,2)
        spans=[(left+x,left+y) for x,y in spans if y-x>=max(3,.065*height)]
        if (len(spans)==count and all(y-x<.95*height for x,y in spans)
                and spans[0][0]-left<.35*height and right-spans[-1][1]<.35*height):
            layouts.append([(end-.055*height,start+.045*height) for (_,end),(start,_) in zip(spans,spans[1:])])
    return layouts


def visible_marks(image, bounds, text, polarity='dark'):
    """Read an isolated baseline dot or leading bar repeated across ink thresholds."""
    if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)', text):
        return {}
    digits = text.lstrip('+-').replace('.', '')
    if not 2 <= len(digits) <= 10:
        return {}
    h, w = image.shape[:2]
    left, top, right, bottom = np.clip(np.rint(bounds), [0,0,0,0], [w,h,w,h]).astype(int)
    size = bottom-top
    pitch = (right-left)/len(digits)
    if size < 11 or not .24*size <= pitch <= 1.12*size:
        return {}
    x = max(0, int(left-2.15*size))
    y = max(0, int(top-.23*size))
    tile = image[y:min(h,round(bottom+.15*size)), x:min(w,round(right+.15*size))]
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY) if tile.ndim == 3 else tile
    scale = min(1., 110/size)
    if scale < 1.:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if polarity == 'light':
        gray = 255-gray
    left, top = round((left-x)*scale), round((top-y)*scale)
    right, size, pitch = round((right-x)*scale), size*scale, pitch*scale
    inner = gray[top:round(top+size),left:right]
    if not inner.size:
        return {}
    low, high = np.percentile(inner, [12, 78])
    if high-low < 18:
        return {}
    masks = [np.uint8(gray < low+fraction*(high-low)) for fraction in (.28,.41,.54,.67)]
    bands = [_body(mask,left,right,top,size) for mask in masks]
    visible_bands = [band for band in bands if band is not None]
    consensus = None
    if len(visible_bands)>=2 and np.max(np.ptp(visible_bands,axis=0))<.07*size:
        consensus = tuple(np.rint(np.median(visible_bands,axis=0)).astype(int))
    layouts=None
    votes = defaultdict(list)
    for j, (ink, own_band) in enumerate(zip(masks,bands)):
        band = own_band or consensus
        if not band:
            continue
        a,b = band
        height = b-a
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
        candidates = defaultdict(list)
        for xx, yy, bw, bh, area in stats[1:]:
            cx, cy = xx+bw*.5, yy+bh*.5
            fill = area/(bw*bh)
            pos = (cx-left)/pitch
            slot = round(pos)
            # Some LCDs use a short triangular mark that is wider than a round dot.
            dot_shape = .38 <= bw/bh <= 1.65 or (bw/bh <= 2.25 and bh < .09*height and bw < .14*height and bw>bh)
            if (b-.19*height <= cy <= b+.025*height and max(2.,.035*height) <= bw <= .19*height
                    and max(2.,.042*height) <= bh <= .22*height and dot_shape and fill >= .63):
                in_gap=0 <= slot < len(digits) and abs(pos-slot) < .28
                if left<cx<right and '.' not in text and (not in_gap or abs(pos-slot)>.12):
                    if layouts is None:
                        layouts=_digit_gaps(gray,low,high,consensus,left,right,len(digits))
                    observed=[n for layout in layouts for n,(edge,next_edge) in enumerate(layout,1) if edge<=cx<=next_edge]
                    if len(observed)>=2 and len(set(observed))==1:
                        slot,in_gap=observed[0],True
                if in_gap:
                    candidates[('dot',slot)].append((cx,cy))
            if (left-1.85*height <= cx < left-.04*height and abs(cy-(a+b)/2) < .14*height
                    and .17*height <= bw <= .67*height and .035*height <= bh <= .21*height
                    and 2.05 <= bw/bh <= 8 and fill >= .72):
                # A bar separated from this register by another digit belongs to a wider row.
                between = ink[round(a+.18*height):round(b-.18*height),xx+bw:left]
                if between.size and np.max(between.mean(axis=0), initial=0.) > .52:
                    continue
                candidates[('minus',0)].append((cx,cy))
        for key, points in candidates.items():
            if len(points)==1:
                votes[key].append((j,*points[0]))
    stable = {}
    for (name, slot), observations in votes.items():
        coords = np.asarray(observations)
        if len(coords) >= 2 and min(coords[:,0]) <= 1 and np.ptp(coords[:,1:],axis=0).max() < .075*size:
            stable.setdefault(name,[]).append(slot)
    result = {name: slots[0] for name,slots in stable.items() if len(slots)==1}
    if 'dot' in result:
        slot = result['dot']
        other_slots = any(key=='dot' and other!=slot and observations for (key,other),observations in votes.items())
        if len(votes[('dot',slot)])>=3 and not other_slots:
            result['verified_dot'] = slot
    return result


def _signed_zero(image, bounds, text, polarity):
    """Check for a clipped leading zero and minus using a neighbouring zero on this same register."""
    if not text.startswith('0') or not 2 <= len(text.replace('.','')) <= 8:
        return None
    h,w=image.shape[:2]
    l,t,r,b=np.clip(np.rint(bounds),[0,0,0,0],[w,h,w,h]).astype(int)
    height=b-t
    pitch=(r-l)/len(text.replace('.',''))
    if height<16 or not .31*height<pitch<.93*height or l<.84*pitch:
        return None
    x=max(0,round(l-2.4*pitch))
    gray=cv2.cvtColor(image[t:b,x:r],cv2.COLOR_BGR2GRAY)
    if polarity=='light':
        gray=255-gray
    width=round(.94*pitch)
    ref=gray[:,l-x:l-x+width]
    lo,hi=np.percentile(ref,[15,78])
    if hi-lo<21:
        return None
    start=max(0,round(l-x-1.20*pitch))
    end=round(l-x-.80*pitch)+width
    scores=cv2.matchTemplate(gray[:,start:end],ref,cv2.TM_CCOEFF_NORMED)[0]
    index=int(np.argmax(scores))
    if scores[index]<.80:
        return None
    lead=start+index
    if lead<3:
        return None
    other=gray[:,lead:lead+width]
    support=0
    for frac in (.27,.42,.56):
        cut=lo+frac*(hi-lo)
        original,extra=ref<cut,other<cut
        if np.count_nonzero(original & extra)/max(1,np.count_nonzero(original | extra))<.65:
            continue
        # Include the small overlap with the slanted upper-left zero segment.
        mask=np.uint8(gray[:,:min(gray.shape[1],lead+round(.13*width))]<cut)
        _,_,stats,_=cv2.connectedComponentsWithStats(mask)
        sign=any(.12*height<=bw<=.68*height and .038*height<=bh<=.17*height
                 and 1.5<=bw/bh<=7. and area>=.74*bw*bh and abs(y+bh*.5-.50*height)<.12*height
                 and -.14*width<lead-(j+bw)<.70*pitch for j,y,bw,bh,area in stats[1:])
        support+=int(sign)
    return x+lead if support>=2 else None


def restore_marks(image, row, channel):
    text = channel['text']
    if text.startswith(('-', '+')) and '.' in text and not text[1:].startswith('.'):
        return channel
    marks = visible_marks(image, row.box, text, row.polarity)
    digits = text.lstrip('+-')
    changed = []
    if marks.get('dot',0)>0 and '.' not in digits:
        pos = marks['dot']
        digits = digits[:pos] + '.' + digits[pos:]
        changed.append('decimal')
    elif digits.startswith('.') and marks.get('verified_dot',0)>0:
        # A real leading decimal is valid. Move it only when one internal gap
        # has strong evidence and the original leading slot has none.
        plain = digits[1:]
        pos = marks['verified_dot']
        digits = plain[:pos]+'.'+plain[pos:]
        changed.append('decimal_position')
    sign = text[:1] if text.startswith(('-', '+')) else ''
    if 'minus' in marks and not sign:
        sign = '-'
        changed.append('minus')
    bounds=None
    if not sign:
        start=_signed_zero(image,row.box,text,row.polarity)
        if start is not None:
            digits='0'+digits
            sign='-'
            bounds=list(channel['bbox'])
            bounds[0]=start/image.shape[1]
            changed.extend(['leading_zero','minus'])
    if not changed:
        return channel
    word = sign+digits
    result=dict(channel, text=word, value=float(word), digit_string=digits.replace('.',''), punctuation_evidence=changed)
    if bounds is not None:
        result['bbox']=bounds
    return result
