"""Restore visible signs and trailing zeroes without changing a numeric reading."""
from decimal import Decimal, InvalidOperation
import cv2
import numpy as np

from .lcd_outline import ZERO


def _plus(g, x, y, h):
    # A plus is a compact cross with white strokes on a dark graphic display.
    l = max(0, x-round(h*.85))
    region = g[y+round(.12*h):y+h-round(.12*h), l:x]
    if region.size == 0 or np.median(region) > 95 or np.ptp(region) < 90:
        return
    mask = cv2.threshold(region, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    for u,v,w,b,_ in stats:
        if (not .32*h < min(w,b) <= max(w,b) < .72*h or abs(w-b) > .12*h
                or u < 1 or u+w >= x-l or abs(v+b/2-region.shape[0]/2) > .1*h):
            continue
        cross = mask[v:v+b,u:u+w]
        rows, cols = cross.mean(1), cross.mean(0)
        if (min(rows.max(),cols.max()) > .87 and .22 < cross.mean() < .55
                and min(rows[len(rows)//2], cols[len(cols)//2]) > .8
                and np.max(cross[np.ix_([1,b-2], [1,w-2])]) == 0):
            return l+int(u)


def _negative_zero(g, screen):
    l,t,r,b = screen
    roi = g[t:b, l:r]
    h,w = roi.shape
    if min(h,w) < 60 or not 1.35 < w/h < 3.4:
        return False
    x0 = round(.06*w)
    samples = roi[round(.36*h):round(.66*h),x0:round(.29*w)]
    bg = np.percentile(samples, 65)
    dark = np.percentile(samples, 5)
    if bg-dark < 12:
        return False
    votes = []
    for frac in (.32,.45,.58):
        binary = np.uint8(roi < dark+frac*(bg-dark))
        mask = cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones((3,3),'uint8'))
        stats = cv2.connectedComponentsWithStats(mask)[2][1:]
        for x,y,cw,ch,a in stats:
            if (x < x0 or x+cw > .28*w or not 1.95 < cw/ch < 5 or not .13*h < cw < .35*h
                    or abs(y+ch/2-h/2) > .065*h or not .035*h < ch < .11*h or a < .72*cw*ch):
                continue
            # Aligned, full-height electrodes must be visible to the right.
            if sum(1 for u,v,d,e,_ in stats if u > x+cw and e > .24*h and v < .75*h) >= 3:
                votes.append((frac, x+cw/2, y+ch/2))
    return len({q[0] for q in votes}) >= 2 and np.ptp(np.asarray(votes)[:,1:],axis=0).max() < .035*h


def _full_zeroes(g, height):
    matches = []
    ink = 255. - g.astype('f')
    for h in range(int(height*.91), int(height*1.15), 4):
        for w in range(int(height*.35), int(height*.59), 3):
            if w > g.shape[1] or h > g.shape[0]:
                continue
            likelihood = cv2.matchTemplate(ink, cv2.resize(ZERO,(w,h)), cv2.TM_CCOEFF_NORMED)
            yy,xx = np.where((likelihood>.73) &
                             (likelihood==cv2.dilate(likelihood,np.ones((15,15),np.uint8))))
            for x,y in zip(xx,yy):
                matches.append((float(likelihood[y,x]),int(x),int(y),w,h))
    chosen = []
    for _,x,y,w,h in sorted(matches,reverse=True):
        if not any(abs(x-X) < .25*height for X,*_ in chosen):
            chosen.append((x,y,w,h))
    return sorted(chosen)


def _suffix(g, box, text):
    # Verify complete zeroes beyond a truncated row. Both the first visible
    # zero and the suffix provide the pitch, and the decimal must be visible.
    l,t,r,b = box
    h = b-t
    if (h < 40 or h > 220 or g.size > 450000 or not text.startswith('0')
            or g.shape[1]-r < .32*h or not 2 <= len(text.replace('.','')) <= 6):
        return
    cells = _full_zeroes(g,h)
    if len(cells) < 2 or abs(cells[0][0]-l) > .13*h:
        return
    if any(abs(y-t) > .12*h or abs(y+hh-b) > .13*h for x,y,w,hh in cells):
        return
    tail = [(x,y,w,hh) for x,y,w,hh in cells if x > r-.04*h]
    if not tail:
        return
    digits = text.replace('.','')
    full = digits + '0'*len(tail)
    if len(full)>7 or full.count('0') != len(cells):
        return
    pitch = (cells[-1][0]-cells[0][0])/(len(full)-1)
    if not .41*h < pitch < .85*h or g.shape[1]-sum(cells[-1][::2]) > .72*pitch:
        return
    for pos,(x,y,w,hh) in zip([i for i,s in enumerate(full) if s=='0'],cells):
        if abs(x-(cells[0][0]+pos*pitch)) > .09*h:
            return
    index = text.index('.') if '.' in text else len(text)
    expected = cells[0][0]+pitch*index - (pitch-cells[0][2])/2
    x,y,w,hh = cells[0]
    # Glass illumination can vary across a wide row. Measure the background
    # directly above the potential point, not inside a distant numeral.
    u = round(expected)
    radius = max(1, round(.026*h))
    bg = np.median(g[y+hh//2:y+3*hh//4, u-radius:u+radius+1])
    ink = np.percentile(g[y:y+hh,x:x+w], 15)
    if bg-ink < 12:
        return
    centers = []
    for level in (.46,.58,.68):
        mask = np.uint8(g < ink+level*(bg-ink))
        stats = cv2.connectedComponentsWithStats(mask)[2][1:]
        for u,v,cw,ch,a in stats:
            if (.03*h < cw < .13*h and .055*h < ch < .19*h and a > .58*cw*ch
                    and abs(u+cw/2-expected) < .06*h and abs(v+ch-y-hh) < .09*h):
                centers.append((level,u+cw/2,v+ch/2))
    if len({x[0] for x in centers}) < 2 or np.ptp(np.array(centers)[:,1:],axis=0).max() > .04*h:
        return
    return full[:index]+'.'+full[index:], int(cells[-1][0]+cells[-1][2])


def review(image, prior):
    text = prior.get('text') or ''
    if (prior.get('kind')!='digital' or prior.get('status')!='candidate'
            or prior.get('read_path') not in ('measurement_row','direct') or not prior.get('bbox')
            or not prior.get('screen_bbox') or prior.get('channels') or prior.get('display_state')
            or (prior.get('displays_found') or 0)>1 or not text.replace('.','',1).isdigit()
            or prior.get('value') is None):
        return prior
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    size = np.tile(g.shape[::-1],2)
    box = np.rint(np.clip(prior['bbox'],0,1)*size).astype(int)
    screen = np.rint(np.clip(prior['screen_bbox'],0,1)*size).astype(int)
    l,t,r,b = box
    if b-t < 32 or r-l < 30 or min(screen[2:]-screen[:2]) < 25:
        return prior
    word = text
    plus = _plus(g,l,t,b-t)
    if plus is not None:
        word = '+'+text
        box[0] = plus
    elif (prior['value']==0 and not prior.get('unit') and prior.get('read_path')=='direct'
          and _negative_zero(g,screen)):
        word = '-'+text
        box[0] = min(box[0],screen[0])
    elif prior.get('read_path')=='measurement_row':
        suffix = _suffix(g, box, text)
        if suffix:
            word, box[2] = suffix
    if word == text:
        return prior
    try:
        if Decimal(word) != Decimal(text) or Decimal(word) != Decimal(str(prior['value'])):
            return prior
    except InvalidOperation:
        return prior
    result = dict(prior,text=word,digit_string=word.lstrip('+-').replace('.',''),
                  value=float(word),bbox=(box/size).tolist(),previous_text=text,
                  transcription_source='visible_sign_or_zero_electrodes')
    result.pop('normalized_text',None)
    if 'reading_bbox' in prior:
        result['reading_bbox'] = result['bbox']
    return result
