"""Transcribe the complete physical digit run of a green/cyan segmented display."""
from collections import defaultdict
import cv2
import numpy as np

from .lcd_segment_row import bar_digit
from .lcd_screen_locator import iou


def extends_word(short,complete):
    if not short or short.startswith('-')!=complete.startswith('-'):return False
    fragment=short.lstrip('+-');word=complete.lstrip('+-')
    if len(fragment.replace('.',''))>=len(word.replace('.','')):return False
    if '.' not in fragment:return fragment in word
    if '.' not in word:return False
    old_left,old_right=fragment.split('.');left,right=word.split('.')
    return left.endswith(old_left) and right.startswith(old_right)


def dark_windows(image):
    h,w=image.shape[:2];factor=min(1.,720/max(h,w))
    thumb=cv2.resize(image,(max(1,round(w*factor)),max(1,round(h*factor))),interpolation=cv2.INTER_AREA)
    b,g,r=cv2.split(thumb.astype(np.int16))
    if np.count_nonzero((g-r>11)&(g>=b-6)&(r<120))<8:return []
    gray=cv2.cvtColor(thumb,cv2.COLOR_BGR2GRAY);boxes=[]
    for level in (38,60,85):
        blob=cv2.morphologyEx(np.uint8(gray<level),cv2.MORPH_CLOSE,np.ones((3,5),np.uint8))
        for contour in cv2.findContours(blob,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,ww,hh=cv2.boundingRect(contour)
            if hh<11 or ww<45 or not 1.45<ww/hh<19 or cv2.contourArea(contour)<.53*ww*hh:continue
            if np.count_nonzero((g[y:y+hh,x:x+ww]-r[y:y+hh,x:x+ww]>10))<.003*ww*hh:continue
            q=np.rint(np.array([x,y,x+ww,y+hh])/factor).astype(int)
            q=np.clip(q,[0,0,0,0],[w,h,w,h])
            if not any(iou(q,p)>.80 for p in boxes):boxes.append(q)
    return sorted(boxes,key=lambda q:-np.prod(q[2:]-q[:2]))[:6]


def runs(binary):
    edges=np.flatnonzero(np.diff(np.r_[0,binary,0].astype(np.int8)))
    return edges.reshape(-1,2)


def lit_segments(mask):
    from .lcd_segment_row import PATTERNS
    h,w=mask.shape
    if w<.31*h:
        fractions=[np.mean(np.any(part,axis=1)) for part in np.array_split(mask,2)]
        return '1' if min(fractions)>.70 else None
    grid=cv2.resize(mask.astype('uint8'),(42,64),interpolation=cv2.INTER_NEAREST)
    def across(a,b):
        return np.mean(np.any(grid[a:b,10:32],axis=0))
    def down(left,top):
        return np.mean(np.any(grid[top:top+15,left:left+12],axis=1))
    strength=np.array([across(0,10),down(30,8),down(30,40),across(54,64),
                       down(0,40),down(0,8),across(26,39)])
    high=strength>.64
    if np.any((strength>.38)&~high):return None
    return PATTERNS.get(frozenset(k for k,yes in zip('abcdefg',high) if yes))


def digit_groups(signal,cut,top,base):
    cap=base-top
    binary=np.uint8(signal>cut);band=np.zeros_like(binary)
    band[top:base]=binary[top:base]
    _,labels,stats,_=cv2.connectedComponentsWithStats(band)
    useful=(stats[:,3]>.23*cap)|(stats[:,2]>.22*cap)
    useful[0]=False
    strokes=np.uint8(useful[labels])
    k=max(1,round(.04*cap))
    joined=cv2.dilate(strokes,np.ones((k+1,k+1),np.uint8))
    _,groups,boxes,_=cv2.connectedComponentsWithStats(joined)
    cells=[]
    for i,(x,y,w,h,_) in enumerate(boxes[1:],1):
        if h<.68*cap or w>1.4*cap:continue
        mask=np.uint8((groups[y:y+h,x:x+w]==i)&(strokes[y:y+h,x:x+w]!=0))
        dx,dy,cw,ch=cv2.boundingRect(mask)
        if not .74*cap<ch<=cap or cw<1:continue
        px=x+dx;py=y+dy
        glyph=signal[py:py+ch,px:px+cw]
        char=lit_segments(mask[dy:dy+ch,dx:dx+cw])
        if char is None:char=bar_digit(glyph,float(np.percentile(glyph[glyph>cut],55)))
        cells.append((px,py,cw,ch,char))
    cells.sort()
    # The physical end of the grounded row is a sizable gap or the edge of the
    # glass. Never drop an undecoded cell in the middle or at either end of it.
    groups=[];chain=[]
    for cell in cells:
        if chain and cell[0]-chain[-1][0]-chain[-1][2]>1.12*cap:
            groups.append(chain);chain=[]
        chain.append(cell)
    if chain:groups.append(chain)
    return groups


def attached_contact(binary,cells):
    """Measure a baseline island fused to the sloping right edge of one electrode."""
    bumps=[]
    for i,(x,y,w,h,ch) in enumerate(cells):
        if ch not in '013456789' or h<15:continue
        # Estimate the exterior edge on the lower stem before the punctuation
        # zone. On an italic display the expected edge continues towards the left.
        rr=min(binary.shape[1],x+w+max(2,round(.18*h)))
        if i+1<len(cells):rr=min(rr,cells[i+1][0])
        points=[]
        for dy in range(round(.51*h),round(.78*h)):
            hits=np.flatnonzero(binary[y+dy,x:rr])
            if len(hits):points.append((dy,x+hits[-1]))
        if len(points)<5:continue
        ys,xs=np.transpose(points)
        slope,offset=np.polyfit(ys,xs,1)
        if not -.62<slope<.20 or np.max(abs(xs-(offset+slope*ys)))>max(1.,.05*h):continue
        patch=np.zeros((h,rr-x),np.uint8)
        for dy in range(round(.76*h),h):
            edge=offset+slope*dy
            left=max(x,int(np.floor(edge+max(.75,.035*h)))+1)
            if left<rr:patch[dy,left-x:]=binary[y+dy,left:rr]
        _,_,stats,_=cv2.connectedComponentsWithStats(patch)
        for bx,by,bw,bh,area in stats[1:]:
            pts=np.nonzero(patch[by:by+bh,bx:bx+bw])
            extension=float(np.max(x+bx+pts[1]-(offset+slope*(by+pts[0]))))
            if (max(2,.065*h)<=extension<.29*h and max(2,.075*h)<=bh<.28*h and
                max(2,.045*h)<=bw<.24*h and area>=max(4,.010*h*h,.65*bw*bh) and
                .76*h<=by and by+.5*bh<.944*h and by+bh<=h-.035*h):
                bumps.append(i+1)
    return bumps[0] if len(bumps)==1 else None


def punctuation(binary,cells,cap):
    _,_,stats,cent=cv2.connectedComponentsWithStats(binary)
    base=float(np.median([y+h for x,y,w,h,ch in cells]))
    bars=sorted((c[0]+c[2],c) for c in cells)
    dots={};commas=set()
    for (x,y,w,h,a),(cx,cy) in zip(stats[1:],cent[1:]):
        if not (max(1.5,.04*cap)<=w<.26*cap and max(1.5,.04*cap)<=h<.34*cap and
                a>=max(3,.004*cap*cap,.43*w*h) and base-.24*cap<cy<base+.11*cap):continue
        for i,(end,c) in enumerate(bars):
            stop=bars[i+1][1][0] if i+1<len(bars) else end+.32*cap
            if not end-.17*cap<cx<stop+.02*cap or cx-end>.33*cap:continue
            if y+h>base+.035*cap and h>1.20*w:
                commas.add(i+1)
            elif .55<h/w<1.70 and cy<base-.055*cap and y+h<=base+.015*cap:
                if i+1 in dots:return None
                dots[i+1]=(cx,cy)
    if len(dots)>1 or len(commas)>1:return None
    dot=next(iter(dots),None)
    if dot is None:dot=attached_contact(binary,cells)
    if commas and dot is None:return None
    if commas and (abs(next(iter(commas))-dot)%3!=0 or dot in commas):return None
    word=''.join(c[4] for c in cells)
    if dot is not None:word=word[:dot]+'.'+word[dot:]
    left=cells[0][0];mid=base-.51*cap
    negatives=[s for s in stats[1:] if .20*cap<s[2]<.70*cap and .04*cap<s[3]<.21*cap and
               s[2]>2.2*s[3] and abs(s[1]+.5*s[3]-mid)<.15*cap and
               .06*cap<left-s[0]-s[2]<.85*cap]
    if len(negatives)>1:return None
    return ('-' if negatives else '')+word


def slot(signal,cut,mid,pitch,top,base):
    h,w=signal.shape;cap=base-top
    l=max(0,round(mid-.49*pitch));r=min(w,round(mid+.49*pitch)+1)
    t=max(0,round(top-.055*cap));b=min(h,round(base+.06*cap))
    if r-l<4 or b-t<7:return None,False
    patch=np.uint8(signal[t:b,l:r]>cut)
    _,ids,stats,_=cv2.connectedComponentsWithStats(patch)
    keep=(stats[:,3]>.26*cap)|(stats[:,2]>.31*cap)
    keep[0]=False;ink=np.uint8(keep[ids])
    x,y,cw,ch=cv2.boundingRect(ink)
    if ch<.48*cap or not np.any(ink):return None,False
    if ch<.69*cap:return None,True
    mask=ink[y:y+ch,x:x+cw]
    char=lit_segments(mask)
    if char is None:
        glyph=signal[t+y:t+y+ch,l+x:l+x+cw]
        char=bar_digit(glyph,float(np.percentile(glyph[mask!=0],55)))
    return (l+x,t+y,cw,ch,char),True


def complete_run(signal,cut,seed):
    # A pair of complete neighboring cells sets the pitch. Inspect every slot
    # down to the first blank on both sides, including narrow '1' electrodes.
    centers=np.array([x+.5*w for x,y,w,h,c in seed])
    step=float(np.median(np.diff(centers)))
    top=float(np.median([y for x,y,w,h,c in seed]))
    base=float(np.median([y+h for x,y,w,h,c in seed]))
    if not .39*(base-top)<step<1.28*(base-top):return None
    if np.max(abs(np.diff(centers)/step-1))>.30:return None
    center=centers[len(seed)//2]
    words={}
    for direction,start in ((-1,0),(1,1)):
        for j in range(start,12):
            n=j*direction;mid=center+n*step
            probes=[slot(signal,level,mid,step,top,base) for level in
                    (max(3.5,.60*cut),cut,1.35*cut)]
            if not any(active for _,active in probes):break
            decoded=[c for c,_ in probes if c is not None and c[4] is not None]
            if not decoded or len({c[4] for c in decoded})!=1:return None
            cell=decoded[len(decoded)//2]
            if min(mid,signal.shape[1]-mid)<.51*step:return None
            words[n]=cell
        else:return None
    ordered=[words[k] for k in sorted(words)]
    return ordered if 3<=len(ordered)<=10 else None


def readings(tile,integer_fragment=None):
    b,g,r=cv2.split(tile.astype(np.int16))
    if min(tile.shape[:2])<10 or np.median(np.max(tile,axis=2))>100:return []
    green=g.astype(np.uint8)
    backing=cv2.morphologyEx(green,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)).astype(np.int16)
    chroma=g-r
    signal=np.maximum(0,np.minimum(g-backing,chroma-np.percentile(chroma,40))).astype('float32')
    peak=float(np.percentile(signal,99.1))
    if peak<8:return []
    records=[]
    for cut in sorted({max(4.,peak*f) for f in (.22,.30,.37,.42,.46,.52,.60)}):
        for shear in (0.,.10):
            h,w=signal.shape
            band=cv2.warpAffine(signal,np.float32([[1,shear,-shear*h*.5],[0,1,0]]),(w,h)) if shear else signal
            binary=np.uint8(band>cut)
            line=binary.sum(axis=1)
            valid=cv2.morphologyEx(np.uint8(line>=max(3.,.055*line.max()))[:,None],cv2.MORPH_CLOSE,np.ones((3,1),np.uint8))
            for top,base in runs(valid.ravel()):
                for trim in (0.,.10,.20):
                    t=top;z=base-round(trim*(base-top));cap=z-t
                    if not 7<=cap<.91*h:continue
                    for group in digit_groups(band,cut,t,z):
                        for i in range(len(group)-1):
                            seed=group[i:i+2]
                            if any(c[4] is None for c in seed):continue
                            row=complete_run(band,cut,seed)
                            if row is None:continue
                            hrow=np.median([c[3] for c in row])
                            word=punctuation(binary,row,hrow)
                            if word is None:continue
                            if '.' not in word and not (
                                integer_fragment and extends_word(integer_fragment,word)
                                and hrow>=20 and clear_gaps(band,row,cut,hrow)):continue
                            shift=shear*(np.mean([c[1]+c[3]*.5 for c in row])-h*.5)
                            bounds=np.array([row[0][0]-shift,min(c[1] for c in row),
                                            row[-1][0]+row[-1][2]-shift,max(c[1]+c[3] for c in row)])
                            records.append((word,bounds,cut,shear))
    return records


def clear_gaps(signal,row,cut,cap):
    # Recover a cropped integer only if the original glass resolves the
    # punctuation area outside every electrode, including the last one.
    for i,(x,y,w,h,_) in enumerate(row):
        left=x+w
        right=min(round(left+.24*cap),row[i+1][0] if i+1<len(row) else signal.shape[1])
        top=round(y+h-.21*cap);bottom=min(signal.shape[0],round(y+h+.04*cap))
        if right-left<max(3,.11*cap) or bottom-top<4:return False
        if np.count_nonzero(signal[top:bottom,left:right]>.65*cut)>=max(2,.005*cap*cap):return False
    return True


def read(image,integer_fragment=None):
    candidates=[]
    for win in dark_windows(image):
        x,y,r,b=win;votes=defaultdict(list)
        for word,box,cut,skew in readings(image[y:b,x:r],integer_fragment):
            votes[word].append((box+np.tile(win[:2],2),cut,skew))
        for word,observations in votes.items():
            if len({v[1] for v in observations})<2:continue
            box=observations[0][0]
            peers=[v for v in observations if iou(box,v[0])>.82]
            if len({v[1] for v in peers})<(2 if '.' in word else 3):continue
            if '.' not in word and len({v[2] for v in peers})<2:continue
            if any(other!=word and ('.' in other or '.' not in word or other!=word.replace('.',''))
                   and any(iou(box,z[0])>.55 for z in seq) for other,seq in votes.items()):continue
            candidates.append((word,np.median([v[0] for v in peers],axis=0),win))
    if not candidates:return None
    word,box,glass=candidates[0]
    if any(s!=word or iou(q,box)<.75 for s,q,_ in candidates[1:]):return None
    return word,box,glass
