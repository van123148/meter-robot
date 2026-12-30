"""Find complete seven-segment registers without mixing glyphs from different baselines."""
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from .lcd_geometry import read_glyph


@dataclass
class Register:
    text: str
    box: np.ndarray
    height: float
    support: float
    votes: int
    polarity: str
    detector: bool = False
    shape_confirmed: bool = False
    bar_verified: bool = False


def _rows(mask, blobs):
    h,w=mask.shape
    glyphs=[]
    for x,y,bw,bh,area in blobs:
        if not (max(10,.085*h)<=bh<.90*h and .045*bh<=bw<=1.05*bh and .11*bw*bh<=area):
            continue
        piece=mask[y:y+bh,x:x+bw]
        a,b,c,d=cv2.boundingRect(piece)
        if c==0:
            continue
        digit,score,margin=read_glyph(piece[b:b+d,a:a+c])
        if score>=.68 and margin>=.012:
            glyphs.append((x+a,y+b,c,d,digit,score))
    groups=set()
    for _,top,_,height,_,_ in glyphs:
        baseline=top+height
        aligned=sorted(p for p in glyphs if .77*height<=p[3]<=1.27*height
                       and abs(p[1]+p[3]-baseline)<.20*height)
        chunks=[]
        for p in aligned:
            if not chunks or p[0]-(chunks[-1][-1][0]+chunks[-1][-1][2])>1.10*height:
                chunks.append([])
            chunks[-1].append(p)
        for chunk in chunks:
            if not 2<=len(chunk)<=10:
                continue
            key=tuple(chunk)
            if key in groups:
                continue
            groups.add(key)
            rights=np.array([p[0]+p[2] for p in chunk])
            pitch=np.diff(rights)
            if min(pitch)<.32*height or max(pitch)>1.36*height or min(pitch)<.63*max(pitch):
                continue
            yield chunk


def _punctuation(parts, row):
    height=float(np.median([p[3] for p in row]))
    base=float(np.median([p[1]+p[3] for p in row]))
    left=row[0][0]; right=row[-1][0]+row[-1][2]
    centers=np.array([p[0]+p[2]*.5 for p in row])
    boxes=np.asarray([p[:4] for p in row])
    dots=set(); minus=False
    for x,y,w,h,area in parts:
        cx=x+w*.5; cy=y+h*.5
        if not left-1.8*height<cx<right+.45*height:
            continue
        if (cx<left-.035*height and abs(cy-base+.5*height)<.16*height and
                .035*height<h<.215*height and .15*height<w<.77*height and w>1.7*h and area>.57*w*h):
            minus=True
        if (base-.21*height<cy<base+.105*height and .032*height<min(w,h)
                and max(w,h)<.23*height and max(w,h)<2*min(w,h) and area>=.48*w*h):
            i=int(np.sum(centers<cx))
            if i>=len(row) or cx<left-.35*height:
                continue
            if not np.any((cx>boxes[:,0]+.055*height)&(cx<boxes[:,0]+boxes[:,2]-.14*height)):
                dots.add(i)
    if len(dots)>1:
        return None
    digits=''.join(p[4] for p in row)
    if dots:
        i=dots.pop(); digits=digits[:i]+'.'+digits[i:]
    return ('-' if minus else '')+digits


def _projection_rows(gray, band, polarity):
    left,top,right,base=band
    height=base-top
    h,w=gray.shape
    x0=max(0,round(left-1.5*height)); x1=min(w,round(right+1.5*height))
    y0=max(0,round(top-.14*height)); y1=min(h,round(base+.15*height))
    s=64./height
    patch=cv2.resize(gray[y0:y1,x0:x1],(max(1,round((x1-x0)*s)),max(1,round((y1-y0)*s))))
    if polarity=='light':
        patch=255-patch
    ph,pw=patch.shape
    hh=height*s; t=(top-y0)*s; b=(base-y0)*s
    inner=patch[max(0,int(t)):min(ph,int(b)),max(0,round((left-x0)*s)):min(pw,round((right-x0)*s))]
    if not inner.size or np.percentile(inner,85)-np.percentile(inner,10)<15:
        return []
    light=cv2.morphologyEx(patch,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(27,27)))
    contrast=cv2.subtract(light,patch)
    peak=np.percentile(contrast,96)
    lo,hi=np.percentile(inner,[10,85])
    masks=[patch<lo+(hi-lo)*f for f in (.34,.54,.70)]
    masks.extend(contrast>max(8,peak*f) for f in (.32,.55))
    hits=[]
    for n,mask in enumerate(masks):
        ink=mask.astype(np.uint8)
        for skew in (0.,.12):
            m=np.float32([[1,skew,-skew*(t+b)/2],[0,1,0]])
            aligned=cv2.warpAffine(ink,m,(pw,ph),flags=cv2.INTER_NEAREST) if skew else ink
            cols=aligned[max(0,round(t+.015*hh)):min(ph,round(b-.13*hh))].sum(0)>.045*hh
            edges=np.flatnonzero(np.diff(np.r_[0,cols,0].astype(int)))
            cells=[]
            for x,r in edges.reshape(-1,2):
                if not .048*hh<=r-x<=1.10*hh:
                    continue
                raw=aligned[:,x:r].copy()
                _,labels,stats,_=cv2.connectedComponentsWithStats(raw)
                for idx,(xx,yy,bw,bh,area) in enumerate(stats[1:],1):
                    if (max(bw,bh)<.22*hh and yy>.69*hh) or area<3:
                        raw[labels==idx]=0
                cx,cy,cw,ch=cv2.boundingRect(raw)
                if not .78*hh<=ch<=1.24*hh or abs(cy+ch-b)>.17*hh:
                    continue
                digit,score,gap=read_glyph(raw[cy:cy+ch,cx:cx+cw])
                if score>=.73 and gap>=.015:
                    cells.append((x+cx,cy,cw,ch,digit,score))
            if not 2<=len(cells)<=10:
                continue
            step=np.diff([x+ww for x,_,ww,_,_,_ in cells])
            if min(step)<.32*hh or max(step)>1.42*hh or min(step)<.60*max(step):
                continue
            _,_,parts,_=cv2.connectedComponentsWithStats(aligned)
            txt=_punctuation(parts[1:],cells)
            if txt is None:
                continue
            box=np.array([cells[0][0]/s+x0,min(c[1] for c in cells)/s+y0,
                          (cells[-1][0]+cells[-1][2])/s+x0,max(c[1]+c[3] for c in cells)/s+y0])
            scores=[v[5] for v in cells]
            hits.append((txt,n,box,height,float(.65*np.mean(scores)+.35*min(scores))))
    return hits


def _band_proposals(boxes):
    proposals=[]
    for x,y,r,b in boxes:
        h=b-y
        neighbors=[q for q in boxes if .82*h<=q[3]-q[1]<=1.22*h and abs(q[3]-b)<.17*h]
        if len(neighbors)<2:
            continue
        neighbors=np.asarray(neighbors)
        band=(neighbors[:,0].min(),np.median(neighbors[:,1]),neighbors[:,2].max(),np.median(neighbors[:,3]))
        if band[2]-band[0]>=.8*h:
            proposals.append((len(neighbors),band))
    result=[]
    for _,band in sorted(proposals,key=lambda p:-p[0]):
        h=band[3]-band[1]
        if not any(abs(p[1]-band[1])+abs(p[3]-band[3])<.22*h for p in result):
            result.append(band)
    return result[:5]


def _cell_grid(gray, boxes, polarity):
    """Split a line on its measured digit pitch, including the next occupied cell at either end."""
    for left,top,right,base in _band_proposals(boxes):
        height=base-top
        ends=sorted(q[2] for q in boxes if abs(q[3]-base)<.18*height and .78*height<q[3]-q[1]<1.24*height)
        ends=[x for i,x in enumerate(ends) if i==0 or x-ends[i-1]>.25*height]
        if len(ends)<2:
            continue
        ds=np.diff(ends)
        near=ds[(ds>.32*height)&(ds<1.15*height)]
        if not len(near):
            continue
        pitch=np.median(near)
        steps=np.rint((np.asarray(ends)-ends[0])/pitch).astype(int)
        if steps[-1]<1 or steps[-1]>9 or max(abs(ends[0]+steps*pitch-ends))>.26*pitch:
            continue
        pitch,origin=np.polyfit(steps,ends,1)
        s=64/height
        y0=max(0,int(top-.15*height));y1=min(gray.shape[0],round(base+.16*height))
        x0=max(0,int(left-2.35*pitch));x1=min(gray.shape[1],round(right+2.1*pitch))
        patch=cv2.resize(gray[y0:y1,x0:x1],(max(1,round((x1-x0)*s)),max(1,round((y1-y0)*s))))
        if polarity=='light':
            patch=255-patch
        ph,pw=patch.shape
        t,b=(top-y0)*s,(base-y0)*s
        body=patch[max(0,round(t)):min(ph,round(b)),max(0,round((left-x0)*s)):min(pw,round((right-x0)*s))]
        if not body.size:
            continue
        low,high=np.percentile(body,[10,80])
        if high-low<15:
            continue
        length=pitch*s
        boundaries=(origin-x0)*s+(np.arange(-3,steps[-1]+3)+.08)*length
        for n,fraction in enumerate((.32,.46,.60,.72)):
            ink=(patch<low+fraction*(high-low)).astype(np.uint8)
            for skew in (0.,.14):
                affine=np.float32([[1,skew,-skew*(t+b)/2],[0,1,0]])
                binary=cv2.warpAffine(ink,affine,(pw,ph),flags=cv2.INTER_NEAREST) if skew else ink
                activity=binary[max(0,round(t+.03*64)):min(ph,round(b-.08*64))].sum(0)
                cuts=[]
                for center in boundaries:
                    start=max(0,round(center-.14*length));stop=min(pw,round(center+.14*length)+1)
                    if stop<=start:
                        cuts.append(int(np.clip(round(center),0,pw)));continue
                    idx=np.arange(start,stop)
                    cuts.append(int(idx[np.argmin(activity[start:stop]+.18*abs(idx-center))]))
                slots=[]
                for slot,(start,stop) in enumerate(zip(cuts,cuts[1:])):
                    if stop-start<.26*length:
                        slots.append(None);continue
                    fragment=binary[:,start:stop].copy()
                    fragment[:max(0,int(t-.025*64))]=0
                    fragment[max(0,round(b+.035*64)):]=0
                    _,labels,stats,_=cv2.connectedComponentsWithStats(fragment)
                    clean=np.zeros_like(fragment)
                    for idx,(x,y,ww,hh,area) in enumerate(stats[1:],1):
                        if (hh>=.20*64 or (ww>=.24*64 and hh>=.045*64)) and area>=6:
                            clean[labels==idx]=1
                    x,y,ww,hh=cv2.boundingRect(clean)
                    if not .76*64<hh<1.24*64 or abs(y+hh-b)>.17*64 or ww>1.03*64:
                        slots.append(None);continue
                    char,score,gap=read_glyph(clean[y:y+hh,x:x+ww])
                    if char=='1' and not 2<=slot<=2+steps[-1]:
                        # A long screen rim continues past both ends of a digit.
                        column=binary[:,start+x:start+x+ww]
                        above=column[:max(0,round(t-.035*64))]
                        below=column[min(ph,round(b+.05*64)):]
                        if any(len(strip)>=3 and np.mean(strip)>.34 for strip in (above,below)):
                            slots.append(None);continue
                    slots.append((start+x,y,ww,hh,char,score) if score>=.72 and gap>=.013 else False)
                # Slots 2 through 2+last are where the detectors saw the register.
                first,last=2,2+int(steps[-1])
                if not all(slots[first:last+1]):
                    continue
                while first and slots[first-1]:
                    first-=1
                while last+1<len(slots) and slots[last+1]:
                    last+=1
                if (first and slots[first-1] is False) or (last+1<len(slots) and slots[last+1] is False):
                    continue
                cells=slots[first:last+1]
                _,_,parts,_=cv2.connectedComponentsWithStats(binary)
                text=_punctuation(parts[1:],cells)
                if text is None:
                    continue
                scores=[cell[5] for cell in cells]
                box=np.array([cells[0][0]/s+x0,min(c[1] for c in cells)/s+y0,
                              (cells[-1][0]+cells[-1][2])/s+x0,max(c[1]+c[3] for c in cells)/s+y0])
                yield text,n,box,height,float(.65*np.mean(scores)+.35*min(scores))


def find_registers(image, digit_boxes=()):
    h,w=image.shape[:2]
    if min(w,h)<24:
        return []
    scale=min(1.,230/h,470/w)
    gray=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(max(1,round(w*scale)),max(1,round(h*scale))),
                    interpolation=cv2.INTER_AREA)
    h,w=gray.shape
    hits=[]
    for source,polarity in ((gray,'dark'),(255-gray,'light')):
        diameter=max(9,round(.15*h))|1
        background=cv2.morphologyEx(source,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(diameter,diameter)))
        contrast=cv2.subtract(background, source)
        peak=float(np.percentile(contrast,96))
        if peak<12:
            continue
        by_mask=defaultdict(list)
        guides=[np.asarray(q)*scale for q in digit_boxes]
        for step,fraction in enumerate((.30,.47,.63,.78)):
            ink=(contrast>max(8,peak*fraction)).astype('uint8')
            _,_,parts,_=cv2.connectedComponentsWithStats(ink)
            for kh,kw in ((.025,.010),(.042,.022)):
                joined=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((max(3,round(h*kh))|1,max(3,round(h*kw))|1),np.uint8))
                _,_,blobs,_=cv2.connectedComponentsWithStats(joined)
                if step==1 and kh==.042:
                    guides.extend((x,y,x+bw,y+bh) for x,y,bw,bh,_ in blobs[1:]
                                  if max(12,.10*h)<=bh<.9*h and .05*bh<bw<.9*bh)
                for row in _rows(ink,blobs[1:]):
                    text=_punctuation(parts[1:],row)
                    if text is None:
                        continue
                    cells=np.asarray([p[:4] for p in row])
                    box=np.r_[cells[:,:2].min(0),(cells[:,:2]+cells[:,2:]).max(0)]/scale
                    scores=[p[5] for p in row]
                    strength=.65*np.mean(scores)+.35*min(scores)
                    by_mask[text].append((step,box,np.median(cells[:,3])/scale,float(strength)))
        for band in _band_proposals(guides):
            for text,n,box,height,strength in _projection_rows(gray,band,polarity):
                by_mask[text].append((4+n,box/scale,height/scale,strength))
        for text,n,box,height,strength in _cell_grid(gray,[np.asarray(q)*scale for q in digit_boxes],polarity):
            by_mask[text].append((9+n,box/scale,height/scale,strength))
        for text,views in by_mask.items():
            while views:
                _,anchor,height,_=max(views,key=lambda v:v[3])
                aligned=[v for v in views if np.max(abs(v[1]-anchor))<.30*height]
                views=[v for v in views if np.max(abs(v[1]-anchor))>=.30*height]
                votes=len({v[0] for v in aligned})
                if votes>=2:
                    hits.append(Register(text,np.median([v[1] for v in aligned],axis=0),float(height),
                                         max(v[3] for v in aligned),votes,polarity))
    return hits


def detector_registers(image, digit_tokens, symbol_tokens, shapes=()):
    """Keep character detections on a common baseline; verify their punctuation on that row."""
    digits=[(char,c,np.asarray(b)) for char,c,b in digit_tokens if char.isdigit() and c>=.43]
    symbols=[(char,c,np.asarray(b)) for char,c,b in symbol_tokens if c>=.36]
    found=[]
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    for l,t,r,b in _band_proposals([box for _,_,box in digits]):
        height=b-t
        def on_row(box):
            return .75*height<box[3]-box[1]<1.30*height and abs(box[3]-b)<.19*height
        cells=sorted((tuple(box),char,c) for char,c,box in digits if on_row(box))
        others=sorted((tuple(box),char,c) for char,c,box in symbols if char.isdigit() and on_row(box))
        # A second detector can see a terminal digit or a thin 1 that the first missed.
        slots=[]
        for box,char,conf in cells+others:
            cx=(box[0]+box[2])/2
            match=next((a for a in slots if abs(a[0]-cx)<.26*height),None)
            if match is None: slots.append([cx,[(box,char,conf)]])
            else: match[1].append((box,char,conf))
        slots.sort(key=lambda a:a[0])
        if not 2<=len(slots)<=10:
            continue
        choices=[]; agreements=0
        for _,hits in slots:
            hits.sort(key=lambda v:-v[2])
            if len(hits)>1 and hits[0][1]!=hits[1][1] and hits[0][2]-hits[1][2]<.22:
                break
            box,char,conf=hits[0]
            choices.append((box,char,conf))
            agreements+=sum(h[1]==char for h in hits)>1
        if len(choices)!=len(slots):
            continue
        needs_shape = agreements < max(1, len(slots)-2)
        if needs_shape:
            # Complementary detectors can supply disjoint cells. Only consider
            # filling an interior gap between two primary-detector anchors.
            primary = {hit[0] for hit in cells}
            anchored = [any(hit[0] in primary for hit in hits) for _,hits in slots]
            if not shapes or len(slots)<3 or not (anchored[0] and anchored[-1]) or all(anchored):
                continue
        boxes=np.array([item[0] for item in choices],float)
        pitch=np.diff(boxes[:,2])
        if min(pitch)<.30*height or max(pitch)>1.30*height or min(pitch)<.59*max(pitch):
            continue
        text=''.join(c for _,c,_ in choices)
        locs=boxes[:,[0,2]].mean(axis=1)
        marks=set();negative=False
        for char,conf,box in symbols:
            cx,cy=(box[:2]+box[2:])/2
            if char in ('decimal','.') and conf>=.45 and b-.24*height<cy<b+.10*height and boxes[0,0]-.26*height<cx<locs[-1]:
                marks.add(int((locs<cx).sum()))
            if char in ('minus','-') and l-1.75*height<cx<locs[0] and abs(cy-(t+b)/2)<.18*height:
                negative=True
        # Find a separated minus/point in source pixels, including when the symbol network missed it.
        x0=max(0,int(boxes[0,0]-1.85*height));x1=min(gray.shape[1],int(boxes[-1,2]+.15*height))
        y0=max(0,int(t-.09*height));y1=min(gray.shape[0],int(b+.12*height))
        tile=gray[y0:y1,x0:x1]
        if not tile.size:
            continue
        pol='dark' if np.median(tile)>np.percentile(tile,10)+(np.percentile(tile,90)-np.percentile(tile,10))*.40 else 'light'
        ink=tile if pol=='dark' else 255-tile
        left_cells=[(x-x0,y-y0,rr-x,bb-y,c,cf) for ((x,y,rr,bb),c,cf) in choices]
        lo,hi=np.percentile(ink,[10,82])
        readings=[]
        for f in (.32,.48,.62):
            _,_,parts,_=cv2.connectedComponentsWithStats((ink<lo+(hi-lo)*f).astype(np.uint8))
            word=_punctuation(parts[1:],left_cells)
            if word is not None: readings.append(word)
        punct={s.lstrip('-').index('.') for s in set(readings) if '.' in s and readings.count(s)>=2}
        if len(marks)>1 or len(punct)>1 or (marks and punct and marks!=punct):
            continue
        point=marks or punct
        if point:
            i=next(iter(point));text=text[:i]+'.'+text[i:]
        elif len(choices)<3:
            continue
        if negative or sum(s.startswith('-') for s in readings)>=2:
            text='-'+text
        confs=[c for _,_,c in choices]
        support=.6*np.mean(confs)+.4*min(confs)
        bounds=np.r_[boxes[:,:2].min(0),boxes[:,2:].max(0)]
        if needs_shape and not any(
                g.text==text and g.votes>=2 and g.polarity==pol
                and np.max(np.abs(g.box-bounds))<=.25*height for g in shapes):
            continue
        found.append(Register(text,bounds,float(height),float(support),int(agreements),pol,True,needs_shape))
    return found
