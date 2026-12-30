"""Geometry of a passive seven-segment row, including its actual punctuation."""
import cv2
import numpy as np

SEGMENTS = ('abcdef', 'bc', 'abdeg', 'abcdg', 'bcfg', 'acdfg', 'acdefg', 'abc', 'abcdefg', 'abcdfg')
STROKES = dict(a=(.15,.06,.85,.06), b=(.89,.12,.89,.44), c=(.89,.56,.89,.88),
               d=(.15,.94,.85,.94), e=(.11,.56,.11,.88), f=(.11,.12,.11,.44),g=(.15,.50,.85,.50))

def normal(mask):
    return cv2.resize(mask.astype(np.float32),(16,28),interpolation=cv2.INTER_AREA).ravel()

def make_shapes():
    """Render seven physical bars across stroke widths, aspect ratios and slants."""
    masks=[]
    aspects=[]
    for digit,strokes in enumerate(SEGMENTS):
        for ratio in (.43,.56,.68):
            for tilt in (-.05,.06,.17):
                for thickness in (4,7,10):
                    m=np.zeros((80,96),np.uint8)
                    for stroke in strokes:
                        x,y,u,v=STROKES[stroke]
                        def pt(a,b):
                            return int(14+64*(a*ratio+tilt*(1-b))),int(6+64*b)
                        cv2.line(m,pt(x,y),pt(u,v),1,thickness)
                    x,y,w,h=cv2.boundingRect(m)
                    masks.append(normal(m[y:y+h,x:x+w]))
                    aspects.append(w/h)
    masks=np.stack(masks)
    return masks,np.sum(masks*masks,axis=1),np.asarray(aspects)
MASKS,NORMS,ASPECTS=make_shapes()

def read_glyph(tile):
    h,w=tile.shape
    a=normal(tile)
    scores=2*(MASKS@a)/(NORMS+np.square(a).sum())-.09*np.abs(np.log((w/h)/ASPECTS))
    scores=scores.reshape(10,-1).max(axis=1)
    idx=np.argsort(scores)
    return str(idx[-1]),float(scores[idx[-1]]),float(scores[idx[-1]]-scores[idx[-2]])

def read_mask(binary):
    """Group adjacent, equally spaced digit cells with matching cap heights."""
    hh,ww=binary.shape
    # One copy connects the narrowly separated bars. Read from the original ink.
    for vertical,horizontal in ((3,1),(5,1),(3,3),(5,3)):
        connected=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((vertical,horizontal),np.uint8))
        _,_,blobs,_=cv2.connectedComponentsWithStats(connected)
        candidates=[]
        for x,y,w,h,_ in blobs[1:]:
            if not (.23*hh < h < .96*hh and .065 < w/h < .96 and h>=11 ):
                continue
            raw=binary[y:y+h,x:x+w]
            sub=cv2.boundingRect(raw)
            if sub[2]<1:
                continue
            a,b,c,d=sub
            raw=raw[b:b+d,a:a+c]
            digit,support,margin=read_glyph(raw)
            if support>=.71 and margin>.018:
                candidates.append((x+a,y+b,c,d,digit,support,margin))
        for anchor in candidates:
            h=anchor[3]
            y=anchor[1]
            row=sorted([p for p in candidates if .82*h<=p[3]<=1.20*h and abs(p[1]+.5*p[3]-y-.5*h)<.19*h])
            if not 3<=len(row)<=8:
                continue
            rights=np.array([x+w for x,y,w,h,*_ in row])
            steps=np.diff(rights)
            if min(steps)<.64*max(steps) or np.min(steps)<.36*h or np.max(steps)>1.2*h:
                continue
            yield row


def tile_candidates(tile):
    """Require a compact dot at baseline and a stable word over two ink thresholds."""
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    hh,ww=gray.shape
    if hh<12 or ww<32:
        return []
    size=min(1.8,72/hh)
    gray=cv2.resize(gray,None,fx=size,fy=size,interpolation=cv2.INTER_LINEAR)
    hh,ww=gray.shape
    g=gray[3:-3,4:-4]
    if g.size==0:
        return []
    contrast=np.percentile(g,78)-np.percentile(g,9)
    if contrast<17:
        return []
    thresh=cv2.threshold(g,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[0]
    outputs={}
    for i,cut in enumerate((thresh,np.percentile(g,78)-.45*contrast,np.percentile(g,78)-.62*contrast,np.percentile(g,78)-.77*contrast)):
        ink=(gray<cut).astype(np.uint8)
        _,_,parts,_=cv2.connectedComponentsWithStats(ink)
        seen=set()
        for row in read_mask(ink):
            height=np.median([r[3] for r in row])
            baseline=np.mean([r[1]+r[3] for r in row])
            boxes=np.array([r[:4] for r in row])
            centers=boxes[:,0]+boxes[:,2]/2
            word=''.join(r[4] for r in row)
            mean=np.mean([r[5] for r in row])
            weak=min(r[5] for r in row)
            if mean<.81 or weak<.73:
                continue
            dots=set()
            minus=False
            extras=False
            for x,y,w,h,area in parts[1:]:
                cx=x+.5*w
                cy=y+.5*h
                if (h>=.48*height and h<=1.28*height and abs(cy-baseline+.50*height)<.23*height and
                    (centers[0]-1.05*height<cx<boxes[0,0]-.11*height or
                     boxes[-1,0]+boxes[-1,2]+.05*height<cx<centers[-1]+1.10*height)):
                    extras=True
                if boxes[0,0]-1.65*height<cx<boxes[0,0]-.07*height and abs(cy-baseline+.5*height)<.15*height and .04*height<h<.20*height and .16*height<w<.54*height and w>1.65*h and area>.63*w*h:
                    minus=True
                if not (.038*height<=min(w,h)<=max(w,h)<.21*height and max(w,h)<=2*min(w,h) and area>=max(2,.59*w*h) and baseline-.16*height<=cy<baseline+.07*height):
                    continue
                gap=int((centers<cx).sum())
                if gap>=len(row) or cx<boxes[0,0]-.38*height:
                    continue
                # The mark must sit beside the lower left/right bars, not above them.
                if any(x0+.025*height<cx<x0+w0-.15*height for x0,_,w0,_ in boxes):
                    continue
                dots.add(gap)
            if len(dots)!=1 or extras:
                continue
            loc=dots.pop()
            word=('-' if minus else '')+word[:loc]+'.'+word[loc:]
            if word not in seen:
                outputs.setdefault(word,[]).append((i,float(mean),float(weak),boxes.copy()))
            seen.add(word)
    return [(txt,max(v,key=lambda a:a[1])) for txt,v in outputs.items() if len({q[0] for q in v})>=2]

def evidence(image,bounds=None):
    """Test native-pixel projective crops in both possible reading orientations."""
    from .rectified_lcd import rectified_windows
    h,w=image.shape[:2]
    windows=rectified_windows(image,limit=8)
    if bounds:
        x,y,r,b=np.rint(np.asarray(bounds)*[w,h,w,h]).astype(int)
        if r>x+24 and b>y+13 and 1.40 < (r-x)/(b-y) <= 12:
            windows.append((np.array([[x,y],[r,y],[r,b],[x,b]]),image[y:b,x:r]))
    answers=[]
    for quad,raw in windows:
        # Reproject the glass quadrilateral from camera pixels at the working
        # resolution. A narrow surround prevents cutting through edge strokes.
        q=quad.astype(np.float32)
        q=q.mean(0)+1.12*(q-q.mean(0))
        width=round(72*raw.shape[1]/raw.shape[0])
        target=np.array([[0,0],[width-1,0],[width-1,71],[0,71]],np.float32)
        tile=cv2.warpPerspective(image,cv2.getPerspectiveTransform(q,target),(width,72))
        for upside in (False,True):
            view=cv2.rotate(tile,cv2.ROTATE_180) if upside else tile
            for txt,(_,score,_,boxes) in tile_candidates(view):
                answers.append(dict(text=txt,support=score,quad=q.tolist(),upside=upside,
                                    cells=boxes.tolist(),size=[width,72]))
    return answers

def read_glass(reader,image,prior):
    """Restore a register only with full digit-bar and decimal-point evidence."""
    if prior.get('channels') or prior.get('unit') or prior.get('status') == 'multi_display':
        return prior
    old=prior.get('text')
    results=evidence(image,prior.get('bbox'))
    words={r['text'] for r in results if r['support']>=.90}
    if len(words)!=1:
        return prior
    word=words.pop()
    digits=word.replace('-','').replace('.','')
    if old and (old.lstrip('-').replace('.','')!=digits or (old.startswith('-') and not word.startswith('-'))):
        return prior
    chosen=max((r for r in results if r['text']==word),key=lambda r:r['support'])
    # Inspect the unit in a larger rectification; a measured prefix beside
    # a unit disqualifies that isolated-unit interpretation.
    from .lcd_annunciator import inspect_glass
    quad=np.array(chosen['quad'],np.float32)
    if chosen['upside']:
        quad=np.roll(quad,2,axis=0)
    width,height=chosen['size']
    zoom=4
    target=np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]],np.float32)*zoom+[height, height//2]
    matrix=cv2.getPerspectiveTransform(quad,target.astype(np.float32))
    glass=cv2.warpPerspective(image,matrix,(zoom*width+2*height,zoom*height+height))
    cells=np.array(chosen['cells'],np.float32)
    cells[:,2:]+=cells[:,:2]
    cells=cells*zoom+[height,height//2,height,height//2]
    found=inspect_glass(glass,cells,rectified=True)
    if old==word and found is None:
        return prior
    h,w=image.shape[:2]
    box=np.r_[quad.min(0),quad.max(0)]/[w,h,w,h]
    result=dict(prior,status='candidate',text=word,value=float(word),digit_string=digits,
                read_path='lcd_geometry',decimal_method='seven_segment_ink_geometry',
                displays_found=1,bbox=np.clip(box,0.,1.).tolist(),polygon=(quad/[w,h]).tolist())
    if found:
        result.update(unit=found[0],unit_evidence='isolated_lcd_glyph')
    result.pop('reason',None)
    return result
