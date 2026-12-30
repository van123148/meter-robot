"""Estimate the backing of a reflective LCD without treating the top bezel as digit ink."""
from collections import defaultdict

import cv2
import numpy as np

from .passive_glass import GlassReading, cell_readings, glass_pixel, inspect_glass, row_location, warp_glass


def ink_image(tile):
    """Return a contrast map and its usable stroke level, or None at the sensor noise floor."""
    h,w=tile.shape
    if min(h,w)<16:
        return None
    # Following each scanline keeps the abrupt edge of a bezel shadow in the
    # backing. The span bridges one horizontal segment but not the whole row.
    span=max(5,round(.72*h)) | 1
    backing=cv2.morphologyEx(tile,cv2.MORPH_CLOSE,np.ones((1,span),np.uint8))
    inner=tile[:,max(1,w//10):w-max(1,w//10)]
    ceiling=np.percentile(inner,84,axis=1).astype(np.float32)[:,None]
    backing=np.minimum(backing.astype(np.float32),ceiling+2)
    raw=np.maximum(0,backing-tile)
    region=np.s_[max(1,h//8):h-max(1,h//8),max(1,w//10):w-max(1,w//10)]
    noise=np.median(cv2.absdiff(tile,cv2.medianBlur(tile,3))[region])
    if np.percentile(raw[region],94)<max(4,4.5*noise):
        return None
    # Normalize local relative reflectance, with a floor to bound the gain in darkness.
    relative=raw*160/(backing+18)
    peak=float(np.percentile(relative[region],94))
    if peak<4:
        return None
    strength=np.rint(np.minimum(255,relative*(100/peak))).astype(np.uint8)
    return strength


def exposure_view(image):
    """Lift an underexposed frame with a bounded monotone LUT before searching for the LCD."""
    h,w=image.shape[:2]
    if min(h,w)<16:
        return None
    step=max(1,max(h,w)//350)
    sample=image[::step,::step]
    brightest=sample.max(axis=2)
    low,white=np.percentile(brightest,[1,99.7])
    if white>111 or white-low<16 or np.median(brightest)>71:
        return None
    gain=min(4.2,215/(white-low))
    lut=np.rint(np.clip((np.arange(256)-max(0,low-3))*gain+6,0,255)).astype(np.uint8)
    return cv2.LUT(image,lut)


def decimal_contacts(ink,cells):
    """Find persistent compact ink in the baseline gaps at the native scale of the glass."""
    x,y,w,h=np.asarray(cells,dtype=float).T
    cap=float(np.median(h))
    if cap<12:
        return {}
    left=max(0,int(x.min()-.45*cap))
    right=min(ink.shape[1],int(np.ceil(max(x+w)+.12*cap)))
    top=max(0,int(y.min()-.04*cap))
    bottom=min(ink.shape[0],int(np.ceil(max(y+h)+.14*cap)))
    patch=ink[top:bottom,left:right]
    if not patch.size:
        return {}
    level=float(np.percentile(patch,89))
    if level<15:
        return {}
    votes={}
    for fraction in (.33,.46,.60,.72):
        _,_,stats,centers=cv2.connectedComponentsWithStats(np.uint8(patch>level*fraction))
        for (l,t,width,height,area),(cx,cy) in zip(stats[1:],centers[1:]):
            if (area<3 or l==0 or t==0 or l+width>=patch.shape[1] or t+height>=patch.shape[0]
                    or min(width,height)<.016*cap or max(width,height)>.20*cap
                    or max(width,height)>1.85*min(width,height) or area<.56*width*height):
                continue
            px,py=cx+left,cy+top
            idx=int(np.sum(x+.5*w<px))
            if idx>=len(x):
                continue
            base=y[idx]+h[idx] if idx==0 else .5*(y[idx-1]+h[idx-1]+y[idx]+h[idx])
            xmin=x[0]-.40*cap if idx==0 else x[idx-1]+w[idx-1]-.12*cap
            if not xmin < px < x[idx]+.055*cap or not base-.18*cap < py < base+.075*cap:
                continue
            # The component must be darker than its immediate surround. A
            # pinprick in a JPEG block or an unenergized outline has little contrast.
            pad=max(2,round(.065*cap))
            local=patch[max(0,t-pad):t+height+pad,max(0,l-pad):l+width+pad]
            core=patch[t:t+height,l:l+width]
            if np.percentile(core,75)-np.percentile(local,35)<.50*level:
                continue
            votes.setdefault(idx,[]).append((fraction,px,py))
    result={}
    for idx,points in votes.items():
        coords=np.array(points)
        if len(set(coords[:,0]))>=3 and np.ptp(coords[:,1])<.06*cap and np.ptp(coords[:,2])<.06*cap:
            result[idx]=np.median(coords[:,1:],axis=0)
    return result


def row_windows(gray,previous,outlines):
    """Revisit the same register, retaining the detector's native character box and a wider view."""
    box=previous.get('bbox')
    if box is None or previous.get('reason')=='multiple_displays':
        return []
    h,w=gray.shape
    left,top,right,base=np.clip(np.asarray(box,float),0,1)*[w,h,w,h]
    rw,rh=right-left,base-top
    if rh<10 or rw<17 or not .70<rw/rh<8:
        return []
    center=np.array([(left+right)/2,(top+base)/2])
    near=[]
    for q in outlines:
        low=q.min(0);high=q.max(0)
        area=np.prod(high-low)
        if not .23*rw*rh<area<6*rw*rh:
            continue
        if np.any(center<low-.15*rh) or np.any(center>high+.15*rh):
            continue
        distance=np.linalg.norm(q.mean(0)-center)/rh
        near.append((distance+.25*abs(np.log(area/(rw*rh))),q))
    windows=[]
    for pad in (0,.23):
        l=max(0,left-pad*rh);r=min(w-1,right+pad*rh)
        t=max(0,top-pad*rh);b=min(h-1,base+pad*rh)
        windows.append((np.float32([[l,t],[r,t],[r,b],[l,b]]),True))
    for _,q in sorted(near,key=lambda entry:entry[0]):
        if not any(np.max(np.linalg.norm(q-old,axis=1))<max(1,.025*rh) for old,_ in windows):
            windows.append((q,False))
        if len(windows)>=10:
            break
    return windows


def illuminated_rows(strength):
    rows=defaultdict(list)
    # Close-packed, narrow electrodes can overlap in an entire-column projection.
    # An intermediate shear separates them without cutting the digit tops.
    cuts=[(threshold,(0.,.12,-.10)) for threshold in (27,40,53,66,78)]
    cuts.extend([(32,(.075,)),(50,(.075,))])
    for threshold,skews in cuts:
        for skew in skews:
            for word,cells in cell_readings(strength,100,threshold,skew):
                rows[word].append((threshold,cells))
    readings=[]
    for word,hits in rows.items():
        votes=len({threshold for threshold,_ in hits})
        if votes>=2:
            readings.append((word,np.median([cells for _,cells in hits],axis=0),votes))
    return readings


def sequence_crops(tile,clean,cells,word):
    from .row_ctc import prep
    x,y=cells[:,:2].min(0)
    r,b=(cells[:,:2]+cells[:,2:]).max(0)
    h,w=tile.shape
    cap=b-y
    prefix=.70 if word.startswith('-') else .33 if word.startswith('.') else 0
    crops=[]
    for view in (tile,clean):
        for mx,my in ((.05,.025),(.12,.065),(.25,.10),(.35,.15)):
            left=max(0,int(x-max(prefix,mx)*cap))
            right=min(w,int(np.ceil(r+mx*cap)))
            top=max(0,int(y-my*cap))
            base=min(h,int(np.ceil(b+my*cap)))
            crops.append(prep(view[top:base,left:right]))
    return crops


def window_rows(gray,quad,include_original):
    tile=warp_glass(gray,quad)
    strength=ink_image(tile)
    if strength is None:
        return
    words=illuminated_rows(strength)
    if include_original:
        words.extend(inspect_glass(tile))
    if not words:
        return
    # A sub-pixel speck created by upsampling must not determine the reading.
    height=round(np.linalg.norm(quad[[1,0]]-quad[[2,3]],axis=1).mean())
    if height<12:
        return
    native=warp_glass(gray,quad,min(height,320))
    ink=ink_image(native)
    if ink is None:
        return
    nh,nw=native.shape
    h,w=tile.shape
    scale=np.array([nw/w,nh/h])
    clean=255-np.minimum(strength.astype(float)*1.9,230).astype(np.uint8)
    seen=set()
    for word,cells,votes in words:
        signed=word.startswith('-')
        token=word.lstrip('-')
        digits=token.replace('.','')
        contacts=decimal_contacts(ink,cells*np.tile(scale,2))
        if len(contacts)>1:
            continue
        point=None
        if contacts:
            pos,center=next(iter(contacts.items()))
            if '.' in token and token.index('.')!=pos:
                continue
            word=('-' if signed else '')+digits[:pos]+'.'+digits[pos:]
            point=center/scale
        elif '.' in token:
            continue
        geometry=(word,tuple(np.rint(cells[:,0]/2).astype(int)))
        if geometry in seen:
            continue
        seen.add(geometry)
        item=GlassReading(word,quad,cells,votes,(w,h))
        yield item,point,sequence_crops(tile,clean,cells,word)


def can_revise(old,new):
    if not old:
        return True
    if old.startswith('-') and not new.startswith('-'):
        return False
    a=old.strip('+-').replace('.','')
    b=new.strip('+-').replace('.','')
    if '.' in old and '.' not in new:
        return False
    if len(a)==len(b):
        return sum(x!=y for x,y in zip(a,b))<=1
    if len(a)+1==len(b):
        return any(b[:i]+b[i+1:]==a for i in range(len(b)))
    return False


def checked_row(reader,gray,previous,outlines):
    """Require the compensated optical row and the learned sequence reader to agree on the digits."""
    import torch
    from .row_ctc import decode
    old=previous.get('text') or ''
    short_led=previous.get('read_path')=='led_row_color_ctc' and 0<len(old)<=2
    groups=defaultdict(list)
    for view,(quad,original) in enumerate(row_windows(gray,previous,outlines)):
        candidates=list(window_rows(gray,quad,original))
        if not candidates:
            continue
        # Bound memory independently of how many interpretations the optical stage returns.
        for item,point,crops in candidates:
            different_register=not can_revise(old,item.text)
            if different_register and not (short_led and not original and point is not None and len(item.cells)>=3):
                continue
            with torch.inference_mode():
                strings=decode(reader.rectified.net(torch.from_numpy(np.stack(crops))[:,None].to(reader.device)))
            exact=strings.count(item.text)
            if different_register and min(strings[:4].count(item.text),strings[4:].count(item.text))<2:
                continue
            digits=item.text.replace('.','')
            agree=sum(s.replace('.','')==digits for s in strings)
            if exact or (point is not None and agree>=2):
                groups[item.text].append((view,exact,agree,item,point))

    ranked=[]
    for word,rows in groups.items():
        # Repeated thresholds in the same window do not count as separate camera views.
        votes={}
        for obs in rows:
            i,exact,agree,item,point=obs
            if i not in votes or (exact,agree,item.votes)>(votes[i][1],votes[i][2],votes[i][3].votes):
                votes[i]=obs
        views=list(votes.values())
        exact=sum(ob[1] for ob in views)
        agree=sum(ob[2] for ob in views)
        best=max(views,key=lambda ob:(ob[1],ob[2],ob[3].votes))
        native_witness=False
        if best[4] is not None and len(views)>=2:
            xy=glass_pixel(best[3],best[4])
            cap=np.linalg.norm(best[3].quad[3]-best[3].quad[0])*np.median(best[3].cells[:,3])/best[3].size[1]
            native_witness=sum(ob[4] is not None and np.linalg.norm(glass_pixel(ob[3],ob[4])-xy)<.12*cap
                               for ob in views)>=2
        # A leading point can vanish at CTC resolution. Two registered, native-scale
        # observations and agreement on every digit can then establish its position.
        if not (best[1]>=2 or (len(views)>=2 and exact>=2) or
                (native_witness and agree>=6 and
                 word.replace('.','')==old.replace('.',''))):
            continue
        score=2*min(6,exact)+.48*min(10,agree)+min(3,len(views))+.3*best[3].votes
        ranked.append((score,best[3],best[4]))
    ranked.sort(key=lambda v:-v[0])
    if not ranked or (len(ranked)>1 and ranked[0][0]-ranked[1][0]<2.5):
        return None,None
    _,item,point=ranked[0]
    a=np.asarray(row_location(item,gray.shape))
    b=np.asarray(previous['bbox'])
    overlap=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    if item.text==old or np.prod(overlap)<.45*min(np.prod(a[2:]-a[:2]),np.prod(b[2:]-b[:2])):
        return None,None
    return item,point
