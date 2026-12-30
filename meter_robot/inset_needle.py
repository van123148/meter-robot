"""Measure the exposed portion of a thin needle inside a printed fan window."""
import cv2
import numpy as np

from .painted_arc import (arc_strip, painted_arcs, printed_numbers, scale_track,
                          fill_gaps, tick_track)


def inset_arc(photo):
    h,w=photo.shape[:2]
    hsv=cv2.cvtColor(photo,cv2.COLOR_BGR2HSV)
    bright=(hsv[:,:,1]<60)&(hsv[:,:,2]>122)
    k=max(7,round(.034*min(h,w))|1)
    regions=cv2.morphologyEx(bright.astype('B'),cv2.MORPH_CLOSE,np.ones((k,k),'B'))
    blue,green,red=cv2.split(cv2.GaussianBlur(photo,(3,3),0).astype('f'))
    # Olive housings can merge into conventional green-ink masks. Only count
    # distinct ink on an enclosed light insert, separating teal from yellow-green.
    teal=(green-red>14)&(blue-red>7)
    ruby=(red-green>13)&(red-blue>9)
    if min(teal.sum(),ruby.sum())<.00085*h*w:
        return None
    arcs=[]
    contours=cv2.findContours(regions,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    for c in sorted(contours,key=cv2.contourArea,reverse=True)[:5]:
        _,_,width,height=cv2.boundingRect(c)
        if not .018*h*w<cv2.contourArea(c)<.7*h*w or not 1.25<width/height<4.8:continue
        mask=cv2.drawContours(np.zeros((h,w),'B'),[cv2.convexHull(c)],-1,1,-1).astype(bool)
        arcs.extend(painted_arcs(photo,(mask&teal,mask&ruby)))
    arcs.sort(key=lambda a:-a['score'])
    if not arcs or len(arcs)>1 and arcs[1]['score']>.86*arcs[0]['score']:
        return None
    return arcs[0]


def paper_shaft(strip,depth,arc):
    """A signed ridge with two light flanks must persist across the exposed paper below the band."""
    span=arc['hi']-arc['lo'];thick=arc['thickness']
    gray=cv2.GaussianBlur(cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY).astype('f'),(3,3),.75)
    hsv=cv2.cvtColor(strip,cv2.COLOR_BGR2HSV)
    paper=((hsv[:,:,1]<62)&(hsv[:,:,2]>114)).astype('f')
    width=strip.shape[1]
    distances=np.arange(max(3.,.86*thick),min(depth-2,.156*span),2,dtype='f')
    if len(distances)<9:return None
    slopes=np.linspace(-1.,1.,41,dtype='f')
    starts=np.arange(width,dtype='f')
    ys=np.broadcast_to(depth+distances[:,None],(len(distances),width)).astype('f')
    scores=[];ends=[]
    def remap(v,x):
        return cv2.remap(v,x.astype('f',copy=False),ys,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    for slope in slopes:
        px=starts+distances[:,None]*slope
        half=max(3.0,.019*span)
        center=remap(gray,px)
        valid=(remap(paper,px-half)>.8)&(remap(paper,px+half)>.8)&(remap(paper,px)>.6)
        # Only measure the continuous white segment. The bezel, the coloured
        # band and any graphics below the window cannot define the shaft.
        valid=np.logical_and.accumulate(valid,axis=0)
        n=valid.sum(0)
        strength=np.minimum(remap(gray,px-half)-center,remap(gray,px+half)-center)
        part=[]
        for a,b in ((0,1/3),(1/3,2/3),(2/3,1.)):
            idx=(np.arange(len(distances))[:,None]>=n*a)&(np.arange(len(distances))[:,None]<n*b)&valid
            part.append(np.sum(np.clip(strength,-10,65)*idx,axis=0)/np.maximum(1,idx.sum(0)))
        partial=np.array(part)
        score=.65*partial.min(0)+.35*partial.mean(0)
        score[(n<max(8,.048*span/2))|(partial.min(0)<3.0)]=0
        scores.append(score);ends.append(n)
    scores=np.asarray(scores);i,j=np.unravel_index(np.argmax(scores),scores.shape)
    peak=float(scores[i,j])
    far=abs(starts-j)>max(8,.032*span)
    runner=float(scores[:,far].max(initial=0))
    if peak<6.0 or peak<1.52*max(1.,runner):return None
    n=ends[i][j]
    return dict(s=float(j),slope=float(slopes[i]),start=float(distances[0]),end=float(distances[n-1]),
                contrast=peak,runner=runner)


def band_profiles(strip,depth,thickness):
    """Measure black strokes inside the ink; the borders of the coloured band are excluded."""
    gray=cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY).astype('f')
    cols=np.arange(gray.shape[1],dtype='f')[None,:]
    dy=np.linspace(-.25,.25,13,dtype='f')[:,None]*np.float32(thickness)
    ys=np.broadcast_to(depth+dy,(len(dy),gray.shape[1])).astype('f')
    slopes=np.arange(-.72,.76,.09,dtype='f')
    width=np.float32(max(2.,.21*thickness))
    full=[];inner=[]
    for slope in slopes:
        xs=(cols+dy*slope).astype('f')
        line=cv2.remap(gray,xs,ys,cv2.INTER_LINEAR)
        left=cv2.remap(gray,xs-width,ys,cv2.INTER_LINEAR)
        right=cv2.remap(gray,xs+width,ys,cv2.INTER_LINEAR)
        strength=np.minimum(left-line,right-line)
        noise=cv2.GaussianBlur(abs(strength),(0,0),10,1)
        ink=strength/np.maximum(1.3,noise)
        full.append(np.median(ink,axis=0));inner.append(np.median(ink[len(dy)//2:],axis=0))
    return np.asarray(full),np.asarray(inner),slopes


def stroke_near(signal,position,pitch):
    """Find a physical dark graduation near the proposed position, with light flanks."""
    k=round(position)
    window=max(1,round(.23*pitch))
    flank=max(2,round(.40*pitch))
    if k-window-flank<0 or k+window+flank>=len(signal):
        return None
    peak=k-window+int(np.argmax(signal[k-window:k+window+1]))
    if signal[peak]<max(signal[peak-1],signal[peak+1]):return None
    left=signal[peak-flank:peak].min()
    right=signal[peak+1:peak+flank+1].min()
    if signal[peak]>=.30 and signal[peak]-max(left,right)>=.24:
        return peak
    return None


def confirmed_grid(views,left,right):
    """Count strokes at the same positions in two of three views, rejecting unexplained marks."""
    choices=[]
    for divisions in range(4,min(12,(right-left)//6)+1):
        pitch=(right-left)/divisions
        grid=[left]
        for q in np.linspace(left,right,divisions+1)[1:-1]:
            hits=[p for v in views if (p:=stroke_near(v,q,pitch)) is not None]
            if len(hits)<2 or np.ptp(hits)>.35*pitch:break
            grid.append(round(float(np.median(hits))))
        if len(grid)!=divisions:continue
        grid.append(right)
        if max(abs(np.diff(grid)/pitch-1))>.30:continue
        # When a wrong divisor skips every second real graduation, the skipped
        # strokes recur between the proposed ticks in multiple parts of the band.
        centres=(np.array(grid[:-1])+grid[1:])*.5
        unexplained=sum(sum(stroke_near(v,q,.56*pitch) is not None for v in views)>=2 for q in centres)
        if unexplained<.40*divisions:
            choices.append(grid)
    return choices[0] if len(choices)==1 else None


def neighbouring_grid(profiles,ticks,s):
    pos=np.array([m['tick'] for m in ticks]);vals=np.array([m['v'] for m in ticks])
    if np.any(np.diff(pos)<9) or not (np.all(np.diff(vals)>0) or np.all(np.diff(vals)<0)):
        return None
    i=int(np.clip(np.searchsorted(pos,s)-1,0,len(pos)-2))
    a,b=map(int,pos[i:i+2])
    full,inside,_=profiles
    views=[full.max(0),np.quantile(full,.73,axis=0),inside.max(0)]
    grid=confirmed_grid(views,a,b)
    if not grid:return None
    pitch=(b-a)/(len(grid)-1)
    step=(vals[i+1]-vals[i])/(len(grid)-1)
    points=list(grid);levels=list(np.linspace(vals[i],vals[i+1],len(grid)))
    # Outside the first or last printed numeral, require independently visible
    # subdivisions. Only walk as far as one labelled interval; never assume zero.
    direction=-1 if s<a else 1
    if s<a or s>b:
        other=i+1 if s<a else i-1
        if other<0 or other+1>=len(pos):return None
        delta=(vals[other+1]-vals[other])/step
        count=round(delta)
        if not 4<=count<=12 or not np.isclose(count,delta):return None
        other_pitch=(pos[other+1]-pos[other])/count
        if abs(other_pitch/pitch-1)>.21:return None
        signal=views[1]
        # A colour transition can hide one stroke in the corroborating
        # interval. Both strokes immediately enclosing the needle stay mandatory.
        projected=np.linspace(pos[other],pos[other+1],count+1)[1:-1]
        if sum(stroke_near(signal,q,other_pitch) is not None for q in projected)<max(3,count-2):
            return None
        for _ in range(len(grid)-1):
            edge=0 if direction<0 else -1
            peak=stroke_near(signal,points[edge]+direction*pitch,pitch)
            if peak is None:break
            val=levels[edge]+direction*step
            if direction<0:
                points.insert(0,peak);levels.insert(0,val)
            else:
                points.append(peak);levels.append(val)
            if points[0]<=s<=points[-1]:break
    if not points[0]<=s<=points[-1]:return None
    j=int(np.clip(np.searchsorted(points,s)-1,0,len(points)-2))
    return float(np.interp(s,points,levels)),points[j:j+2],levels[j:j+2]


def inset_read(photo,ocr,prior):
    arc=inset_arc(photo)
    if arc is None:return None
    strip,curve,normal,depth=arc_strip(photo,arc)
    shaft=paper_shaft(strip,depth,arc)
    if shaft is None:return None
    words=printed_numbers(strip,depth,arc,ocr)
    marks=scale_track(words,arc['hi']-arc['lo'])
    if len(marks)<4:return None
    profiles=band_profiles(strip,depth,arc['thickness'])
    ticks=tick_track(profiles,depth,fill_gaps(strip,depth,marks,ocr))
    if len(ticks)<4:return None
    s=shaft['s'];pair=neighbouring_grid(profiles,ticks,s)
    if pair is None:return None
    value,indices,bounds=pair
    depths=np.array([shaft['end'],shaft['start'],0.])
    indices_on_ray=np.rint(s+depths*shaft['slope']).astype(int)
    if np.any(indices_on_ray<0) or np.any(indices_on_ray>=len(curve)):return None
    base,visible_end,crossing=curve[indices_on_ray]-depths[:,None]*normal[indices_on_ray]
    from .painted_arc import end_unit
    unit=end_unit(photo,curve,arc,ticks,ocr)
    if unit and prior.get('observed_unit') not in (None,unit):
        unit=None
    vs=[float(m['v']) for m in ticks]
    return dict(value=value,unit=unit,axis=[base,crossing],visible_segment=[base,visible_end],
                bounds=bounds,xy=curve[indices],printed=vs,scale_range=[min(vs),max(vs)],
                method='exposed_needle_on_paper',pivot_kind='visible_needle_base',
                shaft_contrast=shaft['contrast'],alternative_contrast=shaft['runner'])
