"""Distinguish a prefix from a needle passing alongside the unit symbol."""
import cv2
import numpy as np


def inspect(image, p, bounds, diagnostic=None):
    info = p.get("graduation_evidence") or {}
    if not info.get("visible_shaft_start") or not p.get("tip_xy_normalized"):
        return
    wh = np.array(image.shape[1::-1])
    s, t = np.array([info["visible_shaft_start"], p["tip_xy_normalized"]])*wh
    x,y,r,b = np.array(bounds)*np.tile(wh,2)
    h,w=b-y,r-x
    if h<7 or not 1.05<w/h<2.8 or abs(t[1]-s[1])<1.8*h or info.get("shaft_support",0)<.61:return
    # The visible part of the needle, not the virtual line through the pivot.
    lo,hi=sorted((t[1],s[1]))
    if lo>y-.18*h or hi<b+.18*h:return
    slope=(t[0]-s[0])/(t[1]-s[1])
    mid=s[0]+slope*((y+b)/2-s[1])
    if abs(slope)>.68 or not .065<(mid-x)/w<.395:return
    u=np.linspace(-.16,1.06,119)
    v=np.linspace(-.56,1.56,109)
    pos=np.float32(np.stack(np.meshgrid(x+w*u,y+h*v),axis=-1))
    if (pos<0).any() or np.any(pos>=wh-1):return
    # Work on a light face and require a visibly black shaft.
    patch=cv2.remap(image,pos,None,cv2.INTER_CUBIC)
    plane=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
    dark,light=np.percentile(plane,[4,78])
    if light<110 or light-dark<27:return
    offset=u[None,:]*w+x-mid-(v[:,None]-.5)*slope*h
    along=(np.abs(offset)<.16*h)
    ends=(v<-.11)|(v>1.11)
    if np.median(np.min(np.where(along,plane,255),axis=1)[ends])>light-.38*(light-dark):return
    ink=plane<light-.45*(light-dark)
    left=u<.497
    near=(v>.04)&(v<.96)
    if diagnostic is not None:
        diagnostic.update(slope=round(slope,2),fraction=round((mid-x)/w,2),
            miniv=int(ink[near,:][:,left].sum(1).min()),std=round(float(ink[near,:][:,left].sum(1).std()),2),
            cnt=int(ink[near,:][:,left].sum()),patch=np.array(plane))
    open_line=ink & left
    count=open_line.sum(1)
    observed=(open_line & (abs(offset)<.24*h)).any(axis=1)
    if np.mean(observed[ends])<.69 or np.mean(observed[near])<.88:return
    if (open_line & (abs(offset)>.39*h))[near].sum()>.018*open_line[near].size:return
    if np.median(count[near])<1.45*max(1,np.median(count[ends])):return
    if np.mean(ink[near,:][:,(u>.45)&(u<.535)])>.09:return
    return dict(shaft_across_prefix=True,shaft_offset=round(float((mid-x)/w),4),continuity=round(float(np.mean(observed)),4))


def resolve(image,p,visible,groups,folder=None,expired=lambda:False):
    """Confirm the bare letter separately. If uncertain, withhold just the unit."""
    unit,box,detail=visible
    if len(unit)!=2 or unit[-1] not in ('A','V'):return visible
    mark=inspect(image,p,box)
    if not mark:return visible
    wh=np.array(image.shape[1::-1])
    x,y,r,b=np.asarray(box)*np.tile(wh,2)
    h,w=b-y,r-x
    options=[]
    for group in groups:
        target=unit[-1]
        xy=group['xy']
        dx,dy=(xy-[x,y])/[w,h]
        if not .60<dx<.91 or not .29<dy<.70:continue
        votes=group['mass']
        if votes[target]<.85*votes.total() or group['solid'][target]<3:continue
        if (group['joint'][target]<1.65 and group['direct'][target]<1.65):continue
        ax=group['axes']
        a,c=np.linalg.norm(ax,axis=1)
        if not (.59*h<c<1.58*h and .42<a/c<1.32 and a<.70*w):continue
        half=np.abs(ax).sum(axis=0)*.5
        bounds=np.r_[xy-half,xy+half]/np.tile(wh,2)
        if np.min(bounds)<0 or np.max(bounds)>1:continue
        options.append((target,bounds.tolist(),dict(mark,previous_candidate=unit,
            independent_votes=group['solid'][target],fraction=round(votes[target]/votes.total(),4))))
    if len(options)==1:return options[0]
    if options or folder is None or expired():return
    # On small photos the glyph detector can merge shaft and letter into
    # one box. Re-locate the single dark glyph to the right of the gap.
    from . import panel_lettering as letters
    w0,h0=104,64
    grid=np.float32(np.stack(np.meshgrid(np.linspace(x,r,w0),np.linspace(y-.3*h,b+.3*h,h0)),axis=-1))
    gray=cv2.cvtColor(cv2.remap(image,grid,None,cv2.INTER_CUBIC),cv2.COLOR_BGR2GRAY)
    lower,upper=np.percentile(gray,[3,81])
    if upper-lower<24:return
    shapes=[]
    for level in (.37,.52,.64):
        mask=np.uint8(gray<upper-(upper-lower)*level)
        mask[:,:w0//2]=0
        boxes=cv2.connectedComponentsWithStats(mask)[2][1:]
        good=[(u,v,u+dw,v+dh) for u,v,dw,dh,count in boxes
              if w0*.50<u and 0<v and u+dw<w0 and v+dh<h0
              and .13*w0<dw<.48*w0 and .36*h0<dh<.94*h0 and count>110]
        if len(good)==1:shapes.append(good[0])
    if len(shapes)<2 or np.max(np.ptp(shapes,axis=0))>9:return
    u,v,x2,y2=np.median(shapes,axis=0).astype(int)
    rect=np.r_[grid[v,u],grid[y2,x2]]
    tag=letters.pose(rect)
    votes=[letters.inspect(image,tag,folder,expired,wide)for wide in (False,True)]
    if any(not hit or hit['word']!=unit[-1] or hit['score']<.81 or hit['hits']<6 for hit in votes):return
    return unit[-1],(rect/np.tile(wh,2)).tolist(),dict(mark,previous_candidate=unit,
          letter_checks=votes,separated_contours=len(shapes))
