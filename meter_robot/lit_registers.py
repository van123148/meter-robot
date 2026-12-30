"""Photometry for aligned, coloured, self-luminous numerical registers."""
import cv2
import numpy as np

from .unit_print import letter
from .led_panel import aligned_rows


def channels(small):
    b,g,r=cv2.split(small)
    # Score emission relative to its local colour background. Yellow/green
    # phosphors can have substantial red, but very little blue.
    return ((r,cv2.subtract(r,cv2.max(g,b))),
            (g,cv2.min(cv2.subtract(g,b),cv2.subtract(g,cv2.addWeighted(r,.5,b,.5,0)))))


def locate(image):
    h,w=image.shape[:2]
    scale=min(1.,1440/max(h,w))
    small=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)if scale<1 else image
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    windows=[]
    for mode,(peak,sat)in enumerate(channels(small)):
        mask=np.uint8((peak>55)&(sat>22))
        if cv2.countNonZero(mask)<115 or mask.mean()>.18:continue
        candidates=[]
        for k in (5,9,15,23,35):
            closed=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
            _,_,stats,_=cv2.connectedComponentsWithStats(closed)
            for x,y,dx,dy,size in stats[1:]:
                if (dy<13 or size<91 or dy>.36*min(gray.shape) or not 1.36<dx/dy<5.8 or
                    not .17*dy<k<.52*dy):continue
                pad=round(.23*dy)
                if min(x,y,gray.shape[1]-x-dx,gray.shape[0]-y-dy)<pad:continue
                fg=mask[y:y+dy,x:x+dx].astype(bool)
                if not .105<fg.mean()<.67:continue
                if np.percentile(gray[y:y+dy,x:x+dx][~fg],64)>87:continue
                edge=mask[y-pad:y+dy+pad,x-pad:x+dx+pad].copy()
                edge[pad-1:pad+dy+1,pad-1:pad+dx+1]=0
                if edge.sum()>.045*dx*dy:continue
                # Avoid single logos and connecting leads.
                if np.mean(fg.sum(1)>.03*dx)<.84 or np.mean(fg.any(0))<.45:continue
                row=np.array([x,y,x+dx,y+dy],float)/scale
                if any(np.all(np.abs(row-t)<.18*dy/scale)for t in candidates):continue
                candidates.append(row)
                if len(candidates)>32:return []
        for row in sorted(candidates,key=lambda r:r[0]-r[2]):
            center=(row[:2]+row[2:])*.5
            if any(np.all(center>=b[:2]) and np.all(center<=b[2:])for b,_ in windows):continue
            windows.append((row,mode))
    banks=aligned_rows(windows)
    return banks if len(banks)<=8 else []


def header(image,row):
    """Read a separate unit glyph centred above a register. Never map colour to unit."""
    l,t,r,b=row
    h=b-t
    x,y=np.maximum(0,np.floor([l,t-.79*h])).astype(int)
    tile=image[y:max(0,int(t-.035*h)),x:int(r)]
    if tile.size==0 or min(tile.shape[:2])<7:return
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    gray=cv2.max(gray,cv2.max(tile[:,:,0],tile[:,:,1]))
    lo,hi=np.percentile(gray,[32,99.1])
    if hi-lo<43:return
    possibilities=[]
    for k in (.27,.39,.51,.63,.75):
        mask=np.uint8(gray>lo+k*(hi-lo))
        _,ids,stats,_=cv2.connectedComponentsWithStats(mask)
        for j,(xx,yy,dx,dy,area)in enumerate(stats[1:],1):
            if (dy<6 or not .15*h<dy<.54*h or not .42*dy<dx<1.29*dy or
                abs(x+xx+.5*dx-(l+r)*.5)>.25*h or area<.13*dx*dy):continue
            glyph=ids[yy:yy+dy,xx:xx+dx]==j
            ch,score,gap=letter(glyph)
            if ch not in ('V','A') or score<.69 or gap<.044:continue
            # A neighbouring glyph can be a prefix or part of a word.
            if any(p!=j and ww*hh>=.045*dy*dy and hh>=.28*dy and
                 abs(x1+.5*ww-xx-.5*dx)<2.35*dy and abs(y1+.5*hh-yy-.5*dy)<.72*dy
                 for p,(x1,y1,ww,hh,_)in enumerate(stats[1:],1)):continue
            box=(np.array([x+xx,y+yy,x+xx+dx,y+yy+dy])/np.tile(image.shape[1::-1],2)).tolist()
            possibilities.append((ch,score,box))
    if len(possibilities)<3 or len({v[0]for v in possibilities})!=1:return
    ch,score,box=max(possibilities,key=lambda z:z[1])
    if score<.756:return
    return ch,box,dict(reads=len(possibilities),score=round(score,4))


def read(image,net,expired):
    bank=locate(image)
    if not bank or expired():return []
    rows=[]
    for mode in (0,1):
        windows=[(r,r)for r,m in bank if m==mode]
        if not windows:continue
        view=image if mode==0 else cv2.merge((image[:,:,0],image[:,:,2],image[:,:,1]))
        # This network is trained on red emitters; present other bands in
        # its red channel without altering the location or individual pixels.
        regs=net.read(view,windows)
        for q,(r,_)in zip(regs,windows):
            if q.get('value')is None or expired():continue
            info=header(image,r)
            if info:
                q.update(unit=info[0],unit_bbox=info[1],unit_checks=info[2],
                         unit_evidence="individual_display_header")
            rows.append(q)
    return rows if len(rows)>=2 and sum(bool(r.get('unit'))for r in rows)>=2 else []
