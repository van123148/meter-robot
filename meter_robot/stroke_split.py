"""Check whether a shaft crossing a printed 0 closes the middle of a false 8."""
import cv2
import numpy as np
from . import dial_landmarks as dl, panel_lettering as pl


def check(image,z,tip,tail,folder,expired,debug=None):
    u,v=z["axes"]
    width,height=np.linalg.norm(z['axes'],axis=1)
    if not 6.5<=height<=128 or not .29<width/height<1.13:return
    f=dl.direction(u)
    n=dl.ortho(f)
    shaft=dl.direction(tail-tip)
    if abs(shaft@f)<.93 or np.linalg.norm(tail-tip)<3*height:return
    if (z['xy']-tip)@shaft<.35*height:return
    if abs((z['xy']-tip)@dl.ortho(shaft))>.26*height:return
    # Deskew using the long observed shaft rather than the noisy text box.
    f=shaft*np.sign(shaft@f)
    n=dl.ortho(f)
    step=np.column_stack([f,n])*height/70.
    inv=np.column_stack((step,z['xy']-step@np.array([107.,80.])))
    tile=cv2.warpAffine(image,inv,(214,160),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=1)
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    if np.median(gray)<117:gray=255-gray
    dark,light=np.percentile(gray,[6,80])
    if light-dark<26:return
    if debug is not None:debug.update(patch=gray,dark=dark,light=light)
    level=light-.56*(light-dark)
    ink=gray<level
    n0=np.sign(shaft@f)
    across=ink[:,161:191]if n0>0 else ink[:,22:52]
    full=np.where(across.mean(1)>.76)[0]
    if len(full)<4 or np.ptp(full)>48 or not 58<np.mean(full)<102:return
    # Check that a horizontal segment continues past both sides of the digit
    # towards the measured spindle, with a thinner shaft ending near its tip.
    # The thinner portion near the letter can be narrower than the full
    # shaft. Pick the clearest visible two shoulders in the adjacent band.
    def boundary(center):
        best=0.
        pick=None
        for y in range(max(42,center-8),min(118,center+9)):
            strip=gray[y,75:138].astype(float)
            strength=np.mean(np.sort(strip[23:36])[-5:])-max(np.min(strip[9:23]),np.min(strip[36:50]))
            if strength>best:
                best=strength
                pick=y
        if best<12:return
        return pick
    upper=boundary(full[0])
    lower=boundary(full[-1])
    if upper is None or lower is None:return
    y0,y1=upper+2,lower-1
    if debug is not None:debug.update(y0=y0,y1=y1)
    if y0<44 or y1>112 or not 9<y1-y0<48:return
    crossed=ink[y0+3:y1-3].mean(0)>.42
    if debug is not None:debug.update(coverage=round(float(crossed[77:137].mean()),3))
    if crossed[77:137].mean()<.69:return
    fixed=gray.copy()
    for y in range(y0,y1):
        t=(y-y0+1)/(y1-y0+1)
        fixed[y]=np.uint8((1-t)*gray[y0-2].astype('f')+t*gray[y1+1].astype('f'))
    # Require the ellipse to close around one hole after excluding the beam.
    clip_left=max(22,round(107.-.5*70*width/height-3))
    clip_right=min(192,round(107.+.5*70*width/height+3))
    if n0>0:fixed[y0-8:y1+8,clip_right:]=int(light)
    else:fixed[y0-8:y1+8,:clip_left]=int(light)
    out=np.uint8(fixed<light-.47*(light-dark))
    cc,hier=cv2.findContours(out,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if debug is not None:debug.update(patch=np.hstack([gray,fixed,255-out*255]))
    if hier is None:return
    rects=[]
    for j,c in enumerate(cc):
        if hier[0,j,3]<0:continue
        x,y,w,h=cv2.boundingRect(c)
        if not 7<w<58 or not 22<h<85 or not .14<w/h<.91:continue
        if abs(x+w/2-107)>15 or abs(y+h/2-80)>15:continue
        if not .42<cv2.contourArea(c)/(w*h)<.96:continue
        x,y,w,h=cv2.boundingRect(cc[hier[0,j,3]])
        if .35<w/h<1.1 and 42<h<101:rects.append([x,y,x+w,y+h])
    if len(rects)!=1 or expired():return
    pose=pl.pose(rects[0])
    votes=[pl.inspect(fixed,pose,folder,expired,a)for a in (False,True)]
    if debug is not None:debug.update(rect=rects[0],read=votes)
    if all(z and z['word']=='0'and z['score']>.63 and z['hits']>=6 for z in votes):
        return dict(word="0",score=min(s["score"]for s in votes),views=8,hits=min(s["hits"]for s in votes),
                    strong=min(s["hits"]for s in votes),beam_width=round(float(y1-y0)/70,3),
                    continuation=round(float(crossed[77:137].mean()),3))
