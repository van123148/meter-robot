"""Read a round analog thermometer from visible units, printed numbers and a long pointer."""
import re
from itertools import combinations
from pathlib import Path
import cv2
import numpy as np

def faces(image):
    h,w=image.shape[:2]
    shrink=min(1,940/max(w,h))
    small=cv2.resize(image,None,fx=shrink,fy=shrink,interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),1.1),40,110)
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    circles=[]
    for hull in contours:
        if len(hull)<90:continue
        (cx,cy),(a,b),tilt=cv2.fitEllipse(hull)
        if a<.09*min(small.shape[:2]) or a/b<.64 or b>min(small.shape[:2])*1.15:continue
        area=cv2.contourArea(hull)
        if not .81<area/(np.pi*.25*a*b)<1.12:continue
        rad=np.deg2rad(tilt)
        rot=np.array([[np.cos(rad),-np.sin(rad)],[np.sin(rad),np.cos(rad)]])
        coord=(hull[:,0,:]-[cx,cy])@rot/np.array([a/2,b/2])
        if np.quantile(abs(np.linalg.norm(coord,axis=1)-1),.85)>.058:continue
        circles.append((area,np.array([cx,cy])/shrink,a/shrink,b/shrink,tilt))
    side=min(gray.shape)
    found=cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,1.2,side*.12,param1=90,param2=48,
                           minRadius=round(side*.09),maxRadius=round(side*.55))
    for cx,cy,r in ([] if found is None else found[0][:5]):
        circles.append((np.pi*r*r,np.array([cx,cy])/shrink,2*r/shrink,2*r/shrink,0.))
    supported=[]
    dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,3)
    rays=np.linspace(0,np.pi*2,96,endpoint=False)
    for _,c,a,b,tilt in circles:
        rad=np.deg2rad(tilt)
        rot=np.array([[np.cos(rad),-np.sin(rad)],[np.sin(rad),np.cos(rad)]])
        ring=(np.c_[np.cos(rays)*a*.5,np.sin(rays)*b*.5]@rot.T+c)*shrink
        x,y=np.rint(ring).astype(int).T
        inside=(x>=0)&(x<gray.shape[1])&(y>=0)&(y<gray.shape[0])
        if not np.all(inside):continue
        support=np.mean(dist[y,x]<max(2,a*shrink*.012))
        if support>.72:supported.append((support*(a*b)**.13,c,a,b,tilt))
    selected=[]
    for _,c,a,b,angle in sorted(supported,key=lambda v:-v[0]):
        if any(np.linalg.norm(c-cc)<.17*min(a,aa) for cc,aa in selected):continue
        rad=np.deg2rad(angle)
        rotation=np.array([[np.cos(rad),-np.sin(rad)],[np.sin(rad),np.cos(rad)]])
        trans=rotation@np.diag([500/a,500/b])@rotation.T
        mat=np.column_stack((trans,[280,280]-trans@c))
        selected.append((c,a))
        yield cv2.warpAffine(image,mat,(560,560),flags=cv2.INTER_LINEAR),mat
        if len(selected)>=3:break

def degree_symbol(gray,box):
    # A small closed ring at the upper left of a clearly recognized C or F.
    pts=np.asarray(box).astype(int)
    l,t=pts.min(axis=0);r,b=pts.max(axis=0);h=b-t
    x=max(0,int(l-.55*h));y=max(0,int(t-.3*h))
    crop=gray[y:b,x:r]
    if crop.size<20:return False
    # Local background compensates a needle or bezel entering one corner of the box.
    local=cv2.GaussianBlur(crop,(0,0),max(2,h*.12))
    darkness=local.astype(float)-crop
    mask=np.uint8(darkness>max(2.,np.percentile(darkness,69)))*255
    curves,hier=cv2.findContours(mask,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
    pieces=[cv2.boundingRect(line) for i,line in enumerate(curves) if hier[0][i][3]<0]
    for sx,sy,sw,sh in pieces:
        if not (.07*h<sw<.43*h and .07*h<sh<.46*h and .60<sw/sh<1.5):continue
        for lx,ly,lw,lh in pieces:
            if (lh>.47*h and lx>sx+.55*sw and lx<sx+sw+.27*h and
                sy+.5*sh<ly+.36*lh and sy<ly+.10*lh and ly-lh*.30<sy and .3<lw/lh<1.3):
                return True
    for i,line in enumerate(curves):
        px,py,ww,hh=cv2.boundingRect(line)
        if hier[0][i][2]<0:continue
        if not (.09*h<ww<.50*h and .09*h<hh<.49*h and .55<ww/hh<1.65):continue
        if y+py+.5*hh<t+.55*h and x+px+.5*ww<l+.44*(r-l):return True
    return False

def needle(gray):
    # Seed the pivot from the dark circular spindle near the rectified face center.
    sub=cv2.GaussianBlur(gray[220:340,220:340],(3,3),.9)
    hubs=cv2.HoughCircles(sub,cv2.HOUGH_GRADIENT,1,7,param1=80,param2=17,minRadius=5,maxRadius=30)
    _,ink=cv2.threshold(sub,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    dist=cv2.distanceTransform(ink,cv2.DIST_L2,5)
    yy,xx=np.indices(sub.shape)
    score=dist*np.exp(-((xx-60)**2+(yy-60)**2)/900)
    y,x=np.unravel_index(np.argmax(score),score.shape)
    hubs=[] if hubs is None else list(hubs[0])
    if dist[y,x]>=4:hubs.append(np.array([x,y,dist[y,x]]))
    if not hubs:return None
    options=[]
    theta=np.arange(720)*np.pi/360
    radius=np.arange(45,189,2)
    for hx,hy,rr in sorted(hubs,key=lambda h:np.linalg.norm(h[:2]-[60,60]))[:5]:
        cx,cy=hx+220,hy+220
        if np.hypot(cx-280,cy-280)>24:continue
        x=np.float32(cx+np.cos(theta)[:,None]*radius)
        y=np.float32(cy+np.sin(theta)[:,None]*radius)
        pix=cv2.remap(gray,x,y,cv2.INTER_LINEAR).astype(float)
        flank=np.minimum(np.roll(pix,23,axis=0),np.roll(pix,-23,axis=0))
        delta=flank-pix
        signal=np.minimum(np.quantile(delta[:,:35],.39,axis=1),np.quantile(delta[:,35:],.39,axis=1))
        idx=int(np.argmax(signal)); angle=theta[idx]
        far=signal.copy();far[abs((theta-angle+np.pi)%(2*np.pi)-np.pi)<.12]=-999
        if signal[idx]<11 or signal[idx]<1.18*max(1,far.max()):continue
        options.append((signal[idx],cx,cy,angle))
    if not options:return None
    return max(options)

def read_face(face,ocr):
    gray=cv2.cvtColor(face,cv2.COLOR_BGR2GRAY)
    hit=needle(gray)
    if hit is None:return None
    score,cx,cy,theta=hit
    tokens=ocr.readtext(face,detail=1,text_threshold=.42,low_text=.25,mag_ratio=1.25,
                        paragraph=False,width_ths=.20,height_ths=.35)
    marks=[]
    units=set()
    for box,word,conf in tokens:
        xy=np.mean(box,axis=0)-[cx,cy]
        rad=np.linalg.norm(xy)
        w=word.strip().replace("℃","°C").replace("℉","°F")
        if w in ('°C','°F','ºC','ºF','C','F','oC','oF',"'C","'F") and rad<155 and conf>.23:
            if "°" in w or "º" in w or degree_symbol(gray,box):units.add("°"+w[-1])
        if 85<rad<222 and re.fullmatch(r"-?\d{1,3}",w) and conf>.55:
            marks.append((int(w),float(np.arctan2(xy[1],xy[0])),float(rad)))
    if len(units)!=1 or not 3<=len(marks)<=13:return None
    options=[]
    for count in range(len(marks),2,-1):
        for group in combinations(sorted(marks),count):
            vals,ang,rad=np.array(group).T
            step=np.diff(vals)
            if min(step)<=0 or np.ptp(rad)>36:continue
            slope=np.diff(np.unwrap(ang))/step
            if min(slope)<=0 or max(slope)>1.22*min(slope):continue
            theta0=np.unwrap(ang)
            tip=theta0[0]+(theta-theta0[0])%(2*np.pi)
            if not theta0[0]<=tip<=theta0[-1] or theta0[-1]-theta0[0]>5.85:continue
            spacing=step.min()
            if max(abs(step/spacing-np.rint(step/spacing)))>.025:continue
            val=float(np.interp(tip,theta0,vals))
            options.append((val,vals.tolist(),spacing))
        if options:break
    if not options:return None
    if np.ptp([r[0] for r in options])>.08*options[0][2]:return None
    value,values,_=options[0]
    return dict(value=round(value,2),unit=units.pop(),anchors=values,ink=round(float(score),2),
                hub=[float(cx),float(cy)],angle=float(theta))

def read_dial_temperature(image,ocr):
    hits=[]
    for face,mat in faces(image):
        hit=read_face(face,ocr)
        if hit is not None:
            hit["face_to_original"]=cv2.invertAffineTransform(mat).tolist()
            hits.append(hit)
    return hits[0] if len(hits)==1 else None


class DialTemperatureReader:
    """Read one temperature dial per frame using locally installed OCR weights."""

    def __init__(self,gpu=False,local=None):
        from .offline import OfflineReader
        self.local=local if local is not None else OfflineReader(gpu=gpu)

    def read(self,path,kind="pointer"):
        frame=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Cannot decode temperature gauge photo")
        return self.read_frame(frame)

    def read_frame(self,frame):
        result=read_dial_temperature(frame,self.local.ocr)
        base=dict(kind="pointer",confidence=None,experimental=True,acceptance_passed=False,alarm=None)
        if result is None:
            return dict(base,status="unreadable",value=None,unit=None,reason="ambiguous_temperature_dial")
        transform=np.array(result["face_to_original"])
        corners=np.array([[30,30],[30,530],[530,30],[530,530]])
        original=corners@transform[:,:2].T+transform[:,2]
        lo=original.min(axis=0)/frame.shape[1::-1]
        hi=original.max(axis=0)/frame.shape[1::-1]
        marks=result["anchors"]
        return dict(base,status="candidate",value=result["value"],unit=result["unit"],
                    read_path="round_temperature_printed_scale",anchor_values=marks,
                    observed_scale_interval=[min(marks),max(marks)],evidence_count=len(marks),
                    bbox=np.clip(np.r_[lo,hi],0,1).tolist())
