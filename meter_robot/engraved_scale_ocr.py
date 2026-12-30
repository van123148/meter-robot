"""Read a numbered scale ribbon using character probabilities and the observed graduation pitch."""
import cv2
import numpy as np

def pack(ink):
    h,w=ink.shape
    fac=min(25/h,63/w)
    m=cv2.resize(ink,(max(1,round(w*fac)),max(1,round(h*fac))),interpolation=cv2.INTER_CUBIC)
    out=np.zeros((32,68),np.uint8);h,w=m.shape;dx=(68-w)//2;dy=(32-h)//2;out[dy:dy+h,dx:dx+w]=m
    return out

def boxes(g):
    ink=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_RECT,(27,17)))
    out={}
    for lo,hi in ((26,83),(110,161)):
        for thr in (11,17,24,32):
            b=cv2.morphologyEx(np.uint8(ink[lo:hi]>thr),cv2.MORPH_CLOSE,np.ones((3,7),np.uint8))
            for x,y,w,h,n in cv2.connectedComponentsWithStats(b)[2][1:]:
                if not (8<=h<=28 and .26*h<w<3.3*h and n>.20*h*w and 1<y and y+h<hi-lo-1):continue
                rect=tuple(map(int,[x,y+lo,x+w,y+h+lo]));out.setdefault((round((x+w*.5)/7),round((y+lo+h*.5)/6)),[]).append(rect)
    return [tuple(np.median(v,axis=0).astype(int)) for v in out.values()]

def emissions(net,g):
    import torch
    patches=[];items=boxes(g)
    if len(items)>100:return []
    for j,(l,t,r,b) in enumerate(items):
        for k in (1,3):
            tile=g[max(0,t-k):b+k,max(0,l-k):r+k].astype('f')
            for ink in (np.percentile(tile,90)-tile,cv2.morphologyEx(tile,cv2.MORPH_BLACKHAT,np.ones((19,23),np.uint8))):
                lo,hi=np.percentile(ink,[7,95])
                if hi-lo>=6:patches.append((j,pack(np.uint8(((ink-lo)*255/(hi-lo)).clip(0,255)))))
    if not patches:return []
    with torch.inference_mode():
        probs=net(torch.from_numpy(np.stack([a for _,a in patches]))).softmax(2).numpy()
    acc={}
    for (j,_),pr in zip(patches,probs):acc.setdefault(j,[]).append(pr)
    seq=np.full((1000,3),10)
    for n in range(1000):seq[n,:len(str(n))]=list(map(int,str(n)))
    found=[]
    for j,p in acc.items():
        l,t,r,b=map(float,items[j]);avg=np.mean(p,axis=0)
        prob=avg[np.arange(3),seq].prod(1)
        found.append(((l+r)/2,(t+b)/2,l,r,prob))
    return found

def sequences(g,peaks,xneedle):
    found=[]
    for i,first in enumerate(peaks):
        x0,y0,_,_,p0=first;starts=np.flatnonzero(p0>.29)
        if not len(starts):continue
        for last in peaks:
            x1,y1,_,_,p1=last
            if y1<30 or x0>xneedle or x1<xneedle or abs(y0-y1)>13 or x1-x0<90:continue
            ends=np.flatnonzero(p1>.18)
            for n0 in starts:
                for n1 in ends:
                    if n1<=n0:continue
                    for gap in range(1,8):
                        if (n1-n0)%gap:continue
                        pitch=(x1-x0)/gap;step=(n1-n0)//gap
                        if not 40<pitch<320:continue
                        match={}
                        for x,y,l,r,prob in peaks:
                            k=round((x-x0)/pitch);d=abs(x-x0-k*pitch)
                            val=n0+k*step
                            if (abs(y-y0)>14 or d>.095*pitch or not 0<=val<len(prob) or prob[val]<.038
                                or prob[val]<prob.max()*.052):continue
                            s=float(prob[val]**.40 * max(.4,1-d/pitch*3.5))
                            if k not in match or match[k][0]<s:match[k]=(s,x,y,int(val),float(prob[val]))
                        if len(match)<4 or sum(t[4]>.30 for t in match.values())<2:continue
                        chosen=sorted(match.values(),key=lambda t:t[1]);mark_x=np.array([t[1] for t in chosen])
                        if np.ptp(mark_x)<2.8*pitch or xneedle<=mark_x[0] or xneedle>=mark_x[-1]:continue
                        # Look for a repeated row of real graduations beneath the printed labels.
                        top=int(np.median([t[2] for t in chosen]));ribbon=g[min(len(g),top+13):min(len(g),top+42)]
                        if len(ribbon)<12:continue
                        ink=np.mean(cv2.morphologyEx(ribbon,cv2.MORPH_BLACKHAT,np.ones((3,13),np.uint8)),axis=0)
                        left,right=max(1,int(mark_x[0]-3)),min(len(ink)-2,int(mark_x[-1]+3))
                        threshold=max(3.,np.percentile(ink[left:right],57))
                        maxima=[t for t in range(left,right) if ink[t]==max(ink[max(0,t-4):t+5]) and ink[t]>threshold]
                        if len(maxima)<10:continue
                        gaps=np.diff(maxima);gaps=gaps[gaps>4]
                        if len(gaps)<9:continue
                        minor=np.median(gaps);parts=round(pitch/minor)
                        if not 3<=parts<=20 or abs(pitch/minor-parts)>.44 or np.mean(abs(gaps-minor)<.32*minor)<.59:continue
                        vals=[t[3] for t in chosen];value=float(np.interp(xneedle,mark_x,vals))
                        found.append(dict(value=value,score=sum(t[0] for t in chosen),ticks=len(maxima),
                            marks=[(round(t[1],1),t[3],round(t[4],3)) for t in chosen],step=int(step),pitch=float(pitch)))
    found.sort(key=lambda a:-a['score'])
    return found


def read_face(image,box,ocr,model):
    from .sector_print import gradients,graduation_ring,needle_lines
    from .ring_needle import central_unit
    x,y,r,b=box
    features=gradients(image[y:b,x:r])
    if features is None:return None
    ring=graduation_ring(features,[],0)
    if ring is None:return None
    center,radius,ticks,_=ring
    if len(ticks)<18:return None
    gray=features[0]
    unit=central_unit(gray,center,radius,ocr)
    if unit not in ('V','A'):return None
    rays=needle_lines(*[features[k] for k in (0,1,3,2,4)],center,radius)
    if not rays or rays[0][0]<10:return None
    strength,_,tip,base=rays[0]
    if any(s>strength*.72 and np.linalg.norm(t-tip)>.065*radius for s,_,t,_ in rays[1:]):return None
    d=ticks-center
    angles=np.arctan2(d[:,0],-d[:,1])
    keep=abs(angles)<1.95
    if keep.sum()<16:return None
    indices=np.argsort(angles[keep]);angles=angles[keep][indices]
    lengths=np.linalg.norm(d[keep],axis=1)[indices]
    if not .5<np.ptp(angles)<3.8:return None
    phi=np.linspace(angles.min()-.13,angles.max()+.13,int(490*(np.ptp(angles)+.26)))
    samples=[]
    for a in np.arange(phi.min()-.1,phi.max()+.1,.065):
        near=abs(angles-a)<.088
        if near.any():samples.append((a,np.median(lengths[near])))
    ring_radius=np.interp(phi,*np.array(samples).T)
    radius_grid=np.linspace(1.30,.72,191)[:,None]*ring_radius
    xx=(center[0]+np.sin(phi)*radius_grid).astype('f')
    yy=(center[1]-np.cos(phi)*radius_grid).astype('f')
    strip=cv2.remap(gray,xx,yy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=239)
    ray_theta=np.arctan2(tip[0]-center[0],center[1]-tip[1])
    crossing=np.interp(ray_theta,phi,np.arange(len(phi)))
    findings=sequences(strip,emissions(model,strip),crossing)
    if not findings:return None
    winner=findings[0];value=winner['value'];step=winner['step']
    if any(z['score']>=.86*winner['score'] and abs(z['value']-value)>.19*step for z in findings[1:]):return None
    marks=winner['marks']
    left=max((m for m in marks if m[0]<=crossing and m[2]>.25),default=None)
    right=min((m for m in marks if m[0]>=crossing and m[2]>.25),default=None)
    if left is None or right is None:return None
    # Interpolate between the strongly recognized bounding legends. Other marks
    # verify their pitch, including around a numeral obscured by the actual shaft.
    value=float(np.interp(crossing,[left[0],right[0]],[left[1],right[1]]))
    size=np.array(image.shape[1::-1])
    def full(p):return ((box[:2]+p/gray.shape[1::-1]*(box[2:]-box[:2]))/size).tolist()
    return dict(kind='pointer',status='candidate',value=value,unit=unit,anchor_values=[left[1],right[1]],
                observed_scale_interval=[marks[0][1],marks[-1][1]],scale_values=[m[1] for m in marks],
                printed_label_probabilities=[float(m[2]) for m in marks],verified_tick_peaks=winner['ticks'],
                read_path='physical_ticks_and_printed_interval',pivot_kind='visible_needle_base',
                pivot_xy_normalized=full(base),tip_xy_normalized=full(tip),bbox=(box/np.tile(size,2)).tolist(),
                confidence=None,experimental=True,estimate_only=True,acceptance_passed=False,alarm=None)
