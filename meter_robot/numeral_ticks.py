"""Use each printed numeral's nearby physical tick to calibrate an unseen sector photograph."""
from itertools import combinations
import cv2
import numpy as np

from .electrical_registration import band_shaft
from .electrical_scale import _electrical_unit
from .sector_print import scale_numbers,visible_unit


def tick_contrast(gray, centres, lengths, angles):
    normals=np.column_stack((-angles[:,1],angles[:,0]))
    axis=centres[:,None]+angles[:,None]*lengths[:,None,None]*np.linspace(-.38,.38,13)[None,:,None]
    def sample(shift):
        g=(axis+normals[:,None]*shift).astype('f')
        return cv2.remap(gray,g[:,:,0],g[:,:,1],cv2.INTER_LINEAR).astype('f')
    centre=np.minimum.reduce([sample(-1.),sample(0),sample(1.)])
    return np.median(np.minimum(sample(-4),sample(4))-centre,axis=1)


def tick_bank(c,lengths,dirs):
    normal=np.c_[-dirs[:,1],dirs[:,0]]
    rhs=np.sum(c*normal,axis=1)
    i,j=np.triu_indices(len(c),1)
    det=normal[i,0]*normal[j,1]-normal[i,1]*normal[j,0]
    good=abs(det)>.19
    i,j,det=i[good],j[good],det[good]
    x=(rhs[i]*normal[j,1]-rhs[j]*normal[i,1])/det
    y=(normal[i,0]*rhs[j]-normal[j,0]*rhs[i])/det
    valid=(x>-40)&(x<460)&(y>165)&(y<660)
    if valid.sum()<6:return []
    bins=np.rint(np.c_[x[valid],y[valid]]/10).astype(int)
    centres,n=np.unique(bins,return_counts=True,axis=0)
    top=centres[np.argsort(n)[-24:]]
    return top*10
def readable_letter(photo,tokens,unit):
    gray=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY);h,w=gray.shape
    mask=cv2.threshold(gray,0,1,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    for text,confidence,xy in tokens:
        if confidence<.76 or text.strip().upper()!=unit:continue
        at=np.asarray(xy)*[w,h]
        for x,y,ww,hh,area in stats[1:]:
            if not .025*h<hh<.29*h or not .32<ww/hh<1.28 or not .075<area/(ww*hh)<.72:continue
            if np.linalg.norm((np.array([x+ww/2,y+hh/2])-at)/[ww,hh])>.48:continue
            left=x-int(.90*hh)
            if left<0:continue
            patch=mask[y:y+hh,left:x]
            if patch.sum()>.044*hh**2:
                pieces=cv2.findContours(patch.copy(),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
                if not pieces:continue
                clean=True
                for contour in pieces:
                    rect=cv2.minAreaRect(contour);u,v=sorted(rect[1])
                    if cv2.contourArea(contour)>.025*hh**2 and (v<5.5*max(1,u) or u>.14*hh):
                        clean=False
                if not clean:continue
            return True
    return False


def match_ticks(centres, lengths, directions, pivot, labels):
    points=[]
    for value, location in labels:
        vector = location - pivot
        depth = np.linalg.norm(vector)
        if depth<50:
            continue
        radial=vector/depth
        delta=centres-location
        vertical=np.abs(delta@radial)
        sideways=np.abs(delta@[-radial[1],radial[0]])
        aligned=np.abs(directions@radial)
        radial_error=np.abs((centres-pivot)[:,0]*directions[:,1]-(centres-pivot)[:,1]*directions[:,0])
        mask=(vertical<69)&(sideways<26)&(aligned>.90)&(radial_error<26)&(np.linalg.norm(delta,axis=1)>12)
        if not mask.any():continue
        indices=np.flatnonzero(mask)
        # Long strokes identify principal marks. The numeral often sits a few
        # pixels to either side on a narrow printed face.
        merit=lengths[indices]-.71*sideways[indices]-.08*vertical[indices]-.42*radial_error[indices]
        order=indices[np.argsort(merit)[::-1]]
        chosen=order[0]
        if len(order)>1 and merit.max()<4:continue
        points.append((value,centres[chosen],directions[chosen],lengths[chosen],np.linalg.norm(centres[chosen]-pivot)))
    return points


def numeral_tick_fan(photo,tokens):
    size=400
    photo=cv2.resize(photo,(size,size))
    gray=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY)
    unit=_electrical_unit(tokens)
    if not unit or not (visible_unit(photo,tokens,unit[0]) or readable_letter(photo,tokens,unit[0])):return None
    labels=scale_numbers(tokens,np.array([size,size]))
    if len(labels)<3 or len(labels)>18:return None
    # The electrical sign must be explicit on a centre-zero bank.
    if any(w.strip() in ('+','−','-','–') and conf>.65 for w,conf,_ in tokens):return None
    segments=cv2.createLineSegmentDetector().detect(gray)[0]
    if segments is None:return None
    a=segments[:,0].reshape(-1,2,2)
    vec=a[:,1]-a[:,0];lengths=np.linalg.norm(vec,axis=1);c=a.mean(1)
    mask=(lengths>5)&(lengths<38)&(c[:,1]<size*.85)
    vec=vec[mask];lengths=lengths[mask];c=c[mask]
    if len(c)<12:return None
    dirs=vec/lengths[:,None]
    supported=tick_contrast(gray,c,lengths,dirs)>4.
    lengths,c,dirs=lengths[supported],c[supported],dirs[supported]
    if len(c)<10:return None
    answers=[]
    # The numeral baseline is at a different radius on endpoint legends.
    # Use plausible hubs to collect physical ticks, then intersect their lines.
    for center in tick_bank(c,lengths,dirs):
        initial=match_ticks(c,lengths,dirs,center,labels)
        if len(initial)<3:continue
        pos=np.array([m[1] for m in initial]);n=np.array([[-m[2][1],m[2][0]] for m in initial])
        rhs=np.sum(n*pos,axis=1);refined=np.linalg.lstsq(n,rhs,rcond=None)[0]
        if np.linalg.norm(refined-center)>.7*size:continue
        if np.median(abs(n@refined-rhs))>12:continue
        current=match_ticks(c,lengths,dirs,refined,labels)
        if len(current)<3:continue
        chosen=[];base_rad=np.median(np.linalg.norm(pos-refined,axis=1))
        for m in current:
            if abs(m[4]-base_rad)>.095*base_rad+4:continue
            if m[3]<6:continue
            chosen.append(m)
        chosen.sort(key=lambda m:m[0])
        if len(chosen)<3 or len({m[0] for m in chosen})!=len(chosen):continue
        marks=np.array([m[1] for m in chosen]);values=np.array([m[0] for m in chosen])
        angle=np.unwrap(np.arctan2((marks-refined)[:,1],(marks-refined)[:,0]))
        gaps=np.diff(angle)
        if np.sign(gaps).min()!=np.sign(gaps).max() or np.min(abs(gaps))<.085 or np.max(abs(gaps))>1.65:continue
        if np.ptp(angle)<.38 or np.ptp(angle)>2.5:continue
        rate=np.abs(np.diff(values)/gaps)
        if max(rate)>1.4*min(rate):continue
        # A numbered bank must have multiple small radial tick strokes in the
        # intervals, away from the compact clusters comprising printed digits.
        v=c-refined;dist=np.linalg.norm(v,axis=1)
        good=(abs((v*dirs).sum(1))/np.maximum(dist,1)>.97)&(abs(dist-base_rad)<.07*base_rad+3)
        phi=np.arctan2(v[good,1],v[good,0]);phi=angle[0]+np.angle(np.exp(1j*(phi-angle[0])))
        phi=phi[(phi>min(angle)-.05)&(phi<max(angle)+.05)]
        support=len(np.unique(np.rint(phi/.042)))
        if support<8:continue
        # The visible shaft must reach the current scale independently.
        shaft=band_shaft(photo,marks,values,refined)
        if shaft is None or shaft['line_signal']<13:continue
        v=shaft['value'];answers.append((len(chosen),support,v,shaft,marks,values))
    if not answers:return None
    answers.sort(key=lambda r:(-r[0],-r[1]));n,s,v,shaft,marks,values=answers[0]
    if any(abs(item[2]-v)>.022*np.ptp(values) for item in answers[1:] if item[0]==n and item[1]>=s*.82):return None
    return dict(value=float(v*unit[1]),unit=unit[0],values=(values*unit[1]).tolist(),
                pivot=shaft['base'],tip=shaft['tip'],line_signal=shaft['line_signal'],support=s,
                marks=marks.tolist())
