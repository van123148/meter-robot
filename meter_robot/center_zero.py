"""Resolve a centre-zero dial only when both polarity marks are visible on the dial."""
import re
from itertools import combinations

import cv2
import numpy as np

from .electrical_scale import _tokens, _electrical_unit


def _polarity_pairs(gray):
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    plus, minus = [], []
    for x, y, w, h, area in stats[1:]:
        if not 7 <= w <= 40 or h < 2:
            continue
        fill = area / (w*h)
        if w > 2.1*h and fill > .78:
            minus.append((x+w/2, y+h/2, w))
        if not (.68 < w/h < 1.35 and .27 < fill < .68):
            continue
        patch = ink[y:y+h, x:x+w] > 0
        if (patch[h//2].mean() > .77 and patch[:, w//2].mean() > .77 and
                np.mean([patch[0,0], patch[0,-1], patch[-1,0], patch[-1,-1]]) < .26):
            plus.append((x+w/2, y+h/2, w))
    return [(m,p) for m in minus for p in plus if .65 < p[2]/m[2] < 1.6
            and abs(p[1]-m[1]) < .8*m[2] and 6*m[2] < abs(p[0]-m[0]) < 32*m[2]]


def _signed_read(gray, tokens, minus, plus):
    h,w = gray.shape
    size = np.array([w,h])
    mid = (plus[0]+minus[0])/2
    span = abs(plus[0]-minus[0])
    axis = 1 if plus[0] > minus[0] else -1
    observations=[]
    for word, conf, xy in tokens:
        match=re.fullmatch(r'(\d+(?:[.,]\d+)?)\s*[_=]?',word.strip())
        if conf>.68 and match:
            observations.append((float(match[1].replace(',','.')), np.asarray(xy)*size))
    # Left and right endpoint labels lie just above, and slightly inside, their signs.
    pairs=[]
    for (v,a),(v2,b) in combinations(observations,2):
        if v!=v2 or v<=0:continue
        left,right=sorted([a,b],key=lambda q:q[0])
        if (abs((left[0]+right[0])/2-mid)<.045*span and .56*span<right[0]-left[0]<1.05*span
                and abs(left[1]-right[1])<.06*span and .02*span<minus[1]-(left[1]+right[1])/2<.32*span):
            pairs.append((v,left,right))
    if len({v for v,a,b in pairs})!=1:return None
    end,left,right=pairs[0]
    unit=_electrical_unit(tokens)
    if not unit or unit[1]!=1 or not any(word.strip()==unit[0] and conf>.75 and
            abs(xy[0]*w-mid)<.15*span and abs(xy[1]*h-minus[1])<.24*span for word,conf,xy in tokens):
        return None
    # A circular outline survives reflection on the spindle cap.
    ymid=(left[1]+right[1])/2
    x0,x1=np.clip(np.rint([mid-.40*span,mid+.40*span]).astype(int),0,w)
    y0,y1=np.clip(np.rint([ymid-.85*span,ymid+.13*span]).astype(int),0,h)
    if x1<=x0 or y1<=y0:return None
    circles=cv2.HoughCircles(gray[y0:y1,x0:x1],cv2.HOUGH_GRADIENT,1.2,max(8,.12*span),
                             param1=65,param2=26,minRadius=max(5,int(.10*span)),maxRadius=int(.27*span))
    if circles is None:return None
    hubs=[(x+x0,y+y0,r) for x,y,r in circles[0] if abs(x+x0-mid)<.09*span
          and .09*span<ymid-y-y0<.68*span]
    ring=np.linspace(0.,2*np.pi,72,endpoint=False)
    def rim_contrast(hub):
        x,y,r=hub
        def ring_luma(depth):
            xx=(x+depth*r*np.cos(ring)).astype('float32').reshape(1,-1)
            yy=(y+depth*r*np.sin(ring)).astype('float32').reshape(1,-1)
            return cv2.remap(gray,xx,yy,cv2.INTER_LINEAR).astype(float)
        return np.percentile(ring_luma(1.12)-ring_luma(.85),30)
    hubs=[hub for hub in hubs if rim_contrast(hub)>20]
    if len(hubs)!=1:return None
    center=np.array(hubs[0][:2],float)
    radius=hubs[0][2]
    radial=np.linalg.norm(right-center)
    angle=lambda q: np.arctan2(q[0]-center[0],center[1]-q[1])
    edge=(angle(right)-angle(left))*.5
    offset=(angle(left)+angle(right))*.5
    if not 1.6<edge<2.68 or abs(offset)>.12:return None
    if not any(0<v<end and abs(abs(angle(p)-offset)/edge*end-v)<.07*end and
               .83<np.linalg.norm(p-center)/radial<1.23 for v,p in observations):return None
    # The shaft must be darker on both sides at multiple radii beyond the spindle.
    phi=np.linspace(offset-edge,offset+edge,721)
    dirs=np.column_stack((np.sin(phi),-np.cos(phi)))
    sides=np.column_stack((-dirs[:,1],dirs[:,0]))
    grid=center+dirs[:,None]*np.linspace(radius*1.23,radial*1.09,43)[None,:,None]
    if np.any(grid<0) or np.any(grid>=size-1):return None
    def sample(shift):
        pts=(grid+sides[:,None]*shift).astype('float32')
        return cv2.remap(gray,pts[:,:,0],pts[:,:,1],cv2.INTER_LINEAR).astype(float)
    core=sample(0)
    signal=np.percentile(np.minimum(sample(.065*span),sample(-.065*span))-core,25,axis=1)
    i=signal.argmax()
    if signal[i]<28 or signal[i]<1.45*signal[abs(phi-phi[i])>.15].max():return None
    peak_band=(signal>=.90*signal[i])&(abs(phi-phi[i])<.065)
    needle=np.average(phi[peak_band],weights=signal[peak_band])
    value=axis*(needle-offset)/edge*end
    tip=center+radial*np.array([np.sin(needle),-np.cos(needle)])
    return dict(kind='pointer',status='candidate',value=float(value),unit=unit[0],anchor_values=[-end,0.,end],
                pivot_xy_normalized=(center/size).tolist(),tip_xy_normalized=(tip/size).tolist(),
                read_path='signed_center_scale',experimental=True,confidence=None,confidence_calibrated=False,
                alarm=None,acceptance_passed=False)


def read_center_zero(image,ocr):
    h,w=image.shape[:2]
    gray=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(max(1,round(640*w/max(h,w))),max(1,round(640*h/max(h,w)))))
    pairs=_polarity_pairs(gray)
    if not pairs or len(pairs)>20:return None
    tokens=_tokens(ocr,image,680)
    hits=[hit for m,p in pairs if (hit:=_signed_read(gray,tokens,m,p)) is not None]
    return hits[0] if len(hits)==1 else None
