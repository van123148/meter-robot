"""Trace a coloured needle through the printed graduations, even where it crosses a legend."""
import cv2
import numpy as np


def red_axis(photo,axis):
    """Fit the centre of the red ridge in transverse scan lines along an independent needle proposal."""
    p,q=np.asarray(axis,float)
    length=np.linalg.norm(q-p)
    if length<35:return None
    u=(q-p)/length;normal=np.array([-u[1],u[0]])
    t=np.linspace(.04,1.05,70)
    side=np.arange(-max(6,round(length*.11)),max(6,round(length*.11))+1)
    grid=(p+t[:,None,None]*length*u+side[None,:,None]*normal).astype('f')
    rgb=cv2.remap(photo,grid[...,0],grid[...,1],cv2.INTER_LINEAR).astype('f')
    red=rgb[:,:,2]-.55*rgb[:,:,1]-.45*rgb[:,:,0]
    score=red-np.median(red,axis=1,keepdims=True)
    offset=side[score.argmax(1)];strength=score.max(1)
    ok=(strength>4.8)&(abs(offset)<.085*length)
    if ok.sum()<28:return None
    candidates=[]
    choose=np.where(ok)[0]
    for i in choose[::4]:
        for j in choose[::4]:
            if t[j]-t[i]<.4:continue
            slope=(offset[j]-offset[i])/(t[j]-t[i]);bias=offset[i]-slope*t[i]
            keep=ok&(abs(offset-(slope*t+bias))<max(2,.009*length))
            if keep.sum()<26 or np.ptp(t[keep])<.58:continue
            candidates.append((keep.sum()+.05*np.median(strength[keep]),keep))
    if not candidates:return None
    keep=max(candidates,key=lambda a:a[0])[1]
    if np.median(strength[keep])<7:return None
    slope,bias=np.polyfit(t[keep],offset[keep],1)
    return np.array([p+bias*normal,q+(slope+bias)*normal]),float(np.median(strength[keep]))


def local_unit(ocr,photo,shaft):
    from .dial_labels import printed_unit
    p,q=np.asarray(shaft);d=q-p;length=np.linalg.norm(d)
    # On pale dials the red channel preserves the black ink beneath a red shaft.
    gray=photo[:,:,2].copy()
    mask=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,41,8)
    stats=cv2.connectedComponentsWithStats(mask)[2][1:]
    candidates=[]
    for x,y,w,h,area in stats:
        if not .08*length<h<.36*length or not .42*h<w<1.55*h or not .08*w*h<area<.73*w*h:continue
        delta=np.array([x+.5*w,y+.5*h])-p
        if not -.03<delta@d/length**2<.85 or abs(d[0]*delta[1]-d[1]*delta[0])/length**2>.50:continue
        pad=max(2,round(.13*h))
        # A neighbouring glyph can be a metric prefix or part of a model name.
        if any(u<x and -.03*h<x-u-ww<.45*h and abs((v+hh/2)-(y+h/2))<.40*h and hh>.36*h for u,v,ww,hh,_ in stats):
            continue
        candidates.append([max(0,x-pad),min(gray.shape[1],x+w+pad),max(0,y-pad),min(gray.shape[0],y+h+pad)])
    if not 1<=len(candidates)<=24:return None
    result=ocr.recognize(gray,horizontal_list=candidates,free_list=[],detail=1,reformat=False,batch_size=8)
    units={printed_unit(s) for _,s,cf in result if cf>.78 and s.strip() in ('A','V','mA','mV','kV','kA')}
    return next(iter(units)) if len(units)==1 else None
