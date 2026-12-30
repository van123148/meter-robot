"""Read numerals crossed by a shaft. An unrecognized token is never a zero."""
from pathlib import Path

import cv2
import numpy as np

from . import dial_landmarks as dl

WEIGHTS='under_needle.torchscript'
VOCAB='? 0 1 2 3 4 5 6 7 8 9 10 20 30 40 50 60 70 80 90 100 150 200 250 300 350 400 450 500 600 700 800 900 1000 10000 0.5 -1 -5 -10 -20 -50 -100 0.1 0.2 0.3 0.4 0.6 0.8 1.0 1.5 2.0 5.0 10.0 0.0'.split()


def tiles(image, center, axes):
    u,v=np.asarray(axes,dtype=float)
    w,h=np.linalg.norm(axes,axis=1)
    if not 4<=h<=155 or not .18<=w/h<=4.7:return
    u=u/w
    v=dl.ortho(u)
    if v@axes[1]<0:v=-v
    for scale,dx,dy in ((1,0,0),(.85,0,0),(1.18,0,0),(1,-.13,0),(1,.13,0),(1,0,-.1),(1,0,.1),
                        (1.38,0,0),(.73,0,0)):
        pitch=h*scale*2.35/48
        step=np.column_stack((u,v))*pitch
        origin=center+h*(dx*u+dy*v)-step@[47.5,23.5]
        affine=np.column_stack((step,origin))
        chip=cv2.warpAffine(image,affine,(96,48),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        ink=cv2.cvtColor(chip,cv2.COLOR_BGR2GRAY)
        if np.median(ink)>.5*(float(ink.min())+ink.max()):ink=255-ink
        lo,hi=np.percentile(ink,[6,98])
        if hi-lo<18:continue
        yield np.clip((ink.astype('f')-float(lo))/max(37.,float(hi-lo)),0.,1.)


def identify(image, groups, folder, expired):
    path=Path(folder)/WEIGHTS
    if not path.is_file() or expired():return
    import torch
    model=dl.load(path,'cpu')
    frames=[];spans=[]
    for group in groups:
        if expired():return
        start=len(frames)
        frames.extend(tiles(image,group["xy"],group["axes"]))
        if len(frames)-start>=5:spans.append((group,start,len(frames)))
    if not spans:return
    pred=[]
    with torch.inference_mode():
        for i in range(0,len(frames),48):
            if expired():return
            x=torch.from_numpy(np.stack(frames[i:i+48])).unsqueeze(1)
            pred.append(model(x).softmax(1).numpy())
    scores=np.concatenate(pred)
    for group,a,b in spans:
        s=scores[a:b]
        mean=s.mean(axis=0)
        j=int(mean.argmax())
        group["occlusion_reader"]=dict(word=VOCAB[j],score=round(float(mean[j]),4),views=b-a,
                hits=int((s.argmax(1)==j).sum()),strong=int((s[:,j]>.78).sum()))
