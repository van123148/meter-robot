"""Read a short printed speed unit or multiplier in a dashboard text box."""
from functools import cached_property
from pathlib import Path
import re

import cv2
import numpy as np
import torch


LABELS = ("other", "rpm", "x10", "x100", "x1000", "rpm_x10", "rpm_x100", "rpm_x1000",
          "km/h", "mph")
HEIGHT, WIDTH = 32, 144


def legend_pixels(crop):
    gray = crop.max(2) if crop.ndim == 3 else crop
    lo, hi = np.percentile(gray, [4,96])
    if hi-lo < 9:
        return None
    gray = np.uint8(np.clip((gray.astype("f")-lo)*255/(hi-lo),0,255))
    if np.median(gray) > 127:
        gray = 255-gray
    threshold, binary=cv2.threshold(gray,0,255,cv2.THRESH_OTSU)
    rows=np.count_nonzero(binary,axis=1)
    active=rows>max(1,.14*rows.max())
    transitions=np.diff(np.r_[False,active,False].astype(int))
    bands=list(zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1)))
    if not bands:return None
    top,bottom=max(bands,key=lambda b:rows[b[0]:b[1]].sum() / (1+abs((b[0]+b[1])/len(rows)-1)))
    gray=gray[top:bottom];binary=binary[top:bottom]
    gray=np.uint8(np.clip((gray.astype('f')-.60*threshold)*255/(255-.60*threshold),0,255))
    ys,xs=np.where(binary>0)
    if xs.size < 8:
        return None
    # A thin border from the neighboring dial must not set the character height.
    left,right=np.quantile(xs,[.012,.988]).round().astype(int)
    top,bottom=np.quantile(ys,[.018,.982]).round().astype(int)
    if bottom<=top or right<=left:
        return None
    stroke=gray[top:bottom+1,left:right+1]
    h,w=stroke.shape
    scale=min((HEIGHT-6)/h,(WIDTH-6)/w)
    small=cv2.resize(stroke,(max(1,round(w*scale)),max(1,round(h*scale))),
                     interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    hh,ww=small.shape
    output=np.zeros((HEIGHT,WIDTH),np.uint8)
    y,x=(HEIGHT-hh)//2,(WIDTH-ww)//2
    output[y:y+hh,x:x+ww]=small
    return output


class DriveLegend:
    def __init__(self, root):
        self.path = Path(root)/"models/drive_legend.torchscript"

    @cached_property
    def model(self):
        if self.path.is_file():
            with self.path.open("rb") as stream:
                return torch.jit.load(stream, map_location="cpu").eval()
        return None

    @torch.inference_mode()
    def read(self, image, words):
        if self.model is None:
            return []
        h,w=image.shape[:2]
        patches=[]; boxes=[]; hints=[]
        for box, text, _ in words:
            hint=text.casefold().replace(" ","")
            if not re.search(r'min|rpm|[pa]m|/[mh]|[o0]{2}|kmh|mph',hint):
                continue
            points=np.asarray(box)*[w/512,h/512]
            a=points.min(0); b=points.max(0); size=b-a
            if size[0]<.85*size[1] or min(size)<4:
                continue
            if any(max(abs(np.r_[a,b]-old))<max(1,.065*min(size)) for old in boxes):
                continue
            pad=.035*size
            l,t=np.maximum(0,np.floor(a-pad)).astype(int)
            r,bt=np.minimum([w,h],np.ceil(b+pad)).astype(int)
            if l>=r or t>=bt:continue
            crop=legend_pixels(image[t:bt,l:r])
            if crop is None:continue
            patches.append(crop);boxes.append(np.r_[a,b]);hints.append((box,hint))
        if not patches:return []
        batch=torch.from_numpy(np.stack(patches))[:,None].float()/255
        probs=self.model(batch).softmax(1).numpy()
        hits=[]
        for (box,hint),p in zip(hints,probs):
            label=LABELS[int(p.argmax())]
            if label=="other" or p.max()<.89 or re.search(r'(?:v|l|m)/min',hint):
                continue
            # Ask both text recognizers for visible evidence. In particular a small
            # ring labeled 0..8 alone says nothing about an engineering multiplier.
            unit, factor = label, None
            if "_" in label:
                unit, factor = label.split("_",1)
            elif label.startswith("x"):
                unit, factor = None, label
            if unit=="rpm" and not re.search(r'min|rpm|[pa]m',hint):
                continue
            if unit=="km/h" and not ("km" in hint and "h" in hint):
                continue
            if unit=="mph" and "mph" not in hint:
                continue
            if factor:
                numeric=hint.replace("o","0").replace("i","1").replace("l","1")
                if not re.search(r'(?<!\d)'+factor[1:]+r'(?!\d)',numeric):
                    continue
            visible=' '.join(x for x in (unit,factor) if x)
            hits.append((box,visible,float(p.max())))
        return hits
