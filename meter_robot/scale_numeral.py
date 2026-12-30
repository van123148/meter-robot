"""A compact recognizer for cropped printed scale labels."""
from pathlib import Path
import re

import cv2
import numpy as np

ALPHABET = "0123456789.-"
HEIGHT, WIDTH = 32, 112
NUMBER = re.compile(r"-?(?:\d{1,4}(?:\.\d{1,3})?|\.\d{1,3})\Z")


def pack_ink(ink):
    """Preserve the aspect ratio and any decimal or minus in the supplied crop."""
    height,width=ink.shape
    scale=min((HEIGHT-6)/height,(WIDTH-10)/width)
    size=(max(1,round(width*scale)),max(1,round(height*scale)))
    gray=cv2.resize(ink,size,interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
    canvas=np.zeros((HEIGHT,WIDTH),dtype='uint8')
    y=(HEIGHT-size[1])//2
    x=4
    canvas[y:y+size[1],x:x+size[0]]=gray
    return canvas


def canonical_crop(gray):
    from .fast_match import byte_percentiles
    lower,upper=byte_percentiles(gray,[9,90])
    if upper-lower<13:
        return None
    ink=((upper-gray.astype('float32'))*255/(upper-lower)).clip(0,255)
    y,x=np.where(ink>max(58,np.percentile(ink,86)*.61))
    if not len(x) or np.ptp(x)<2 or np.ptp(y)<4:
        return None
    # Component proposals already contain the intended text. Trim only the
    # empty border so the recognizer does not need to infer character positions.
    ink=ink[y.min():y.max()+1,x.min():x.max()+1]
    return pack_ink(ink.astype('uint8'))


def decode(distribution):
    ids=distribution.argmax(axis=-1)
    scores=distribution.max(axis=-1)
    text=[]
    character=[]
    previous=0
    for index,confidence in zip(ids,scores):
        index=int(index)
        if index and index!=previous:
            text.append(ALPHABET[index-1])
            character.append(float(confidence))
        elif index and character:
            character[-1]=max(character[-1],float(confidence))
        previous=index
    word=''.join(text)
    return (word,min(character)) if character and NUMBER.fullmatch(word) else None


class ScaleNumeral:
    def __init__(self, weight, device='cpu'):
        import torch
        self.device=device
        with Path(weight).open('rb') as file:
            self.model=torch.jit.load(file,map_location=device).eval()

    def read(self,crops):
        import torch
        from .optical_inference import rnn_cudnn_context
        packed=[canonical_crop(p) for p in crops]
        usable=[(i,p) for i,p in enumerate(packed) if p is not None]
        results=[None]*len(crops)
        for offset in range(0,len(usable),32):
            batch=usable[offset:offset+32]
            x=torch.from_numpy(np.stack([p for _,p in batch])).to(self.device)
            with torch.inference_mode(), rnn_cudnn_context(self.device):
                prob=self.model(x).softmax(-1).cpu().numpy()
            for (i,_),track in zip(batch,prob):
                results[i]=decode(track)
        return results


def label_chips(gray, inside_track, recognizer):
    """Reread bounded glyph groups within a physically located numeral track."""
    from meter_robot.electrical_legends import text_groups
    if gray.ndim!=2 or min(gray.shape)<34:
        return []
    bounds=[]
    for left,top,right,bottom in text_groups(gray):
        point=np.array([(left+right)/2,(top+bottom)/2])/gray.shape[::-1]
        if not inside_track(point):
            continue
        height=bottom-top
        if not 8<=height<=48 or not .24*height<=right-left<=5*height:
            continue
        if any(np.linalg.norm(point-q[0])*min(gray.shape)<.23*min(height,q[1]) for q in bounds):
            continue
        bounds.append((point,height,[left,top,right,bottom]))
    bounds=sorted(bounds,key=lambda q:-q[1])[:54]

    def crop(box, margin):
        left,top,right,bottom=box
        pad=max(1,round(margin*(bottom-top)))
        return gray[max(0,top-pad):bottom+pad,max(0,left-pad):right+pad]

    crops=[crop(box,pad) for _,_,box in bounds for pad in (.08,.21)]
    recognized=recognizer.read(crops)
    results=[]
    for i,(_,_,(left,top,right,bottom)) in enumerate(bounds):
        a,b=recognized[2*i:2*i+2]
        if a is None or b is None or a[0]!=b[0] or min(a[1],b[1])<.83:
            continue
        poly=np.array([[left,top],[right,top],[right,bottom],[left,bottom]])/gray.shape[::-1]
        results.append((a[0],min(a[1],b[1]),poly.tolist()))
    return results
