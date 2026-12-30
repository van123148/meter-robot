"""Small LCD glyph recognizer. Inputs are tight groups of active display pixels."""
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

GLYPHS = ('other', *'0123456789', 'V','mV','A','mA','µA','Ω','kΩ','MΩ',
          'Hz','kHz','MHz','F','nF','µF','pF','°C','°F','%','kV','mΩ','µV')


def fit_ink(mask):
    """Use one scale for both axes so that an I, a 1 and a broad unit keep their shape."""
    h,w=mask.shape
    scale=min(26/h,50/w)
    width,height=max(1,round(w*scale)),max(1,round(h*scale))
    tile=cv2.resize(mask,(width,height),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    canvas=np.zeros((32,56),np.uint8)
    x,y=(56-width)//2,(32-height)//2
    canvas[y:y+height,x:x+width]=tile
    return canvas


class InkRecognizer:
    def __init__(self,weights,device='cpu'):
        self.weights=Path(weights)
        self.device=device

    @cached_property
    def net(self):
        import torch
        with self.weights.open('rb') as stream:
            return torch.jit.load(stream,map_location=self.device).eval()

    def classify(self,masks):
        import torch
        if not masks:return []
        result=[]
        with torch.inference_mode():
            for start in range(0,len(masks),96):
                batch=np.stack([fit_ink(m) for m in masks[start:start+96]])
                tensor=torch.from_numpy(batch).to(self.device,dtype=torch.float32)[:,None]/255
                scores,indices=self.net(tensor).softmax(1).topk(2)
                scores=scores.cpu().numpy()
                result.extend((GLYPHS[index],float(s[0]),float(s[0]-s[1]))
                              for index,s in zip(indices[:,0].cpu().tolist(),scores))
        return result
