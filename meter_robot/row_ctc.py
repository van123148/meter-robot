"""CTC recognizer for a cropped row; repeated zeros and punctuation are explicit tokens."""
import cv2
import numpy as np
import torch
from torch import nn

ALPHABET='0123456789.-'
class RowCTC(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for inp,out,stride in [(1,32,(2,2)),(32,48,(2,2)),(48,64,(2,1)),(64,96,(2,1))]:
            layers.extend([nn.Conv2d(inp,out,3,stride,1,bias=False),nn.BatchNorm2d(out),nn.ReLU()])
        self.features=nn.Sequential(*layers)
        self.context=nn.GRU(96,80,bidirectional=True,batch_first=True)
        self.head=nn.Linear(160,len(ALPHABET)+1)
    def forward(self,x):
        from .optical_inference import rnn_cudnn_context
        features=self.features(x).mean(2).transpose(1,2)
        with rnn_cudnn_context(features.device):
            context,_=self.context(features)
        return self.head(context)
def prep(im):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) if im.ndim==3 else im
    gray=cv2.resize(gray,(192,32),interpolation=cv2.INTER_AREA if gray.shape[1]>192 else cv2.INTER_LINEAR)
    lo,hi=np.percentile(gray,[2,98])
    return np.clip((gray.astype(np.float32)-lo)/max(hi-lo,8),0,1).astype(np.float32)
def decode(logits):
    return [''.join(ALPHABET[c-1] for i,c in enumerate(row) if c and (i==0 or c!=row[i-1]))
            for row in logits.argmax(-1).detach().cpu().tolist()]
