"""Segment the physical pointer and scale marks on a single dial image."""
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn

SIZE = 224
ROOT = Path(__file__).resolve().parents[1]


def conv(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class DialMask(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Sequential(conv(3,12),conv(12,12))
        self.b = nn.Sequential(conv(12,20,2),conv(20,20))
        self.c = nn.Sequential(conv(20,32,2),conv(32,32))
        self.d = nn.Sequential(conv(32,48,2),conv(48,48))
        self.e = nn.Sequential(conv(48,64,2),conv(64,64))
        self.ud, self.uc = conv(112,48),conv(80,32)
        self.ub, self.ua = conv(52,20),conv(32,16)
        self.head=nn.Conv2d(16,3,1)

    def forward(self, x):
        def merge(x, skip):
            x=nn.functional.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False)
            return torch.cat((x,skip),1)
        a=self.a(x)
        b=self.b(a)
        c=self.c(b)
        d=self.d(c)
        d=self.ud(merge(self.e(d),d))
        c=self.uc(merge(d,c))
        b=self.ub(merge(c,b))
        return self.head(self.ua(merge(b,a)))


class NeedleMask:
    def __init__(self, device=None, weights='pointer_mask_real.pt', model_dir=ROOT/'models'):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.net=DialMask().to(self.device).eval()
        self.net.load_state_dict(torch.load(model_dir/weights,map_location=self.device,weights_only=True))

    @torch.inference_mode()
    def probabilities(self, image):
        im=cv2.resize(image,(SIZE,SIZE),interpolation=cv2.INTER_AREA)
        x=torch.from_numpy(im.transpose(2,0,1).copy()).to(self.device).float()[None]/255
        return self.net(x).softmax(1)[0,1:].cpu().numpy()


def dial_geometry(ticks, pointer):
    """Fit the tick ring, rectify its ellipse and orient the observed needle line."""
    _, labels, stats, centers=cv2.connectedComponentsWithStats((ticks>.44).astype(np.uint8))
    use=(stats[1:,cv2.CC_STAT_AREA]>=3)&(stats[1:,cv2.CC_STAT_AREA]<=350)
    marks=centers[1:][use].astype(np.float32)
    if len(marks)<9:return None
    def ellipse(points):
        (x,y),(w,h),angle=cv2.fitEllipse(points)
        if min(w,h)<SIZE*.26 or max(w,h)>SIZE*2.1 or max(w,h)>2.8*min(w,h):return None
        a=np.radians(angle)
        matrix=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])/np.array([[w/2],[h/2]])
        return np.array([x,y]),matrix
    ring=ellipse(marks)
    if ring is None:return None
    center,transform=ring
    radii=np.linalg.norm((marks-center)@transform.T,axis=1)
    consistent=np.abs(radii-1)<.13
    if consistent.sum()<max(8,len(marks)*.66):return None
    ring=ellipse(marks[consistent])
    if ring is None:return None
    center,transform=ring
    if np.any(center<=0) or np.any(center>=SIZE):return None
    y,x=np.where(pointer>.48)
    if len(x)<12:return None
    xy=np.column_stack((x,y)).astype(np.float32)
    vx,vy,px,py=cv2.fitLine(xy,cv2.DIST_HUBER,0,.01,.01).flatten()
    vec=np.array([vx,vy])
    dist=np.abs((xy-[px,py])@np.array([-vy,vx]))
    if np.median(dist)>3.8:return None
    xy=xy[dist<max(4.,np.percentile(dist,75))]
    a,b=np.percentile((xy-center)@vec,[2,98])
    if max(abs(a),abs(b))<SIZE*.18:return None
    if min(abs(a),abs(b))>.75*max(abs(a),abs(b)):return None
    sign=1 if abs(b)>abs(a) else -1
    if abs((center-[px,py])@np.array([-vy,vx]))>SIZE*.10:return None
    tip=np.array([px,py])+vec*((center-[px,py])@vec+(b if sign==1 else a))
    direction=(vec*sign)@transform.T
    angle=float(np.arctan2(direction[1],direction[0])%(2*np.pi))
    return center,transform,tip,angle
