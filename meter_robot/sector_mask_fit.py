"""Fit the exposed shaft inside a rectified, limited-resolution sector crop."""
from pathlib import Path
import cv2
import numpy as np
import torch
from .pointer_mask import DialMask

class FineShaft:
    def __init__(self,weight_path,device):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.net=DialMask().to(self.device).eval()
        self.net.load_state_dict(torch.load(weight_path,map_location=self.device,weights_only=True))

    @torch.inference_mode()
    def measure(self,image,anchors):
        h,w=image.shape[:2];points=anchors[:,1:]*[w,h];chord=np.linalg.norm(points[-1]-points[0])
        if chord<52:return None
        lo=np.maximum(np.floor(points.min(0)-.4*chord),[0,0]).astype(int)
        hi=np.minimum(np.ceil(points.max(0)+.45*chord),[w,h]).astype(int)
        if min(hi-lo)<20:return None
        crop=cv2.resize(image[lo[1]:hi[1],lo[0]:hi[0]],(256,256),interpolation=cv2.INTER_AREA)
        inp=torch.from_numpy(crop.transpose(2,0,1).copy()).to(self.device).float()[None]/255
        pred=self.net(inp).softmax(1)[0,2].cpu().numpy()
        points=(points-lo)/(hi-lo)*256
        span=np.linalg.norm(points[-1]-points[0])
        vals=[];curve=[]
        for i in range(len(points)-1):
            a,b=points[i:i+2];t=np.arange(48)/48
            p=points[max(0,i-1)];n=points[min(len(points)-1,i+2)]
            ta=(b-p)/(2 if i else 1);tb=(n-a)/(2 if i+2<len(points) else 1)
            curve.extend((2*t**3-3*t**2+1)[:,None]*a+(t**3-2*t*t+t)[:,None]*ta
                         +(-2*t**3+3*t*t)[:,None]*b+(t**3-t*t)[:,None]*tb)
            vals.extend(anchors[i,0]+t*(anchors[i+1,0]-anchors[i,0]))
        curve=np.array(curve+[points[-1]]);vals=np.r_[vals,anchors[-1,0]]
        observed=[]
        for th in (.35,.57):
            _,labels,stats,_=cv2.connectedComponentsWithStats((pred>th).astype('uint8'))
            candidates=[]
            for idx,stat in enumerate(stats[1:],1):
                if stat[4]<13:continue
                yy,xx=np.where(labels==idx);xy=np.column_stack((xx,yy))
                _,sing,dirs=np.linalg.svd(xy-xy.mean(0),full_matrices=False)
                if sing[0]<5.8*max(1,sing[1]):continue
                direction=dirs[0];near=xy.mean(0);side=dirs[1]
                along=(xy-near)@direction;length=along.max()-along.min()
                if length<.1*span:continue
                dist=(curve-near)@side;hits=np.where(dist[1:]*dist[:-1]<=0)[0]
                if len(hits)!=1:continue
                k=hits[0];alpha=abs(dist[k])/(abs(dist[k])+abs(dist[k+1])+1e-8);tip=curve[k]*(1-alpha)+curve[k+1]*alpha
                tip_along=(tip-near)@direction
                if min(abs(tip_along-along.min()),abs(tip_along-along.max()))>.14*span:continue
                v=float(vals[k]*(1-alpha)+vals[k+1]*alpha)
                far=near+direction*(along.max() if abs(tip_along-along.min())<abs(tip_along-along.max()) else along.min())
                candidates.append((length*float(pred[yy,xx].mean()),v,tip,far))
            if not candidates:return None
            candidates.sort(key=lambda o:-o[0]);a=candidates[0]
            if len(candidates)>1 and candidates[1][0]>.64*a[0] and abs(a[1]-candidates[1][1])>.026*np.ptp(anchors[:,0]):return None
            observed.append(a)
        a,b=observed
        if abs(a[1]-b[1])>.016*np.ptp(anchors[:,0]):return None
        # The probabilities must coincide with a dark shaft on the current image.
        # This rejects false collinear fragments on a flat face or on a broad shadow.
        tip,base=a[2],a[3]
        direction=tip-base
        normal=np.array([-direction[1],direction[0]])/(np.linalg.norm(direction)+1e-9)
        positions=base+np.linspace(.18,.86,35)[:,None]*direction
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY).astype('f')
        def sample(offset):
            xy=(positions+offset*normal).astype('f')
            return cv2.remap(gray,xy[:,0:1],xy[:,1:2],cv2.INTER_LINEAR).ravel()
        centre=np.minimum.reduce([sample(-.65),sample(0),sample(.65)])
        contrast=np.maximum.reduce([np.minimum(sample(-s),sample(s))-centre for s in (2.,3.5,5.)])
        if np.median(contrast)<3.5 or np.quantile(contrast,.30)<1.5:return None
        normalize=lambda x:((x*(hi-lo)/256+lo)/[w,h]).tolist()
        return dict(value=(a[1]+b[1])*.5,tip=normalize(a[2]),base=normalize(a[3]),
                    line_signal=float(np.median(contrast)),alternative_signal=abs(a[1]-b[1]))
