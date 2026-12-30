"""Locate the needle crossing in a perspective-corrected strip of the numbered arc."""
import cv2
import numpy as np
import torch
from torch import nn

from .sector_ticks import graduated_arc

WIDTH=224
HEIGHT=64
MARGIN=.055
FRACTIONS=np.linspace(-MARGIN,1+MARGIN,WIDTH)


def sample_strip(image, data, match):
    idx=match["i"]
    detail=data["detailed"][idx]
    detail=detail[np.isfinite(detail[:,0])]
    values=detail[:,0];marks=detail[:,1:]
    if len(marks)<3 or min(np.diff(values))<=0:return None
    arc=graduated_arc(marks,24)
    val=np.interp(np.arange(len(arc))/24,np.arange(len(marks)),values)
    length=values[-1]-values[0]
    at=values[0]+length*FRACTIONS
    curve=np.column_stack([np.interp(at,val,axis) for axis in arc.T])
    for outside,i,j in ((at<val[0],0,3),(at>val[-1],-1,-4)):
        curve[outside]=arc[i]+(at[outside]-val[i])[:,None]*(arc[j]-arc[i])/(val[j]-val[i])
    tangent=np.gradient(curve,axis=0)
    inward=np.column_stack((-tangent[:,1],tangent[:,0]))
    inward/=np.maximum(.001,np.linalg.norm(inward,axis=1)[:,None])
    chord=np.linalg.norm(marks[-1]-marks[0])
    center=np.linalg.lstsq(np.column_stack((2*marks,np.ones(len(marks)))),(marks*marks).sum(1),rcond=None)[0][:2]
    if np.median(((center-curve)*inward).sum(1))<0:inward=-inward
    depth=np.linspace(-.095,.315,HEIGHT)
    xy=curve[None]+depth[:,None,None]*chord*inward[None]
    scene=cv2.perspectiveTransform(xy.astype("f"),np.asarray(match["H"],float))
    if not np.isfinite(scene).all():return None
    raw=cv2.remap(image,scene[...,0],scene[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    gray=cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
    gray=cv2.createCLAHE(clipLimit=2,tileGridSize=(8,3)).apply(gray)
    return gray,values[[0,-1]].tolist(),scene


class StripNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        chans=1
        for out,sy in ((16,2),(24,2),(32,2),(48,2)):
            layers.extend([nn.Conv2d(chans,out,3,(sy,1),1,bias=False),
                           nn.BatchNorm2d(out),nn.SiLU(),
                           nn.Conv2d(out,out,3,1,1,groups=out,bias=False),
                           nn.BatchNorm2d(out),nn.SiLU()])
            chans=out
        self.image=nn.Sequential(*layers)
        self.columns=nn.Sequential(nn.Conv1d(48*4,48,9,padding=4),nn.SiLU(),
                                   nn.Conv1d(48,32,9,padding=8,dilation=2),nn.SiLU(),
                                   nn.Conv1d(32,1,5,padding=2))
    def forward(self,x):
        features=self.image(x)
        return self.columns(features.flatten(1,2)).squeeze(1)


class NeedleCrossing:
    def __init__(self,path,device):
        self.device=device
        self.net=StripNet().to(device).eval()
        with path.open("rb") as stream:
            self.net.load_state_dict(torch.load(stream,map_location=device,weights_only=True))

    @torch.inference_mode()
    def observations(self,image,data,matches):
        if not matches:return []
        samples=[]
        for m in matches[:6]:
            if data["units"][m["i"]]!="mA" or m["n"]<12 or m["quality"]<max(.46,.4*matches[0]["quality"]):continue
            item=sample_strip(image,data,m)
            if item is not None:samples.append((m,*item))
        if not samples:return []
        t=torch.from_numpy(np.stack([s[1] for s in samples])).to(self.device).float()[:,None]/255
        # Both horizontal orientations must put the shaft at the same print location.
        logits=self.net(torch.cat([t,t.flip((-1,))]))
        normal,flipped=logits.softmax(1).chunk(2)
        normal=normal.cpu().numpy();flipped=flipped.flip((-1,)).cpu().numpy()
        out=[]
        for (m,_,limits,scene),a,b in zip(samples,normal,flipped):
            i,j=int(a.argmax()),int(b.argmax())
            if abs(i-j)>6:continue
            p=(a+b)/2;peak=int(p.argmax());near=abs(np.arange(WIDTH)-peak)<=5
            support=float(p[near].sum())
            if support<.34:continue
            f=float(np.average(FRACTIONS[near],weights=p[near]))
            if not -.014<=f<=1.014:continue
            value=limits[0]+f*(limits[1]-limits[0])
            # Index the observed crossing of the calibrated print. A point further
            # down the strip is an approximate shaft base, not the mechanical hub.
            xy=scene[[42,15],peak]/image.shape[1::-1]
            out.append(dict(value=value,mass=support,range=limits,xy=xy.tolist(),
                            weight=m["quality"]*support,unit_score=m["unit"],quality=m["quality"],inliers=m["n"],ink=m["ink"]))
        return out

    @staticmethod
    def consensus(observations):
        if not observations:return None
        groups=[]
        for o in observations:
            span=o["range"][1]-o["range"][0]
            group=[q for q in observations if np.isclose(q["range"][-1],o["range"][-1]) and abs(q["value"]-o["value"])<=.032*span]
            groups.append((sum(q["weight"] for q in group),group))
        score,group=max(groups,key=lambda g:g[0])
        best=max(group,key=lambda q:q["weight"])
        if score<.56*sum(o["weight"] for o in observations):return None
        if len(group)==1 and (best["inliers"]<22 or best["mass"]<.63 or best["ink"]<.62):return None
        if max(q["unit_score"] for q in group)<.47:return None
        return dict(value=float(np.average([q["value"] for q in group],weights=[q["weight"] for q in group])),
                    unit="mA",anchor_values=best["range"],observed_scale_interval=best["range"],
                    pivot_xy_normalized=best["xy"][0],tip_xy_normalized=best["xy"][1],pivot_kind="visible_needle_base",
                    agreeing_prints=len(group),crossing_support=round(best["mass"],3),
                    kind="pointer",status="candidate",read_path="learned_graduation_crossing",estimate_only=True,
                    experimental=True,confidence=None,acceptance_passed=False,alarm=None)
