"""Locate an active V or mV LCD annunciator and attach it to a physical register."""
from functools import cached_property

import cv2
import numpy as np

from .measurement_units import quantity_matches
from .unit_print import check_prefix


class VoltageLegend:
    def __init__(self,weights,device):
        self.weights=weights
        self.device=device

    @cached_property
    def model(self):
        from meter_robot.inference_yolo import YOLO
        return YOLO(str(self.weights)) if self.weights.is_file() else None

    def at_size(self,image,size):
        res=self.model.predict(image,imgsz=size,device=self.device,conf=.22,verbose=False)[0]
        return [(res.names[int(i)],float(c),b) for i,c,b in
                zip(res.boxes.cls.tolist(),res.boxes.conf.tolist(),res.boxes.xyxy.cpu().numpy())]

    def read(self,image):
        if self.model is None:return []
        h,w=image.shape[:2]
        observations=[]
        def collect(tile,size,origin,view):
            for unit,score,box in self.at_size(tile,size):
                observations.append((unit,score,box+np.tile(origin,2),view))
        collect(image,448,(0,0),0)
        collect(image,608,(0,0),1)
        # Small, low-contrast legends often disappear on a whole-screen resize.
        # Overlap the top/bottom and left/right crops so a separate prefix stays visible.
        tw,th=round(.70*w),round(.72*h)
        for n,(x,y) in enumerate(((0,0),(w-tw,0),(0,h-th),(w-tw,h-th)),2):
            collect(image[y:y+th,x:x+tw],448,(x,y),n)
        confirmed=[]
        for name,conf,box,view in sorted(observations,key=lambda v:-v[1]):
            if conf<.43:continue
            votes={}
            conflicts=[]
            for label,score,other,which in observations:
                inter=np.maximum(0,np.minimum(box[2:],other[2:])-np.maximum(box[:2],other[:2])).prod()
                area=np.prod(box[2:]-box[:2]);other_area=np.prod(other[2:]-other[:2])
                if label!=name:
                    if inter/max(1,min(area,other_area))>.67 and score>=.40:conflicts.append(label)
                elif inter/max(1,area+other_area-inter)>.42 and score>=.29:
                    if which not in votes or votes[which][0]<score:votes[which]=(score,other)
            if conflicts or len(votes)<2:continue
            bounds=np.median([b for _,b in votes.values()],axis=0)
            if any(np.linalg.norm((bounds[:2]+bounds[2:]-q[:2]-q[2:])/2)<.45*max(bounds[2:]-bounds[:2])
                   for _,_,q in confirmed):continue
            confirmed.append((name,conf,bounds))
        return confirmed


def label_owners(rows,labels):
    """A label can lie beside, above or below its register. Competing rows include statistics."""
    owners=[[] for _ in rows]
    for name,conf,box in labels:
        x,y,r,b=box;cx=(x+r)/2;cy=(y+b)/2
        choices=[]
        for index,row in enumerate(rows):
            l,t,rr,bb=row.box;h=row.height
            if h<8 or not .045<(b-y)/h<.85:continue
            vertical=(cy-(t+bb)/2)/h
            if x>=rr-.16*h and x<rr+1.4*h and abs(vertical)<.98:
                cost=abs(x-rr)/h*.42+abs(vertical)*.57
            elif l+.20*(rr-l)<cx<rr+.42*h and (b<=t+.16*h or y>=bb-.13*h):
                gap=max(t-b,y-bb,0)/h
                if gap>.73:continue
                cost=.51+gap+.10*abs(cx-rr)/h
            else:continue
            choices.append((cost,index))
        choices.sort()
        if choices and (len(choices)==1 or choices[1][0]-choices[0][0]>.17):
            owners[choices[0][1]].append((name,conf,box))
    return [o[0] if len(o)==1 else None for o in owners]


def recover_rows(reader,image,rows,excluded,units,target,labels=None):
    if (not rows or not quantity_matches('voltage',target) or
        any(unit is not None for unit in units) or not hasattr(reader,'voltage_legend')):
        return set()
    owners=label_owners(rows+excluded,labels if labels is not None else reader.voltage_legend.read(image))
    filled=set()
    tallest=max(row.height for row in rows+excluded)
    for i,(row,hit) in enumerate(zip(rows,owners)):
        if hit is None or row.height<max(.10*image.shape[0],.65*tallest):continue
        u,_,box=hit
        if u=='V':
            u,box=check_prefix(image,row,u,box)
            if u not in ('V','mV'):continue
        units[i]=(u,box)
        filled.add(i)
    return filled


def check_middle_segments(image,row,text):
    """Discriminate 0 and 8 by measuring the middle bar against lit top/bottom bars."""
    digits=[c for c in text if c.isdigit()]
    if not 3<=len(digits)<=7 or set(digits)!={'0','8'}:return text
    l,t,r,b=np.rint(row.box).astype(int)
    h,w=image.shape[:2]
    if not (0<=l<r<=w and 0<=t<b<=h):return text
    height=b-t; pitch=(r-l)/len(digits)
    if height<28 or not .33<pitch/height<1.05:return text
    gray=cv2.cvtColor(image[t:b,l:r],cv2.COLOR_BGR2GRAY).astype(float)
    ink=255-gray if row.polarity=='dark' else gray
    result=[]
    for i in range(len(digits)):
        left=round((i+.34)*pitch);right=round((i+.65)*pitch)
        profile=np.median(ink[:,left:right],axis=1)
        def region(a,z,q):
            return np.quantile(profile[round(a*height):round(z*height)],q)
        background=min(region(.21,.39,.38),region(.61,.79,.38))
        bright=min(region(.0,.21,.86),region(.80,1,.86))-background
        if bright<18:return text
        strength=(region(.40,.61,.88)-background)/bright
        if .23<strength<.68:return text
        result.append('8' if strength>=.68 else '0')
    out=iter(result)
    return ''.join(next(out) if c.isdigit() else c for c in text)
