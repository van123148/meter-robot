"""Recover a missed electrical face in padded video frames or explicitly targeted panels."""
from functools import cached_property

import cv2
import numpy as np

from .measurement_units import UNIT_QUANTITY,quantity_matches


def sharp_content(image):
    height,width=image.shape[:2]
    if width<1.35*height or height<140 or 560*height/width<48:return None
    gray=cv2.cvtColor(cv2.resize(image,(560,round(560*height/width))),cv2.COLOR_BGR2GRAY)
    columns=np.percentile(abs(np.diff(gray.astype(np.float32),axis=1)),35,axis=0)
    focus=abs(cv2.Laplacian(gray,cv2.CV_32F))[8:-8]
    for left in np.argsort(-columns[55:245])[:8]+55:
        expected=560-left;right=np.argmax(columns[expected-20:expected+20])+expected-20
        if min(columns[left],columns[right])<8 or not 100<right-left<400:continue
        energy=[float(focus[:,a:b].mean()) for a,b in ((10,left-8),(left+7,right-7),(right+8,550))]
        if energy[1]>2.6*max(.5,energy[0],energy[2]):
            return np.array([round((left+1)*width/560),0,round((right+1)*width/560),height])
    return None


def proposals(image,detector,device,panel):
    h,w=image.shape[:2];boxes=[]
    scenes=[(0,0,w,h)]
    if panel:scenes.extend([(0,0,round(.57*w),h),(round(.43*w),0,w,h)])
    for x,y,r,b in scenes:
        tile=image[y:b,x:r]
        if min(tile.shape[:2])<45:continue
        pred=detector.predict(tile,imgsz=640,conf=.19 if panel else .25,verbose=False,device=device)[0].boxes
        for raw,confidence in zip(pred.xyxy.cpu().numpy(),pred.conf.cpu().numpy()):
            lo,hi=raw.reshape(2,2);size=hi-lo
            if min(size)<25 or (x and lo[0]<2) or (r<w and hi[0]>tile.shape[1]-2):continue
            margin=(.10 if panel else .07)*size
            roi=np.rint(np.r_[np.maximum(0,lo+[x,y]-margin),np.minimum([w,h],hi+[x,y]+margin)]).astype(int)
            boxes.append((float(confidence),roi))
    keep=[]
    for s,roi in sorted(boxes,key=lambda z:-z[0]):
        if any(np.linalg.norm(roi.reshape(2,2).mean(0)-k.reshape(2,2).mean(0))<.18*min(roi[2:]-roi[:2]) for _,k in keep):continue
        keep.append((s,roi))
    return keep[:4]


class ElectricalScene:
    def __init__(self,reader):
        self.reader=reader

    @cached_property
    def numerals(self):
        import torch
        with (self.reader.root/'models/engraved_numerals.torchscript').open('rb') as f:
            return torch.jit.load(f,map_location='cpu').eval()

    def recover(self,image,prior):
        if prior.get('value') is not None or prior.get('channels') or prior.get('display_state'):return prior
        target=self.reader.target_quantity
        panel=target in ('voltage','current') and prior.get('reason')=='requested_quantity_not_visible'
        padded=sharp_content(image) if not panel and prior.get('reason') in (
            'unsupported_or_uncertain_meter_family','Need one isolated dial','display_not_found') else None
        if not panel and padded is None:return prior
        scene=image if panel else image[padded[1]:padded[3],padded[0]:padded[2]]
        faces=proposals(scene,self.reader.electrical_reviewer.face,self.reader.device,panel)
        options=[]
        for score,box in faces:
            if panel:
                if score<.38:continue
                x,y,r,b=box;crop=image[y:b,x:r];s=600/max(crop.shape[:2])
                crop=cv2.resize(crop,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC)
                q=self.reader.pointer_candidate(crop)
                if (q.get('value') is None or q.get('scale_selection_uncertain')
                    or UNIT_QUANTITY.get(q.get('unit'))!=target or q.get('read_path')!='numbered_tick_grid'
                    or q.get('exact_labels',0)<3):continue
                from .dashboard_panel import place
                q=place(q,box,image.shape)
                q=dict(q,source_read_path=q['read_path'],read_path='requested_face_and_printed_scale')
            else:
                if not (self.reader.root/'models/engraved_numerals.torchscript').is_file():return prior
                from .engraved_scale_ocr import read_face
                box=box+np.tile(padded[:2],2)
                q=read_face(image,box,self.reader.pointer.ocr,self.numerals)
                if q is None or not quantity_matches(UNIT_QUANTITY.get(q.get('unit')),target):continue
            options.append((score,q,box))
        if not options:return prior
        _,q,box=options[0]
        for _,alt,other in options[1:]:
            if np.linalg.norm(box.reshape(2,2).mean(0)-other.reshape(2,2).mean(0))>.28*min(box[2:]-box[:2]):return prior
            span=np.ptp(q.get('observed_scale_interval') or q.get('anchor_values') or [0,0])
            if alt.get('unit')!=q.get('unit') or abs(alt['value']-q['value'])>.025*span:return prior
        return q
