"""Locate one LCD in a full scene, then read from native camera pixels."""
import cv2
import numpy as np
from .display_dot import DisplayDotReader, ROOT
from .reading import assemble_symbols

def iou(a,b):
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return inter/max(1,(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-inter)

class DisplaySearchReader(DisplayDotReader):
    def __init__(self,device=None):
        super().__init__(device=device)
        from meter_robot.inference_yolo import YOLO
        self.locator=YOLO(ROOT/'models/display_location.pt')
        if device is not None:self.locator.overrides['device']=device

    def locate(self,image):
        h,w=image.shape[:2]
        def detect(tile, ox=0, oy=0):
            det=self.locator.predict(tile,imgsz=640,conf=.45,verbose=False)[0].boxes
            return [(float(score),box+np.array([ox,oy,ox,oy])) for score,box in
                    zip(det.conf.cpu().numpy(),det.xyxy.cpu().numpy())]
        found=detect(image)
        if not found and max(w,h)>=640:
            # Each of four tiles covers 60% of each side; the overlap shelters
            # displays that straddle the middle. Ignore predictions cut by a seam.
            tw,th=round(.6*w),round(.6*h)
            for y in (0,h-th):
                for x in (0,w-tw):
                    for score,b in detect(image[y:y+th,x:x+tw],x,y):
                        if ((x and b[0]<x+3) or (y and b[1]<y+3) or
                            (x+tw<w and b[2]>x+tw-3) or (y+th<h and b[3]>y+th-3)):
                            continue
                        found.append((score,b))
        unique=[]
        for score,b in sorted(found,key=lambda pair:-pair[0]):
            if all(iou(b,prior)<.45 for _,prior in unique):
                unique.append((score,b))
        return unique

    def read_frame(self,image):
        h,w=image.shape[:2]
        found=self.locate(image)
        result=dict(kind='digital',status='unreadable',value=None,unit=None,
                    alarm=None,acceptance_passed=False,displays_found=len(found))
        if len(found)!=1:
            result['reason']='multiple_displays' if found else 'display_not_found'
            return result
        score,box=found[0]
        result.update(bbox=(box/[w,h,w,h]).tolist(),display_confidence=score)
        bw,bh=box[2:]-box[:2]
        if bw<64 or bh<16:
            result['reason']='display_too_small'
            return result
        pad=np.array([bw*.08,bh*.15])
        l,t=np.maximum(0,np.floor(box[:2]-pad)).astype(int)
        r,b=np.minimum([w,h],np.ceil(box[2:]+pad)).astype(int)
        crop=image[t:b,l:r]
        reading=super().read_frame(crop)
        if reading.get('text') and reading['decimal_method']!='integer_symbol_agreement':
            # Window borders and LCD legends can look like dots. Cross-check
            # the complete signed/punctuated string with the symbol detector.
            pred=self.symbols.predict(crop,imgsz=640,conf=.5,agnostic_nms=True,verbose=False)[0]
            try:
                check,_=assemble_symbols(pred.boxes.xyxy.cpu().numpy(),pred.boxes.cls.cpu().numpy(),pred.names)
            except ValueError:
                check=None
            if check!=reading['text']:
                return dict(result,reason='window_transcriptions_disagree')
        if reading.get('text') is None and crop.shape[1]>=192:
            # Reduce sensor texture around LCD segments at two sampling scales.
            # Require independent agreement within each integer read as well as
            # exact agreement across sizes. Preserve decimal ambiguity as a rejection.
            votes=[]
            for width in (160,192):
                height=max(1,round(crop.shape[0]*width/crop.shape[1]))
                view=cv2.resize(crop,(width,height),interpolation=cv2.INTER_AREA)
                candidate=super().read_frame(view)
                if candidate.get('decimal_method')!='integer_symbol_agreement':
                    break
                votes.append(candidate)
            if len(votes)==2 and votes[0]['text']==votes[1]['text']:
                reading=dict(votes[0],verified_widths=[160,192])
        reading.pop('bbox',None)
        return result | reading


class AutoDisplayReader(DisplaySearchReader):
    """Keep close-up readings and search the original scene after rejection."""
    def read_frame(self,image):
        direct=DisplayDotReader.read_frame(self,image)
        if direct.get('text') is not None:
            return dict(direct,read_path='direct')
        return dict(super().read_frame(image),read_path='display_search')
