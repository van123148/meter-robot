"""Recover the main register inside an LCD or an illuminated LED display."""
from collections import Counter
import cv2
import numpy as np
import torch
from .display_search import AutoDisplayReader
from .display_dot import ROOT, display_bounds
from .reading import assemble_symbols
from .row_ctc import RowCTC,prep,decode


def luminous_display(image):
    """Propose a single horizontally grouped region of bright red segments."""
    h,w=image.shape[:2]
    scale=min(1.,720/max(w,h))
    small=cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    blue,green,red=cv2.split(small.astype(np.int16))
    mask=((red>90)&(red-green>40)&(red-blue>35)).astype(np.uint8)*255
    bridge=max(9,round(small.shape[1]*.045))
    joined=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_RECT,(bridge,5)))
    contours,_=cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]
    for contour in contours:
        x,y,bw,bh=cv2.boundingRect(contour)
        if not 1.1<bw/bh<8 or bh<12 or bw<32:continue
        ys,xs=np.nonzero(mask[y:y+bh,x:x+bw])
        if len(xs)<.07*bw*bh:continue
        boxes.append(np.array([x+xs.min(),y+ys.min(),x+xs.max()+1,y+ys.max()+1])/scale)
    boxes.sort(key=lambda b:-np.prod(b[2:]-b[:2]))
    if boxes and (len(boxes)==1 or np.prod(boxes[0][2:]-boxes[0][:2])>8*np.prod(boxes[1][2:]-boxes[1][:2])):
        return boxes[0]
    return None


class MainRowReader(AutoDisplayReader):
    reject_overlapping_glyphs = True
    def __init__(self,device=None):
        super().__init__(device=device)
        from meter_robot.inference_yolo import YOLO
        self.row_model=YOLO(ROOT/'models/main_row_digits.pt')
        if device is not None:self.row_model.overrides['device']=device
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.ctc=RowCTC().to(self.device).eval()
        self.ctc.load_state_dict(torch.load(ROOT/'models/row_ctc.pt',map_location=self.device,weights_only=True))

    def transcribe_bounds(self,image,box):
        h,w=image.shape[:2]
        views=[]
        for mx,my in ((.02,.06),(.10,.16)):
            pad=(box[2:]-box[:2])*[mx,my]
            l,t=np.maximum(0,np.floor(box[:2]-pad)).astype(int)
            r,b=np.minimum([w,h],np.ceil(box[2:]+pad)).astype(int)
            views.append(prep(image[t:b,l:r]))
        with torch.inference_mode():
            logits=self.ctc(torch.from_numpy(np.stack(views))[:,None].to(self.device))
        return decode(logits)

    def read_view(self,crop):
        pred=self.row_model.predict(crop,imgsz=480,conf=.35,agnostic_nms=True,verbose=False)[0]
        boxes=pred.boxes.xyxy.cpu().numpy()
        classes=pred.boxes.cls.cpu().numpy()
        if len(boxes)<2:return None
        try:
            text,_=assemble_symbols(boxes,classes,pred.names)
        except ValueError:
            return None
        digits=boxes[classes<10]
        if len(digits)<2:return None
        centers=np.sort((digits[:,0]+digits[:,2])/2)
        pitches=np.diff(centers)
        if max(pitches)>1.7*np.median(pitches) or min(pitches)<.4*np.median(pitches):
            return None
        if len(pitches)>=3 and max(pitches)>1.65*min(pitches):
            return None
        return text,digits

    def read_frame(self,image):
        result=super().read_frame(image)
        if result.get('text') is not None:return result
        h,w=image.shape[:2]
        if result.get('displays_found')==1:
            box=np.array(result['bbox'])*[w,h,w,h]
        elif result.get('displays_found')==0:
            box=luminous_display(image)
            if box is None:return result
        else:return result
        size=box[2:]-box[:2]
        if size[0]<64 or size[1]<16:return result
        views=[]
        for mx,my in ((0,0),(.08,.15),(.16,.22),(.36,.38)):
            pad=size*[mx,my]
            l,t=np.maximum(0,np.floor(box[:2]-pad)).astype(int)
            r,b=np.minimum([w,h],np.ceil(box[2:]+pad)).astype(int)
            sample=self.read_view(image[t:b,l:r])
            if sample:
                text,boxes=sample
                views.append((text,boxes+[l,t,l,t]))
        if not views:return result
        counts=Counter(t for t,_ in views)
        eligible=set()
        ctc_strings=set()
        for candidate,boxes in views:
            bounds=np.r_[boxes[:,:2].min(axis=0),boxes[:,2:].max(axis=0)]
            strings=self.transcribe_bounds(image,bounds)
            ctc_strings.update(strings)
            digits=candidate.replace('.','')
            if any(s.replace('.','')==digits for s in strings):
                eligible.add(digits)
        for candidate,n in counts.items():
            if n<3 or candidate.replace('.','') in eligible:continue
            boxes=next(b for t,b in views if t==candidate)
            pad=.4*np.median(boxes[:,3]-boxes[:,1])
            l,t=np.maximum(0,np.floor(boxes[:,:2].min(0)-pad)).astype(int)
            r,b=np.minimum([w,h],np.ceil(boxes[:,2:].max(0)+pad)).astype(int)
            pred=self.symbols.predict(image[t:b,l:r],conf=.4,imgsz=640,agnostic_nms=True,verbose=False)[0]
            try:
                legacy,_=assemble_symbols(pred.boxes.xyxy.cpu().numpy(),pred.boxes.cls.cpu().numpy(),pred.names)
            except ValueError:
                continue
            if legacy==candidate:eligible.add(candidate.replace('.',''))
        if len(eligible)!=1:return result
        digits=eligible.pop()
        point_votes={t:n for t,n in counts.items() if '.' in t and t.replace('.','')==digits}
        if len(point_votes)>1:return result
        text=next(iter(point_votes),digits)
        # A longer transcription beginning with the same digits can signal
        # a partly obscured right edge. Do not publish the visible prefix.
        alternatives=set(counts)|ctc_strings
        if any(t.replace('.','').startswith(digits) and len(t.replace('.',''))>len(digits) for t in alternatives):
            return result
        boxes=next(b for t,b in views if t==text)
        l,t,r,b=display_bounds(boxes,image.shape)
        points=self.dots.predict(image[t:b,l:r],imgsz=512,conf=.35,verbose=False)[0].boxes
        boxes=boxes[np.argsort(boxes[:,0])]
        centers=(boxes[:,0]+boxes[:,2])/2
        gaps=set()
        for px,py,_,_ in points.xywh.cpu().numpy():
            index=int((centers<px+l).sum())
            if 0<index<len(centers):
                pair=boxes[index-1:index+1]
                baseline=pair[:,3].mean()
                height=(pair[:,3]-pair[:,1]).mean()
                if baseline-.3*height<=py+t<=baseline+.2*height:gaps.add(index)
        if point_votes:
            if point_votes[text]<2 and gaps!={text.index('.')}:return result
        elif gaps or any(s.replace('.','')==digits and '.' in s for s in ctc_strings):
            return result
        result.pop('reason',None)
        result.update(text=text,value=float(text),status='candidate',read_path='main_row',
                      digit_string=''.join(c for c in text if c.isdigit()),bbox=(box/[w,h,w,h]).tolist(),
                      displays_found=1,decimal_method='row_detector_ctc_agreement')
        return result
