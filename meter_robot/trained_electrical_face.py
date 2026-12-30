"""Make a second face proposal for a weak electrical reading and return full-frame coordinates."""
import cv2
import numpy as np
from .offline import pointer_candidate


def detect(image,model,device):
    size=np.array(image.shape[1::-1])
    boxes=model.predict(image,device=device,imgsz=416,verbose=False,conf=.18)[0].boxes
    if not len(boxes):return None
    confidence=float(boxes.conf[0]);raw=boxes.xyxy[0].cpu().numpy().reshape(2,2)
    margin=.045*(raw[1]-raw[0])
    box=np.rint(np.clip([raw[0]-margin,raw[1]+margin],0,size)).astype(int).ravel()
    return (box,confidence) if min(box[2:]-box[:2])>=40 else None


def read_crop(image,box,reader):
    size=np.array(image.shape[1::-1]);x,y,r,b=box
    crop=image[y:b,x:r];scale=620/max(crop.shape[:2])
    view=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    p=pointer_candidate(reader,view)
    if p.get('value') is None:return None
    p=dict(p);z=box[2:]-box[:2]
    if p.get('scale_evidence'):
        from .local_scale_interpolation import reframe_evidence
        p['scale_evidence']=reframe_evidence(p['scale_evidence'],box,image.shape)
    if p.get('registered_face_bbox') is not None:
        from .local_scale_interpolation import reframe_box
        p['registered_face_bbox']=reframe_box(p['registered_face_bbox'],box,image.shape)
    for key in ('pivot_xy_normalized','tip_xy_normalized','anchor_xy_normalized',
                'angular_center_xy_normalized','angular_up_xy_normalized'):
        if p.get(key) is not None:p[key]=((np.asarray(p[key])*z+box[:2])/size).tolist()
    if p.get('bbox') is not None:
        p['bbox']=((np.asarray(p['bbox'])*np.tile(z,2)+np.tile(box[:2],2))/np.tile(size,2)).tolist()
    else:p['bbox']=(box/np.tile(size,2)).tolist()
    p.pop('localization',None);p.pop('measurements',None)
    p['region_method']='trained_electrical_face'
    return p
