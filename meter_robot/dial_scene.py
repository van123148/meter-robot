"""Localize a dial and estimate its needle direction from two independently trained masks."""
import cv2
import numpy as np
from .fast_match import frame_cache, image_digest
from .pointer_mask import SIZE, dial_geometry


def distinct_faces(boxes):
    """A detector can return the bezel and a second box around its central arc."""
    result=[]
    for box in sorted(boxes,key=lambda b:-int(np.prod(b[2:]-b[:2]))):
        width=box[2:]-box[:2];centre=(box[:2]+box[2:])*.5
        for outer in result:
            overlap=np.maximum(0,np.minimum(outer[2:],box[2:])-np.maximum(outer[:2],box[:2])).prod()
            centered=np.all(abs(centre-(outer[:2]+outer[2:])*.5)<.29*(outer[2:]-outer[:2]))
            if centered and overlap>=.91*np.prod(width):break
        else:result.append(box)
    return result


def face_geometry(image, mask):
    """Use a visible needle and a corroborating hub in an independently detected face."""
    y,x=np.nonzero(mask>.48)
    if len(x)<18:return None
    points=np.column_stack((x,y)).astype(np.float32)
    vx,vy,px,py=cv2.fitLine(points,cv2.DIST_HUBER,0,.01,.01).ravel()
    axis=np.array([vx,vy]);normal=np.array([-vy,vx]);origin=np.array([px,py])
    distance=np.abs((points-origin)@normal)
    if np.median(distance)>SIZE*.033:return None
    middle=np.array([SIZE/2,SIZE/2])
    gray=cv2.cvtColor(cv2.resize(image,(SIZE,SIZE)),cv2.COLOR_BGR2GRAY)
    circles=cv2.HoughCircles(cv2.GaussianBlur(gray,(3,3),.8),cv2.HOUGH_GRADIENT,1.,8,
                            param1=88,param2=15,minRadius=3,maxRadius=19)
    hubs=[]
    for cx,cy,r in ([] if circles is None else circles[0]):
        center=np.array([cx,cy])
        offset=np.linalg.norm(center-middle)
        lateral=abs((center-origin)@normal)
        if offset<SIZE*.16 and lateral<max(3,r*.65):
            hubs.append((offset+2*lateral,center))
    if not hubs:return None
    center=min(hubs,key=lambda item:item[0])[1]
    on_line=points[distance<=max(3.,np.quantile(distance,.7))]
    extent=(on_line-center)@axis
    lo,hi=np.quantile(extent,[.015,.985])
    far,short=(hi,-lo) if hi>-lo else (-lo,hi)
    if far<SIZE*.20 or short>.70*far or np.min(np.abs(extent))>SIZE*.18:return None
    tip=center+(hi if hi>-lo else lo)*axis
    transform=np.eye(2)/(SIZE*.39)
    delta=tip-center
    return center,transform,tip,float(np.arctan2(delta[1],delta[0])%(2*np.pi))


class DialScene:
    def __init__(self,model_dir,device):
        from meter_robot.inference_yolo import YOLO
        self.detector=YOLO(model_dir/'eth_gauge_detection_model.pt')
        self.segmenter=YOLO(model_dir/'eth_segmentation_model.pt')
        self.device=device

    def faces(self,image):
        cache=frame_cache()
        cache_key=None
        if cache is not None and isinstance(image,np.ndarray):
            cache_key=('dial_scene_faces',id(self),image_digest(image))
            if cache_key in cache:
                return [b.copy() for b in cache[cache_key]]
        det=self.detector.predict(image,device=self.device,imgsz=640,conf=.32,verbose=False)[0].boxes
        h,w=image.shape[:2]
        choices=[]
        for box,conf in zip(det.xyxy.cpu().numpy(),det.conf.cpu().numpy()):
            width,height=box[2:]-box[:2]
            if min(width,height)<40 or not .42<width/height<2.4:continue
            choices.append((box,float(conf),width*height))
        if not choices:
            if cache is not None and cache_key is not None:cache[cache_key]=[]
            return []
        best=max(a for _,_,a in choices)
        regions=[]
        for box,conf,area in choices:
            if area<.20*best or conf<.50:continue
            pad=(box[2:]-box[:2])*.06
            a=np.maximum(0,np.floor(box[:2]-pad)).astype(int)
            b=np.minimum([w,h],np.ceil(box[2:]+pad)).astype(int)
            regions.append(np.r_[a,b])
        out=distinct_faces(regions)[:3]
        if cache is not None and cache_key is not None:
            cache[cache_key]=[b.copy() for b in out]
        return out

    def geometry(self,image,ticks,local_mask):
        pred=self.segmenter.predict(image,device=self.device,imgsz=640,conf=.41,verbose=False)[0]
        if pred.masks is None:return None
        h,w=image.shape[:2]
        options=[]
        for points,score in zip(pred.masks.xy,pred.boxes.conf.cpu().numpy()):
            if len(points)<3:continue
            mask=np.zeros((SIZE,SIZE),np.float32)
            cv2.fillPoly(mask,[np.round(points/[w,h]*SIZE).astype(np.int32)],1.)
            overlap=float(local_mask[mask>0].mean()) if mask.any() else 0.
            geom=dial_geometry(ticks,mask)
            if geom is None:
                geom=face_geometry(image,mask)
            if geom is None:continue
            options.append((float(score)*(.5+overlap),geom))
        if not options:return None
        options.sort(key=lambda o:-o[0])
        if len(options)>1 and options[1][0]>.70*options[0][0]:return None
        return options[0][1]
