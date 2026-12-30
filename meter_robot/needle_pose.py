"""Ordered visible-core pose and local optical shaft fitting, with no hidden hub."""
from pathlib import Path
import math
import os

import cv2
import numpy as np

from .needle_body import cross2


def ridge_centerline(image, points):
    """Locate transverse ridge centres before fitting; thick-needle edges are not axes."""
    p=np.asarray(points,float);delta=p[1]-p[0];length=np.linalg.norm(delta)
    u=delta/max(length,1.);normal=np.array([-u[1],u[0]])
    radius=max(4.,.075*length);offsets=np.linspace(-radius,radius,49)
    along=p[0]+np.linspace(.08,.92,54)[:,None]*delta
    loc=(along[:,None]+offsets[None,:,None]*normal).astype('float32')
    strips=cv2.remap(image.astype('float32'),loc[:,:,0],loc[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
    base=(strips[:,:3].mean(1)+strips[:,-3:].mean(1))/2
    dev=np.max(abs(strips-base[:,None]),axis=2)
    points_fit=[]
    for row,origin in zip(dev,along):
        score=row*np.exp(-.5*(offsets/(.60*radius))**2)
        peak=int(score.argmax());height=row[peak]
        if height<8 or peak<3 or peak>45:continue
        left=right=peak
        while left>0 and row[left-1]>.45*height:left-=1
        while right<len(row)-1 and row[right+1]>.45*height:right+=1
        if left==0 or right==len(row)-1:continue
        weights=np.maximum(0,row[left:right+1]-.35*height)**2
        offset=float(np.average(offsets[left:right+1],weights=weights))
        points_fit.append(origin+offset*normal)
    if len(points_fit)<32:return p,False
    vx,vy,x,y=cv2.fitLine(np.asarray(points_fit,np.float32),cv2.DIST_HUBER,0,.01,.01).ravel()
    direction=np.array([vx,vy]);direction*=1 if direction@u>=0 else -1
    if direction@u<math.cos(math.radians(5.)):return p,False
    center=np.array([x,y]);center+=direction*((p.mean(0)-center)@direction)
    if np.linalg.norm(center-p.mean(0))>.045*length:return p,False
    return np.array([center-direction*length/2,center+direction*length/2]),True


def refine_visible_segment(image, points):
    """Bounded line contrast search, preserving the learned visible-base order."""
    p = np.asarray(points, float); delta = p[1]-p[0]; length = np.linalg.norm(delta)
    if length < 16:
        return p, dict(applied=False, contrast=0., support=0.)
    theta = math.atan2(delta[1], delta[0]); center = p.mean(0)
    angles = theta+np.deg2rad(np.linspace(-25, 25, 101))
    shifts = np.linspace(-max(5, .15*length), max(5, .15*length), 25)
    a, shift = np.meshgrid(angles, shifts, indexing='ij'); a=a.ravel(); shift=shift.ravel()
    direction = np.column_stack((np.cos(a), np.sin(a))); normal = direction[:, ::-1]*[-1, 1]
    origins = center+shift[:, None]*normal
    loc = origins[:, None]+np.linspace(-.42, .42, 56)[None, :, None]*length*direction[:, None]
    photo = image.astype('float32')
    def sample(offset):
        xy = (loc+offset*normal[:, None]).astype('float32')
        return cv2.remap(photo, xy[:, :, 0], xy[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    core = (sample(-.55)+sample(0)+sample(.55))/3
    contrasts = []
    for side in (max(3, .025*length), max(5, .05*length), max(8, .085*length)):
        left, right = sample(side), sample(-side)
        # Symmetric background distinguishes a shaft from a simple panel edge.
        contrast = np.maximum(0, np.max(abs(core-(left+right)/2)-.35*abs(left-right), axis=2))
        contrasts.append(contrast)
    evidence = np.max(contrasts, axis=0)
    sorted_evidence = np.sort(evidence, axis=1)
    raw = sorted_evidence[:, 11:45].mean(1)
    scores = raw-.10*abs(np.rad2deg(a-theta))-.035*abs(shift)
    best = int(np.argmax(scores)); support=float(np.mean(evidence[best]>max(6., .35*raw[best])))
    angle_change=float(np.rad2deg(a[best]-theta)); offset=float(shift[best])
    edge = abs(angle_change)>24.5 or abs(offset)>max(5, .15*length)*.96
    info = dict(applied=bool(raw[best]>=8 and support>=.68 and not edge), contrast=float(raw[best]),
                support=support, angle_change_degrees=angle_change, offset_px=offset,
                boundary_optimum=bool(edge))
    if not info['applied']:
        return p, info
    fitted=np.array([origins[best]-.5*length*direction[best], origins[best]+.5*length*direction[best]])
    fitted,refined=ridge_centerline(image,fitted)
    info['ridge_center_refined']=refined
    return fitted, info


class NeedlePose:
    def __init__(self, weights, device='cpu', thresholds=None):
        os.environ.setdefault('YOLO_CONFIG_DIR', str(Path(__file__).resolve().parents[1]/'Ultralytics'))
        from meter_robot.inference_yolo import YOLO
        self.net=YOLO(str(weights)); self.device=device
        self.thresholds=dict(min_detector=.45, min_keypoint=.60, min_contrast=12., min_support=.90,
                             max_competing_ratio=.50, direction_enabled=True)
        self.thresholds.update(thresholds or {})

    def observe(self, image, dial_box_xyxy=None, candidates=None):
        h,w=image.shape[:2];box=np.array(dial_box_xyxy if dial_box_xyxy is not None else [0,0,w,h],float)
        box=np.rint(np.clip(box,0,[w,h,w,h])).astype(int)
        result=dict(segments=[], candidate_scores=[], selected_candidate_index=None, dial_box_xyxy=box.tolist(),
                    coordinate_system='original_image_pixels', model='needle_body', backend='visible_core_pose', pivot_inferred=False)
        if min(box[2:]-box[:2])<20:
            result['reason']='dial_region_too_small';return result
        crop=image[box[1]:box[3],box[0]:box[2]]
        detections=self.net.predict(crop,imgsz=416,conf=.12,device=self.device,verbose=False,rect=False)[0]
        if detections.keypoints is None or not len(detections.boxes):
            return result
        proposals=[]
        for i in range(min(6,len(detections.boxes))):
            points=detections.keypoints.xy[i].cpu().numpy()
            if points.shape!=(2,2):continue
            scores=detections.keypoints.conf[i].cpu().numpy();confidence=float(detections.boxes.conf[i])
            length=np.linalg.norm(points[1]-points[0])
            if length<max(12,.07*min(crop.shape[:2])):continue
            fitted,evidence=refine_visible_segment(crop,points)
            quality=confidence*float(np.min(scores))
            proposals.append(dict(points=(fitted+box[:2]).tolist(), raw_points=(points+box[:2]).tolist(),
                                  score=quality,rank=quality,detector_score=confidence,keypoint_score=float(np.min(scores)),
                                  coverage=evidence['support'],optical_fit=evidence,length_px=float(length),
                                  direction_alignment=None,direction_magnitude=None,score_kind='uncalibrated'))
        proposals.sort(key=lambda r:-r['rank'])
        for row in proposals:
            points=np.asarray(row['points']);u=points[1]-points[0];u/=max(np.linalg.norm(u),1.)
            competitors=[]
            for other in proposals:
                if other is row:continue
                q=np.asarray(other['points']);v=q[1]-q[0];v/=max(np.linalg.norm(v),1.)
                if abs(u@v)<.995 or abs(cross2(u,q.mean(0)-points.mean(0)))>.02*max(crop.shape[:2]):
                    competitors.append(other['rank'])
            row['competing_rank']=max(competitors,default=0.)
            t=self.thresholds;e=row['optical_fit']
            row['axis_reliable']=bool(row['detector_score']>=t['min_detector'] and row['keypoint_score']>=t['min_keypoint']
                and e['applied'] and e['contrast']>=t['min_contrast'] and e['support']>=t['min_support']
                and row['competing_rank']<t['max_competing_ratio']*row['rank'])
            row['direction_reliable']=bool(row['axis_reliable'] and t['direction_enabled'])
            row['origin_kind']='visible_base' if row['direction_reliable'] else 'undirected_visible_segment'
        result['segments']=proposals
        for i,candidate in enumerate(candidates or []):
            p=np.asarray(candidate,float);u=p[1]-p[0];length=np.linalg.norm(u)
            best=0.;coverage=0.;reliable=False
            if length>4:
                u/=length
                for row in proposals:
                    q=np.asarray(row['points']);v=q[1]-q[0];v/=max(1,np.linalg.norm(v))
                    angle=math.degrees(math.acos(float(np.clip(abs(u@v),-1,1))))
                    offset=abs(cross2(u,q.mean(0)-p.mean(0)))/max(crop.shape[:2])
                    agreement=math.exp(-.5*(angle/4)**2-.5*(offset/.025)**2)
                    score=row['score']*agreement
                    if score>best:
                        best=score;coverage=row['coverage'];reliable=bool(row['axis_reliable'] and agreement>=.75)
            result['candidate_scores'].append(dict(index=i,score=best,coverage=coverage,
                 axis_reliable=reliable,length_px=float(length),score_kind='uncalibrated_pose_axis_agreement'))
        ranked=sorted(result['candidate_scores'],key=lambda r:-r['score'])
        if ranked and ranked[0]['axis_reliable'] and ranked[0]['score']>.45 and (len(ranked)==1 or ranked[0]['score']-ranked[1]['score']>.15):
            result['selected_candidate_index']=ranked[0]['index']
        return result
