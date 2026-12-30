"""Propose a single electrical scale window before repeating the optical graduation check."""
from pathlib import Path

import numpy as np


class ElectricalWindow:
    def __init__(self, weights: Path, device):
        from meter_robot.inference_yolo import YOLO
        self.model = YOLO(str(weights))
        self.device = device

    def locate(self, image):
        h, w = image.shape[:2]
        pred = self.model.predict(image, device=self.device, imgsz=416, conf=.30, verbose=False)[0].boxes
        if len(pred) != 1:
            return None
        score = float(pred.conf[0].item())
        if score < .50:
            return None
        x, y, r, b = pred.xyxy[0].cpu().numpy()
        if min(r-x,b-y)<42:
            return None
        return np.array([max(0,int(x)),max(0,int(y)),min(w,int(np.ceil(r))),min(h,int(np.ceil(b)))]), score


def inspect_window(reader, image, window):
    located = window.locate(image)
    if located is None:
        return None
    from .electrical_scale import _tokens
    from .sector_print import read_graduations
    box, score = located
    x,y,r,b = box
    h,w = image.shape[:2]
    result = dict(bbox=(box/[w,h,w,h]).tolist(), region_method='electrical_scale_window',
                  region_confidence=score)
    if (r-x)*(b-y) < .85*w*h:
        crop = image[y:b,x:r]
        tokens = []
        for width,angle in ((680,0),(780,-18),(780,18)):
            tokens.extend(_tokens(reader.ocr,crop,width,angle))
        hit = read_graduations(crop,tokens)
        if hit is not None and hit.get('minor_ticks_verified'):
            numeric = reader.in_scene(reader.graduation_result(hit),box,image.shape,result['region_method'])
            return dict(numeric,region_confidence=score)
        if hit is None:
            colored = reader.colored_electrical_face(crop)
            if colored is not None:
                numeric = reader.in_scene(colored,box,image.shape,result['region_method'])
                return dict(numeric,region_confidence=score)
    return result
