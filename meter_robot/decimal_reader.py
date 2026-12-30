"""Recognize a visible decimal in the gaps between detected LCD digits."""
import os
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def gap_features(gray, left, right):
    # Follow the local baseline through oblique displays.
    x0, x1 = (left[0]+left[2])/2, (right[0]+right[2])/2
    height = max(2., (left[3]-left[1]+right[3]-right[1])/2)
    u, v = np.meshgrid(np.linspace(.05,.95,48), np.linspace(-.32,.12,32))
    x = x0 + u*(x1-x0)
    y = left[3] + u*(right[3]-left[3]) + v*height
    patch = cv2.remap(gray,x.astype('float32'),y.astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    # Local differences preserve small dark segments despite changes in LCD backlight.
    diff = cv2.morphologyEx(patch,cv2.MORPH_BLACKHAT,np.ones((9,9),np.uint8)).astype('float32')
    diff /= max(8., np.percentile(diff,99))
    compact = cv2.resize(np.minimum(diff,1.5),(16,12),interpolation=cv2.INTER_AREA)
    return compact.ravel()

class DecimalReader:
    def __init__(self):
        os.environ['YOLO_CONFIG_DIR']=str(ROOT/'.yolo')
        from meter_robot.inference_yolo import YOLO
        self.detector=YOLO(str(ROOT/'models/digital_digits.pt'))
        self.classifier=cv2.ml.SVM_load(os.path.relpath(ROOT/'models/lcd_decimal_gap.xml'))

    def read(self,path,kind='digital'):
        if kind!='digital':
            raise ValueError('Select --kind digital')
        image=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
        return self.read_frame(image)

    def read_frame(self,image):
        prediction=self.detector.predict(image,imgsz=640,conf=.5,verbose=False)[0]
        boxes=prediction.boxes.xyxy.cpu().numpy()
        order=np.argsort(boxes[:,0])
        boxes=boxes[order]
        digits=''.join(str(int(v)) for v in prediction.boxes.cls.cpu().numpy()[order])
        result=dict(kind='digital',value=None,status='unreadable',digit_string=digits,unit=None,alarm=None,acceptance_passed=False)
        if len(boxes)<2:return result
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        features=np.array([gap_features(gray,a,b) for a,b in zip(boxes,boxes[1:])],np.float32)
        positive=np.flatnonzero(self.classifier.predict(features)[1].ravel()==1)
        if len(positive)==1:
            idx=int(positive[0])+1
            text=digits[:idx]+'.'+digits[idx:]
            result.update(text=text,value=float(text),status='candidate')
        return result
