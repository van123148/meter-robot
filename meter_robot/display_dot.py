"""Read a decimal point directly from a cropped digital display."""
import os
from pathlib import Path

import cv2
import numpy as np
from .decimal_reader import gap_features
from .reading import assemble_symbols

ROOT = Path(__file__).resolve().parents[1]


def display_bounds(boxes, shape):
    height = np.median(boxes[:, 3] - boxes[:, 1])
    lo = np.floor(boxes[:, :2].min(axis=0) - height * .25).astype(int)
    hi = np.ceil(boxes[:, 2:].max(axis=0) + height * .25).astype(int)
    return (*np.maximum(lo, 0), *np.minimum(hi, shape[1::-1]))


class DisplayDotReader:
    reject_overlapping_glyphs = False
    def __init__(self,device=None):
        os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.yolo'))
        from meter_robot.inference_yolo import YOLO
        self.digits = YOLO(ROOT / 'models/digital_digits.pt')
        self.dots = YOLO(ROOT / 'models/display_dot.pt')
        self.symbols = YOLO(ROOT / 'models/digital_symbols.pt')
        if device is not None:
            for detector in (self.digits,self.dots,self.symbols):
                detector.overrides['device']=device
        self.gaps = cv2.ml.SVM_load(os.path.relpath(ROOT / 'models/lcd_decimal_gap.xml'))

    def read(self, path, kind='digital'):
        if kind != 'digital':
            raise ValueError('Select --kind digital')
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Cannot decode image')
        return self.read_frame(image)

    def read_frame(self, image):
        result = dict(kind='digital', status='unreadable', value=None, unit=None,
                      alarm=None, acceptance_passed=False)
        digits = self.digits.predict(image, imgsz=640, conf=.5, verbose=False)[0].boxes
        boxes = digits.xyxy.cpu().numpy()
        if len(boxes) < 2:
            return self.integer_candidate(image, result)
        # A decimal point cannot turn two different baselines into one measurement.
        heights=boxes[:,3]-boxes[:,1]
        if np.ptp(boxes[:,[1,3]].mean(axis=1))>.60*np.median(heights):
            return dict(result,reason='digits_on_separate_rows')
        if self.reject_overlapping_glyphs:
            # Class-aware NMS can return two labels for one seven-segment cell.
            lo=np.maximum(boxes[:,None,:2],boxes[None,:,:2])
            hi=np.minimum(boxes[:,None,2:],boxes[None,:,2:])
            intersection=np.maximum(hi-lo,0).prod(axis=2)
            area=(boxes[:,2:]-boxes[:,:2]).prod(axis=1)
            overlap=intersection/np.maximum(area[:,None]+area[None,:]-intersection,1.)
            if np.any(np.triu(overlap,1)>.55):
                return dict(result,reason='overlapping_glyphs')
        centers = (boxes[:, 0] + boxes[:, 2]) / 2
        order = np.argsort(centers)
        string = ''.join(str(int(v)) for v in digits.cls.cpu().numpy()[order])
        result['digit_string'] = string
        x, y, right, bottom = display_bounds(boxes, image.shape)
        h, w = image.shape[:2]
        result['bbox'] = [x/w, y/h, right/w, bottom/h]
        points = self.dots.predict(image[y:bottom, x:right], imgsz=512, conf=.5,
                                   verbose=False)[0].boxes
        index = None
        if len(points) == 1:
            px = float(points.xywh[0, 0]) + x
            index = int((centers < px).sum())
            result.update(decimal_method='dot_box', dot_confidence=float(points.conf[0]))
        elif len(points) == 0:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            ordered = boxes[order]
            features = np.array([gap_features(gray, a, b)
                                 for a, b in zip(ordered, ordered[1:])], np.float32)
            positives = np.flatnonzero(self.gaps.predict(features)[1].ravel() == 1)
            if len(positives) == 1:
                index = int(positives[0]) + 1
                result['decimal_method'] = 'gap_classifier'
            elif len(positives) == 0:
                return self.integer_candidate(image, result)
        if index is not None and 0 < index < len(string):
            text = string[:index] + '.' + string[index:]
            result.update(status='candidate', value=float(text), text=text)
        return result

    def integer_candidate(self, image, result):
        # Read the full scene at higher resolution so a short fragment in the
        # first pass cannot by itself become an integer.
        reference = None
        for model in (self.digits, self.symbols):
            pred = model.predict(image, imgsz=1280, conf=.5, agnostic_nms=True,
                                 verbose=False)[0]
            boxes = pred.boxes.xyxy.cpu().numpy()
            if len(boxes) < 2:
                return result
            try:
                text, value = assemble_symbols(boxes, pred.boxes.cls.cpu().numpy(), model.names)
            except ValueError:
                return result
            if not text.isdecimal():
                return result
            ordered = boxes[np.argsort(boxes[:,0])]
            if reference is None:
                reference = (text, ordered)
                continue
            previous, locations = reference
            if text != previous:
                return result
            # Both passes must be reading the same physical glyphs.
            centers = (ordered[:,:2] + ordered[:,2:]) / 2
            original = (locations[:,:2] + locations[:,2:]) / 2
            if np.any(np.abs(centers-original) > .4*(locations[:,2:]-locations[:,:2])):
                return result

        x,y,right,bottom = display_bounds(ordered,image.shape)
        crop = image[y:bottom,x:right]
        # A faint dot vetoes the integer even below the decimal reporting threshold.
        if len(self.dots.predict(crop, imgsz=512, conf=.1, verbose=False)[0].boxes):
            return result
        h,w = image.shape[:2]
        result.update(status='candidate', text=text, value=value, digit_string=text,
                      decimal_method='integer_symbol_agreement', bbox=[x/w,y/h,right/w,bottom/h])
        return result
