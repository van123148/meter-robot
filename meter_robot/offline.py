"""Local component reader for digital displays and single pointer dials."""
import os,json,math,argparse
from functools import cached_property
from pathlib import Path
import numpy as np
from meter_robot.fast_match import over_deadline
from meter_robot.reading import digital_consensus,parse_number,interpolate_visible_scale,assemble_symbols
from meter_robot.needle_geometry import refine_needle

def pointer_candidate(reader,image):
    """Read a provisional candidate before the owner checks its final target."""
    provisional=getattr(type(reader),'read_pointer_frame',None)
    if callable(provisional):
        return reader.read_pointer_frame(image)
    return reader.read_frame(image,'pointer')

class OfflineReader:
    def __init__(self,root=None,gpu=False,symbol_weights=None,pointer_enhanced=True):
        self.root=Path(root or Path(__file__).resolve().parents[1])
        os.environ['YOLO_CONFIG_DIR']=str(self.root/'.yolo')
        self.symbol_weights=symbol_weights or self.root/'models/digital_digits.pt'
        self.has_symbols=symbol_weights is not None
        self.gpu=gpu
        self.pointer_enhanced=pointer_enhanced
        self.mask_device=None if gpu else 'cpu'
        self.scale_reader=None
        self.window_detector=None

    @cached_property
    def drive_legend(self):
        from .drive_legend import DriveLegend
        return DriveLegend(self.root)

    @cached_property
    def electrical_feature_matcher(self):
        from .electrical_feature_matching import LearnedDialRegistration
        weights=self.root/'models/electrical_features.torchscript'
        if not weights.is_file():
            return None
        registration=getattr(self.scale_reader,'electrical_registration',None)
        if registration is not None:
            data=registration.d
        else:
            atlas=self.root/'models/electrical_print_registration.npz'
            if not atlas.is_file():
                return None
            with np.load(atlas,allow_pickle=False) as archive:
                data={key: archive[key] for key in ('print','unit_box','values','numerals','marks','units','pivot','detailed')}
        return LearnedDialRegistration(weights,data,'cuda' if self.gpu else 'cpu')

    @cached_property
    def needle_crossing(self):
        from .needle_strip import NeedleCrossing
        path=self.root/'models/needle_strip.pt'
        return NeedleCrossing(path,'cuda' if self.gpu else 'cpu') if path.is_file() else None

    @cached_property
    def digits(self):
        from meter_robot.inference_yolo import YOLO
        model=YOLO(str(self.symbol_weights))
        model.overrides['device']=self.mask_device
        return model

    @cached_property
    def pointer(self):
        from meter_robot.inference_yolo import YOLO
        model=YOLO(str(self.root/'models/pointer_keypoints.pt'))
        model.overrides['device']=self.mask_device
        return model

    @cached_property
    def ocr(self):
        import easyocr
        from .frame_ocr import FrameOCR
        return FrameOCR(easyocr.Reader(['en'],gpu=self.gpu,model_storage_directory=str(self.root/'models/ocr'),
                              user_network_directory=str(self.root/'models/ocr/user'),download_enabled=False,verbose=False))
    def read(self,path,kind='auto'):
        import cv2
        image=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),dtype=np.uint8),cv2.IMREAD_COLOR)
        if image is None:raise ValueError('Cannot decode image')
        return self.read_frame(image,kind)

    @cached_property
    def automatic(self):
        from .auto_reader import AutoMeterReader
        return AutoMeterReader(self.root,self.gpu,pointer_reader=self)

    def read_frame(self,image,kind='auto'):
        if kind=='auto':
            return self.automatic.read_frame(image)
        if kind=='pointer':
            from .local_scale_interpolation import review_candidate
            result=review_candidate(image,self.read_pointer_frame(image),self)
            result=self.automatic.review_scale_layout(image,result)
            result=self.automatic.review_voltage_graduations(image,result)
            return self.automatic.review_pressure_graduations(image,result)
        return self._read_frame(image,kind)

    def read_pointer_frame(self,image):
        """Internal candidate for the automatic reader's subsequent refinements."""
        kind='pointer'
        if not self.pointer_enhanced:
            return self._read_frame(image,kind)
        from .electrical_sequence import recheck
        from .electrical_refinement import refine
        from .circular_reading import enhance
        from .occluded_scale import recover_occluded_scale
        cache=getattr(self.ocr,'cache',None)
        token=cache.set({}) if (cache is not None and cache.get() is None) else None
        try:
            initial=self._read_frame(image,kind)
            if initial.get('reason')=='undivided_scale_interval' or over_deadline():
                return initial
            rechecked=recheck(self,image,initial)
            if over_deadline():
                return rechecked
            result=refine(self,image,rechecked)
            if over_deadline():
                return result
            enhanced=enhance(self,image,result)
            if over_deadline():
                return enhanced
            return recover_occluded_scale(image,enhanced,self.ocr)
        finally:
            if token is not None:cache.reset(token)

    def _read_frame(self,image,kind):
        import cv2
        h,w=image.shape[:2]
        result=dict(status='unreadable',value=None,unit=None,confidence=0,experimental=True)
        d=self.digits.predict(image,conf=.5,imgsz=640,verbose=False)[0] if kind!='pointer' else None
        result['kind']=kind
        if kind=='pointer' and self.pointer_enhanced:
            localization = {}
            if self.scale_reader is None:
                from .pointer_scale import PointerScaleReader
                self.scale_reader=PointerScaleReader(self.ocr, self.root, self.mask_device)
            improved=self.scale_reader.read_frame(image, localization=localization)
            if improved is not None:
                if improved.get('value') is None:
                    improved['localization'] = localization
                return improved
            result['localization'] = localization
        try:
            if kind=='digital':
                boxes=d.boxes.xyxy.cpu().numpy();classes=d.boxes.cls.cpu().numpy()
                if len(boxes)<2:raise ValueError('Insufficient detected digits')
                # Class-aware NMS can retain two labels for the same glyph.
                # Never concatenate competing labels into an extra digit.
                for i in range(len(boxes)):
                    for j in range(i+1,len(boxes)):
                        lo=np.maximum(boxes[i,:2],boxes[j,:2]);hi=np.minimum(boxes[i,2:],boxes[j,2:])
                        inter=float(np.prod(np.maximum(hi-lo,0)))
                        area_i=float(np.prod(boxes[i,2:]-boxes[i,:2]));area_j=float(np.prod(boxes[j,2:]-boxes[j,:2]))
                        if inter/max(area_i+area_j-inter,1e-9)>.5 and classes[i]!=classes[j]:
                            raise ValueError('Conflicting classes on the same character')
                digit_boxes=boxes[classes<10]
                if len(digit_boxes)<1:raise ValueError('No numeric digits')
                heights=digit_boxes[:,3]-digit_boxes[:,1];centers=(digit_boxes[:,1]+digit_boxes[:,3])/2
                if np.ptp(centers)>.5*np.median(heights):raise ValueError('Multiple rows or excessive perspective')
                order=np.argsort(boxes[:,0]);digit_string=''.join(str(int(classes[i])) for i in order if classes[i]<10)
                detected_text=assemble_symbols(boxes,classes,d.names)[0] if self.has_symbols else None
                if detected_text is not None:result['symbol_candidate']={'text':detected_text,'value':parse_number(detected_text)[1],'source':'symbol_detector','confirmed':False}
                margin=int(np.median(heights)*.3)
                x1=max(0,int(boxes[:,0].min())-margin);x2=min(w,int(boxes[:,2].max())+margin)
                y1=max(0,int(boxes[:,1].min())-margin);y2=min(h,int(boxes[:,3].max())+margin)
                crop=image[y1:y2,x1:x2]
                tokens=self.ocr.recognize(crop,horizontal_list=[[0,crop.shape[1],0,crop.shape[0]]],free_list=[],detail=1,decoder='beamsearch',allowlist='0123456789.+-')
                result['digit_string']=digit_string
                result['ocr_tokens']=[{'text':t,'confidence':float(c)} for _,t,c in tokens]
                text,value,conf=digital_consensus(digit_string,tokens)
                if detected_text is not None and text!=detected_text:raise ValueError('Symbol detector and OCR disagree on exact string')
                result['evidence']={'detector_string':detected_text,'ocr_string':text,'punctuation_cross_checked':detected_text is not None}
                result.update(status='candidate',value=value,text=text,confidence=min(conf,float(d.boxes.conf.min())),bbox=[x1/w,y1/h,x2/w,y2/h])
            else:
                r=self.pointer.predict(image,conf=.5,imgsz=416,verbose=False)[0]
                if self.pointer_enhanced:
                    localization['pose_boxes'] = r.boxes.xyxyn.cpu().tolist()
                if r.keypoints is None or len(r.keypoints.xy)!=1:raise ValueError('Need one isolated dial')
                points=r.keypoints.xy[0].cpu().tolist();scores=r.keypoints.conf[0].cpu().tolist()
                if min(scores)<.5:raise ValueError('Uncertain dial keypoints')
                points,geometry=refine_needle(image,points)
                result['needle_geometry']=geometry
                start,center,end,tip=points
                angle=lambda pt:math.atan2(pt[1]-center[1],pt[0]-center[0])%(2*math.pi)
                span=(angle(end)-angle(start))%(2*math.pi)
                if span<.3:raise ValueError('Ambiguous scale span')
                pf=((angle(tip)-angle(start))%(2*math.pi))/span
                if not 0<=pf<=1:raise ValueError('Pointer outside scale')
                radius=(math.dist(center,start)+math.dist(center,end))/2
                # OCR returns polygons in input coordinates. Bound its canvas on
                # high-resolution source photos and map polygons back to the frame.
                scale=min(1.,1280/max(w,h))
                view=(cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
                      if scale<1 else image)
                tokens=self.ocr.readtext(view,detail=1,paragraph=False)
                if scale<1:
                    tokens=[((np.asarray(box)/[view.shape[1]/w,view.shape[0]/h]).tolist(),word,conf)
                            for box,word,conf in tokens]
                anchors=[]
                for box,text,conf in tokens:
                    if conf<.8:continue
                    try:_,v=parse_number(text)
                    except ValueError:continue
                    p=np.mean(box,axis=0).tolist();rad=math.dist(center,p)
                    if not .45*radius<rad<1.25*radius:continue
                    f=((angle(p)-angle(start))%(2*math.pi))/span
                    if 0<=f<=1:anchors.append((f,v))
                interpolation=interpolate_visible_scale(anchors,pf)
                result.update(status='candidate',value=interpolation['value'],observed_scale_interval=interpolation['observed_range'],interpolation=interpolation,anchors=anchors,confidence=min(scores),bbox=[0,0,1,1])
            # Preserve exact visible units; do not guess a missing unit or silently convert it.
            units={text.strip() for _,text,conf in tokens if conf>=.8 and text.strip() in {'MPa','kPa','Pa','bar','psi','V','A','mA','kWh','Hz','rpm','°C'}}
            if len(units)==1:result['unit']=next(iter(units))
            if kind=='pointer' and self.pointer_enhanced and not result.get('unit'):
                result.update(status='unreadable',value=None,reason='missing_scale_unit')
            result['note']='Candidate only; unseen-instrument and full-reading acceptance pending'
        except ValueError as e:result['reason']=str(e)
        if kind=='pointer' and self.pointer_enhanced and result.get('value') is None:
            registered=self.scale_reader.registered_electrical_face(image)
            if registered is not None:return registered
            if over_deadline():return result
            colored=self.scale_reader.colored_electrical_face(image)
            if colored is not None:return colored
            if over_deadline():return result
            weights=self.root/'models/electrical_scale_window.pt'
            if weights.is_file():
                from .electrical_window import ElectricalWindow,inspect_window
                if self.window_detector is None:
                    self.window_detector=ElectricalWindow(weights,self.mask_device)
                window=inspect_window(self.scale_reader,image,self.window_detector)
                if window is not None:
                    if window.get('value') is not None:return window
                    if window.get('bbox') is not None:
                        localization['scale_window'] = window['bbox']
                    result.update(window)
            if over_deadline():return result
            from .center_zero import read_center_zero
            signed=read_center_zero(image,self.ocr)
            if signed is not None:return signed
            if over_deadline():return result
            from .red_sector import read_extended_red_bank
            red=read_extended_red_bank(image,self.ocr)
            if red is not None:return red
            if over_deadline():return result
            from .local_bracket import estimate_local_bracket
            estimate=estimate_local_bracket(self.scale_reader,self.pointer,image,localization)
            if estimate is not None:return estimate
        return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--image',required=True);p.add_argument('--kind',choices=['auto','digital','pointer'],default='auto');p.add_argument('--gpu',action='store_true');p.add_argument('--symbol-weights');a=p.parse_args()
    print(json.dumps(OfflineReader(gpu=a.gpu,symbol_weights=a.symbol_weights).read(a.image,a.kind),ensure_ascii=False))
if __name__=='__main__':main()
