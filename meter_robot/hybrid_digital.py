"""Digit detector + local VLM agreement. Punctuation still needs real validation."""
import os,json,re,time
from pathlib import Path
from meter_robot.reading import parse_number


def cross_check(digit_string, candidate):
    result=dict(candidate)
    result.update(acceptance_passed=False,alarm=None)
    try:
        extracted=False
        if candidate.get('status')=='candidate':text,value=parse_number(candidate['text'])
        else:
            # Some VLM transcriptions include visible tariff labels or a unit.
            # Extract one existing numeric token, never join separated numbers.
            raw=candidate.get('raw','').strip()
            if raw.startswith('```'):raw=raw.split('\n',1)[1].rsplit('```',1)[0]
            transcription=json.loads(raw).get('text')
            if not isinstance(transcription,str):raise ValueError('VLM did not return a readable transcription')
            tokens=re.findall(r'(?<![\d.])[+-]?\d+(?:\.\d+)?(?![\d.])',transcription)
            matching=[t for t in tokens if ''.join(c for c in t if c.isdigit())==digit_string]
            if len(matching)!=1:raise ValueError('No unique numeric token agrees with detector')
            text,value=parse_number(matching[0]);extracted=True
        if not digit_string or ''.join(c for c in text if c.isdigit())!=digit_string:
            raise ValueError('Digit detector and VLM disagree')
        result.pop('reason',None)
        result.update(status='candidate',text=text,value=value,evidence={'digit_detector':digit_string,'vlm_string':text,'digit_agreement':True,'numeric_token_extracted':extracted,'punctuation_independently_confirmed':False})
    except (ValueError,KeyError,TypeError,AttributeError) as error:
        result['vlm_candidate']={k:candidate.get(k) for k in ['text','value']}
        result.pop('text',None)
        result.update(status='unreadable',value=None,reason=str(error))
    return result


class HybridDigitalReader:
    def __init__(self):
        from meter_robot.local_vlm import LocalVLMReader
        root=Path(__file__).resolve().parents[1]
        os.environ['YOLO_CONFIG_DIR']=str(root/'.yolo')
        from meter_robot.inference_yolo import YOLO
        self.digits=YOLO(str(root/'models/digital_digits.pt'))
        self.vlm=LocalVLMReader()

    def read(self,path,kind='digital'):
        if kind!='digital':raise ValueError('hybrid-digital requires --kind digital')
        return self._read(str(path),lambda: self.vlm.read(path,'digital'))

    def read_frame(self,image):
        return self._read(image,lambda: self.vlm.read_frame(image,'digital'))

    def _read(self,source,transcribe):
        started=time.perf_counter()
        prediction=self.digits.predict(source,imgsz=640,conf=.5,verbose=False)[0]
        order=prediction.boxes.xyxy[:,0].argsort().cpu().tolist()
        digits=''.join(str(int(prediction.boxes.cls[i])) for i in order)
        # Do not silently drop an overlapping alternate class; string mismatch rejects it.
        result=cross_check(digits,transcribe())
        result['vlm_latency_ms']=result.get('latency_ms')
        result['latency_ms']=1000*(time.perf_counter()-started)
        result['engine']='hybrid-digital'
        return result
