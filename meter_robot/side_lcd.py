"""Recover sideways LCDs without assuming the direction of the displayed line."""
import numpy as np
from meter_robot import lcd_transfer as lcd
from meter_robot.lcd_orientation import indicators
from meter_robot.measurement_units import inspection_result


def panes(reader,a):
    # Find the glass and its principal row as an unordered pair of ends.
    # A 180 degree flip can change detection quality even when the same
    # physical rectangle is present. Test both stroke directions below.
    for side in (-90,90):
        for delta,size in ((0,832),(-3,832),(3,832),(-3,960),(3,960)):
            if reader._over_budget():return
            angle=side+delta
            v,_=lcd.rotate(a,angle)
            result=reader.lcd_screen.model.predict(v,imgsz=size,verbose=False,device=reader.device,
                                                  conf=.28,max_det=12)[0].boxes
            detections=list(zip(result.cls.cpu().tolist(),result.conf.cpu().tolist(),result.xyxy.cpu().numpy()))
            for tag,g,glass in detections:
                if tag!=0 or g<.60 or lcd.area(glass)<.012*v.shape[0]*v.shape[1]:continue
                candidates=[(q,b)for c,q,b in detections if c==1 and q>=.3 and
                            lcd.intersection(glass,b)>.90*lcd.area(b) and lcd.area(b)>.08*lcd.area(glass)]
                if len(candidates)!=1:continue
                q,b=candidates[0]
                if b[3]-b[1]<18 or not 1.4<(b[2]-b[0])/(b[3]-b[1])<5.8:continue
                yield dict(a=angle,s=size,q=q,g=g,box=b,glass=glass)
                def turn(b):
                    return np.tile(v.shape[1::-1],2)-b[[2,3,0,1]]
                yield dict(a=angle-2*side,s=size,q=q,g=g,box=turn(b),glass=turn(glass))


def review(reader,image,prior):
    if (not lcd.eligible(prior) or prior.get('value') is not None or prior.get('kind')!='digital'
            or prior.get('reason')!='display_not_found' or reader.target_quantity or reader._over_budget()
            or reader.lcd_screen is None or image.ndim!=3):return prior
    path=reader.root/'models/lcd_transfer.pt'
    if not path.is_file():return prior
    detections=list(panes(reader,image))
    if len(detections)<4 or reader._over_budget():return prior
    if not hasattr(reader,'_transfer_ocr'):
        reader._transfer_ocr=lcd.load(path,reader.device)
    answers=[]
    for direction in (-1,1):
        side=[p for p in detections if direction*p['a']>0]
        items=lcd.observe(image,side,reader._transfer_ocr,reader.device,reader._over_budget)
        answer=lcd.resolve(items)
        if not answer or reader._over_budget():continue
        word,point,t,n=answer
        if point is None or n<2:continue
        pane=side[t['proposal']]
        evidence=dict(angle=t['angle'],screen=t['glass'],straight_screen=pane['glass'],straight_row=pane['box'])
        dots,hold=indicators(image,evidence)
        if hold:return prior
        limit=.15*(pane['box'][3]-pane['box'][1])
        def close(pt):
            return np.linalg.norm((np.asarray(pt)-point)*image.shape[1::-1])<limit
        if len(dots)>1 or dots and not close(dots[0][1]):continue
        raw=word.lstrip('-')
        votes={s['proposal'] for s in items if s['confidence']>=.6 and s['text'].replace('.','')==word.replace('.','')
               for pos,pt in lcd.match_dot(raw,s) if pos==raw.index('.') and close(pt)}
        if len(votes)<2:continue
        answers.append(answer)
    if reader._over_budget() or len(answers)!=1:return prior
    word,point,t,n=answers[0]
    return inspection_result(dict(kind='digital',status='candidate',text=word,value=float(word),unit=None,
             estimate_only=True,read_path='sideways_lcd_register',screen_bbox=t['glass'],bbox=t['box'],
             primary_row_bbox=t['box'],decimal_point=point,rotation_deg=t['angle'],agreeing_proposals=n,
             classification=dict(family='digital',source='sideways_lcd_register'),
             instrument_type='digital_meter',confidence_calibrated=False,acceptance_passed=False,alarm=None))
