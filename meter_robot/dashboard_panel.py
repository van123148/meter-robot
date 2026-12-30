"""Associate a verified rotation reading with its own instrument in a dashboard photo."""
from functools import cached_property
import re

import cv2
import numpy as np

from .dashboard_pose import bezel_candidates, face_tokens, ring_glyphs
from .measurement_units import UNIT_QUANTITY, quantity_matches
from .panel_ring import numbered_ring, read_legend, read_numbered_ring, ring_box
from .offline import pointer_candidate


class PanelDetector:
    def __init__(self,weights,device):
        self.weights=weights
        self.device=device

    @cached_property
    def model(self):
        from meter_robot.inference_yolo import YOLO
        return YOLO(str(self.weights)) if self.weights.is_file() else None

    def faces(self,image):
        if self.model is None:return []
        h,w=image.shape[:2];proposals=[]
        def scan(x,y,ww,hh,size):
            pred=self.model.predict(image[y:y+hh,x:x+ww],imgsz=size,device=self.device,conf=.27,verbose=False)[0]
            for label,score,box in zip(pred.boxes.cls.tolist(),pred.boxes.conf.tolist(),pred.boxes.xyxy.cpu().numpy()):
                if ((x and box[0]<.018*ww) or (x+ww<w and box[2]>.982*ww) or
                    (y and box[1]<.018*hh) or (y+hh<h and box[3]>.982*hh)):continue
                proposals.append((pred.names[int(label)],float(score),box+np.array([x,y,x,y])))
        scan(0,0,w,h,640)
        if min(h,w)>=360:
            tw,th=round(w*.51),round(h*.62)
            for y in (0,h-th):
                for x in (0,(w-tw)//2,w-tw):
                    scan(x,y,tw,th,448)
        merged=[]
        for label,score,box in sorted(proposals,key=lambda v:-v[1]):
            center=(box[:2]+box[2:])/2;wh=box[2:]-box[:2]
            if any(kind==label and np.all(abs(center-(q[:2]+q[2:])/2)<.21*np.minimum(wh,q[2:]-q[:2]))
                   for kind,_,q in merged):continue
            merged.append((label,score,box))
        return merged


def windows(image,prior,scene):
    h,w=image.shape[:2];size=np.array([w,h,w,h])
    labeled=(prior.get('localization') or {}).get('face_boxes') or []
    proposed=[np.asarray(b)*size for b in labeled]
    initial=(prior.get('classification') or {}).get('bbox')
    if initial is not None:proposed.append(np.asarray(initial)*size)
    if not proposed and scene is not None:proposed.extend(scene.faces(image))
    rings=bezel_candidates(image)
    for x,y,r in rings:
        proposed.append(np.array([x-r*1.12,y-r*1.12,x+r*1.12,y+r*1.12]))
    boxes=[]
    for q in proposed:
        a=np.maximum(0,np.floor(q[:2])).astype(int);b=np.minimum([w,h],np.ceil(q[2:])).astype(int)
        wh=b-a
        if min(wh)<56 or not .47<=wh[0]/wh[1]<=1.95 or np.prod(wh)>.83*w*h:continue
        center=(a+b)/2
        if any(np.linalg.norm(center-(p[:2]+p[2:])/2)<.32*min(wh) for p in boxes):continue
        boxes.append(np.r_[a,b])
    return boxes[:3]


def place(reading,box,frame_shape):
    h,w=frame_shape[:2];a=box[:2];wh=box[2:]-a;size=np.array([w,h])
    out=dict(reading)
    for field in ('pivot_xy_normalized','tip_xy_normalized','anchor_xy_normalized',
                  'local_anchor_xy_normalized','angular_center_xy_normalized','angular_up_xy_normalized'):
        if out.get(field) is not None:out[field]=((a+wh*np.asarray(out[field]))/size).tolist()
    if out.get('scale_evidence'):
        from .local_scale_interpolation import reframe_evidence
        out['scale_evidence']=reframe_evidence(out['scale_evidence'],box,frame_shape)
    if out.get('registered_face_bbox') is not None:
        from .local_scale_interpolation import reframe_box
        out['registered_face_bbox']=reframe_box(out['registered_face_bbox'],box,frame_shape)
    local=out.get('bbox') or (0,0,1,1)
    out['bbox']=((np.tile(a,2)+np.tile(wh,2)*local)/np.tile(size,2)).tolist()
    return out


def face_identity(tile, box, reader):
    """Examine the face itself, independently of whichever dial gave the panel's first reading."""
    h,w=tile.shape[:2]
    scale=560/max(h,w)
    view=cv2.resize(tile,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
    tokens=reader.pointer.ocr.readtext(view,detail=1,width_ths=.12,low_text=.18,text_threshold=.36,min_size=6)
    tokens=[(np.asarray(poly)/scale,text,float(conf)) for poly,text,conf in tokens]
    units,factor=read_legend(tokens)
    ring=numbered_ring(tokens,tile.shape)
    small=set()
    large=set()
    for polygon,text,confidence in tokens:
        if confidence<.45:continue
        pos=np.mean(polygon,axis=0)/[w,h]
        if not np.all((pos>.045)&(pos<.955)):continue
        for word in text.strip().split():
            word=word.strip(" .,:;'")
            if not re.fullmatch(r'\d{1,3}',word):continue
            n=int(word)
            if n<=12:small.add(n)
            if 20<=n<=320 and n%10==0:large.add(n)
    vote=reader.dial_kind.classify(tile)
    speed=len(large)>=3 or bool(units&{'km/h','mph'} and not (ring and (factor or 'rpm' in units)))
    run=max((sum(i+k in small for k in range(5)) for i in small),default=0)
    rotation='rpm' in units
    score=(5*int(rotation)+2*int(bool(factor))+min(4,run)+int(ring is not None)*3
           +1.3*(vote['family']=='tachometer')*vote['score']-5*int(speed))
    return dict(box=box,score=score,rpm=rotation,factor=factor,speed=speed,sequence=run,
                appearance=vote['family'],appearance_score=vote['score'],ring=ring,tokens=tokens)


def ellipse_boxes(image):
    h,w=image.shape[:2];scale=min(1.,720/max(h,w))
    gray=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),None,fx=scale,fy=scale)
    edges=cv2.Canny(cv2.GaussianBlur(gray,(3,3),.9),42,110)
    contours=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]
    hits=[]
    for contour in contours:
        if len(contour)<55:continue
        ellipse=cv2.fitEllipse(contour);(cx,cy),(a,b),_=ellipse
        if not 30<a<=b<.92*max(gray.shape) or a/b<.44:continue
        area=cv2.contourArea(contour)
        if not .74<area/(np.pi*a*b/4)<1.13:continue
        x,y,bw,bh=cv2.boundingRect(contour)
        if bw*bh<.012*gray.size:continue
        extent=np.array([bw,bh])*.55/scale;center=np.array([cx,cy])/scale
        hits.append((area,np.r_[center-extent,center+extent]))
    return [box for _,box in sorted(hits,key=lambda item:-item[0])[:12]]


def panel_boxes(reader,image,prior,scene,typed):
    """Gather separate faces before ranking them. A whole-panel box need not own the target."""
    h,w=image.shape[:2]
    options=[box for _,_,box in typed]
    options.extend(scene.faces(image))
    options.extend(windows(image,prior,scene))
    pose=reader.dashboard_pose.model
    if pose is not None:
        result=pose.predict(image,imgsz=640,device=reader.device,conf=.32,verbose=False)[0]
        options.extend(result.boxes.xyxy.cpu().numpy())
    options.extend(ellipse_boxes(image))
    boxes=[]
    for box in options:
        a=np.maximum(0,np.floor(box[:2])).astype(int)
        b=np.minimum([w,h],np.ceil(box[2:])).astype(int)
        wh=b-a
        if min(wh)<60 or not .4<=wh[0]/wh[1]<=2.1 or wh.prod()>.78*w*h:continue
        center=(a+b)/2
        if any(np.all(abs(center-(p[:2]+p[2:])/2)<.22*np.minimum(wh,p[2:]-p[:2])) for p in boxes):continue
        boxes.append(np.r_[a,b])
    return boxes[:8]


def rank_panel(reader,image,prior,scene):
    typed=reader.panel_detector.faces(image)
    boxes=panel_boxes(reader,image,prior,scene,typed)
    if not boxes:return None
    faces=[]
    for box in boxes:
        l,t,r,b=box
        face=face_identity(image[t:b,l:r],box,reader)
        votes=[(s,kind) for kind,s,p in typed if
               np.all(abs((p[:2]+p[2:]-box[:2]-box[2:])/2)<.19*np.minimum(p[2:]-p[:2],box[2:]-box[:2]))]
        score,kind=max(votes,default=(0,None))
        face['detector_score']=score
        face['localized_as']=kind
        if kind=='tachometer':face['score']+=4*score
        if kind=='speedometer' and score>=.55 and not face['rpm'] and face['ring'] is None and face['sequence']<3:
            face['speed']=True;face['score']-=3*score
        faces.append(face)
    if not any(f['ring'] or f['rpm'] for f in faces):
        h,w=image.shape[:2]
        for a in (0.,.24,.48):
            box=np.array([round(a*w),round(.06*h),round((a+.52)*w),round(.94*h)])
            l,t,r,b=box
            candidate=face_identity(image[t:b,l:r],box,reader)
            if candidate['ring'] is not None:
                candidate.update(detector_score=0.,localized_as=None)
                faces.append(candidate)
    speed=any(f['speed'] for f in faces)
    plausible=[f for f in faces if not f['speed'] and (f['rpm'] or
               ((f['factor'] or speed) and (f['sequence']>=3 or f['ring'] is not None)) or
               (f['appearance']=='tachometer' and f['appearance_score']>=.65 and f['sequence']>=2) or
               (f['localized_as']=='tachometer' and f['detector_score']>=.48 and (f['sequence']>=2 or
                   (speed and f['detector_score']>=.7))))]
    plausible.sort(key=lambda f:-f['score'])
    if not plausible:return None
    if len(plausible)>1 and plausible[0]['score']-plausible[1]['score']<1.35:
        a,b=plausible[:2]
        ca=(a['box'][:2]+a['box'][2:])/2 if a['ring'] is None else a['box'][:2]+a['ring']['center']
        cb=(b['box'][:2]+b['box'][2:])/2 if b['ring'] is None else b['box'][:2]+b['ring']['center']
        if np.linalg.norm(ca-cb)>.25*min(a['box'][2:]-a['box'][:2]):return None
    face=plausible[0]
    h,w=image.shape[:2]
    box=face['box'];l,t,r,b=box
    tile=image[t:b,l:r];th,tw=tile.shape[:2]
    if face['ring'] is None or not face['rpm'] or not face['factor'] or len(face['ring']['marks'])<6:
        hub=face['ring']['center'] if face['ring'] else np.array([tw*.5,th*.5])
        radius=face['ring']['radius'] if face['ring'] else .39*min(tw,th)
        words=face_tokens(tile,hub,radius,reader.pointer.ocr)
        found=numbered_ring(words+face['tokens'],tile.shape)
        if not found or len(found['marks'])<5:
            words+=ring_glyphs(tile,hub,radius,reader.pointer.ocr)
            found=numbered_ring(words+face['tokens'],tile.shape)
        if found and (face['ring'] is None or len(found['marks'])>=len(face['ring']['marks'])):
            face['ring']=found
        face['tokens']+=words
        units,factor=read_legend(face['tokens'],rotation_context=bool(face['ring']))
        face['rpm']|='rpm' in units
        if factor and face['factor'] and factor!=face['factor']:return None
        face['factor']=face['factor'] or factor
    measured_box=ring_box(face['ring'],box[:2],image.shape) if face['ring'] else box
    evidence=dict(bbox=(measured_box/[w,h,w,h]).tolist(),instrument_type='tachometer',visible_rpm=face['rpm'],
                  visible_multiplier=face['factor'],nearby_speed_scale=speed,neighboring_scale_labels=face['sequence'],
                  detector_class=face['localized_as'],detector_confidence=round(face['detector_score'],3))
    # Include the bezel and the bottom legend: a detector may tightly enclose
    # the numerals and clip their exterior tick or multiplier.
    pad=(measured_box[2:]-measured_box[:2])*[.08,.14]
    padded_box=np.r_[np.maximum(0,np.floor(measured_box[:2]-pad)),
                     np.minimum([w,h],np.ceil(measured_box[2:]+pad))].astype(int)
    reading=read_ranked_face(reader,image,padded_box,evidence)
    if reading and reading.get('scale_basis')=='adjacent_printed_ticks':
        return evidence,reading
    if face['ring']:
        local=read_numbered_ring(image[t:b,l:r],face['ring'],face['tokens'],reader)
        if local and (reading is None or reading.get('calibration_source')=='printed_step_with_predicted_graduations'):
            reading=place(local,box,image.shape)
            reading.update(role='instrument',quantity='rotation_speed',instrument_type='tachometer',
                           target_face=evidence,face_source='numbered_dashboard_face')
    if reading is None:reading=read_ranked_face(reader,image,measured_box,evidence)
    if reading is None and (face['rpm'] or face['ring'] is not None or face['detector_score']>=.65):
        x,y,x2,y2=padded_box;patch=image[y:y2,x:x2];ph,pw=patch.shape[:2]
        center=np.array([pw/2,ph/2]);radius=.39*min(ph,pw)
        words=face_tokens(patch,center,radius,reader.pointer.ocr)
        ring=numbered_ring(words,patch.shape)
        if ring is None:
            words+=ring_glyphs(patch,center,radius,reader.pointer.ocr)
            ring=numbered_ring(words,patch.shape)
        if ring:
            local=read_numbered_ring(patch,ring,words,reader)
            if local:
                reading=place(local,padded_box,image.shape)
                actual=ring_box(ring,padded_box[:2],image.shape)
                evidence=dict(evidence,bbox=(actual/[w,h,w,h]).tolist(),visible_rpm=True,
                              visible_multiplier=local.get('multiplier'))
                reading.update(role='instrument',quantity='rotation_speed',instrument_type='tachometer',
                               target_face=evidence,face_source='numbered_dashboard_face')
    if reading is None:
        # The numerical ring and the outer bezel can be detected at different sizes.
        # Try the independently measured bezel around this same centre once.
        alternatives=[]
        for p in scene.faces(image):
            shift=np.linalg.norm((p[:2]+p[2:]-box[:2]-box[2:])/2)
            ratio=np.prod(p[2:]-p[:2])/np.prod(box[2:]-box[:2])
            if shift<.24*min(box[2:]-box[:2]) and .48<ratio<2.1 and (ratio<.88 or ratio>1.14):
                alternatives.append((shift,p))
        if alternatives:
            reading=read_ranked_face(reader,image,min(alternatives,key=lambda v:v[0])[1],evidence)
    return evidence,reading


def read_ranked_face(reader,image,box,evidence):
    l,t,r,b=box
    tile=image[t:b,l:r]
    raw=pointer_candidate(reader.pointer,tile)
    local=reader.identify_dial(tile,raw,dict(family='pointer',source='isolated_panel_face'))
    local=reader.review_tachometer(tile,reader.review_display(tile,local))
    if local.get('value') is None or local.get('unit') not in (None,'rpm'):
        return None
    anchors=sorted(set(local.get('anchor_values') or []))
    pair=local.get('local_anchor_values') or []
    if len(anchors)>=4 and len(pair)==2:
        step=float(np.median(np.diff(anchors)))
        if abs(pair[1]-pair[0])>6*step:
            # A tick joined to a numeral can turn the final 9/12 into a two-digit
            # outlier. Ask the ring reader to recover this interval independently.
            return None
    # Verify that the reading belongs to this face, and that its numerical scale is resolved.
    pivot=local.get('pivot_xy_normalized')
    if pivot is None or not np.all((np.asarray(pivot)>.035)&(np.asarray(pivot)<.965)):
        return None
    if not local.get('unit'):
        if not evidence['visible_rpm'] or not (local.get('multiplier') or
               local.get('calibration_source')=='observed_zero_graduation' or
               max(local.get('anchor_values') or [0])>=100):return None
        if evidence['visible_multiplier'] and local.get('multiplier') not in (None,evidence['visible_multiplier']):return None
        local=dict(local,unit='rpm',unit_evidence='printed_on_selected_face')
    local={key:value for key,value in local.items() if key!='channels'}
    measured=place(local,box,image.shape)
    measured.update(role='instrument',quantity='rotation_speed',instrument_type='tachometer',
                    target_face=evidence,face_source='ranked_dashboard_face')
    return measured


def requested_faces(reader,image,prior,request,scene):
    """On a multi-dial station, look for each requested physical unit inside its own bezel."""
    if prior.get('value') is not None and quantity_matches(UNIT_QUANTITY.get(prior.get('unit')),request):
        return prior
    faces=scene.faces(image)
    if len(faces)<2:return prior
    hits=[]
    for box in faces:
        l,t,r,b=box
        tile=image[t:b,l:r]
        local=pointer_candidate(reader.pointer,tile)
        local=reader.identify_dial(tile,local,dict(family='pointer',source='individual_panel_instrument'))
        local=reader.review_display(tile,local)
        unit=local.get('unit')
        if (not reader.verified_pointer(local) or not quantity_matches(UNIT_QUANTITY.get(unit),request)
                or not local.get('pivot_xy_normalized')):continue
        measured=place({k:v for k,v in local.items() if k!='channels'},box,image.shape)
        h,w=image.shape[:2]
        measured.update(role='instrument',quantity=UNIT_QUANTITY[unit],
                        target_face=dict(bbox=(box/[w,h,w,h]).tolist(),instrument_type=local['instrument_type'],
                                         unit=unit),face_source='isolated_unit_verified_face')
        hits.append(measured)
    if not hits:return prior
    return dict(prior,channels=[*(prior.get('channels') or []),*hits])


def paired_main_dial(detections):
    """Two adjacent main instruments usually share a baseline and physical diameter."""
    tach=[(score,box) for kind,score,box in detections if kind=='tachometer' and score>=.80]
    speed=[box for kind,score,box in detections if kind=='speedometer' and score>=.80]
    matches=[]
    for score,box in tach:
        wh=box[2:]-box[:2];center=(box[:2]+box[2:])/2
        for other in speed:
            size=other[2:]-other[:2];delta=np.abs(center-(other[2:]+other[:2])/2)
            if min(wh)<=0 or min(size)<=0:continue
            if (np.all(np.minimum(wh,size)/np.maximum(wh,size)>=.68) and
                    delta[1]<=.36*max(wh[1],size[1]) and
                    .65*max(wh[0],size[0])<=delta[0]<=2.5*max(wh[0],size[0])):
                matches.append((score,box))
                break
    matches.sort(key=lambda p:-p[0])
    if not matches or (len(matches)>1 and matches[0][0]-matches[1][0]<.12):
        return None
    return matches[0]


def corroborated_rpm_factor(words):
    """Verify a partly clipped unit from the separate multiplication sign and overlapping factor labels."""
    boxes=[(str(word).strip(),float(conf),np.min(poly,axis=0),np.max(poly,axis=0)) for poly,word,conf in words]
    crosses=[(lo+hi)/2 for word,conf,lo,hi in boxes if word in ('X','x','×','*') and conf>=.75]
    factors=set()
    for word,conf,lo,hi in boxes:
        if conf<.30 or not re.fullmatch(r'(?:[1I]/min|r/min|rpm)\s*[xX×*][\s_.·-]*',word):continue
        height=max(1,hi[1]-lo[1]);center=(lo+hi)/2
        if not any(center[0]<=p[0]<=hi[0]+.20*height and abs(p[1]-center[1])<.54*height for p in crosses):continue
        local=[]
        for value,score,l,r in boxes:
            if not re.fullmatch(r'10{1,3}',value) or score<.77:continue
            mid=(l+r)/2
            if (mid[0]-center[0]<.65*height or not -.60*height<=l[0]-hi[0]<=1.7*height or
                    abs(mid[1]-center[1])>.8*height):continue
            if any(v==value and np.linalg.norm(mid-other)<.25*height and not np.array_equal(l,low)
                   for v,other,low in local):
                factors.add(int(value))
            local.append((value,mid,l))
    return factors.pop() if len(factors)==1 else None


def can_retry_selected_print(result,target):
    """Only a located, unread tachometer with corroboration merits a second crop."""
    evidence=result.get('target_face') or {}
    if (result.get('kind')!='pointer' or result.get('value') is not None or result.get('display_state') or
            not quantity_matches('rotation_speed',target) or result.get('status') in ('error','stale') or
            result.get('reason')=='multiple_matching_measurements'):
        return False
    if target=='rotation_speed' and not evidence.get('bbox'):
        return True
    if not evidence.get('bbox') or evidence.get('instrument_type')!='tachometer':return False
    return bool(evidence.get('visible_rpm') or (evidence.get('neighboring_scale_labels',0)>=3 and
                (evidence.get('nearby_speed_scale') or evidence.get('detector_confidence',0)>=.6)) or
                (evidence.get('nearby_speed_scale') and evidence.get('detector_confidence',0)>=.6))


def retry_selected_print(reader,image,result,target):
    """Retry a located but unreadable face at native resolution, preserving other instruments."""
    if not can_retry_selected_print(result,target):
        return result
    h,w=image.shape[:2]
    evidence=result.get('target_face') or {}
    if not evidence.get('visible_rpm') and evidence.get('neighboring_scale_labels',0)<3:
        detector=getattr(reader,'panel_detector',None)
        pair=paired_main_dial(detector.faces(image)) if detector else None
        if pair is None:return result
        score,box=pair
        evidence=dict(bbox=(box/[w,h,w,h]).tolist(),instrument_type='tachometer',visible_rpm=False,
                      visible_multiplier=None,nearby_speed_scale=True,neighboring_scale_labels=0,
                      detector_class='tachometer',detector_confidence=round(score,3),selection='paired_main_dials')
        result=dict(result,target_face=evidence)
    bounds=np.asarray(evidence['bbox'])*[w,h,w,h];wh=bounds[2:]-bounds[:2]
    for margin in ((.08,.14),(.14,.20)):
        pad=wh*margin
        box=np.r_[np.maximum(0,np.rint(bounds[:2]-pad)),np.minimum([w,h],np.rint(bounds[2:]+pad))].astype(int)
        l,t,r,b=box;tile=image[t:b,l:r]
        height,width=tile.shape[:2]
        if min(width,height)<64:continue
        center=np.array([width/2,height/2]);radius=.39*min(width,height)
        words=face_tokens(tile,center,radius,reader.pointer.ocr)+ring_glyphs(tile,center,radius,reader.pointer.ocr)
        ring=numbered_ring(words,tile.shape)
        if not ring:continue
        local=read_numbered_ring(tile,ring,words,reader)
        if not local and len(ring['marks'])>=5:
            interior=[word for word in words if np.linalg.norm(np.linalg.solve(
                ring['axes'],np.mean(word[0],axis=0)-ring['center']))<1.46]
            factor=corroborated_rpm_factor(interior)
            if factor:
                local=read_numbered_ring(tile,ring,words,reader,corroborated_rpm_factor=factor)
                if local:local['unit_evidence']='printed_unit_cross_and_repeated_factor'
        if not local:continue
        measured=place(local,box,image.shape)
        physical=ring_box(ring,box[:2],image.shape)
        info=dict(evidence,bbox=(physical/[w,h,w,h]).tolist(),visible_rpm=True,
                  visible_multiplier=local.get('multiplier'))
        from .measurement_units import inspection_result
        measured.update(instrument_type='tachometer',quantity='rotation_speed',role='instrument',
                        face_source='local_print_recheck',target_face=info,classification=result.get('classification'),
                        channels=result.get('channels') or [])
        return inspection_result(measured,target)
    return result


def targets(reader,image,prior):
    request=getattr(reader,'target_quantity',None)
    rotation_requested=request is not None and quantity_matches('rotation_speed',request)
    already_checked=False
    if prior.get('kind')=='pointer' and prior.get('unit') in ('km/h','mph') and prior.get('value') is not None:
        # A separately calibrated companion already found beside the speedometer
        # remains a valid channel when a new face detector also proposes a box.
        prior=bezel_readings(reader,image,prior)
        already_checked=True
        channels=list(prior.get('channels') or [])
        for i,ch in enumerate(channels):
            if ch.get('role')=='instrument' and ch.get('unit')=='rpm' and ch.get('value') is not None:
                box=ch.get('bbox')
                if box:
                    target=dict(bbox=box,instrument_type='tachometer',visible_rpm=True)
                    channels[i]=dict(ch,target_face=target)
                    return dict(prior,channels=channels,target_face=target)
                return prior
    if (prior.get('kind')=='pointer' and request is not None and not rotation_requested and
            len((prior.get('localization') or {}).get('face_boxes') or [])>1):
        scene=getattr(reader.pointer.scale_reader,'scene',None)
        if scene is not None and hasattr(scene,'faces'):
            return requested_faces(reader,image,prior,request,scene)
    if (prior.get('kind')=='pointer' and min(image.shape[:2])>=120 and
            (rotation_requested or (request is None and prior.get('unit') in (None,'km/h','mph'))) and
            prior.get('unit')!='rpm' and (rotation_requested or prior.get('instrument_type') in
                    ('tachometer','speedometer','pointer_unspecified'))):
        scene=getattr(reader.pointer.scale_reader,'scene',None)
        if scene is not None and hasattr(scene,'faces'):
            ranked=rank_panel(reader,image,prior,scene)
            if ranked:
                evidence,reading=ranked
                prior=dict(prior,target_face=evidence)
                if reading:
                    if prior.get('value') is not None and prior.get('unit') not in (None,'rpm'):
                        return dict(prior,channels=[*(prior.get('channels') or []),reading])
                    return dict(reading,classification=prior.get('classification'))
    return prior if already_checked else bezel_readings(reader,image,prior)


def bezel_readings(reader,image,prior):
    if prior.get('kind')!='pointer' or prior.get('unit') not in (None,'km/h','mph','rpm'):
        return prior
    if prior.get('unit')=='rpm' and prior.get('read_path') in ('dashboard_landmarks_and_shaft','printed_rotation_multiplier','drive_print_and_shaft'):
        return prior
    if prior.get('instrument_type') not in ('pointer_unspecified','speedometer','tachometer'):return prior
    if min(image.shape[:2])<120:return prior
    scene=getattr(reader.pointer.scale_reader,'scene',None)
    # Mocked or unavailable face detectors do not provide geometric windows.
    if scene is None or not hasattr(scene,'faces'):return prior
    boxes=windows(image,prior,scene)
    if not boxes:return prior
    h,w=image.shape[:2]
    if len(boxes)==1 and np.prod(boxes[0][2:]-boxes[0][:2])>.6*h*w:return prior
    hits=[]
    for box in boxes:
        l,t,r,b=box;crop=image[t:b,l:r];height,width=crop.shape[:2]
        if min(width,height)<70:continue
        vote=reader.dial_kind.classify(crop)
        if vote['family'] not in ('tachometer','unknown','speedometer'):continue
        pose=reader.dashboard_pose
        # For a separately localized bezel, a central pivot and the numeral ring are
        # useful independent hypotheses when the panel-level detector chose a neighbor.
        center=np.array([.5*width,.50*height]);radius=.37*min(width,height)
        keypoints=np.zeros((14,3));keypoints[0]=[*center,1];keypoints[1]=[center[0]-radius,center[1],1]
        keypoints[2]=[center[0],center[1]-.42*radius,.6]
        trace={};res=pose.read_face(crop,reader.pointer.ocr,0,keypoints,np.array([0,0,width,height]),radius,trace,rectify=True)
        if not res or res.get('unit')!='rpm':
            # Only spend a second pass where print or an independently classified face
            # supports rotation. This prevents nearby fuel gauges from becoming RPM.
            if 'rpm' not in trace.get('units',[]) and not trace.get('factor') and vote['family']!='tachometer':continue
            local=pointer_candidate(reader.pointer,crop)
            if local.get('kind')!='pointer':continue
            typed=reader.identify_dial(crop,local,dict(family='pointer',source='localized_dashboard_instrument'))
            typed=reader.review_display(crop,typed)
            if typed.get('value') is not None and typed.get('unit')=='rpm':
                res=typed
            else:
                res=pose.verify_existing_scale(crop,typed,reader.pointer.ocr) or pose.measure(crop,reader.pointer.ocr)
        if not res or res.get('value') is None or res.get('unit')!='rpm':continue
        if not res.get('pivot_xy_normalized') or not res.get('tip_xy_normalized'):continue
        if res.get('calibration_source')=='printed_step_with_predicted_graduations' and res.get('printed_number_count',0)<4:continue
        measured=place(res,box,image.shape)
        measured.update(role='instrument',quantity='rotation_speed',instrument_type='tachometer')
        if any(np.linalg.norm(np.asarray(m['pivot_xy_normalized'])-measured['pivot_xy_normalized'])<.08 for m in hits):continue
        hits.append(measured)
    if len(hits)!=1:return prior
    tach=hits[0]
    if prior.get('unit') in ('km/h','mph') and prior.get('value') is not None:
        return dict(prior,channels=list(prior.get('channels') or [])+[tach])
    return dict(tach,classification=prior.get('classification'),face_source='separately_read_dashboard_instrument',
                channels=list(prior.get('channels') or []))
