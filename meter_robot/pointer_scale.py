"""Read visible dial scales with a predicted needle mask, numeral OCR or registered scale labels."""
from itertools import combinations
import re

import cv2
import numpy as np

from .pointer_mask import NeedleMask, SIZE, ROOT, dial_geometry
from .dial_labels import read_labels,read_scale
from .dial_scene import DialScene
from .electrical_scale import sector_scale,intersect_sector,read_electrical_face
from .pressure_face import read_pressure_face
from .fast_match import DescriptorBank, frame_cache, image_digest, over_deadline
from .sector_ray import numeral_agreement,sweep_round,sweep_sector
from .sector_trace import TracedSector,scales_agree
from .round_print import PrintedRoundScale
from .endpoint_scale import endpoint_reading


UNITS={'mpa':'MPa','kpa':'kPa','bar':'bar','psi':'psi','ma':'mA','mv':'mV','ua':'µA','v':'V','a':'A','mmhg':'mmHg'}
NUMBER=re.compile(r'-?(?:\d+(?:\.\d+)?|\.\d+)')


def geometry_points(xy,center,matrix):
    unit=(np.asarray(xy)-center)@matrix.T
    return np.arctan2(unit[...,1],unit[...,0])%(2*np.pi),np.linalg.norm(unit,axis=-1)


def scale_fit(marks, angle, bracket_ticks=None):
    """Fit and bracket a monotone linear scale using angularly distinct printed values."""
    if len(marks)<3:
        if bracket_ticks is None or len(marks)!=2:return None
        return two_visible_labels(marks,angle,bracket_ticks)
    period=2*np.pi
    hypotheses=[]
    for a,b in combinations(marks,2):
        if abs(a[1]-b[1])<1e-9:continue
        for diff in ((b[0]-a[0])%period, -((a[0]-b[0])%period)):
            if abs(diff)<.17:continue
            slope=(b[1]-a[1])/diff
            aligned=[]
            for phi,value,conf in marks:
                target=(value-a[1])/slope+a[0]
                residual=(phi-target+np.pi)%period-np.pi
                if abs(target-a[0])>period or abs(residual)>.105:continue
                aligned.append((target+residual,value,conf,abs(residual)))
            aligned.sort(key=lambda t:(t[1],t[3]))
            unique={}
            for z in aligned:unique.setdefault(z[1],z)
            arr=np.array(sorted(unique.values()))
            if len(arr)<3 or .49>np.ptp(arr[:,0]) or np.ptp(arr[:,0])>5.96:continue
            if not ((np.diff(arr[:,1])>0).all() or (np.diff(arr[:,1])<0).all()):continue
            mid=arr[:,0].mean()
            pos=mid+(angle-mid+np.pi)%period-np.pi
            if pos<arr[0,0]-.018 or pos>arr[-1,0]+.018:continue
            fit=np.polyfit(arr[:,0],arr[:,1],1)
            err=np.max(np.abs((arr[:,1]-np.polyval(fit,arr[:,0]))/fit[0]))
            if err>.085:continue
            value=float(np.interp(pos,arr[:,0],arr[:,1]))
            strength=(len(arr),np.ptp(arr[:,0]),float(arr[:,2].mean())-err)
            hypotheses.append((strength,value,arr[:,1].tolist()))
    if not hypotheses:return None
    hypotheses.sort(key=lambda t:t[0],reverse=True)
    best=hypotheses[0]
    for alternative in hypotheses[1:]:
        if alternative[0][0]!=best[0][0] or alternative[0][1]<.88*best[0][1]:break
        if abs(alternative[1]-best[1])>.045*np.ptp(best[2]):return None
    return best[1],best[2]


def two_visible_labels(marks,angle,tick_angles):
    """Two legible numbers can bracket a reading if evenly spaced physical ticks corroborate the arc."""
    a,b=sorted(marks,key=lambda m:m[1])
    if a[2]<.90 or b[2]<.90 or a[1]==b[1]:return None
    for direction in (1,-1):
        span=((b[0]-a[0])*direction)%(2*np.pi)
        step=((angle-a[0])*direction)%(2*np.pi)
        if not .38<span<2.9 or step>span:continue
        offsets=((tick_angles-a[0])*direction)%(2*np.pi)
        inside=np.sort(offsets[offsets<=span+.045])
        if len(inside)<5:continue
        gaps=np.diff(inside)
        pitch=np.median(gaps)
        if pitch<.018 or abs(inside[0])>1.1*pitch or abs(inside[-1]-span)>1.1*pitch:continue
        if np.max(abs(gaps-pitch))>.32*pitch:continue
        return a[1]+(b[1]-a[1])*step/span,[a[1],b[1]]
    return None


def face_proposals(image):
    """Propose distinct dial face regions using visible circular rims. All decoding is on native pixels."""
    h,w=image.shape[:2]
    size=min(1.0,640/max(h,w))
    small=cv2.resize(image,(max(1,round(w*size)),max(1,round(h*size))),interpolation=cv2.INTER_AREA) if size<1.0 else image
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    sh,sw=gray.shape
    if min(sh,sw)<36:return []
    blur=cv2.GaussianBlur(gray,(5,5),1.2)
    circles=cv2.HoughCircles(blur,cv2.HOUGH_GRADIENT,1.25,max(12,min(sh,sw)*.11),
                            param1=95,param2=34,minRadius=max(14,round(min(sh,sw)*.07)),
                            maxRadius=max(16,round(min(sh,sw)*.50)))
    if circles is None:return []
    result=[]
    for x,y,r in circles[0][:9]:
        if 2*r>=.9*max(sh,sw):continue
        pad=1.15*r
        a=np.maximum([0,0],np.floor((np.array([x,y])-pad)/size)).astype(int)
        b=np.minimum([w,h],np.ceil((np.array([x,y])+pad)/size)).astype(int)
        if min(b-a)<65:continue
        box=np.r_[a,b]
        if any(max(abs((prior[:2]+prior[2:]-a-b)/2)) < .36*min(b-a) for prior in result):continue
        result.append(box)
        if len(result)>=4:break
    return result


def sector_mask_reading(probability, anchors):
    """Intersect a line supported by a contiguous needle mask with one calibrated tick interval."""
    _,labels,stats,_=cv2.connectedComponentsWithStats((probability>.48).astype(np.uint8))
    choices=[]
    scale=probability.shape[1]
    for k,area in enumerate(stats[1:,cv2.CC_STAT_AREA],1):
        if area<6:continue
        y,x=np.where(labels==k)
        pts=np.column_stack((x,y)).astype(np.float32)
        _,latent,vec=np.linalg.svd(pts-pts.mean(0),full_matrices=False)
        if latent[0]<3.8*max(.5,latent[1]):continue
        axis=vec[0];base=pts.mean(0)
        length=np.ptp((pts-base)@axis)
        if length<scale*.06:continue
        crossings=[]
        for left,right in zip(anchors,anchors[1:]):
            a,b=left[1:]*scale,right[1:]*scale
            edge=b-a
            A=np.column_stack((axis,-edge))
            if abs(np.linalg.det(A))<1:continue
            depth,mix=np.linalg.solve(A,a-base)
            if 0<=mix<=1:
                closest=np.linalg.norm(pts-(base+depth*axis),axis=1).min()
                if closest>scale*.085:continue
                value=float(left[0]+mix*(right[0]-left[0]))
                crossings.append((closest,value,(base+depth*axis)/scale))
        # A pointer exactly on a shared tick intersects both its incident intervals.
        if len(crossings)==2 and np.linalg.norm(crossings[0][2]-crossings[1][2])<1e-6:
            crossings=crossings[:1]
        if len(crossings)==1:
            dist,val,tip=crossings[0]
            choices.append((length/(1+dist*.15),val,tip))
    if not choices:return None
    choices.sort(key=lambda q:-q[0])
    if len(choices)>1 and choices[1][0]>.68*choices[0][0] and abs(choices[0][1]-choices[1][1])>.03*np.ptp(anchors[:,0]):
        return None
    return choices[0][1],choices[0][2]


def dial_features(image, sift):
    gray=cv2.cvtColor(cv2.resize(image,(360,360),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    pts,desc=sift.detectAndCompute(gray,None)
    xy=np.array([p.pt for p in pts],np.float32).reshape(-1,2)
    return xy,desc


class PointerScaleReader:
    def __init__(self,ocr,root=ROOT,device=None):
        self.root=root
        self.device=device
        self.mask=NeedleMask(device=device, model_dir=root/'models')
        self.sector_mask=None
        self.fine_shaft=None
        self.scene=None
        self.ocr=ocr
        sector_weights=root/'models/sector_trace_atlas.npz'
        self.traced_sector=TracedSector(sector_weights) if sector_weights.is_file() else None
        self.electrical_registration=None
        round_weights=root/'models/round_print.npz'
        self.round_print=PrintedRoundScale(round_weights) if round_weights.is_file() else None
        self.sift=cv2.SIFT_create(nfeatures=260)
        with np.load(root/'models/pointer_scale_atlas.npz',allow_pickle=False) as data:
            self.atlas={k:data[k] for k in data.files}
        # Match each image to the pooled training features, then estimate a separate
        # homography for the most strongly supported templates.
        self.bank=DescriptorBank(self.atlas['desc'],self.atlas['owners'])

    def registered_scale(self,image):
        cache=frame_cache()
        cache_key=None
        if cache is not None and isinstance(image,np.ndarray):
            cache_key=('psr_registered_scale',id(self),image_digest(image))
            if cache_key in cache:
                cached_res,cached_ev=cache[cache_key]
                self._last_registration_evidence=cached_ev
                return cached_res
        self._last_registration_evidence=None
        pts,desc=dial_features(image,self.sift)
        if desc is None or len(pts)<12:
            if cache is not None and cache_key is not None:cache[cache_key]=(None,None)
            return None
        gray=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(360,360),interpolation=cv2.INTER_AREA)
        votes=self.bank.vote_owners(desc,len(self.atlas['units']),k=3,use_top=2,dist_thresh=260.0)
        matches=[]
        for idx in np.argsort(votes)[-6:][::-1]:
            if votes[idx]<5:continue
            li,ti,_=self.bank.owner_to_query_knn2_ratio(idx,desc,0.73)
            if len(li)<10:continue
            g_pos=self.bank.owner_global_idx[int(idx)]
            xy=self.atlas['xy'][g_pos[li]]
            xy2=pts[ti]
            H,ins=cv2.findHomography(xy,xy2,cv2.RANSAC,3.)
            if H is None or ins.sum()<10 or ins.mean()<.57:continue
            hull=cv2.convexHull(xy[ins.ravel().astype(bool)])
            if cv2.contourArea(hull)<360**2*.075:continue
            a=self.atlas['anchors'][idx];a=a[np.isfinite(a[:,0])]
            tick=self.atlas['ticks'][idx][:len(a)]
            anchor_xy=cv2.perspectiveTransform(tick[None].astype(np.float32),H)[0]/360
            if np.any(anchor_xy<-.08) or np.any(anchor_xy>1.08):continue
            arr=np.column_stack((a[:,0],anchor_xy))
            centre=cv2.perspectiveTransform(self.atlas['centres'][idx].astype(np.float32)[None,None],H)[0,0]/360
            sector=bool(self.atlas['sectors'][idx])
            numeral_score=1.
            if sector:
                if 'faces' not in self.atlas:continue
                aligned=cv2.warpPerspective(gray,H,(360,360),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
                numeral_score=numeral_agreement(self.atlas['faces'][idx],aligned,a[:,1:],tick)
                if numeral_score<.54:continue
            plane=np.linalg.inv(H)@np.diag([360.,360.,1.])
            matches.append((int(ins.sum()),str(self.atlas['units'][idx]),arr,centre,sector,numeral_score,plane))
        if not matches:
            if cache is not None and cache_key is not None:cache[cache_key]=(None,None)
            return None
        matches.sort(key=lambda m:-m[0]*m[5]**2)
        n,unit,anchors,centre,sector,_,plane=matches[0]
        if any(other_n>=.8*n and (other_unit!=unit or
               (not sector and not np.array_equal(other[:,0],anchors[:,0])))
               for other_n,other_unit,other,_,_,_,_ in matches[1:]):
            if cache is not None and cache_key is not None:cache[cache_key]=(None,None)
            return None
        if not sector:
            from .local_scale_interpolation import scale_evidence
            self._last_registration_evidence=scale_evidence(anchors,image.shape,unit,
                'registered_physical_tick_calibration',center=centre,image_to_scale=plane,
                center_reliable=True)
        out=(anchors,unit,n,centre,sector,plane)
        if cache is not None and cache_key is not None:
            cache[cache_key]=(out,self._last_registration_evidence)
        return out

    def printed_reading(self,image,geometry,ticks):
        center,matrix,tip,angle=geometry
        h,w=image.shape[:2];scale=700/max(w,h)
        view=cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_CUBIC)
        tokens=self.ocr.readtext(view,detail=1,paragraph=False,text_threshold=.4,low_text=.22,mag_ratio=1.25)
        labels=read_labels(view,tokens,center,matrix,SIZE)
        _,_,stats,centres=cv2.connectedComponentsWithStats((ticks>.44).astype(np.uint8))
        marks=centres[1:][(stats[1:,4]>=3)&(stats[1:,4]<350)]
        angles,radii=geometry_points(marks,center,matrix)
        angles=angles[(radii>.82)&(radii<1.18)]
        endpoints = endpoint_reading(labels, angles, angle, include_interval=True)
        measured_layout = endpoints and (endpoints['scale_spacing']=='nonuniform' or
                                         endpoints['scale_start']=='printed_nonzero_start')
        hit=None if measured_layout else read_scale(labels,angle,scale_fit,angles)
        if hit is None and endpoints is not None:
            if endpoints['unit'] in {'A','V','mA','µA','kA','kV','mV'}:
                from .sector_print import visible_unit
                observations = [(word, float(conf), np.mean(box, axis=0)/view.shape[1::-1])
                                for box, word, conf in tokens]
                if not visible_unit(image, observations, endpoints['unit']):
                    return None
            path = 'rectified_local_graduations' if endpoints['scale_spacing']=='nonuniform' else 'rectified_endpoint_angle'
            if endpoints['value'] is None:
                path = 'rectified_ungraduated_interval'
            result = self.result(endpoints['value'], endpoints['unit'], endpoints['anchors'],
                                 center, tip, path, endpoints['tick_count'])
            if endpoints['value'] is None:
                result.update(status='unreadable',reason='undivided_scale_interval',
                              value_bounds=endpoints['interpolation_bounds'])
            result['scale_angle_rad'] = endpoints['angular_span']
            result['pointer_fraction'] = endpoints['angular_fraction']
            for key in ('observed_scale_interval','interpolation_bounds','undivided_low_interval'):
                result[key] = endpoints[key]
            spacing='nonuniform_in_image' if endpoints['scale_spacing']=='nonuniform' else 'approximately_uniform_in_image'
            result['scale_spacing']=dict(status=spacing,method='rectified_tick_arc')
            origin=endpoints['scale_start']
            result['scale_origin']=dict(status='nonzero_start' if origin=='printed_nonzero_start' else origin,
                                        first_value=endpoints['observed_scale_interval'][0],method='printed_terminal_ticks')
            return result
        if hit is None:
            return None
        value,unit,values=hit
        if unit in {'A','V','mA','µA','kA','kV','mV'}:
            from .sector_print import read_graduations, visible_unit
            observations=[(word,float(confidence),np.mean(box,axis=0)/view.shape[1::-1])
                          for box,word,confidence in tokens]
            # A circle fit to a sector face can put the virtual pivot above
            # the mechanical pivot. Prefer a shaft and converging graduations
            # measured directly on this face when they confirm the same scale.
            physical=read_graduations(image,observations)
            if physical is not None:
                overlap=set(map(float,values)) & set(physical['anchors'])
                if physical['unit']!=unit or len(overlap)<2:return None
                return self.graduation_result(physical)
            if not visible_unit(image,observations,unit):return None
        if self.scene is not None and unit in {'bar','psi','kPa','MPa','Pa','mbar','kg/cm²','mmHg','inHg'}:
            tick=read_pressure_face(image,self.ocr,self.scene,scale_fit,(value,unit,values))
            if tick and tick.get('read_path')=='segmented_local_printed_pair':
                return tick
            if (tick and tick.get('needle_on_visible_tick') and tick['unit']==unit and
                    abs(tick['value']-value)<=.035*np.ptp(values)):
                return tick
        return self.result(value,unit,values,center,tip,'needle_and_printed_scale',len(values))

    def electrical_reading(self,image):
        improved=read_electrical_face(self,image)
        if improved is not None:return improved
        _,needle=self.mask.probabilities(image)
        if np.count_nonzero(needle>.48)<12:return None
        h,w=image.shape[:2]
        factor=680/max(h,w)
        view=cv2.resize(image,(max(1,round(w*factor)),max(1,round(h*factor))))
        tokens=self.ocr.readtext(view,detail=1,paragraph=False,text_threshold=.4,low_text=.22,mag_ratio=1.35)
        observations=[(word,float(conf),np.mean(box,axis=0)/view.shape[1::-1]) for box,word,conf in tokens]
        marks=sector_scale(observations)
        if marks is None:return None
        anchors,unit=marks
        from .sector_print import visible_unit
        if not visible_unit(image,observations,unit):return None
        first=intersect_sector(anchors,needle)
        if first is None:return None
        if self.sector_mask is None:
            self.sector_mask=NeedleMask(device=self.device,weights='pointer_mask_sector.pt',model_dir=self.root/'models')
        second=intersect_sector(anchors,self.sector_mask.probabilities(image)[1])
        if second is None or first[0]!=second[0]:return None
        reading=self.result(first[0],unit,anchors[:,0],first[1],first[2],'electrical_visible_scale',len(anchors))
        reading['pivot_kind']='visible_needle_base'
        reading['tip_kind']='intersection_with_label_arc'
        return reading

    def read_frame(self,image,localization=None):
        whole_state={}
        direct=self.read_dial(image,printed=False,save_state=whole_state)
        if direct is not None:return direct
        # A failed needle estimate must not discard an independently registered
        # scale. Expose it only as scalar-less geometry for a final body review.
        pending=getattr(self,'_last_registration_evidence',None)
        if localization is not None and pending and pending['frame_shape']==list(image.shape[:2]):
            localization['scale_evidence']=pending
        if self.scene is None:
            self.scene=DialScene(self.root/'models',self.device)
        faces=self.scene.faces(image)
        if localization is not None:
            h,w=image.shape[:2]
            localization['face_boxes']=[(np.asarray(box)/[w,h,w,h]).tolist() for box in faces]
        # A detected face can include a bezel or housing that destroys template
        # registration. Try the inside of a circular rim before falling back to OCR.
        rims=face_proposals(image)
        registered=[]
        rim_states=[]
        for box in rims:
            x,y,r,b=box
            st={}
            found=self.read_dial(image[y:b,x:r],strict=True,printed=False,save_state=st)
            rim_states.append(st)
            if found is not None:
                registered.append(self.in_scene(found,box,image.shape,'registered_circular_rim'))
        if len(registered)==1 and len(faces)<=1:return registered[0]
        if len(faces)>1:
            return dict(kind='pointer',status='unreadable',value=None,unit=None,confidence=None,
                        reason='multiple_dials',experimental=True)
        candidates=[]
        if faces:
            for box in faces:
                x,y,r,b=box
                result=self.read_dial(image[y:b,x:r],strict=True,detected_face=True)
                if result is None:continue
                candidates.append(self.in_scene(result,box,image.shape,'detected_dial'))
        else:
            for box,st in zip(rims,rim_states):
                if st.get('geometry') is None:continue
                x,y,r,b=box
                result=self.printed_reading(image[y:b,x:r],st['geometry'],st['ticks'])
                if result is None:continue
                candidates.append(self.in_scene(result,box,image.shape,'circle_and_predicted_dial_structure'))
        if candidates:return candidates[0] if len(candidates)==1 else None
        if over_deadline():return None
        if whole_state.get('geometry') is not None:
            whole=self.printed_reading(image,whole_state['geometry'],whole_state['ticks'])
            if whole is not None:return whole
        if over_deadline():return None
        if not faces:
            electrical=self.electrical_reading(image)
            if electrical is not None:return electrical
            if over_deadline():return None
            shaft=self.fallback_shaft(image)
            if shaft is not None or over_deadline():return shaft
            return self.rectangular_reading(image)
        box=faces[0];x,y,r,b=box
        electrical=self.electrical_reading(image[y:b,x:r])
        if electrical is not None:return self.in_scene(electrical,box,image.shape,'detected_dial')
        if over_deadline():return None
        pressure=read_pressure_face(image[y:b,x:r],self.ocr,self.scene,scale_fit)
        if pressure is not None:return self.in_scene(pressure,box,image.shape,'detected_dial')
        if over_deadline():return None
        shaft=self.fallback_shaft(image[y:b,x:r])
        if shaft is not None:return self.in_scene(shaft,box,image.shape,'detected_dial')
        if over_deadline():return None
        shaft=self.fallback_shaft(image)
        if shaft is not None or over_deadline():return shaft
        return self.rectangular_reading(image)

    @staticmethod
    def in_scene(result,box,shape,method):
        h,w=shape[:2];x,y,r,b=box
        result['bbox']=(box/[w,h,w,h]).tolist()
        for key in ('pivot_xy_normalized','tip_xy_normalized'):
            result[key]=((np.asarray(result[key])*[r-x,b-y]+[x,y])/[w,h]).tolist()
        if result.get('scale_evidence'):
            from .local_scale_interpolation import reframe_evidence
            result['scale_evidence']=reframe_evidence(result['scale_evidence'],box,shape)
        if result.get('registered_face_bbox') is not None:
            from .local_scale_interpolation import reframe_box
            result['registered_face_bbox']=reframe_box(result['registered_face_bbox'],box,shape)
        result['region_method']=method
        return result

    def trained_shaft(self,image,anchors):
        if self.fine_shaft is None:
            weights=self.root/'models/sector_needle_trace.pt'
            if not weights.is_file():return None
            from .sector_mask_fit import FineShaft
            self.fine_shaft=FineShaft(weights,self.device)
        return self.fine_shaft.measure(image,anchors)

    def fallback_shaft(self,image):
        if self.traced_sector is None:return None
        found=self.traced_sector.read(image,shaft_reader=self.trained_shaft)
        return self.traced_result(found) if found is not None else None

    def registered_electrical_face(self,image):
        weights=self.root/'models/electrical_print_registration.npz'
        if not weights.is_file():return None
        if self.electrical_registration is None:
            from .electrical_registration import ElectricalRegistration
            self.electrical_registration=ElectricalRegistration(weights)
        hit=self.electrical_registration.read_verified(image)
        if hit is None:return None
        answer=self.result(hit['value'],hit['unit'],hit['values'],np.array(hit['pivot'])*SIZE,
                           np.array(hit['tip'])*SIZE,'registered_electrical_face',hit['support'])
        answer.update(pivot_kind='visible_needle_base',line_signal=hit['line_signal'],
                      numeral_agreement=hit['ink_score'],unit_correlation=hit['unit_score'],
                      supporting_calibrations=hit['supporting_calibrations'])
        return answer

    def colored_electrical_face(self,image):
        from .red_sector import read_colored_panel
        hit=read_colored_panel(image,self.ocr)
        if hit is None:return None
        answer=self.result(hit['value'],hit['unit'],hit['values'],np.array(hit['pivot'])*SIZE,
                           np.array(hit['tip'])*SIZE,'colored_needle_counted_graduations',hit['tick_count'])
        answer.update(pivot_kind='visible_needle_base',tip_kind='graduation_arc_intersection',
                      minor_ticks_verified=hit.get('minor_ticks_verified',True),minor_step=hit['minor_step'],rectified=hit['rectified'])
        for key in ('geometry_method','visible_radius_interval'):
            if key in hit:answer[key]=hit[key]
        return answer

    def traced_result(self,traced):
        signal,anchors,n,ink=traced
        result=self.result(signal['value'],'mA',anchors[:,0],np.array(signal['base'])*SIZE,
                           np.array(signal['tip'])*SIZE,signal['method'],n)
        result.update(pivot_kind='visible_needle_base',numeral_agreement=ink,
                      line_signal=signal['line_signal'],alternative_signal=signal['alternative_signal'])
        if 'adjacent_marks' in signal:
            result.update(adjacent_graduations=signal['adjacent_marks'])
            if "graduation_signal" in signal:result["graduation_signal"]=signal["graduation_signal"]
        if "local_stroke_fit" in signal:
            result.update(local_stroke_fit=signal["local_stroke_fit"],tip_kind="observed_shaft_between_strokes")
        return result

    def read_dial(self,image,strict=False,detected_face=False,printed=True,save_state=None):
        ticks,needle=self.mask.probabilities(image)
        geometry=dial_geometry(ticks,needle)
        registered=self.registered_scale(image)
        if self.traced_sector is not None and (registered is None or registered[4]):
            candidates=self.traced_sector.candidates(image)
            traced=self.traced_sector.read(image,candidates)
            if traced is not None:
                return self.traced_result(traced)
            if registered is not None and registered[4]:
                # The old registration only verifies tick labels. A cropped or
                # obscured unit cannot be inferred from matching casework.
                if not candidates or not any(c[3] and c[0]>=.4*candidates[0][0] and
                                             scales_agree(registered[0],c[1]) for c in candidates):
                    registered=None
        if self.round_print is not None and (registered is None or not registered[4]):
            match=self.round_print.read(image)
            if match is not None:
                # Keep the segmenter's needle estimate when the two methods agree
                # on unit and range. Transfer only the confirmed print geometry
                # for a new or mismatched scale, or when the mask gave no ray.
                scale_verified=(registered is not None and registered[1]==match['unit'] and
                                np.array_equal(registered[0][:,0].astype('f'),np.float32(match['ticks'])))
                if not scale_verified or geometry is None:
                    result=self.result(match['value'],match['unit'],match['ticks'],
                                np.asarray(match['pivot'])*SIZE,np.asarray(match['tip'])*SIZE,
                                'verified_round_print',match['support'])
                    result.update(unit_correlation=match['unit_correlation'],
                                  numeral_correlation=match['numeral_correlation'],line_signal=match['line_signal'])
                    return result
        if registered is not None and not registered[4] and geometry is None:
            anchors,unit,support,pivot,_=registered[:5]
            signal=sweep_round(image,anchors,pivot) if support>=15 else None
            if signal is not None:
                result=self.result(signal['value'],unit,anchors[:,0],pivot*SIZE,np.array(signal['tip'])*SIZE,
                                   'registered_round_ray',support)
                result['line_signal']=signal['line_signal']
                return result
        if registered is not None and registered[4]:
            anchors,unit,n,centre,_=registered[:5]
            signal=sweep_sector(image,anchors)
            if signal is not None and n>=14:
                result=self.result(signal['value'],unit,anchors[:,0],np.array(signal['base'])*SIZE,
                                   np.array(signal['tip'])*SIZE,'registered_sector_ray',n)
                result.update(pivot_kind='visible_needle_base',line_signal=signal['line_signal'],
                              alternative_signal=signal['alternative_signal'])
                return result
            if self.sector_mask is None:
                self.sector_mask=NeedleMask(device=self.device, weights='pointer_mask_sector.pt', model_dir=self.root/'models')
            _,probabilities=self.sector_mask.probabilities(image)
            found=sector_mask_reading(probabilities,anchors)
            if found is not None:
                result=self.result(found[0],unit,anchors[:,0],centre*SIZE,found[1]*SIZE,'registered_sector_mask',n)
                result['pivot_kind']='estimated_arc_centre'
                return result
        if geometry is None and detected_face:
            geometry=self.scene.geometry(image,ticks,needle)
        if geometry is None:return None
        center,matrix,tip,angle=geometry
        if registered is not None:
            anchors,unit,support,registered_center,_=registered[:5]
            angles,radii=geometry_points(anchors[:,1:]*SIZE,center,matrix)
            marks=[(p,v,1.) for p,v,r in zip(angles,anchors[:,0],radii) if .42<r<1.27]
            hit=scale_fit(marks,angle)
            if hit is not None:
                value,values=hit
                result=self.result(value,unit,values,center,tip,'registered_dial_scale',support)
                from .local_scale_interpolation import scale_evidence
                selected=anchors[np.isin(anchors[:,0],values)]
                # The observed tick ellipse, independent of the needle pixels,
                # defines the angle metric used above. Keep that metric rather
                # than changing it to the source photograph's camera geometry.
                plane=np.eye(3);plane[:2,:2]=matrix*SIZE
                result['scale_evidence']=scale_evidence(selected,image.shape,unit,
                    'registered_physical_tick_calibration',center=center/SIZE,
                    image_to_scale=plane,
                    center_reliable=True)
                result['scale_evidence']['center_source']='independently_observed_tick_ellipse'
                return result
        if save_state is not None:
            save_state['geometry']=geometry
            save_state['ticks']=ticks
        if printed:return self.printed_reading(image,geometry,ticks)

    @staticmethod
    def graduation_result(physical):
        result=PointerScaleReader.result(physical['value'],physical['unit'],physical['anchors'],
                         np.array(physical['pivot'])*SIZE,np.array(physical['tip'])*SIZE,
                         'printed_sector_graduations',physical['tick_edges'])
        result.update(pivot_kind='intersection_of_tick_lines',needle_signal=physical['needle_signal'],
                      minor_ticks_verified=physical.get('minor_ticks_verified',False))
        return result

    def rectangular_reading(self,image):
        from .sector_face import rectangular_face
        from .sector_print import read_graduations
        from .electrical_scale import _tokens
        panel=rectangular_face(image)
        if panel is None:return None
        corners,_=panel
        h,w=image.shape[:2]
        left,top=np.maximum(0,corners.min(0)-[w*.022,h*.022]).astype(int)
        right,bottom=np.minimum([w,h],corners.max(0)+[w*.022,h*.022]).astype(int)
        if (right-left)*(bottom-top)>.74*w*h:return None
        crop=image[top:bottom,left:right]
        tokens=[]
        physical=None
        for width,angle in ((680,0),(780,-18),(780,18)):
            if over_deadline():return None
            tokens.extend(_tokens(self.ocr,crop,width,angle))
            if angle==0:
                physical=read_graduations(crop,tokens)
                if physical is not None and physical['minor_ticks_verified']:
                    break
        if physical is None:
            physical=read_graduations(crop,tokens)
        # A second localization attempt creates more opportunities for a false
        # reading. Require a repeating pitch on the photographed sector scale.
        if physical is None or not physical['minor_ticks_verified']:return None
        return self.in_scene(self.graduation_result(physical),np.array([left,top,right,bottom]),
                             image.shape,'rectangular_panel_and_graduations')

    @staticmethod
    def result(value,unit,values,center,tip,path,support):
        values=[float(v) for v in values]
        return dict(kind='pointer',status='candidate',value=None if value is None else float(value),unit=unit,read_path=path,
                    observed_scale_interval=[min(values),max(values)],anchor_values=values,
                    pivot_xy_normalized=(center/SIZE).tolist(),tip_xy_normalized=(tip/SIZE).tolist(),
                    evidence_count=support,confidence=None,confidence_calibrated=False,
                    experimental=True,alarm=None,acceptance_passed=False)
