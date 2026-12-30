"""Dispatch a full scene to a local reader and identify the measured quantity from its legends."""
from copy import copy
from functools import cached_property
from pathlib import Path
import os
import re
import time
import cv2
import numpy as np

from .fast_match import enter_deadline, enter_frame_cache, exit_deadline, exit_frame_cache, over_deadline
from .frame_ocr import enter_ocr_cache, exit_ocr_cache
from .meter_family import DIAL_KINDS, MeterFamily
from .measurement_units import UNIT_QUANTITY, inspection_result, normalize_target, quantity_matches
from .matrix_screen import blue_screen, graphic_measurement
INSTRUMENTS={"current":"ammeter","voltage":"voltmeter","pressure":"pressure_gauge",
             "rotation_speed":"tachometer","temperature":"thermometer","speed":"speedometer",
             "mass":"weighing_scale","frequency":"frequency_meter"}


def pressure_graduation_method(result):
    from . import legacy_pressure_legend, pressure_bracket_ticks
    for method in (pressure_bracket_ticks,legacy_pressure_legend):
        if method.eligible(result):
            return method
    return None


def describe(result, decision):
    out=dict(result,classification=decision)
    kind=out.get("kind")
    unit=out.get("unit") or out.get("observed_unit")
    quantity=UNIT_QUANTITY.get(unit)
    if kind=="pointer":
        instrument=out.get("observed_instrument") or INSTRUMENTS.get(quantity,"pointer_unspecified")
    elif kind=="digital":
        instrument="digital_meter"
    elif kind=="linear":
        instrument="liquid_column"
    else:instrument="unknown"
    out.update(instrument_type=instrument,quantity=out.get("quantity") or quantity)
    return out


class AutoMeterReader:
    def __init__(self,root=None,gpu=False,pointer_reader=None,target_quantity=None,time_budget_s=None,use_vlm_unit=False,all_instruments=False,auto_scene=False,camera_preview=False):
        self.root=Path(root or Path(__file__).resolve().parents[1])
        self.device="cuda" if gpu else "cpu"
        self.gpu=gpu
        self.pointer_reader=pointer_reader
        self.target_quantity=target_quantity
        self.time_budget_s=time_budget_s
        self.use_vlm_unit=use_vlm_unit
        self.all_instruments=bool(all_instruments)
        self.auto_scene=bool(auto_scene or camera_preview)
        self.camera_preview=bool(camera_preview)
        if self.camera_preview and (self.pointer_reader is not None or self.target_quantity is not None or self.all_instruments or self.use_vlm_unit):
            raise ValueError("camera_preview needs an automatic scene with no preset quantity or instrument")
        self._deadline=None
        self.detectors={}

    @cached_property
    def vlm_unit_verifier(self):
        if not self.use_vlm_unit:
            return None
        path=self.root/'models/Qwen3-VL-2B-Instruct'
        if not path.is_dir():
            return None
        from .lcd_unit_recovery import _LocalVLMUnitVerifier
        return _LocalVLMUnitVerifier(path)

    def _over_budget(self):
        return (self._deadline is not None and time.monotonic() >= self._deadline) or over_deadline()

    @property
    def target_quantity(self):
        return self._target_quantity

    @target_quantity.setter
    def target_quantity(self, value):
        self._target_quantity=normalize_target(value)
        if 'digital' in self.__dict__:
            self.digital.target_quantity=self._target_quantity

    @cached_property
    def family(self):
        return MeterFamily(self.root/"models/meter_family.torchscript",self.device)

    @cached_property
    def dial_kind(self):
        return MeterFamily(self.root/"models/dial_kind.torchscript", self.device, DIAL_KINDS)

    @cached_property
    def dashboard_pose(self):
        from .dashboard_pose import DashboardPose
        return DashboardPose(self.root,self.device)

    @cached_property
    def panel_detector(self):
        from .dashboard_panel import PanelDetector
        return PanelDetector(self.root/'models/dashboard_faces.pt',self.device)

    @cached_property
    def shaft_profile(self):
        from .electrical_shaft import ShaftProfile
        path=self.root/'models/electrical_shaft_profile.npz'
        return ShaftProfile(path) if path.is_file() else None

    def review_electrical_bracket(self,image,prior):
        from .electrical_bracket import observe,scope,select
        if not scope(prior) or self.shaft_profile is None:return prior
        ocr=getattr(self.pointer,'ocr',None)
        if not callable(getattr(ocr,'readtext',None)) or not callable(getattr(ocr,'recognize',None)):return prior
        options=observe(image,prior,ocr,self.shaft_profile)
        result=select(prior,options)
        if result is not prior and result.get('unit') in UNIT_QUANTITY:
            result['quantity']=UNIT_QUANTITY[result['unit']]
            result['instrument_type']=INSTRUMENTS.get(result['quantity'],'pointer_unspecified')
            result['instrument_type_source']='visible_scale'
        return result

    @cached_property
    def electrical_reviewer(self):
        from .electrical_review import ElectricalReview
        return ElectricalReview(self) if all((self.root/'models'/n).is_file() for n in
                         ('electrical_needle.pt','electrical_face_proposal.pt')) else None

    @cached_property
    def multirange_panel(self):
        from .multirange_panel import MultiRangePanel
        path=self.root/'models/multirange_face.npz'
        return MultiRangePanel(path) if path.is_file() else None

    @cached_property
    def print_difference(self):
        from .print_difference import PrintDifference
        path=self.root/'models/moving_shaft.npz'
        return PrintDifference(path) if path.is_file() else None

    @cached_property
    def electrical_scene(self):
        from .electrical_scene import ElectricalScene
        return ElectricalScene(self)

    def finish_electrical(self,image,prior):
        if self.pointer_reader is not None or self.electrical_reviewer is None or self._over_budget():return prior
        checked=self.electrical_reviewer.read(image,prior)
        observed=prior if checked is prior else inspection_result(checked,self.target_quantity)
        if self._over_budget():return observed
        coloured=self.electrical_reviewer.read_pale(image,observed)
        observed=observed if coloured is observed else inspection_result(coloured,self.target_quantity)
        from .electrical_review import electrical_scope
        if not electrical_scope(observed) or self._over_budget():return observed
        from .electrical_low_light import recover
        from .translucent_shaft import review
        revised=review(image,recover(image,observed,self.pointer))
        if self.print_difference is not None and not self._over_budget():
            revised=self.print_difference.review(image,revised,self.pointer.electrical_feature_matcher)
        if revised is observed:return observed
        decision=observed.get('classification') or {'family':'pointer'}
        if revised.get('kind')=='pointer' and decision.get('family')!='pointer':
            decision=dict(family='pointer',source='live_graduations_and_shaft',initial_family=decision.get('family'))
        result=describe(self.electrical_reviewer.published(observed,revised),decision)
        return inspection_result(result,self.target_quantity)

    def classify(self,image):
        decision=self.family.classify(image)
        if decision["score"]>=.87 or decision["family"]=="liquid_column":return decision
        os.environ.setdefault("YOLO_CONFIG_DIR",str(self.root/".yolo"))
        from meter_robot.inference_yolo import YOLO
        h,w=image.shape[:2]
        votes={}
        for family,weights,pixels in (("pointer","electrical_scale_window.pt",416),
                                     ("pointer","eth_gauge_detection_model.pt",640),
                                     ("digital","display_location.pt",640)):
            if weights not in self.detectors:self.detectors[weights]=YOLO(str(self.root/"models"/weights))
            det=self.detectors[weights].predict(image,device=self.device,imgsz=pixels,conf=.43,verbose=False)[0].boxes
            for box,score in zip(det.xyxy.cpu().numpy()[:2],det.conf.cpu().tolist()[:2]):
                pad=(box[2:]-box[:2])*.12
                l,t=np.maximum(0,np.floor(box[:2]-pad)).astype(int)
                r,b=np.minimum([w,h],np.ceil(box[2:]+pad)).astype(int)
                if min(r-l,b-t)<32:continue
                patch=self.family.classify(image[t:b,l:r])
                if patch["family"]!=family:continue
                agreement=(patch["score"]*score)**.5
                if agreement>votes.get(family,(0,))[0]:
                    votes[family]=(agreement,weights,box/np.array([w,h,w,h]))
        ranked=sorted(votes.items(),key=lambda item:-item[1][0])
        if ranked:
            family,(score,source,box)=ranked[0]
            if score>=.65 and (len(ranked)==1 or score-ranked[1][1][0]>.1):
                return dict(family=family,score=round(score,5),source=source,
                            bbox=box.tolist(),frame_family=decision["family"],frame_score=decision["score"])
        return decision

    @cached_property
    def pointer(self):
        from .offline import OfflineReader
        return self.pointer_reader or OfflineReader(self.root,gpu=self.gpu)

    @cached_property
    def digital(self):
        from .industrial_led import IndustrialReader
        return IndustrialReader(device=self.device,ocr_provider=lambda:self.pointer.ocr,
                                target_quantity=self.target_quantity,use_screen_layout=False)

    @cached_property
    def lcd_screen(self):
        from .lcd_screen_locator import ScreenLocator
        path=self.root/'models/lcd_glass_primary.pt'
        return ScreenLocator(path,self.device) if path.is_file() else None

    @cached_property
    def column(self):
        from .liquid_column import LiquidColumnReader
        reader=LiquidColumnReader(self.root,gpu=self.gpu)
        if not getattr(self,'camera_preview',False):reader.ocr=self.pointer.ocr
        return reader

    def identify_dial(self, image, result, decision):
        output = describe(result, decision)
        if output['instrument_type'] != 'pointer_unspecified':
            output['instrument_type_source'] = 'printed_legend'
        if output['instrument_type'] == 'pointer_unspecified' or output.get('unit') == 'mmHg':
            visual = self.dial_kind.classify(image)
            supported = visual['score'] >= .80 and visual['margin'] >= .35 and visual['family'] != 'unknown'
            if output.get('unit') == 'mmHg':
                supported = supported and visual['family'] == 'sphygmomanometer'
            if supported:
                output['instrument_type'] = visual['family']
                output['instrument_type_source'] = 'dial_appearance'
                output['instrument_type_score'] = visual['score']
            elif (not output.get('unit') and output['instrument_type']=='pointer_unspecified'
                  and visual['family'] in ('tachometer','speedometer')):
                # A weaker appearance vote can prompt a check of the actual speed legend.
                from .mixed_dial import review
                output=review(self.pointer,image,output)
        if output['instrument_type'] == 'thermometer' and output.get('value') is None:
            from .dial_temperature import DialTemperatureReader
            reader = DialTemperatureReader(local=self.pointer)
            recovered = reader.read_frame(image)
            if recovered.get('value') is not None:
                output = describe(recovered, decision)
                output['instrument_type_source'] = 'printed_legend'
        return output

    @staticmethod
    def verified_pointer(result):
        anchors = result.get('observed_scale_interval') or result.get('anchor_values') or []
        return (result.get('value') is not None and result.get('unit') in UNIT_QUANTITY
                and len(anchors) >= 2 and max(anchors) > min(anchors)
                and result.get('tip_xy_normalized') is not None)

    def review_display(self,image,output):
        from .mixed_dial import needs_review,review
        if not needs_review(output):
            return output
        revised=review(self.pointer,image,output)
        if revised is not output and revised.get('instrument_type')=='pointer_unspecified':
            return self.identify_dial(image,revised,revised['classification'])
        return revised

    def review_tachometer(self,image,output):
        if output.get('kind')!='pointer' or output.get('unit') not in (None,'rpm'):
            return output
        if output.get('instrument_type') not in ('tachometer','pointer_unspecified','speedometer'):
            return output
        # Preserve an already resolved physical scale when its observed marks and factor agree.
        if (output.get('value') is not None and output.get('unit')=='rpm' and
                output.get('scale_basis')=='adjacent_printed_ticks' and (output.get('multiplier') or 0)>=100):
            return output
        vote=self.dial_kind.classify(image)
        supported=vote['family']=='tachometer'
        revised=None
        if (output.get('read_path')=='local_angular_bracket' and output.get('unit') is None
                and (output.get('multiplier') or 1)==1 and not output.get('scale_selection_uncertain')):
            revised=self.dashboard_pose.verify_existing_scale(image,output,self.pointer.ocr)
        elif output.get('value') is None:
            revised=self.dashboard_pose.separated_faces(image,output,self.pointer.ocr)
        if revised is not None:
            return dict(revised,classification=output.get('classification'))
        proposal=None
        if not supported:
            if vote['family'] not in ('unknown','speedometer') and output.get('unit')!='rpm':return output
            proposal=self.dashboard_pose.detect(image)
            if proposal is None or proposal[0]<.66:return output
        candidate=self.dashboard_pose.measure(image,self.pointer.ocr,proposal=proposal)
        if candidate is None:return output
        multiple=len((output.get('localization') or {}).get('face_boxes') or [])>1
        if multiple and candidate.get('unit')!='rpm':return output
        if not supported and (candidate.get('unit')!='rpm' or candidate['printed_number_count']<3):return output
        if (not candidate.get('unit') and output.get('unit')=='rpm' and output.get('multiplier')==candidate.get('multiplier')):
            candidate.update(unit='rpm',instrument_type_source='printed_legend')
        return dict(candidate,classification=output.get('classification'),**({'channels':output['channels']} if output.get('channels') else {}))

    def review_unread_panel(self, image, output):
        if output.get('kind') not in ('pointer','unknown') or output.get('status') != 'unreadable':
            return output
        if output.get('value') is not None or output.get('channels'):
            return output
        from .led_panel import aligned_rows, panel_windows
        windows = aligned_rows(panel_windows(image))
        if windows:
            panel = self.digital.read_aligned_panel(image, windows)
            if panel is not None:
                from .digital_quantity import window_units
                panel=window_units(self.digital,image,panel,self.target_quantity)
                initial = output['classification']
                decision = dict(family='digital', source='aligned_numeric_displays',
                                initial_family=initial['family'], initial_score=initial.get('score'))
                return describe(panel, decision)
        from .measurement_rows import find_registers
        shapes=find_registers(image)
        h=image.shape[0]
        if any(r.height>=.14*h and r.support>=.86 and len(r.text.strip('-.'))>=3 and '.' in r.text for r in shapes):
            from .digital_quantity import select_measurement
            reading=select_measurement(self.digital,image,{},self.target_quantity,shapes,require_unit=True)
            if ((reading.get('value') is not None and reading.get('unit')) or
                    sum(bool(ch.get('unit')) for ch in reading.get('channels',[]))>=2):
                initial=output['classification']
                decision=dict(family='digital',source='measured_register_and_unit',initial_family=initial['family'],
                              initial_score=initial.get('score'))
                return describe(reading,decision)
        return output

    def read(self,path,kind="auto"):
        image=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        if image is None:raise ValueError("Cannot decode meter image")
        return self.read_frame(image,kind)

    def pointer_candidate(self,image):
        from .offline import pointer_candidate
        return pointer_candidate(self.pointer,image)

    @cached_property
    def graduations(self):
        from .graduation_review import GraduationReview
        path=self.root/'models/visible_graduations.json'
        return GraduationReview(path) if path.is_file() else None

    @cached_property
    def optical_dial(self):
        from .optical_dial import OpticalDialReview
        if not (self.root/'models/scale_numeral.torchscript').is_file():
            return None
        return OpticalDialReview(self.root,self.device)

    def warmup(self, kinds=("pointer", "digital")):
        """Pre-load core models before live inspection to eliminate first-frame stalls."""
        warmed = []
        requested = {str(k).lower() for k in (kinds or ())}
        for prop in ("family", "dial_kind"):
            try:
                if getattr(self, prop, None) is not None:
                    warmed.append(prop)
            except Exception:
                pass
        if "digital" in requested:
            for prop in ("digital", "lcd_screen", "control_screen", "pixel_screen"):
                try:
                    if getattr(self, prop, None) is not None:
                        warmed.append(prop)
                except Exception:
                    pass
        if "pointer" in requested:
            for prop in ("pointer", "optical_dial"):
                try:
                    if getattr(self, prop, None) is not None:
                        warmed.append(prop)
                except Exception:
                    pass
        if "linear" in requested:
            try:
                if self.column is not None:
                    warmed.append("column")
            except Exception:
                pass
        if getattr(self, "gpu", False):
            try:
                from .optical_inference import maybe_release_cuda_cache
                maybe_release_cuda_cache(threshold_mib=0)
            except Exception:
                pass
        return warmed

    def read_frame(self,image,kind="auto",time_budget_s=None,*,all_instruments=None):
        from .physical_invariants import enforce_physical_invariants
        from .optical_inference import maybe_release_cuda_cache
        try:
            if getattr(self,'camera_preview',False):
                out=self._preview_route(image,kind,time_budget_s,all_instruments)
            else:
                scan_all=self.all_instruments if all_instruments is None else all_instruments
                if scan_all:
                    out=self.read_instruments(image,kind,time_budget_s)
                elif (self.auto_scene and all_instruments is None and kind in ('auto',None)
                      and self.pointer_reader is None):
                    out=self.read_scene(image,time_budget_s)
                else:
                    out=self._read_observation(image,kind,time_budget_s,False)
            return enforce_physical_invariants(out)
        finally:
            if getattr(self, 'gpu', False):
                maybe_release_cuda_cache()

    def _preview_route(self,image,kind,time_budget_s,all_instruments):
        if kind not in ('auto',None) or all_instruments or self.all_instruments:
            raise ValueError('camera_preview is automatic only')
        return self.read_scene(image,time_budget_s)

    def read_scene(self,image,time_budget_s=None):
        if getattr(self,'camera_preview',False) and (
              self.pointer_reader is not None or self.target_quantity is not None
              or self.all_instruments or self.use_vlm_unit):
            raise ValueError('camera_preview cannot be combined with a selected meter or quantity')
        """Choose the reading mode from camera pixels. One deadline covers both stages."""
        from . import scene_route
        budget=self.time_budget_s if time_budget_s is None else time_budget_s
        timer=enter_deadline(budget)
        ocr=enter_ocr_cache()
        features=enter_frame_cache()
        try:
            if self.pointer_reader is not None:
                return self._read_observation(image,"auto",budget,False)
            layout=scene_route.inspect(self,image)
            if self._over_budget():return self._incomplete_scene()
            if getattr(self,"camera_preview",False):
                from . import camera_preview
                p=camera_preview.read(self,image,layout)
                if self._over_budget():return self._incomplete_scene()
                return p
            multi=scene_route.multiple(layout)
            fast=None
            if self.target_quantity is None and layout:
                matrix = scene_route.matrix_scene(self,image,layout)
                if matrix is None and multi and budget is not None and budget>0:
                    matrix = scene_route.glass_scene(self,image,layout)
                if matrix is not None and not self._over_budget():
                    from .scene_validation import suppress_nonlive
                    checked = suppress_nonlive(self,image,matrix)
                    if self._over_budget():
                        return self._incomplete_scene()
                    return dict(checked,scene_route="localized_displays")
            if self.target_quantity is None and self.pointer_reader is None and not multi:
                from . import panel_agreement
                if budget is not None and budget>0:
                    fast=scene_route.emitting_row(self,image,layout)
                if fast is None and not self._over_budget():
                    fast=panel_agreement.direct(self,image,layout)
                if fast is None and not self._over_budget():fast=scene_route.direct(self,image,layout)
            if self._over_budget():return self._incomplete_scene()
            if fast is not None:
                result=fast
                mode="paired_screen" if fast.get("focus_reason")=="separate_rows_and_suffixes" else "verified_dial"
                if "hue_normalized" in result:
                    mode="verified_emitting_row"
            elif multi:
                result=self.read_instruments(image,'auto',budget,_adaptive=layout if self.target_quantity is None else False)
                mode='multi'
            else:
                result=self._read_observation(image,'auto',budget,False)
                mode='single'
            if self._over_budget():return self._incomplete_scene()
            if self.target_quantity is None:
                from .post_review import review
                result=review(self,image,result,layout)
                if layout and not self._over_budget():
                    if budget is None or budget <= 0:
                        from . import optical_review
                        if not (scene_route.isolated_led(result,layout) or
                                scene_route.calibrated_single(result,layout)):
                            result=optical_review.review(self,image,result,layout)
                        from .scene_validation import apply
                        result=apply(self,image,result)
                        if result.get("status")=="unreadable" and not result.get("rejection_evidence"):
                            result=scene_route.glass_scene(self,image,layout,result)
                            from .panel_display import _panel_eligible
                            from .scene_validation import protected, suppress_nonlive
                            if not protected(result) and _panel_eligible(result):
                                lit=scene_route.emitting_row(self,image,layout,retry=True)
                                if lit is not None:
                                    checked=suppress_nonlive(self,image,lit)
                                    if checked.get("status")=="candidate":
                                        result=checked
                    else:
                        from .scene_validation import suppress_nonlive
                        result=suppress_nonlive(self,image,result)
                if self._over_budget() and not result.get("rejection_evidence"):return self._incomplete_scene()
            elif not self._over_budget():
                from .scene_validation import suppress_nonlive
                result=suppress_nonlive(self,image,result)
                if self._over_budget() and not result.get("rejection_evidence"):return self._incomplete_scene()
            if self.target_quantity is None and not self._over_budget():
                from .visible_units import review as review_legend
                result=review_legend(image,result)
                if self._over_budget() and not result.get("rejection_evidence"):
                    return self._incomplete_scene()
            return dict(result,scene_route=mode)
        finally:
            exit_frame_cache(features)
            exit_ocr_cache(ocr)
            exit_deadline(timer)

    def read_instruments(self,image,kind="auto",time_budget_s=None,*,_adaptive=False):
        if getattr(self,'camera_preview',False):
            raise ValueError('camera_preview does not provide verified multimeter results')
        """Find all valid observations before selecting a station's measurement."""
        budget=self.time_budget_s if time_budget_s is None else time_budget_s
        token=enter_deadline(budget)
        try:
            result=self._read_instruments(image,kind,time_budget_s,_adaptive=_adaptive)
            if self._over_budget():return self._incomplete_scene()
            if (not _adaptive and kind in ('auto',None) and self.target_quantity is None
                    and self.pointer_reader is None):
                from .post_review import review
                result=review(self,image,result)
                if self._over_budget():return self._incomplete_scene()
            return result
        finally:
            exit_deadline(token)

    def _read_instruments(self,image,kind,time_budget_s,*,_adaptive):
        """Keep grouping and the lead checks within the same time budget."""
        from .instrument_scene import prior_readings,publish
        scene=self
        if self.target_quantity is not None:
            scene=copy(self)
            if 'digital' in scene.__dict__:
                scene.digital=copy(self.digital)
            scene.target_quantity=None
        if _adaptive:
            p=scene._read_observation(image,kind,time_budget_s,True,adaptive=_adaptive)
        else:
            p=scene._read_observation(image,kind,time_budget_s,True)
        if p.get('scene_incomplete'):
            return p
        rows=prior_readings(p)
        from .instrument_scene import location,valid_box
        from .measurement_units import live_reading
        # A validated single-reader observation can have a detector box
        # attached to the classification, rather than to the final value.
        # Preserve unlocalized results in the list, without making up a box
        # for matching, and never mix them with independently located rows.
        if (not rows and live_reading(p) and not p.get("channels") and
                not p.get("instruments") and p.get("selected_channel") is None
                and p.get("kind") in ("digital","pointer") and not p.get("ambiguous_target")):
            box=(p.get("classification")or{}).get("bbox")
            single={k:v for k,v in p.items() if k not in ("instruments","instrument_count")}
            if location(single) is None and valid_box(box):
                single.update(bbox=box,bbox_source="family_detector")
            if location(single) is None:
                single["location_unavailable"]=True
            rows=[single]
        ancillary=[]
        if len(rows)>1:
            from .scene_context import separate
            rows,ancillary=separate(image,rows,scene)
            if scene._over_budget():return self._incomplete_scene()
            rows=sorted(rows,key=lambda r:tuple(location(r)[:2]))
        if scene.pointer_reader is None and rows and not scene._over_budget():
            from . import input_ports
            rows=[input_ports.attach(scene,image,row) for row in rows]
            if scene._over_budget():return self._incomplete_scene()
        unresolved=p.get('unresolved_windows')
        if rows:
            p=publish(rows,p,self.target_quantity)
            if unresolved:
                p=dict(p,unresolved_windows=unresolved,reacquire_recommended=True)
        elif self.target_quantity is not None:
            p=inspection_result(p,self.target_quantity)
        if ancillary:
            p=dict(p,auxiliary_regions=ancillary)
        return dict(p,instruments=rows,instrument_count=len(rows))

    def _read_observation(self,image,kind,time_budget_s,all_instruments,*,adaptive=False):
        budget=self.time_budget_s if time_budget_s is None else time_budget_s
        prev_deadline=self._deadline
        dl_token=enter_deadline(budget)
        if budget is not None and budget > 0:
            self._deadline=time.monotonic()+float(budget)
        else:
            self._deadline=None
        ocr_token=enter_ocr_cache()
        fast_token=enter_frame_cache()
        try:
            staged = {} if all_instruments else None
            if all_instruments:
                from .instrument_scene import panel_scan
                multiple=panel_scan(self,image,kind,staged)
                if self._over_budget():
                    return self._incomplete_scene()
                if multiple is not None:
                    from .hidden_stop import append_unresolved
                    return append_unresolved(multiple,staged)
                # Extra boxes from the layout probe are not proof of a second
                # instrument. Keep the complete single-reader checks available.
                if adaptive:
                    from .scene_route import single_window,one_verified_panel,verified_arc,verified_window,corroborated_panel
                    if self.target_quantity is None:
                        window=(single_window(adaptive,staged) or one_verified_panel(staged,adaptive)
                            or verified_window(staged,adaptive) or verified_arc(self,image,staged,adaptive)
                            or corroborated_panel(self,image,staged))
                        if window is not None:
                            from .hidden_stop import append_unresolved
                            return append_unresolved(window,staged)
                    all_instruments=False
            core=self.read_core_frame(image,kind)
            if self._over_budget():
                return self._incomplete_scene()
            result=self.review_readout(image,core,kind)
            if self.pointer_reader is None and not self._over_budget():
                result=self.review_precision(image,result,kind)
            if (self.target_quantity is not None and kind in ('auto',None,'digital')
                    and self.pointer_reader is None and not self._over_budget()):
                result=self._review_station_lcd(image,result)
            if (self.pointer_reader is None and kind in ('auto',None,'pointer')
                    and result.get('value') is None and result.get('status')=='unreadable'
                    and image.ndim==3 and image.shape[2]==3 and min(image.shape[:2])>=40
                    and not self._over_budget()):
                from . import electrical_locator
                if electrical_locator.eligible(result) and self.electrical_faces is not None:
                    result=electrical_locator.review(self,image,result,self.electrical_faces)
            if (self.pointer_reader is None and self.target_quantity is None
                    and kind in ('auto',None,'digital') and not self._over_budget()):
                from . import lcd_orientation
                result=lcd_orientation.review(self,image,result,kind)
            if (self.pointer_reader is None and self.target_quantity is None and not self._over_budget()
                    and kind in ('auto',None,'digital','pointer') and image.ndim==3
                    and image.shape[2]==3 and min(image.shape[:2])>=40):
                result=self.review_transfer(image,result,kind)
                result=self.review_scene(image,result,kind)
                result=self.review_occlusion(image,result,kind)
                result=self.review_field(image,result,kind)
                if not self._over_budget():
                    from .instrument_scene import review
                    result=review(self,image,result,kind,all_instruments,staged)
                    if not all_instruments and kind!='pointer' and result.get('status')=='unreadable':
                        from .lcd_cells import complementary
                        result=complementary(self,image,result)
                        if result.get('status')=='unreadable' and not self._over_budget():
                            from .field_rows import fallback
                            result=fallback(self,image,result)
            if (self.pointer_reader is None and self.target_quantity is None and kind in ("digital","auto",None)
                    and not self._over_budget() and result.get('kind')=='digital' and not result.get('unit')
                    and result.get("status")=="candidate"):
                from . import endcap
                result=endcap.attach(self,image,result)
            if adaptive and not self._over_budget():
                from .scene_route import restore_single
                result=restore_single(result,staged)
            from .physical_invariants import enforce_physical_invariants
            result=enforce_physical_invariants(result)
            if (self.pointer_reader is None and self.target_quantity is None and kind in ("digital","auto",None)
                    and result.get("kind")=="digital" and result.get("status")=="candidate"
                    and not result.get("unit") and not self._over_budget()):
                from . import rotary_index
                result=rotary_index.attach(self,image,result)
            if (self.pointer_reader is None and not all_instruments and not adaptive
                    and kind in ('auto',None,'digital') and not self._over_budget()):
                from . import input_ports
                result=input_ports.attach(self,image,result)
            if (not all_instruments and not adaptive and not self.auto_scene
                    and self.pointer_reader is None and not self._over_budget()):
                from .scene_validation import suppress_nonlive
                result=suppress_nonlive(self,image,result)
            if (not self.auto_scene and self.pointer_reader is None and
                    self.target_quantity is None and not self._over_budget()):
                from .visible_units import review as review_legend
                result=review_legend(image,result)
            # A partial core result may precede the polarity, lead and
            # duplicate checks. Do not present it as a completed reading.
            if self._over_budget() and not result.get('rejection_evidence'):
                return self._incomplete_scene()
            if staged and staged.get('covered_stops'):
                from .hidden_stop import append_unresolved
                result=append_unresolved(result,staged)
            return result
        finally:
            self._deadline=prev_deadline
            exit_deadline(dl_token)
            exit_frame_cache(fast_token)
            exit_ocr_cache(ocr_token)

    @staticmethod
    def _incomplete_scene():
        return dict(status='unreadable',kind='unknown',reason='scene_time_budget_exceeded',
                    value=None,unit=None,text=None,alarm=None,acceptance_passed=False,
                    scene_incomplete=True,instrument_count=0,instruments=[],measurements=[])

    def review_field(self, image, prior, kind='auto'):
        """Last image-only consistency check for joint dial landmarks and full unit words."""
        from . import field_review
        return field_review.review(self, image, prior, kind)

    def review_occlusion(self,image,prior,kind='auto'):
        """Require physical evidence for a hidden endpoint or a truncated last digit."""
        if (self.pointer_reader is not None or self.target_quantity is not None or self._over_budget()
                or prior.get('status')!='candidate' or prior.get('acceptance_passed')
                or any(prior.get(k) for k in ('channels','alarm','display_state','state','requested_quantity'))):
            return prior
        if kind in ('auto',None,'pointer') and prior.get('kind')=='pointer':
            from . import terminal_tick
            return terminal_tick.review(self,image,prior)
        if kind in ('auto',None,'digital') and prior.get('read_path')=='lcd_verified_row':
            from . import emissive_tail,lcd_tail
            if emissive_tail.eligible(prior):return emissive_tail.review(self,image,prior)
            return lcd_tail.review(self,image,prior)
        return prior

    def review_scene(self,image,prior,kind='auto'):
        """Verify a weak two-anchor arc or a luminous display without station hints."""
        if (self.pointer_reader is not None or self.target_quantity is not None or self._over_budget()
                or prior.get('display_state') or prior.get('state') or prior.get('channels')):
            return prior
        if kind in ('auto',None,'pointer') and prior.get('kind')=='pointer':
            from . import round_recovery
            q=round_recovery.reversed_axis(self,image,prior)
            if q is not prior:return q
            q=round_recovery.review(self,image,prior)
            if q is not prior:return q
        if kind in ('auto',None,'digital') and not self._over_budget():
            from . import emissive_cells,side_lcd
            q=emissive_cells.review(self,image,prior)
            if q is not prior or self._over_budget():return q
            return side_lcd.review(self,image,prior)
        return prior

    def review_transfer(self,image,prior,kind='auto'):
        """Last optical check. Never override explicit stations or a display state."""
        if (self.pointer_reader is not None or self.target_quantity is not None or self._over_budget()
                or prior.get('display_state') or prior.get('state') or prior.get('channels')):
            return prior
        if kind in ('auto',None) or (kind=='pointer' and prior.get('kind')=='pointer'):
            from . import shaft_origin_check
            result=shaft_origin_check.review(image,prior)
            if result is not prior:return result
        if kind not in ('auto',None,'digital') or self._over_budget():return prior
        from . import led_scene_recovery,lcd_transfer
        result=led_scene_recovery.review(self,image,prior)
        if result is not prior or self._over_budget():return result
        if not lcd_transfer.eligible(prior):return prior
        result=lcd_transfer.localized_tft(self,image,prior)
        if result is not prior or self._over_budget():return result
        result=lcd_transfer.review(self,image,prior)
        if result is not prior and not self._over_budget():
            from . import lcd_extra_units
            result=lcd_extra_units.review(image,result)
        return result

    @cached_property
    def cell_detector(self):
        from .lcd_cells import WEIGHT
        path=self.root/'models'/WEIGHT
        if not path.is_file():
            return None
        from meter_robot.inference_yolo import YOLO
        return YOLO(str(path))

    @cached_property
    def illuminated_rows(self):
        from . import emitting_rows as er
        from . import led_rows as led
        folder=self.root/'models'
        if not all((folder/name).is_file() for name in (er.CORNERS,er.READ)):
            return None
        from meter_robot.inference_yolo import YOLO
        import torch
        net=led.LedTranscriber()
        net.load_state_dict(torch.load(folder/er.READ,map_location='cpu',weights_only=True))
        return YOLO(str(folder/er.CORNERS)),net.eval().to(self.device),self.device

    @cached_property
    def compact_digits(self):
        from . import emitting_rows as er
        from . import led_rows as led
        path=self.root/'models'/er.PIN
        if not path.is_file():return None
        import torch
        net=led.LedTranscriber()
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        return net.eval().to(self.device)

    @cached_property
    def pixel_screen(self):
        from . import miniature_rows as screen, led_rows as led
        folder=self.root/'models'
        if not all((folder/name).is_file() for name in (screen.CORNER_WEIGHT,screen.LINE_WEIGHT)):
            return None
        from meter_robot.inference_yolo import YOLO
        import torch
        net=led.LedTranscriber()
        net.load_state_dict(torch.load(folder/screen.LINE_WEIGHT,map_location='cpu',weights_only=True))
        return YOLO(str(folder/screen.CORNER_WEIGHT)),net.eval().to(self.device)

    @cached_property
    def luminous_screen(self):
        from . import line_consensus as lc, led_rows as led
        path = self.root / "models" / lc.LIGHT_READER
        if not path.is_file():
            return None
        import torch
        net = led.LedTranscriber()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return net.eval().to(self.device)

    @cached_property
    def line_structure(self):
        from . import line_consensus as lc, decimal_check
        folder = self.root / "models"
        rank = lc.parameters(folder / lc.WEIGHT)
        path = folder / decimal_check.WEIGHT
        if rank is None or not path.is_file():
            return None
        from . import dial_landmarks
        return rank, dial_landmarks.load(path, "cpu")

    @cached_property
    def control_screen(self):
        from . import field_rows as screen, led_rows as led
        folder=self.root/'models'
        if not all((folder/name).is_file() for name in (screen.CORNER_WEIGHT,screen.LINE_WEIGHT)):
            return None
        if self.compact_digits is None:return None
        from meter_robot.inference_yolo import YOLO
        import torch
        net=led.LedTranscriber()
        net.load_state_dict(torch.load(folder/screen.LINE_WEIGHT,map_location='cpu',weights_only=True))
        return YOLO(str(folder/screen.CORNER_WEIGHT)),net.eval().to(self.device),self.compact_digits,self.device

    @cached_property
    def cabinet_faces(self):
        """Auxiliary pose model for smaller instruments on a common enclosure."""
        path=self.root/'models/cabinet_face_pose.pt'
        if not path.is_file():
            return None
        from meter_robot.inference_yolo import YOLO
        return YOLO(str(path))

    @cached_property
    def electrical_faces(self):
        path=self.root/'models/electrical_face_pose.pt'
        if not path.is_file():
            return None
        from meter_robot.inference_yolo import YOLO
        return YOLO(str(path))

    def review_precision(self,image,prior,kind='auto'):
        """Post-check visual evidence before discarding a reading or publishing a candidate."""
        if (prior.get('status') not in ('candidate','unreadable') or prior.get('display_state')
                or prior.get('state') or prior.get('scale_selection_uncertain') or self._over_budget()
                or image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<24):
            return prior
        if kind in ('auto',None,'digital') and prior.get('kind')=='digital':
            from . import led_emission_review,lcd_extra_units,lcd_transcription
            result=led_emission_review.review(self,image,prior)
            if result is not prior:return result
            if prior.get('value') is not None:
                revised=lcd_transcription.review(image,prior)
                if revised is not prior:
                    revised=inspection_result(revised,self.target_quantity)
                return lcd_extra_units.review(image,revised)
        if (kind in ('auto',None,'pointer') and prior.get('kind')=='pointer'
                and not self._over_budget() and not prior.get('channels')):
            from . import sector_contrast,closed_arc,open_arc,tick_registration
            result=tick_registration.review(image,prior)
            if result is not prior:return inspection_result(result,self.target_quantity)
            result=sector_contrast.review(image,prior)
            if result is not prior:return inspection_result(result,self.target_quantity)
            if (prior.get('value') is None and not self._over_budget()
                    and prior.get('reason')!='requested_quantity_not_visible'):
                optical=self.optical_dial
                result=closed_arc.review(image,prior,optical.numeral if optical is not None else None)
                if result is not prior:
                    result=describe(result,prior.get('classification'))
                    if result.get('unit'):
                        result.setdefault('unit_source','isolated_arc_glyph')
                        result['instrument_type_source']='printed_legend'
                    return inspection_result(result,self.target_quantity)
                if not self._over_budget():
                    result=open_arc.review(image,prior)
                    if result is not prior:return inspection_result(result,self.target_quantity)
        if (kind in ('auto',None,'digital') and prior.get('value') is None
                and self.target_quantity is None and not self._over_budget()
                and prior.get('kind') in ('digital','pointer','unknown')):
            from . import lcd_outline
            result=lcd_outline.recover(image,prior,expired=self._over_budget)
            if result is not prior:return inspection_result(result)
            if not self._over_budget():
                from . import lcd_secondary
                result=lcd_secondary.review(self,image,prior)
                if result is not prior:return inspection_result(result)
        return prior

    def _review_station_lcd(self,image,prior):
        """Let a missing LCD legend be read before applying the station filter."""
        if (prior.get('kind')!='digital' or prior.get('status')!='unreadable'
                or prior.get('reason')!='requested_quantity_not_visible'
                or prior.get('value') is not None or prior.get('unit') or prior.get('display_state')
                or prior.get('channels') or (prior.get('displays_found') or 0)>1
                or prior.get('adjacent_display_clipped')
                or (prior.get('read_path') or '').startswith(('led_', 'industrial_led', 'verified_emitting_register'))):
            return prior

        # Keep requested-row selection for multi-line displays. On a single LCD,
        # the edge and perspective readers may need the original, unitless digits
        # to reconstruct a complete row. Use a shallow view of the same models
        # and frame caches; never change the active station or restart its budget.
        neutral=copy(self)
        neutral.digital=copy(self.digital)
        neutral.target_quantity=None
        row=neutral.read_core_frame(image,'digital')
        if (self._over_budget() or row.get('kind')!='digital' or row.get('channels')
                or row.get('display_state') or (row.get('displays_found') or 0)>1
                or row.get('status') not in ('unreadable','candidate') or row.get('unit')):
            return prior
        recovered=neutral.review_readout(image,row,'digital')
        if not self._over_budget() and recovered.get('value') is not None and not recovered.get('unit'):
            from . import lcd_extra_units
            recovered=lcd_extra_units.review(image,recovered)
        if (self._over_budget() or recovered.get('kind')!='digital'
                or recovered.get('status')!='candidate' or not recovered.get('unit_source')
                or recovered.get('channels') or recovered.get('display_state')
                or (recovered.get('displays_found') or 0)>1 or recovered.get('adjacent_display_clipped')):
            return prior
        checked=inspection_result(recovered,self.target_quantity)
        return checked if checked.get('value') is not None else prior

    def review_readout(self,image,result,kind="auto"):
        if self.pointer_reader is not None:
            from .offline import OfflineReader
            if not isinstance(self.pointer_reader,OfflineReader):return result
        if kind in ('auto',None,'digital'):
            from . import display_edges, lcd_unit_recovery
            if display_edges.eligible(result,image.shape):
                revised=display_edges.review(self,image,result)
                if revised is not result:result=revised
            if not self._over_budget() and lcd_unit_recovery.eligible(result):
                revised=lcd_unit_recovery.recover_lcd_unit(
                    image,result,self.digital,
                    ocr=lambda: getattr(self.pointer,'ocr',None),
                    target_quantity=self.target_quantity,
                    vlm_verifier=self.vlm_unit_verifier,
                )
                if revised is not result:return revised
            if result.get('kind')=='digital':
                return result
        if kind in ('auto',None,'pointer'):
            from . import dial_target
            if dial_target.eligible(result):
                return dial_target.review(self,image,result)
        return result

    def read_core_frame(self,image,kind="auto"):
        result=self.read_routed_frame(image,kind)
        if self._over_budget():
            return result
        from .lcd_screen_locator import area, consider, intersection, revise
        from .lcd_register_evidence import (
            eligible as eligible_register,
            eligible_frame,
            review as review_register_evidence,
        )
        from . import unread_display
        screen=None
        needs_digital_review=(kind in ('auto',None,'digital') and self.pointer_reader is None)
        if needs_digital_review and self.lcd_screen is not None:
            # Only run the multi-crop LCD screen locator when the result can actually use it.
            if consider(result,True) or eligible_register(result) or unread_display.eligible(result):
                screen=self.lcd_screen.locate(image)
        if consider(result,screen) and screen.row is None and result.get('kind')=='digital' and result.get('value') is None:
            result=dict(result,**screen.fields())
        elif consider(result,screen) and screen.row is not None:
            result=revise(self.digital,image,screen,result,self.target_quantity)
        if (screen is not None and result.get('kind')=='digital' and result.get('screen_bbox') is None
                and not (result.get('read_path') or '').startswith(('led_','industrial_led'))):
            bb=result.get('bbox')
            if bb is None or intersection(screen.glass,np.asarray(bb,float))>=.45*area(np.asarray(bb,float)):
                result=dict(result,**screen.fields())
        if needs_digital_review and not self._over_budget():
            if eligible_frame(image,screen,result):
                result=review_register_evidence(self.digital,image,screen,result,self.target_quantity)
            if not self._over_budget() and unread_display.eligible(result):
                result=unread_display.review(self.digital,image,screen,result,self.target_quantity)
        if kind in ('auto',None,'pointer') and self.pointer_reader is None and not self._over_budget():
            from . import unread_dial
            if unread_dial.eligible(result):
                result=unread_dial.review(self,image,result)
        return result

    def read_routed_frame(self,image,kind):
        result=self._read_frame(image,kind)
        if result.pop('_fast_electrical_finalized',False):
            return result
        if result.get('reason')=='undivided_scale_interval' or self._over_budget():
            return result
        from .local_scale_interpolation import review_candidate
        reviewed=review_candidate(image,result,self)
        if reviewed is not result:
            result=inspection_result(reviewed,self.target_quantity)
        if (result.get('read_path')=='registered_range_terminal' and result.get('active_range') is not None) or self._over_budget():
            return result
        if kind in ('auto',None,'pointer') and self.pointer_reader is None:
            from .pointer_recovery import recover
            recovered=recover(image,result,self)
            if recovered is not result:
                recovered=describe(recovered,result['classification'])
                recovered['instrument_type_source']='visible_scale'
                result=inspection_result(recovered,self.target_quantity)
            if not self._over_budget() and result.get('kind')=='pointer' and self.graduations is not None:
                revised=self.graduations.review(image,result,getattr(self.pointer,'scale_reader',None))
                if revised is not result:
                    result=inspection_result(revised,self.target_quantity)
            if not self._over_budget() and result.get('kind')=='pointer' and self.optical_dial is not None:
                from .optical_dial import applicable
                if applicable(result):
                    revised=self.optical_dial.review(image,result,self.pointer.ocr,getattr(self.pointer,'scale_reader',None))
                    if revised is not result:
                        result=inspection_result(revised,self.target_quantity)
            if not self._over_budget():
                from .visible_shaft import eligible, recover as recover_visible_shaft
                if eligible(result):
                    revised=recover_visible_shaft(image,result,self.pointer.ocr)
                    if revised is not result:
                        result=inspection_result(describe(revised,result['classification']),self.target_quantity)
        if kind in ('auto',None,'pointer') and not self._over_budget():
            revised=self.review_scale_layout(image,result)
            if revised is not result:
                result=inspection_result(revised,self.target_quantity)
            if not self._over_budget():
                revised=self.review_pointer_evidence(image,result)
                if revised is not result:
                    result=inspection_result(revised,self.target_quantity)
            if not self._over_budget():
                revised=self.review_voltage_graduations(image,result)
                if revised is not result:
                    result=inspection_result(revised,self.target_quantity)
            if not self._over_budget():
                revised=self.review_pressure_graduations(image,result)
                if revised is not result:
                    result=inspection_result(revised,self.target_quantity)
        if kind in ('auto',None) and self.pointer_reader is None and result.get('kind') in ('pointer','unknown') and not self._over_budget():
            from .passive_glass import review_family
            digital=review_family(self,image,result)
            if digital is not result:
                initial=result.get('classification') or {}
                decision=dict(family='digital',source='rectified_glass_digits_and_unit',
                              initial_family=initial.get('family'),initial_score=initial.get('score'))
                result=inspection_result(describe(digital,decision),self.target_quantity)
        return result

    def review_pressure_graduations(self,image,result):
        from . import pressure_bracket_ticks
        method=pressure_graduation_method(result)
        if method is None:return result
        if method is pressure_bracket_ticks:
            optical=self.optical_dial
            return method.review(image,result,optical.numeral) if optical is not None else result
        return method.review(image,result,getattr(self.pointer,'ocr',None))

    def review_voltage_graduations(self,image,result):
        from . import lower_dial_ticks, visible_zero_stop, voltmeter_local_ticks
        if visible_zero_stop.eligible(result):
            return visible_zero_stop.review(image,result)
        for method in (voltmeter_local_ticks,lower_dial_ticks):
            if method.eligible(result):
                revised=method.review(image,result,getattr(self.pointer,'ocr',None))
                if revised is not result:
                    return revised
        return result

    def review_pointer_evidence(self,image,result):
        from . import enclosed_dial, printed_current_unit, shaft_disambiguation, verified_pressure_scale
        if (result.get('kind')!='pointer' or result.get('value') is None or result.get('status') not in (None,'candidate')
                or result.get('channels') or result.get('selected_channel') is not None or result.get('active_range') is not None
                or result.get('active_terminal') or result.get('scale_selection_uncertain')):
            return result
        if shaft_disambiguation.eligible_shaft(result):
            result=shaft_disambiguation.review_shaft(image,result,lambda: getattr(self.pointer,'ocr',None))
        if enclosed_dial.eligible(result):
            ocr=getattr(self.pointer,'ocr',None)
            if callable(getattr(ocr,'readtext',None)):
                result=enclosed_dial.review(image,result,ocr)
        if verified_pressure_scale.eligible(result):
            ocr=getattr(self.pointer,'ocr',None)
            if callable(getattr(ocr,'readtext',None)):
                optical=self.optical_dial
                result=verified_pressure_scale.review(image,result,ocr,optical.numeral if optical else None)
        if printed_current_unit.eligible(result):
            ocr=getattr(self.pointer,'ocr',None) if result['unit']=='kA' else None
            result=printed_current_unit.review(image,result,ocr)
        return result

    def review_requested_pointer_unit(self,image,result):
        # At configured stations the next quantity filter drops unlabelled readings.
        # Inspect the printed legend while the original candidate still has its shaft.
        if self.target_quantity is None or result.get('unit') is not None or result.get('kind')!='pointer':
            return result
        if quantity_matches('pressure',self.target_quantity):
            if result.get('read_path')=='local_angular_bracket':
                result=self.review_pointer_evidence(image,result)
            elif result.get('read_path')=='numbered_tick_grid':
                result=self.review_pressure_graduations(image,result)
        if result.get('unit') is None and quantity_matches('voltage',self.target_quantity):
            result=self.review_voltage_graduations(image,result)
        return result

    def review_scale_layout(self,image,result):
        from .irregular_graduations import eligible,review
        from .scale_origin import eligible_origin,review_origin
        check_origin=eligible_origin(result)
        if not (check_origin or eligible(result)):
            return result
        optical=self.optical_dial
        numeral=optical.numeral if optical is not None else None
        if check_origin:
            result=review_origin(image,result,numeral)
        if eligible(result):
            result=review(image,result,self.pointer.ocr,numeral)
        return result

    def _read_frame(self,image,kind="auto"):
        if kind in ('auto',None,'pointer') and self.pointer_reader is None and self.multirange_panel is not None:
            panel=self.multirange_panel.read(image)
            if panel is not None and quantity_matches(UNIT_QUANTITY.get(panel.get('unit')),self.target_quantity):
                decision=dict(family='pointer',source='registered_graduations_and_terminal_row')
                return inspection_result(describe(panel,decision),self.target_quantity)
        decision=self.classify(image) if kind in ("auto",None) else {"family":{"linear":"liquid_column"}.get(kind,kind),"source":"operator"}
        family=decision["family"]
        graphic=None
        if kind in ('auto',None) and family in ('pointer','unknown','other') and blue_screen(image):
            graphic=graphic_measurement(image,lambda:self.pointer.ocr)
            if graphic and graphic.get('read_path')!='matrix_screen_ocr' and not graphic.get('unit'):
                from .digital_quantity import box_ocr
                words=' '.join(t.lower() for t,c,_ in box_ocr(self.pointer.ocr,image) if c>=.55)
                if not (re.search(r'\b(?:resistance|voltage|current|temperature|frequency)\b',words)
                        and re.search(r'\b(?:auto|manual|menu|setup|range|trigger|save)\b',words)):
                    graphic=None
        if graphic is not None:
            from .digital_quantity import read_text_channels
            result=read_text_channels(self.pointer.ocr,image,graphic,self.target_quantity)
            decision=dict(family='digital',source='graphic_display_and_register',
                          initial_family=family,initial_score=decision.get('score'))
            family='digital'
        elif family=="pointer":
            if self.pointer_reader is None and self.electrical_reviewer is not None:
                from .fast_electrical import try_read as fast_electrical_read
                fast=fast_electrical_read(self,image,decision)
                if fast is not None:
                    return fast
            result=self.pointer_candidate(image)
            if result.get('reason')=='undivided_scale_interval':
                return inspection_result(describe(result,decision),self.target_quantity)
        elif family=="digital":
            result=self.digital.read_frame(image)
        elif family=="liquid_column":
            result=self.column.read_frame(image)
        elif family in ("unknown","other"):
            result=dict(kind="unknown",status="unreadable",value=None,unit=None,reason="unsupported_or_uncertain_meter_family",alarm=None,acceptance_passed=False)
        else:raise ValueError(f"Unknown meter family {family!r}")
        if (kind in ('auto', None) and graphic is None and decision['score'] < .82 and family in ('digital','unknown','other')
                and result.get('value') is None and not result.get('display_state') and not result.get('channels')
                and not ((result.get('requested_quantity') or result.get('requested_quantities')) and result.get('bbox'))):
            candidate = self.pointer_candidate(image)
            if self.verified_pointer(candidate):
                decision = dict(decision, family='pointer', frame_family=family, source='printed_scale_and_visible_needle')
                result = candidate
        if (kind in ('auto',None) and result.get('kind')=='pointer' and
                result.get('read_path')=='local_angular_bracket' and decision.get('frame_family') in ('digital','unknown','other')):
            from .digital_quantity import box_ocr, screen_state, state_result
            state=screen_state(box_ocr(self.pointer.ocr,image),image.shape)
            if state:
                decision=dict(family='digital',source='display_status_text',initial_family=decision['family'])
                result=state_result(state)
        if result.get('kind') == 'pointer':
            output = self.identify_dial(image, result, decision)
        else:
            output = describe(result,decision)
        if self._over_budget():
            return inspection_result(output,self.target_quantity)
        output = self.review_display(image,output)
        if not self._over_budget():
            output = self.review_tachometer(image,output)
        if kind in ('auto',None):
            if not self._over_budget():
                output=self.review_unread_panel(image,output)
            from .dashboard_panel import targets,retry_selected_print
            if not self._over_budget():
                output=targets(self,image,output)
            if not self._over_budget():
                output=self.review_electrical_bracket(image,output)
            if not self._over_budget():
                output=self.review_requested_pointer_unit(image,output)
            if self._over_budget():
                return inspection_result(output,self.target_quantity)
            from .matrix_screen import review_graphic_page
            checked=retry_selected_print(self,image,inspection_result(output,self.target_quantity),self.target_quantity)
            if self._over_budget():
                return checked
            result=self.finish_electrical(image,review_graphic_page(self,image,checked))
            if self.pointer_reader is None and result.get('value') is None and self.electrical_reviewer is not None and not self._over_budget():
                localized=self.electrical_scene.recover(image,result)
                if localized is not result:
                    decision=dict(family='pointer',source='localized_electrical_scale')
                    return inspection_result(describe(localized,decision),self.target_quantity)
            return result
        if not self._over_budget():
            output=self.review_electrical_bracket(image,output)
        if not self._over_budget():
            output=self.review_requested_pointer_unit(image,output)
        result=inspection_result(output,self.target_quantity)
        return self.finish_electrical(image,result) if (kind=='pointer' and not self._over_budget()) else result
