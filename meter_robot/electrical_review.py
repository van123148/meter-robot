"""Final electrical checks for a single face in the full camera frame."""
from functools import cached_property
import numpy as np

from .electrical_bracket import UNITS
from .electrical_needle import regions
from .measurement_units import UNIT_QUANTITY


def electrical_scope(prior):
    if prior.get('channels') or prior.get('display_state') or prior.get('scale_selection_uncertain') or prior.get('multiplier',1)!=1:return False
    decision=prior.get('classification') or {}
    if decision.get('family')=='other' and decision.get('score',0)>=.87:return False
    if prior.get('unit') not in UNITS|{None}:return False
    if prior.get('instrument_type') not in (None,'pointer_unspecified','ammeter','voltmeter','unknown','digital_meter'):return False
    if prior.get('kind')=='pointer':return True
    return prior.get('kind') in ('unknown','digital') and prior.get('value') is None and prior.get('reason') in (
        'display_not_found','unsupported_or_uncertain_meter_family')


def calibrated_grid(p):
    if not p or p.get('read_path') not in ('numbered_tick_grid','rectified_electrical_face') or not p.get('unit') in UNITS:return False
    actual=sorted({float(z[0]) for z in p.get('printed_matches',[]) if z[2]})
    return len(actual)>=4 and 0. in actual and actual[0]<=p['value']<=actual[-1]


def corroborated_crop(rectified, cropped):
    """A calibrated reading can come from more than one pointer-reading method."""
    if not rectified or rectified.get('value') is None or rectified.get('unit') not in UNITS:
        return False
    if rectified.get('scale_selection_uncertain') or rectified.get('multiplier',1)!=1:
        return False
    v=rectified['value']
    marks=rectified.get('observed_scale_interval') or rectified.get('anchor_values') or []
    if len(set(marks))<2 or not min(marks)<=v<=max(marks):
        return False
    if rectified.get('tip_xy_normalized') is None or rectified.get('pivot_xy_normalized') is None:
        return False
    direct=rectified.get('source_read_path')
    methods={'electrical_scale_sequence','electrical_multiview_scale','learned_graduation_crossing',
             'colored_needle_counted_graduations','traced_sector_print_and_stroke','printed_sector_graduations',
             'matched_print_shaft_consensus','numbered_tick_grid'}
    if direct not in methods:
        return False
    if rectified.get('rectified_views',0)>=2:
        return True
    if not cropped or cropped.get('unit')!=rectified['unit'] or cropped.get('scale_selection_uncertain'):
        return False
    other=cropped.get('value');tip=cropped.get('tip_xy_normalized')
    if other is None or tip is None:
        return False
    return (abs(other-v)<=.018*np.ptp(marks) and
            np.linalg.norm(np.subtract(tip,rectified['tip_xy_normalized']))<.045 and
            (cropped.get('read_path')!=direct or rectified.get('exact_labels',0)>=3))


def cell_reading(prior,options):
    opts=[o for o in options if o['unit'] in UNITS and len(o['labels'])>=4 and o['shaft_score']>=.84]
    if not opts:return None
    opts.sort(key=lambda o:-o['rank']);q=opts[0]
    if any(z['rank']>=q['rank']-.6 and (z['unit']!=q['unit'] or abs(z['value']-q['value'])>.05*np.ptp(q['span'])) for z in opts[1:]):return None
    return dict(kind='pointer',status='candidate',value=q['value'],unit=q['unit'],anchor_values=q['anchors'],
        anchor_xy_normalized=q['mark_xy'],observed_scale_interval=q['span'],pivot_xy_normalized=q['axis'][0],
        tip_xy_normalized=q['axis'][1],pivot_kind='visible_needle_base',bbox=q['bbox'],scale_values=q['labels'],
        read_path='segmented_shaft_and_numbered_row',shaft_score=float(q['shaft_score']),confidence=None,
        experimental=True,estimate_only=True,acceptance_passed=False,alarm=None)


class ElectricalReview:
    def __init__(self,reader):
        self.reader=reader
        self.directory=reader.root/'models'

    @cached_property
    def needle(self):
        from .pointer_mask import NeedleMask
        return NeedleMask(self.reader.device,'electrical_needle.pt',self.directory)

    @cached_property
    def face(self):
        from meter_robot.inference_yolo import YOLO
        return YOLO(str(self.directory/'electrical_face_proposal.pt'))

    @property
    def window(self):
        pointer=self.reader.pointer
        if pointer.window_detector is None:
            from .electrical_window import ElectricalWindow
            pointer.window_detector=ElectricalWindow(self.directory/'electrical_scale_window.pt',self.reader.device)
        return pointer.window_detector

    def published(self,prior,new):
        from .auto_reader import INSTRUMENTS
        q=UNIT_QUANTITY.get(new.get('unit'))
        if not q:return new
        res=dict(new,kind='pointer',quantity=q,instrument_type=INSTRUMENTS[q],classification=prior.get('classification'),
                 reading_basis='with_unit',instrument_type_source='visible_scale')
        if 'printed_value' in res and res.get('multiplier',1)==1:res['printed_value']=res['value']
        return res

    def read(self,image,prior):
        if not electrical_scope(prior):return prior
        from . import needle_registration
        old=prior.get('value');path=prior.get('read_path');reader=self.reader.pointer
        if old is not None and path in {'learned_graduation_crossing','electrical_multiview_scale','numbered_tick_grid','electrical_scale_sequence'}:
            opts=needle_registration.observe(image,prior,self.needle,reader.electrical_feature_matcher,self.window)
            q=needle_registration.choose(prior,opts)
            if q is not prior:return self.published(prior,q)
        if old is not None and (path=='learned_graduation_crossing' or prior.get('unit') and
                (path not in {'numbered_tick_grid','electrical_scale_sequence'} or len(prior.get('scale_values') or prior.get('anchor_values') or [])>2)):
            return prior
        from .trained_electrical_face import detect,read_crop
        hit=detect(image,self.face,self.reader.device)
        boxes=[];second=None
        if hit is not None and hit[1]>=.42:
            box,conf=hit;boxes.append(box);second=read_crop(image,box,reader)
            if second and prior.get('unit') in (None,second.get('unit')):
                compatible=prior.get('quantity') in (None,UNIT_QUANTITY.get(second.get('unit')))
                if compatible and calibrated_grid(second):
                    span=np.ptp(second['observed_scale_interval'])
                    if old is None or (not prior.get('unit') and abs(second['value']-old)<=.035*span):
                        if old is None:second=self.terminal_check(image,second)
                        return self.published(prior,dict(second,source_read_path=second['read_path'],read_path='trained_face_numbered_grid',face_confidence=conf))
                if compatible and old is not None and not prior.get('unit') and prior.get('geometry_method')=='colored_shaft' and (
                        second.get('read_path')=='colored_needle_counted_graduations' and second.get('minor_ticks_verified') and second.get('unit') in UNITS):
                    if abs(second['value']-old)<.02*np.ptp(second['observed_scale_interval']):
                        return self.published(prior,dict(prior,unit=second['unit'],unit_source='cropped_colored_needle_scale'))
                if (old is not None and second.get('unit') in UNITS and second.get('read_path')=='numbered_tick_grid' and
                        second.get('exact_labels',0)>=2 and len(prior.get('scale_values') or prior.get('anchor_values') or [])<=2):
                    from .shaft_tick_count import review
                    q=review(image,box,self.needle,reader.ocr,prior,second)
                    if q is not None:return self.published(prior,q)
        if old is not None:return prior
        if boxes:
            from .shaft_numbers import observe
            size=np.tile(image.shape[1::-1],2)
            for b in regions(image,prior,self.window):
                if not any(np.max(abs((b-o)/size))<.08 for o in boxes):boxes.append(b)
                if len(boxes)>=2:break
            obs=observe(image,prior,boxes[:2],self.needle,reader.ocr)
            q=cell_reading(prior,obs)
            if q is not None:return self.published(prior,q)
        from .electrical_face_retry import review
        q=review(image,prior,reader,self.window)
        if q is not prior and (calibrated_grid(q) or corroborated_crop(q,second)):
            return self.published(prior,self.terminal_check(image,q))
        return prior

    def terminal_check(self,image,p):
        from .range_terminal import selected_range
        t=selected_range(image,self.reader.pointer.ocr,p['unit'])
        if t is None:return p
        interval=p.get('observed_scale_interval') or []
        if len(interval)!=2:return p
        lo,hi=interval
        if lo!=0 or hi<=0:return p
        factor=t['span']/hi
        return dict(p,value=p['value']*factor,observed_scale_interval=[0.,t['span']],
                    anchor_values=[v*factor for v in p['anchor_values']],active_terminal=t,
                    terminal_scale_factor=factor,printed_scale_interval=[lo,hi])

    def read_pale(self,image,prior):
        if not electrical_scope(prior) or prior.get('active_terminal') or prior.get('reason')=='multiple_dials':return prior
        path=prior.get('read_path')
        probability=prior.get('shaft_probability')
        weak_line=path=='electrical_neighbor_ticks' and probability is not None and probability<.40
        if prior.get('value') is not None and not weak_line and path not in (
                'numbered_tick_grid','trained_face_numbered_grid','rectified_electrical_face'):return prior
        from .pale_pointer import results,select
        q=select(prior,results(image,prior,self.reader.pointer.ocr))
        if q is prior and prior.get('value') is None:
            from .ring_needle import observe
            recovered=observe(image,prior,self.reader.pointer.ocr)
            if recovered is not None:q=recovered
        return prior if q is prior else self.published(prior,q)
