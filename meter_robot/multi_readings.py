"""Opt-in whole-image reader for several measurements on one LCD.

Usage: python -m meter_robot.multi_readings --image image.jpg [--gpu]
The existing single-reading API, alarm policy and weights are unchanged.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .measurement_units import UNIT_QUANTITY, live_reading
from .physical_invariants import enforce_physical_invariants
from .screen_fields import read_fields


def _box(value):
    return (isinstance(value,(list,tuple)) and len(value)==4 and
            all(isinstance(x,(int,float)) for x in value) and
            0<=value[0]<value[2]<=1 and 0<=value[1]<value[3]<=1)


def _eligible(prior):
    if prior.get('kind')!='digital' or prior.get('status') not in ('candidate','multi_display'):
        return False
    if len(prior.get('instruments') or [])>1 or prior.get('selected_instrument') is not None:
        return False
    rows=[prior]+(prior.get('channels') or [])+(prior.get('instruments') or [])
    for row in rows:
        if row.get('alarm') is not None or any(row.get(k) for k in (
                'display_state','state','station_id','requested_quantity','requested_quantities',
                'requested_channel','active_range','configured_range','rejection_evidence',
                'scene_incomplete','wiring_conflict','unit_conflict','selector_evidence',
                'acceptance_passed','confirmed','selected_by_user','target_roi','historical')):
            return False
        if row.get('role') or row.get('status') not in (None,'candidate','multi_display'):
            return False
        if row.get('bbox') is not None and not _box(row['bbox']):
            return False
    if prior.get('screen_bbox') is not None and not _box(prior['screen_bbox']):
        return False
    return bool((_box(prior.get('bbox')) and live_reading(prior)) or prior.get('channels'))


def _overlap(a,b):
    x,y,r,v=a
    l,t,u,d=b
    common=max(0,min(r,u)-max(x,l))*max(0,min(v,d)-max(y,t))
    return common/min((r-x)*(v-y),(u-l)*(d-t))


def _channel(item):
    box=item['bbox']
    text=item['text']
    unit=item.get('unit')
    return dict(kind='digital',status='candidate',text=text,value=float(text),unit=unit,
                quantity=UNIT_QUANTITY.get(unit),bbox=box,primary_row_bbox=box,
                unit_bbox=item.get('unit_bbox'),digit_string=''.join(c for c in text if c.isdigit()),
                read_path='same_screen_field',views=item.get('views',0),
                review_required=True,estimate_only=True,acceptance_passed=False,alarm=None)


def _combine(prior, fields):
    """Reconcile by row location, never by largest value or by typical measurement ranges."""
    saved=[c for c in prior.get('channels') or [] if c.get('read_path')=='measurement_row'
           and live_reading(c) and _box(c.get('bbox')) and c.get('text')]
    current=live_reading(prior) and _box(prior.get('bbox')) and prior.get('text')
    if current:
        saved=[prior]+[c for c in saved if _overlap(c['bbox'],prior['bbox'])<.50]
    rows=[dict(f) for f in fields]
    for old in saved:
        # A previously labelled measurement has the same standing in every
        # position. A neighbouring icon must not replace its integer digits.
        established = old is prior or old.get('unit') in UNIT_QUANTITY
        hits=[q for q in rows if _overlap(q['bbox'],old['bbox'])>.52]
        if len(hits)>1:
            # A single merged detection can span two independently labelled fields.
            if not all(q.get('unit') for q in hits):
                return prior
            continue
        if not hits:
            if established:
                rows.append(dict(old))
            continue
        found=hits[0]
        if old['text']!=found['text']:
            extension=found['text'].startswith(old['text']+'.')
            if established and not extension:
                rows[rows.index(found)]=dict(old)
                continue
        degree=found.get('degree_confirmed') and old.get('unit') in ('°C','°F')
        if old.get('unit') and (not found.get('unit') or not degree):
            found.update(unit=old['unit'],unit_bbox=old.get('unit_bbox'))
    if len(rows)==1 and current:
        field=rows[0]
        if (prior.get('unit') or prior.get('channels') or not field.get('unit')
                or field.get('text')!=prior.get('text')
                or not _box(field.get('unit_bbox'))):
            return prior
        out=dict(prior,**_channel(field),measurements=[],unit_evidence='local_glyph_group')
        if prior.get('instruments'):
            out['instruments']=[dict(prior['instruments'][0],**_channel(field),measurements=[])]
        return out
    # A unitless secondary reading needs independent digit evidence as well
    # as its own live base register. Never infer a unit from the other row.
    distinct=set()
    chosen=[]
    for f in rows:
        independently_seen=(not f.get('unit') and f.get('digit_confirmed') and len(saved)>=2
                            and any(_overlap(f['bbox'],c['bbox'])>.65
                                    and (f['text']==c['text'] or f['text'].startswith(c['text']+'.'))
                                    for c in saved))
        if not independently_seen and (f.get('unit') not in UNIT_QUANTITY or not _box(f.get('bbox'))):
            if current and _box(f.get('bbox')) and _overlap(f['bbox'],prior['bbox'])>.52:
                return prior
            continue
        quantity=UNIT_QUANTITY.get(f.get('unit'))
        if quantity in distinct or any(_overlap(f['bbox'],q['bbox'])>.18 for q in chosen):
            return prior
        if _box(f.get('unit_bbox')) and any(_box(q.get('unit_bbox')) and
                _overlap(f['unit_bbox'],q['unit_bbox'])>.30 for q in chosen):
            return prior
        distinct.add(quantity)
        chosen.append(f)
    if len(chosen)<2:
        return prior
    if current and not any(_overlap(c['bbox'],prior['bbox'])>.52 for c in chosen):
        return prior
    # Do not borrow a labelled row from an adjacent screen. With no glass
    # proposal, require a group of rows from the original display parser.
    screen=prior.get('screen_bbox')
    if not screen and len(saved)<2:
        return prior
    for c in chosen:
        if any(_overlap(c['bbox'],old['bbox'])>.52 for old in saved):
            continue
        if not screen or _overlap(c['bbox'],screen)<.65:
            return prior
    channels=[_channel(f) for f in sorted(chosen,key=lambda f:(f['bbox'][1],f['bbox'][0]))]
    return dict(kind='digital',instrument_type='digital_meter',instrument_count=1,
                status='multi_display',reason='multiple_measurement_rows',
                value=None,unit=None,text=None,quantity=None,alarm=None,
                screen_bbox=prior.get('screen_bbox'),channels=channels,reading_count=len(channels),
                read_path='same_screen_fields',review_required=True,estimate_only=True,
                acceptance_passed=False,measurements=[],scene_route=prior.get('scene_route'))


def augment(image,prior,classifier):
    """Use frame pixels and the base prediction only. Never mutate the base result."""
    if classifier is None or not _eligible(prior):
        return prior
    fields=read_fields(image,prior,classifier)
    result=_combine(prior,fields)
    return enforce_physical_invariants(result) if result is not prior else prior


class MultiReadingReader:
    def __init__(self, *, gpu=False, root=None):
        from .auto_reader import AutoMeterReader
        self.base=AutoMeterReader(root=root,gpu=gpu,auto_scene=True)

    def read_frame(self, image):
        if max(image.shape[:2])>1280:
            scale=1280/max(image.shape[:2])
            image=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        prediction=self.base.read_frame(image.copy())
        if not _eligible(prediction):
            return prediction
        return augment(image,prediction,self.base.digital.display_ink)

    def read(self,path):
        photo=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        if photo is None:
            raise ValueError('Cannot decode meter image')
        return self.read_frame(photo)


def main():
    import torch
    parser=argparse.ArgumentParser(description='Read all labelled measurements from one LCD.')
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--gpu',action='store_true')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    reader=MultiReadingReader(gpu=args.gpu)
    with torch.inference_mode():
        result=reader.read(args.image)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist()))


if __name__=='__main__':
    main()
