"""Recheck a single pointer dial when the main reader could not verify its scale."""
import cv2
import numpy as np

from .measurement_units import UNIT_QUANTITY, quantity_matches

PRESSURE = {'Pa','kPa','MPa','bar','mbar','psi','mmHg','inHg','kg/cm²'}
RETRY_REASONS = {'need at least three visible scale labels', 'Need one isolated dial',
                 'Uncertain dial keypoints', 'Pointer outside scale',
                 'interrupted_shaft_without_verified_scale', 'multiple_dials'}
PHYSICAL_READS = {'needle_and_printed_scale','segmented_local_printed_pair',
                  'segmented_pressure_scale','printed_sector_graduations','numbered_tick_grid',
                  'verified_round_print'}


def needs_recheck(prior):
    if (prior.get('kind')!='pointer' or prior.get('channels') or prior.get('scale_selection_uncertain')
            or prior.get('selected_channel') or prior.get('display_state')):
        return False
    return prior.get('value') is None and prior.get('reason') in RETRY_REASONS


def visible_contrast(image):
    lab=cv2.cvtColor(image,cv2.COLOR_BGR2LAB)
    lab[:,:,0]=cv2.createCLAHE(2.6,(6,6)).apply(lab[:,:,0])
    return cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)


def calibrated(candidate):
    unit=candidate.get('unit')
    marks=candidate.get('anchor_values') or []
    if (candidate.get('value') is None or unit not in UNIT_QUANTITY or len(set(marks))<3 or
            candidate.get('scale_selection_uncertain') or candidate.get('read_path') not in PHYSICAL_READS):
        return False
    if candidate['read_path']!='numbered_tick_grid':
        return True
    printed=[float(x[0]) for x in candidate.get('printed_matches',[]) if x[2]]
    return len(set(printed))>=3 and set(marks)==set(printed)


def agree(first,second,frame_shape):
    """Require matched numeric ticks, unit and ray before adopting a crop reading."""
    if not calibrated(first) or not calibrated(second) or first['unit']!=second['unit']:
        return None
    same=set(first['anchor_values']).intersection(second['anchor_values'])
    if len(same)<3 or min(same)==max(same):
        return None
    span=float(max(same)-min(same))
    if abs(first['value']-second['value'])>.018*span:
        return None
    w,h=frame_shape[1],frame_shape[0]
    base=np.asarray(first.get('pivot_xy_normalized'),dtype=float)*[w,h]
    tip=np.asarray(first.get('tip_xy_normalized'),dtype=float)*[w,h]
    other=np.asarray(second.get('tip_xy_normalized'),dtype=float)*[w,h]
    if (not np.isfinite([base,tip,other]).all() or
            np.linalg.norm(tip-other)>.10*np.linalg.norm(tip-base)):
        return None
    value=(first['value']+second['value'])/2
    limits=sorted(same)
    if not limits[0]<=value<=limits[-1]:
        # Apply the printed endpoint only if both independently read exactly
        # the same full set of four or more labels and their measured rays
        # are close to that endpoint.
        if len(same)<4 or set(first['anchor_values'])!=set(second['anchor_values']):
            return None
        nearest=float(np.clip(value,limits[0],limits[-1]))
        if max(abs(q['value']-nearest) for q in (first,second))>.020*span:
            return None
        value=nearest
    return dict(first,value=float(value),source_read_path=first['read_path'],
                read_path='contrast_crop_confirmed_scale',
                recovery_evidence=dict(shared_labels=limits,view_paths=[first['read_path'],second['read_path']],
                                       view_readings=[first['value'],second['value']]))


def _same_face(box,focus,shape):
    h,w=shape[:2]
    expected=np.asarray(focus)*[w,h,w,h]
    overlap=np.maximum(0,np.minimum(box[2:],expected[2:])-np.maximum(box[:2],expected[:2])).prod()
    union=np.prod(box[2:]-box[:2])+np.prod(expected[2:]-expected[:2])-overlap
    return union>0 and overlap/union>=.52


def _crop_recheck(image,classification,multiple_faces,reader):
    from .dashboard_panel import place
    from .electrical_scene import proposals

    review=reader.electrical_reviewer
    if review is None:
        return None
    boxes=proposals(image,review.face,reader.device,False)
    boxes=[box for score,box in boxes if score>=.36]
    size=np.array(image.shape[1::-1])
    if multiple_faces:
        focus=classification.get('bbox')
        if (classification.get('source')!='electrical_scale_window.pt'
                or classification.get('score',0)<.84 or focus is None):
            return None
        boxes=[box for box in boxes if _same_face(box,focus,image.shape)]
    if len(boxes)!=1 or np.prod(boxes[0][2:]-boxes[0][:2])>=.82*np.prod(size):
        return None
    region=boxes[0]
    l,t,r,b=region
    crop=image[t:b,l:r]
    factor=min(1.8,740/max(crop.shape[:2]))
    photo=cv2.resize(crop,None,fx=factor,fy=factor,interpolation=cv2.INTER_CUBIC if factor>1 else cv2.INTER_AREA)
    first=reader.pointer_candidate(photo)
    if not calibrated(first):
        return None
    if not quantity_matches(UNIT_QUANTITY.get(first['unit']),reader.target_quantity):
        return None
    second=reader.pointer_candidate(visible_contrast(photo))
    if not calibrated(second):
        return None
    a,b=(place(q,region,image.shape) for q in (first,second))
    return agree(a,b,image.shape)


def recover(image,prior,reader):
    if not needs_recheck(prior):
        return prior
    classification=prior.get('classification') or {}
    if classification.get('family')!='pointer':
        return prior
    loc=prior.get('localization') or {}
    multi=(prior.get('reason')=='multiple_dials' or prior.get('electrical_recheck')=='multiple_faces'
           or len(loc.get('face_boxes') or [])>1)
    known=prior.get('observed_unit') or prior.get('unit')
    if not multi and known in (PRESSURE|{None}) and classification.get('score',0)>=.80:
        atlas=getattr(getattr(reader.pointer,'scale_reader',None),'round_print',None)
        hit=atlas.read(visible_contrast(image)) if atlas is not None else None
        if (hit is not None and hit['unit'] in PRESSURE and known in (None,hit['unit'])
                and hit['numeral_correlation']>=.72 and hit['unit_correlation']>=.56
                and hit['support']>=18 and hit['line_signal']>=23
                and quantity_matches(UNIT_QUANTITY.get(hit['unit']),reader.target_quantity)):
            return dict(kind='pointer',status='candidate',value=hit['value'],unit=hit['unit'],
                        observed_scale_interval=[min(hit['ticks']),max(hit['ticks'])],anchor_values=hit['ticks'],
                        pivot_xy_normalized=hit['pivot'],tip_xy_normalized=hit['tip'],
                        read_path='contrast_verified_round_scale',contrast_print_evidence={
                            'numerals':hit['numeral_correlation'],'unit':hit['unit_correlation'],
                            'points':hit['support'],'shaft_signal':hit['line_signal']},
                        experimental=True,estimate_only=True,acceptance_passed=False,alarm=None,confidence=None)
    found=_crop_recheck(image,classification,multi,reader)
    return prior if found is None or known not in (None,found['unit']) else found
