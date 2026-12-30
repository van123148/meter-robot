"""Resolve a detector conflict using physically co-located dial evidence.

A user-selected target, station, visible multiplier or ambiguous range keeps
its original ownership. A second unresolved object is not silently discarded.
"""
import numpy as np
from .dial_target import assigned_box


def eligible(p):
    if p.get('kind')!='pointer' or p.get('value') is not None or p.get('status')!='unreadable':
        return False
    if p.get('selected_channel') is not None or p.get('multiplier') not in (None,1):return False
    if any(p.get(k)for k in ('unit_conflict','requested_quantity','requested_quantities','ambiguous_target',
        'configured_range','station_id','active_terminal','terminal_range','active_range','alarm',
        'ambiguous_scale','scale_selection_uncertain','display_state','acceptance_passed','calibration_required',
        'confidence_calibrated','value_bounds','unresolved_dials','instruments')):return False
    if p.get('target_face') and (not isinstance(p['target_face'],dict) or assigned_box(p) is not None):return False
    if not p.get('channels'):
        target=p.get('target_face')or{}
        if target:
            if not target.get("detector_class")or target.get('neighboring_scale_labels',0)>1:return False
            return p.get('reason')in ('unverified_shaft_or_scale','need at least three visible scale labels',
                                      'Need one isolated dial','Uncertain dial keypoints')
        return p.get('reason')=='Need one isolated dial'
    cls=p.get('classification')or{}
    if (p.get('reason')!='multiple_dials' or len(p['channels'])!=2 or not p.get('observed_unit') or
        cls.get('family')!='pointer' or cls.get('score',0)<.65 or not cls.get('bbox')):return False
    return all(ch.get('status')=='unreadable' and ch.get('role')=='instrument' and
        ch.get('reason')=='unverified_shaft_or_scale' and ch.get('value') is None and ch.get('bbox') and
        ch.get('selected_channel')is None and not any(ch.get(k)for k in ('active_range','configured_range',
        'station_id','unit_conflict','alarm','ambiguous_scale','terminal_range','observed_unit',
        'scale_selection_uncertain','requested_quantity','requested_quantities')) and
        not (ch.get('target_face')or{}).get('source') for ch in p["channels"])


def supported(q,b,repeat=False):
    from .instrument_scene import marker,reg,valid_box
    if (q.get('status')!='candidate' or q.get('value') is None or q.get('kind')!='pointer'
        or not q.get('unit') or not valid_box(q.get('unit_bbox'))
        or not reg.within(q['unit_bbox'],b) or q.get('unit_conflict')
        or q.get('active_range') or q.get('terminal_range') or q.get('multiplier')not in (None,1)
        or q.get('alarm') or q.get('ambiguous_scale') or q.get('configured_range')):return False
    detail=q.get('graduation_evidence')or{}
    marks=detail.get('anchors')or[]
    return (len(marks)>=4 and detail.get('agreement',0)>=2 and
        sum(m.get('ocr_votes',0)>=2 for m in marks)>=(2 if repeat and len(marks)>=5 else 3) and
        detail.get('shaft_support',0)>=.90 and detail.get("shaft_contrast",0)>22 and
        (detail.get('shaft_ink')or{}).get('connected',0)>=.83 and
        marker(b,q.get('tip_xy_normalized'),.06) and
        marker(b,q.get('pivot_xy_normalized'),.24) and
        all(marker(b,m.get('tick'),.10)for m in marks))


def agree(p,q,box):
    if p.get('unit')!=q.get('unit') or not supported(q,box,repeat=True):return False
    readings=np.asarray([m['value'] for m in p['graduation_evidence']['anchors']])
    span=np.ptp(readings)
    if span<=0 or abs(q['value']-p['value'])>.018*span:return False
    size=np.subtract(box[2:],box[:2])
    return all(np.linalg.norm(np.subtract(p[k],q[k])/size)<.085 for k in
         ('tip_xy_normalized','pivot_xy_normalized'))


def review(reader,image,p):
    from . import instrument_scene as scene
    stop=reader._over_budget
    if not eligible(p) or stop():return p
    channels=p.get('channels')or[]
    for ch in channels:
        if not scene.valid_box(ch['bbox']):return p
    proposals=scene.face_boxes(reader,image,p,True)
    if stop() or not proposals:return p
    hits=[];rejected=[]
    for confidence,box in proposals:
        if stop():return p
        if confidence<.42:continue
        item=scene.localized(reader,image,box)
        if not item:
            rejected.append(box)
            continue
        if hits or confidence<.59 or not supported(item,box):return p
        hits.append((item,box))
    if len(hits)!=1 or stop():return p
    q,b=hits[0]
    if any(p.get(k) and p[k]!=q['unit'] for k in ("unit","observed_unit")):return p
    details=dict(rejected_boxes=rejected,accepted_box=b)
    if channels:
        # A data-bearing channel may not be overridden by a second detector.
        known=[ch for ch in channels if scene.same(b,ch['bbox']) and
               ch.get('unit')==q['unit']==p['observed_unit']]
        if len(known)!=1 or not scene.same(b,p['classification']['bbox']):return p
        other=next(ch for ch in channels if ch is not known[0])
        rival=other["bbox"]
        if scene.same(b,rival) or other.get("unit")==q["unit"]:return p
        # Only discount a clipped fragment that has no unit box, shaft or scale.
        if (not any(z<=.002 or z>=.998 for z in rival)
            or any(other.get(k)for k in ('pivot_xy_normalized','anchor_xy_normalized','tip_xy_normalized',
                                          'unit_bbox','graduation_evidence','needle_body_evidence','anchor_values'))):return p
        if scene.localized(reader,image,rival) or stop():return p
        candidate=scene.localized(reader,image,known[0]['bbox'])
        if not candidate or not agree(q,candidate,known[0]['bbox'])or stop():return p
        details.update(second_value=candidate['value'],unverified_border_fragment=rival)
    elif p.get('target_face'):
        # Require agreement with the original detector on the replacement
        # and check the rejected object, even if suppressed by NMS.
        cls=p.get('classification')or{}
        if cls.get("score",0)<.7 or not scene.same(b,cls.get('bbox')):return p
        other=p['target_face'].get("bbox")
        if not scene.valid_box(other) or scene.same(b,other):return p
        if not any(scene.same(other,r) for r in rejected) and (scene.localized(reader,image,other)or stop()):return p
        details['unconfirmed_detector_box']=other
    return dict(q,previous_reason=p['reason'],focus_reason='unique_verified_graduations',
        target_evidence=details)
