"""Use the trained needle-body head on the selected dial in the original image."""
from pathlib import Path

import numpy as np


def review_body(image, candidate, reader):
    """Return the visible stroke in full-image coordinates for geometric checking."""
    if candidate.get('kind') != 'pointer':
        return None
    h,w=image.shape[:2]
    selection=(candidate.get('target_face') or {}).get('bbox')
    localization=candidate.get('localization') or {}
    faces=localization.get('face_boxes') or []
    if selection is None and (candidate.get('reason')=='multiple_dials' or
                              candidate.get('electrical_recheck')=='multiple_faces' or
                              len(faces)>1 or candidate.get('channels')):
        return None
    # Registration owns the scale geometry, but its box is intentionally kept
    # off the legacy routing key until this final body observation.
    target=selection if selection is not None else candidate.get('registered_face_bbox')
    if target is None:
        target=candidate.get('bbox')
    if target is None:
        if len(faces)>1 or candidate.get('channels'):
            return None
        if len(faces)==1:
            target=faces[0]
    if target is None:
        target=(candidate.get('classification') or {}).get('bbox')
    if target is None:
        target=[0.,0.,1.,1.]
    bounds=np.asarray(target,dtype=float)
    if bounds.shape!=(4,) or not np.isfinite(bounds).all():
        return None
    bounds=np.rint(np.clip(bounds,0.,1.)*[w,h,w,h]).astype(int)
    if np.min(bounds[2:]-bounds[:2])<16:
        return None
    if '_needle_body_model' not in vars(reader):
        weights=Path(reader.root)/'models/needle_body.pt'
        if not weights.is_file():
            return None
        from .needle_body import NeedleBody
        reader._needle_body_model=NeedleBody(device='cuda' if reader.gpu else 'cpu',weights=weights)
    prior=[]
    base=candidate.get('pivot_xy_normalized')
    tip=candidate.get('tip_xy_normalized')
    if base is not None and tip is not None:
        line=np.asarray([base,tip],dtype=float)*[w,h]
        if (line.shape==(2,2) and np.isfinite(line).all() and
                (line>=bounds[:2]).all() and (line<bounds[2:]).all()):
            prior.append(line)
    # Use the same context margin as the annotated crops used for training.
    padding=.06*(bounds[2:]-bounds[:2])
    context=np.r_[np.maximum(0,np.floor(bounds[:2]-padding)),
                  np.minimum([w,h],np.ceil(bounds[2:]+padding))].astype(int)
    observation=reader._needle_body_model.observe(image,dial_box_xyxy=context,candidates=prior)
    segments=[]
    for segment in observation['segments']:
        midpoint=np.mean(segment['points'],axis=0)
        if (midpoint>=bounds[:2]).all() and (midpoint<bounds[2:]).all():
            segments.append(segment)
    if not segments:
        return None
    stroke=segments[0]
    points=np.asarray(stroke['points'],dtype=float)/[w,h]
    scores=observation.get('candidate_scores',[])
    alternatives=segments[1:]
    return dict(origin_xy_normalized=points[0].tolist(),tip_xy_normalized=points[1].tolist(),
                direction_reliable=bool(stroke['direction_reliable']),
                axis_reliable=bool(stroke.get('axis_reliable',stroke['direction_reliable'])),
                origin_kind=stroke['origin_kind'],
                confidence=float(stroke['score']),confidence_calibrated=False,
                coverage=float(stroke['coverage']),model='needle_body',backend=observation.get('backend'),
                prior_axis_score=float(scores[0]['score']) if scores else None,
                prior_axis_coverage=(float(scores[0]['coverage']) if scores and
                                     scores[0].get('coverage') is not None else None),
                runner_up_score=float(alternatives[0]['score']) if alternatives else None)
