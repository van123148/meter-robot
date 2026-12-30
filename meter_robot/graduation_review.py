"""Verify individually numbered graduations in the current photograph."""
from functools import cached_property
import json
from pathlib import Path

import cv2
import numpy as np

from .local_scale_interpolation import _project, scale_evidence
from .measurement_units import UNIT_QUANTITY
from .sector_trace import scales_agree
from .visible_tick_pair import _crossing, _shaft, measure


def eligible(prior):
    faces = (prior.get('localization') or {}).get('face_boxes') or []
    return (prior.get('kind') == 'pointer' and not prior.get('channels') and not prior.get('display_state')
            and not prior.get('scale_selection_uncertain') and not prior.get('active_terminal')
            and prior.get('reason') not in ('multiple_dials','requested_quantity_not_visible','multiple_matching_measurements')
            and prior.get('electrical_recheck') != 'multiple_faces' and len(faces) <= 1
            and prior.get('status') not in ('stale', 'error'))


def _on_frame(image, bounds):
    h, w = image.shape[:2]
    if bounds is None:
        return np.array([0, 0, w, h])
    box = np.asarray(bounds, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all():
        return None
    box = np.rint(np.clip(box,0,1)*[w,h,w,h]).astype(int)
    return box if np.min(box[2:]-box[:2]) >= 48 else None


def _registered_strokes(image, ref, transform):
    ticks = ref['ticks']
    strokes = np.float32([t['stroke'] for t in ticks])
    stamped = cv2.perspectiveTransform(strokes.reshape(1,-1,2),transform).reshape(-1,2,2)
    center = stamped.mean(1)
    axis = stamped[:,1]-stamped[:,0]
    axis_len = np.linalg.norm(axis,axis=1)
    if not np.isfinite(center).all() or np.min(axis_len) < .15:
        return None
    direction = axis / axis_len[:,None]
    normal = np.column_stack((-direction[:,1],direction[:,0]))
    delta = np.gradient(center,axis=0)
    normal *= np.where((normal*delta).sum(1)>=0,1,-1)[:,None]
    ordinals = np.asarray([t['index'] for t in ticks])
    pitch = np.linalg.norm(delta,axis=1) / np.gradient(ordinals)
    valid = (pitch >= 2.6) & (np.sum(normal*delta,axis=1) > .48*np.linalg.norm(delta,axis=1))
    h, w = image.shape[:2]
    offsets = np.linspace(-.73,.73,47)
    along = np.linspace(-.54,.54,9)
    coords = (center[:,None,None] + along[None,:,None,None]*axis[:,None,None]
              + (pitch[:,None]*offsets)[:,None,:,None]*normal[:,None,None])
    valid &= np.all((coords>=1)&(coords<np.array([w,h])-2),axis=(1,2,3))
    coords=coords.astype('f').reshape(len(ticks)*len(along),len(offsets),2)
    patches=cv2.remap(image,coords[...,0],coords[...,1],cv2.INTER_LINEAR)
    gray=cv2.cvtColor(patches,cv2.COLOR_BGR2GRAY).reshape(len(ticks),len(along),len(offsets)).astype('f')
    # Two bright flanks distinguish a dark stroke from the edge of a painted
    # zone. Top and bottom must both support the center of the graduation.
    margin=9
    ink=np.minimum(gray[:,:,:-2*margin],gray[:,:,2*margin:])-gray[:,:,margin:-margin]
    strength=np.minimum(np.median(ink[:,:4],axis=1),np.median(ink[:,5:],axis=1))
    position=np.argmax(strength,axis=1)
    peak=strength[np.arange(len(ticks)),position]
    near=abs(np.arange(strength.shape[1])[None]-position[:,None])<=3
    weights=np.where(near,np.maximum(0,strength-.43*peak[:,None]),0.)
    displacement=(weights*offsets[margin:-margin]).sum(1)/np.maximum(1.,weights.sum(1))
    valid &= (peak>=4.0) & (abs(displacement)<.38)
    for i in np.flatnonzero(valid):
        other=abs(np.arange(strength.shape[1])-position[i])>7
        if np.max(strength[i,other],initial=0)>.85*peak[i]:
            valid[i]=False
    actual=center+normal*(pitch*displacement)[:,None]
    if valid.sum()<5 or np.median(peak[valid])<7:
        return None
    return actual,valid,peak,pitch


def registered_pair(image, ref, transform, axis, signal, observation=None):
    if observation is None:
        observation = _registered_strokes(image, ref, transform)
    if observation is None:
        return None
    points, visible, strength, pitch = observation
    known = np.flatnonzero(visible)
    cross = _crossing(points[known], axis)
    if cross is None:
        return None
    i = min(len(known)-2, int(cross))
    fraction = cross-i
    left,right = known[i:i+2]
    ticks = ref['ticks']
    difference = ticks[right]['index'] - ticks[left]['index']
    if difference>2 or (difference==2 and not .28 <= fraction <= .72):
        return None
    if min(strength[left],strength[right])<5 or np.linalg.norm(points[right]-points[left])/difference<2.7:
        return None
    bounds = np.array([ticks[left]['value'],ticks[right]['value']])
    a, b = ticks[left]['index'], ticks[right]['index']
    context=[k for k in known if a-4 <= ticks[k]['index'] <= b+4]
    if len(context)<4:
        return None
    marked_values = ref['numbered_values']
    level = np.searchsorted(marked_values,np.mean(bounds))
    lower=max(0,min(len(marked_values)-2,level-1))
    size=np.array(image.shape[1::-1])
    return dict(printed_value=float(bounds[0]+fraction*(bounds[1]-bounds[0])),printed_bounds=bounds.tolist(),
                tick_xy_normalized=(points[[left,right]]/size).tolist(),fraction=float(fraction),
                physical_step=ref['step'],unobserved_intervening_ticks=difference-1,
                major_values=marked_values[lower:lower+2],shaft_xy_normalized=(axis/size).tolist(),
                shaft_contrast=float(signal),minimum_tick_contrast=float(min(strength[left],strength[right])),
                matched_strokes=int(visible.sum()),nearby_verified=len(context),
                source='registered_print_and_current_strokes')


def _grid_evidence(image, prior):
    center,up = (prior.get(k) for k in ('angular_center_xy_normalized','angular_up_xy_normalized'))
    if center is None or up is None:
        return None
    marks = [(float(theta),float(value)) for value,theta,exact,raw in prior.get('printed_matches',[])
             if exact and np.isclose(float(value),float(raw))]
    if len(marks)<3:
        return None
    marks.sort()
    angles,values=np.asarray(marks).T
    if np.min(np.diff(values))<=0 or np.min(np.diff(angles))<.08:
        return None
    size=np.array(image.shape[1::-1]); radius=np.linalg.norm((np.array(center)-up)*size)
    if radius<32:
        return None
    coords=np.array(center)+radius*np.column_stack((np.sin(angles),-np.cos(angles)))/size
    return scale_evidence(np.column_stack((values,coords)),image.shape,prior.get('unit'),
                          'current_printed_grid',center=center,center_reliable=True)


def _corroborate_count(image,evidence,pair):
    """Use an independent shaft search to adjudicate competing adjacent cells."""
    from .sector_ray import sweep_round
    from .sector_stroke import find_stroke
    marks=[m for m in evidence['marks'] if not m.get('native_minor_tick')]
    marks=np.array([[m['value'],*m['xy_normalized']] for m in marks])
    if len(marks)<3:return False
    marks=marks[np.argsort(marks[:,0])]
    center=evidence.get('center_xy_normalized')
    if center is not None and evidence.get('center_reliable'):
        independent=sweep_round(image,marks,center)
    else:
        independent=find_stroke(image,marks)
    if independent is None:return False
    pair['independent_printed_value']=independent['value']
    lo,hi=pair['printed_bounds']
    return (lo <= independent['value'] <= hi and
            abs(independent['value']-pair['printed_value'])<=.35*pair['physical_step'])


class GraduationReview:
    def __init__(self, path):
        data=json.loads(Path(path).read_bytes())
        self.refs={(r['bank'],r['index']):r for r in data['records']}
        self.root=Path(path).parent

    def from_existing_registration(self,image,prior,fitted):
        """Reuse an already verified training print in its actual projective plane."""
        evidence=prior.get('scale_evidence') or {}
        if (fitted is None or evidence.get('source')!='registered_detailed_physical_graduations'
                or evidence.get('unit')!=prior.get('unit') or evidence.get('frame_shape')!=list(image.shape[:2])
                or not np.isclose(evidence.get('multiplier',1.),1.)):
            return None
        marks=[m for m in evidence.get('marks',[]) if not m.get('native_minor_tick')]
        if len(marks)<3 or not evidence.get('image_to_scale'):return None
        matrix=np.array(evidence['image_to_scale'])
        try:
            raw=_project([m['xy_normalized'] for m in marks],matrix)
            back=np.diag([*image.shape[1::-1],1.])@np.linalg.inv(matrix)
        except (ValueError,np.linalg.LinAlgError):
            return None
        observed={m['value']:p for m,p in zip(marks,raw)}
        refs=[]
        for ref in self.refs.values():
            spec=ref.get('registered_plane')
            if not spec or ref['unit']!=evidence['unit']:continue
            errors=[np.linalg.norm(observed[v]-[x,y]) for v,x,y in spec['major_marks'] if v in observed]
            # These are coordinates of the fixed reference in a 400-pixel
            # plane: a close type or a different crop cannot identify a print.
            if len(errors)>=3 and max(errors)<.25:refs.append(ref)
        if len(refs)!=1:return None
        ref=refs[0]
        result=registered_pair(image,ref,back@ref['registered_plane']['image_to_plane'],*fitted)
        if result:
            result.update(unit=ref['unit'],reference=ref['source_sha256'][:16],agreeing_views=1,
                          shaft_source='upstream',registration_method='upstream_verified_print',multiplier=1.)
        return result

    @cached_property
    def round_print(self):
        from .round_print import PrintedRoundScale
        path=self.root/'round_print.npz'
        return PrintedRoundScale(path) if path.is_file() else None

    @cached_property
    def sector(self):
        from .sector_trace import TracedSector
        path=self.root/'sector_trace_atlas.npz'
        return TracedSector(path) if path.is_file() else None

    def matches(self, image, prior, bank, reader, region):
        l,t,r,b=region
        photo=image[t:b,l:r]
        width=360 if bank=='round' else 384
        if bank=='round':
            from .round_print import PrintedRoundScale
            engine=getattr(reader,'round_print',None)
            if not isinstance(engine,PrintedRoundScale):engine=self.round_print
            if engine is None:return
            source=[(m['quality'],m['index'],m['transform'],m['unit'],m['anchors'],m['center'],True,None,None)
                    for m in engine.calibrations(photo) if m['support']>=14 and
                    m['numeral_correlation']>=.62 and m['unit_correlation']>=.48]
        else:
            from .sector_trace import TracedSector
            engine=getattr(reader,'traced_sector',None)
            if not isinstance(engine,TracedSector):engine=self.sector
            if engine is None:return
            source=[(q,idx,mat,'mA',marks,None,unit,counter,label)
                    for q,marks,counter,unit,n,ink,idx,label,mat
                    in engine.candidates(photo,with_transform=True) if n>=13 and ink>=.62]
        if not source:
            return
        ranked=sorted(source,key=lambda m:-m[0]); target=prior.get('unit') or prior.get('observed_unit')
        best=ranked[0]
        if not any(m[6] and m[0]>=.4*best[0] and scales_agree(best[4],m[4]) for m in ranked):
            return
        for weight,idx,mat,unit,marks,*_ in ranked:
            if weight<.60*best[0]:break
            if unit!=best[3] or (target is not None and target!=unit):return
            # Same housing can carry different scales. Match shared locations
            # on the prints, including the end values where both are visible.
            if not scales_agree(best[4],marks):return
        to_frame=np.array([[(r-l)/width,0,l],[0,(b-t)/width,t],[0,0,1.]])
        count=0
        for weight,idx,mat,unit,marks,center,unit_seen,counter,label in ranked:
            if weight<.60*best[0]:break
            ref=self.refs.get((bank,idx))
            if ref is None or ref['unit']!=unit:continue
            yield (ref,to_frame@mat@np.diag([width,width,1.]),marks,center,counter,label)
            count+=1
            if count==3:break

    @staticmethod
    def independent_axis(photo, first, region):
        from .sector_ray import sweep_round, sweep_sector
        from .sector_stroke import find_stroke
        ref,_,marks,center,counter,label=first
        if center is not None:
            found=sweep_round(photo,marks,center)
            if not found:return None
            axis=[center, found['tip']]
        else:
            edge=find_stroke(photo,marks,(counter,label))
            if edge is None:return None
            found=sweep_sector(photo,marks,counter,label)
            if found is None or abs(edge['value']-found['value'])>.75*ref['step']:return None
            axis=[edge['base'],edge['tip']]
        l,t,r,b=region
        native=np.asarray(axis)*[r-l,b-t]+[l,t]
        return native,found['value']

    def from_print(self, image, prior, reader, bank, region, fitted):
        matches=list(self.matches(image,prior,bank,reader,region))
        if not matches:return None
        l,t,r,b=region
        independent=self.independent_axis(image[t:b,l:r],matches[0],region)
        axes=[]
        if independent is not None:
            separate=_shaft(image,*independent[0])
            if separate is not None:axes.append(('independent',separate))
        if fitted is not None:axes.append(('upstream',fitted))
        if not axes:return None
        observations=[_registered_strokes(image,ref,matrix) for ref,matrix,*_ in matches]
        for name,(axis,signal) in axes:
            readings=[]
            for (ref,matrix,*_),observation in zip(matches,observations):
                if observation is None:continue
                result=registered_pair(image,ref,matrix,axis,signal,observation)
                if result is None:continue
                result.update(unit=ref['unit'],reference=ref['source_sha256'][:16])
                readings.append(result)
            if not readings:continue
            best=readings[0]
            if any(abs(q['printed_value']-best['printed_value'])>.48*best['physical_step'] for q in readings):
                continue
            if name=='independent' and abs(best['printed_value']-independent[1])>.85*best['physical_step']:
                continue
            best.update(agreeing_views=len(readings),shaft_source=name, multiplier=1.)
            return best
        return None

    def read(self, image, prior, reader=None):
        if not eligible(prior):return None
        base,tip=(prior.get(k) for k in ('pivot_xy_normalized','tip_xy_normalized'))
        source_axis=np.asarray([base,tip],dtype=float) if base is not None and tip is not None else None
        if source_axis is not None and (source_axis.shape!=(2,2) or not np.isfinite(source_axis).all()):
            source_axis=None
        unit=prior.get('unit') or prior.get('observed_unit')
        group=UNIT_QUANTITY.get(unit)
        bank='round' if group=='pressure' or prior.get('instrument_type')=='pressure_gauge' else 'sector' if unit=='mA' or (unit is None and prior.get('instrument_type')=='ammeter') else None
        factor=(prior.get('scale_evidence') or {}).get('multiplier',prior.get('multiplier',1.))
        if not isinstance(factor,(int,float)) or not np.isfinite(factor) or factor<=0:return None
        if bank and np.isclose(factor,1.):
            fitted=_shaft(image,*(source_axis*np.array(image.shape[1::-1]))) if source_axis is not None else None
            mapped=self.from_existing_registration(image,prior,fitted) if bank=='sector' else None
            chosen=(prior.get('target_face') or {}).get('bbox')
            region=_on_frame(image,chosen or prior.get('bbox'))
            if region is None:return None
            regions=[region]
            full=_on_frame(image,None)
            if not chosen and prior.get('reason') not in ('Need one isolated dial','multiple_dials') and not np.array_equal(region,full):
                regions.append(full)
            for area in regions:
                result=self.from_print(image,prior,reader,bank,area,fitted)
                if result:
                    xy=np.asarray(result['tick_xy_normalized'])*np.array(image.shape[1::-1])
                    if not np.all((xy>=region[:2])&(xy<=region[2:])):continue
                    if mapped:
                        if abs(result['printed_value']-mapped['printed_value'])>.48*result['physical_step']:
                            return None
                        if mapped['reference']!=result['reference']:
                            result['agreeing_views']=max(result['agreeing_views'],2)
                    return result
            if mapped:
                xy=np.asarray(mapped['tick_xy_normalized'])*np.array(image.shape[1::-1])
                if np.all((xy>=region[:2])&(xy<=region[2:])):return mapped
        if source_axis is None:return None
        evidence=prior.get('scale_evidence') or _grid_evidence(image,prior)
        if not unit or not evidence or evidence.get('unit')!=unit:return None
        found=measure(image,evidence,source_axis)
        if found is not None:
            found.update(unit=unit,source='counted_current_tick_runs',shaft_source='upstream',multiplier=factor)
            old=prior.get('value')
            if old is not None and not found['unobserved_intervening_ticks']:
                lo,hi=np.array(found['printed_bounds'])*factor
                if not lo<=old<=hi:
                    found['independent_shaft_agreement']=_corroborate_count(image,evidence,found)
        return found

    def review(self, image, prior, reader=None):
        pair=self.read(image,prior,reader)
        if pair is None:return prior
        return apply_pair(prior,pair)


def apply_pair(prior,pair):
    """Publish the actual two marks and only revise a scalar with independent support."""
    factor=pair['multiplier']
    bounds=np.array(pair['printed_bounds'])*factor
    step=float(pair['physical_step']*factor)
    measured=float(pair['printed_value']*factor)
    old=prior.get('value')
    fraction=pair['fraction']
    if pair['unobserved_intervening_ticks']:
        status='intervening_tick_not_visible'
    elif min(fraction,1.-fraction)<.1:
        status='shaft_at_graduation'
    else:
        status='adjacent_visible_ticks'
    evidence=dict(pair,engineering_bounds=bounds.tolist(),engineering_value=measured,
                  relation=status)
    result=dict(prior,visible_tick_pair=evidence)
    distance=abs(measured-old)/step if old is not None else np.inf
    independent=pair.get('shaft_source')=='independent'
    known_print=pair['source']=='registered_print_and_current_strokes'
    if known_print:
        supported=pair.get('agreeing_views',0)>=2
        # A faraway result or an unreadable input requires a fresh shaft search,
        # full print/units verification, and a second matching calibration.
        if distance>1.5:supported=independent and pair.get('agreeing_views',0)>=2
    else:
        # Counting the same physical division in adjacent numbered intervals
        # can confirm the pair. A printed multiplier applies to both bounds.
        supported=(pair.get('agreeing_major_intervals',0)>=2 and distance<=.75
                   and pair.get('independent_shaft_agreement',False))
    if old is not None and bounds[0]-1e-9*step<=old<=bounds[1]+1e-9*step:
        evidence['decision']='existing_value_within_observed_ticks'
        return result
    if not supported or status=='intervening_tick_not_visible':
        evidence['decision']='pair_only'
        return result
    evidence['decision']='updated_by_local_interpolation'
    evidence['prior_value']=old
    result.update(value=measured,printed_value=pair['printed_value'],multiplier=factor,status='candidate',
                  unit=pair['unit'],read_path='visible_tick_pair',source_read_path=prior.get('read_path'),
                  scale_basis='adjacent_printed_ticks',anchor_values=bounds.tolist(),
                  local_anchor_values=bounds.tolist(),local_anchor_xy_normalized=pair['tick_xy_normalized'],
                  pivot_xy_normalized=pair['shaft_xy_normalized'][0],tip_xy_normalized=pair['shaft_xy_normalized'][1],
                  pivot_kind='visible_needle_base',tip_kind='visible_shaft_endpoint',
                  estimate_only=True,confidence=None,confidence_calibrated=False,alarm=None,acceptance_passed=False)
    result.pop('reason',None)
    result.pop('text',None)
    result.pop('angular_fraction',None)
    result.pop('local_scale_proposal',None)
    result['local_scale_interpolation']=dict(value=measured,printed_value=pair['printed_value'],
        unit=pair['unit'],multiplier=factor,anchor_values=bounds.tolist(),
        anchor_xy_normalized=pair['tick_xy_normalized'],fraction=fraction,
        method='local_photographed_tick_crossing',source=pair['source'],closer_observed_ticks=True)
    result.pop('measurements',None)
    quantity=UNIT_QUANTITY.get(pair['unit'])
    if quantity:
        from .auto_reader import INSTRUMENTS
        result.update(quantity=quantity,instrument_type=INSTRUMENTS.get(quantity,'pointer_unspecified'))
    return result
