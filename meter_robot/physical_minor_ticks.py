"""Recover a locally corroborated minor division from current image pixels."""
import cv2
import numpy as np
from scipy.signal import find_peaks


def _observe_band(gray, native, position):
    h,w=gray.shape
    if not np.all((native>=1)&(native<[w-1,h-1])):return None
    strip=cv2.remap(gray,native[:,:,0].astype('float32'),native[:,:,1].astype('float32'),cv2.INTER_LINEAR)
    ink=cv2.GaussianBlur(strip,(1,0),0,sigmaY=10)-cv2.GaussianBlur(strip,(1,0),0,sigmaY=1)
    profile=np.median(ink,axis=1)
    threshold=max(5.,float(np.percentile(profile,92))*.24)
    peaks,_=find_peaks(profile,height=threshold,prominence=threshold,distance=4)
    if len(peaks)<4:return None
    phase=position[peaks]
    left,right=int(np.argmin(abs(phase))),int(np.argmin(abs(phase-1)))
    selected=peaks[left:right+1];phase=position[selected];count=len(selected)-1
    if not 3<=count<=20:return None
    pitch=float(np.median(np.diff(phase)))
    if (abs(phase[0])>.28*pitch or abs(phase[-1]-1)>.28*pitch or
            np.max(abs(np.diff(phase)-pitch))>.28*pitch or np.std(np.diff(phase))>.12*pitch):return None
    inner=np.median(ink[selected,:4],axis=1);outer=np.median(ink[selected,5:],axis=1)
    if min(float(inner.min()),float(outer.min()))<4:return None
    xy=native[selected,4];separation=float(np.min(np.linalg.norm(np.diff(xy,axis=0),axis=1)))
    if separation<3:return None
    mid=np.rint((selected[:-1]+selected[1:])/2).astype(int)
    if np.any(profile[mid]>.55*np.minimum(profile[selected[:-1]],profile[selected[1:]])):return None
    return dict(count=count,phase=phase,xy_normalized=(xy/[w,h]).tolist(),
                signal=float(min(inner.min(),outer.min())),minimum_tick_separation_px=separation)


def refine_native_ticks(image, evidence):
    """Keep unknown minor values unknown unless complete local runs corroborate them.

    At least two neighboring numbered intervals must independently expose a
    continuous radial-stroke sequence with the same numerical division. This is
    not a uniform division of the whole dial, and missing/irregular runs fall back
    to the original calibrated marks.
    """
    if (not evidence or not evidence.get('center_reliable') or not evidence.get('physical_marks')
            or evidence.get('minor_tick_evidence')
            or evidence.get('source') != 'registered_physical_tick_calibration'):
        return evidence
    from .local_scale_interpolation import _project
    h, w = image.shape[:2]
    if evidence.get('frame_shape') != [h, w]:
        return evidence
    marks = evidence.get('marks') or []
    if not 3 <= len(marks) <= 16:
        return evidence
    matrix = np.asarray(evidence.get('image_to_scale', np.diag([w, h, 1.])))
    inverse = np.linalg.inv(matrix)
    xy = _project([m['xy_normalized'] for m in marks], matrix)
    center = _project([evidence['center_xy_normalized']], matrix)[0]
    delta = xy-center
    radius = np.linalg.norm(delta, axis=1)
    theta = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    gaps = np.diff(theta)
    if not (np.all(gaps > 0) or np.all(gaps < 0)):
        return evidence
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('float32')
    samples = 480
    position = np.linspace(-.12, 1.12, samples)
    observations = {}
    for i, gap in enumerate(gaps):
        if not .12 < abs(gap) < 1.5:
            continue
        angle = theta[i] + position*gap
        radii = radius[i] + position*(radius[i+1]-radius[i])
        radial = np.column_stack((np.cos(angle), np.sin(angle)))
        options=[]
        # Major strokes are longer than minor ones. A mark in the middle of a
        # major stroke is often inside the empty inner end of the minor strokes.
        # Search the nearby radial bands, still at the same observed angles.
        for shift in (-.04,0.,.04,.08,.12):
            band=center+radial[:,None,:]*(radii[:,None,None]+
                (shift+np.linspace(-.025,.025,9))[None,:,None]*np.mean(radius[i:i+2]))
            native=_project(band.reshape(-1,2),inverse).reshape(samples,9,2)*[w,h]
            observation=_observe_band(gray,native,position)
            if observation is not None:options.append(dict(observation,radial_shift=shift))
        if not options:continue
        count=max(o['count'] for o in options)
        options=[o for o in options if o['count']==count]
        if any(np.max(abs(a['phase']-b['phase']))>.28/count for a in options for b in options):continue
        best=max(options,key=lambda o:o['signal'])
        a, b = marks[i]['value'], marks[i+1]['value']
        if a == b:
            continue
        observations[i] = dict(best,step=(b-a)/count,agreeing_radial_bands=len(options))
    supported = {}
    for i, obs in observations.items():
        if any(j in observations and np.isclose(abs(obs['step']), abs(observations[j]['step']), rtol=1e-5, atol=1e-12)
               for j in (i-1, i+1)):
            supported[i] = obs
    if not supported:
        return evidence
    expanded = []
    for i in range(len(marks)-1):
        obs = supported.get(i)
        if obs is None:
            expanded.append(dict(marks[i]))
        else:
            for j, point in enumerate(obs['xy_normalized'][:-1]):
                expanded.append(dict(value=float(marks[i]['value']+j*obs['step']), xy_normalized=point,
                                     ring_id=marks[i]['ring_id'], evidence='native_radial_stroke',
                                     native_minor_tick=bool(j>0)))
    expanded.append(dict(marks[-1]))
    result = dict(evidence, marks=expanded)
    result['minor_tick_evidence'] = [dict(major_indices=[i, i+1], divisions=o['count'],
        printed_division=float(o['step']), minimum_line_signal=o['signal'],
        radial_shift=o['radial_shift'],agreeing_radial_bands=o['agreeing_radial_bands'],radial_profiles_verified=2,
        minimum_tick_separation_px=o['minimum_tick_separation_px'],
        corroboration='same_division_in_adjacent_independently_observed_interval') for i, o in supported.items()]
    return result
