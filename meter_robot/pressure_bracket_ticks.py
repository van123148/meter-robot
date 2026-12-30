"""Count photographed graduations when a needle obscures a decimal scale label."""
from itertools import product

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from .scale_numeral import label_chips


def eligible(prior):
    anchors = prior.get('anchor_values') or []
    confidence = prior.get('anchor_ocr_confidence') or []
    return bool(prior.get('kind') == 'pointer' and prior.get('status') == 'candidate'
                and prior.get('read_path') == 'local_angular_bracket'
                and prior.get('geometry_method') == 'rectified_tick_ring'
                and prior.get('unit') in (None, 'MPa', 'bar', 'psi', 'kPa', 'Pa')
                and prior.get('observed_unit') in (None, 'MPa', 'bar', 'psi', 'kPa', 'Pa')
                and prior.get('quantity') in (None, 'pressure')
                and prior.get('multiplier', 1) == 1 and not prior.get('scale_selection_uncertain')
                and not prior.get('channels') and prior.get('active_range') is None
                and prior.get('selected_channel') is None and not prior.get('active_terminal')
                and len(anchors) == len(confidence) == 2 and min(confidence) >= .8
                and anchors[0] == 0 and 0 < anchors[1] < 1 and prior.get('value') is not None
                and 0 < prior['value'] < anchors[1])


def _sample(gray, center, radii, angles):
    directions = np.stack((np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))), axis=-1)
    xy = center+radii[...,None]*directions
    return cv2.remap(gray, xy[...,0].astype('f'), xy[...,1].astype('f'), cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=240).astype(float)


def _shaft(gray, old_center, tip):
    radius = np.linalg.norm(tip-old_center)
    if not 32 <= radius <= min(gray.shape)*.56:
        return None
    half = int(.45*radius)
    corner = np.rint(old_center).astype(int)-half
    x,y = corner
    if min(corner) < 0 or np.any(corner+2*half > gray.shape[::-1]):
        return None
    patch = gray[y:y+2*half,x:x+2*half]
    # Normalize the small hub crop for subpixel circle localization.
    factor = min(3., 170/radius)
    patch = cv2.resize(patch,None,fx=factor,fy=factor,interpolation=cv2.INTER_CUBIC)
    circles = cv2.HoughCircles(patch,cv2.HOUGH_GRADIENT,1.5,12,param1=75,param2=23,
                               minRadius=max(3,round(radius*.05*factor)),
                               maxRadius=max(4,round(radius*.15*factor)))
    if circles is None:
        return None
    for circle in circles[0]:
        center = circle[:2]/factor+corner
        if np.linalg.norm(center-old_center) > .18*radius:
            continue
        hub = _sample(gray,center,(circle[2]/factor)*np.array([.08,.31,.57,.79,1.25,1.44])[:,None],
                      np.arange(0,360,15))
        rim_contrast = np.mean(hub[2:4],axis=0)-np.mean(hub[4:],axis=0)
        if np.median(rim_contrast) < 17 or np.ptp(np.median(hub[:4],axis=1)) < 15:
            continue
        vector = tip-center
        angles = np.rad2deg(np.arctan2(vector[1],vector[0])) + np.linspace(-9,9,73)
        distances = np.linalg.norm(vector)*np.linspace(.36,.96,37)[:,None]
        body = _sample(gray,center,distances,angles)
        left = _sample(gray,center,distances,angles-6)
        right = _sample(gray,center,distances,angles+6)
        contrast = np.minimum(left,right)-body
        scores = np.median(contrast,axis=0)
        idx = np.argmax(scores)
        if 2 < idx < len(angles)-3 and scores[idx] > 18 and np.mean(contrast[:,idx]>8) >= .75:
            return center, angles[idx], np.linalg.norm(vector)
    return None


def _observed_ticks(gray,center,labels):
    printed = np.array([p-center for p in labels])
    anchors = np.rad2deg(np.unwrap(np.arctan2(printed[:,1],printed[:,0])))
    if not (np.min(np.diff(anchors)) > 35 and 165 < np.ptp(anchors) < 300):
        return None
    theta = np.arange(anchors[0]-16,anchors[-1]+16,.25)
    radius = np.interp(theta,anchors,np.linalg.norm(printed,axis=1))
    distances = np.arange(.95,1.85,.015)[:,None]*radius
    strip = _sample(gray,center,distances,theta)
    # Use radial support across a fraction of the label-ring radius. This allows
    # both the apparent tick pitch and the ring radius to vary under perspective.
    local = np.minimum(np.roll(strip,13,axis=1),np.roll(strip,-13,axis=1))-strip
    radial = uniform_filter1d(local,10,axis=0)[8:-6]
    strength = radial.max(axis=0)
    peaks = find_peaks(strength,height=4,prominence=3,distance=21)[0]
    rows = radial[:,peaks].argmax(axis=0)+8
    return anchors,theta[peaks],strength[peaks],distances[rows,peaks]


def _counted_bracket(anchors, values, marks, strength, needle):
    """Accept a contiguous, smoothly spaced run with a known internal denomination."""
    needle = anchors[0] + (needle-anchors[0]) % 360
    options = []
    for divisions in range(8, min(40,len(marks))):
        # With only base and intermediate printed denominations, other fractional
        # increments cannot be established after a faded or occluded graduation.
        step = values[2]/divisions
        mantissa = step/10**np.floor(np.log10(step))
        if min(abs(mantissa-v) for v in (1.,2.,2.5,5.,10.)) > .008:
            continue
        middle = values[1]/values[2]*divisions
        if abs(middle-round(middle)) > .035:
            continue
        middle = round(middle)
        pitch = np.ptp(anchors)/divisions
        starts = np.flatnonzero(abs(marks-anchors[0]) <= .85*pitch)
        states = [(0., [i]) for i in starts]
        for index in range(1, divisions+1):
            choices = {}
            for score,indices in states:
                last = indices[-1]
                previous = marks[last]-marks[indices[-2]] if len(indices)>1 else pitch
                for j in range(last+1,len(marks)):
                    gap = marks[j]-marks[last]
                    if gap > 1.48*pitch:
                        break
                    if (gap < .62*pitch or not .70 < gap/previous < 1.42
                            or abs(marks[j]-needle) < .22*pitch):
                        continue
                    if index in (middle,divisions):
                        anchor = anchors[1 if index == middle else 2]
                        if abs(marks[j]-anchor) > .85*pitch:
                            continue
                    merit = score+1.+min(strength[j],70)/100-1.1*abs(gap-previous)/pitch
                    key = last,j
                    if key not in choices or merit > choices[key][0]:
                        choices[key] = merit, indices+[j]
            states = list(choices.values())
            if not states:
                break
        for score,indices in states:
            ticks = marks[indices]
            i = np.searchsorted(ticks,needle)-1
            if not 0 <= i < divisions:
                continue
            # Do not accept a coarser harmonic after one or two graduation lines
            # fade: actual extra ticks then repeat halfway through many intervals.
            extra = np.setdiff1d(np.arange(len(marks)), indices)
            extra = marks[extra[(strength[extra] > 7) & (abs(marks[extra]-needle) > .22*pitch)]]
            centers = (ticks[:-1]+ticks[1:])/2
            if extra.size and np.mean(np.any(abs(centers[:,None]-extra) < .18*np.diff(ticks)[:,None],axis=1)) >= .45:
                continue
            fraction = (needle-ticks[i])/(ticks[i+1]-ticks[i])
            options.append((score,(i+fraction)*values[2]/divisions,indices,i,fraction,divisions))
    if not options:
        return None
    options.sort(key=lambda q:-q[0])
    best = options[0]
    if any(s >= .90*best[0] and abs(value-best[1]) > .33*values[2]/best[-1]
           for s,value,*_ in options[1:]):
        return None
    return best


def review(image,prior,numeral):
    if not eligible(prior) or numeral is None or image is None:
        return prior
    size = np.array(image.shape[1::-1])
    box = np.rint(np.tile(size,2)*np.array(prior.get('bbox') or [0,0,1,1])).astype(int)
    x,y,x2,y2 = np.clip(box,0,np.tile(size,2))
    crop = image[y:y2,x:x2]
    if min(crop.shape[:2]) < 60:
        return prior
    gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    old_center = np.asarray(prior.get('pivot_xy_normalized'),float)
    tip = np.asarray(prior.get('tip_xy_normalized'),float)
    if old_center.shape != (2,) or tip.shape != (2,) or not np.isfinite([old_center,tip]).all():
        return prior
    corner = np.array([x,y])
    shaft = _shaft(gray,old_center*size-corner,tip*size-corner)
    if shaft is None:
        return prior
    center,needle,radius = shaft
    scale = min(2.,360/min(gray.shape))
    enlarged = cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    dims = np.array(gray.shape[::-1])
    def inside(point):
        return .51*radius < np.linalg.norm(point*dims-center) < 1.1*radius
    labels = label_chips(enlarged,inside,numeral)
    groups = {}
    for token,conf,poly in labels:
        if token!='0' and not token.startswith('0.'):
            continue
        if conf >= .88:
            groups.setdefault(float(token),[]).append(np.mean(poly,axis=0)*dims)
    upper = prior['anchor_values'][1]
    if 0 not in groups or upper not in groups:
        return prior
    solutions = []
    for high in [v for v in groups if upper < v <= 3*upper]:
        values = [0.,upper,high]
        for labels in product(groups[0],groups[upper],groups[high]):
            ring = _observed_ticks(gray,center,labels)
            if ring is None:
                continue
            anchors,marks,strength,radii = ring
            result = _counted_bracket(anchors,values,marks,strength,needle)
            if result is not None:
                score,value,indices,i,fraction,n = result
                solutions.append((score,value,i*high/n,(i+1)*high/n,fraction,marks[indices],
                                  radii[indices],i,values))
    if not solutions:
        return prior
    solutions.sort(key=lambda o:-o[0])
    _,value,low,high,fraction,marks,radii,i,printed = solutions[0]
    if any(abs(s[1]-value) > .33*(high-low) for s in solutions[1:]):
        return prior
    if not .22*(high-low) < abs(value-prior['value']) < (high-low)*1.6:
        return prior
    def point(angle,r):
        return ((corner+center+r*np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))]))/size).tolist()
    evidence = dict(denominations=printed,physical_tick_count=len(marks),tick_angles_deg=marks.tolist(),
                    adjacent_bounds=[low,high],shaft_angle_deg=float(needle),previous_value=prior['value'])
    out = dict(prior,value=float(value),printed_value=float(value),read_path='counted_decimal_pressure_ticks',
               source_read_path=prior['read_path'],pivot_xy_normalized=((corner+center)/size).tolist(),
               tip_xy_normalized=point(needle,np.mean(radii[i:i+2])),angular_fraction=float(fraction),
               anchor_values=[low,high],anchor_xy_normalized=[point(marks[j],radii[j]) for j in (i,i+1)],
               pressure_tick_evidence=evidence,observed_scale_interval=[0.,printed[-1]])
    for key in ('measurements','anchor_text','anchor_ocr_confidence','local_scale_review','text'):
        out.pop(key,None)
    return out
