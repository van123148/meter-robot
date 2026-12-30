"""Verify concentric pressure scales by checking their physical unit conversion."""
from itertools import combinations, permutations

import numpy as np

from .dial_labels import PASCALS, printed_unit


def signed_angle(theta):
    return (theta + np.pi) % (2*np.pi) - np.pi


def ring_lines(labels, needle):
    # Fit only observed numbers. The same numeral can occur in several rotated
    # views; remove duplicate votes at the same physical location.
    unique = []
    for item in sorted(labels, key=lambda item: -item.confidence):
        if item.value is None or item.confidence < .56 or not .29 < item.radius < 1.30:
            continue
        if not any(other.value == item.value and abs(other.radius-item.radius) < .08
                   and abs(signed_angle(other.angle-item.angle)) < .09 for other in unique):
            unique.append(item)
    models = {}
    for left, right in combinations(unique, 2):
        if abs(left.radius-right.radius) > .17 or left.value == right.value:
            continue
        delta = signed_angle(right.angle-left.angle)
        if not .45 <= abs(delta) <= 2.8:
            continue
        slope = (right.value-left.value)/delta
        radius = (left.radius+right.radius)/2
        support = {}
        for item in unique:
            if abs(item.radius-radius) > .14:
                continue
            offset = (item.value-left.value)/slope
            if abs(offset) > 5.65:
                continue
            error = abs(signed_angle(item.angle - left.angle - offset))
            if error < .14 and (item.value not in support or error < support[item.value][0]):
                support[item.value] = (error,item)
        if len(support) < 4:
            continue
        marks = [support[v][1] for v in sorted(support)]
        values = np.array([item.value for item in marks])
        angles = np.array([left.angle+(v-left.value)/slope+
                  signed_angle(item.angle-left.angle-(v-left.value)/slope)
                  for v,item in zip(values,marks)])
        if not 1.7 < np.ptp(angles) < 5.64:
            continue
        slope, intercept = np.polyfit(angles, values, 1)
        if np.max(abs((angles*slope + intercept-values)/slope)) > .13:
            continue
        if slope<0:
            angles = angles[::-1]
            values = values[::-1]
        if np.any(np.diff(angles) <= 0):
            continue
        theta = angles.mean()+signed_angle(needle-angles.mean())
        if not angles[0]-.12 < theta < angles[-1]+.12:
            continue
        lo = np.searchsorted(angles, theta).clip(1,len(angles)-1)-1
        if max(theta-angles[lo],angles[lo+1]-theta)>1.80:
            continue
        estimate = values[lo]+(theta-angles[lo])/(angles[lo+1]-angles[lo])*(values[lo+1]-values[lo])
        model = dict(slope=slope,value=estimate,radius=float(np.median([m.radius for m in marks])),
                     marks=values.tolist(),span=np.ptp(values),count=len(values),
                     nearest=float(np.min(abs(angles-theta))))
        key = tuple((m.value, round(m.angle,2), round(m.radius,2)) for m in marks)
        models[key] = model
    return sorted(models.values(), key=lambda m:-m['count'])[:50]


def dual_pressure_scale(labels, angle):
    units = sorted({printed_unit(s.text) for s in labels if s.confidence>=.55
                    and printed_unit(s.text) in PASCALS})
    if len(units) != 2:
        return None
    scales = ring_lines(labels,angle)
    results = []
    for a,b in combinations(scales,2):
        if abs(a['radius']-b['radius']) < .17 or np.sign(a['slope'])!=np.sign(b['slope']):
            continue
        for u,v in permutations(units):
            ratio = PASCALS[v]/PASCALS[u]
            if abs(b['slope']*ratio/a['slope']-1) > .12:
                continue
            common_span = min(a['span'],b['span']*ratio)
            if abs(a['value']-b['value']*ratio) > .024*common_span:
                continue
            m,unit = (a,u) if a['nearest']<=b['nearest'] else (b,v)
            results.append((a['count']+b['count'],m['value']*PASCALS[unit],
                            common_span*PASCALS[u],unit,m))
    if not results:
        return None
    results.sort(key=lambda hit:-hit[0])
    count,pa,span,unit,model = results[0]
    if any(abs(pa-other_pa)>.018*span for n,other_pa,_,_,_ in results if n>=count-1):
        return None
    places = 3-int(np.floor(np.log10(model['span'])))
    return round(model['value'],places), unit, sorted(model['marks'])
