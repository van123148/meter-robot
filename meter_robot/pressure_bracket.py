"""Local interpolation when the hub is shifted by an oblique view and a global fit fails."""
import numpy as np
from .dial_labels import PASCALS,printed_unit


def pressure_bracket(labels,angle):
    units={printed_unit(s.text) for s in labels if s.confidence>.52 and printed_unit(s.text) in PASCALS}
    if len(units)!=1 or any('=' in s.text for s in labels):return None
    unit=next(iter(units))
    numbers=[s for s in labels if s.value is not None and s.confidence>=.65 and .48<s.radius<1.25]
    candidates=[]
    for ink in {s.ink for s in numbers}:
        band=[s for s in numbers if s.ink==ink]
        if any(s.ink!=ink for s in numbers) and len([s for s in numbers if s.ink!=ink])>=2:continue
        for anchor in band:
            ring=[s for s in band if abs(s.radius-anchor.radius)<.12]
            chosen={}
            for s in sorted(ring,key=lambda s:-s.confidence):chosen.setdefault(s.value,s)
            ring=[chosen[v] for v in sorted(chosen)]
            if not 3<=len(ring)<=12:continue
            vals=np.array([s.value for s in ring]);step=np.diff(vals)
            multiples=step/min(step)
            if max(multiples)>4 or np.max(abs(multiples-np.rint(multiples)))>.025:continue
            # Both adjacent slopes must support the same clockwise ordering.
            for sign in (1,-1):
                first=ring[0].angle
                arc=np.array([(sign*(s.angle-first))%(2*np.pi) for s in ring]);d=np.diff(arc)
                if min(d)<.16 or max(arc)>5.65:continue
                slopes=d/step
                if max(slopes)>1.65*min(slopes):continue
                pos=(sign*(angle-first))%(2*np.pi)
                if pos>arc[-1]:continue
                index=np.searchsorted(arc,pos,side='right').clip(1,len(arc)-1)
                if arc[index]-arc[index-1]>1.55:continue
                value=float(np.interp(pos,arc,vals))
                precision=-int(np.floor(np.log10(min(step)/10)))
                candidates.append((len(ring),round(value,precision),unit,vals.tolist()))
    if not candidates:return None
    candidates.sort(key=lambda x:-x[0]);n,value,unit,vals=candidates[0]
    if any(abs(v-value)>.025*np.ptp(vals) for n2,v,_,_ in candidates if n2>=n-1):return None
    return value,unit,vals
