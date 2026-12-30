"""Locate one numbered dashboard ring and measure the shaft in its own coordinate system."""
import re

import numpy as np

from .dashboard_pose import align_with_blade, hub_circle, read_arc, shaft_ray, text_strips, wrap
from .drive_graduations import local_graduations, radial_segments, shaft_direction
from .mixed_dial import colored_shaft, drive_units


def numbered_ring(tokens,shape):
    h,w=shape[:2];scale=min(h,w)
    marks={}
    for polygon,text,conf in sorted(tokens,key=lambda word:-word[2]):
        text=text.strip(" .,:;'")
        if conf<.45 or not re.fullmatch(r'(?:[0-9]|1[0-2])',text):continue
        marks.setdefault(int(text),np.mean(polygon,axis=0)/scale)
    values=np.array(sorted(marks))
    if len(values)<4 or np.ptp(values)<3:return None
    xy=np.stack([marks[n] for n in values])
    selections=[np.arange(len(values))]
    if len(values)>=5:
        selections.extend(np.delete(selections[0],i) for i in range(len(values)))
    best=None
    for chosen in selections:
        v=values[chosen];points=xy[chosen]
        for pitch in np.arange(.20,1.23,.025):
            if not 1.10<=pitch*np.ptp(v)<=5.94:continue
            phases=pitch*(v-v[0])
            design=np.column_stack((np.ones(len(v)),np.cos(phases),np.sin(phases)))
            if np.linalg.cond(design)>15:continue
            coef=np.linalg.lstsq(design,points,rcond=None)[0];center=coef[0];axes=coef[1:].T
            if not np.all(center*scale>[.06*w,.06*h]) or not np.all(center*scale<[.94*w,.94*h]):continue
            if np.linalg.det(axes)<=0:continue
            sv=np.linalg.svd(axes,compute_uv=False)
            if sv[0]>.86*max(w,h)/scale or sv[1]<.15 or sv[0]/sv[1]>2.8:continue
            radius=np.sqrt(sv.prod())
            phase=pitch*(values-v[0])
            residual=np.linalg.norm(xy-center-np.column_stack((np.cos(phase),np.sin(phase)))@axes.T,axis=1)/radius
            accepted=residual<.117
            if accepted.sum()<4 or residual[chosen].max()>.145:continue
            # A short nearly straight arc does not constrain the centre of the dial.
            if len(chosen)==4 and (pitch*np.ptp(v)<1.72 or np.linalg.cond(design)>6):continue
            rms=float(np.sqrt(np.mean(residual[accepted]**2)))
            rank=(int(accepted.sum()),-rms-.012*abs(np.log(sv[0]/sv[1])))
            if best is None or rank>best[0]:best=(rank,center*scale,axes*scale,accepted,radius*scale)
    if best is None:return None
    rank,center,axes,accepted,radius=best
    return dict(center=center,axes=axes,radius=radius,marks={int(n):marks[n]*scale for n in values[accepted]})


def ring_box(ring,origin,shape):
    center=ring['center']+origin;extent=1.29*np.linalg.norm(ring['axes'],axis=1)
    h,w=shape[:2]
    return np.r_[np.maximum(0,center-extent),np.minimum([w,h],center+extent)].round().astype(int)


def read_legend(tokens,rotation_context=False):
    """OCR may split 1/min, the multiplication sign and its number into adjacent words."""
    rows=[]
    for poly,word,confidence in tokens:
        q=np.asarray(poly);l,t=q.min(0);r,b=q.max(0)
        rows.append((l,t,r,b,word,confidence))
    joined=[]
    for l,t,r,b,word,confidence in rows:
        if confidence<.32 or not re.search(r'[a-zA-Z/×*]',word):continue
        neighbors=sorted((x,y,z,f,s,c) for x,y,z,f,s,c in rows if c>=.32 and x>=r-.08*(b-t)
                         and abs((f+y-b-t)/2)<.40*max(b-t,f-y) and .45<(f-y)/max(1,b-t)<1.8)
        text=word;end=r
        for x,_,z,_,other,conf in neighbors:
            if x-end>1.25*(b-t):break
            text+=other;end=z;confidence=min(confidence,conf)
            joined.append((None,text,confidence))
    units,factor=drive_units([*tokens,*joined])
    if rotation_context:
        # In an independently located revolution scale a serif 1/min may OCR
        # as uppercase I/min. Lowercase l/min is a legitimate flow unit.
        for l,t,r,b,word,confidence in rows:
            compact=re.sub(r'\s+','',word)
            if confidence<.57 or not re.fullmatch(r'(?:[1I]/min|rpm|r/min)[xX×*]?',compact):continue
            for x,y,z,f,s,c in rows:
                if c<.55 or not re.fullmatch(r'10{1,3}',s.strip()):continue
                ht=max(1,b-t,f-y)
                # Axis-aligned enclosures of two slanted OCR quadrilaterals
                # can overlap even when their centres are ordered and distinct.
                if not -.58*ht<=x-r<=2.8*ht or (x+z-l-r)/2<.66*ht or abs((t+b-y-f)/2)>.81*ht:continue
                cross=compact[-1] in 'xX×*' or any(v.strip() in ('x','X','×','*') and min(r,x)-.45*ht<=xx<=max(r,x)+.25*ht
                    and abs((yy+ff-t-b)/2)<.75*ht for xx,yy,_,ff,v,cf in rows if cf>=.4)
                if cross and (factor is None or factor==int(s)):
                    units.add('rpm');factor=int(s)
    return units,factor


def read_numbered_ring(image,ring,tokens,reader,corroborated_rpm_factor=None):
    marks=ring['marks'];radius=ring['radius'];center=ring['center']
    inside=[word for word in tokens if np.linalg.norm(np.linalg.solve(ring['axes'],np.mean(word[0],axis=0)-center))<1.46]
    units,factor=read_legend(inside,rotation_context=True)
    if corroborated_rpm_factor is not None:
        if (factor and factor!=corroborated_rpm_factor) or units-{'rpm'}:return None
        units.add('rpm');factor=corroborated_rpm_factor
    if 'rpm' not in units or not factor:
        extra=text_strips(image,center,radius,reader.pointer.ocr,reader.dashboard_pose.legend)
        more,step=drive_units(extra)
        if factor and step and factor!=step:return None
        units.update(more);factor=factor or step
    if 'rpm' not in units:return None
    hub=hub_circle(image,center,radius)
    segments=radial_segments(image)
    line=shaft_direction(segments,hub,radius) if segments is not None else None
    color=colored_shaft(image,hub,radius)
    hint=color[0] if color is not None else (line[0] if line else 0.)
    shaft=shaft_ray(image,hub,radius,hint)
    if shaft is None:return None
    if color is not None and abs(wrap(shaft[0]-color[0]))>.19:return None
    hub,shaft=align_with_blade(image,hub,radius,shaft)
    inv=np.linalg.inv(ring['axes'])
    positions={n:inv@(point-hub) for n,point in marks.items()}
    axis=np.array([np.cos(shaft[0]),np.sin(shaft[0])]);corrected=inv@axis
    reading=read_arc(np.zeros(2),np.arctan2(corrected[1],corrected[0]),positions)
    if reading is None:return None
    index,bracket=reading
    values=np.array(sorted(marks))
    rays=np.stack([marks[n]-hub for n in values])
    angles=np.unwrap(np.arctan2(rays[:,1],rays[:,0]))
    fine=local_graduations(list(marks.items()),hub,angles,values,radius,shaft[0],segments)
    if fine:index,bracket=fine['value'],fine['bracket']
    if 0 in positions and bracket[0]==0:
        zero_ray=marks[0]-hub
        if fine:
            aligned=index<=.09*(bracket[1]-bracket[0])
        else:
            aligned=abs(wrap(shaft[0]-np.arctan2(zero_ray[1],zero_ray[0])))<.055
        if aligned:index=0.
    if not factor and index!=0:return None
    h,w=image.shape[:2];tip=hub+axis*radius
    return dict(kind='pointer',status='candidate',value=float(index*(factor or 1)),unit='rpm',
                multiplier=factor,unit_evidence='printed_on_numbered_ring',printed_number_count=len(marks),
                anchor_values=[n*factor for n in sorted(marks)] if factor else [0],
                local_anchor_values=[n*factor for n in bracket] if factor else [0],
                pivot_xy_normalized=(hub/[w,h]).tolist(),tip_xy_normalized=(tip/[w,h]).tolist(),
                read_path='localized_numbered_ring',estimate_only=True,acceptance_passed=False,alarm=None)
