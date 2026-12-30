"""Recover the last graduation when the needle overlaps the first character of its label."""
from itertools import combinations

import numpy as np

from .electrical_bracket import intersect


def terminal_observation(prior, gray, tokens, segments, box, full_size):
    grid=prior.get('printed_matches') or []
    if len(grid)<3 or prior.get('multiplier',1)!=1 or prior.get('unit') is None:return None
    value=prior.get('value')
    if value is None or value<=max(r[0] for r in grid):return None
    if prior.get('tip_xy_normalized') is None or prior.get('pivot_xy_normalized') is None:return None
    size=np.asarray(gray.shape[::-1])
    shaft=(np.float32([prior['pivot_xy_normalized'],prior['tip_xy_normalized']])*full_size-box[:2])*size/(box[2:]-box[:2])
    base,tip=shaft;d=tip-base;length=np.linalg.norm(d)
    if length<35:return None
    ray_angle=float(np.arctan2(d[0],-d[1]))
    src=[]
    for item in tokens:
        delta=np.asarray(item['center'])-base;radius=np.linalg.norm(delta)
        if item['ink']!='neutral' or not .63*length<radius<1.45*length:continue
        a=float(np.arctan2(delta[0],-delta[1]));v=item['value']
        if abs(a-ray_angle)>1.8 or v<0 or v!=int(v):continue
        src.append((v,a,item))
    evidence=[(v,float(a)) for v,a,exact,raw in grid if exact]
    for v,a,_ in src:
        if a<ray_angle-.15:evidence.append((v,a))
    centers=segments.mean(1);diffs=segments[:,1]-segments[:,0]
    lens=np.linalg.norm(diffs,axis=1);radii=np.linalg.norm(centers-base,axis=1)
    angles=np.arctan2(centers[:,0]-base[0],base[1]-centers[:,1])
    radial=np.abs(np.sum(diffs*(centers-base),axis=1))/np.maximum(1,lens*radii)
    def tick_at(angle):
        use=np.where((abs(angles-angle)<.10)&(abs(radii/length-1)<.18)&(radial>.77)&(lens>.025*length)&(lens<.25*length))[0]
        if not len(use):return None
        ix=min(use,key=lambda j:abs(angles[j]-angle)+.28*abs(radii[j]/length-1)-.18*min(.14,lens[j]/length))
        return centers[ix]
    opts=[]
    for got,a,item in src:
        if abs(a-ray_angle)>.105 or any(ang>a+.12 and other!=got for other,ang,_ in src):continue
        if item['confidence']<.5:continue
        end=tick_at(a)
        if end is None:continue
        for (u,alpha),(v,beta) in combinations(sorted(set(evidence),key=lambda k:k[1]),2):
            step=v-u
            if step<=0 or not .15<beta-alpha<.8 or not beta+.14<a:continue
            if not .63<(a-beta)/(beta-alpha)<1.98:continue
            expected=v+step
            if not .06*step<value-expected<.9*step:continue
            observed=str(int(got));wanted=str(int(expected))
            if len(wanted)<2 or not (observed==wanted or
                     (len(observed)==len(wanted) and observed[1:]==wanted[1:] and got<=v) or observed==wanted[1:]):continue
            if not any(abs(w-(u-step))<1e-7 and x<alpha-.12 and .43<(alpha-x)/(beta-alpha)<1.92 for w,x in evidence):continue
            left=tick_at(beta)
            if left is None:continue
            hit=intersect(shaft,left,end)
            if hit is None or not .78<=hit[0]<=1.10 or not .68<=hit[1]<=1.42:continue
            f=float(np.clip(hit[0],0,1))
            project=lambda pts:((np.asarray(pts)/size*(box[2:]-box[:2])+box[:2])/full_size).tolist()
            opts.append(dict(terminal=True,value=float(v+f*step),unit=prior['unit'],anchors=[v,expected],
                             mark_xy=project([left,end]),fraction=f,read_character=got,verified_by=[u-step,u,v]))
    if not opts or len({p['anchors'][1] for p in opts})!=1:return None
    return max(opts,key=lambda o:o['fraction'])
