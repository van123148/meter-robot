"""Measure the visible shaft against a repeatedly observed, printed end mark.

Some small dials lose the numeral to a stroke passing through it.  Pool OCR
of the *same* printed marks across crops in image coordinates, not a default
range for an instrument.  An unmarked start never supplies an anchor.
"""
import math


import numpy as np

from . import dial_landmarks as dl
from . import panel_scale as ps
from . import shaft_review as ev


def continuous_wall(image, item):
    """A frame is one transition extending past both edges of the letter.

    A prefix can also be dark. Reject any additional dark island or stroke
    over the section of the baseline on which the prefix could be printed.
    """
    u,v=item['axes']
    w,h=np.linalg.norm(item['axes'],axis=1)
    if h<12 or not .38<w/h<1.14:return False
    ax=np.linspace(-1.76,-.115,89)
    ay=np.linspace(-.39,1.19,91)
    grid=item['xy']+(ax[None,:,None]*h-.5*w)*u/w+ay[:,None,None]*v
    gray=dl.sample(image,grid).astype(float).mean(2)
    med=lambda z:np.median(z,axis=1)
    dark,bright=med(gray[:,:8]),med(gray[:,-8:])
    if np.min(bright-dark)<20 or np.median(bright-dark)<43:return False
    data=(gray-dark[:,None])/(bright-dark)[:,None]
    last=np.maximum.accumulate(data,axis=1)
    # A second, darker strip can precede the glass. Only reject
    # dark intrusions after the transition to the dial background.
    if np.max((last-data)*(last>.61))>.34:return False
    for f in (.33,.53,.67):
        boundary=np.argmax(data>f,axis=1)
        if np.min(boundary)<5 or np.max(boundary)>83:return False
        skew=np.polyfit(ay,boundary,1)
        if np.percentile(abs(boundary-np.polyval(skew,ay)),94)>4.8:return False
    return True


def verified_letter(image,groups,box,folder,expired):
    """Match the unit to its own glass. Do not dismiss uncertain adjacent factors."""
    if not groups or expired():return
    from . import face_units,mode_legend
    region=np.asarray(box)*np.tile(image.shape[1::-1],2)
    size=region[2:]-region[:2]
    if min(size)<44 or max(size)>460:return
    inside=[t for t in groups if (len(t['group'])>=5 and
            np.all(abs((t['xy']-region[:2])/size-.5)<.51))]
    if not inside:return
    if not all("caption_pair"in z for z in inside):
        # Reuse the primary and independent caption classifiers.
        pairs=[ps.lt.inspect_many(image,inside,folder,expired,long)for long in (False,True)]
        if expired()or not all(pairs):return
        for z,p in zip(inside,zip(*pairs)):z["caption_pair"]=p
    mapped=[];factors=[]
    for t in inside:
        words=[v for v in t.get('caption_pair',())if v]
        if any(v['word'].startswith("x") and v['score']>.49 for v in words):
            factors.append(t)
        if len(words)!=2 or words[0]['word']!=words[1]['word']:continue
        label=words[0]['word']
        if label not in ('V','A','mA','mV','µA','µV','kV','kA'):continue
        if min(s['hits']for s in words)<5 or min(s['score']for s in words)<.53:continue
        if max(s['score']for s in words)<.846:continue
        if t["joint"][label]<max(9.,.39*len(t["group"])):continue
        if np.any(abs((t['xy']-region[:2])/size-.5)>.406):continue
        w,h=np.linalg.norm(t['axes'],axis=1)
        if not (max(4.45,.032*max(size))<h<.28*max(size) and .32<w/h<2.52):continue
        if len(label)==1:
            if any(t['joint'][p+label]>1.26 or t['mass'][p+label]>.4 for p in ('k','m','M','µ','μ','n')):continue
            gap=ps.ss.unit_neighbour(image,t)
            if max(gap)>.225 and not (min(s['score']for s in words)>.96 and continuous_wall(image,t)):continue
            if w/h>1.21:continue
        mapped.append((label,t))
    if len(mapped)!=1:return
    label,legend=mapped[0];u,v=legend["axes"]
    for t in factors:
        rel=np.linalg.solve(legend["axes"].T,t["xy"]-legend["xy"])
        # Two matching factor readers or a potential adjacent factor take
        # precedence over the end-mark fallback, even if unresolved.
        valid=[j for j in t['caption_pair'] if j and j['word'].startswith("x")]
        if (len(valid)==2 and valid[0]["word"]==valid[1]["word"] or
            any(p["score"]>.76 for p in valid) or (abs(rel[0])<2.8 and -1.7<rel[1]<3.42)):return
    other=face_units.words(image,[legend],folder,expired)
    verify=mode_legend.read(image,[legend],folder,expired)
    if expired()or not other or not verify:return
    checks=[other[0],verify[0]]
    if any(not q or q.get("unit")!=label or q['score']<.43 for q in checks):return
    if max(s["score"] for s in checks)<.72:return
    if max(ps.ss.unit_neighbour(image,legend))>.225 and min(s["score"]for s in checks)<.94:return
    radius=(abs(u)+abs(v))*.55
    bbox=np.r_[legend['xy']-radius,legend['xy']+radius]/np.tile(image.shape[1::-1],2)
    if np.any((bbox<0)|(bbox>1)):return
    return label,bbox.tolist(),dict(primary=legend["caption_pair"][0],check=legend["caption_pair"][1],
       views=len(legend['group']),other_scores=[q['score']for q in checks],factor_sites_checked=len(factors))


def intersection(image,g,tick):
    """Fit the ridge of the observed shaft, measuring its half width separately."""
    src=g["start_of_visible"];tip=g["tip"]
    long=dl.direction(tip-src);normal=dl.ortho(long)
    length=float(np.linalg.norm(src-tip))
    if length<19:return
    t=np.linspace(.12,.82,41)
    offsets=np.linspace(-1.,1.,81)*min(13.,max(4.4,length*.097))
    coords=src+long*t[:,None,None]*length+offsets[None,:,None]*normal
    pixels=dl.sample(image,coords).astype(float)
    gray=pixels.mean(2)
    left=np.median(gray[:,:8],axis=1);right=np.median(gray[:,-8:],axis=1)
    shade=np.minimum(left,right)[:,None]-gray
    red=pixels[:,:,2]-pixels[:,:,:2].mean(axis=2)
    red-=np.maximum(red[:,:7].mean(1),red[:,-7:].mean(1))[:,None]
    contrast=np.maximum(shade,.6*red)
    peak=np.amax(contrast,axis=1)
    weight=np.maximum(0.,contrast-.41*peak[:,None])
    total=weight.sum(1)
    center=weight@offsets/np.maximum(total,.001)
    spread=np.sqrt((weight*(offsets-center[:,None])**2).sum(1)/np.maximum(total,.001))
    usable=(peak>10)&(abs(center)<.68*offsets[-1])&(spread<offsets[-1]*.58)
    if usable.sum()<25:return
    for _ in range(2):
        slope,bias=np.polyfit(t[usable],center[usable],1)
        residual=abs(center-(bias+slope*t))
        usable&=residual<max(.75,.016*length)
        if usable.sum()<20:return
    if np.ptp(t[usable])<.44 or abs(slope)>.14*length:return
    offset=tick-src
    along=float(offset@long/length)
    if abs(along-1)>.16:return
    miss=float(offset@normal-(bias+slope*along))
    width=float(np.median(spread[usable]))
    tolerance=min(.036*length+1.,max(1.14,1.47*width+.45))
    return dict(offset=round(miss,3),tolerance=round(tolerance,3),sections=int(usable.sum()),
                rms=round(float(np.sqrt(np.mean(residual[usable]**2))),3))



def geometry_trials(image,attempts):
    """Require repeated physical contact, not the first label in angular order."""
    result=[]
    for v,box,rot,d in attempts:
        g=d.get("optics")or{}
        if (not g.get("stops") or d.get("fail")not in (None,"labels")
            or abs(rot)>30 or d.get("tip_votes",0)<3 or d["shaft"]<.875
            or d['cross_support']<.43 or d["contrast"]<16 or d["runner"]>.36
            or not 43.<d['sweep']<146):continue
        edge=round(d['position'])
        if edge not in (0,1)or abs(edge-d["position"])>.039:continue
        known=dl.geometry(v)
        t,conf,count=known["end"if edge else "start"][0][:3]
        if conf<.27 or count<3:continue
        # Use the same observed numeral both on the correct ray and at the
        # measured arc end. There is no recovery by extrapolating a missing mark.
        labels=[m for m in g["marks"] if abs(m['at']-edge)<.028 and m['votes']>=3
            and m["score"]>.275 and ps.NUMBER.fullmatch(m['word'])
            and np.linalg.norm(m['tick']-t)<11.5]
        if not labels:continue
        witness=max(labels,key=lambda m:m['score'])
        if any(m["value"]!=witness["value"] and m['score']>.45*witness['score']for m in labels):continue
        q={k:g[k]for k in ('tip','origin','start_of_visible','inv')}
        ev.shaft_colors(image,q)
        ink=q["ink"];reach=ink["reach"]
        if (ink['connected']<.86 or ink["visible"]<.965 or ink["background_step"]>49.
            or ink["separated_fraction"]>.41 or not 32<reach<290):continue
        if np.linalg.norm(q["start_of_visible"]-q["tip"])<max(.37*reach,21.):continue
        stop=dl.transform(g["inv"],t)
        off=float(np.linalg.norm(stop-g['tip']))
        if off>min(5.8,max(2.12,reach*.043)):continue
        line=intersection(image,g,stop)
        if not line or line['sections']<27 or line['rms']>max(.44,.008*reach):continue
        if abs(line['offset'])>max(line['tolerance'],.045*reach):continue
        q.update(box=box,rotation=rot,edge=edge,stroke=line,stop=stop,off=off,witness=witness,
                 tile_views=v,diagnostics=d,marks=g['marks'])
        result.append(q)
    return result


def matching_run(rows,edge):
    """Keep one spatially distinct vote per view and value."""
    lead=rows[0]["witness"]
    def same(m,n):
        return m["word"]==n["word"] and abs(n["at"]-m["at"])<.054
    def repeat(mark):
        return [max((m for m in row["marks"] if same(m,mark)),key=lambda x:x['score'])
             for row in rows if any(same(m,mark)for m in row["marks"])]
    ranked=[]
    for row in rows:
        candidates=[]
        for m in row["marks"]:
            if not ps.NUMBER.fullmatch(m["word"])or not -.042<m["at"]<1.045:continue
            if same(m,lead):continue
            if (m["value"]-lead['value'])*(1-2*edge)<=0 or abs(m["at"]-edge)<.085:continue
            matches=repeat(m)
            good=[q for q in matches if q["votes"]>=3 and q['score']>.265]
            if len(good)<3 or len(good)<.56*len(rows):continue
            candidates.append((sum(q["score"]for q in good),m,len(good)))
        run=[dict(row['witness'],ocr_crops=len(rows))]
        for rank,m,count in sorted(candidates,key=lambda y:-y[0]):
            if any((b['at']-m['at'])*(b['value']-m['value'])<=0 or abs(m['at']-b['at'])<.079 for b in run):continue
            run.append(dict(m,ocr_crops=count))
        run.sort(key=lambda m:m['at'])
        if len(run)<3 or run[-1]["at"]-run[0]['at']<.49:continue
        if len(run)==3 and min(t['views']for t in run)<5:continue
        if sum(q['score']>.41 for q in run)<2:continue
        # Check for an anomalous first/last interval. Never transfer a range
        # from another face. If contact is looser than one linewidth, use
        # the adjacent observed labels for a local reading, not a snapped end.
        side=run[-2:] if edge else run[:2]
        first,second=side
        dt=second["at"]-first["at"]
        difference=second["value"]-first["value"]
        span=run[-1]["value"]-run[0]["value"]
        if not dt>.065 or not math.isfinite(span) or span<=0:continue
        if len(run)>=4:
            dx=np.diff([m["value"]for m in run])
            if max(dx)>6.05*min(dx):continue
        err=abs(row["stroke"]["offset"]);width=row["stroke"]["tolerance"]
        point=row["diagnostics"]["position"]
        if err<=width:
            value=lead["value"];ratio=float(edge)
        else:
            if (not 0<point<1 or dt>.387 or difference>span/3.
                    or min(m['score']for m in side)<.27):continue
            # Hidden spindle depth is uncertain. Measure the fraction in
            # image space along the local printed interval, perpendicular
            # to the *observed* needle, rather than extrapolating to a hub.
            inner=first if edge else second
            target=dl.transform(row["inv"],inner["tick"])
            normal=dl.ortho(dl.direction(row['tip']-row['start_of_visible']))
            chord=float((row["stop"]-target)@normal)
            if abs(chord)<max(7.,5*width):continue
            local=row['stroke']['offset']/chord
            ratio=1-local if edge else local
            if not 0<=local<=.228 or abs(ratio-(point-first["at"])/dt)>.087:continue
            value=first["value"]+ratio*difference
        ranked.append((row,run,side,float(ratio),float(value),float(span)))
    return ranked


def solve(image,attempts,groups,prior,folder,expired):
    if (expired() or not prior.get("_panel_proposal") or prior.get('value')is not None
            or not groups or not attempts or not prior.get("bbox")):return
    selected=geometry_trials(image,attempts)
    if len(selected)<3 or expired():return
    if (len({t["edge"]for t in selected})!=1 or
        len({t["witness"]['word']for t in selected})!=1 or
        len({tuple(np.round(t["box"],5))for t in selected})<2):return
    edge=selected[0]['edge'];radius=np.median([s['ink']['reach']for s in selected])
    bases=np.array([s['start_of_visible']for s in selected])
    if np.linalg.norm(np.ptp(bases,axis=0))>.18*radius:return
    if np.linalg.norm(np.ptp([s["tip"]for s in selected],axis=0))>max(3.,.045*radius):return
    if np.linalg.norm(np.ptp([s["stop"]for s in selected],axis=0))>max(3.6,.056*radius):return
    # Require a separate OCR source for the actual end number on the same ray.
    name=selected[0]['witness']['word']
    xy=np.median([dl.transform(t['inv'],t['witness']['xy'])for t in selected],0)
    pool=[t for t in groups if np.linalg.norm(t["xy"]-xy)<.067*radius and len(t['group'])>=9]
    if not pool:return
    key=max(pool,key=lambda t:t["joint"][name])
    if (key["joint"][name]<max(4.3,.192*len(key['group'])) or
        key["joint"].most_common(1)[0][0]!=name or
        max((x for w,x in key["joint"].items()if w!=name),default=0.)>.45*key["joint"][name]):return
    options=matching_run(selected,edge)
    if len(options)<3:return
    outs=np.array([z[4]for z in options])
    span=min(z[5]for z in options)
    if np.ptp(outs)>.033*span:return
    if len({tuple(np.round(t[0]['box'],5)) for t in options})<2:return
    unit=verified_letter(image,groups,prior['bbox'],folder,expired)
    if not unit or expired():return
    mid=float(np.median(outs))
    q,anchors,near,ratio,out,span=min(options,key=lambda r:(abs(r[4]-mid),-len(r[1]),r[0]["off"]))
    # Output only observed OCR vote counts. Do not relabel joint support as
    # independent OCR or hide the spread between the contact measurements.
    quality=sum(float(t["score"])for t in anchors)*q['ink']['connected']
    q.update(method="pooled_terminal_intersection",physical_unit=unit,
             value=out,alpha=ratio,span=span,near=near,anchors=anchors,support=len(anchors),
             direct=sum(t["direct"]>=2 for t in anchors),strength=quality,score=quality,
             other_visible_shaft=False,passed=True,consensus=True,corroboration=len(options)-1,
             endpoint_alignment=dict(views=len(options),measured_edge=edge,distance_px=round(q["off"],3),
                 position=q['diagnostics']['position'],stroke=q["stroke"],printed=q["witness"]["value"],
                 label_votes=[v["ocr_crops"]for v in anchors],
                 bracket=[t['word']for t in near],value_span=[float(outs.min()),float(outs.max())]))
    return q
