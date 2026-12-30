"""Verify a small printed scale by counting its physical graduation strokes.

A window edge can cut some captions. Count only near-complete, continuous
arrays and require agreement across separate estimates of the arc. Positions
of printed numbers are measured at their own tick, not at the glyph centre.
"""
from collections import Counter
from itertools import combinations

import cv2
import numpy as np

from . import dial_landmarks as dl
from . import minor_graduations as mg
from . import shaft_review as ev
from . import microprint


def unit_proof(groups,image,box):
    """A large isolated unit symbol can also be labelled as a digit by the dial head."""
    shape=np.array(image.shape[1::-1],float)
    low=np.asarray(box[:2])*shape
    size=np.asarray(box[2:])*shape-low
    if np.min(size)<35:return
    choices=[]
    for g in groups:
        text,weight=g["mass"].most_common(1)[0]
        if text not in ('V','A','mA','mV','kV','kA','μA','µV') or g["solid"][text]<4:continue
        if (weight<.40*len(g["group"]) or weight<.80*g["mass"].total() or
            len(g['scales'].get(text,()))<2 or not np.all(np.abs((g["xy"]-low)/size-.5)<.365)):continue
        u,v=g['axes']
        h=np.linalg.norm(v)
        width=np.linalg.norm(u)
        if not (.047*max(size)<h<.29*max(size) and width>.31*h and h>=6.):continue
        half=(np.abs(u)+np.abs(v))*.52
        center=g['xy']
        rect=np.r_[center-half,center+half]/np.tile(shape,2)
        if np.min(rect)<0 or np.max(rect)>1:continue
        if text in ('V','A'):
            # A potentially separated SI prefix is incompatible with a bare unit.
            if any(g["joint"][pre+text]>1.45 or g["mass"][pre+text]>.44
                   for pre in ('k','m','M','µ','μ','n')):continue
            if any(z is not g and len(z['group'])>=3 and np.linalg.norm(z['xy']-center)>.45*h
                and .38*h<(center-z["xy"])@u/width<1.43*h and abs((z["xy"]-center)@v/h)<.48*h
                and z['mass'].total()>.32*len(z['group']) for z in groups):continue
            x,y=unit_neighbour(image,g)
            if x>0.12 or y>0.19:continue
        detail=dict(matches=g["solid"][text],views=len(g["group"]),angles=len(g['scales'][text]),
                    evidence=round(weight/g["mass"].total(),3))
        choices.append((text.replace("μ","µ"),rect.tolist(),detail))
    if len(choices)==1:return choices[0]


def unit_neighbour(image,g):
    u,v=g['axes'];h=np.linalg.norm(v)
    dx=u/max(1,np.linalg.norm(u))
    # Compare the space before the character with the ink in the character.
    offset=np.linspace(-1.23*h,.60*h,50)
    grid=(g['xy']+(offset[None,:,None]-np.linalg.norm(u)*.46)*dx+
          np.linspace(-.39,.48,22)[:,None,None]*v)
    val=dl.sample(image,grid).astype(float).mean(axis=2)
    ref=val[:,-16:]
    lo,hi=np.percentile(ref,[8,91])
    if hi-lo<12:return 1.,1.
    recent=val[:,5:29]
    ink=recent<(lo+hi)*.5 if np.median(val)>(lo+hi)*.5 else recent>(lo+hi)*.5
    return float(ink.mean()),float(ink[:,-13:].mean())


def votes_for(g):
    """Keep each OCR head's evidence separately, including weak runner-up strings."""
    result=[]
    n=len(g["group"])
    for t in set(g['joint'])|set(g['direct'])|set(g['mass']):
        if not t or t in ('-','.') or len(t)>5 or t.startswith(('-0','00')):continue
        if not t.isdigit() or len(t)>1 and t[0]=='0':continue
        j,d,m=g['joint'][t],g['direct'][t],g['mass'][t]
        if j<1.55 and m<1. or j<.06*n and d<.18*n and m<.075*n:continue
        if j<1. and m<.24*n and d<.14*n and g['solid'][t]<2:continue
        strength=(j+min(n,d)*.79+m*1.34)/n
        votes=sum(p.get('text')==t for p in g['group'])
        printed=sum(any(z==t and c>=.75 for z,c in p.get('direct',()))or
            any(z==t and c>=.72 for z,c in p.get('micro',())) for p in g['group'])
        if max(votes,printed)<2:continue
        if g['mass'].get(t+'.0',0)>.65*m and g['mass'].get(t+'.0',0)>1.:continue
        if t=='0'and g.get('verified_loop'):printed=max(printed,2)
        result.append((strength,t,votes,printed))
    return sorted(result,reverse=True)[:4]


def prepare(groups,view,arc,ctr,coord,sweep):
    anchors=[]
    aff=cv2.invertAffineTransform(view['inv'])
    for i,g in enumerate(groups):
        glyphs=[p for p in g['group']if p['kind']=='numeral']
        if len(glyphs)<3:continue
        main,power=g['mass'].most_common(1)[0]
        if main in microprint.LEGENDS[2:]and power>.31*len(g['group']):continue
        word=dl.transform(aff,g['xy'])
        tick=dl.transform(aff,dl.blend(glyphs,'tick'))
        x,y=np.rint(tick).astype(int)
        if min(x,y)<1 or max(x,y)>318:continue
        t=float(coord(tick))
        if (not -.055<t<1.055 or abs(t-float(coord(word)))*sweep>10.5 or
            arc[max(0,y-5):y+6,max(0,x-5):x+6].max()<.23):continue
        rel=np.linalg.norm(word-ctr)/max(1.,np.linalg.norm(tick-ctr))
        if not .69<rel<1.42:continue
        for strength,text,votes,direct in votes_for(g):
            anchors.append(dict(i=i,at=t,word=text,value=float(text),score=strength,
                  xy=word,tick=tick,votes=votes,direct=direct,views=len(glyphs)))
    return sorted(anchors,key=lambda m:m['at'])


def continuous(profile):
    """Measured pitch may vary with perspective, but no hidden tick is synthesized."""
    if profile is None:return
    points,weights,length=profile
    if len(points)<9 or np.median(weights)<.43:return
    points=points[(points>=-.018)&(points<=1.018)]
    if len(points)<9 or len(points)>100:return
    pitches=np.diff(points)
    avg=np.median(pitches)
    if avg*length<2.6 or abs(points[0])>.69*avg or abs(points[-1]-1)>.69*avg:return
    if np.min(pitches)<.49*avg or np.max(pitches)>1.55*avg:return
    jitter=np.abs(np.diff(pitches))/avg
    if np.quantile(jitter,.86)>.28 or np.max(jitter)>.58:return
    return points


def proposals(anchors,pts,target):
    """Each interior printed value must be seen before it can support a fit."""
    ends=[[m for m in anchors if abs(m['at']-end)<.051]for end in (0,1)]
    n=len(pts)-1
    answers=[]
    for a in ends[0]:
        for b in ends[1]:
            extent=b['value']-a['value']
            if extent<=0 or a['i']==b['i']:continue
            weak=max(a['score'],b['score'])<.99 or a['score']+b['score']<1.68
            if min(a['score'],b['score'])<.26:continue
            if min(a['votes'],b['votes'])<2 and min(a['direct'],b['direct'])<3:continue
            step=extent/n
            # The step is computed from the observed endpoints, never from a
            # table of meter ranges. Reject awkward recurring fractions.
            if abs(step-round(step,4))>1e-6*step:continue
            if not pts[0]-.055<=target<=pts[-1]+.018:continue
            s=float(np.interp(target,pts,np.arange(len(pts))))
            middle={}
            for m in anchors:
                if m['i']in (a['i'],b['i'])or not .07<m['at']<.93 or m['score']<.081:continue
                k=(m["value"]-a['value'])/step
                if not .5<k<n-.5 or abs(round(k)-k)>.075:continue
                if abs(pts[round(k)]-m['at'])>max(.022,.89/n):continue
                if round(k)not in middle or middle[round(k)]['score']<m['score']:
                    middle[round(k)]=m
            near_stop=s<.50 or n-s<.50
            if not middle and not (near_stop and min(a['score'],b['score'])>1.08
                                    and min(a['direct'],b['direct'])>=3):continue
            if weak or min(a['score'],b['score'])<.56:
                interior=list(middle.values())
                if (len(interior)<3 or max(m["score"]for m in interior)<1.55 or
                    sum(m["votes"]>=3 for m in interior)<3 or sum(m["direct"]>0 for m in interior)<2):continue
                if not min(middle)<s<max(middle):continue
            elif not near_stop and max(a['direct'],b['direct'])<3:continue
            chosen=[a]+[middle[j]for j in sorted(middle)]+[b]
            if len({m['i']for m in chosen})!=len(chosen):continue
            if any(m["score"]>1.10 and all(m["i"]!=q["i"]for q in chosen)
                   and .065<m['at']<.935 for m in anchors):continue
            ix=min(n-1,int(s))
            j=min(len(chosen)-1,max(1,int(np.searchsorted([m['value']for m in chosen],a['value']+s*step))))
            lower,upper=chosen[j-1:j+1]
            result=a["value"]+step*s
            strength=a["score"]+b["score"]+sum(.69+min(.96,m["score"])for m in middle.values())
            angular=lower['value']+(upper['value']-lower['value'])*np.clip(
                (target-lower['at'])/(upper['at']-lower['at']),0.,1.)
            answers.append(dict(anchors=chosen,near=[lower,upper],value=float(result),span=extent,
                angular_value=float(angular),alpha=s-ix,support=len(chosen),
                direct=sum(m['direct']>=2 for m in chosen),dispersion=0.,score=strength,
                graduations=dict(method="complete_tick_sequence",count=n,interval=step,
                      bracket_values=[a['value']+step*ix,a['value']+step*(ix+1)],
                      bracket_positions=pts[ix:ix+2].tolist(),fraction=s-ix,near_stop=near_stop)))
    answers.sort(key=lambda q:-q['score'])
    if not answers:return
    best=answers[0]
    if any(q['score']>.77*best['score'] and abs(q['value']-best['value'])>.024*best['span']for q in answers[1:]):return
    return best


def evaluate(image,attempts,groups,expired,diagnostic=None):
    for ix,(views,box,rotation,d)in enumerate(attempts):
        if expired():return
        g=d.get('optics')or{}
        if (not g.get("stops")or not 44<d['sweep']<143 or d['shaft']<.47 or
            d['cross_support']<.30 or d['contrast']<15 or d['runner']>.36):continue
        known=dl.geometry(views)
        if min(known['start'][0][2],known['end'][0][2])<2:continue
        arc,mask=dl.field(views)
        state={}
        axis=dl._shaft_axis(views[0]["patch"],mask,arc,known,state)
        if not axis:continue
        geometry=dl._arc_system(arc,known,*axis,state)
        if not geometry:continue
        ctr,coord,target,sweep=geometry
        anchors=prepare(groups,views[0],arc,ctr,coord,sweep)
        if not anchors:continue
        marks=[dict(at=i,tick=known[k][0][0],xy=known[k][0][0]) for i,k in enumerate(('start','end'))]
        track=mg.profile(views[0],image,arc,ctr,coord,sweep,marks)
        pts=continuous(track)
        result=proposals(anchors,pts,target)if pts is not None else None
        if diagnostic is not None:diagnostic.append((ix,anchors,pts,track,result,views,d))
        if result is None:continue
        result.update({k:g[k] for k in ("origin","tip","start_of_visible","inv")})
        result.update(box=box,rotation=rotation,diagnostics=d,method="microprint_tick_sequence",
                 tile_views=views,quality=result["score"]*(.65+.45*d['cross_support']),
                 passed=True)
        ev.shaft_colors(image,result)
        if result['ink']['visible']<.88 or result['ink']['connected']<.44:continue
        yield result


def reconcile(image,attempts,groups,prior,expired,diagnostic=None):
    verify_loops(image,groups)
    candidates=list(evaluate(image,attempts,groups,expired,diagnostic))
    if not candidates or expired():return
    for q in candidates:
        g=q['graduations']
        mates=[z for z in candidates if z is not q and ev.related(q,z) and z['span']==q['span']
               and z['anchors'][0]['value']==q['anchors'][0]['value'] and
               z['graduations']['count']==g['count'] and abs(z['value']-q['value'])<max(.021*z['span'],.63*g['interval'])
               and np.linalg.norm(z['tip']-q['tip'])<max(3.,.07*q['ink']['reach'])]
        g['checks']=len(mates)
        if not mates:g['stop_checks']=stop_support(q,attempts)
    selected=ev.select([q for q in candidates if q['graduations']['checks']>=1],prior)
    if not selected or not selected['corroboration']:
        if len(candidates)==1 and candidates[0]['graduations'].get('stop_checks',0)>0:
            selected=ev.select(candidates,prior)
            if not selected:return
            selected['corroboration']=selected['graduations']['stop_checks']
        elif (selected and len(candidates)>=2 and selected['graduations']['checks']>=1 and
              len(selected['anchors'])>=4 and selected['ink']['connected']>.67):
            selected['corroboration']=selected['graduations']['checks']
        else:return
    g=selected['graduations']
    d=selected['diagnostics']
    if (d['shaft']<.54 or selected['ink']['connected']<.51 or d['cross_support']<.39
            or selected['direct']<2):return
    return selected


def printed_loop(image,g):
    """Test the topology and elliptical stroke of a zero, independent of the label order."""
    if g['joint']['0']<2:return False
    u,v=g['axes']
    if not .37<np.linalg.norm(u)/np.linalg.norm(v)<1.05:return False
    chip=dl.axes_read(image,g,(1.39,1.50))
    if chip is None:return False
    gray=cv2.resize(cv2.cvtColor(chip,cv2.COLOR_BGR2GRAY),(52,54),interpolation=cv2.INTER_CUBIC)
    if np.median(gray)<106:gray=255-gray
    low,high=np.percentile(gray,[6,88])
    if high-low<19:return False
    angle=np.linspace(0,2*np.pi,44,endpoint=False)
    rays=np.stack([np.cos(angle),np.sin(angle)],axis=1)
    offsets=np.array([.16,.30,.67,.80,.96,1.07,1.34,1.48])
    for phi in (-.19,0.,.19):
        outer=(rays@[ [1.,phi],[-phi,1.] ])*np.array([16.4,16.2])
        pts=np.array([26,27])+offsets[:,None,None]*outer
        intens=dl.sample(gray,pts).astype(float)
        line=np.min(intens[2:6],axis=0)
        middle=np.mean(intens[:2],axis=0)
        edge=np.max(intens[6:],axis=0)
        inside=(middle-line)/(high-low)
        outside=(edge-line)/(high-low)
        active=(inside>.24)&(outside>.20)
        if active.mean()>.78 and np.median(inside)>.45 and np.median(outside)>.45:return True
    return False


def verify_loops(image,groups):
    for g in groups:
        if g['joint']['0']>=max(3,.60*len(g['group'])) and printed_loop(image,g):
            g['verified_loop']=True
    return groups


def stop_support(result,attempts):
    """Where the pointer covers a tick, check the stop directly on other ray estimates."""
    if not result["graduations"]['near_stop']:return 0
    end=int(result['alpha']>=.5 and result['diagnostics']['position']>.5)
    answer=result['anchors'][-1 if end else 0]
    if answer['direct']<3 or answer['votes']<3:return 0
    count=0
    for views,box,angle,d in attempts:
        if views is result['tile_views']:continue
        g=d.get('optics')or{}
        if (not g.get("stops") or abs(g.get('angle',2)-end)>.03 or
            d.get('shaft',0)<.70 or d.get('cross_support',0)<.36 or d.get('contrast',0)<16):continue
        if not any(m['word']==answer['word']and abs(m['at']-end)<.058 and m['direct']>=2 for m in g['marks']):continue
        if np.linalg.norm(result['tip']-g['tip'])>max(5.,result['ink']['reach']*.08):continue
        stop=dl.geometry(views)['end'if end else 'start'][0]
        if stop[1]<.26:continue
        pt=dl.transform(g['inv'],stop[0])
        if np.linalg.norm(pt-g['tip'])>max(3.,.052*result['ink']['reach']):continue
        count+=1
    return count
