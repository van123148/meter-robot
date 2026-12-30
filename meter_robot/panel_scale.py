"""Cross-view reading of a labelled tick under the shaft on a panel meter.

There is deliberately no default origin, unit or multiplier. A proposed
anchor must occur in the image. Other labels check its value and position;
they cannot manufacture an unseen one. A scale carrying a written factor
must pass both caption readers and an associated-unit check.
"""
import math
import re

import cv2
import numpy as np

from . import covered_print
from . import dial_landmarks as dl
from . import panel_lettering as lt
from . import shaft_review as ev
from . import small_scale as ss

HEAD="panel_reader.torchscript"
NUMBER=re.compile(r'-?(?:0|[1-9]\d{0,3})(?:\.\d{1,2})?')
UNIT={"Volts":"V","VOLT":"V","VOLTS":"V","VOLTMETER":"V","VOLTAGE":"V",
      "Amps":"A","AMP":"A","AMPS":"A","AMMETER":"A","AMPERES":"A","CURRENT":"A",
      "mAmps":"mA","mVolts":"mV","kVolts":"kV","kAmps":"kA"}

def ellipse_witness(image,z):
    """Require an actual character loop. A crossing hairline cannot close the loop."""
    u,v=z["axes"]
    w,h=np.linalg.norm(z["axes"],axis=1)
    if not 4<h<125 or not .40<w/h<1.4:return False
    mat=np.column_stack([u/60,v/60,z["xy"]-u-v])
    chip=cv2.warpAffine(image,mat,(120,120),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_CUBIC)
    gray=cv2.cvtColor(chip,cv2.COLOR_BGR2GRAY)
    lo,hi=np.percentile(gray[31:90,31:90],[9,91])
    if hi-lo<26:return False
    if np.median(gray)<(lo+hi)*.5:gray=255-gray;lo,hi=255-hi,255-lo
    closed=0
    for fraction in (.34,.48,.62,.74):
        binary=np.uint8(gray<lo+(hi-lo)*fraction)
        contours,hierarchy=cv2.findContours(binary,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:continue
        for j,c in enumerate(contours):
            if hierarchy[0,j,3]<0:continue
            x,y,width,height=cv2.boundingRect(c)
            area=cv2.contourArea(c)
            if (not 11<width<46 or not 18<height<52 or not .29<width/height<1.2
                or not .54<area/(width*height)<.94 or abs(x+.5*width-60)>16
                or abs(y+.5*height-60)>13):continue
            outer=contours[hierarchy[0,j,3]]
            bx,by,bw,bh=cv2.boundingRect(outer)
            if bw>82 or bh>90 or bw<width+5 or bh<height+5:continue
            if np.mean(gray[y+height//3:y+2*height//3,x+width//3:x+2*width//3])<lo+.68*(hi-lo):continue
            closed+=1
            break
    return closed>=2

def captions(image,groups,box,folder,expired):
    """Pool only tokens inside this glass. Never use an adjacent instrument's range."""
    wh=np.asarray(image.shape[1::-1],float)
    left=np.array(box[:2])*wh
    size=np.asarray(box[2:])*wh-left
    active=[z for z in groups if len(z['group'])>=5 and
            np.all(abs((z['xy']-left)/size-.5)<.52)][:36]
    if not active:return
    short=lt.inspect_many(image,active,folder,expired)
    long=lt.inspect_many(image,active,folder,expired,True)
    if not short or not long or expired():return
    candidates=[];factors=[]
    for index,(g,s,e)in enumerate(zip(active,short,long)):
        g["caption_pair"]=(s,e)
        n=len(g["group"])
        if not s or not e:continue
        if s["word"].startswith("x")or e["word"].startswith("x"):
            if max(s["score"],e["score"])>.52 and np.all(abs((g['xy']-left)/size-.5)<.42):
                factors.append((g,s,e))
            continue
        direct=UNIT.get(s["word"],s["word"])
        if (direct not in ('V','A','mA','mV','kV','kA','µA','µV') or UNIT.get(e["word"],e["word"])!=direct
            or min(s['hits'],e['hits'])<5 or min(s["score"],e["score"])<.42 or
            max(s['score'],e['score'])<.78 or np.any(abs((g['xy']-left)/size-.5)>(.415 if min(s['score'],e['score'])>.915 else .34))):continue
        u,v=g['axes']
        w,h=np.linalg.norm(g['axes'],axis=1)
        if not (max(4,.035*max(size))<h<.29*max(size) and .31<w/h<5):continue
        spelled=s["word"]in UNIT and e["word"]in UNIT
        if direct in ('A','V') and not spelled:
            if any(g["joint"][pre+direct]>1.3 or g["mass"][pre+direct]>.44 for pre in ('k','m','M','µ','μ','n')):continue
            xx,yy=ss.unit_neighbour(image,g)
            if (xx>.26 or yy>.25)and not (
                min(s['score'],e['score'])>.95 and g['joint'][direct]>12 and
                border_shadow(image,g)):continue
            if any(z is not g and abs((z['xy']-g['xy'])@v/h)<.42*h and
                  .38*h< (g['xy']-z['xy'])@u/w <1.85*h and
                  (sum(z['mass'].values())>.37*len(z['group'])or
                   any(z["joint"][pre+direct]>1 for pre in ('k','m','M','µ','μ','n')))for z in active):continue
        if not spelled and (max(g["mass"][direct],g["joint"][direct])<.31*n or
                max(g["mass"][direct],g["joint"][direct])<4.5):continue
        half=(np.abs(u)+np.abs(v))*.55
        rect=np.clip(np.r_[g["xy"]-half,g['xy']+half]/np.tile(wh,2),0,1).tolist()
        candidates.append((direct,rect,dict(primary=s,check=e,views=n),g,spelled))
    if len({item[0]for item in candidates})!=1:return
    unit,bounds,detail,legend,spelled=max(candidates,key=lambda t:(t[4],t[2]["primary"]["score"]))
    multiplier=None
    if factors:
        if len(factors)!=1:return
        g,s,e=factors[0];value=s['word']
        if (not spelled or value!=e['word'] or not value.startswith('x') or
            min(s['hits'],e['hits'])<5 or max(s['score'],e['score'])<.84 or min(s['score'],e['score'])<.49):return
        u,v=legend['axes'];step=g["xy"]-legend["xy"];height=np.linalg.norm(v)
        if not (.78<step@v/(height*height)<2.88 and abs(step@u/np.linalg.norm(u))<1.38*height
                and abs(g['axes'][0][1])<.38*np.linalg.norm(g['axes'][0])):return
        multiplier=float(value[1:])
        if not math.isfinite(multiplier)or multiplier<=0:return
        detail.update(factor_text=value,factor_readers=[s,e],factor_center=(g['xy']/wh).tolist())
    return (unit,bounds,detail),multiplier,active

def values(z,image):
    """Retain plausible OCR alternatives with independent optical support."""
    n=len(z["group"])
    s,e=z.get("caption_pair")or (None,None)
    words=set(z["joint"])|set(z["mass"])
    for t in sorted(words):
        if not NUMBER.fullmatch(t)or len(t)>5:continue
        joint=z["joint"][t]/n
        micro=z["mass"][t]/n
        direct=z["direct"][t]/n
        if joint<.071 and micro<.22:continue
        occluded=z.get('occlusion_reader')or{}
        printed=occluded.get("word")==t and occluded["score"]>.57 and occluded["hits"]>=6 and occluded["strong"]>=3
        if max(z["joint"][t],z["mass"][t])<(1.55 if printed else 2.25):continue
        votes=sum(a.get("text")==t for a in z["group"])
        label=max([p["score"]for p in (s,e)if p and p['word']==t]+[0.])
        loop=False
        if t=='0' and joint>.13 and joint<.48 and max(micro,label)<.45:
            if 'loop_shape' not in z:z['loop_shape']=ellipse_witness(image,z)
            loop=z['loop_shape']
        direct_votes=sum(any(a==t and v>.62 for a,v in p.get('direct',()))or
                        any(a==t and v>.61 for a,v in p.get('micro',()))for p in z['group'])
        evidence=joint+.82*micro+.26*direct+.43*label+.41*loop
        supported=(joint>.42 or loop or (joint>.17 and max(micro,label)>.23)or
                   (joint>.077 and micro>.115 and label>.29)or micro>.51)
        if votes<3 and micro<.28 and not (printed and votes>=2):continue
        yield dict(word=t,value=float(t),votes=int(votes),direct=int(direct_votes),views=n,
                   score=round(float(evidence),5),caption_score=round(float(label),3),
                   occluded=occluded,independent=bool(supported),closed=bool(loop),joint=round(float(joint),3))

def labels_for(views,groups,angle,origin,arc,image):
    inv=cv2.invertAffineTransform(views[0]['inv'])
    labels=[]
    for i,z in enumerate(groups):
        marks=[p for p in z["group"]if p["kind"]=="numeral" and "tick"in p]
        if len(marks)<4:continue
        if len(z['group'])<8:
            proof=z.get('occlusion_reader')or{}
            if (proof.get("score",0)<.60 or proof.get('hits',0)<6
                or z["joint"][proof["word"]]<.45*len(z["group"])):continue
        if any(s and s['word'] in ('V','A','mA','mV','kV') and s['score']>.62 for s in z.get("caption_pair",())):continue
        xy=dl.transform(inv,z["xy"])
        tick=dl.transform(inv,dl.blend(marks,'tick'))
        x,y=np.rint(tick).astype(int)
        if not (1<x<319 and 1<y<319 and arc[max(0,y-5):y+6,max(0,x-5):x+6].max()>.52):continue
        radius=np.linalg.norm(tick-origin)
        if radius<22 or not .68<np.linalg.norm(xy-origin)/radius<1.45:continue
        at=float(angle(tick))
        if not -.059<at<1.06 or abs(float(angle(xy))-at)>.058:continue
        if 'candidates'not in z:z['candidates']=list(values(z,image))
        for v in z["candidates"]:
            labels.append(dict(v,xy=xy,tick=tick,i=i,at=at))
    return sorted(labels,key=lambda m:m['at'])


def anchor_chain(labels,position,end):
    """Match visible texts to the measured arc. Do not extrapolate to its origin."""
    winners=[]
    for target in labels:
        if abs(target["at"]-position)>(.052 if end is not None else .022):continue
        if end is not None and abs(target["at"]-end)>.034:continue
        if end is None and not target["independent"]:continue
        if end is not None and not target['independent'] and target['joint']<.095:continue
        for other in labels:
            delta=other["at"]-target["at"]
            if abs(delta)<.42 or not other['independent']or other['score']<.48:continue
            slope=(other['value']-target['value'])/delta
            if not 0<slope<1e7:continue
            candidates=[target,other]
            gaps=[]
            for mid in sorted(labels,key=lambda a:-a['score']):
                if any(abs(m['at']-mid['at'])<.105 or m['i']==mid['i'] for m in candidates):continue
                if mid['score']<.084 or mid['votes']<3:continue
                err=abs((mid['value']-target['value'])/slope+target['at']-mid['at'])
                if err>.062:continue
                if any((mid["at"]-m["at"])*(mid["value"]-m["value"])<=0 for m in candidates):continue
                candidates.append(mid);gaps.append(err)
            if len(candidates)<3:continue
            chosen=sorted(candidates,key=lambda m:m["at"])
            if (chosen[-1]["at"]-chosen[0]["at"]<.46 or
                max(np.diff([m["at"]for m in chosen]))>.72 or
                len({m['i']for m in chosen})!=len(chosen)):continue
            # Weak print requires a third *other* labelled tick with a coherent pitch.
            if not target['independent']:
                if len(chosen)<4 or any(m['joint']<.21 for m in chosen if m is not target):continue
                if max(abs(np.diff([m["value"]for m in chosen],2)))>slope*.029:continue
            if len(chosen)==3 and (min(target['score'],other['score'])<.49 or
                                   max(target['score'],other['score'])<.87):continue
            if sum(bool(m['independent'])for m in chosen)<2:continue
            if any(m["score"]>1.30 and m['joint']>.46 and
                   (chosen[0]["at"]-.018<m["at"]<chosen[-1]["at"]+.018)
                   and all(m["i"]!=q["i"] for q in chosen)for m in labels):continue
            # Take a nearby measured label only. If the target lies on the
            # edge of a range, never extend the observed interval past it.
            i=next(j for j,q in enumerate(chosen)if q is target)
            if end==0 and i!=0 or end==1 and i!=len(chosen)-1:continue
            left=min(len(chosen)-2,max(0,i-(position<target["at"])))
            lo,hi=chosen[left:left+2]
            alpha=float(np.clip((position-lo['at'])/(hi["at"]-lo["at"]),0,1))
            if end is not None:alpha=float(end)
            value=lo['value']+alpha*(hi["value"]-lo["value"])
            span=chosen[-1]["value"]-chosen[0]["value"]
            if span<=0:continue
            strength=sum(.25+min(1.3,m['score'])+.14*m['independent']for m in chosen)-3*max(gaps)
            winners.append(dict(value=value,span=span,alpha=alpha,score=strength,anchors=chosen,
                 near=[lo,hi],direct=sum(m['direct']>=2 for m in chosen),dispersion=max(gaps),
                 support=len(chosen),witness=target))
    if not winners:return
    best=max(winners,key=lambda q:q['score'])
    if any(z['score']>.79*best['score']and abs(z['value']-best['value'])>.018*best['span']
           for z in winners):return
    return best

def at_tick(image,attempts,groups,prior,folder,expired,debug=None):
    if prior.get('value')is not None or not prior.get('_panel_proposal') or expired():return
    proposals=[]
    for v,box,rotation,d in attempts:
        g=d.get("optics")or{}
        if (not g.get('stops') or d.get('fail') not in (None,"labels") or abs(rotation)>35
            or d.get('tip_votes',0)<3 or not 46<d['sweep']<144 or d['shaft']<.77 or
            d['cross_support']<.42 or d['contrast']<13 or d['runner']>.34 or not -.046<d['position']<1.03):continue
        end=round(d['position'])if abs(d['position']-round(d['position']))<.046 else None
        if end is not None and 0<d['position']<1 and abs(d['position']-end)>.015:continue
        t=dl.geometry(v)
        if min(t['start'][0][2],t['end'][0][2])<3:continue
        if min(t['start'][0][1],t['end'][0][1])<.19:continue
        proposals.append((v,box,rotation,d,g,end,t))
    if len(proposals)<2:return
    observed=captions(image,groups,prior["bbox"],folder,expired)
    if not observed or expired():return
    unit,multiplier,active=observed
    covered_print.identify(image,active,folder,expired)
    result=[]
    for views,box,rot,d,g,end,known in proposals:
        if expired():return
        arc,mask=dl.field(views)
        axis=dl._shaft_axis(views[0]["patch"],mask,arc,known,{})
        if not axis:continue
        geometry=dl._arc_system(arc,known,*axis,{})
        if not geometry:continue
        ctr,angle,target,sweep=geometry
        labels=labels_for(views,active,angle,ctr,arc,image)
        # A thick shaft dividing a printed loop can look like an 8.
        # Never create a 0 where it was not already read by the dial head.
        if end is not None and abs(target-end)<.012 and d['shaft']>.89:
            from . import stroke_split
            for m in labels:
                if (m['word']!='0' or abs(m['at']-target)>.02 or m['joint']<.63 or
                        m['votes']<7 or (m.get('occluded')or{}).get('word')!='8'):continue
                obs=stroke_split.check(image,active[m['i']],g['tip'],g['start_of_visible'],folder,expired)
                if obs:
                    m.update(occluded=obs,independent=True,closed=True)
        q=anchor_chain(labels,float(target),end)
        if q is None:q=touched_print(labels,float(target),end)
        if q is None:q=behind_mark(labels,float(target),end,known,ctr,angle)
        if q is None:q=compressed_label_run(labels,float(target),end)
        if debug is not None:debug.append((d['position'],end,labels,q))
        if q is None:continue
        witness=q['witness']
        if end is not None:
            tick=known['start' if end==0 else 'end'][0][0]
            if np.linalg.norm(tick-witness['tick'])>max(6,.068*np.linalg.norm(tick-ctr)):continue
        else:
            tick=witness["tick"]
        px=dl.transform(g['inv'],tick)
        miss=float(np.linalg.norm(px-g['tip']))
        radius=float(np.linalg.norm(g['tip']-g['origin']))
        if miss>max(3.3,.052*radius):continue
        q.update({k:g[k]for k in ('origin','tip','start_of_visible','inv')})
        q.update(tile_views=views,box=box,rotation=rot,diagnostics=d,
                 method="shaft_on_labelled_tick",physical_unit=unit,printed_factor=multiplier,
                 other_visible_shaft=False,passed=True,consensus=True,
                 endpoint_alignment=dict(position=float(target),printed=witness["value"],label_position=witness["at"],
                   distance_px=round(miss,3),visible_stop=end,closed_stroke=witness['closed'],
                   verified_texts=sum(bool(m['independent']) for m in q['anchors'])))
        if q.get('blank_arc'):q["endpoint_alignment"]["blank_arc"]=q['blank_arc']
        if q.get("contact_only"):
            q["endpoint_alignment"].update(contact_only=True,contact_ocr=q["contact_ocr"],
                observed_spacing=q["observed_spacing"])
        ev.shaft_colors(image,q)
        if q["ink"]["connected"]<.61 or q["ink"]["visible"]<.93:continue
        length=np.linalg.norm(q['tip']-q['start_of_visible'])
        if length<max(17.,.157*radius):continue
        # A shortened window requires the pivot, visible segment and observed tip to line up.
        if length<.35*radius:
            offsets=(q['start_of_visible']-q['tip'])@dl.ortho(dl.direction(q['origin']-q['tip']))
            if abs(offsets)>max(4.,.049*radius) or d['shaft']<.88:continue
        q['quality']=q['score']*(.7+.3*q['ink']['connected'])*d['shaft']/(1+miss/max(3.,.06*radius))
        result.append(q)
    if len(result)<2:return
    best=max(result,key=lambda q:q['quality'])
    if any(q['witness']['value']!=best['witness']['value'] or
           abs(q["value"]-best["value"])>.029*best["span"]or
           np.linalg.norm(q['tip']-best['tip'])>max(4.,best['ink']['reach']*.059)
           for q in result):return
    if (len({tuple(np.round(q['box'],5))for q in result})<2 and
        (len({id(q["tile_views"])for q in result})<2 or min(q['support']for q in result)<4 or
         min(q['diagnostics']['shaft']for q in result)<.93 or min(q['ink']['connected']for q in result)<.92)):
        return
    best["strength"]=best["quality"]
    best["corroboration"]=len(result)-1
    best['endpoint_alignment']['views']=len(result)
    return best


def touched_print(labels, position, end):
    """Read what the tip physically touches on an irregular scale.

    Check other marks for order. Distances between successive ticks need
    not be equal. No regression to a hypothetical first/last scale label.
    """
    if end is None or abs(position-end)>.031:return
    options=[]
    for here in labels:
        if abs(here["at"]-end)>.037 or abs(here["at"]-position)>.05:continue
        read=here.get("occluded")or {}
        verified=(read.get('word')==here['word'] and read["hits"]>=6 and
                  read["score"]>=.57 and read["strong"]>=3)
        if not verified and (not here["independent"] or here["joint"]<.45):continue
        if (not verified and read.get('word')not in (None,"?") and read["score"]>.64):continue
        if verified and (here["joint"]<.085 or here['votes']<2):continue
        if not verified and here["votes"]<5:continue
        if any(z['i']==here['i'] and z['value']!=here['value']and z['joint']>max(.55,1.85*here['joint'])
               and (not verified or read['score']<.78) for z in labels):continue
        rest=sorted([z for z in labels if z['i']!=here['i']and z['independent'] and z['score']>=.42
                and abs(z['at']-end)>.074 and (here['value']-z['value'])*(here['at']-z['at'])>0],
                key=lambda m:-m['score'])
        selected=[dict(here,independent=True)]
        for z in rest:
            if any(z['i']==y['i']or abs(y['at']-z['at'])<.066 or
                 (y['at']-z['at'])*(y['value']-z['value'])<=0 for y in selected):continue
            selected.append(z)
        if len(selected)<3:continue
        ordered=sorted(selected,key=lambda m:m["at"])
        span=ordered[-1]["value"]-ordered[0]["value"]
        if span<=0 or ordered[-1]["at"]-ordered[0]["at"]<.52:continue
        if any(z["score"]>1.32 and z["joint"]>.52 and
               all(z["i"]!=y["i"]and abs(z["at"]-y["at"])>.06 for y in ordered)
               and ordered[0]["at"]<=z["at"]<=ordered[-1]["at"] for z in labels):continue
        deltas=np.diff([z["value"] for z in ordered])
        pitch_agrees=max(abs(deltas-np.median(deltas)))/span<.008
        if len(ordered)==3:
            if min(z["score"] for z in selected[1:])<.85:
                if (not verified or read["score"]<.69 or read["strong"]<5 or
                    max(z['score']for z in selected[1:])<1.5 or abs(position-end)>.005 or
                    min(z['score']for z in selected[1:])<.42):continue
            if not pitch_agrees and not verified:continue
            if (not verified and (here['joint']<.52 or min(z['joint']for z in selected[1:])<.64)):continue
        if not verified and here["score"]<.84 and not pitch_agrees and len(ordered)<4:continue
        if any(z['i']==here['i']and z['value']!=here['value']and z['score']>here['score']*.52
                for z in labels) and not pitch_agrees and (not verified or read['score']<.76):continue
        score=sum(.28+min(1.5,z["score"])for z in ordered)+.6*verified+.4*pitch_agrees
        options.append(dict(value=here['value'],span=span,alpha=float(end),score=score,
                anchors=ordered,near=ordered[-2:] if end else ordered[:2],
                direct=sum(z["direct"]>=2 for z in ordered),dispersion=0.,support=len(ordered),
                witness=selected[0],contact_only=True,contact_ocr=read,observed_spacing=np.round(np.diff([z['at']for z in ordered]),4).tolist()))
    if not options:return
    best=max(options,key=lambda z:z["score"])
    if any(z["value"]!=best["value"]and z["score"]>=best["score"]*.84 for z in options):return
    return best


def conflict_near_stop(q):
    """An end label at odds with three regular *values* may be crossed by the shaft."""
    if not q or q.get("corroboration",0)>1 or q.get("packed") or q.get("centre_zero"):return False
    labels=q.get("anchors")or[]
    if len(labels)<5:return False
    numbers=np.array([m["value"]for m in labels])
    if not np.all(np.diff(numbers)>0):return False
    for oriented in (numbers,numbers[::-1]):
        pitch=np.diff(oriented)
        if (abs(q["value"]-oriented[0])<.16*abs(pitch[0]) and
            np.ptp(pitch[1:])<.02*abs(pitch[1]) and abs(pitch[0]-pitch[1])>.07*abs(pitch[1])):
            return True
    return False


def accept_revision(q,new):
    if not new:return False
    if not q:return True
    check=new.get("endpoint_alignment")or{}
    if (not conflict_near_stop(q) or check.get("views",0)<2 or
        check.get("visible_stop")is None or new["direct"]<3 or
        new["ink"]["connected"]<.81 or new["diagnostics"]["shaft"]<.88 or
        np.linalg.norm(q['tip']-new['tip'])>.065*new['ink']['reach']):return False
    original={z['value']for z in q["anchors"]}
    values=[z["value"]for z in new["anchors"]]
    return len(original.intersection(values))>=4 and np.ptp(np.diff(values))<.004*new["span"]


def behind_mark(labels,position,end,known,ctr,angle):
    """A label may be offset inward so a resting needle doesn't cover its ink.

    Accept only beyond the last readable mark, with the actual stop visible
    and a verified label within one character of that stop. Never interpolate
    across the blank mechanical arc.
    """
    if end is None or abs(position-end)>.009:return
    outside=known['start' if end==0 else 'end'][0][0]
    for item in labels:
        if not .036<abs(item['at']-end)<.083 or item['joint']<.75 or item['score']<1.7:continue
        check=item.get("occluded")or {}
        if check.get("word")!=item["word"] or check.get("score",0)<.87:continue
        if any(abs(z['at']-end)<abs(item['at']-end)-.009 and z['joint']>.10 for z in labels):continue
        reach=np.linalg.norm(outside-ctr)
        if np.linalg.norm(outside-item['tick'])>.147*reach:continue
        original=item['tick']
        candidate=dict(item,at=float(angle(outside)),tick=outside)
        fitted=touched_print([candidate]+[z for z in labels if z['i']!=item['i']],position,end)
        if fitted and len(fitted["anchors"])>=4 and fitted["witness"]["word"]==item["word"]:
            fitted["blank_arc"]=dict(first_print=float(item['at']),mechanical_stop=float(angle(outside)),
                        print_offset=round(float(np.linalg.norm(outside-original)/reach),4))
            return fitted


def border_shadow(image,z):
    """Distinguish a long glass-edge shadow from a compact left-hand SI prefix."""
    u,v=z['axes']
    w,h=np.linalg.norm(z['axes'],axis=1)
    if h<11 or not .36<w/h<1.22:return False
    dx=np.linspace(-1.46,-.16,80)
    dy=np.linspace(-.98,.98,100)
    grid=z['xy']+(dx[None,:,None]*h-.5*w)*(u/w)+dy[:,None,None]*v
    pred=dl.sample(image,grid).astype('f').mean(axis=2)
    lo,hi=np.percentile(pred,[13,92])
    if hi-lo<25:return False
    # A side wall is a single continuous dark area connected to the left.
    for fraction in (.32,.53,.67):
        shade=pred<lo+(hi-lo)*fraction
        boundary=shade.shape[1]-np.argmax(shade[:,::-1],axis=1)
        boundary[~shade.any(1)]=0
        line=np.polyfit(dy,boundary,1)
        if (np.percentile(abs(boundary-np.polyval(line,dy)),94)>4.5 or
            np.percentile(boundary,98)>76 or
            shade[:,:6].mean()<.90 or shade[:,-4:].mean()>.025 or
            np.mean(np.sum(np.diff(shade.astype(int),axis=1)!=0,1)>1)>.10):
            return False
    return True


def compressed_label_run(labels,position,end):
    if end is None or abs(position-end)>.016:return
    signed=1 if end==0 else -1
    order=sorted(labels,key=lambda m: signed*m['at'])
    strong=[m for m in order if m["joint"]>=.34 and m["votes"]>=4 and m["views"]>=10]
    if len(strong)<5:return
    start=strong[0]
    if (abs(start['at']-end)>.02 or start['joint']<.5 or
        sum(m['independent']for m in strong)<3 or not start['independent']):return
    if any(z['i']==start['i']and z['joint']>.24 and z['word']!=start['word']for z in labels):return
    x=np.array([m["at"]for m in strong]);m=np.array([z["value"]for z in strong])
    if (np.min(signed*np.diff(x))<.072 or np.ptp(x)<.85 or min(signed*np.diff(m))<=0 or
        np.ptp(np.diff(m[1:]))>1.e-6*np.ptp(m) or
        not .96<((m[1]-m[0])/(m[2]-m[1]))<4.05):return
    # For contact only, the compressed region is not interpolated.
    updated=[dict(z,independent=True)if z['joint']>.35 and z["views"]>=15 else z for z in strong]
    q=touched_print(updated,position,end)
    if q:q['run_check']=True
    return q
