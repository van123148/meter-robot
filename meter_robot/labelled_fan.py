"""Cross-check a fan using repeated physical intersections on the dial glass.

Interior estimates require numeric labels on both sides, never an inferred
origin. End positions require a printed label and a measured stop.
"""
from itertools import combinations
import numpy as np

from . import panel_scale as ps
from . import panel_words
from . import dial_landmarks as dl
from . import shaft_review as ev


def interval(labels,at):
    """Select a local pair, guarded by a third printed graduation."""
    reliable=[m for m in labels if m["votes"]>=4 and (m["independent"] or m["joint"]>.32)
                and m["score"]>.37]
    options=[]
    for run in combinations(sorted(reliable,key=lambda m:m["at"]),3):
        if len({m["i"] for m in run})!=3:continue
        loc=np.array([m['at']for m in run]);values=np.array([m["value"]for m in run])
        if not loc[0]<at<loc[-1] or not .42<loc[-1]-loc[0]<1.1:continue
        if min(np.diff(loc))<.105 or min(np.diff(values))<=0:continue
        if max(np.diff(values))/min(np.diff(values))>1.06:continue
        if sum(m["independent"] and m["direct"]>=3 for m in run)<2:continue
        if min(m["views"]for m in run)<7 or min(m["votes"]for m in run)<5:continue
        if sum(m["score"]>.86 for m in run)<2:continue
        j=0 if at<loc[1]else 1
        lo,hi=run[j:j+2]
        ratio=(at-lo["at"])/(hi["at"]-lo["at"])
        gap=np.diff(loc)
        if max(gap)>2.25*min(gap):continue
        # A non-linear arc is allowed locally when the shaft lands very
        # near a numbered mark and the other interval is clearly distinct.
        if max(gap)>1.42*min(gap) and .13<ratio<.87:continue
        if any(m["score"]>1.12 and loc[0]<m["at"]<loc[-1] and min(abs(m["at"]-loc))>.062
               for m in labels):continue
        if any(m['joint']>.53 and any(z['i']==m['i'] and z['word']!=m['word'] and
            m['score']>z['score']*1.33 for z in run) for m in labels):continue
        out=lo["value"]+ratio*(hi["value"]-lo["value"])
        options.append((sum(m["score"]for m in run),out,run,[lo,hi],float(ratio)))
    if not options:return
    best=max(options,key=lambda row:row[0])
    span=best[2][-1]['value']-best[2][0]['value']
    if any(abs(row[1]-best[1])>.04*span and row[0]>.74*best[0]for row in options):return
    return best


def stop(labels,at,edge,g,limit):
    """Use a visible terminal mark only if it is supported on this very arc."""
    near=[m for m in labels if abs(m["at"]-edge)<.034 and abs(m["at"]-at)<.046
          and m["joint"]>.195 and m["votes"]>=5 and m["views"]>=5]
    if not near:return
    a=max(near,key=lambda m:m['score'])
    if any(m["value"]!=a["value"]and m['score']>a['score']*.64 for m in near):return
    if np.linalg.norm(a["tick"]-limit)>max(5.,.071*np.linalg.norm(limit)):return
    reference=[z for z in g['marks'] if abs(z["at"]-edge)<.044 and z["value"]==a["value"]]
    if a['joint']<.42 and not reference:return
    step=1 if not edge else -1
    rest=[m for m in labels if abs(m["at"]-edge)>.092 and m["i"]!=a["i"] and
          step*(m["value"]-a["value"])>0 and m['score']>.40 and m['votes']>=3 and
          (m['independent'] or (m['direct']>=2 and m['joint']>.09))]
    options=[]
    for l,r in combinations(rest,2):
        if (r['at']-l['at']<.11 or r['value']<=l['value'] or l["i"]==r["i"] or
                max(abs(l['at']-edge),abs(r['at']-edge))<.46):continue
        pair=sorted([a,l,r],key=lambda m:m["at"])
        pitch=np.diff([m['value']for m in pair])
        spacing=np.diff([m['at']for m in pair])
        if np.ptp(pitch)>max(pitch)*.035:
            if (a["joint"]<.44 or max(l["score"],r["score"])<.95 or
                abs(pitch[0]/sum(pitch)-spacing[0]/sum(spacing))>.065):continue
        if min(spacing)<.11 or not reference and min(l['score'],r['score'])<.46:continue
        if a["joint"]<.39 and (min(l['score'],r['score'])<.71 or min(l["direct"],r["direct"])<2):continue
        if l['direct']<2 and r['direct']<2:continue
        strength=sum(m["score"]for m in pair)+min(spacing)
        options.append((strength,float(a["value"]),pair,pair[-2:] if edge else pair[:2],float(edge)))
    if not options:return
    return max(options,key=lambda q:q[0])


def solve(image,attempts,groups,prior,folder,expired,debug=None):
    if (expired()or not prior.get("_panel_proposal")or prior.get("value")is not None
         or not groups or not attempts):return
    valid=[]
    for v,box,angle,d in attempts:
        g=d.get('optics')or{}
        if (not g.get('stops') or d.get('fail')not in (None,'labels')or d.get('tip_votes',0)<3
                or abs(angle)>34 or d['contrast']<22 or not 44<d['sweep']<149 or d['shaft']<.55
                or d['runner']>.78 or d['cross_support']<.23):continue
        valid.append((v,box,angle,d,g))
    if len(valid)<2:return
    caption=ps.captions(image,groups,prior["bbox"],folder,expired)
    if caption:
        unit,mult,active=caption
        if mult is not None:return
    else:
        unit=panel_words.visual_caption(image,prior["bbox"],folder,expired)
        # Unrecognized letters are not assumed to be A or V.
        if any(s and s["word"].startswith('x') and s['score']>.56 for g in groups for s in g.get("caption_pair",())):return
        active=groups
    if expired():return
    ps.covered_print.identify(image,active,folder,expired)
    agree=[]
    for v,box,rot,d,g in valid:
        if expired():return
        known=dl.geometry(v)
        arc,mask=dl.field(v)
        axis=dl._shaft_axis(v[0]['patch'],mask,arc,known,{})
        if not axis:continue
        system=dl._arc_system(arc,known,*axis,{})
        if not system:continue
        ctr,angle,target,sweep=system
        labels=ps.labels_for(v,active,angle,ctr,arc,image)
        if len(labels)<3:continue
        q={k:g[k]for k in ('origin','tip','start_of_visible','inv')}
        ev.shaft_colors(image,q)
        ink=q["ink"]
        length=np.linalg.norm(q["tip"]-q["start_of_visible"])
        radius=ink["reach"]
        if length<max(12.,.16*radius)or ink["connected"]<.78 or ink['visible']<.91:continue
        edge=round(target)
        endpoint=edge in (0,1)and abs(target-edge)<.018
        if endpoint:
            z=known['end' if edge else 'start'][0]
            if z[2]<3 or z[1]<.28:continue
            miss=np.linalg.norm(dl.transform(g['inv'],z[0])-g["tip"])
            if miss>max(2.2,.045*radius):continue
            row=stop(labels,target,edge,g,z[0])
        else:
            if (not unit or not .075<target<.926 or d['shaft']<.88 or d['runner']>.24
                or d['cross_support']<.52 or length<.47*radius or ink['connected']<.85):continue
            row=interval(labels,target)
            miss=None
        if row is None:continue
        score,out,anchors,near,ratio=row
        if not unit and (min(m['joint']for m in anchors)<.64 or min(m["votes"]for m in anchors)<5):continue
        if d['runner']>.31 and (not endpoint or ink['colored']<.26 or min(m["joint"]for m in anchors)<.75):continue
        if not endpoint and (min(z["votes"]for z in near)<6 or sum(m["score"]for m in anchors)<2.93):continue
        span=anchors[-1]["value"]-anchors[0]["value"]
        quality=score*(.65+.35*d['shaft'])*(.88+.12*min(length/radius,1))
        q.update(value=float(out),span=span,anchors=anchors,near=near,alpha=ratio,support=len(anchors),
            method='repeated_terminal_contact'if endpoint else "repeated_bracket_contact",
            physical_unit=unit,tile_views=v,diagnostics=d,rotation=rot,box=box,quality=quality,
            score=score,dispersion=0.,direct=sum(a['direct']>=2 for a in anchors),
            strength=quality,other_visible_shaft=False,passed=True,consensus=True,
            endpoint_alignment=dict(position=float(target),distance_px=None if miss is None else round(float(miss),2),
                measured_edge=edge if endpoint else None,bracket=[m['word']for m in near],
                verified_texts=sum(a['independent'] for a in anchors)))
        if debug is not None:debug.append((round(float(out),3),[m['word']for m in anchors],round(float(d['shaft']),2)))
        agree.append(q)
    if len(agree)<2:return
    best=max(agree,key=lambda z:z["quality"])
    if any(q["method"]!=best["method"] or abs(q["value"]-best["value"])>.046*best["span"]or
           np.linalg.norm(q['tip']-best['tip'])>max(3.5,.06*best["ink"]["reach"]) for q in agree):return
    if len({tuple(np.round(q['box'],5))for q in agree})<2:return
    if best['method']=='repeated_bracket_contact' and len(agree)<3:return
    if best["direct"]<2 and (len(agree)<2 or best['ink']['connected']<.94 or not unit):return
    mid=float(np.median([q['value'] for q in agree]))
    best=min(agree,key=lambda q:(abs(q['value']-mid),-q["quality"]))
    best['corroboration']=len(agree)-1
    best['endpoint_alignment'].update(views=len(agree),value_span=[min(q['value'] for q in agree),
                                                              max(q['value'] for q in agree)])
    return best
