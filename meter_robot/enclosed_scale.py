"""Read panel scales in their physical coordinate system, independent of text orientation."""
import numpy as np

from . import dial_landmarks as dl, numeral_check as recheck, shaft_review as ev


def reversed_print(image,attempts,reader,folder,device,expired,prior):
    """For lower arcs rotate the characters alone. Do not flip the shaft or the arc."""
    from . import field_review as fr
    if not (folder/fr.NUMBER).is_file() or not reader:return
    options=[]
    for views,b,angle,d in attempts:
        if expired():return
        geom=d.get('optics')or{}
        if (len(d.get('marks',[]))<3 or d.get('shaft',0)<.51 or d.get('cross_support',0)<.345
            or d.get('sweep',0)>152 or not geom or not geom.get("stops")):continue
        x,y=geom["tip"]-geom["origin"]
        if y<=abs(x)*.77:continue
        axis=recheck.opposite_text(views)
        # The old transcription is in the wrong orientation. Discard all its
        # OCR votes before obtaining the new native-resolution crops.
        for view in axis:
            for p in view["items"]:
                if "axes" in p:p.pop("direct",None)
        dl.read_tokens(image,axis,reader)
        net=dl.load(folder/fr.NUMBER,device)
        checked,confirm=recheck.validated(net,image,axis,device,expired)
        words={e['text']for e in confirm if e["votes"]>=4 and e["confidence"]>=.77}
        if len(words)<3:continue
        state={}
        q=dl.solve(checked,state,image)
        if not q or not fr.checked_hypothesis(q,state):continue
        marks=q['anchors']
        if (q['direct']<3 or len(marks)<4 or q['dispersion']>.23 or marks[0]['value']<=marks[-1]['value']
            or sum(m['word']in words for m in marks)<3 or
            sum(m["direct"]>=2 and m["views"]>=2 for m in marks)<3):continue
        # Require at least three right-side-up legends on the instrument,
        # so that an upside-down camera doesn't interchange A and V.
        if sum(m["word"]in words and m["word"]not in ('0','8')for m in marks)<2:continue
        q.update(box=b,rotation=angle,diagnostics=state,inv=views[0]['inv'],tile_views=axis,
                 passed=True,inverted_print=True,ocr_checks=confirm)
        ev.shaft_colors(image,q)
        if q["ink"]["connected"]>=.46:options.append(q)
    result=ev.select(options,prior)
    if not result or result['corroboration']<1 or result["strength"]<4.4:return
    return result


def touching_stop(image,attempts,prior,expired):
    """An endpoint legend may be offset from the first stroke by its bearing.

    Use the observed stop angle only if two independent measurements place
    the tip on it. Do not extrapolate a zero hidden outside the printed range.
    """
    from . import field_review as fr
    options=[]
    for views,b,angle,d in attempts:
        if expired():return
        g=d.get('optics')or{}
        if (not g or not g.get('stops') or d.get("fail")!="labels" or d['shaft']<.60 or d['cross_support']<.40
            or d["tip_votes"]<3 or d["contrast"]<30 or d["runner"]>.32 or d['sweep']>145):continue
        t=g['angle']
        end=round(t)
        if end not in (0,1)or abs(t-end)>.016:continue
        first=min(g['marks'],key=lambda m:abs(m['at']-end),default=None)
        if not first or first["direct"]<3 or first["score"]<.82 or abs(first['at']-end)>.044:continue
        if not .021<abs(first['at']-t)<.049:continue
        known=dl.geometry(views)
        stops=known["end"if end else "start"]
        if not stops:continue
        stop,prob,count=stops[0]
        if count<3 or prob<.5:continue
        rc=dl.transform(g['inv'],stop)
        radius=np.linalg.norm(g["origin"]-g["tip"])
        if np.linalg.norm(rc-g["tip"])>max(3.,.047*radius):continue
        anchors=[dict(m,at=t,tick=stop)if m is first else m for m in g['marks']]
        hypotheses=dl.hypotheses(anchors,t)
        if not hypotheses:continue
        best=hypotheses[0]
        last=best["anchors"][-1 if end else 0]
        if (last["value"]!=first["value"] or best["direct"]<4 or best["dispersion"]>.15
                or any(z['score']>.81*best['score'] and abs(z['value']-best['value'])>.01*best['span']
                       for z in hypotheses[1:])):continue
        if any(not np.all(np.isfinite(m['tick'])) for m in best["anchors"]):continue
        best.update({k:g[k] for k in ("origin","tip","start_of_visible","inv")})
        best.update(box=b,rotation=angle,diagnostics=d,method="shaft_on_visible_end_tick",tile_views=views,
            quality=best["score"]*(.42+d['cross_support'])*(.72+.28*d['shaft'])*(1-.27*d['runner']),
            endpoint_alignment=dict(position=float(t),printed=float(first["value"]),label_position=float(first["at"]),
             distance_px=float(np.linalg.norm(rc-g['tip'])),views=int(count)))
        best['passed']=fr.checked_hypothesis(best,d)
        ev.shaft_colors(image,best)
        if best["ink"]["connected"]>.76:options.append(best)
    result=ev.select(options,prior)
    if not result or not result["corroboration"] or result["strength"]<4.75:return
    return result
