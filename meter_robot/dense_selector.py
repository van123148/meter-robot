"""A close look at densely printed manual switches.

The selector points to one of two opposite sectors of the ring. Require
repeatable geometry, consistent range order and visible physical evidence
of the side selected. Never infer a unit from the displayed value alone.
"""
import math

import numpy as np

from . import field_review as fr, selector_index, selector_readout as sl
from .dmm_rotary_unit import _detect_bar_and_tip
from .stacked_selector import select_box

WEIGHT = "dense_range.torchscript"


def labels(z):
    return [s for s in z["words"] if s["support"] >= 4 and
            1.05 < s["radial"] < 1.97 and s["heat"]>.29]


def axis(z, bearing):
    return min((sl.angle(z['axis'])+j for j in (0,180)),
               key=lambda a:sl.distance(a,bearing))


def heading(z, angle, symbol):
    return any(s["support"]>=4 and s['symbol_text']==symbol and s["symbol_conf"]>.8 and
               1.34<s["radial"]<2.34 and sl.distance(angle,s['angle'])<29 for s in z["labels"])


def sector(z,prior,p,bar,index=None):
    if not bar or not 1.03<bar[1] or bar[2]<2.9:return
    bearing=math.degrees(bar[0])
    main=axis(z,bearing)
    check=axis(prior,bearing)
    if max(sl.distance(bearing,main),sl.distance(main,check))>5.5:return
    if index and sl.distance(bearing,index['bearing'])>6:return
    group=labels(z)
    old=labels(prior)
    if len(group)<9 or len(old)<7:return
    chosen=[w for w in group if sl.distance(main,w["angle"])<4.6]
    if len(chosen)!=1:return
    best=chosen[0]
    if (best['symbol_text']!='V' or best['support']<6 or best['symbol_conf']<.9 or
        not heading(z,main,'V') or not heading(prior,main,'V')):return
    def direct(w):
        return (w['support']>=5 and w['number_text'].isdigit() and
                w['prefix_text']in ('-','m')and w['symbol_text']=='V'and
                min(w['symbol_conf'],w['prefix_conf'])>.85 and w['number_conf']>.58)
    def scaled(w):return int(w['number_text'])*(.001 if w['prefix_text']=='m' else 1.)
    def sign(w):return (w['angle']-best['angle']+180)%360-180
    def agrees(w):
        return any(sl.distance(t['angle'],w['angle'])<4.5 and direct(t)
                   and scaled(t)==scaled(w)for t in old)
    nearby=[w for w in group if direct(w) and 6<abs(sign(w))<36 and abs(w['radial']-best['radial'])<.20]
    if len(nearby)<2:return
    if direct(best) and agrees(best):
        # A handle highlighted from behind can be reversed. The LCD and
        # both ring estimates must exclude a number at the opposite end.
        if min(best["prefix_conf"],best["number_conf"])<.89:return
        other=[w for w in group+old if sl.distance(w['angle'],main+180)<8.5]
        if not index and (len(other)<2 or any(w['number_text'].isdigit() or w["symbol_text"]!='other'
                        or w["symbol_conf"]<.73 for w in other)):return
        same=[w for w in nearby if agrees(w) and w['prefix_text']==best['prefix_text']]
        if len(same)<2 or not any(min(scaled(w),scaled(best))*10==max(scaled(w),scaled(best))for w in same):return
        smaller=[w for w in same if scaled(w)<scaled(best)]
        larger=[w for w in same if scaled(w)>scaled(best)]
        if smaller and larger and any(sign(s)*sign(l)>0 for s in smaller for l in larger):return
        if not sl.compatible(p,best['number_text'],best['prefix_text'].strip('-'),'V'):return
        num=best["number_text"]
        unit=best["prefix_text"].strip('-')+'V'
        side="two_range_rings"
        proof=[w['number_text'] for w in same]
    else:
        # A leading prefix lies next to a single digit on very dense
        # selectors. Two flanking *printed* ranges must specify the very
        # same decade, and that numeral must occur in the OCR distribution.
        if not index or bar[1]<1.65 or best['prefix_text']!='-' or best['prefix_conf']<.62:return
        pair=[]
        for s in (-1,1):
            near=min((w for w in nearby if sign(w)*s>0),key=lambda w:abs(sign(w)),default=None)
            if not near or near['number_conf']<.86 or abs(sign(near))>20:return
            pair.append(near)
        if not .60<abs(sign(pair[0])/sign(pair[1]))<1.67:return
        lo,hi=sorted(map(scaled,pair))
        if not lo or abs(hi-100*lo)>1e-6 or not all(abs(sign(w))>5 for w in pair):return
        num=str(round(10*lo))
        if abs(10*lo-int(num))>1e-6 or num not in sl.SIZE_CLASSES:return
        prob=best["number"][sl.SIZE_CLASSES.index(num)]
        if prob<.23 or prob<.52*best["number_conf"]:return
        if not sl.compatible(p,num,'','V') or not any(agrees(w) for w in pair):return
        if any(w is not best and 1.<abs(sign(w))<min(abs(sign(q))for q in pair)-1. for w in group):return
        if any(w['number_text'].isdigit() and w["symbol_text"]!='V' and w["symbol_conf"]>.80
               and sl.distance(w['angle'],main)<6 for w in old):return
        side="recess_and_adjacent_ranges"
        proof=[lo,hi]
        unit="V"
    detail=dict(evidence=side,adjacent_ranges=proof,range_number=num,ring_support=best['support'],
          angle_error_deg=round(sl.distance(main,best['angle']),3),bearing=round(bearing,2),
          groove=index,second_direction=round(check,2),inferred_decade=not direct(best))
    return unit,best['xy'],detail


def review(reader,image,p,found):
    file=reader.root/'models'/WEIGHT
    if (reader._over_budget() or not found or not file.is_file() or
        found['weight']<3. or found['r']<33 or len(labels(found))<7 or p.get("unit")
        or p.get("observed_unit") or p.get("unit_conflict") or p.get("active_range")):return
    model=fr.landmarks.load(file,'cpu')
    z=sl.locate(model,image,p,reader._over_budget)
    if z and not reader._over_budget() and any(
            x["symbol_text"]=="Ω" and x["support"]>=5 for x in z["words"]):
        ohmic=resistance_dial(reader,image,p,detected=found)
        if ohmic and ohmic.get("unit"):return ohmic
    if (not z or z["weight"]<4.5 or np.linalg.norm(z['mid']-found['mid'])>.1*z['r']
        or not .88<found['r']/z['r']<1.14 or reader._over_budget()):return
    bar=_detect_bar_and_tip(image,*z['mid'],z['r']/.92)
    if not bar:return
    item=sector(z,found,p,bar,selector_index.groove(image,z,bar))
    if item and not reader._over_budget():
        unit,xy,checks=item
        return fr.publish_unit(p,unit,"paired_rotary_rings",select_box(image,xy,z['r']),checks)



def handle_sector(found,bearing,p):
    """Confirm a manual voltage decade using the labels on both sides."""
    group=labels(found)
    if len(group)<9:return
    def known(w):
        return (w['number_text'].isdigit() and w['symbol_text']=='V' and w["prefix_text"]in ('-','m')
                and w['support']>=6 and w["symbol_conf"]>.85 and w["number_conf"]>.67
                and w["prefix_conf"]>.70)
    centre=[w for w in group if sl.distance(w['angle'],bearing)<4.5 and known(w)]
    if len(centre)!=1:return
    w=centre[0]
    if not sl.compatible(p,w["number_text"],w['prefix_text'].strip('-'),'V'):return
    def scaled(z):
        return int(z['number_text'])*(.001 if z['prefix_text']=='m' else 1.)
    flanks=[];angles=[]
    for sign in [-1,1]:
        options=[z for z in group if 6<sign*((z['angle']-w['angle']+180)%360.-180)<31
                 and abs(z["radial"]-w["radial"])<.18]
        if not options:return
        z=min(options,key=lambda v:sl.distance(v["angle"],w["angle"]))
        if not known(z):return
        flanks.append(scaled(z));angles.append(sl.distance(z['angle'],w['angle']))
    if (max(angles)>1.45*min(angles) or min(flanks)*10!=scaled(w)
        or max(flanks)!=scaled(w)*10):return
    return w,flanks


def opposite_sector(reader,image,p):
    """A range at the blunt end cannot trump a visible, opposed switch index.

    Use a correction only with two separate readings of the printed triplet.
    An occupied current jack is checked upstream and never overwritten.
    """
    checks=p.get('unit_checks')or{}
    if (p.get("unit_evidence")!="visible_selector_and_decimal"
        or p.get("unit")not in ('A','mA','µA') or not p.get("text")
        or checks.get('opposite_contrast',1)>.69 or checks.get("neighboring_labels",9)>2
        or checks.get('index_dot_deg')is not None or checks.get('painted_index_deg')is not None
        or any(p.get(k)for k in ("unit_conflict","active_range","active_terminal","observed_unit","station_id"))
        or np.shape(checks.get("center"))!=(2,) or np.shape(checks.get('range_center'))!=(2,)):return
    from . import stacked_selector
    wh=np.array(image.shape[1::-1])
    origin=np.asarray(checks['center'])*wh
    old=sl.angle(np.asarray(checks['range_center'])*wh-origin)
    confirmed=[]
    for weight in (stacked_selector.WEIGHT,WEIGHT):
        path=reader.root/'models'/weight
        if not path.is_file() or reader._over_budget():return
        z=sl.locate(fr.landmarks.load(path,'cpu'),image,p,reader._over_budget)
        if not z or z["r"]<33 or np.linalg.norm(z['mid']-origin)>.10*z['r']:return
        bar=_detect_bar_and_tip(image,*z['mid'],z['r']/.92)
        if not bar or bar[2]<6 or bar[1]<1.045:return
        bearing=math.degrees(bar[0])
        if sl.distance(old,bearing)<166 or sl.distance(axis(z,bearing),bearing)>6:return
        q=handle_sector(z,bearing,p)
        if not q:return
        w,side=q
        confirmed.append((w,side,bearing,z['r']))
    (m,adj,theta,r),(other,adj2,bearing,r2)=confirmed
    if (adj!=adj2 or sl.distance(theta,bearing)>3.5 or m['number_text']!=other['number_text']
        or m["prefix_text"]!=other["prefix_text"] or np.linalg.norm(m["xy"]-other["xy"])>.10*r
        or min(m['number_conf'],m['symbol_conf'],m['prefix_conf'])<.85 or reader._over_budget()):return
    info=dict(superseded_unit=p['unit'],range_number=m['number_text'],adjacent_volts=adj,
              bearing=round(theta,3),angle_error_deg=round(sl.distance(theta,m['angle']),3),
              second_bearing=round(bearing,3),ring_support=min(m["support"],other["support"]),
              center=checks['center'],range_center=(m["xy"]/wh).tolist(),neighboring_labels=2,
              inferred_decade=False)
    clean={k:v for k,v in p.items() if k not in ('unit','unit_source','unit_evidence','unit_bbox','unit_checks','quantity','measurements','rotary_knob_bbox')}
    return fr.publish_unit(clean,m["prefix_text"].strip('-')+'V','selector_handle_and_both_decades',select_box(image,m['xy'],r),info)


def resistance_triplet(z,p,bar):
    """Read one marked resistance position surrounded by full adjacent decades.
    Numbers on the reverse end of the knob are checked for ambiguity too.
    """
    if not bar or bar[1]<1.17 or bar[2]<5 or z['r']<26 or z['weight']<3.4:return
    bearing=math.degrees(bar[0])
    axis_deg=axis(z,bearing)
    if sl.distance(axis_deg,bearing)>6:return
    words=labels(z)
    if len(words)<11:return
    def valid(t):
        return (t["symbol_text"]=="Ω" and t["number_text"].isdigit() and
                t["prefix_text"] in ("-","k","M") and t["heat"]>.48 and
                min(t["symbol_conf"],t["prefix_conf"])>.81 and t["number_conf"]>.56)
    items=[t for t in words if sl.distance(t["angle"],axis_deg)<7.5 and valid(t)]
    if len(items)!=1:return
    t=items[0]
    if (t["support"]<5 or t["number_conf"]<.78 or
        not sl.compatible(p,t['number_text'],t['prefix_text'].strip("-"),"Ω")):return
    competitors=[v for v in words if v is not t and sl.distance(v["angle"],axis_deg)<7.5]
    if any(v["support"]>=5 and v["number_conf"]>.65 for v in competitors):return
    opp=[v for v in words if v['support']>=5 and sl.distance(v["angle"],axis_deg+180)<6.8
           and min(v["symbol_conf"],v["number_conf"],v['prefix_conf'])>.75]
    if not opp or any(sl.compatible(p,v['number_text'],v['prefix_text'].strip("-"),v['symbol_text'])for v in opp):return
    values=[];separations=[]
    for sign in (-1,1):
        near=[x for x in words if 8<sign*((x["angle"]-t["angle"]+180)%360-180)<31 and
               abs(x["radial"]-t["radial"])<.15 and x['heat']>.37]
        if not near:return
        best=min(near,key=lambda w:sl.distance(t["angle"],w["angle"]))
        if not valid(best) or best['prefix_text']!=t["prefix_text"]:return
        values.append(int(best['number_text']))
        separations.append(sl.distance(t["angle"],best["angle"]))
    n=int(t["number_text"])
    if n<=0 or min(values)*10!=n or max(values)!=n*10 or max(separations)>1.37*min(separations):return
    return (t["prefix_text"].strip("-")+"Ω",n,values,t,bearing)


def resistance_dial(reader,image,p,ghost=None,detected=None):
    """A manual meter can be mistaken for a display and a separate dial.
    Accept neither case from the dial shape alone.
    """
    from . import instrument_scene as scene
    if (reader is None or p.get('kind')!="digital" or p.get('status')!='candidate'
            or not p.get('text') or '.' not in p["text"] or p.get('unit')
            or any(p.get(key)for key in ('unit_evidence','observed_unit','unit_conflict',
                'active_terminal','active_range','alarm','display_state','station_id','channels',
                'acceptance_passed','configured_range'))
            or p.get('selected_instrument') is not None
            or not scene.valid_box(p.get("screen_bbox")) or reader._over_budget()):return
    wh=np.asarray(image.shape[1::-1])
    if ghost is not None:
        checks=p.get("sequence_checks")or{}
        g=ghost.get("graduation_evidence")or{}
        if (ghost.get("unit") or ghost.get("kind")!="pointer" or ghost.get("read_path")!="joint_shaft_scale"
            or not 237<g.get("sweep_deg",0)<360 or checks.get("agree",0)<4
            or checks.get("median",0)<.92 or checks.get("share",0)<.70
            or p.get("object_detection")!="independent_screen"
            or np.shape(ghost.get("pivot_xy_normalized"))!=(2,)):return
    pose=sl.pose(image,p)
    if not pose:return
    bottom,down,w,theta=pose
    if w<90 or abs(theta)>36:return
    across=np.array([down[1],-down[0]])
    results=[];centres=[];radii=[]
    # A supplied proposal belongs to the first network. The second one
    # always needs an independent pass over the original pixels.
    for weights,proposal in ((fr.SELECT,detected),(WEIGHT,None)):
        path=reader.root/'models'/weights
        if not path.is_file()or reader._over_budget():return
        z=proposal or sl.locate(
            fr.landmarks.load(path,"cpu"),image,p,reader._over_budget)
        if not z or z["center"]<4 or reader._over_budget():return
        r=z['r'];mid=z['mid'];offset=(mid-bottom)/w
        if not (.16<r/w<.57 and abs(offset@across)<.27 and .3<offset@down<1.81):return
        if ghost is not None:
            if np.shape(ghost.get("tip_xy_normalized"))!=(2,):return
            tip=ghost["tip_xy_normalized"]*wh-mid
            if (np.linalg.norm(ghost["pivot_xy_normalized"]*wh-mid)>.27*r
                or not .79*r<np.linalg.norm(tip)<1.65*r or
                min(sl.distance(sl.angle(tip),sl.angle(z["axis"])+d)for d in (0,180))>19):return
        bar=_detect_bar_and_tip(image,*mid,r/.92)
        trial=resistance_triplet(z,p,bar)
        if not trial:return
        for mark in (sl.painted_notch(image,z),sl.direction_dot(image,z)):
            if mark is not None and sl.distance(mark,trial[-1])>9:return
        centres.append(mid);radii.append(r);results.append(trial)
    a,b=results
    if (a[:3]!=b[:3] or sl.distance(a[-1],b[-1])>4.5 or
        np.linalg.norm(centres[0]-centres[1])>.09*r or not .86<radii[0]/r<1.16
        or np.linalg.norm(a[3]["xy"]-b[3]["xy"])>.11*r or reader._over_budget()):return
    checks=dict(center=(centres[0]/wh).tolist(),range_center=(a[3]["xy"]/wh).tolist(),
                range_value=a[1],neighboring_range_values=a[2],models=2,
                directed_angles=[round(a[-1],1),round(b[-1],1)],decimal_compatible=True)
    return fr.publish_unit(p,a[0],"visible_resistance_decades",select_box(image,a[3]["xy"],r),checks)
