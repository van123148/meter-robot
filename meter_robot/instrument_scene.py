"""A separate observation per physical dial or screen, in coordinates of the camera."""
import cv2
import numpy as np

from . import electrical_locator as el
from . import field_review as fr
from . import needle_end, oblique_pressure, graduation_train
from . import register_context as reg
from . import centre_branch, covered_unit, housing_title, side_terminals, straight_scale, inscriptions, range_caption
from . import ring_consistency, mini_dial
from . import fractional_face
from . import digital_terminals, screen_photometry, pressure_words, bright_tick_ring
from .measurement_units import UNIT_QUANTITY, inspection_result, live_reading, quantity_matches


def valid_box(box):
    if box is None:return False
    try:a=np.asarray(box,dtype=float)
    except (TypeError,ValueError):return False
    return a.shape==(4,) and np.all(np.isfinite(a)) and np.all(a[2:]>a[:2]) and np.min(a)>=0 and np.max(a)<=1


def location(item):
    for k in ('primary_row_bbox','bbox','screen_bbox'):
        if valid_box(item.get(k)):return item[k]
    return None


def same(left,right):
    if not valid_box(left)or not valid_box(right):return False
    a,b=np.asarray(left),np.asarray(right)
    offset=abs((a[:2]+a[2:]-b[:2]-b[2:])*.5)
    largest=np.maximum(a[2:]-a[:2],b[2:]-b[:2])
    return bool(max(reg.coverage(a,b),reg.coverage(b,a))>.54 and np.max(offset/largest)<.43)


def marker(box,point,slack=.075):
    if point is None or np.shape(point)!=(2,) or not valid_box(box):return False
    q=np.array(box);size=q[2:]-q[:2]
    r=(np.array(point)-q[:2])/size
    return bool(np.min(r)>=-slack and np.max(r)<=1+slack)


def recover_prefix(reader,image,p):
    """Verify the SI prefix in front of a word partly crossed by the shaft."""
    if p.get('unit')not in ('A','V') or p.get('unit_evidence')!='printed_face_and_unit_crops':return p
    hint=p.get('unit_checks')or{}
    if hint.get('matches_dial_head') or not valid_box(p.get('unit_bbox')):return p
    l,t,r,b=np.asarray(p['unit_bbox'])*np.tile(image.shape[1::-1],2)
    phi=np.deg2rad(hint.get('printed_angle',0.))
    d=np.array([np.cos(phi),np.sin(phi)])
    v=np.array([-d[1],d[0]])
    matrix=np.array([[abs(d[0]),abs(v[0])],[abs(d[1]),abs(v[1])]])
    if abs(np.linalg.det(matrix))<.20:return p
    w,h=np.linalg.solve(matrix,[r-l,b-t])
    if h<8 or not 2.2*h<w<12*h or reader._over_budget():return p
    mid=np.array([(l+r)*.5,(t+b)*.5])
    if not (reader.root/'models/ocr/english_g2.pth').is_file():return p
    votes=[];readings=[]
    for s in (1.,.85,1.22):
        for theta in (0.,-.06,.06):
            if reader._over_budget():return p
            m=np.column_stack([d+theta*v,v-theta*d])*h*s/28
            mat=np.column_stack([m,mid-m@[314,32]])
            tile=cv2.warpAffine(image,mat,(478,64),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=1)
            gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
            if np.median(gray)<110:gray=255-gray
            got=reader.pointer.ocr.recognize(gray,detail=1,paragraph=False,allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ')
            if not got:continue
            word=got[0][1].upper()
            readings.append(word)
            for prefix in ('MILLI','MICRO','KILO'):
                suffixes=('AMPERES','AMPERE','AMPS') if p['unit']=='A' else ('VOLTS','VOLT')
                for suffix in suffixes:
                    if not word.endswith(suffix):continue
                    pre=word[:-len(suffix)]
                    unit=fr.full_words.FILLED.get(prefix+suffix)
                    if not unit:continue
                    if any(fr.full_words.unit_word(pre[-n:]+suffix)==unit
                            for n in (len(prefix)-1,len(prefix),len(prefix)+1) if n<=len(pre)):
                        votes.append((unit,s,word))
    if len(votes)<3 or len({q[0]for q in votes})!=1 or len({q[1]for q in votes})<2:return p
    if not any(fr.full_words.unit_word(x[2][trim:])==x[0] for x in votes for trim in (0,1)):return p
    full=mid-3.65*d*h
    if not marker(p['bbox'],(full/image.shape[1::-1]).tolist()):return p
    rect=reg.sc.union([p['unit_bbox'],np.r_[full,full]/np.tile(image.shape[1::-1],2)])
    return fr.publish_unit(dict(p,unit=None),votes[0][0],"verified_prefix_on_word",rect,
                      dict(previous=p['unit'],support=len(votes),transcriptions=readings))


def hidden_spindle(image,box,p):
    """A horizontal window can end before the shaft reaches its physical pivot."""
    g=p.get("graduation_evidence") or {}
    pivot=p.get("pivot_xy_normalized")
    near=g.get("visible_shaft_start")
    tip=p.get("tip_xy_normalized")
    if not (marker(box,near) and marker(box,tip)) or np.shape(pivot)!=(2,):return False
    wh=np.asarray(image.shape[1::-1])
    u,v,z=np.asarray([pivot,near,tip],float)*wh
    l,t,r,b=np.asarray(box)*np.tile(wh,2)
    if not (r-l>1.45*(b-t) and l<u[0]<r and b<u[1]<b+.55*(r-l)):return False
    axis=z-u
    d=np.linalg.norm(axis)
    if d<10 or (u[1]-b)>.76*d or not (z[1]<v[1]<u[1]):return False
    off=v-u
    if .15<off@axis/d**2<.87 and abs(axis[0]*off[1]-axis[1]*off[0])<.075*d*d:return True
    # On a flat horizontal window the inferred centre of curvature can
    # differ from the hidden pivot. Trace the *visible* needle to the sill.
    # Only use an independently recognized endpoint; no pivot extrapolation.
    touch=g.get("endpoint_alignment")or{}
    ink=g.get("shaft_ink")or{}
    track=z-v
    return bool(p.get('geometry_method')=="shaft_on_visible_end_tick"
        and touch.get("views",0)>=3 and g.get("confirming_views",0)>=2
        and abs(touch.get("position",.5)-round(touch.get("position",.5)))<.014
        and touch.get("distance_px",d)<.026*d and len(g.get('anchors',[]))>=4
        and min(m.get("ocr_votes",0)for m in g["anchors"])>=2
        and g.get("shaft_support",0)>.93 and g.get("shaft_contrast",0)>35
        and ink.get("connected",0)>.94 and ink.get("visible",0)>.93
        and np.linalg.norm(track)>.37*d and v[1]>t+.69*(b-t)
        and abs(axis[0]*off[1]-axis[1]*off[0])<.19*d*d)


def colour_confirmation(image,p,box,read,expired):
    """Require either a continuous chromatic shaft or a second reading isolating that ink."""
    g=p.get("graduation_evidence")or{}
    ink=g.get("shaft_ink")or{}
    anchors=g.get("anchors",[])
    steps=g.get('subdivisions')or{}
    if (len(anchors)>=4 and steps.get('support',0)>=3 and not steps.get('padded',True)
        and ink.get('connected',0)>.90 and ink.get('visible',0)>.96 and ink.get('colored',0)>.70 and
        g.get('shaft_support',0)>.58 and g.get('shaft_contrast',0)>40
        and g.get('agreement',0)>=3 and p.get("unit") and marker(box,g.get('visible_shaft_start'))
        and marker(box,p.get('tip_xy_normalized')) and min(a.get('views',0)for a in anchors)>=3
        and min(anchors[i].get('ocr_votes',0)for i in (0,-1))>=3):
        return dict(method="coloured_shaft_and_counted_interval",fraction=ink["colored"],
                    observed_divisions=steps.get("n"),votes=steps["support"])
    if (not marker(box,g.get('visible_shaft_start')) or not marker(box,p.get('tip_xy_normalized'))
        or len(anchors)<4 or g.get("agreement",0)<3 or ink.get("connected",0)<.66
        or not p.get("unit") or g.get("shaft_support",0)<.5 or ink.get("visible",0)<.90
        or sum(m.get('ocr_votes',0)>=2 for m in anchors)<3):return
    if (ink.get("colored",0)>.74 and ink["connected"]>.84 and g.get("confirming_views",0)>0
        and g.get("shaft_contrast",0)>32):
        return dict(method="continuous_coloured_shaft",fraction=ink["colored"])
    if expired() or ink.get("colored",0)<.10:return
    # Red paint on a pale dial has much lower B/G than adjacent paper.
    # Require the same tip, printed range, unit and value in both renderings.
    gray=cv2.min(image[:,:,0],image[:,:,1])
    other=read(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR))
    if expired() or not live_reading(other) or p.get('unit')!=other.get('unit'):return
    sub=other.get('graduation_evidence')or{}
    a=sub.get('anchors')or[]
    if (len(a)<4 or other.get('anchor_values')!=p.get('anchor_values') or
        sub.get("shaft_support",0)<.68 or sub.get('agreement',0)<3 or
        (sub.get("shaft_ink")or{}).get("connected",0)<.67 or not marker(box,other.get('tip_xy_normalized'))):return
    span=abs(anchors[-1]['value']-anchors[0]['value'])
    diff=np.linalg.norm((np.asarray(p["tip_xy_normalized"])-other["tip_xy_normalized"])*image.shape[1::-1])
    if span<=0 or abs(other['value']-p['value'])>.014*span or diff>max(3.,ink["reach"]*.10):return
    return dict(method="red_suppressed_view",secondary_value=other['value'],distance_px=round(float(diff),2))


def verified_grid(box,p,image):
    """Require repeated endpoints and a complete physical tick row in the same window."""
    if not valid_box(box) or p.get('geometry_method')!='verified_endpoint_grid':return False
    g=p.get('graduation_evidence')or{}
    marks=g.get('anchors')or[]
    grid=g.get('subdivisions')or{}
    ink=g.get('shaft_ink')or{}
    if (len(marks)!=2 or len(grid.get('bracket_ticks')or[])!=2 or not p.get('unit_bbox')
        or p.get('unit') not in ('V','mV','kV','A','mA','µA','kA')
        or min(m.get('views',0) for m in marks)<2 or g.get('confirming_views',0)<2
        or g.get('shaft_support',0)<.9 or ink.get('connected',0)<.80
        or grid.get('pitch_variation',1)>.085 or grid.get('divisions',0)<12
        or not (marker(box,p.get("pivot_xy_normalized"),.32) or hidden_spindle(image,box,p))):return False
    return all(marker(box,x,.07) for x in [g.get("visible_shaft_start"),p.get("tip_xy_normalized"),
                *(m['tick']for m in marks),*grid['bracket_ticks']])


def localized(reader,image,box):
    expired=reader._over_budget
    if not valid_box(box) or expired():return
    folder=reader.root/'models'
    device=reader.device
    if not (folder/fr.DIAL).is_file() or reader.optical_dial is None:return
    model=reader.optical_dial.numeral
    pair=None
    if (folder/fr.LETTER).is_file()and (folder/fr.CHECK).is_file():
        pair=tuple(fr.lettering.detector(folder/x,device)for x in (fr.LETTER,fr.CHECK))
    prior=dict(kind='pointer',value=None,unit=None,status='unreadable',bbox=box,
               reason='unverified_shaft_or_scale',_enclosed_face=True,_panel_proposal=True)
    def read(a):
        return fr.read_dial(a,dict(prior),folder,pair,model,device,expired,lambda:reader.pointer.ocr)
    p=read(image)
    if not live_reading(p) or expired():return
    from . import scale_contact
    p=scale_contact.reassemble(image,p)
    g=p.get('graduation_evidence')or{}
    ink=g.get('shaft_ink')or{}
    anchors=g.get('anchors',[])
    # A panel-window box often excludes the hidden pivot. The visible shaft
    # must start inside the glass and end at its own labelled scale.
    continuous=(marker(box,g.get('visible_shaft_start')) and g.get('shaft_support',0)>.9 and
        ink.get("connected",0)>.83 and sum(x.get("ocr_votes",0)>=2 for x in anchors)>=3 and
        (marker(box,p.get("pivot_xy_normalized"),.50) or hidden_spindle(image,box,p)))
    independently_read=(len(anchors)>=4 and all(x.get('views',0)>=2 for x in anchors) and
        min(x.get('ocr_votes',0)for x in [anchors[0],anchors[-1]])>=3 and
        ink.get('connected',0)>.88 and g.get('shaft_support',0)>.93 and g.get("agreement",0)>=1)
    lower=(g.get("glyph_rotation")==180 and g.get('confirming_views',0)>=1 and len(anchors)>=4 and
        g.get("agreement",0)>=3 and g.get("shaft_support",0)>=.55 and ink.get("connected",0)>.48 and
        marker(box,p.get("pivot_xy_normalized"),.52) and
        ((p.get("unit_bbox") and reg.within(p['unit_bbox'],box)) or
          (g.get("agreement",0)>=4 and g.get("confirming_views",0)>=2 and ink.get("connected",0)>.7)) and
        marker(box,g.get("visible_shaft_start"),.39))
    track=g.get("subdivisions")or{}
    spade=g.get("short_pointer") or {}
    short=(p.get("geometry_method")=="short_spade_on_grid" and len(anchors)>=4
           and spade.get('visible_tip_votes',0)>=3 and len(spade.get("bracket_ticks",[]))==2
           and all(marker(box,x,.07) for x in [g.get('visible_shaft_start'),*spade['bracket_ticks']]))
    uniform_grid=verified_grid(box,p,image)
    counted=uniform_grid or (track.get("method")=="complete_tick_sequence" and g.get('confirming_views',0)>=1
             and marker(box,g.get("visible_shaft_start"),.12) and ink.get('connected',0)>.66
             and g.get('shaft_support',0)>.53 and g.get("agreement",0)>=2 and
             p.get('unit_evidence')=='isolated_microprint' and
             (len(anchors)>=3 or (len(anchors)==2 and track.get("near_stop") and
               g["shaft_support"]>.8 and min(a["ocr_votes"]for a in anchors)>=3)))
    witness=g.get('endpoint_alignment')or{}
    contact=(p.get("geometry_method")=="pooled_terminal_intersection"
             and p.get("unit_evidence")=="verified_panel_caption"
             and witness.get("views",0)>=3 and len(anchors)>=3
             and len(witness.get("label_votes",()))==len(anchors)
             and min(witness["label_votes"])>=3
             and (witness.get("stroke")or{}).get("sections",0)>=27
             and ink.get("connected",0)>.855 and g.get("shaft_support",0)>.87
             and marker(box,g.get("visible_shaft_start"),.06)
             and marker(box,p.get("pivot_xy_normalized"),.42)
             and all(marker(box,m.get('tick'),.10)for m in anchors)
             and all(marker(box,m.get('numeral'),.11)for m in anchors))
    confirmed_tick=(p.get('geometry_method')=="shaft_on_labelled_tick" and witness.get("views",0)>=2
        and p.get("unit_evidence")=="verified_panel_caption" and witness.get("verified_texts",0)>=2
        and g.get("shaft_support",0)>.77 and ink.get("connected",0)>.61
        and marker(box,g.get("visible_shaft_start"),.12)
        and (marker(box,p.get("pivot_xy_normalized"),.27) or hidden_spindle(image,box,p)))
    measured=(p.get("geometry_method")in ("repeated_terminal_contact","repeated_bracket_contact")
         and witness.get("views",0)>=2 and marker(box,g.get("visible_shaft_start"),.08)
         and ink.get('connected',0)>.76 and len(anchors)>=3
         and np.linalg.norm((np.array(p['tip_xy_normalized'])-g['visible_shaft_start'])*image.shape[1::-1])>12
         and (p.get("unit_evidence")=="verified_panel_caption"
             or (witness.get("views",0)>=3 and min(m.get("ocr_votes",0)for m in anchors)>=3))
         and (marker(box,p.get("pivot_xy_normalized"),.52) or hidden_spindle(image,box,p)
              or (g.get("shaft_support",0)>.74 and witness.get("measured_edge")is not None
                  and witness.get("distance_px",1e5)<.028*ink["reach"] and witness["views"]>=3)))
    if (not marker(box,p.get("tip_xy_normalized")) or not (marker(box,p.get("pivot_xy_normalized"),.27) or continuous or lower or confirmed_tick or measured or uniform_grid or short or contact)
        or not same(box,p.get("bbox")) or (len(g.get('anchors',[]))<3 and not counted)
        or (g.get("agreement",0)<2 and not independently_read and not confirmed_tick and not measured and not contact) or
        (not lower and ink.get('connected',0)<.53)
        or g.get('shaft_contrast',0)<12):return
    if not lower and not counted and not short and g.get('shaft_support',0)<(.61 if g.get('confirming_views',0)>=1 else .86):
        confirmed=colour_confirmation(image,p,box,read,expired)
        if not confirmed:return
        p=dict(p,additional_shaft_evidence=confirmed)
    if p.get("unit_bbox")and not reg.within(p['unit_bbox'],p['bbox']):return
    from . import panel_words
    p=panel_words.check_prefix(reader,image,p)
    if not p.get('unit') and not any(p.get(k) for k in ('unit_conflict','active_range','observed_unit')):
        caption=panel_words.visual_caption(image,box,folder,expired)
        if caption:
            label,bounds,checks=caption
            p=fr.publish_unit(p,label,"full_baseline_caption",bounds,checks)
    p=recover_prefix(reader,image,p)
    p=needle_end.review(reader,image,p)
    p=fractional_face.review(reader,image,dict(p,proposal_bbox=box))
    if (p.get("quantity")in ("voltage","current") and not p.get("multiplier_evidence") and p.get("graduation_evidence")
        and not p.get("terminal_range")and not expired() and (folder/fr.CONTACT).is_file()
        and (folder/fr.RANGES).is_file()):
        p=fr.binding.apply_binding_posts(fr.landmarks.load(folder/fr.CONTACT,device),
                   fr.lettering.detector(folder/fr.RANGES,device),device,image,p,expired)
        if not live_reading(p)or expired():return
    p=housing_title.review(reader,image,p)
    p=centre_branch.review(reader,image,p)
    p=side_terminals.review(reader,image,p)
    p=pressure_words.review(reader,image,p)
    p=covered_unit.review(reader,image,p)
    p=inscriptions.review(reader,image,p)
    p=range_caption.review(reader,image,p)
    p=bright_tick_ring.review(image,p)
    p=graduation_train.review(image,p)
    if not live_reading(p):return
    return dict(p,object_detection='individual_dial',proposal_bbox=box)


def box_area(b):
    return float((b[2]-b[0])*(b[3]-b[1]))


def combine_proposals(original, supplemental):
    """Keep existing dial geometry, except when a large enclosure wraps several dials."""
    def nested(b,container):
        return box_area(b)<.35*box_area(container) and reg.coverage(b,container)>.8
    boxes=list(original)
    extras=[]
    for score,b in sorted(supplemental,key=lambda x:-x[0]):
        if not valid_box(b) or score<.55:continue
        if any(same(b,other)for _,other in extras):continue
        extras.append((score,b))
    def wrapper(b):
        inside=[c for s,c in extras if s>=.69 and nested(c,b)]
        return any(reg.coverage(x,y)<.15 and reg.coverage(y,x)<.15 for j,x in enumerate(inside)
                   for y in inside[j+1:])
    boxes=[(s,b)for s,b in boxes if not wrapper(b)]
    for score,b in extras:
        if any(same(b,other)for _,other in boxes) or wrapper(b):continue
        if min(b[:2])<=.002 or max(b[2:])>=.998:
            if score<.72:continue
        boxes.append((score,b))
    return sorted(boxes,key=lambda a:-a[0])[:8]


def cabinet_candidates(reader,image,boxes):
    if len(boxes)>=8 or reader._over_budget():return boxes
    model=getattr(reader,"cabinet_faces",None)
    if model is None:return boxes
    extra=[]
    for inverted in (False,True):
        if reader._over_budget():return boxes
        frame=cv2.bitwise_not(image) if inverted else image
        for face in el.proposals(model,frame,reader.device,resolution=896):
            score,b=face["score"],face["bbox"]
            if score<.55 or not valid_box(b) or box_area(b)>.34:continue
            extra.append((float(score),b))
    return combine_proposals(boxes,extra)


def face_boxes(reader,image,p,dense=False):
    candidates=[]
    def add(box,score):
        if not valid_box(box):return
        if min((np.asarray(box[2:])-box[:2])*image.shape[1::-1])<39:return
        if score<.35:return
        candidates.append((float(score),list(box)))
    found=p.get('electrical_face_proposals')or[]
    if not found and not reader._over_budget()and reader.electrical_faces is not None:
        found=el.proposals(reader.electrical_faces,image,reader.device)
    for face in found:add(face['bbox'],face['score'])
    if not reader._over_budget() and reader.electrical_faces is not None:
        resolutions=[]
        if dense and max(image.shape[:2])>=720:resolutions.append(896)
        if not candidates:resolutions.append(352)
        for size in resolutions:
            if reader._over_budget():break
            for face in el.proposals(reader.electrical_faces,image,reader.device,resolution=size):
                if face['score']>=(.44 if size>512 else .35):add(face['bbox'],face['score']*.98)
        if dense and not reader._over_budget():
            other=cv2.rotate(image,cv2.ROTATE_180)
            for face in el.proposals(reader.electrical_faces,other,reader.device,resolution=416):
                if face["score"]>=.43:add(1-np.roll(face["bbox"],2),face["score"]*.90)
            if not reader._over_budget():
                # The inverse is only a detector view. Keep printed colour,
                # pointer / stop evidence and all geometry on the source image.
                inverted=cv2.bitwise_not(image)
                for face in el.proposals(reader.electrical_faces,inverted,reader.device,resolution=704):
                    if face['score']<.51 or not valid_box(face['bbox']):continue
                    l,t,r,b=np.rint(np.asarray(face['bbox'])*np.tile(image.shape[1::-1],2)).astype(int)
                    if min(r-l,b-t)<39:continue
                    gray=cv2.cvtColor(image[t:b,l:r],cv2.COLOR_BGR2GRAY)
                    if np.median(gray)<119 and np.percentile(gray,98)-np.median(gray)>38:
                        add(face['bbox'],face['score']*.96)
    for q in (p.get('localization')or{}).get('face_boxes',[]):add(q,.62)
    if isinstance(p.get('target_face'),dict):add(p['target_face'].get('bbox'),.59)
    if p.get('kind')=='pointer' and p.get('value') is None and p.get('bbox'):add(p['bbox'],.52)
    boxes=[]
    for prob,b in sorted(candidates,key=lambda x:-x[0]):
        if any(same(b,other)for _,other in boxes):continue
        boxes.append((prob,b))
    if dense:return cabinet_candidates(reader,image,boxes)
    return boxes[:8]


def expanded(row,margin=.12):
    a=np.asarray(row)
    m=(a[2:]-a[:2])*margin
    return np.clip(np.r_[a[:2]-m,a[2:]+m],0,1).tolist()


def prior_readings(p):
    """A secondary mode on one LCD does not create another instrument."""
    if p.get('instruments') is not None:return p['instruments']
    rows=[]
    if live_reading(p) and location(p) is not None:
        rows.append(dict(p))
    for ch in p.get("channels") or []:
        if not live_reading(ch) or location(ch) is None:continue
        if ch.get('role')!='instrument' and p.get('read_path')!='led_panel':continue
        if not any(same(location(x),location(ch))for x in rows):
            rows.append(inspection_result(dict(ch,kind=ch.get('kind')or p.get('kind'),
                alarm=None,acceptance_passed=False)))
    return rows


def publish(rows,prior,target=None):
    """A top-level value exists only when the requested object is unambiguous."""
    from .measurement_units import needs_review
    if not rows:return prior
    rows=[inspection_result(r) if needs_review(r) else r for r in rows]
    if len(rows)==1 and location(rows[0]) is None:
        item=rows[0]
        if target is None:return item
        return inspection_result(item,target)
    ordered=sorted(rows,key=lambda r:(location(r)[0],location(r)[1]))
    matches=[i for i,r in enumerate(ordered)if quantity_matches(UNIT_QUANTITY.get(r.get('unit')),target)]
    if len(ordered)==1 and target is None:return ordered[0]
    if len(matches)==1:
        answer=dict(ordered[matches[0]],selected_instrument=matches[0])
    else:
        answer=dict(kind='mixed'if len({r.get("kind")for r in ordered})>1 else ordered[0].get("kind"),
             status='multi_display'if matches else 'unreadable',value=None,text=None,unit=None,quantity=None,
             reason='multiple_instruments'if matches else 'requested_quantity_not_visible',
             alarm=None,confidence=None,acceptance_passed=False,estimate_only=True,
             read_path='individual_instruments')
    if target is not None:
        if isinstance(target,str):answer['requested_quantity']=target
        else:answer['requested_quantities']=list(target)
    measures=[]
    for i in matches:
        r=ordered[i]
        if needs_review(r):continue
        if not live_reading(r) or not UNIT_QUANTITY.get(r.get("unit")):continue
        m={key:r[key]for key in ('kind','text','normalized_text','value','unit','bbox','unit_bbox','estimate_only') if key in r}
        measures.append(dict(m,instrument_index=i,quantity=UNIT_QUANTITY[r['unit']]))
    return dict(answer,instruments=ordered,instrument_count=len(ordered),measurements=measures)


def extra_displays(reader,image,rows,groups,allow_led):
    expired=reader._over_budget
    pair=None
    for group in groups[:6]:
        if expired():return
        if group['panescore']<.38 or group['rowscore']<.26 and group['panescore']<.65:continue
        if any(same(r.get('screen_bbox')or location(r),group['rect']) for r in rows):continue
        if pair is None:pair=reg.networks(reader)
        if not pair:break
        neutral=dict(kind='digital',status='unreadable',unit=None,value=None,reason='display_not_found')
        # A selector on a different meter must not supply the unit of this LCD.
        detail={}
        q=reg.read_pane(reader,image,neutral,group,pair,orient=1,detail=detail)
        if not q and not expired():q=reg.secondary_check(reader,image,group,pair,detail)
        if q and not expired():
            # Recheck a sign or unit only on the same physical LCD. Isolate
            # the selector between the side edges of this screen before use.
            if not q.get('unit') and q.get('screen_bbox') and q.get('primary_row_bbox'):
                q=digital_terminals.isolated_switch(reader,image,q,groups)
            rows.append(dict(q,object_detection='individual_window'))
    if not expired():
        from . import lcd_cells
        for q in lcd_cells.search(reader,image,rows):
            if expired():return
            matches=[j for j,row in enumerate(rows) if same(location(row),location(q))]
            if not matches:
                rows.append(q)
            elif len(matches)==1:
                prev=rows[matches[0]]
                if (prev.get('kind')=='digital' and not prev.get('unit') and q.get('unit') and
                    not prev.get('observed_unit') and not prev.get('unit_conflict') and
                    not prev.get('active_range') and prev.get('text')==q.get('text')):
                    rows[matches[0]]=q
    if allow_led and not expired():
        from .led_panel import panel_windows
        from .illuminated_group import banks
        from .lit_registers import read as read_lit
        for q in read_lit(image,reader.digital.panel_ocr,expired):
            if any(same(location(row),q["bbox"])for row in rows):continue
            rows.append(inspection_result(dict(q,kind="digital",read_path="coloured_led_row",
                object_detection="illuminated_window",instrument_type="digital_meter",
                estimate_only=True,experimental=True,acceptance_passed=False,alarm=None)))
        if expired():return
        from . import emitting_rows
        led_model=getattr(reader,"illuminated_rows",None)
        observed=emitting_rows.read(image,led_model,reader.root/'models',expired) if led_model else []
        accepted=[]
        for q in observed:
            matches=[r for r in rows if same(r.get('screen_bbox')or location(r),q['bbox'])]
            if matches:
                if len(matches)==1 and q.get('unit') and not matches[0].get('unit') and matches[0].get('text')==q['text']:
                    rows[rows.index(matches[0])]=q
                continue
            accepted.append(q)
        rows.extend(accepted)
        if expired():return
        if led_model and getattr(reader, "compact_digits", None) is not None:
            from . import compact_led
            compact=compact_led.read(image,reader.compact_digits,led_model[1],led_model[2],
                                     reader.root/'models',expired)
            for item in compact:
                indices=[i for i,r in enumerate(rows)if same(location(r),item['bbox'])]
                if not indices:
                    rows.append(item)
                elif len(indices)==1:
                    i=indices[0];prev=rows[i]
                    if prev.get("kind")!="digital" or prev.get("unit") or prev.get('unit_conflict'):continue
                    if item.get("unit") and item["text"]==prev.get("text"):
                        rows[i]=item
                    elif (item["text"].startswith(".") and item["text"][1:]==prev.get("text")
                          and item["sequence_checks"]["body"]>=8 and item["sequence_checks"]["support"]>=14
                          and prev.get("object_detection") in ("illuminated_window","illuminated_quadrilateral")):
                        rows[i]=item
        if expired():return
        from . import field_rows
        field_rows.augment(reader,image,rows)
        if expired():return
        from . import same_row_suffix
        same_row_suffix.attach(reader,image,rows,groups)
        if expired():return
        windows=panel_windows(image)
        detected_as_group=False
        if len(windows)<2 and not expired():
            windows=banks(image)
            detected_as_group=True
        if not 2<=len(windows)<=8 or expired():return
        regs=reader.digital.panel_ocr.read(image,windows)
        if detected_as_group and sum(live_reading(q) and len(reg.body(q.get("text")))>=2 for q in regs)<2:return
        for q in regs:
            if not live_reading(q) or len(reg.body(q.get('text')))<2 or any(same(location(r),q['bbox'])for r in rows):continue
            rows.append(inspection_result(dict(q,kind='digital',read_path='independent_led_window',
                object_detection='illuminated_window',instrument_type='digital_meter',
                estimate_only=True,experimental=True,acceptance_passed=False,alarm=None)))


def display_inside_face(face, display):
    """Geometry permits two objects. A bezel can extend behind a separate display."""
    if display.get('kind') != 'digital' or not live_reading(display):
        return False
    b = location(display)
    if not valid_box(face) or not valid_box(b) or box_area(b) > .21 * box_area(face):
        return False
    # Do not split a label, unidentified OCR token or date out of a gauge.
    return bool(display.get('text') and (display.get('display_corners') is not None
                or display.get('object_detection') in ('individual_window', 'illuminated_quadrilateral')))


def separated_support(pointer, display):
    """Require the visible shaft, graduations and unit to clear the entire digital window."""
    if pointer.get('kind') != 'pointer' or not display_inside_face(location(pointer), display):
        return False
    g = pointer.get('graduation_evidence') or {}
    ticks = [m.get('tick') for m in g.get('anchors', [])]
    if len(ticks) < 2:
        return False
    tip = pointer.get('tip_xy_normalized')
    origin = pointer.get('pivot_xy_normalized')
    points = [tip, origin, *ticks]
    if g.get('visible_shaft_start') is not None:
        points.append(g['visible_shaft_start'])
    if not all(np.shape(pt)==(2,) and np.all(np.isfinite(pt)) for pt in points):
        return False
    b = display.get('screen_bbox')
    if not valid_box(b):
        b = location(display)
    if valid_box(pointer.get('unit_bbox')) and same(pointer['unit_bbox'], b):
        return False
    if any(marker(b, pt, .12) for pt in points):
        return False
    # Clip the entire shaft to the padded screen, including narrow crossings.
    window = np.asarray(b)
    pad = .12 * (window[2:] - window[:2])
    lo, hi = 0., 1.
    for x, dx, left, right in zip(origin, np.subtract(tip, origin), window[:2]-pad, window[2:]+pad):
        if abs(dx) < 1e-9:
            if x < left or x > right:
                return True
        else:
            start, end = sorted(((left-x)/dx, (right-x)/dx))
            lo, hi = max(lo, start), min(hi, end)
    return bool(lo > hi)


def duplicate_reading(old, new):
    if not same(location(old), location(new)):
        return False
    if old.get('kind') == 'digital':
        return not separated_support(new, old)
    return not separated_support(old, new)


def restore_displays(rows, displays):
    """Merge the initial scene scan after the primary reader has run."""
    from .field_rows import protected
    for q in displays:
        indices = [i for i,r in enumerate(rows) if duplicate_reading(r, q) or
                   (r.get('kind') == 'digital' and same(r.get('screen_bbox'), location(q)))]
        if not indices:
            rows.append(q)
        elif len(indices)==1:
            i = indices[0]
            p = rows[i]
            if (p.get('kind') == 'digital' and not protected(p) and p.get('status')=='candidate'
                    and q.get('unit') and q.get('text') and p.get('text')==q['text']
                    and p.get('value')==q.get('value') and not q.get('unit_conflict')):
                fields = {k:q[k] for k in ('unit','unit_bbox','unit_checks','unit_evidence') if k in q}
                rows[i] = inspection_result(dict(p, **fields))


def panel_scan(reader,image,kind,staged=None):
    """Start multi-object requests with independent windows, before any full-frame OCR.

    The single-object pipeline is still the fallback if fewer than two
    independent measurements can be verified. No station calibration is
    inherited by a second instrument.
    """
    if (reader.pointer_reader is not None or reader.target_quantity is not None
        or kind not in (None,'auto','pointer','digital') or not isinstance(image,np.ndarray)
        or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<48
        or reader._over_budget()):return
    empty=dict(kind='unknown',value=None,status='unreadable',unit=None,reason='no_verified_instrument')
    boxes=face_boxes(reader,image,empty,True) if kind!='digital' else []
    groups=reg.pane_groups(image,reader.lcd_screen,reader._over_budget) if kind!='pointer' else []
    readings=[]
    if kind!='pointer' and not reader._over_budget():
        extra_displays(reader,image,readings,groups,True)
        if staged is not None and not reader._over_budget():
            staged['displays'] = tuple(readings)
    if len(boxes)+len(readings)<2 or reader._over_budget():return
    for prob,b in boxes:
        if reader._over_budget():return
        if any(same(b,r.get('screen_bbox')or location(r)) and not display_inside_face(b,r) for r in readings):continue
        q=localized(reader,image,b)
        if not q and prob>=.47:
            q=mini_dial.review(reader,image,b,unresolved=staged.setdefault("covered_stops",[]) if staged is not None else None)
        if not q or any(duplicate_reading(r,q) for r in readings):continue
        readings.append(q)
    if staged is not None and not reader._over_budget():staged['localized']=tuple(readings)
    if len(readings)<2 or reader._over_budget():return
    return publish(readings,empty)


def review(reader,image,prior,kind='auto',all_instruments=False,staged=None):
    if (reader.pointer_reader is not None or reader._over_budget() or image.dtype!=np.uint8
        or image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<40
        or kind not in (None,'auto','digital','pointer') or reader.target_quantity is not None
        or prior.get('status') not in ('unreadable','candidate','multi_display')
        or any(prior.get(k) for k in ('display_state','state','alarm','acceptance_passed','ambiguous_scale',
            'ambiguous_target','unit_conflict','scale_selection_uncertain','configured_range','active_range',
            'active_terminal','station_id','value_bounds','requested_quantity','requested_quantities'))
        or prior.get("kind")=="linear" or prior.get('reason') in ('displayed_setting_or_stored_value',
            'multiple_matching_measurements','requested_quantity_not_visible','unverified_terminal_range')):
        return prior
    if kind in ('auto',None,'pointer') and prior.get('status')=='unreadable' and prior.get('value') is None:
        linear=straight_scale.review(reader,image,prior)
        if linear is not prior:
            if not all_instruments:return linear
            prior=linear
    if kind in ('auto',None) and not all_instruments and prior.get('status')=='unreadable' and prior.get('value') is None:
        if failed_glass_proposal(prior):
            q=panel_rescue(reader,image,prior,False)
            if q is not prior:return q
        if (prior.get('kind')=='digital' and prior.get('reason')=='multiple_displays'
            and not prior.get('channels') and not prior.get('text') and not prior.get('unit')
            and valid_box(prior.get('screen_bbox')) and prior.get('displays_found',0)==2):
            q=panel_rescue(reader,image,prior,False)
            if q is not prior:return q
        if (prior.get('kind')=='pointer' and prior.get('reason')=='multiple_dials'
            and not prior.get('unit') and prior.get('channels') and not nested_failures(prior)
            and all(ch.get('reason')=='unverified_shaft_or_scale' and ch.get('value')is None and
                    not ch.get('unit') and not ch.get('active_range') and ch.get('role')=='instrument'
                    for ch in prior['channels'])):
            other=only_verified_window(reader,image,prior)
            if other:return other
    if kind!='digital' and not all_instruments and prior.get("status")=="unreadable":
        from . import verified_dial
        candidate=verified_dial.review(reader,image,prior)
        if candidate is not prior:return candidate
    if kind!='digital' and not all_instruments and nested_failures(prior):
        return panel_rescue(reader,image,prior,True)
    if prior.get('channels')and kind!='pointer':
        prior=screen_photometry.glass_over_keys(reader,image,prior)
    if prior.get('channels')and not all_instruments:
        if kind!='digital' and prior.get('kind')=='pointer':
            return oblique_pressure.review(reader,image,prior)
        return prior
    p=reg.review(reader,image,prior,kind)
    if kind!='pointer':
        p=screen_photometry.oblique_symbol(reader,image,p)
        p=digital_terminals.review(reader,image,p)
    if kind not in ('digital',):
        p=needle_end.review(reader,image,p)
        if p.get('read_path')=='local_angular_bracket':
            from . import registered_legends
            p=registered_legends.resolve(reader,image,p)
        if p.get('read_path')=='learned_graduation_crossing':
            from . import sector_fine
            p=sector_fine.check_edge(reader,image,p)
        if p.get('read_path')=='registered_moving_shaft':
            from . import visible_shaft
            p=visible_shaft.validate_stop(reader,image,p)
        p=fractional_face.review(reader,image,p)
        p=housing_title.review(reader,image,p)
        p=centre_branch.review(reader,image,p)
        p=side_terminals.review(reader,image,p)
        if p.get('reason')=='unverified_terminal_range':return p
        if ring_consistency.eligible(p) and not reader._over_budget():
            boxes=[b for _,b in face_boxes(reader,image,p)
                     if same(b,p['bbox']) and marker(b,p.get('pivot_xy_normalized'),.16)]
            if not any(np.max(abs(np.asarray(b)-p['bbox']))<.025 for b in boxes):boxes.append(p['bbox'])
            p=ring_consistency.review(reader,image,p,boxes)
        p=pressure_words.review(reader,image,p)
        p=covered_unit.review(reader,image,p)
        p=bright_tick_ring.review(image,p)
        p=graduation_train.review(image,p)
        if not all_instruments:
            p=oblique_pressure.review(reader,image,p)
        p=inscriptions.review(reader,image,p)
        p=range_caption.review(reader,image,p)
    if reader._over_budget() or p.get('channels') and not all_instruments:return p
    rows=prior_readings(p)
    if not all_instruments and live_reading(p):
        if kind!='digital' and check_two_labels(p):return verify_pair(reader,image,p)
        return p
    if (not all_instruments and kind in ('auto',None) and p.get("kind")=="digital"
        and p.get("reason")=="display_not_found" and p.get('displays_found',0)==0 and not p.get("text")):
        return panel_rescue(reader,image,p,False)
    if not all_instruments and (p.get('kind') not in ('pointer','unknown') or kind=='digital'):return p
    if not all_instruments and p.get('target_face')and not p.get('original_refusal')=='multiple_dials':return p
    if all_instruments and kind!='pointer' and not reader._over_budget():
        if staged is not None and 'displays' in staged:
            rows = list(rows)
            restore_displays(rows, staged['displays'])
        else:
            groups=reg.pane_groups(image,reader.lcd_screen,reader._over_budget)
            extra_displays(reader,image,rows,groups,True)
    if kind!='digital' and not reader._over_budget():
        boxes=face_boxes(reader,image,p,all_instruments or p.get('reason')=='multiple_dials')
        for prob,b in boxes:
            if reader._over_budget():return p
            overlap=[i for i,r in enumerate(rows)if same(b,r.get('screen_bbox')or location(r))
                     and not display_inside_face(b,r)]
            previous=None
            if overlap:
                if len(overlap)>1:continue
                previous=rows[overlap[0]]
                if (previous.get('kind')!='pointer' or previous.get('read_path')not in
                        ('numbered_tick_grid','electrical_scale_sequence','electrical_neighbor_ticks') or
                        previous.get('active_range') or previous.get('multiplier')not in (None,1)):continue
            q=localized(reader,image,b)
            if q is None and previous is None and prob>=.47 and all_instruments:
                q=mini_dial.review(reader,image,b)
            if (q is None and previous is None and not rows and len(boxes)==1
                and p.get("status")=="unreadable" and p.get("kind") in ("pointer","unknown")
                and p.get('value') is None and not p.get("channels") and not p.get("unit")
                and not p.get("observed_unit") and not p.get("target_face")
                and p.get("reason") in ("unsupported_or_uncertain_meter_family",
                                        "unverified_shaft_or_scale","need at least three visible scale labels")):
                from . import band_scale
                q=band_scale.review(reader,image,b)
            if q is None or reader._over_budget():continue
            if previous is not None:
                if prefer_local(previous,q):
                    rows[overlap[0]]=dict(q,previous_observation=dict(value=previous["value"],
                       unit=previous.get("unit"),read_path=previous.get("read_path")))
                continue
            if any(duplicate_reading(r,q)for r in rows):continue
            rows.append(q)
    if reader._over_budget():return p
    if not all_instruments and len(rows)==1 and p.get('value') is None:
        if p.get('target_face')and not same(location(rows[0]),p['target_face'].get('bbox')):return p
        if p.get('observed_unit') and p['observed_unit']!=rows[0].get('unit'):return p
        rows[0]=dict(rows[0],previous_reason=p.get("reason"),focus_reason="single_confirmed_object")
    return publish(rows,p)


def prefer_local(previous,q):
    """Require better physical evidence on the same face before replacing a reading."""
    if (not same(location(previous),location(q)) or not live_reading(q)
        or (previous.get('unit') and previous['unit']!=q.get('unit'))):return False
    g=q.get('graduation_evidence')or{}
    anchors=g.get('anchors')or[]
    if g.get('shaft_support',0)<.86 or g.get("agreement",0)<3 or len(anchors)<4:return False
    if sum(x.get('ocr_votes',0)>=2 for x in anchors)<3:return False
    span=abs(anchors[-1]['value']-anchors[0]['value'])
    if not span or abs(q['value']-previous['value'])>.11*span:return False
    old=set(previous.get('anchor_values',[]))
    good={m['value']for m in anchors}
    if len(old & good)<2:return False
    return len(good)>len(old) or (g.get('confirming_views',0)>=1 and
        (len(good)>=len(old) or sum(x.get('ocr_votes',0)>1 for x in anchors)>=4))


def nested_failures(prior):
    """Two failed detections may describe the glass and the enclosing bezel."""
    channels=prior.get("channels")or[]
    if (prior.get("kind")!="pointer" or prior.get("reason")!="multiple_dials"
        or prior.get("value")is not None or not 2<=len(channels)<=4):return False
    for item in channels:
        if (item.get("status")!="unreadable" or item.get("value")is not None or
            item.get("role")!="instrument" or not valid_box(item.get("bbox")) or
            item.get("reason") not in ("unverified_shaft_or_scale","no_verified_instrument") or
            item.get("active_range") or item.get("observed_unit") or item.get("unit")):return False
    for j,item in enumerate(channels):
        b=item["bbox"]
        for ch in channels[j+1:]:
            c=ch["bbox"]
            if (not same(b,c) or min(box_area(b),box_area(c))<.38*max(box_area(b),box_area(c)) or
                max(reg.coverage(b,c),reg.coverage(c,b))<.89):return False
    return True


def failed_glass_proposal(p):
    """A glass rectangle with no readable segment row may contain an analogue dial."""
    return (p.get("kind")=="digital" and p.get("status")=="unreadable" and
            p.get("read_path")=="display_search" and p.get("displays_found")==1 and
            p.get("reason") in (None,"display_not_found","no_reading") and
            p.get("value") is None and not any(p.get(k) for k in
                ("text","unit","channels","display_state","active_range","configured_range","unit_conflict",
                 "observed_unit","ambiguous_target","requested_quantity","requested_quantities","station_id",
                 "acceptance_passed","alarm","state","terminal_range","value_bounds")) and
            valid_box(p.get("screen_bbox")) and valid_box(p.get("primary_row_bbox")) and
            same(p['screen_bbox'],p['primary_row_bbox']))


def panel_rescue(reader,image,p,nested):
    """A failed screen search is not evidence against a strong analogue reading."""
    options=[]
    faces=face_boxes(reader,image,{},True)
    empty_screen=(not nested and p.get('reason')=='display_not_found' and p.get('kind')=='digital'
            and not p.get('displays_found') and not any(p.get(k) for k in ('text','channels','unit',
                'observed_unit','active_range','active_terminal','configured_range','value_bounds',
                'ambiguous_scale','unit_conflict','scale_selection_uncertain','alarm','station_id'))
            and len(faces)==1)
    for prob,b in faces:
        if reader._over_budget():return p
        if prob<.48:continue
        if p.get('screen_bbox') and not same(b,p['screen_bbox']):continue
        if nested and not all(same(b,ch['bbox'])for ch in p["channels"]):continue
        q=localized(reader,image,b)
        if q is None and empty_screen and prob>=.5 and reader.electrical_faces is not None:
            alternative=mini_dial.review(reader,image,b)
            if alternative and mini_dial.strong_measurement(alternative) and not reader._over_budget():
                confirm=el.proposals(reader.electrical_faces,image,reader.device,resolution=1024)
                high=[f for f in confirm if f['score']>=.6]
                if len(high)==1 and same(b,high[0]['bbox']) and not reader._over_budget():
                    return dict(alternative,previous_reason=p['reason'],
                        focus_reason="confirmed_small_dial_after_screen_search")
        if not q:continue
        if options:return p
        options.append((prob,q))
    if len(options)!=1 or reader._over_budget():return p
    prob,q=options[0]
    detail=q.get("graduation_evidence")or{}
    anchors=detail.get("anchors")or[]
    if (prob<.62 or not q.get('unit')or not q.get("unit_bbox")or
        (len(anchors)<3 and not verified_grid(q.get("proposal_bbox"),q,image)) or detail.get("agreement",0)<2 or detail.get('shaft_support',0)<.9
        or (detail.get("shaft_ink")or{}).get("connected",0)<.80 or
        detail.get('shaft_contrast',0)<22 or
        (p.get("observed_unit")and p["observed_unit"]!=q['unit'])):return p
    if failed_glass_proposal(p):
        # The detected LCD row should actually overlap printed scale numbers.
        # Require independent visual evidence on this particular glass.
        if (len(anchors)<4 or detail.get("agreement",0)<3 or
            sum(m.get("ocr_votes",0)>=2 for m in anchors)<3 or
            not any(marker(p['primary_row_bbox'],m.get("numeral"),.15)for m in anchors)
            or not marker(p['screen_bbox'],q.get('tip_xy_normalized'),.11)
            or not all(marker(p['screen_bbox'],m.get('tick'),.13)for m in anchors)
            or q.get("active_range") or q.get("terminal_range") or q.get("multiplier")not in(None,1)):
            return p
    if nested and not all(marker(ch["bbox"],q.get('tip_xy_normalized'),.07)
                          and all(marker(ch["bbox"],m['tick'],.10)for m in anchors)
                          for ch in p["channels"]):return p
    return dict(q,previous_reason=p.get('reason'),focus_reason="common_scale_in_nested_boxes"
                   if nested else "single_verified_dial_after_screen_search")


def check_two_labels(p):
    return (p.get("kind")=="pointer" and p.get("value")is not None
            and p.get("read_path") in ("electrical_neighbor_ticks","electrical_scale_sequence","numbered_tick_grid")
            and len(p.get("anchor_values")or[])==2 and not p.get("graduation_evidence")
            and not p.get("target_face") and not p.get('terminal_range')
            and p.get("multiplier")in (None,1) and not p.get("confidence_calibrated")
            and valid_box(p.get("bbox")) and not p.get("channels"))


def verify_pair(reader,image,p):
    """Replace a weak two-character interpretation only on the same scale."""
    faces=[(s,b)for s,b in face_boxes(reader,image,p)if s>.53 and same(b,p['bbox'])]
    if len(faces)!=1 or reader._over_budget():return p
    _,b=faces[0]
    if not marker(b,p.get('pivot_xy_normalized'),.26) or not marker(b,p.get('tip_xy_normalized'),.12):return p
    q=localized(reader,image,b)
    if not q or reader._over_budget() or not q.get("unit"):return p
    if p.get('unit')and p['unit']!=q['unit']:return p
    g=q.get("graduation_evidence")or{}
    witness=g.get("endpoint_alignment")or{}
    if (witness.get("views",0)<2 or witness.get("verified_texts",0)<4 or
        g.get('agreement',0)<3 or g.get('shaft_support',0)<.9 or
        (g.get('shaft_ink')or{}).get('connected',0)<.78 or
        len(set(q.get('anchor_values')or[]).intersection(p['anchor_values']))<2 or
        not all(marker(b,pt)for pt in p.get('anchor_xy_normalized')or[])):return p
    return dict(q,previous_observation=dict(value=p["value"],unit=p.get('unit'),read_path=p['read_path']),
                focus_reason="independently_verified_labelled_tick")


def dominant_face(reader,image,decision,faces):
    """Verify a complete, large scale before falling back to many overlapping crops.

    Use this shortcut only for a single well resolved face. A second
    non-overlapping candidate, unverified wiring or unlocalized unit always
    sends the frame back to the ordinary route.
    """
    if (reader._over_budget() or reader.pointer_reader is not None or reader.target_quantity is not None
        or decision.get("family")!="pointer" or len(faces)>1 or min(image.shape[:2])<180):return
    detected=face_boxes(reader,image,{})
    if len(detected)!=1 or detected[0][0]<.79:return
    _,b=detected[0]
    if box_area(b)<.21 or min(b[2]-b[0],b[3]-b[1])<.29:return
    if faces and not same(b,np.asarray(faces[0])/np.tile(image.shape[1::-1],2)):return
    if reader._over_budget():return
    candidate=localized(reader,image,b)
    if not candidate or reader._over_budget():return
    chosen=candidate
    g=chosen.get("graduation_evidence")or{}
    ink=g.get("shaft_ink")or{}
    anchors=g.get("anchors")or[]
    if (not chosen.get("unit_bbox") or chosen.get("unit")not in ('V','A','mV','mA','µA','kV')
        or chosen.get("multiplier")not in (None,1) or chosen.get("terminal_range") or
        chosen.get("active_range")or chosen.get("unit_inferred") or chosen.get("alarm")
        or len(anchors)<4 or sum(m["ocr_votes"]>=3 for m in anchors)<4 or
        g.get('confirming_views',0)<1 or g.get("agreement",0)<4 or
        ink.get('connected',0)<.81 or g.get('shaft_support',0)<.94 or
        not 46<g.get('sweep_deg',0)<146 or
        not marker(b,chosen.get('pivot_xy_normalized'),.22) or
        not all(marker(b,m['tick'],.13)and marker(b,m['numeral'],.13) for m in anchors)):return
    values=[m["value"]for m in anchors]
    if min(np.diff(values))<=0 or min(values)>chosen["value"] or max(values)<chosen["value"]:return
    return dict(chosen,classification=decision,focus_reason="dominant_window_and_verified_shaft",
          _fast_electrical_finalized=True)


def only_verified_window(reader,image,prior):
    """Expose a well-read independent LCD while keeping unsolved gauges explicit."""
    if reader.lcd_screen is None or reader._over_budget():return
    groups=reg.pane_groups(image,reader.lcd_screen,reader._over_budget)
    groups=[g for g in groups if g['rowscore']>.36 and g['panescore']>.38]
    if any(not valid_box(ch.get("bbox")) for ch in prior["channels"]):return
    groups=[g for g in groups if all(reg.coverage(g["rect"],ch["bbox"])<=.22 for ch in prior["channels"])]
    if len(groups)!=1:return
    group=groups[0]
    pair=reg.networks(reader)
    if not pair or reader._over_budget():return
    q=reg.read_pane(reader,image,screen_photometry.neutral(),group,pair,orient=1)
    if not q or reader._over_budget():return
    evidence=q.get('screen_review')or{}
    if (not live_reading(q) or not q.get('unit_bbox')or not reg.within(q['unit_bbox'],group['rect'])
        or evidence.get('consistent',0)<12 or evidence.get('dominance',0)<.82
        or (q.get('unit_checks') or {}).get('matched_crops',0)<6):return
    return dict(q,unresolved_dials=[ch['bbox'] for ch in prior['channels']],
                focus_reason="only_verified_independent_window",previous_reason=prior.get('reason'))
