"""Choose one full-frame route from inexpensive independent object proposals.

No camera identity, expected instrument count, station reference or file
metadata. Boxes are used only to check the possible presence of another
instrument. A classification never serves as reading evidence.
"""
import numpy as np
from . import electrical_locator as el, emitting_rows as er


def inspect(reader,image):
    if reader._over_budget():return
    w,h=image.shape[1::-1]
    if min(w,h)<48 or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:return
    result=dict(size=[w,h],family=reader.family.classify(image))
    if reader._over_budget():return
    if result["family"]["family"]=='liquid_column' and result["family"]["score"]>=.93:return result
    if reader.lcd_screen is not None:result['panes']=reader.lcd_screen.detections(image)
    for key,attr,res in (('face','electrical_faces',512),('cab','cabinet_faces',896)):
        if reader._over_budget():return
        detector=getattr(reader,attr,None)
        if detector is not None:
            result[key]=el.proposals(detector,image,reader.device,resolution=res)
    for key,attr,res in (('raw','control_screen',672),('micro','pixel_screen',960)):
        if reader._over_budget():return
        models=getattr(reader,attr,None)
        if models:
            result[key]=[dict(rect=er.bounds(d['poly'],(w,h)),conf=d['conf'],
               category=d.get('category'),height=d['height'],width=d['width'],unit=d.get('unit_score'))
               for d in er.locate(models[0],image,reader.device,res)]
    return result


def size(b):
    return (b[2]-b[0])*(b[3]-b[1])


def inside(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))/max(1e-8,size(a))


def common(a,b):
    return max(inside(a,b),inside(b,a))>.51


def distinct(items):
    kept=[]
    for prob,box in sorted(items,key=lambda item:-item[0]):
        if not any(common(box,b)for _,b in kept):kept.append((prob,box))
    return kept


def matrix_scene(reader, image, layout):
    """Decode a regular dot grid before attempting every dial and OCR engine.

    Only use the short path when every proposed object belongs to a decoded
    screen. Mixed scenes and unresolved fields still get a full inspection.
    """
    if not layout or layout["family"]["family"] == "liquid_column":
        return
    faces, panes, rows = features(layout)
    if faces or reader._over_budget():
        return
    from . import matrix_fields
    empty = dict(kind="unknown", status="unreadable", value=None, reason="display_not_found")
    result = matrix_fields.recover(image, empty, reader._over_budget)
    readings = result.get("instruments") or []
    if len(readings)<2 or not all(r.get("unit") and r.get("panel_bbox") and
            r.get("threshold_agreement",0)>=2 for r in readings):
        return
    if any(not any(inside(b,r["panel_bbox"])>.7 for r in readings) for _,b in panes):
        return
    if any(not any(common(b,r["bbox"]) for r in readings) for _,b in rows):
        return
    return result


def glass_scene(reader, image, layout, prior=None):
    """Try glass-only OCR for a timed bank of displays or a failed full read."""
    from . import panel_display
    if not layout or reader._over_budget():
        return prior
    faces,panes,lines=features(layout)
    if (faces or not panes or layout['family']['family'] not in ('digital','unknown')
            or (prior is None and len(panes)<2)):
        return prior
    if prior is not None:
        from .scene_validation import protected
        if protected(prior) or not panel_display._panel_eligible(prior):
            return prior
    if any(not any(inside(b,glass)>.7 for _,glass in panes) for _,b in lines):
        return prior
    ocr=getattr(getattr(reader,"pointer",None),"ocr",None)
    rows=panel_display.read_glass_rows(image,panes,ocr,reader._over_budget)
    if not rows or reader._over_budget():
        return prior
    if prior is None:
        if (any(not any(inside(r["bbox"],glass)>.7 for r in rows) for _,glass in panes) or
                any(not any(common(b,r["bbox"]) for r in rows) for _,b in lines)):
            return
    out=panel_display.publish(rows,prior or {})
    return dict(out,review_required=True,optical_only=True,estimate_only=True,measurements=[],alarm=None)


def isolated_led(p, layout):
    """Does one high-support emitting row exhaust the observed layout?"""
    if (not layout or p.get("read_path")!="led_row_color_ctc" or
            p.get("status")!="candidate" or p.get("displays_found")!=1 or
            p.get("weakest_glyph_support",0)<.95 or
            any(p.get(k) for k in ("instruments","channels","display_state","unit_conflict"))):
        return False
    b=p.get("bbox")
    if b is None or len(b)!=4 or size(b)<.08:
        return False
    faces, panes, rows=features(layout)
    return (not faces and not panes and layout["family"]["family"]=="digital"
            and all(inside(r,b)>.75 for _,r in rows))


def emission_view(image):
    """Find a dominant, isolated luminous row. Normalize hue without moving pixels."""
    import cv2
    h,w=image.shape[:2]
    if min(h,w)<24:
        return
    thumb=image[::max(1,h//300),::max(1,w//400)].astype(np.int16)
    peak=thumb.max(axis=2)
    color=(peak>95)&(peak-thumb.min(axis=2)>50)
    if color.mean()<.002 or color.mean()>.4:
        return
    lead=np.argmax(thumb,axis=2)
    channel=int(np.argmax(np.bincount(lead[color],minlength=3)))
    mask=color&(lead==channel)
    if mask.sum()<.8*color.sum():
        return
    band=np.flatnonzero(mask.mean(axis=1)>.015)
    if not len(band) or np.ptp(band)>len(thumb)*.86:
        return
    if channel==2:
        return image
    return cv2.merge([image[:,:,i] for i in range(3) if i!=channel]+[image[:,:,channel]])


def emitting_row(reader,image,layout,*,retry=False):
    """Use colour and luminance transcriptions with independently located boxes."""
    from .industrial_led import red_window
    from .led_rows import select_reading, check_edge_repeat
    from .led_panel import panel_windows, clipped_neighbour
    from .preview_checks import led_fits
    if (not layout or layout["family"]["family"] not in ("digital","unknown")
            or reader._over_budget() or multiple(layout)):
        return
    faces,panes,rows=features(layout)
    if faces or panes or len(rows)>1:
        return
    view=emission_view(image)
    if view is None or (view is image)==retry:
        return
    red=red_window(view)
    if red is None:
        return
    windows=panel_windows(view)
    if len(windows)>1 or (windows and clipped_neighbour(view,windows[0][0])):
        return
    dig=reader.digital
    proposals=dig.lit_rows.evidence(view,dig.led,red)
    if len(proposals)!=2 or reader._over_budget():
        return
    a,b=[v["bbox"] for v in proposals]
    if min(inside(a,b),inside(b,a))<.5 or (rows and not common(rows[0][1],a)):
        return
    matched=select_reading(proposals)
    if not matched:
        return
    text,support=matched
    digits=text.lstrip("+-").replace(".","")
    if (len(digits)<2 or support<.9 or not led_fits({"bbox":a},layout)
            or sum(s==text for v in proposals for s,_ in v["gray"])<2
            or sum(s==text for s,_ in proposals[1]["color"])<2):
        return
    revised=check_edge_repeat(view,proposals,text,(dig.lit_rows,dig.led))
    if revised and revised[0]!=text:
        return
    return dict(kind="digital",status="candidate",text=text,value=float(text),digit_string=digits,
                bbox=a,displays_found=1,weakest_glyph_support=float(support),unit=None,
                read_path="led_row_color_ctc",decimal_method="color_ctc_consensus",
                hue_normalized=retry,instrument_type="digital_meter",classification=layout["family"],
                review_required=True,optical_only=True,estimate_only=True,measurements=[],
                alarm=None,acceptance_passed=False)


def calibrated_single(p, layout):
    """Avoid re-solving an isolated calibrated scale from scratch.

    Require the current needle to be interpolated between two physical marks
    and an independent, complete scale. Approximate or extrapolated readings
    and frames with other proposed windows always go through the full review.
    """
    if (not layout or any(features(layout)) or p.get("kind")!="pointer" or
            p.get("status")!="candidate" or not p.get("unit") or
            p.get("quantity")!="pressure" or p.get("multiplier",1)!=1):
        return False
    from .scene_validation import protected
    from .measurement_units import needs_review
    if protected(p) or needs_review(p) or p.get("channels") or p.get("instruments"):
        return False
    cal=p.get("scale_evidence") or {}
    interp=p.get("local_scale_interpolation") or {}
    bounds=interp.get("anchor_values") or []
    valid=(cal.get("physical_marks") and cal.get("center_reliable") and
           len(cal.get("marks") or [])>=3 and cal.get("unit")==interp.get("unit")==p["unit"] and
           interp.get("value")==p.get("value") and len(bounds)==2 and
           all(isinstance(v,(float,int)) and np.isfinite(v) for v in (*bounds,p.get("value"))))
    return bool(valid and min(bounds)<p["value"]<max(bounds))


def corroborated_panel(reader,image,staged):
    """Re-read a lone verified dial in a second crop after all windows have been tried."""
    from . import instrument_scene as scene, verified_dial
    rows=staged.get("localized") or ()
    if len(rows)!=1 or staged.get("displays") or staged.get("covered_stops") or reader._over_budget():
        return
    item=rows[0]
    box=item.get("proposal_bbox")
    if (not scene.valid_box(box) or not verified_dial.supported(item, box) or
            item.get("multiplier_evidence") or item.get("variable_range") or
            item.get("scale_selection_uncertain") or item.get("unit_evidence") not in
            ("verified_panel_caption","printed_face_and_unit_crops","isolated_microprint")):
        return
    other=scene.expanded(box,.08)
    if np.allclose(box,other):
        return
    check=scene.localized(reader,image,other)
    if check and not reader._over_budget() and verified_dial.agree(item,check,other):
        return dict(item,focus_reason="independent_panel_crops",
                    target_evidence=dict(accepted_box=box,second_value=check["value"],second_bbox=other))


def features(info):
    faces=distinct([(d['score'],d['bbox'])for k in ('face','cab')for d in info.get(k,())
                if d['score']>.41 and size(d['bbox'])<.72 and (d["score"]>.67 or
                    (min(d['bbox'][:2])>.003 and max(d['bbox'][2:])<.997))])
    panes=distinct([(score,b)for c,score,b in info.get('panes',())if c==0 and score>.44])
    rows=distinct([(d['conf'],d['rect'])for k in ('raw','micro')for d in info.get(k,())
                        if d['conf']>.46])
    return faces,panes,rows


def multiple(info):
    if not info:return False
    kind=info['family']['family']
    if kind=='liquid_column' and info['family']['score']>=.93:return False
    faces,panes,rows=features(info)
    # Multiple numerical fields within a single pane can be e.g. voltage
    # and frequency. Keep them with the single-screen layout reader.
    reliable=[(p,b)for p,b in rows if p>=.56 and (size(b)>.0006 or p>.73)]
    if len(panes)>=1 and kind=="digital" and panes[0][0]>.54:
        primary=panes[0][1]
        prominent=[(p,b)for p,b in reliable if inside(b,primary)>.55]
        if prominent:
            scale=size(prominent[0][1])
            if not any(inside(b,primary)<.2 and size(b)>(.105 if p>=.72 else .25)*scale and p>.59 for p,b in reliable):
                # Selector dials usually lie directly below the display.
                aligned=all(abs(b[0]+b[2]-primary[0]-primary[2]) < .84*(primary[2]-primary[0])
                            for p,b in faces if p>.6)
                if aligned and not any(c>.56 for c,_ in panes[1:]):return False
    for i,(p,b)in enumerate(reliable):
        for q,c in reliable[i+1:]:
            if size(c)<.18*size(b) or size(b)<.18*size(c):continue
            if p<.59:continue
            if any(inside(b,r)>.78 and inside(c,r)>.78 for _,r in panes):continue
            return True
        if p>=.61 and any(s>.55 and not common(b,f)for s,f in faces):return True
    if len(faces)>=2 and faces[0][0]>.53:return True
    if faces and faces[0][0]>.65 and kind in ('pointer','unknown','other'):
        # Two similarly sized faces often share a horizontal or vertical axis.
        # Keep a weak response for the sibling when the geometry is compelling.
        a=faces[0][1]
        for x in info.get("cab",()):
            b=x["bbox"]
            if x["score"]<.27 or common(a,b) or min(b[:2])<.002 or max(b[2:])>.998:continue
            w=np.subtract(a[2:],a[:2])
            ratio=np.subtract(b[2:],b[:2])/w
            offset=abs(np.add(a[2:],a[:2])-np.add(b[2:],b[:2]))*.5/w
            if (min(ratio)>.63 and max(ratio)<1.57 and min(offset)<.30
                and .82<max(offset)<3.4):return True
    if faces and kind=='pointer':
        # Single off-axis dial with plausible room for another similar window.
        score,b=faces[0]
        if score>.5 and size(b)<.135 and max(abs(b[0]+b[2]-1),abs(b[1]+b[3]-1))>.4:return True
    if len(panes)>1 and panes[0][0]>.62 and panes[1][0]>.48:return True
    if kind in ('unknown','pointer') and any(
        item.get('category')==0 and item['conf']>.74 and size(item['rect'])<.052
        for head in ('raw','micro')for item in info.get(head,())):return True
    if rows and kind not in ('digital','liquid_column') and rows[0][0]>.66 and size(rows[0][1])<.013:
        return True
    return False



def likely_dial(info):
    if not info or not info.get('face'):return []
    family=info["family"]
    if family["family"]=="liquid_column":return []
    if family["family"]=="digital" and family["score"]>=.87:return []
    faces,panes,rows=features(info)
    if (any(p>.48 for p,b in rows)or any(c==1 and p>.45 for c,p,b in info.get('panes',()))):return []
    # Use the two networks as independent crops. A numerical scale
    # window by itself can also be a switch or printed LCD surround.
    pairs=[]
    for case in info.get("face",()):
        b=case['bbox']
        if case["score"]<.61 or size(b)>.23 or min(b[:2])<.01 or max(b[2:])>.99:continue
        if not any(d['score']>=.66 and min(inside(b,d["bbox"]),inside(d["bbox"],b))>.57
                   for d in info.get("cab",())):continue
        pairs.append((case['score'],b))
    return pairs


def direct(reader,image,info):
    """A tiny but legible instrument is preferable to a full-frame OCR pass.
    Require direct labels, the same independent unit and direction, and exactly
    one coherent scale. Do not attempt to resolve an external range here.
    """
    from . import instrument_scene as ss, verified_dial as vd
    faces=likely_dial(info)
    inverted=False
    if reader._over_budget() or not info:return
    family=info.get("family",{}).get("family")
    fine=getattr(reader,"electrical_faces",None)
    if (not faces and fine is not None and family in ('unknown','pointer') and
        not any(features(info)) and max(image.shape[:2])>=640):
        import cv2
        inv=cv2.bitwise_not(image)
        dark=[]
        for f in el.proposals(fine,inv,reader.device,resolution=704):
            box=f['bbox']
            if (f['score']<.65 or size(box)>.13 or min(box[:2])<.01 or max(box[2:])>.99):continue
            x,y,r,l=np.rint(np.asarray(box)*np.tile(image.shape[1::-1],2)).astype(int)
            if min(r-x,l-y)<60:continue
            gray=cv2.cvtColor(image[y:l,x:r],cv2.COLOR_BGR2GRAY)
            if np.median(gray)<119 and np.percentile(gray,98)-np.median(gray)>38:
                dark.append((f["score"],box))
        if len(dark)==1 and not reader._over_budget():
            second=el.proposals(fine,inv,reader.device,resolution=896)
            if any(m["score"]>.7 and min(inside(m["bbox"],dark[0][1]),inside(dark[0][1],m["bbox"]))>.68
                    for m in second):
                faces=dark
                inverted=True
    if len(faces)!=1 or reader._over_budget():return
    score,b=faces[0]
    if family=='digital' and getattr(reader,"gpu",False):
        # Near a digit/scale conflict, single-pixel box changes can remove
        # one digit and flip the route. Verify these rare crops on the same
        # backend, without switching the parent reader's GPU models.
        from .auto_reader import AutoMeterReader
        host=AutoMeterReader(root=reader.root,gpu=False)
        host._deadline=reader._deadline
        return direct(host,image,info)
    if family=='digital' and fine is not None and max(image.shape[:2])>=720:
        fine_boxes=el.proposals(fine,image,reader.device,resolution=896)
        close=[m for m in fine_boxes if m['score']>.72 and min(inside(b,m['bbox']),inside(m['bbox'],b))>.78]
        if len(close)!=1 or reader._over_budget():return
        b=close[0]['bbox']
        score=close[0]['score']
    q=ss.localized(reader,image,b)
    # A few pixels of margin can clip just the top of the numbering.
    # Keep the geometry checks intact. Ask for the full area with padding
    # and confirm against a second crop, even if the first OCR was weak.
    if (family=="digital" and not reader._over_budget() and q and
            not vd.supported(q,b) and q.get("quantity") in ("voltage","current") and
            q.get('unit_evidence')=="isolated_microprint" and vd.supported(q,b,repeat=True)):
        expanded=ss.expanded(b,.12)
        more=ss.localized(reader,image,expanded)
        if more and vd.supported(more,expanded) and vd.agree(more,q,b):
            q,b=more,expanded
    if not q or reader._over_budget() or not vd.supported(q,b):return
    markings=q['graduation_evidence']
    if q.get('unit_evidence')not in ('printed_face_and_unit_crops','verified_panel_caption','isolated_microprint'):return
    if (q.get("multiplier_evidence") or q.get('active_terminal') or q.get("terminal_range")
         or q.get("scale_selection_uncertain") or q.get('unit_conflict') or q.get('variable_range')):return
    if q.get('quantity')=='pressure':
        if markings.get('sweep_deg',0)<=175 or markings.get('agreement',0)<3:return
        if not ss.marker(b,q.get('pivot_xy_normalized'),.04):return
        if sum(v.get('ocr_votes',0)>=2 for v in markings['anchors'])<4:return
    elif q.get("quantity")in ("current","voltage"):
        if (len(markings['anchors'])<5 or markings.get('sweep_deg',0)>=145 or
            q.get("unit_evidence")!="isolated_microprint" or (q.get("unit_checks")or{}).get("matches",0)<12
            or q.get('unit')not in ('A','V') or info.get("family",{}).get("family")!="digital"):return
    else:return
    ink=markings.get("shaft_ink")or{}
    if ink.get('connected',0)<.91 or markings.get('shaft_support',0)<.94:return
    # A supplementary crop with a different margin must give the same
    # reading, including decimal scale, on the same physical gauge.
    if inverted and q.get("quantity")!="pressure":return
    # A second crop with a wider margin on a dark case includes the outer rim.
    other=ss.expanded(b,.075 if inverted else .035)
    candidate=ss.localized(reader,image,other)
    if reader._over_budget():return
    if (not candidate or not vd.agree(q,candidate,other)) and family=="digital":
        other=ss.expanded(b,.12)
        candidate=ss.localized(reader,image,other)
    if not candidate or reader._over_budget() or not vd.agree(q,candidate,other):return
    return dict(q,focus_reason="independent_dial_crops",target_evidence=dict(
        accepted_box=b,confidence=score,second_value=candidate['value'],second_bbox=other))



def restore_single(prior,staged):
    """Confirm an early isolated observation after the single reader.
    Never replace the main row with a secondary field, or transfer units
    across rows. Keep selection/range lockouts even if there is a good crop.
    """
    from . import instrument_scene as scene
    from .field_rows import protected
    if (not staged or prior.get("kind")=="linear" or prior.get("selected_channel") is not None
            or prior.get("status") not in ("candidate","unreadable")
            or any(prior.get(k) for k in ("channels","instruments","display_state","state","alarm","station_id",
                "terminal_range","active_terminal","active_range","configured_range",
                "value_bounds","ambiguous_scale","scale_selection_uncertain","ambiguous_target",
                "requested_quantity","requested_quantities","unit_conflict","acceptance_passed"))):return prior
    candidates=staged.get("localized") or staged.get("displays") or ()
    if len(candidates)!=1:return prior
    candidate=candidates[0]
    if not scene.live_reading(candidate):return prior
    if prior.get("target_face"):
        # The single reader may have chosen a dial in an automatic panel
        # inspection. Preserve that observation, and return a second, fully
        # separate luminous row only when its position and reading are stable.
        target=prior.get('target_face')
        checks=candidate.get('sequence_checks') or {}
        rect=scene.location(candidate)
        if (not isinstance(target,dict) or not scene.valid_box(target.get('bbox'))
                or not scene.valid_box(prior.get('bbox')) or not scene.valid_box(rect)
                or prior.get('kind')!='pointer' or not scene.live_reading(prior)
                or not scene.same(prior['bbox'],target['bbox'])
                or prior.get('read_path')!='dashboard_landmarks_and_shaft'
                or not prior.get('estimate_only') or not prior.get('tip_xy_normalized')
                or not scene.marker(target['bbox'],prior['tip_xy_normalized'])
                or candidate.get('kind')!='digital' or candidate.get('read_path')!='control_window'
                or candidate.get('unit_conflict') or candidate.get('display_state') or candidate.get('alarm')
                or '.'not in (candidate.get('text')or'') or checks.get('contested')
                or checks.get('high',0)<5 or checks.get('raw',0)<25
                or checks.get('light',0)<18 or checks.get('median',0)<.96
                or checks.get('share',0)<.72 or candidate.get('confidence',0)<.77
                or max(inside(rect,q) for q in (prior['bbox'],target['bbox']))>0.):return prior
        return scene.publish([prior,candidate],prior)
    if prior.get("value") is None:
        if (protected(prior) or prior.get('observed_unit') or prior.get('text') or
            prior.get('reason') not in ('unsupported_or_uncertain_meter_family','display_not_found',
                'unverified_shaft_or_scale','Need one isolated dial','Uncertain dial keypoints',
                'need at least three visible scale labels','multiple_displays')):return prior
        if prior.get('reason')=='multiple_displays' and (
            not candidate.get('unit') or not scene.same(prior.get('screen_bbox'),scene.location(candidate))):return prior
        return dict(candidate,previous_reason=prior.get('reason'),focus_reason='only_verified_window')
    a,b=scene.location(prior),scene.location(candidate)
    if a is None or b is None:return prior
    if scene.duplicate_reading(prior,candidate):
        if prior.get('kind')==candidate.get('kind')=='digital' and scene.same(a,b):
            rows=[prior]
            scene.restore_displays(rows,[candidate])
            return rows[0]
        if scene.prefer_local(prior,candidate) and not prior.get("multiplier_evidence"):
            return dict(candidate,previous_observation=dict(value=prior['value'],unit=prior.get('unit'),
                                                            read_path=prior.get('read_path')))
        return prior
    if prior.get('kind')==candidate.get('kind')=='digital' and (scene.same(prior.get('screen_bbox'),b) or scene.same(a,candidate.get('screen_bbox'))):return prior
    if prior.get('kind')==candidate.get('kind')=='digital':
        # A secondary frequency number on one LCD is not a second instrument.
        if not (prior.get("screen_bbox") and candidate.get("screen_bbox")):return prior
        if common(prior['screen_bbox'],candidate['screen_bbox']):return prior
    if prior.get('kind')!=candidate.get('kind'):
        pointer,display=(prior,candidate) if prior.get("kind")=="pointer" else (candidate,prior)
        if common(a,b) and not scene.separated_support(pointer,display):return prior
    return scene.publish([prior,candidate],prior)



def single_window(layout,staged):
    """Only bypass global OCR for a confirmed numeric display in a wider scene.

    A second valid reading, competing complete face, valid LCD pane outside
    this row, or a second set of readable digits must reach the full reader.
    """
    from . import instrument_scene as scene
    if (not staged or not layout or layout['family']['family'] not in ('pointer','unknown')
        or len(staged.get("displays",()))!=1 or len(staged.get("localized",()))>1):return
    q=staged["displays"][0]
    rect=scene.location(q); text=q.get('text') or ""
    if (not scene.live_reading(q) or not scene.valid_box(rect) or q.get('kind')!="digital"
        or q.get("status")!="candidate" or size(rect)>.055 or q.get('unit_conflict')
        or q.get('channels') or q.get("display_state") or q.get("alarm")
        or '.' not in text or sum(v.isdigit() for v in text)<3):return
    faces,panes,rows=features(layout)
    if any(p>.56 and not common(box,rect) and min(box[:2])>.003 and max(box[2:])<.997 for p,box in faces):return
    if any(p>.48 and not common(box,rect)for p,box in panes+rows):return
    if not any(p>.73 and inside(rect,box)>.63 and inside(box,rect)>.52 for p,box in rows):return
    checks=q.get("sequence_checks") or {}
    if q.get('read_path')=="control_window":
        if (checks.get("agree",0)<3 or checks.get("high",0)<3 or checks.get("raw",0)<14
            or checks.get('share',0)<.57 or checks.get('median',0)<.94 or checks.get("contested")
            or checks.get('ink',0)+checks.get('light',0)<9 or q.get('confidence',0)<.72):return
        if not q.get('unit') and not (size(rect)<.009 and layout['family']['family']=='pointer'):return
    elif q.get("read_path")=="perspective_led_row":
        if (not q.get("unit") or not q.get("unit_bbox") or checks.get("consistent",0)<4
            or checks.get("spectrum_count",0)<3 or checks.get('median',0)<.96
            or checks.get("optical_checks",0)<10):return
    else:return
    return dict(q,focus_reason="isolated_display_on_panel")



def one_verified_panel(staged, layout):
    """A second, unreadable panel must not erase a verified adjacent one."""
    from . import instrument_scene as scene
    items=staged.get('localized') or ()
    if not layout or len(items)!=1 or staged.get('displays'):return
    p=items[0];b=p.get('proposal_bbox')
    if (not scene.live_reading(p) or p.get('kind')!='pointer' or not scene.valid_box(b)
        or size(b)>.15 or p.get('unit_evidence')!='verified_panel_caption'
        or p.get('quantity')not in ('voltage','current') or not scene.valid_box(p.get('unit_bbox'))
        or not scene.reg.within(p['unit_bbox'],b)
        or any(p.get(key) for key in ('unit_conflict','alarm','active_terminal','active_range',
                  'terminal_range','scale_selection_uncertain','ambiguous_scale','target_face'))):return
    checks=p.get("unit_checks") or {}
    if (checks.get('views',0)<12 or min((checks.get(c)or{}).get("score",0) for c in ('primary','check'))<.77):return
    if p.get("multiplier")not in (1,None)and not checks.get("factor_text"):return
    g=p.get("graduation_evidence")or{}
    if len(g.get("anchors",()))<4 or g.get("confirming_views",0)<2 or g.get("shaft_support",0)<.91:return
    if (g.get('shaft_ink')or{}).get('connected',0)<.78:
        if g.get("endpoint_alignment",{}).get("verified_texts",0)<4:return
    # Recognizable panel pairs should have comparable size and alignment,
    # even when the other dial is too dim to read.
    peers=[]
    ranges=layout.get('cab',[])+layout.get("face",[])
    for item in ranges:
        a=item["bbox"]
        if item["score"]<.34 or common(a,b) or not scene.valid_box(a):continue
        w=np.subtract(b[2:],b[:2])
        ratio=np.subtract(a[2:],a[:2])/w
        offset=abs(np.add(a[2:],a[:2])-np.add(b[2:],b[:2]))*.5/w
        if min(ratio)>.6 and max(ratio)<1.65 and min(offset)<.36 and .75<max(offset)<2.3:
            peers.append(a)
    if peers:return dict(p,focus_reason='verified_panel_with_unresolved_neighbor',
                         other_unconfirmed_boxes=[a for _,a in distinct([(1.,v)for v in peers])])



def isolated_sector(layout):
    """Single face, no readable electronic rows. A dark switch elsewhere
    can prompt panel scanning but it must never count as supporting a scale.
    """
    if not layout or layout["family"]["family"]!="pointer" or layout["family"]["score"]<.91:return
    faces,panes,rows=features(layout)
    if len(faces)!=1 or rows or any(c==1 and p>.42 for c,p,b in layout.get("panes",())):return
    score,b=faces[0]
    if (score<.57 or not .012<size(b)<.32 or any(p>.71 and not common(b,box)for p,box in panes)
        or any(d["score"]>.42 and not common(b,d["bbox"]) for name in ('face','cab') for d in layout.get(name,()))):return
    return b


def verified_arc(reader,image,staged,layout):
    if not staged or staged.get('displays') or staged.get("localized") or reader._over_budget():return
    b=isolated_sector(layout)
    if b is None:return
    from . import open_arc
    request=dict(kind="pointer",status="unreadable",reason="unverified_shaft_or_scale",value=None,unit=None)
    q=open_arc.review(image,request)
    if (q is request or reader._over_budget() or q.get("unit_source")!="polar_voltage_legend"
            or not q.get("bbox") or inside(b,q["bbox"])<.72 or q.get("value") is None):return
    trials=q.get("arc_evidence")or[]
    if (len(trials)<2 or any(len(t.get('labels',()))<4 or t.get('support',0)<3 or
            t.get('subdivisions',0)<2 or t.get('step',0)<=0 for t in trials)):return
    for t in trials:
        if (t['labels']!=trials[0]['labels'] or t['subdivisions']!=trials[0]['subdivisions']
            or abs(t['value']-q['value'])>.12*t['step']/t['subdivisions']):return
    return dict(q,focus_reason="single_verified_graduated_arc",classification=layout["family"])


def verified_window(staged,layout):
    from . import instrument_scene as scene
    if (not staged or not layout or len(staged.get("displays",()))!=1 or
            len(staged.get('localized',()))!=1):return
    q=staged["displays"][0]
    if (q is not staged["localized"][0] or q.get('read_path')!="complete_screen_context"
            or q.get("kind")!="digital" or q.get("status")!="candidate"
            or not scene.live_reading(q) or not q.get("unit") or not scene.valid_box(q.get("unit_bbox"))
            or q.get('unit_source')!="visible_display_glyph" or q.get("screen_confidence",0)<.77
            or q.get('channels') or q.get('unit_conflict') or q.get("alarm")
            or q.get("display_state") or q.get("displays_found")!=1):return
    screen=q.get("screen_bbox")
    rect=q.get("primary_row_bbox")
    if (not scene.valid_box(screen)or not scene.valid_box(rect)or size(screen)>.15 or
            inside(rect,screen)<.90 or inside(q["unit_bbox"],screen)<.80):return
    faces,panes,rows=features(layout)
    if (any(not common(b,screen) and p>.70 for p,b in faces)or
           any(not common(b,screen) for p,b in rows+panes) or
           not any(p>.65 and inside(b,rect)>.67 and inside(rect,b)>.67 for p,b in rows)):return
    g=q.get('screen_review')or{}
    test=q.get('unit_checks')or{}
    if (not g.get("pane_verified") or g.get("dominance",0)<.94 or g.get("consistent",0)<10
        or g.get("row_detector",0)<.74 or g.get("decimal_votes",0)<6 or
        test.get("matched_crops",0)<10 or test.get("prefix_quality",0)<.96):return
    return dict(q,focus_reason="verified_screen_and_unit")
