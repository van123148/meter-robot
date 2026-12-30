"""Associate a reading with a physical dial before using its local tick interval."""
import re

import cv2
import numpy as np

from . import sector_print, unread_dial
from .circular_reading import legends
from .dashboard_panel import place
from .dial_labels import printed_unit
from .electrical_scene import proposals
from .lcd_screen_locator import area, intersection, iou
from .measurement_units import UNIT_QUANTITY, inspection_result, live_reading, quantity_matches, screen_unit, unit_labels
from .unit_glyph import isolated_glyph


def assigned_box(prior):
    face=prior.get('target_face') or {}
    explicit=face.get('source') in ('station_roi','operator_roi','verified_dial_target')
    visible=face.get('unit') or face.get('visible_rpm') or face.get('visible_multiplier')
    # A detector-only tachometer hypothesis on a socket is not an instruction
    # from the station to read that socket. Reconsider the other physical faces.
    if not explicit and not visible and (not live_reading(prior) or face.get('detector_class')):
        return None
    return face.get('bbox')


def outside_selected_dial(prior):
    owner=assigned_box(prior)
    if (prior.get('kind')!='pointer' or not live_reading(prior) or owner is None
            or prior.get('channels') or prior.get('scale_selection_uncertain')):return False
    if prior.get('pivot_xy_normalized') is None or prior.get('tip_xy_normalized') is None:return False
    box=np.asarray(owner);margin=(box[2:]-box[:2])*.07
    points=np.array([prior['pivot_xy_normalized'],prior['tip_xy_normalized']])
    # A partly occluded or edge-on centre alone is insufficient. The entire
    # observed shaft must be on the same exterior side of the assigned face.
    return bool(np.any(np.all(points<box[:2]-margin,axis=0)|np.all(points>box[2:]+margin,axis=0)))


def eligible(prior):
    if outside_selected_dial(prior):return True
    if prior.get('value') is not None or prior.get('status')!='unreadable':return False
    if any(prior.get(k) for k in ('channels','display_state','scale_selection_uncertain','active_range','active_terminal','ambiguous_scale')):return False
    if prior.get('reason') in ('undivided_scale_interval','multiple_displays','multiple_matching_measurements'):return False
    return (prior.get('kind') in ('pointer','unknown') or
            (prior.get('kind')=='digital' and prior.get('reason')=='display_not_found' and
             prior.get('screen_bbox') is not None and not prior.get('primary_row_bbox')))


def same_face(a,b,*,partial=False):
    a,b=np.asarray(a),np.asarray(b)
    if iou(a,b)>=.70:return True
    smaller=min(area(a),area(b));larger=max(area(a),area(b))
    if smaller<=0 or smaller<(.20 if partial else .32)*larger:return False
    delta=abs((a[:2]+a[2:]-b[:2]-b[2:])*.5)
    return (intersection(a,b)>.81*smaller and
            np.all(delta<(.36 if partial else .27)*np.minimum(a[2:]-a[:2],b[2:]-b[:2])))


def regions(image,prior,reader,alternatives=None):
    size=np.array(image.shape[1::-1]);scale=np.tile(size,2);full=np.r_[0,0,size]
    loc=prior.get('localization') or {}
    face=reader.electrical_reviewer.face
    global_boxes=proposals(image,face,reader.device,False)
    owner=assigned_box(prior)
    scans=[] if owner is None else [(np.rint(np.asarray(owner)*scale),'target',1.)]
    scans.extend((b,'window',s) for s,b in global_boxes if s>=.35)
    scans.extend((np.rint(np.asarray(b)*scale),'face',.5) for b in loc.get('face_boxes',[]))
    scans.extend((b,'tile',s) for s,b in proposals(image,face,reader.device,True) if s>=.37)
    if not scans and not loc.get('pose_boxes'):return []
    scans.extend((np.rint(np.asarray(b)*scale),'pose',.4) for b in loc.get('pose_boxes',[]))
    boxes=[]
    for box,source,score in scans:
        box=np.clip(np.rint(box),[0,0,0,0],scale).astype(int);w,h=box[2:]-box[:2]
        if min(w,h)<40 or not .35<w/h<3.5:continue
        match=next((b for b,s,_ in boxes if same_face(box,b,partial='tile' in (source,s))),None)
        if match is not None:
            if alternatives is not None:
                variants=alternatives.setdefault(tuple(match),[])
                if iou(box,match)<.95 and all(iou(box,v)<.95 for v in variants):variants.append(box)
            continue
        boxes.append((box,source,score))
    # Full-frame pose regressors often return an image-sized box for each needle.
    # Such boxes give no spatial evidence of separate targets.
    separate=[b for b,_,_ in boxes if area(b)<.65*area(full)]
    return [(b,s,c) for b,s,c in boxes if not (
        area(b)>.78*area(full) and any(intersection(b,o)>.83*area(o) for o in separate))][:6]


MODE_WITH_PREFIX=re.compile(r'(?:AC|DC)\s*[munµk]\s*[av]',re.I)


def printed_prefix(tile,words,ocr):
    """Read the full mode and unit together, preserving the physical glyphs' aspect."""
    hints=[(b[:2]+b[2:])/1100 for s,_,b in words if MODE_WITH_PREFIX.search(s)]
    if not hints:return None
    h,w=tile.shape[:2]
    size=(510,max(1,round(510*h/w)))
    view=cv2.resize(tile,size,interpolation=cv2.INTER_CUBIC)
    tokens=ocr.readtext(view,detail=1,min_size=5,text_threshold=.32,low_text=.16,width_ths=.13)
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    found=set()
    for polygon,text,_ in tokens:
        if not MODE_WITH_PREFIX.search(text):continue
        bounds=np.r_[np.min(polygon,axis=0),np.max(polygon,axis=0)]/np.tile(size,2)
        center=(bounds[:2]+bounds[2:])*.5
        if not any(np.linalg.norm(center-hint)<.075 for hint in hints):continue
        rect=bounds*np.tile([w,h],2);readings=[]
        for margin in (.10,.20):
            pad=(rect[3]-rect[1])*margin
            l,t,r,b=np.rint(np.clip(rect+[-pad,-pad,pad,pad],0,[w,h,w,h])).astype(int)
            if r<=l or b<=t:break
            crop=cv2.resize(gray[t:b,l:r],None,fx=56/(b-t),fy=56/(b-t),interpolation=cv2.INTER_CUBIC)
            rec=ocr.recognize(crop,horizontal_list=[[0,crop.shape[1],0,56]],free_list=[],
                              allowlist='ACDVvAmkMun',detail=1)
            if len(rec)!=1 or rec[0][2]<.70 or not MODE_WITH_PREFIX.fullmatch(rec[0][1]):break
            readings.append(screen_unit(rec[0][1]))
        if len(readings)==2 and readings[0] and readings[0]==readings[1]:found.add(readings[0])
    return next(iter(found)) if len(found)==1 else None


def central_unit(tile,words,ocr):
    h,w=tile.shape[:2]
    centers=[(s,c,(b[:2]+b[2:])/1100) for s,c,b in words]
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    glyphs=[]
    for width in (400,520):
        view=cv2.resize(gray,None,fx=width/w,fy=width/w,interpolation=cv2.INTER_CUBIC)
        glyph=isolated_glyph(view,centers)
        if glyph:glyphs.append(glyph)
    if (len(glyphs)==2 and glyphs[0][0]==glyphs[1][0] and min(g[1] for g in glyphs)>.78 and
            np.linalg.norm(np.subtract(glyphs[0][2],glyphs[1][2]))<.035):
        return glyphs[0][0]
    for s,c,b in words:
        if not re.search(r'(?:AC|DC)\s*[munµk]?[av]',s,re.I):continue
        if not np.all((np.asarray(b[:2]+b[2:])/1100>[.12,.15])&(np.asarray(b[:2]+b[2:])/1100<[.88,.85])):continue
        rect=b*np.array([w,h,w,h])/550;results=[]
        for margin in (.12,.24):
            pad=(rect[3]-rect[1])*margin
            l,t,r,z=np.rint(np.clip(rect+[-pad,-pad,pad,pad],0,[w,h,w,h])).astype(int)
            if r<=l or z<=t:break
            view=cv2.resize(gray[t:z,l:r],None,fx=56/(z-t),fy=56/(z-t),interpolation=cv2.INTER_CUBIC)
            tokens=ocr.recognize(view,horizontal_list=[[0,view.shape[1],0,view.shape[0]]],free_list=[],
                                 allowlist='ACDVvAmkMun0123456789',detail=1)
            if len(tokens)!=1 or tokens[0][2]<.65:break
            text=tokens[0][1]
            if not re.search(r'(?:AC|DC)',text,re.I):break
            results.append(screen_unit(text))
        if len(results)==2 and results[0] and results[0]==results[1]:return results[0]
    return None


def printed_face(tile,ocr):
    # Normalise perspective-compressed faces for lettering only. Shaft geometry
    # and the actual graduation positions are always measured in the original view.
    view=cv2.resize(tile,(550,550),interpolation=cv2.INTER_LINEAR)
    tokens=ocr.readtext(view,detail=1,min_size=5,text_threshold=.32,low_text=.16,width_ths=.13)
    words=[(text,float(c),np.r_[np.min(poly,axis=0),np.max(poly,axis=0)]) for poly,text,c in tokens]
    features=sector_print.gradients(tile)
    ring=sector_print.graduation_ring(features,[],0) if features else None
    local=words
    if ring is not None:
        center,radius,marks,_=ring
        size=np.array(features[0].shape[::-1])
        local=[item for item in words if np.linalg.norm((item[2][:2]+item[2][2:])*size/1100-center)<.79*radius]
    def named(s):
        cleaned=re.sub(r'^(?:D\.?C\.?|A\.?C\.?)\s*|\s*(?:D\.?C\.?|A\.?C\.?)$', '',s.strip(" .:'"),flags=re.I)
        return screen_unit(cleaned) or printed_unit(cleaned) or {'amperes':'A','p.s.i':'psi'}.get(cleaned.lower())
    central={u for s,c,_ in local if c>=.62 and (u:=named(s))}
    units={u for u,c,_ in unit_labels(words) if c>=.58}
    u,mult,_=legends(tokens)
    if u:units.add(u)
    for text,conf,_ in words:
        if conf<.64:continue
        unit=named(text)
        if unit:units.add(unit)
    if central and set(units)-central<={'%'}:units=central
    prefix=printed_prefix(tile,words,ocr)
    if prefix and all(unit.casefold()==prefix.casefold() for unit in units):
        units={prefix}
    elif len(units)!=1:
        confirmed=central_unit(tile,words,ocr)
        if confirmed and not units:units={confirmed}
    values=set();marks=[]
    for s,c,b in words:
        for word in s.split():
            word=word.strip("'[]()|")
            if c>=.46 and re.fullmatch(r'[+-]?\d{1,4}(?:[.,]\d{1,3})?',word):
                number=float(word.replace(',','.'));values.add(number)
                if len(s.split())==1 and c>=.66:
                    marks.append((number,(b[:2]+b[2:])/1100,c))
    return dict(unit=next(iter(units)) if len(units)==1 else None,graduations=len(ring[2]) if ring else 0,
                numbers=sorted(values),marks=marks,number_count=len(values),multiple_units=len(units)>1,
                verified_prefix=prefix,multiplier=mult)


def bezel_window(tile,box,frame_shape):
    h,w=tile.shape[:2];sf=400/max(w,h)
    gray=cv2.resize(cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY),None,fx=sf,fy=sf)
    circles=cv2.HoughCircles(cv2.GaussianBlur(gray,(5,5),1.3),cv2.HOUGH_GRADIENT,1.3,
                             min(gray.shape)*.24,param1=85,param2=35,
                             minRadius=round(min(gray.shape)*.25),maxRadius=round(max(gray.shape)*.61))
    if circles is None:return None
    fh,fw=frame_shape[:2]
    for x,y,r in circles[0]/sf:
        xlimit=.42 if box[0]==0 or box[2]==fw else .26
        ylimit=.42 if box[1]==0 or box[3]==fh else .26
        if abs(x-w*.5)>xlimit*w or abs(y-h*.5)>ylimit*h or 2*r<.57*min(w,h):continue
        cx,cy=box[:2]+[x,y]
        return np.rint(np.clip([cx-1.12*r,cy-1.12*r,cx+1.12*r,cy+1.12*r],
                       0,np.tile(frame_shape[1::-1],2))).astype(int)
    return None


def with_face_unit(q,identity):
    seen,printed=q.get('unit'),identity['unit']
    if seen and printed and seen!=printed:
        if printed!=identity.get('verified_prefix') or seen.casefold()!=printed.casefold():return None
    unit=printed or seen
    if not printed and seen and len(seen)>1 and UNIT_QUANTITY.get(seen) in ('current','voltage'):
        unit=None
    return dict(q,unit=unit,observed_unit=unit)


def bracket_result(reader,tile,identity):
    q=unread_dial.fan_read(tile,reader.pointer.ocr,local_confirmation=True,face_marks=identity.get('marks',()))
    if q is None:return None
    q=with_face_unit(q,identity)
    if q is None:return None
    unit=q['unit']
    return dict(kind='pointer',status='candidate',value=q['value'],unit=unit,
                observed_unit=unit,read_path=q['method'],estimate_only=True,confidence_calibrated=False,
                acceptance_passed=False,alarm=None,pivot_xy_normalized=q['axis'][0].tolist(),
                tip_xy_normalized=q['axis'][1].tolist(),pivot_kind=q['pivot'],
                anchor_values=q['bounds'],anchor_xy_normalized=q['points'].tolist(),scale_values=q['printed'])


def consistent_views(a,z,dimensions,box):
    if a.get('unit') and z.get('unit') and a['unit']!=z['unit']:return False
    source=a.get('scale_values') or a['anchor_values'];other=z.get('scale_values') or z['anchor_values']
    overlap=set(source)&set(other)
    if len(overlap)<2:return False
    span=min(np.ptp(source),np.ptp(other))
    if span<=0 or abs(a['value']-z['value'])>.025*span:return False
    xy=lambda q: np.array([q['pivot_xy_normalized'],q['tip_xy_normalized']])*dimensions
    first,second=xy(a),xy(z)
    rays=np.array([first[1]-first[0],second[1]-second[0]])
    lengths=np.linalg.norm(rays,axis=1)
    if min(lengths)<=0 or np.dot(*rays)/(lengths[0]*lengths[1])<np.cos(np.deg2rad(8)):return False
    diag=np.linalg.norm(box[2:]-box[:2]);offset=first[0]-second[0]
    if np.linalg.norm(offset)<=.085*diag:return True
    normals=np.column_stack((-rays[:,1],rays[:,0]))/lengths[:,None]
    return np.max(abs(normals@offset))<.035*diag and np.linalg.norm(first[1]-second[1])<.14*diag


def local_grid_value(angles,theta,matches):
    origin=unread_dial.ORIGIN;density=unread_dial.DENSITY
    peaks=np.unique(np.rint((angles-theta)*density+origin).astype(int))
    if len(peaks)<5:return None
    labels=[]
    for value,angle,exact,raw in matches:
        if not exact or raw!=value:continue
        mark=origin+(angle-theta)*density
        k=int(peaks[np.argmin(abs(peaks-mark))])
        if abs(k-mark)<=8:labels.append((k,value))
    labels=sorted(set(labels))
    if len(labels)<3:return None
    xs,vs=np.array(labels).T
    if min(np.diff(xs))<=0 or min(np.diff(vs))<=0:return None
    # Use measured graduations from the two closest printed intervals. Counting
    # past a covered numeral also requires the independently calibrated neighbour.
    pos=int(np.searchsorted(xs,origin)-1)
    j=int(np.clip(pos,0,len(xs)-2));start=int(np.clip(j-1,0,len(xs)-3))
    index=j-start
    grid=unread_dial.measured_grid(peaks,xs[start:start+3],vs[start:start+3],index)
    basis='measured_minor_ticks'
    if xs[j]<=origin<=xs[j+1]:
        k=start+1-index
        neighbour=unread_dial.physical_interval(peaks,int(xs[k]),int(xs[k+1]))
        local=peaks[(peaks>=xs[j])&(peaks<=xs[j+1])]
        consistent=(grid is not None and neighbour is not None and np.isclose(
            (vs[j+1]-vs[j])/(len(grid[0])-1),(vs[k+1]-vs[k])/(len(neighbour)-1),rtol=.035))
        if not consistent:
            if len(local)<4:return None
            gaps=np.diff(local);median=np.median(gaps)
            if np.mean((gaps>.62*median)&(gaps<1.5*median))<.68:return None
            # A covered minor tick cannot change the numerical value of the
            # others. Retain the nearest two directly numbered graduations.
            grid=(xs[j:j+2],vs[j:j+2]);basis='verified_numbered_ticks'
    if grid is None:return None
    points,values=map(np.asarray,grid)
    i=int(np.clip(np.searchsorted(points,origin)-1,0,len(points)-2))
    ends=points[i:i+2];width=ends[1]-ends[0]
    if width<5 or origin<ends[0]-.12*width or origin>ends[1]+.12*width:return None
    val=float(np.interp(origin,ends,values[i:i+2]))
    if val<min(0.,vs[0]):return None
    return val,values[i:i+2].tolist(),theta+(ends-origin)/density,vs.tolist(),basis


def colour_shaft(tile,fan):
    """Find a slender red trace running from the face interior into the graduation band."""
    x,y,r,b=fan['box'];view=cv2.resize(tile[y:b,x:r],tuple(fan['size']))
    lab=cv2.cvtColor(view,cv2.COLOR_BGR2LAB)[:,:,1].astype('float32')
    center=np.asarray(fan['center']);radius=fan['radius']
    points=np.asarray(fan['ticks'])-center
    observed=np.arctan2(points[:,0],-points[:,1])
    angles=np.arange(min(observed)-.025,max(observed)+.025,.005)
    if not len(angles):return None
    directions=np.column_stack((np.sin(angles),-np.cos(angles)))
    normals=np.column_stack((np.cos(angles),np.sin(angles)))
    depths=np.linspace(.55,1.04,45)
    xy=center+radius*directions[:,None,:]*depths[None,:,None]
    offset=max(2.,.025*radius)
    def sample(channel,shift):
        coords=np.float32(xy+shift*normals[:,None,:])
        return cv2.remap(channel,coords[:,:,0],coords[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    ink=(sample(lab,-.18*offset)+2*sample(lab,0)+sample(lab,.18*offset))*.25-np.maximum(sample(lab,-offset),sample(lab,offset))
    threshold=max(2.8,float(np.percentile(abs(ink),72))*2.5)
    hits=ink>threshold
    pigment=np.clip(ink,0,3*threshold)
    full=(hits[:,depths<.83].sum(axis=1)>=6)&(hits[:,depths>.9].sum(axis=1)>=5)&(hits.sum(axis=1)>=15)
    gray=cv2.cvtColor(view,cv2.COLOR_BGR2GRAY).astype('float32')
    core=np.minimum.reduce([sample(gray,k*offset) for k in (-.25,0,.25)])
    dark=np.minimum(sample(gray,-offset),sample(gray,offset))-core
    body=dark>max(7,float(np.percentile(abs(dark),66))*1.6)
    # A painted needle tip may stop short of the pivot. Require its continuation
    # on the same line as a neutral shaft, well inside the coloured scale rim.
    outer=depths>.89
    tipped=(hits[:,outer].sum(1)>=7)&(body[:,(.64<depths)&(depths<.80)].sum(1)>=5)&(
            body[:,(.80<=depths)&(depths<.94)].sum(1)>=6)
    eligible=full|tipped
    scores=np.maximum(np.where(full,pigment.mean(1),0),np.where(tipped,.80*pigment[:,outer].mean(1),0))
    if not np.any(eligible):return None
    best=int(np.argmax(np.where(eligible,scores,-1)))
    competitors=scores[eligible&(abs(angles-angles[best])>.085)]
    if scores[best]<threshold or (len(competitors) and scores[best]<1.40*max(competitors)):return None
    # The needle crosses the tick band; a red warning tab confined to the rim cannot qualify.
    shaft_hits=hits[best] if full[best] else (body[best]|hits[best])
    interior=depths[shaft_hits&(depths<=.84)]
    tip=depths[hits[best]&outer]
    if not len(interior) or not len(tip):return None
    return angles[best],float(scores[best]),float(min(interior)),float(max(tip))


def local_grid_view(reader,tile,identity):
    from .electrical_fan import make_fans,physical_ticks
    from .electrical_legends import scan,recognize_labels
    from .electrical_refinement import grid_candidate
    rows=[]
    for fan in make_fans(tile,{})[:2]:
        x,y,r,b=fan['box'];face=tile[y:b,x:r]
        pigment=colour_shaft(tile,fan)
        if pigment is not None:
            theta,strength,inner,outer=pigment
            direction=fan['radius']*np.array([np.sin(theta),-np.cos(theta)])
            center=np.asarray(fan['center'])
            fan=dict(fan,rays=[(strength,center+outer*direction,center+inner*direction)])
        tokens=scan(reader.pointer.ocr,face,fan)+recognize_labels(reader.pointer.ocr,tile,fan)
        g=grid_candidate(tile,fan,tokens)
        if not g or g['exact']<3 or (pigment is None and g['ray']<8) or g['mult']!=1:continue
        if g.get('unit') and identity['unit'] and g['unit']!=identity['unit']:continue
        gray=cv2.cvtColor(cv2.resize(face,tuple(fan['size'])),cv2.COLOR_BGR2GRAY)
        angles,_,_=physical_ticks(gray,fan)
        center=fan['center'];ray=np.asarray(g['tip'])-center
        if np.linalg.norm(ray)<.45*fan['radius']:continue
        theta=np.arctan2(ray[0],-ray[1])
        measured=local_grid_value(angles,theta,g['matches'])
        if measured is None:continue
        value,limits,phi,labels,basis=measured
        if len(set(labels)&set(identity['numbers']))<2:continue
        def normalize(p):
            return ((np.array([x,y])+np.asarray(p)*[r-x,b-y]/fan['size'])/tile.shape[1::-1]).tolist()
        points=center+fan['radius']*np.column_stack((np.sin(phi),-np.cos(phi)))
        rows.append(dict(kind='pointer',status='candidate',value=value,unit=g['unit'] or identity['unit'],
                         read_path='isolated_measured_ticks',anchor_values=limits,scale_values=labels,
                         interpolation_basis=basis,shaft_method='colour_and_continuation' if pigment is not None else fan['optical_method'],
                         anchor_xy_normalized=normalize(points),pivot_xy_normalized=normalize(g['base']),
                         angular_center_xy_normalized=normalize(center),pivot_kind='visible_needle_base' if pigment is not None else 'estimated_axis',
                         tip_xy_normalized=normalize(g['tip']),estimate_only=True,acceptance_passed=False,
                         confidence_calibrated=False,alarm=None))
    if not rows:return None
    if any(not consistent_views(rows[0],q,np.array(tile.shape[1::-1]),np.r_[0,0,tile.shape[1::-1]])
           for q in rows[1:]):return None
    return rows[0]


def stable_crop(reader,image,box,identity,variants=()):
    """Read an isolated face using its detected housing and an independent bezel crop."""
    if identity['number_count']<2:return None
    h,w=image.shape[:2];x,y,r,b=box
    ring=bezel_window(image[y:b,x:r],box,image.shape)
    pad_box=ring if ring is not None else box
    pad=(pad_box[2:]-pad_box[:2])*.075
    wider=np.rint(np.clip(np.r_[pad_box[:2]-pad,pad_box[2:]+pad],0,[w,h,w,h])).astype(int)
    windows=[bb for bb in (ring,box,*variants[:2],wider) if bb is not None and area(bb)<.95*w*h]
    unique=[]
    for win in windows:
        if not any(iou(win,other)>.95 for other in unique):unique.append(win)
    valid=[]
    # First try the inexpensive dial-only geometry on the proposed optical
    # windows. Run the complete reader on at most three views if that fails.
    routes=[(win,True) for win in unique]+[(win,False) for win in unique[:3]]
    for bb,direct in routes:
        l,t,rr,bt=bb
        tile=image[t:bt,l:rr]
        q=local_grid_view(reader,tile,identity) if direct else reader.read_core_frame(tile,kind='auto')
        if not q or q.get('kind')!='pointer' or q.get('value') is None or any(q.get(k) for k in
                ('active_range','active_terminal','channels','scale_selection_uncertain','display_state')):continue
        if q.get('read_path') not in ('local_angular_bracket','numbered_tick_grid','optical_dial_review',
                                      'shaft_and_unwrapped_printed_ticks','localized_round_print_and_shaft','isolated_measured_ticks'):continue
        if not q.get('pivot_xy_normalized') or not q.get('tip_xy_normalized') or len(q.get('anchor_values') or [])<2:continue
        if len(set(q.get('scale_values') or q['anchor_values'])&set(identity['numbers']))<2:continue
        q=with_face_unit(q,identity)
        if q is None:continue
        placed=place(q,bb,image.shape)
        body=q.get('needle_body_evidence')
        if body:
            origin=bb[:2];extent=bb[2:]-origin
            placed['needle_body_evidence']={
                k:((origin+np.asarray(v)*extent)/[w,h]).tolist() if
                k in ('origin_xy_normalized','tip_xy_normalized') and v is not None else v
                for k,v in body.items()}
        for key in ('local_scale_interpolation','local_scale_proposal'):
            evidence=q.get(key)
            if evidence and evidence.get('anchor_xy_normalized') is not None:
                points=np.asarray(evidence['anchor_xy_normalized'])
                placed[key]=dict(evidence,anchor_xy_normalized=((bb[:2]+points*(bb[2:]-bb[:2]))/[w,h]).tolist())
        for old_box,first in valid:
            if iou(old_box,bb)<.95 and consistent_views(first,placed,np.array([w,h]),box):
                return dict(first,unit=first.get('unit') or placed.get('unit'),source_read_path=first['read_path'],
                            read_path='verified_isolated_dial',frame_check_values=[first['value'],placed['value']])
        if not valid:
            # A training-window detector can cut away lettering on the rim.
            # Confirm the first calibrated hypothesis with more of its housing.
            pad=(bb[2:]-bb[:2])*.09
            extra=np.rint(np.clip(np.r_[bb[:2]-pad,bb[2:]+pad],0,[w,h,w,h])).astype(int)
            if area(extra)<.95*w*h and not any(iou(extra,c)>.95 for c in unique):routes.append((extra,True))
        valid.append((bb,placed))
    return None


def review(reader,image,prior):
    if not eligible(prior) or reader.electrical_reviewer is None:return prior
    displaced=outside_selected_dial(prior)
    if displaced:
        prior=dict(kind='pointer',status='unreadable',value=None,unit=None,reason='shaft_outside_selected_face',
                   target_face=dict(prior['target_face'],source='verified_dial_target'),localization=prior.get('localization',{}),
                   superseded_reading={k:prior[k] for k in ('value','unit','read_path') if k in prior},
                   alarm=None,measurements=[])
    ocr=reader.pointer.ocr
    if not callable(getattr(ocr,'readtext',None)):return prior
    variants={}
    candidates=regions(image,prior,reader,variants)
    if not candidates:return prior
    locations=prior.get('localization') or {}
    originally_many=(prior.get('reason')=='multiple_dials' or
                     any(len(locations.get(k,[]))>1 for k in ('face_boxes','pose_boxes')))
    described=[]
    for box,source,score in candidates:
        x,y,r,b=box;tile=image[y:b,x:r];identity=printed_face(tile,ocr)
        plausible=(identity['number_count']>=3 or (identity['unit'] and identity['number_count']>=1)
                   or (identity.get('graduations',0)>=11 and (identity['number_count'] or identity['unit'])))
        described.append((box,identity,plausible,source,score))
    # Inspect the printed units before trying to extract a scalar. A candidate on
    # a neighboring dial must not win solely because its graduations are clearer.
    known=[i for i,row in enumerate(described) if row[2]]
    results=[];target=reader.target_quantity
    assigned=assigned_box(prior)
    scale=np.tile(image.shape[1::-1],2)
    if assigned is not None:
        selected=[i for i,row in enumerate(described) if same_face(np.asarray(assigned)*scale,row[0])]
        if len(selected)!=1:return prior
    else:selected=None
    for idx,(box,identity,plausible,source,score) in enumerate(described):
        if selected is not None and idx not in selected:continue
        if known and not plausible:continue
        if identity['multiple_units'] or identity['multiplier']!=1:continue
        unit=identity['unit']
        if target and unit and not quantity_matches(UNIT_QUANTITY.get(unit),target):continue
        x,y,r,b=box;q=bracket_result(reader,image[y:b,x:r],identity)
        if q is not None:q=place(q,box,image.shape)
        elif plausible and (displaced or originally_many or len(candidates)>1) and source!='pose':
            q=stable_crop(reader,image,box,identity,variants.get(tuple(box),()))
        if q is None:continue
        if unit and q.get('unit') and q['unit']!=unit:continue
        if unit and not q.get('unit'):q=dict(q,unit=unit,observed_unit=unit)
        results.append((idx,q))
    size=np.tile(image.shape[1::-1],2)
    credible=set(known)|{i for i,_ in results}
    # On paired physical instruments, a clear unit on a second face is
    # relevant even when its tiny scale numerals cannot all be transcribed.
    if originally_many or len(candidates)>1:
        credible.update(i for i,row in enumerate(described) if row[1]['unit'] in
                        ('A','mA','µA','V','mV','kV','bar','psi','kPa','MPa'))
    if selected is not None:credible.intersection_update(selected)
    multiple=len(credible)>1
    if multiple:
        by_face=dict(results);channels=[]
        for i in sorted(credible):
            box,identity,*_=described[i];bbox=(box/size).tolist()
            q=by_face.get(i,dict(status='unreadable',value=None,unit=identity['unit'],
                                   bbox=bbox,reason='unverified_shaft_or_scale'))
            channels.append(dict(q,role='instrument',target_face={'bbox':bbox,'unit':q.get('unit')},
                                 quantity=UNIT_QUANTITY.get(q.get('unit'))))
        panel=dict(prior,kind='pointer',status='unreadable',value=None,unit=None,reason='multiple_dials',
                   channels=channels,measurements=[])
        if target:
            for i in credible:
                unit=(by_face.get(i) or {}).get('unit') or described[i][1]['unit']
                if unit is None or (i not in by_face and quantity_matches(UNIT_QUANTITY.get(unit),target)):
                    return panel
            return inspection_result(panel,target)
        # Keep every localized observation. The station can select the requested
        # quantity without confusing the first successful channel with the target.
        panel['measurements']=[{k:c[k] for k in ('value','unit','bbox','quantity') if k in c}
                               for c in panel['channels'] if live_reading(c) and c.get('unit')]
        return panel
    if not results:
        if originally_many and len(credible)==1:
            i=next(iter(credible));box,identity,*_=described[i]
            if identity['number_count']<2:return prior
            return dict(prior,target_face={'bbox':(box/size).tolist(),'unit':identity['unit']},
                        original_refusal=prior.get('reason'),reason='unverified_shaft_or_scale')
        return prior
    if len(candidates)>1 and not known:return prior
    from .auto_reader import describe
    idx,q=results[0]
    decision=dict(family='pointer',source='verified_dial_target',initial_family=prior.get('kind'))
    owned=dict(q,target_face={'bbox':(described[idx][0]/size).tolist(),
                               'unit':q.get('unit')},original_refusal=prior.get('reason'))
    checked=inspection_result(describe(owned,decision),target)
    return checked if checked.get('value') is not None else prior
