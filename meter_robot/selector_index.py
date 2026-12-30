"""A recessed line on the end of a selector handle can resolve a 180° ambiguity.

The line must be short, dark, bounded on both sides, and on one end only.
All distances here are dimensionless in units of the detected handle radius.
For an override from voltage to current also require the occupied contact pair.
"""
import math
import cv2
import numpy as np

from . import selector_readout as sl
from .side_terminals import red_zones


def axis_map(mid, r, theta, origin, scale):
    co, si = np.cos(theta), np.sin(theta)
    matrix = np.asarray([[co,-si],[si,co]]) * (r / scale)
    return np.column_stack((matrix, mid - matrix @ origin))


def groove(image, found, bar):
    if not bar or bar[2] < 5. or found["r"] < 41:
        return
    ang = float(bar[0])
    bearing = math.degrees(ang)
    if min(sl.distance(bearing, sl.angle(found["axis"])+d) for d in (0,180)) > 6:
        return
    m = axis_map(found["mid"],found["r"],ang,[150,90],120.)
    a = cv2.warpAffine(image, m, (301,181), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    lum = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype("f")
    # Difference to *both* sides avoids mistaking the handle's long edge,
    # bevel or a smooth lighting gradient for a narrow, incised centre line.
    y = np.arange(76,105)
    def ends(a):
        mid = a[y, :]
        depth = np.maximum.reduce([np.minimum(a[y-d],a[y+d]) - mid for d in (3,4,5)])
        best=(0.,0.)
        for tilt in (-.08,0.,.08):
            seq=np.arange(105,123)
            grid=(np.arange(len(y))[:,None]+np.rint((seq-114)*tilt)).astype(int)
            profile=depth[np.clip(grid,0,len(y)-1),150+seq]
            idx=int(np.argmax(np.median(profile,1)))
            base=depth[max(0,idx-1):idx+2,201:231]
            score=np.percentile(profile[idx],28)
            if np.median(base)>max(5.,.45*score): continue
            best=max(best,(float(score),float(y[idx]-90)))
        return best
    a,b=ends(lum),ends(lum[:,::-1])
    if b>a:a,b=b,a;bearing=(bearing+360.)%360.-180.
    if a[0]<10 or a[0]<2.25*max(b[0],1.):return
    return dict(bearing=round(bearing,2),ridge=round(a[0],2),other=round(b[0],2),offset=round(a[1]/120.,3))


def jack_pair(view):
    """Two unoccupied holes, a lead at the intervening common and one outer lead."""
    mask=red_zones(view)
    stats=cv2.connectedComponentsWithStats(mask,8)[2][1:]
    gray=cv2.cvtColor(view,cv2.COLOR_BGR2GRAY)
    holes=[]
    for x,y,w,h,n in stats:
        if not (24<w<71 and .75<w/h<1.33 and .29<n/(w*h)<.89):continue
        cx,cy=x+w//2,y+h//2
        # Black opening surrounded by a red ring, not a filled button.
        rad=.25*(w+h)
        theta=np.arange(24)*np.pi/12
        sides=np.rint(np.column_stack([np.cos(theta),np.sin(theta)])*.73*rad+[cx,cy]).astype(int)
        cap=gray[cy-4:cy+5,cx-4:cx+5]
        colors=gray[sides[:,1],sides[:,0]]
        if np.median(cap)>81 or np.median(colors)-np.median(cap)<17 or mask[sides[:,1],sides[:,0]].mean()<.66:continue
        holes.append((np.array([cx,cy]),rad))
    if len(holes)!=2:return
    (one,r1),(two,r2)=sorted(holes,key=lambda x:x[0][0])
    pitch=(two-one)*.5
    step=np.linalg.norm(pitch)
    if not (74<step<191 and abs(pitch[1])<.19*step and .73<r1/r2<1.37 and .23<(r1+r2)/step<.68):return
    common=one+pitch
    def wired(pos,positive):
        x,y=np.rint(pos).astype(int)
        w,h=round(step*.24),round(step*.54)
        if x-w<0 or x+w>view.shape[1] or y<0 or y+h>view.shape[0]:return False
        if positive:m=mask[y:y+h,x-w:x+w]>0
        else:
            c=view[y:y+h,x-w:x+w].astype("f")
            blue=(c[:,:,0]>1.31*c[:,:,2])&(c[:,:,0]>1.10*c[:,:,1])&(c[:,:,0]>95)
            m=blue|((gray[y:y+h,x-w:x+w]<50)&(mask[y:y+h,x-w:x+w]==0))
        return m.mean()>.53 and np.percentile(m.mean(1),13)>.29
    if not wired(common,False):return
    opts=[q for q in (one-pitch,two+pitch) if wired(q,True)]
    if len(opts)==1:return opts[0],common,step


def current_leads(reader,image,found):
    """Check a horizontal row of four sockets below the very same selector."""
    if reader._over_budget() or not (reader.root/'models/ocr/english_g2.pth').is_file():return
    mid,r=found['mid'],found['r']
    m=axis_map(mid,r,math.radians(found['theta']),[288,-153.6],120.)
    view=cv2.warpAffine(image,m,(576,310),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    pair=jack_pair(view)
    if pair is None:return
    jack,common,step=pair
    for tile in (view,255-cv2.cvtColor(view,cv2.COLOR_BGR2GRAY)):
        if reader._over_budget():return
        items=reader.pointer.ocr.readtext(tile,detail=1,paragraph=False,allowlist='0123456789.mAVCOTMDµHzΩ',
                          min_size=4,canvas_size=768,mag_ratio=1.4)
        com=[np.mean(b,axis=0) for b,s,c in items if s.upper()=='COM' and c>.65]
        if len(com)!=1 or abs(com[0][0]-common[0])>.24*step or not .15*step<common[1]-com[0][1]<.72*step:return
    wh=image.shape[1::-1]
    to_frame=lambda xy:((m@np.r_[xy,1])/wh).tolist()
    return dict(common=to_frame(common),jack=to_frame(jack),empty_sockets=2,common_labels=2)


def check(reader,image,p,found,bar,*,override=False):
    """The groove only chooses the end. The printed scale still determines the unit."""
    if reader._over_budget():return
    notch=groove(image,found,bar)
    if not notch:return
    theta=notch['bearing']
    sig=sl.angle(found['axis'])
    if sl.distance(theta,sig)>5.0:return
    words=sl.summarize_ring(found)
    nearby=[x for x in words if sl.distance(theta,x['angle'])<6 and x["support"]>=5]
    if len(nearby)!=1:return
    w=nearby[0]
    number,suffix,symbol=w['number_text'],w['prefix_text'].strip('-'),w['symbol_text']
    unit=suffix+symbol
    if not sl.compatible(p,number,suffix,symbol) or min(w["number_conf"],w["symbol_conf"],w["prefix_conf"])<.68:return
    delta=sl.distance(theta,w["angle"])
    focus=sl.candidate_units(found,p,words)
    if not any(o["imprint"] is w and o["unit"]==unit and not o["inferred"] for o in focus):return
    if sl.distance(sig,w["angle"])>4.2 or delta>4.5:return
    details=dict(groove=notch,range_number=number,ring_support=w['support'],angle_error_deg=round(delta,2))
    if unit=="A":
        if int(number)<2 or w['support']<6:return
        ports=current_leads(reader,image,found)
        if not ports:return
        details.update(ports)
    elif override:return
    else:
        if min(w["number_conf"],w["symbol_conf"],w["prefix_conf"])<.82:return
        peers=[a for a in words if 6<sl.distance(a['angle'],w['angle'])<35 and a['support']>=5 and
             a["number_text"].isdigit() and int(a['number_text']) in (10*int(number),int(number)/10) and
             a['symbol_text']==symbol and a['prefix_text']==w['prefix_text'] and
             min(a["number_conf"],a["symbol_conf"],a["prefix_conf"])>.75]
        if not peers:return
        details.update(neighboring_labels=len(peers))
    wh=np.array(image.shape[1::-1])
    ax=np.asarray(w['xy'])
    spread=np.array([.22,.115])*found["r"]
    bb=np.clip(np.r_[ax-spread,ax+spread]/np.tile(wh,2),0,1).tolist()
    if reader._over_budget():return
    from .field_review import publish_unit
    if override:
        details.update(superseded_unit=p['unit'],superseded_source=p['unit_source'])
        p={k:v for k,v in p.items() if k not in ('unit','unit_source','unit_evidence','unit_bbox','unit_checks','quantity','measurements','rotary_knob_bbox')}
    return publish_unit(p,unit,"selector_groove_and_contacts" if unit=="A" else "selector_groove_and_ring",bb,details)
