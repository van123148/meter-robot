"""Check an electrical needle against an isolated printed origin on an open scale."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .fast_match import over_deadline
from .measurement_units import UNIT_QUANTITY, inspection_result
from .unit_glyph import isolated_glyph


def _shafts(g, hint):
    """Find opposing dark shaft boundaries close to the proposed axis, in either order."""
    base, tip = np.asarray(hint)[np.argsort(-hint[:,0])]
    direction = tip-base
    length = np.linalg.norm(direction)
    if length < 60 or direction[0] > -.36*length:
        return
    direction /= length
    normal = direction[::-1]*[-1,1]
    lines = cv2.createLineSegmentDetector(0).detect(g)[0]
    if lines is None:
        return
    edges=[]
    for row in lines[:,0]:
        a,b = row.reshape(2,2)
        v=b-a
        d=np.linalg.norm(v)
        if d < 48 or abs(v@direction) < .86*d:
            continue
        center=(a+b)*.5
        if abs((center-base)@normal)>90 or abs((center-tip)@direction)>250:
            continue
        edges.append((d,center,v/d))
    edges.sort(key=lambda t:-t[0])
    for i,(d,c,v) in enumerate(edges[:20]):
        for e,p,u in edges[i+1:20]:
            if v@u>-.994:
                continue
            axis=(v-u)/np.linalg.norm(v-u)
            if axis[0]>0:
                axis=-axis
            n=axis[::-1]*[-1,1]
            width=abs((c-p)@n)
            if width<1.1 or width>min(.13*e,16):
                continue
            origin=(c+p)/2
            lo=max((c-origin)@axis-.5*d,(p-origin)@axis-.5*e)
            hi=min((c-origin)@axis+.5*d,(p-origin)@axis+.5*e)
            if hi-lo<max(45,.55*e):
                continue
            sample=origin+np.linspace(lo,hi,25)[:,None]*axis
            xy=sample[:,None]+np.array([-1,0,1])[None,:,None]*n*max(4,width)
            intens=cv2.remap(g,xy.astype('f'),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype('f')
            contrast=np.minimum(intens[:,0],intens[:,2])-intens[:,1]
            if np.count_nonzero(contrast>12)<20:
                continue
            yield origin+lo*axis,origin+hi*axis,axis,n,width


def _holes(mask,shaft):
    """The needle may cut a single printed counter into two separate white islands."""
    start,end,axis,n,width=shaft
    _,ids,stats,_=cv2.connectedComponentsWithStats(1-mask)
    holes=[]
    for j,(x,y,w,h,area) in enumerate(stats[1:],1):
        if not (3<=w<=42 and 3<=h<=46 and 10<=area<=1040):
            continue
        center=np.array([x+.5*w,y+.5*h])
        if not -20<(center-end)@axis<150 or abs((center-end)@n)>18:
            continue
        ys,xs=np.nonzero(ids[y:y+h,x:x+w]==j)
        holes.append((center,np.c_[xs+x,ys+y]))
    for i,(p,a) in enumerate(holes):
        groups=[a]
        for q,b in holes[i+1:]:
            if (p-end)@n*((q-end)@n)<0 and np.linalg.norm(p-q)<max(13,.5*width+18):
                groups.append(np.vstack((a,b)))
        for points in groups:
            hull=cv2.convexHull(points.astype('i'))
            area=cv2.contourArea(hull)
            if len(hull)<5 or not 42<=area<=920 or len(points)<.40*area:
                continue
            (cx,cy),(w,h),ang=cv2.fitEllipse(hull)
            center=np.array([cx,cy])
            if not (6<w<32 and 9<h<47 and .28<w/h<=1.01):
                continue
            if not .68<area/(np.pi*w*h/4)<1.16:
                continue
            if abs((center-end)@n)>max(3.,.39*w):
                continue
            yield center,w,h,ang,len(points)/area


def _glyph(mask, center, width, height, angle):
    """Require black print along the hole perimeter and clear space outside it."""
    rot=cv2.getRotationMatrix2D(tuple(center),angle,1.)
    rot[:,2]+=[48-center[0],48-center[1]]
    local=cv2.warpAffine(mask.astype('f'),rot,(96,96))
    phi=np.linspace(0,np.pi*2,64,endpoint=False)
    ring=np.c_[np.cos(phi),np.sin(phi)]*[width*.5,height*.5]
    unit=ring/np.linalg.norm(ring,axis=1)[:,None]
    thickness=max(3.,min(10.,height*.47))
    coords=48+ring[:,None]+unit[:,None]*np.linspace(0,thickness*2,20)[None,:,None]
    values=cv2.remap(local,coords.astype('f'),None,cv2.INTER_LINEAR)
    cover=np.mean(values[:,:10].max(axis=1)>.55)
    clear=np.mean(values[:,12:].mean(axis=1)<.23)
    return cover,clear,local


@lru_cache(maxsize=1)
def _numeral():
    from .scale_numeral import ScaleNumeral
    path=Path(__file__).resolve().parents[1]/'models/scale_numeral.torchscript'
    return ScaleNumeral(path) if path.is_file() else None


def _printed_origin(mask, shaft, expected=None):
    start,end,axis,n,width=shaft
    for center,w,h,ang,fill in _holes(mask,shaft):
        cover,clear,local=_glyph(mask,center,w,h,ang)
        if cover<.91 or clear<.52:
            continue
        # Ignore ornaments closer to the pivot. A terminal legend needs a
        # physical line running into it, not a nearby isolated ring.
        distance=(center-end)@axis
        if not 0<distance<145:
            continue
        probe=np.linspace(0,max(0,distance-.5*h),36)
        xy=end+probe[:,None,None]*axis+np.arange(-4,5)[None,:,None]*n
        support=cv2.remap(mask,xy.astype('f'),None,cv2.INTER_NEAREST).max(axis=1)
        if np.mean(support)<.53:
            continue
        # Exclude a 0 embedded in a printed 10, 20, 100 or decimal. Only
        # the collinear needle itself may cross the space beside the label.
        yy,xx=np.mgrid[-48:48,-48:48]
        side=(abs(xx)>w/2+max(4,h*.22))&(abs(xx)<w/2+max(12,h*.87))&(abs(yy)<.5*h)
        rot=cv2.getRotationMatrix2D(tuple(center),ang,1.)[:,:2]
        radial=rot@n
        side &= abs(xx*radial[0]+yy*radial[1]+(center-end)@n)>max(2,width*.55)
        if np.count_nonzero(side)<.2*h*h or local[side].mean()>.09:
            continue
        net=_numeral()
        if net is None or over_deadline():
            return
        def recognize(ink):
            crops=[]
            for pad in (3,5):
                sx,sy=round(w/2+pad),round(h/2+pad)
                crops.append(np.uint8(255-255*ink[48-sy:49+sy,48-sx:49+sx]))
            return net.read(crops)
        words=recognize(local)
        if expected is not None and all(v and v[0]=='8' and v[1]>.80 for v in words):
            # The moving shaft can bisect an open numeral. Only remove its
            # measured footprint between two white islands, never draw ink.
            across=abs(xx*radial[0]+yy*radial[1]+(center-end)@n)
            if fill>.75 or width>.65*h or abs(radial[1])<.93:
                continue
            clean=local.copy()
            clean[(across<width*.55)&(abs(xx)<w*.50)]=0
            words=recognize(clean)
        if all(v and v[0]=='0' and v[1]>.81 for v in words):
            if expected is not None and float(words[0][0])!=expected:
                continue
            yield center,float(words[0][0]),min(v[1] for v in words)


def _unit(g):
    labels=set()
    for angle in (0,-15,15):
        h,w=g.shape
        mat=cv2.getRotationMatrix2D((w/2,h/2),angle,1.)
        view=cv2.warpAffine(g,mat,(w,h),borderMode=cv2.BORDER_REPLICATE)
        glyph=isolated_glyph(view,[])
        if glyph and glyph[1]>.79:
            labels.add(glyph[0])
    return next(iter(labels)) if len(labels)==1 else None


def _possible_print(prior):
    box=prior.get('bbox')
    return bool(prior.get('kind')=='digital' and prior.get('status')=='candidate'
                and prior.get('read_path')=='passive_glass_row'
                and prior.get('value') and box and box[2]-box[0]<.15
                and not any(prior.get(k) for k in ('channels','screen_bbox','primary_row_bbox','unit',
                            'display_state','state','alarm','requested_quantity','requested_quantities')))


def _quadrant(g, prior):
    """Disprove a tiny putative LCD using printed legends on a quadrant."""
    from itertools import combinations
    from .scale_numeral import label_chips
    from .unit_print import letter
    net=_numeral()
    if net is None:
        return
    size=np.array(g.shape[::-1])
    markbox=np.asarray(prior['bbox']).reshape(2,2)
    chars=label_chips(g,lambda point:True,net)
    labels=[(float(s),np.mean(box,axis=0)*size) for s,score,box in chars if s.isdigit() and score>=.85]
    if len(labels)>20:
        return
    mask=cv2.adaptiveThreshold(g,1,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,51,15)
    _,parts,stats,_=cv2.connectedComponentsWithStats(mask)
    for triple in combinations(sorted(labels,key=lambda t:t[0]),3):
        (low,a),(mid,b),(upper,c)=triple
        if not (0<low<mid<upper and upper==prior['value'] and upper-mid==mid-low):
            continue
        if not any(np.all(p>=markbox[0]*size) and np.all(p<=markbox[1]*size) for _,p in triple):
            continue
        u,v=b-a,c-b
        pitch=np.linalg.norm(u)
        if (pitch<55 or not .7*pitch<np.linalg.norm(v)<1.5*pitch or
                not (0<u[0]<v[0] and u[1]<v[1]<0 and .42<u@v/(pitch*np.linalg.norm(v))<.97)):
            continue
        units=[]
        for j,(x,y,w,h,n) in enumerate(stats[1:],1):
            if not (a[0]-pitch<x+w/2<a[0] and abs(y+h/2-c[1])<.48*pitch
                    and .12*pitch<h<.44*pitch and .38*h<w<1.4*h and x>h):
                continue
            margin=round(.7*h)
            if mask[y:y+h,x-margin:x].mean()>.05 or mask[y:y+h,x+w:x+w+margin].mean()>.05:
                continue
            text,score,margin=letter((parts[y:y+h,x:x+w]==j).astype('f'))
            if text in ('V','A') and score>.84 and margin>.10:
                units.append(text)
        if len(units)==1:
            # Only search for a shaft in the free space beneath this arc.
            hint=np.array([[c[0],a[1]+pitch],[a[0]-.4*pitch,a[1]+pitch]])
            yield hint,units[0],low-(mid-low),[low,mid,upper]


def _geometry(prior):
    if _possible_print(prior):
        return [0.,0.,1.,1.],None
    if (prior.get('kind')!='pointer' or prior.get('status') not in ('candidate','unreadable')
            or prior.get('multiplier',1) not in (1,None)
            or any(prior.get(k) for k in ('channels','active_range','active_terminal','alarm','value_bounds',
                  'ambiguous_scale','scale_selection_uncertain','requested_quantity','requested_quantities',
                  'display_state','state','selected_channel'))
            or prior.get('reason') in ('multiple_dials','requested_quantity_not_visible')):
        return None
    if prior.get('value') is None:
        faces=prior.get('electrical_face_proposals') or []
        if len(faces)!=1 or faces[0].get('score',0)<.60 or not faces[0].get('axis_hint'):
            return None
        return faces[0]['bbox'],faces[0]['axis_hint']
    unit=prior.get('unit')
    numbers=prior.get('anchor_values') or []
    base,tip=prior.get('pivot_xy_normalized'),prior.get('tip_xy_normalized')
    if (UNIT_QUANTITY.get(unit) not in ('current','voltage') or not prior.get('estimate_only')
            or not base or not tip or len(numbers)<2 or min(numbers)<=0 or not prior.get('bbox')):
        return None
    if tip[0]<base[0] and prior['value']>=min(numbers):
        return None
    return prior['bbox'],[base,tip]


def review(image,prior):
    geometry=_geometry(prior)
    if not geometry or over_deadline() or image.ndim!=3:
        return prior
    box,hint=geometry
    size=np.array(image.shape[1::-1])
    l,t,r,b=np.rint(np.clip(box,0,1)*np.tile(size,2)).astype(int)
    if min(r-l,b-t)<90 or not .65<(r-l)/(b-t)<3:
        return prior
    width=1300 if hint is None else 760
    scale=width/(r-l)
    tile=cv2.resize(image[t:b,l:r],(width,round((b-t)*scale)),interpolation=cv2.INTER_CUBIC)
    g=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    unit=prior.get('unit')
    expected=None
    if hint is None:
        options=list(_quadrant(g,prior))
        if len(options)!=1:
            return prior
        hint,unit,expected,marks=options[0]
    else:
        hint=(np.array(hint)*size-[l,t])*scale
    shafts=list(_shafts(g,hint))
    if not shafts or over_deadline():
        return prior
    votes=[]
    for threshold in (10,15,20,25,30):
        mask=cv2.adaptiveThreshold(g,1,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,51,threshold)
        for shaft in shafts[:4]:
            if expected is not None and (abs(shaft[2][1])>.17 or np.linalg.norm(shaft[1]-hint[1])>100):
                continue
            for center,value,conf in _printed_origin(mask,shaft,expected):
                if center[0]<.40*g.shape[1] and (shaft[0][0]-center[0])>76:
                    votes.append((threshold,center,value,conf,shaft[0]))
    if len({v[0] for v in votes})<2 or np.max(np.ptp([v[1] for v in votes],axis=0))>6:
        return prior
    unit=unit or _unit(g)
    if not unit or any(u and u!=unit for u in [prior.get('observed_unit'),(prior.get('target_face') or {}).get('unit')]):
        return prior
    def project(point):
        return ((point/scale+[l,t])/size).tolist()
    _,tip,value,confidence,base=max(votes,key=lambda v:v[3])
    out=dict(kind='pointer',status='candidate',estimate_only=True,acceptance_passed=False,alarm=None,
             confidence_calibrated=False,classification=prior.get('classification'),unit=unit,observed_unit=unit,
             quantity=UNIT_QUANTITY[unit],instrument_type='voltmeter' if UNIT_QUANTITY[unit]=='voltage' else 'ammeter',
             read_path='isolated_origin_crossed_by_shaft',bbox=box,value=value,printed_value=value,
             pivot_xy_normalized=project(base),tip_xy_normalized=project(tip),pivot_kind='visible_needle_base',
             origin_evidence=dict(label_confidence=confidence,threshold_count=len({v[0] for v in votes}),
                                  prior_value=prior.get('value'),prior_path=prior.get('read_path')))
    if expected is not None:
        out['classification']=dict(family='pointer',source='quadrant_legend_and_shaft')
        out['origin_evidence']['printed_marks']=marks
    return inspection_result(out)
