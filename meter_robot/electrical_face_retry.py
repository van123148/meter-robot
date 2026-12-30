"""Straighten the visible instrument housing before asking the pointer reader to measure its scale."""
import cv2
import numpy as np

from .electrical_bracket import UNITS
from .electrical_sequence import panel_proposals
from .offline import pointer_candidate


def panels(image,window):
    h,w=image.shape[:2];size=np.array([w,h]);short=min(1.,800/max(h,w))
    small=cv2.resize(image,None,fx=short,fy=short) if short<1 else image
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY);candidates=[]
    det=window.locate(image) if window is not None else None
    loc=det[0].reshape(2,2) if det else None
    gray=cv2.createCLAHE(2.5,(8,8)).apply(gray)
    edges=cv2.Canny(gray,35,100)
    for mask in [cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))]+[(gray>np.percentile(gray,v)).astype('uint8') for v in (48,69,82)]:
        for c in cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            area=cv2.contourArea(c)
            if not .009*gray.size<area<.98*gray.size:continue
            poly=cv2.approxPolyDP(c,.028*cv2.arcLength(c,True),True)
            if len(poly)!=4 or not cv2.isContourConvex(poly):continue
            pts=poly[:,0,:].astype('f')/short
            start=np.argmin(pts.sum(1));pts=np.roll(pts,-start,axis=0)
            if pts[1,0]-pts[1,1]<pts[-1,0]-pts[-1,1]:pts=pts[[0,3,2,1]]
            lengths=np.linalg.norm(np.roll(pts,-1,axis=0)-pts,axis=1)
            ratio=(lengths[0]+lengths[2])/(lengths[1]+lengths[3])
            if min(lengths)<37 or not .66<ratio<3.75 or max(lengths[::2])/min(lengths[::2])>1.9 or max(lengths[1::2])/min(lengths[1::2])>1.9:continue
            lo,hi=pts.min(0),pts.max(0);q=pts*short
            region=cv2.boundingRect(q.astype('i'));x,y,a,b=region
            patch=gray[y:y+b,x:x+a]
            if min(patch.shape)<18:continue
            density=np.mean(edges[y+b//7:y+6*b//7,x+a//7:x+6*a//7]>0)
            if not .015<density<.34:continue
            overlap=0
            if loc is not None:
                common=np.maximum(0,np.minimum(hi,loc[1])-np.maximum(lo,loc[0])).prod()
                overlap=common/max(1.,np.prod(hi-lo)+np.prod(loc[1]-loc[0])-common)
            quality=(area/gray.size)**.2*(.48+.52*min(1,density/.065))*(.43+1.3*overlap)
            candidates.append((quality,pts))
    if loc is not None:
        a,b=loc;quad=np.float32([a,[b[0],a[1]],b,[a[0],b[1]]])
        candidates.append((.54,quad))
    for box in panel_proposals(image):
        a,b=box.reshape(2,2);candidates.append((.30,np.float32([a,[b[0],a[1]],b,[a[0],b[1]]])))
    seen=[]
    for _,quad in sorted(candidates,key=lambda a:-a[0]):
        if any(np.max(abs((q-quad)/size))<.065 for q in seen):continue
        seen.append(quad)
        sides=np.linalg.norm(np.roll(quad,-1,axis=0)-quad,axis=1)
        width=(sides[0]+sides[2])/2; height=(sides[1]+sides[3])/2
        factor=min(3.5,650/max(width,height));dw,dh=np.maximum(2,np.rint([width*factor,height*factor]).astype(int))
        dest=np.float32([[0,0],[dw-1,0],[dw-1,dh-1],[0,dh-1]])
        M=cv2.getPerspectiveTransform(quad.astype('f'),dest)
        view=cv2.warpPerspective(image,M,(int(dw),int(dh)),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        yield quad,view,np.linalg.inv(M)
        if len(seen)>=3:return


def review(image,prior,reader,window):
    if prior.get('value') is not None or prior.get('channels') or prior.get('display_state'):return prior
    if prior.get('kind') not in ('pointer','unknown','digital') or prior.get('instrument_type') not in (
        None,'pointer_unspecified','unknown','ammeter','voltmeter','digital_meter'):return prior
    options=[];size=np.array(image.shape[1::-1])
    for quad,view,inverse in panels(image,window):
        p=pointer_candidate(reader,view)
        if p.get('value') is None:continue
        if p.get('unit') not in UNITS or p.get('scale_selection_uncertain'):continue
        if p.get('pivot_xy_normalized') is None or p.get('tip_xy_normalized') is None or not p.get('anchor_values'):continue
        # Keep all stored landmarks in the full camera coordinate system.
        def transform(xy):
            a=np.asarray(xy,np.float32)*np.array(view.shape[1::-1],dtype='f')
            return (cv2.perspectiveTransform(a.reshape(1,-1,2),inverse)[0]/size).tolist()
        res=dict(p)
        for k in ['pivot_xy_normalized','tip_xy_normalized','anchor_xy_normalized']:
            if p.get(k) is not None:
                pts=transform(p[k]);res[k]=pts[0] if np.asarray(p[k]).ndim==1 else pts
        if p.get('registered_face_bbox') is not None:
            l,t,r,b=p['registered_face_bbox']
            corners=np.asarray(transform([[l,t],[r,t],[r,b],[l,b]]))
            res['registered_face_bbox']=np.r_[corners.min(0),corners.max(0)].tolist()
        lo,hi=np.clip(quad.min(0)/size,0,1),np.clip(quad.max(0)/size,0,1)
        res['bbox']=np.r_[lo,hi].tolist();res['source_read_path']=p.get('read_path');res['read_path']='rectified_electrical_face'
        res['rectified_corners']=(quad/size).tolist();res.pop('localization',None);res.pop('measurements',None)
        options.append(res)
    if not options:return prior
    best=max(options,key=lambda r:(len(r.get('anchor_values',[])),r.get('exact_labels',0)))
    span=max(1e-10,np.ptp(best.get('observed_scale_interval') or best['anchor_values']))
    if any(p['unit']!=best['unit'] or abs(p['value']-best['value'])>.048*span for p in options):return prior
    # A rectified dial with two physical anchors plus a traced shaft is sufficient for a candidate.
    if len(options)==1 and best['source_read_path'] not in {'numbered_tick_grid','electrical_scale_sequence','printed_sector_graduations',
        'electrical_multiview_scale','matched_print_shaft_consensus','learned_graduation_crossing','traced_sector_print_and_stroke',
        'colored_needle_counted_graduations','registered_electrical_estimate','local_angular_bracket'}:return prior
    from .auto_reader import INSTRUMENTS
    from .measurement_units import UNIT_QUANTITY
    quantity=UNIT_QUANTITY[best['unit']]
    return dict(best,quantity=quantity,instrument_type=INSTRUMENTS[quantity],classification=prior.get('classification'),
                instrument_type_source='visible_rectified_face',rectified_views=len(options),reading_basis='with_unit')
