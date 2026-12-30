"""Read a needle with a hollow sight ring and a long shaft at the end of a printed scale."""
import cv2
import numpy as np

from .sector_print import gradients,graduation_ring


def sight_line(features,ring):
    gray,mid,dirs,normals,lengths=features
    center,radius,_,_=ring
    mask=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,33,8)
    contours,tree=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:return None
    candidates=[]
    for contour,(_,_,_,parent) in zip(contours,tree[0]):
        if parent<0:continue
        x,y,w,h=cv2.boundingRect(contour)
        if min(w,h)<.032*radius or max(w,h)>.13*radius or min(w,h)/max(w,h)<.64:continue
        circularity=4*np.pi*cv2.contourArea(contour)/max(1,cv2.arcLength(contour,True)**2)
        if circularity<.71:continue
        hole=np.array([x+w/2,y+h/2]);delta=hole-center;distance=np.linalg.norm(delta)
        if not .75*radius<distance<.93*radius:continue
        direction=delta/distance
        aligned=(lengths>.25*radius)&(np.abs(dirs@direction)>.982)
        along=(mid-center)@direction
        aligned&=(along>.23*radius)&(along<distance-.06*radius)
        aligned&=(np.abs(np.sum((hole-mid)*normals,axis=1))<.030*radius)
        aligned&=(np.abs(np.sum((center-mid)*normals,axis=1))<.10*radius)
        if aligned.sum()<2:continue
        # A rim screw or a printed zero does not have two long edges leading back to the pivot.
        vectors=dirs[aligned].copy()
        vectors*=np.sign(vectors@direction)[:,None]
        ray=np.average(vectors,axis=0,weights=lengths[aligned]);ray/=np.linalg.norm(ray)
        base=hole-ray*((hole-center)@ray)
        tip=base+ray*np.sqrt(max(0.,radius**2-np.sum((base-center)**2)))
        candidates.append((float(lengths[aligned].max()/radius),base,tip,hole))
    if not candidates:return None
    candidates.sort(key=lambda row:-row[0])
    if any(np.linalg.norm(t[2]-candidates[0][2])>.08*radius for t in candidates[1:]):return None
    return candidates[0]


def central_unit(gray,center,radius,ocr):
    mask=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,41,10)
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    rectangles=[]
    for x,y,w,h,area in stats[1:]:
        if not (.11*radius<h<.28*radius and .53*h<w<1.6*h and .11*w*h<area<.74*w*h):continue
        middle=np.array([x+w/2,y+h/2])
        if abs(middle[0]-center[0])>.25*radius or not .42*radius<center[1]-middle[1]<.89*radius:continue
        # A neighbouring prefix must stay attached to the unit string.
        left=mask[max(0,y-1):y+h+1,max(0,x-round(.60*h)):x]
        if left.size and np.count_nonzero(left)>.055*h*h:continue
        pad=max(2,round(.16*h));rectangles.append([max(0,x-pad),min(gray.shape[1],x+w+pad),
                                                 max(0,y-pad),min(gray.shape[0],y+h+pad)])
    if not rectangles or len(rectangles)>12:return None
    words=ocr.recognize(gray,horizontal_list=rectangles,free_list=[],detail=1,batch_size=4,reformat=False)
    units={t.strip() for _,t,p in words if p>=.82 and t.strip() in ('V','A')}
    return next(iter(units)) if len(units)==1 else None


def observe(image,prior,ocr):
    if (prior.get('value') is not None or prior.get('kind')!='pointer' or
            prior.get('reason')!='need at least three visible scale labels' or
            (prior.get('distinct_numeric_labels_in_best_view') or 0)<3):return None
    from .electrical_legends import scan,recognize_labels
    from .electrical_refinement import grid_candidate
    size=np.array(image.shape[1::-1]);box=np.array([0,0,*size])
    rect=prior.get('bbox')
    if rect is not None:
        box=np.clip(np.rint(np.asarray(rect)*np.tile(size,2)),0,np.tile(size,2)).astype(int)
    x,y,r,b=box;crop=image[y:b,x:r]
    if min(crop.shape[:2])<75:return None
    features=gradients(crop)
    if features is None:return None
    ring=graduation_ring(features,[],0)
    if ring is None:return None
    axis=sight_line(features,ring)
    if axis is None:return None
    length,base,tip,hole=axis;c,R,pts,lens=ring;scaled=np.array(features[0].shape[::-1])
    fan=dict(center=c.tolist(),radius=R,ticks=pts.tolist(),lengths=lens.tolist(),size=scaled.tolist(),
             box=box.tolist(),rays=[[length*100,tip.tolist(),base.tolist()]])
    tokens=scan(ocr,crop,fan)+recognize_labels(ocr,image,fan)
    q=grid_candidate(image,fan,tokens)
    if not q or q['exact']<4 or q['mult']!=1:return None
    marks=sorted((float(a),float(v)) for v,a,exact,_ in q['matches'] if exact)
    phi=np.arctan2((tip-c)[0],-(tip-c)[1])
    first=min((marks[0],marks[-1]),key=lambda z:abs(phi-z[0]))
    if first[1]!=0 or abs(phi-first[0])>.035:return None
    # Do not round down a real small reading. Require a physical end line near the point
    # where the metal shaft crosses the arc, as well as an observed zero numeral.
    angle=np.arctan2((pts-c)[:,0],-(pts-c)[:,1])
    edge=min(angle) if first==marks[0] else max(angle)
    if abs(phi-edge)>.042:return None
    move=lambda point:((point/scaled*(box[2:]-box[:2])+box[:2])/size).tolist()
    vals=[v for _,v in marks]
    neighbour=marks[1] if first==marks[0] else marks[-2]
    unit=q.get('unit') or central_unit(features[0],c,R,ocr)
    if unit not in ('V','A','mV','mA','kV','µA',None):return None
    return dict(kind='pointer',status='candidate',value=0.,unit=unit,read_path='ring_needle_at_zero_mark',
        scale_values=vals,anchor_values=[0.,neighbour[1]],observed_scale_interval=[min(vals),max(vals)],
        pivot_xy_normalized=move(base),tip_xy_normalized=move(tip),sight_ring_xy_normalized=move(hole),
        bbox=(box/np.tile(size,2)).tolist(),pivot_kind='visible_needle_base',estimate_only=True,
        experimental=True,confidence=None,acceptance_passed=False,alarm=None)
