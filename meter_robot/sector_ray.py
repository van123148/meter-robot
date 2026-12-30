"""Find a thin needle on a registered scale using signed contrast along rays inside the dial."""
import cv2
import numpy as np


def numeral_agreement(template, query, centres, marks):
    """Correlate local printed digit strokes after mapping the query into the template plane."""
    centres=np.asarray(centres,dtype=float)
    spacing=np.median(np.linalg.norm(np.diff(centres,axis=0),axis=1))
    side=int(np.clip(round(spacing*.36),5,17))
    votes=[]
    for (x,y),mark in zip(centres,marks):
        x,y=int(round(x)),int(round(y))
        height=min(side,max(5,round(np.linalg.norm(np.array([x,y])-mark)*.62)))
        padding=3
        if x-side-padding<0 or y-height-padding<0 or x+side+padding>=360 or y+height+padding>=360:continue
        ref=template[y-height:y+height+1,x-side:x+side+1]
        target=query[y-height-padding:y+height+padding+1,x-side-padding:x+side+padding+1]
        if ref.std()<9 or target.std()<7:continue
        votes.append(float(cv2.matchTemplate(target,ref,cv2.TM_CCOEFF_NORMED).max()))
    if len(votes)<2:return 0.
    return float(np.median(votes))


def ray_canvas(image, positions, factor):
    """Keep only pixels touched by the rays and their local contrast samples."""
    h,w=image.shape[:2]
    margin=int(np.ceil(8/factor))+2
    flat=positions.reshape(-1,2)
    start=np.maximum(0,np.floor(flat.min(0)).astype(int)-margin)
    end=np.minimum((w,h),np.ceil(flat.max(0)).astype(int)+margin+1)
    if np.any(end<=start):
        return None
    x,y=start
    right,bottom=end
    crop=image[y:bottom,x:right]
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    resized=cv2.resize(gray,None,fx=factor,fy=factor,
                       interpolation=cv2.INTER_AREA if factor<1 else cv2.INTER_CUBIC)
    return resized.astype('f'),start


def sweep_round(image,anchors,pivot):
    """Search from a verified template pivot across the current photograph's entire graduated arc."""
    h,w=image.shape[:2];size=np.array([w,h]);center=np.asarray(pivot)*size
    points=anchors[:,1:]*size;vectors=points-center
    radius=np.linalg.norm(vectors,axis=1)
    if len(points)<3 or min(radius)<24 or min(radius)<.56*max(radius):return None
    radians=np.unwrap(np.arctan2(vectors[:,1],vectors[:,0]))
    if not ((np.diff(radians)>.08).all() or (np.diff(radians)<-.08).all()):return None
    if not 1.1<abs(radians[-1]-radians[0])<5.95:return None
    direction=1 if radians[-1]>radians[0] else -1
    radians*=direction
    angles=np.linspace(radians[0],radians[-1],641)
    lengths=np.interp(angles,radians,radius)
    rays=np.column_stack((np.cos(direction*angles),np.sin(direction*angles))).astype('f')
    normals=np.column_stack((-rays[:,1],rays[:,0]))
    factor=min(2.5,130/np.median(radius))
    xy=center+rays[:,None,:]*lengths[:,None,None]*np.linspace(.27,.87,53)[None,:,None]
    canvas=ray_canvas(image,xy,factor)
    if canvas is None:return None
    gray,origin=canvas
    xy=(xy-origin)*factor
    def sample(offset):
        loc=(xy+normals[:,None,:]*offset).astype('f')
        return cv2.remap(gray,loc[:,:,0],loc[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    main=sample(0)
    contrast=np.maximum.reduce([np.minimum(sample(d),sample(-d))-main for d in (2.8,4.6,6.5)])
    bands=np.array([np.median(a,axis=1) for a in np.array_split(contrast,3,axis=1)])
    score=np.minimum.reduce(bands).clip(0)*.52+bands.mean(0).clip(0)*.48
    idx=int(score.argmax());peak=score[idx]
    alt=max(score[abs(angles-angles[idx])>.14],default=0.)
    if peak<14 or peak<1.5*alt or min(bands[:,idx])<5:return None
    return dict(value=float(np.interp(angles[idx],radians,anchors[:,0])),
                tip=((center+rays[idx]*lengths[idx])/size).tolist(),line_signal=float(peak))


def sweep_sector(image, anchors, counter_polygon=None, unit_polygon=None, *, allow_estimate=False):
    h,w=image.shape[:2]
    anchors=np.asarray(anchors,float)
    if len(anchors)<3 or not np.all(np.diff(anchors[:,0])>0):return None
    points=anchors[:,1:]*[w,h]
    chord=np.linalg.norm(points[-1]-points[0])
    if chord<48:return None
    arc=points-points.mean(0)
    system=np.column_stack((2*arc,np.ones(len(arc))))
    centre=np.linalg.lstsq(system,(arc*arc).sum(1),rcond=None)[0][:2]+points.mean(0)
    tangents=np.diff(points,axis=0);length=np.linalg.norm(tangents,axis=1)
    if min(length)<3:return None
    normals=np.column_stack((-tangents[:,1],tangents[:,0]))/length[:,None]
    mids=(points[:-1]+points[1:])*.5
    normals*=np.where(((centre-mids)*normals).sum(1)>0,1,-1)[:,None]
    if min(np.linalg.norm(points-centre,axis=1))<.40*chord:return None
    samples=max(160,min(540,round(chord*1.4)))
    values=np.linspace(anchors[0,0],anchors[-1,0],samples)
    segment=np.searchsorted(anchors[1:,0],values,side='right').clip(0,len(points)-2)
    frac=(values-anchors[segment,0])/np.diff(anchors[:,0])[segment]
    intersections=points[segment]+frac[:,None]*tangents[segment]
    # A slight projective distortion or displacement between print and axis
    # changes the inward direction. Sample a narrow range of physical slopes.
    slopes=np.deg2rad(np.arange(-36,37,3))
    inward=centre-intersections
    inward/=np.linalg.norm(inward,axis=1)[:,None]
    angle=np.arctan2(inward[:,1],inward[:,0])[:,None]+slopes
    vec=np.stack((np.cos(angle),np.sin(angle)),axis=-1).astype('f')
    side=np.stack((-vec[:,:,1],vec[:,:,0]),axis=-1)
    # Work on a bounded native-resolution scale for reproducible line widths.
    factor=min(2.5,310/chord)
    endpoints=np.stack((np.broadcast_to(intersections[:,None,:],vec.shape),
                        intersections[:,None,:]+vec*(chord*.27)))
    canvas=ray_canvas(image,endpoints,factor)
    if canvas is None:return None
    gray,origin=canvas
    depth=(chord*factor*np.linspace(.025,.27,31)).astype('f')
    coords=((intersections-origin)*factor).astype('f')[:,None,None,:]+vec[:,:,None,:]*depth[None,None,:,None]
    def sample(offset):
        loc=coords+side[:,:,None,:]*offset
        return cv2.remap(gray,loc[...,0].reshape(samples,-1),loc[...,1].reshape(samples,-1),
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(samples,len(slopes),-1)
    middle=sample(0)
    response=np.maximum.reduce([np.minimum(sample(offset),sample(-offset))-middle for offset in (1.8,3.0,4.5)])
    # A narrow dark stroke must persist beyond the index marks. Short text strokes
    # or LCD counter edges seldom produce support in all three longitudinal bands.
    bands=np.stack([np.quantile(chunk,.57,axis=-1) for chunk in np.array_split(response,3,axis=-1)])
    score=np.maximum(0,np.min(bands,axis=0))**.65*np.maximum(0,np.mean(bands,axis=0))**.35
    if counter_polygon is not None or unit_polygon is not None:
        counter=np.zeros(gray.shape,np.uint8)
        for polygon in (counter_polygon,unit_polygon):
            if polygon is not None:
                vertices=(np.asarray(polygon)*[w,h]-origin)*factor
                cv2.fillPoly(counter,[np.round(vertices).astype('int32')],1)
        counter=cv2.dilate(counter,np.ones((5,5),np.uint8))
        pos=np.rint(coords).astype(int)
        overlap=counter[pos[...,1].clip(0,counter.shape[0]-1),pos[...,0].clip(0,counter.shape[1]-1)]>0
        # A needle crossing a counter remains visible on the face either side.
        # Only score its contrast on the annotated exposed part of the current photograph.
        eligible=(~overlap).sum(axis=-1)
        valid=~overlap
        clean=[]
        for band in np.array_split(np.arange(len(depth)),3):
            total=valid[:,:,band].sum(-1)
            strength=(response[:,:,band].clip(0,80)*valid[:,:,band]).sum(-1)/np.maximum(total,1)
            clean.append(np.where(total>=4,strength,np.nan))
        clean=np.stack(clean)
        present=np.isfinite(clean)
        floor=np.min(np.where(present,clean,np.inf),axis=0)
        mean=np.nan_to_num(clean).sum(0)/np.maximum(present.sum(0),1)
        score=np.where((present.sum(0)>=2)&(eligible>=15),np.minimum(floor,mean)*.65+mean*.35,0)
    best_idx,sl=np.unravel_index(score.argmax(),score.shape);peak=float(score[best_idx,sl])
    others=score.max(axis=1).copy();others[abs(np.arange(samples)-best_idx)<.042*samples]=0
    contrast=float(np.abs(response[best_idx,sl]).mean())
    if allow_estimate:
        if peak<2. or contrast<3.:return None
    elif peak<4.0 or peak<1.22*others.max() or contrast<5.5:return None
    top=intersections[best_idx];base=top+vec[best_idx,sl]*chord*.22
    return dict(value=float(values[best_idx]),tip=(top/[w,h]).tolist(),base=(base/[w,h]).tolist(),
                line_signal=round(peak,2),alternative_signal=round(float(others.max()),2))
