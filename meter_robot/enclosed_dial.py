"""Recheck a projected needle that falls outside the visible paper dial."""
import cv2
import numpy as np

from .circular_reading import SIZE, legends, numbers_from, tracks, visible_ray
from .dial_labels import PASCALS


def eligible(prior):
    return (prior.get('kind') == 'pointer' and prior.get('status') == 'candidate'
            and prior.get('read_path') == 'local_angular_bracket' and prior.get('geometry_method') == 'estimated_pose'
            and prior.get('value') is not None and prior.get('multiplier', 1) == 1
            and prior.get('unit') in (None, *PASCALS) and prior.get('selected_channel') is None
            and not prior.get('channels') and not prior.get('active_terminal'))


def paper_transform(image, pivot, tip):
    """Look for a closed, light elliptical face containing the pivot but excluding the proposed tip."""
    h,w = image.shape[:2]
    scale = min(1., 800/max(h,w))
    small = cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale<1 else image
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:,:,1]
    level, _ = cv2.threshold(gray,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    white = ((gray>max(90,level)) & (saturation<75)).astype('uint8')
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
    contours,_ = cv2.findContours(white,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if len(contour)<12 or cv2.pointPolygonTest(contour, tuple(pivot*scale), False)<0:
            continue
        center,diameters,angle=cv2.fitEllipse(contour)
        radii=np.array(diameters)*.5
        if radii.min()<28 or radii.min()/radii.max()<.42:
            continue
        if abs(cv2.contourArea(contour)/(np.pi*np.prod(radii))-1)>.08:
            continue
        theta=np.deg2rad(angle)
        axes=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        stretch=axes@np.diag(1/radii)@axes.T
        edge=np.linalg.norm((contour[:,0]-center)@stretch.T,axis=1)
        if np.quantile(abs(edge-1),.85)>.08 or np.linalg.norm(stretch@(pivot*scale-center))>.26:
            continue
        if np.linalg.norm(stretch@(tip*scale-center))<1.12:
            continue
        radius=SIZE*.45
        return np.column_stack([radius*stretch*scale, SIZE/2-radius*stretch@center])
    return None


def spindle(face):
    gray=cv2.cvtColor(face,cv2.COLOR_BGR2GRAY)
    _,ink=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    dist=cv2.distanceTransform(ink,cv2.DIST_L2,5)
    yy,xx=np.ogrid[:SIZE,:SIZE]
    central=(xx-SIZE/2)**2+(yy-SIZE/2)**2 < (SIZE*.080)**2
    _,width,_,pt=cv2.minMaxLoc(dist,mask=central.astype('uint8'))
    if not SIZE*.009<width<SIZE*.067:
        return None
    return np.array(pt,dtype=float)


def review(image,prior,ocr):
    if not eligible(prior):
        return prior
    xy=np.asarray([prior.get('pivot_xy_normalized'),prior.get('tip_xy_normalized')])
    if xy.shape!=(2,2) or not np.issubdtype(xy.dtype,np.number) or not np.isfinite(xy).all():
        return prior
    size=np.array(image.shape[1::-1])
    box=np.asarray(prior.get('bbox') or [0,0,1,1],dtype=float)
    if box.shape!=(4,) or not np.isfinite(box).all():
        return prior
    x,y,r,b=np.rint(np.clip(box,0,1)*np.tile(size,2)).astype(int)
    if min(r-x,b-y)<60:
        return prior
    cropped=image[y:b,x:r]
    warp=paper_transform(cropped,*(xy*size-[x,y]))
    if warp is None:
        return prior
    face=cv2.warpAffine(cropped,warp,(SIZE,SIZE),borderMode=cv2.BORDER_REPLICATE)
    hub=spindle(face)
    if hub is None:
        return prior
    ray=visible_ray(face,hub,SIZE*.42)
    if ray is None:
        return prior
    theta,contrast,lead=ray
    gray=cv2.cvtColor(face,cv2.COLOR_BGR2GRAY)
    words=ocr.readtext(gray,detail=1,paragraph=False,width_ths=.13,text_threshold=.42,low_text=.23,mag_ratio=1.3)
    digits=ocr.readtext(gray,detail=1,paragraph=False,width_ths=.13,text_threshold=.36,low_text=.18,
                        mag_ratio=1.4,allowlist='0123456789.,-')
    numbers=numbers_from(digits)
    if len(numbers)<4:
        return prior
    models=tracks(numbers,hub)
    estimates=[]
    for count,_,angles,values,_ in models:
        if count<4:
            continue
        sign=np.sign(angles[-1]-angles[0])
        along=sign*(angles-angles[0])
        offset=sign*(theta-angles[0])%(2*np.pi)
        if not along[0]<=offset<=along[-1]:
            continue
        left=np.searchsorted(along,offset,side='right').clip(1,len(along)-1)-1
        estimates.append((float(np.interp(offset,along,values)),values,left))
    if not estimates:
        return prior
    value,marks,left=estimates[0]
    if any(abs(other-value)>.025*np.ptp(marks) for other,_,_ in estimates[1:]):
        return prior
    unit,factor,_=legends(words)
    if factor!=1 or (unit is not None and (unit not in PASCALS or prior.get('unit') not in (None,unit))):
        return prior
    unit=unit or prior.get('unit')
    inv=cv2.invertAffineTransform(warp)
    def original(point):
        return ((inv[:,:2]@point+inv[:,2]+[x,y])/size).tolist()
    tip=hub+SIZE*.42*np.array([np.cos(theta),np.sin(theta)])
    corrected=dict(prior,value=value,printed_value=value,read_path='enclosed_face_verified_shaft',unit=unit,
                   anchor_values=marks[left:left+2].tolist(),observed_scale_interval=[float(min(marks)),float(max(marks))],
                   pivot_xy_normalized=original(hub),tip_xy_normalized=original(tip),
                   geometry_method='enclosed_face_and_continuous_shaft',
                   enclosed_face_evidence=dict(printed_values=marks.tolist(),shaft_contrast=contrast,peak_ratio=lead,
                                               source_read_path=prior['read_path']))
    for key in ('anchor_text','anchor_ocr_confidence','angular_fraction','local_scale_review','needle_body_evidence'):
        corrected.pop(key,None)
    if unit in PASCALS:
        corrected.update(quantity='pressure',instrument_type='pressure_gauge',instrument_type_source='visible_scale')
    return corrected
