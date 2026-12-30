"""Locate a rectangular meter panel containing a fan of physically convergent ticks."""
import cv2
import numpy as np


def rectangular_face(image):
    h,w=image.shape[:2]
    factor=600/max(h,w)
    small=cv2.resize(image,(max(1,round(w*factor)),max(1,round(h*factor))))
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,35,100)
    closed=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours=list(cv2.findContours(closed,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0])
    for threshold in (105,145,175,205):
        mask=(gray>=threshold).astype(np.uint8)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        contours.extend(cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0])
    bounds=[]
    for contour in contours:
        area=abs(cv2.contourArea(contour))
        if area<.024*gray.size or area>.89*gray.size:continue
        hull=cv2.convexHull(contour)
        poly=cv2.approxPolyDP(hull,.040*cv2.arcLength(hull,True),True)
        if len(poly)!=4 or not cv2.isContourConvex(poly):continue
        p=poly[:,0].astype('f')
        ix=np.argsort(np.arctan2(p[:,1]-p[:,1].mean(),p[:,0]-p[:,0].mean()))
        p=p[ix]
        p=np.roll(p,-np.argmin(p.sum(1)),axis=0)
        sides=np.roll(p,-1,axis=0)-p
        lengths=np.linalg.norm(sides,axis=1)
        if min(lengths)<35 or max(lengths)/min(lengths)>3.4:continue
        unit=sides/lengths[:,None]
        if max(abs((unit*np.roll(unit,1,axis=0)).sum(1)))>.62:continue
        width=max(lengths[0],lengths[2])
        height=max(lengths[1],lengths[3])
        size=(max(1,round(width)),max(1,round(height)))
        corners=np.float32([[0,0],[size[0]-1,0],[size[0]-1,size[1]-1],[0,size[1]-1]])
        H=cv2.getPerspectiveTransform(p,corners)
        thumb=cv2.warpPerspective(gray,H,size)
        interior=thumb[3:-3,3:-3]
        if np.median(interior)<82:continue
        thumb=cv2.resize(thumb,None,fx=360/max(size),fy=360/max(size))
        size=thumb.shape[::-1]
        lines=cv2.createLineSegmentDetector().detect(thumb)[0]
        if lines is None:continue
        line=lines.reshape(-1,2,2)
        d=line[:,1]-line[:,0];m=line.mean(1);length=np.linalg.norm(d,axis=1)
        norm=np.c_[-d[:,1],d[:,0]]/length[:,None]
        usable=(length>=3)&(length<max(size)*.14)&(m[:,1]<size[1]*.82)
        # Oblique graduations have many orientations; case seams and text do not
        # form a regular radial band with support across the numbered face.
        pos=m[usable];norm=norm[usable]
        if len(pos)<16:continue
        best=0.
        for cx in np.linspace(.35,.92,7)*size[0]:
            for cy in np.linspace(.48,1.20,7)*size[1]:
                vec=pos-[cx,cy];r=np.linalg.norm(vec,axis=1)
                good=(abs((vec*norm).sum(1))<np.maximum(3,.035*r))&(r>.25*min(size))
                if np.sum(good)<12:continue
                ang=np.arctan2(vec[good,1],vec[good,0]);rad=r[good]/max(size)
                for bin in np.arange(.25,1.05,.06):
                    local=ang[abs(rad-bin)<.055]
                    n=len(np.unique(np.rint(local/.06)))
                    if n>=8:best=max(best,n)
        if best>=8:bounds.append((best,size,p/factor))
    if not bounds:return None
    score,size,p=max(bounds,key=lambda v:v[0])
    return p,score
