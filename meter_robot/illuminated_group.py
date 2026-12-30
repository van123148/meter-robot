"""Independent lit rows on cabinets where a threshold merges the windows and case."""

import cv2
import numpy as np


def aligned(a,b):
    sa=a[2:]-a[:2];sb=b[2:]-b[:2]
    if np.any(np.minimum(sa,sb)<.62*np.maximum(sa,sb)):return False
    diff=abs((a[:2]+a[2:]-b[:2]-b[2:])*.5)/np.maximum(sa,sb)
    return ((diff[0]<.65 and 1.65<diff[1]<10.) or (diff[1]<.65 and 1.20<diff[0]<7.))


def banks(image):
    """Look for red foreground strokes on at least two similarly sized dark windows."""
    h,w=image.shape[:2]
    mag=min(1.,1420/max(h,w))
    small=cv2.resize(image,None,fx=mag,fy=mag,interpolation=cv2.INTER_AREA)if mag<1 else image
    blue,green,red=cv2.split(small)
    band=cv2.subtract(red,cv2.max(blue,green))
    ink=np.uint8((red>115)&(band>61))
    if np.count_nonzero(ink)<120 or ink.mean()>.23:return []
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    rows=[]
    for k in (5,9,15,23):
        blobs=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((max(2,k//2),k),np.uint8))
        _,_,stats,_=cv2.connectedComponentsWithStats(blobs)
        for x,y,width,height,size in stats[1:]:
            if (size<85 or height<12 or width<21 or height>.38*len(gray) or
                not 1.22<width/height<6.8 or not .12*height<k<.5*height):continue
            pad=int(.21*height)
            if min(x,y,gray.shape[1]-x-width,gray.shape[0]-y-height)<pad:continue
            inside=ink[y:y+height,x:x+width].astype(bool)
            if not .137<inside.mean()<.75:continue
            if inside.mean()>.60 and np.mean(band[y:y+height,x:x+width]>147)>.57:continue
            patch=gray[y:y+height,x:x+width]
            if np.median(patch[~inside])>88:continue
            # Coherent figures with dark separation from surrounding labels.
            border=np.ones((height+2*pad,width+2*pad),bool)
            border[pad-1:pad+height+1,pad-1:pad+width+1]=False
            rect=np.array([x-pad,y-pad,x+width+pad,y+height+pad],int)
            ix=np.s_[rect[1]:rect[3],rect[0]:rect[2]]
            if (ink[ix][border].mean()>.042 or np.percentile(gray[ix][border],70)>106 or
                np.percentile(red[y:y+height,x:x+width][inside],70)<165):continue
            box=rect.astype(float)/mag
            row=np.array([x,y,x+width,y+height],float)/mag
            center=(row[:2]+row[2:])*.5
            if any(np.all(center>=b[:2])and np.all(center<=b[2:]) for _,b in rows):continue
            rows.append((row,box))
            if len(rows)>24:return []
    return [(a,b)for a,b in rows if any(aligned(a,c)for c,_ in rows)]
