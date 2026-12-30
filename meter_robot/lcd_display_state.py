"""Identify an LCD lamp test from several simultaneously energized decimal positions."""
from itertools import combinations
import re

import cv2
import numpy as np

from .lcd_illumination import ink_image


def suspect(result):
    if (result.get('kind')!='digital' or result.get('status')!='candidate' or
            result.get('value') is None or result.get('display_state')):return False
    path=result.get('read_path') or ''
    if 'led' in path or path=='verified_emitting_register':return False
    digits=(result.get('text') or '').lstrip('+-').replace('.','')
    return bool(re.fullmatch(r'1?8{1,8}',digits)) and len(digits)>=2


def repeated_ink(mask,dots):
    h,w=mask.shape;pitch=(dots[-1][0]-dots[0][0])/2
    base=np.mean([p[1] for p in dots]);cap=min(1.74*pitch,base)
    if cap<.22*h:return False
    y=max(0,round(base-.94*cap));b=min(h,round(base-.10*cap))
    cells=[]
    for center in [dots[0][0]-pitch,*[p[0] for p in dots],dots[-1][0]+pitch]:
        x=round(center-.89*pitch);r=round(center-.09*pitch)
        if x<0 or r>w or r<=x:continue
        tile=cv2.resize(mask[y:b,x:r],(26,48),interpolation=cv2.INTER_AREA)>.46
        if not .16<np.mean(tile)<.77:continue
        # Both halves carry an upright stroke, and a band crosses the middle.
        if any(np.max(tile[i:j].mean(axis=0))<.60 for i,j in ((6,17),(29,41))):continue
        if np.max(np.mean(tile[18:34],axis=1))<.54:continue
        cells.append(tile)
    return any(2*np.count_nonzero(a&b)>.78*(a.sum()+b.sum()) for a,b in combinations(cells,2))


def dot_triplets(mask,row=None):
    h,w=mask.shape
    _,_,stats,centers=cv2.connectedComponentsWithStats(mask)
    dots=sorted((cx,cy,dw,dh) for (x,y,dw,dh,a),(cx,cy) in zip(stats[1:],centers[1:])
                if .42*h<cy<.985*h and max(2,.014*h)<=min(dw,dh) and
                max(dw,dh)<.17*h and .44<dw/dh<2.15 and a>=.55*dw*dh)
    for first in dots:
        if row is not None and not row[3]-.27*(row[3]-row[1])<first[1]<row[3]+.105*(row[3]-row[1]):
            continue
        peers=[d for d in dots if d[0]>first[0] and abs(d[1]-first[1])<.64*max(d[3],first[3]) and
               .59<d[2]/first[2]<1.65 and .60<d[3]/first[3]<1.62]
        for second,third in combinations(peers,2):
            p=second[0]-first[0]
            if not .09*w<p<.34*w or p<3.4*max(first[2:]) or abs(third[0]-second[0]-p)>.135*p:continue
            if any(first[0]+.12*p<x<third[0]-.12*p and abs(x-second[0])>.12*p and
                   abs(cy-first[1])<.62*first[3] and
                   .52*first[3]<dh<1.8*first[3] and dw<1.7*first[2]
                   for (x0,y0,dw,dh,a),(x,cy) in zip(stats[1:],centers[1:])):continue
            if repeated_ink(mask,[first,second,third]):yield np.array([first[:2],second[:2],third[:2]])


def lamp_test(image,row):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    if min(gray.shape)<20:return False
    # Dots on a display stay in the same places as the foreground threshold moves.
    for tile in (gray,255-gray):
        signal=ink_image(tile)
        if signal is None:continue
        seen=[]
        for cut in (29,43,58,70,83):
            current=list(dot_triplets(np.uint8(signal>cut),row))
            if any(np.max(np.abs(a-b))<max(2,.025*gray.shape[0]) for a in current for b in seen):return True
            seen.extend(current)
    return False
