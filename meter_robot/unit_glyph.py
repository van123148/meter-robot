"""Recognize an isolated printed A or V which scene OCR missed on a dial face."""
from functools import lru_cache

import cv2
import numpy as np


def glyph_mask(binary):
    points=cv2.findNonZero(binary)
    if points is None:return None
    x,y,w,h=cv2.boundingRect(points)
    letter=binary[y:y+h,x:x+w].astype('f')
    # A perspective-tilted V often looks unlike its upright font at either side.
    # Remove only the horizontal drift of its centre line before comparison.
    yy,xx=np.nonzero(letter)
    top=xx[yy<.23*h];bottom=xx[yy>.77*h]
    if len(top) and len(bottom):
        drift=np.clip((np.mean(bottom)-np.mean(top))/(h*.77),-.38,.38)
        transform=np.float32([[1,-drift,.45*h],[0,1,0]])
        letter=cv2.warpAffine(letter,transform,(w+h,h))
        x,y,w,h=cv2.boundingRect((letter>.40).astype(np.uint8))
        letter=letter[y:y+h,x:x+w]
    letter=cv2.resize(letter,(28,36),interpolation=cv2.INTER_AREA)>.40
    # A small tolerance accommodates different antialiasing and worn print.
    return cv2.dilate(letter.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)


@lru_cache(maxsize=1)
def alphabet():
    letters=[]
    shapes=[]
    for text in 'AVXUYH4701MKWN':
        for font in (cv2.FONT_HERSHEY_SIMPLEX,cv2.FONT_HERSHEY_DUPLEX,
                     cv2.FONT_HERSHEY_TRIPLEX,cv2.FONT_HERSHEY_COMPLEX):
            for width in (1,2,3):
                view=np.zeros((52,54),np.uint8)
                cv2.putText(view,text,(8,39),font,1.2,1,width)
                shapes.append(glyph_mask(view))
                letters.append(text)
    return np.array(letters),np.array(shapes)


def isolated_glyph(gray,tokens):
    """Return a single unit only when its silhouette, isolation and size agree."""
    height,width=gray.shape
    letters,shapes=alphabet()
    # Use local contrast so shadows and a bright display cover do not remove ink.
    ink=cv2.adaptiveThreshold(gray,1,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV,45,8)
    _,components,stats,_=cv2.connectedComponentsWithStats(ink)
    found=[]
    for idx,(x,y,w,h,area) in enumerate(stats[1:],1):
        if not (12<=h<=.19*height and .38<=w/h<=1.45 and .14<=area/(w*h)<=.70):continue
        cx,cy=x+w/2,y+h/2
        if not (.10<cx/width<.90 and .17<cy/height<.90):continue
        l,r=x-round(.85*h),x+w+round(.52*h)
        if l<0 or r>width or y<3 or y+h>=height:continue
        if ink[y:y+h,l:x].sum()>.037*h*h or ink[y:y+h,x+w:r].sum()>.032*h*h:continue
        # Ignore a V-shaped scratch inside a recognized digit, word or terminal label.
        if any(conf>.70 and text.strip() not in ('A','V','4') and
               abs(xy[0]*width-cx)<.52*w and abs(xy[1]*height-cy)<.52*h
               for text,conf,xy in tokens):continue
        actual=glyph_mask((components[y:y+h,x:x+w]==idx).astype('f'))
        scores=np.logical_and(actual,shapes).sum((1,2))/np.logical_or(actual,shapes).sum((1,2))
        best=int(scores.argmax());letter=letters[best]
        if letter not in ('A','V') or scores[best]<.69:continue
        if max(scores[letters!=letter])>scores[best]-.095:continue
        found.append((str(letter),float(scores[best]),[cx/width,cy/height]))
    return found[0] if len(found)==1 else None
