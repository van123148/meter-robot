"""Check the printed SI prefix on single-reading current dials."""
import re

import cv2
import numpy as np

from .unit_print import letter


def eligible(prior):
    return (prior.get('kind') == 'pointer' and prior.get('status') in (None, 'candidate')
            and prior.get('value') is not None and prior.get('unit') in ('mA', 'kA')
            and prior.get('multiplier', 1) == 1 and not prior.get('active_terminal')
            and not prior.get('channels') and not prior.get('selected_range')
            and not prior.get('current_prefix_evidence'))


def micro_pair(gray, threshold):
    """Locate an isolated µA legend. Check the descending left stroke below the A baseline."""
    height, width = gray.shape
    block = max(21, round(.14 * min(gray.shape))) | 1
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, block, threshold)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    chars = [(i, *box[:4]) for i, box in enumerate(stats[1:], 1)
             if max(8, .035 * height) <= box[3] <= .29 * height and .22 < box[2]/box[3] < 1.65
             and .08 < box[4]/(box[2]*box[3]) < .84]
    results = []
    for i, x, y, w, h in chars:
        if not (.18*width < x+.5*w < .82*width and .16*height < y+.5*h < .86*height):
            continue
        for j, px, py, pw, ph in chars:
            if (not .50*h < ph < .95*h or not .32*h < pw < .98*h
                    or not -.04*h <= x-px-pw <= .30*h or not .04*h <= py+ph-y-h <= .35*h):
                continue
            # A prefix in a longer printed part number or specification cannot set the dial's unit.
            if any(k not in (i, j) and -.05*h < max(px-nx-nw, nx-x-w) < .72*h
                   and abs(ny+nh/2-y-h/2) < .46*h for k,nx,ny,nw,nh in chars):
                continue
            prefix = labels[py:py+ph,px:px+pw] == j
            tail = prefix[max(0,y+h-py):]
            if (tail.shape[0] < 2 or tail[:, :pw//2].mean() < .22
                    or tail[:, (pw+1)//2:].mean() > .17):
                continue
            ch, score, _ = letter(prefix)
            if ch not in ('u', 'µ') or score < .76:
                continue
            cap, quality, margin = letter(labels[y:y+h,x:x+w] == i)
            if cap == 'A' and quality >= .78 and margin > .065:
                results.append(np.array([px, min(y,py), x+w, max(y+h,py+ph)]))
    return results[0] if len(results) == 1 else None


def milli_suffix(face, polygon):
    """Independently check the m and capital A in an OCR-proposed printed range."""
    points=np.asarray(polygon,np.float32)
    if points.shape != (4,2):
        return False
    width,height=[round(2*float(np.linalg.norm(points[n]-points[0]))) for n in (1,3)]
    if not 12 <= height <= 400 or not height <= width <= 1400:
        return False
    matrix=cv2.getPerspectiveTransform(points,np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]]))
    roi=cv2.warpPerspective(cv2.cvtColor(face,cv2.COLOR_BGR2GRAY),matrix,(width,height),borderMode=cv2.BORDER_REPLICATE)
    for threshold in (9,13,18):
        ink=cv2.adaptiveThreshold(roi,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,threshold)
        _,cc,stats,_=cv2.connectedComponentsWithStats(ink)
        glyphs=sorted((x,y,w,h,i) for i,(x,y,w,h,n) in enumerate(stats[1:],1)
                      if x>.45*width and .20*height<h<.89*height and n>=10 and .25<h/max(w,1)<3.5)
        if len(glyphs)<2:
            continue
        left,right=glyphs[-2:]
        x,y,w,h,j=left
        a,b,c,d,k=right
        if not (0<=a-x-w<=.36*d and .45*d<=h<=.87*d and abs(y+h-b-d)<=.16*d):
            continue
        m,ms,mg=letter(cc[y:y+h,x:x+w]==j)
        cap,cs,cg=letter(cc[b:b+d,a:a+c]==k)
        if m=='m' and ms>.73 and mg>.035 and cap=='A' and cs>.70 and cg>.05:
            return True
    return False


def range_label(face, prior, ocr):
    """A clipped kA rating can coexist with two mA legends for the measured leakage current."""
    if (not callable(getattr(ocr, 'readtext', None)) or prior.get('anchor_source') != 'matched_print'
            or len(prior.get('observed_scale_interval') or []) != 2):
        return None
    lo, hi = sorted(prior['observed_scale_interval'])
    if not 0 <= lo < hi:
        return None
    height, width = face.shape[:2]
    words = ocr.readtext(face, detail=1, width_ths=.20, mag_ratio=1.5, text_threshold=.35, low_text=.18)
    bounds = []
    supporting = []
    edge_rating = False
    for polygon, word, confidence in words:
        pts = np.asarray(polygon)
        x,y = pts.min(axis=0)
        r,b = pts.max(axis=0)
        word = word.strip().replace(' ', '')
        if re.search(r'kA$', word, re.I) and confidence > .42:
            if x > .04*width and r < .96*width:
                return None  # A complete kA legend inside the panel conflicts with the overlay.
            edge_rating = True
        if not re.search(r'[Iil0-9O]mA\W*$', word):
            continue
        center = pts.mean(axis=0)
        match = re.search(r'(\d[\dO.,]*)[-~–—](\d[\dO.,]*)mA\W*$', word)
        if match:
            try:
                values = [float(v.replace('O','0').replace(',','.')) for v in match.groups()]
            except ValueError:
                continue
            if confidence >= .24 and 0 <= values[0] <= lo and hi <= values[1]:
                bounds.append((center,[x,y,r,b],word,values,polygon))
        else:
            supporting.append((center,word))
    if not edge_rating or len(bounds) != 1:
        return None
    center,box,word,values,polygon = bounds[0]
    support = [text for other,text in supporting
               if np.linalg.norm((other-center)/[width,height]) > .25]
    if not support or not milli_suffix(face,polygon):
        return None
    return np.asarray(box), dict(method='printed_range_and_separate_current_mark',
                                 range_text=word, supporting_text=support[0], printed_interval=values,
                                 range_suffix_verified_by_shape=True)


def review(image, prior, ocr=None):
    if not eligible(prior):
        return prior
    h,w = image.shape[:2]
    frame = np.asarray(prior.get('bbox') or [0,0,1,1], dtype=float)
    if frame.shape != (4,) or not np.isfinite(frame).all():
        return prior
    x,y,r,b = np.rint(np.clip(frame,0,1)*[w,h,w,h]).astype(int)
    if min(r-x,b-y) < 48:
        return prior
    face = image[y:b,x:r]
    scale = min(1., 720 / max(face.shape[:2]))
    if scale < 1:
        face = cv2.resize(face,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    if prior['unit'] == 'mA':
        gray = cv2.cvtColor(face,cv2.COLOR_BGR2GRAY)
        box = micro_pair(gray, 7)
        if box is None:
            return prior
        check = micro_pair(gray, 13)
        if check is None or np.max(np.abs(check-box)) > max(2,.08*(box[3]-box[1])):
            return prior
        unit, evidence = 'µA', dict(method='isolated_micro_prefix_with_descender_and_capital_A')
    else:
        found = range_label(face, prior, ocr)
        if not found:
            return prior
        box, evidence = found
        unit = 'mA'
    absolute = box/[face.shape[1],face.shape[0],face.shape[1],face.shape[0]]
    unit_box = (absolute*[r-x,b-y,r-x,b-y]+[x,y,x,y])/[w,h,w,h]
    return dict(prior, unit=unit, unit_bbox=unit_box.tolist(),
                current_prefix_evidence=dict(evidence, prior_unit=prior['unit'], printed_unit=unit))
