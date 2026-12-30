"""Cross-check a display-localized numeric row and its punctuation at native resolution."""
from collections import Counter

import cv2
import numpy as np
from .reading import assemble_symbols


def dominant_row(result):
    boxes=result.boxes.xyxy.cpu().numpy()
    classes=result.boxes.cls.cpu().numpy()
    digits=np.flatnonzero(classes<10)
    if len(digits)<2:return None
    heights=boxes[:,3]-boxes[:,1]
    centers=(boxes[:,1]+boxes[:,3])/2
    anchor=digits[np.argmax(np.prod(boxes[digits,2:]-boxes[digits,:2],axis=1))]
    same=(abs(centers-centers[anchor])<.52*heights[anchor]) & (heights>.47*heights[anchor]) & (heights<1.62*heights[anchor])
    ids=digits[same[digits]]
    if len(ids)<2:return None
    ids=ids[np.argsort(boxes[ids,0])]
    cells=boxes[ids]
    pitch=np.diff((cells[:,0]+cells[:,2])/2)
    if len(pitch)>1 and (max(pitch)>1.65*np.median(pitch) or min(pitch)<.47*np.median(pitch)):
        return None
    x,y=cells[:,:2].min(0);r,b=cells[:,2:].max(0);ch=heights[anchor]
    symbols=(classes>=10)&(boxes[:,0]>x-.9*ch)&(boxes[:,2]<r+.4*ch)&(boxes[:,1]>y-.3*ch)&(boxes[:,3]<b+.23*ch)
    keep=np.r_[ids,np.flatnonzero(symbols)]
    try:
        text,_=assemble_symbols(boxes[keep],classes[keep],result.names)
    except ValueError:
        return None
    return text,cells


def decimal_gaps(reader,image,cells):
    from .display_dot import display_bounds
    x,y,r,b=display_bounds(cells,image.shape)
    detections=reader.dots.predict(image[y:b,x:r],imgsz=512,conf=.3,verbose=False)[0].boxes
    centers=cells[:,[0,2]].mean(1)
    gaps=set()
    for px,py,_,_ in detections.xywh.cpu().numpy():
        index=int((centers<px+x).sum())
        if 0<index<len(cells):
            pair=cells[index-1:index+1]
            baseline=pair[:,3].mean()
            height=(pair[:,3]-pair[:,1]).mean()
            if baseline-.30*height<=py+y<=baseline+.2*height:gaps.add(index)
    return gaps


def confirm_longer_row(reader,image,text,cells):
    """Re-detect cells in a tight crop and check that they refer to the same positions."""
    if not text.isdecimal() or decimal_gaps(reader,image,cells):return False
    height=np.median(cells[:,3]-cells[:,1])
    l,t=np.maximum(0,np.floor(cells[:,:2].min(0)-.13*height)).astype(int)
    r,b=np.minimum(image.shape[1::-1],np.ceil(cells[:,2:].max(0)+.13*height)).astype(int)
    crop=image[t:b,l:r]
    centres=(cells[:,:2]+cells[:,2:])/2
    for model in (reader.digits,reader.symbols):
        pred=model.predict(crop,imgsz=640,conf=.46,agnostic_nms=True,verbose=False)[0]
        other=dominant_row(pred)
        if other is None or other[0]!=text:return False
        aligned=(other[1][:,:2]+other[1][:,2:])/2+[l,t]
        if np.max(abs(aligned-centres))>.36*height:return False
    return True


def verify_display(reader,image,previous):
    h,w=image.shape[:2]
    if previous.get('read_path')=='display_search' and previous.get('displays_found')==1:
        bounds=np.array(previous['bbox'])*[w,h,w,h]
    else:
        proposals=reader.locate(image)
        if len(proposals)!=1:return previous
        bounds=proposals[0][1]
    size=bounds[2:]-bounds[:2]
    if size[0]<34 or size[1]<10:return previous
    evidence=[]
    for margin in (.005,.09,.18):
        left,top=np.maximum(0,np.floor(bounds[:2]-size*margin)).astype(int)
        right,bottom=np.minimum([w,h],np.ceil(bounds[2:]+size*margin)).astype(int)
        crop=image[top:bottom,left:right]
        pred=reader.row_model.predict(crop,imgsz=480,conf=.29,agnostic_nms=True,verbose=False)[0]
        sample=dominant_row(pred)
        if sample:evidence.append((sample[0],sample[1]+[left,top,left,top]))
    if not evidence:return previous
    counts=Counter(text.replace('.','') for text,_ in evidence)
    digits,votes=counts.most_common(1)[0]
    old=previous.get('text')
    # The original full-frame path can publish just the two or three clearly
    # visible glyphs of a longer register. Keep it out of the single-value field.
    conflict=bool(old and len(digits)>=len(old.replace('.',''))+2 and
                  (votes>=2 or sum(len(t.replace('.',''))>=len(digits)-1 for t,_ in evidence)>=2))
    chosen_evidence=None
    if old and votes<2 and len(digits)>=len(old.replace('.',''))+2:
        for word,cells in evidence:
            if len(word)>=len(old.replace('.',''))+2 and confirm_longer_row(reader,image,word,cells):
                chosen_evidence=(word,cells)
                break
        if chosen_evidence:
            digits=chosen_evidence[0];votes=2;conflict=True
        else:
            old_box=np.array(previous.get('bbox',bounds/[w,h,w,h]))*[w,h,w,h]
            if any(np.max([old_box[0]-c[0,0],c[-1,2]-old_box[2]])>.52*np.median(c[:,3]-c[:,1])
                   for _,c in evidence):
                conflict=True
    if votes<2:
        if (old and previous.get('decimal_method')=='integer_symbol_agreement' and len(counts)>=3 and
            old in counts and len(old)<=4):
            return veto(previous)
        return veto(previous) if conflict else previous
    matches=[(t,c) for t,c in evidence if t.replace('.','')==digits]
    words=Counter(t for t,_ in matches)
    c0=matches[0][1]
    # A geometrically different row is a different measurement.
    if any(np.max(np.abs(c[:,[0,2]].mean(1)-c0[:,[0,2]].mean(1)))>.48*np.median(c0[:,3]-c0[:,1]) for _,c in matches[1:]):
        return veto(previous) if conflict else previous
    punct={t for t in words if '.' in t}
    gaps=decimal_gaps(reader,image,c0)
    candidate=None
    if chosen_evidence:
        candidate=chosen_evidence[0]
    elif len(punct)==1:
        word=next(iter(punct))
        if gaps=={word.lstrip('-').index('.')} or (words[word]>=2 and not gaps):
            candidate=word
    elif not punct and not gaps:
        bound=np.r_[c0[:,:2].min(0),c0[:,2:].max(0)]
        ctc=reader.transcribe_bounds(image,bound)
        if any(s==digits for s in ctc):
            candidate=digits
    # Repadding the same digit detector can repeat one glyph confusion.
    # Resolve same-length competing readings only with a separate sequence OCR.
    if len(counts)>1:
        verified={}
        for word,cells in evidence:
            key=word.replace('.','')
            if len(key)!=len(digits):continue
            bound=np.r_[cells[:,:2].min(0),cells[:,2:].max(0)]
            ctc=reader.transcribe_bounds(image,bound)
            if sum(s.replace('.','')==key for s in ctc)>=1:
                if '.' in word and decimal_gaps(reader,image,cells)=={word.lstrip('-').index('.')}:
                    verified[key]=word
        if len(verified)==1:
            digits,candidate=next(iter(verified.items()))
    if candidate and (not old or old==candidate or conflict or
                      (old.replace('.','')==digits and '.' in candidate and bool(gaps))):
        result=dict(previous,status='candidate',text=candidate,value=float(candidate),
                    digit_string=digits.lstrip('-'),bbox=(bounds/[w,h,w,h]).tolist(),
                    displays_found=1,read_path='lcd_verified_row',decimal_method='window_row_and_punctuation')
        result.pop('reason',None)
        return result
    return veto(previous) if conflict or (old==digits and gaps) else previous


def veto(previous):
    return dict(previous,status='unreadable',value=None,text=None,reason='incomplete_row_or_decimal_conflict',
                read_path='lcd_verified_row')
