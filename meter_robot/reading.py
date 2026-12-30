"""Strict lexical and scale checks shared by offline reading and tests."""
import math,re
NUMBER=re.compile(r'^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$')

def parse_number(text):
    text=text.strip().replace('\u2212','-')
    if not NUMBER.fullmatch(text): raise ValueError('ambiguous numeric text')
    value=float(text)
    if not math.isfinite(value):raise ValueError('non-finite number')
    return text,value

def digital_consensus(digit_string,ocr_items,min_confidence=.8):
    candidates=[]
    for item in ocr_items:
        if float(item[2])<min_confidence:continue
        try:text,value=parse_number(item[1])
        except ValueError:continue
        if ''.join(c for c in text if c.isdigit())==digit_string:candidates.append((text,value,float(item[2])))
    if len(candidates)!=1:raise ValueError('No unique high-confidence OCR agreement with digit detector')
    return candidates[0]

def scale_from_anchors(anchors,pointer_fraction):
    # anchors: (angular fraction, visible scale value); no guessed endpoints.
    if len(anchors)<3:raise ValueError('need at least three visible scale labels')
    anchors=sorted(anchors)
    if any(b[0]-a[0]<.025 for a,b in zip(anchors,anchors[1:])):raise ValueError('ambiguous multiple scales')
    xs=[a[0] for a in anchors];ys=[a[1] for a in anchors]
    if xs[-1]-xs[0]<.4 or any(b<=a for a,b in zip(ys,ys[1:])):raise ValueError('insufficient or non-monotonic scale')
    mx=sum(xs)/len(xs);my=sum(ys)/len(ys)
    slope=sum((x-mx)*(y-my) for x,y in anchors)/sum((x-mx)**2 for x in xs)
    intercept=my-slope*mx
    if max(abs(slope*x+intercept-y) for x,y in anchors)>.02*abs(slope):raise ValueError('scale not linear or OCR inconsistent')
    if not xs[0]<=pointer_fraction<=xs[-1]:raise ValueError('pointer outside observed scale anchors')
    return slope*pointer_fraction+intercept,intercept,intercept+slope

def interpolate_visible_scale(anchors,pointer_fraction):
    """Reference report Wu/Lu §4.3: interpolate adjacent observed marks, never extrapolate.
    Fractions must already share one rectified scale and direction; this cannot rectify perspective.
    """
    if len(anchors)<3:raise ValueError('need at least three visible scale labels')
    if not math.isfinite(pointer_fraction):raise ValueError('invalid pointer position')
    ordered=sorted((float(x),float(y)) for x,y in anchors)
    if any(not math.isfinite(v) for xy in ordered for v in xy):raise ValueError('non-finite scale anchor')
    if any(b[0]-a[0]<.025 for a,b in zip(ordered,ordered[1:])):raise ValueError('ambiguous multiple scales')
    differences=[b[1]-a[1] for a,b in zip(ordered,ordered[1:])]
    if not (all(v>0 for v in differences) or all(v<0 for v in differences)):raise ValueError('non-monotonic scale')
    for left,right in zip(ordered,ordered[1:]):
        if left[0]<=pointer_fraction<=right[0]:
            ratio=(pointer_fraction-left[0])/(right[0]-left[0])
            return {'value':left[1]+ratio*(right[1]-left[1]),'bracket':[list(left),list(right)],'observed_range':[min(y for _,y in ordered),max(y for _,y in ordered)],'method':'adjacent_visible_marks'}
    raise ValueError('pointer outside observed scale anchors')

def assemble_symbols(boxes,classes,names):
    """Reference report Wu/Lu §4.2.1: preserve 0-9, decimal and minus in spatial order."""
    if len(boxes)!=len(classes) or not len(boxes):raise ValueError('missing symbol detections')
    items=sorted(zip(boxes,classes),key=lambda x:x[0][0])
    chars=[];digits=[]
    for b,c in items:
        label=names[int(c)];char={'minus':'-','decimal':'.'}.get(label,label)
        if char not in '0123456789.-' or len(char)!=1:raise ValueError('unsupported symbol')
        chars.append(char)
        if char.isdigit():digits.append(b)
    if not digits:raise ValueError('no digits')
    heights=sorted(b[3]-b[1] for b in digits);height=heights[len(heights)//2]
    centers=[(b[1]+b[3])/2 for b in digits]
    if height<=0 or max(centers)-min(centers)>.5*height:raise ValueError('multiple rows or excessive perspective')
    for (box,_),char in zip(items,chars):
        cy=(box[1]+box[3])/2;baseline=sum(b[3] for b in digits)/len(digits)
        if char=='.' and not baseline-.35*height<=cy<=baseline+.2*height:raise ValueError('decimal outside baseline')
        if char=='-' and abs(cy-sum(centers)/len(centers))>.3*height:raise ValueError('minus outside digit row')
    return parse_number(''.join(chars))
