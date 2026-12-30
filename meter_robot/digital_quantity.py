"""Choose a live measurement from separate numeric rows and visible engineering units."""
import re
from dataclasses import replace

import cv2
import numpy as np

from .measurement_rows import Register, _band_proposals, detector_registers, find_registers
from .lcd_segment_row import verified_rows
from .measurement_units import UNIT_QUANTITY, assign_units, quantity_matches, screen_unit, unit_labels
from .unit_print import printed_labels,check_prefix,panel_prefix_case
from .register_marks import restore_marks


NUMBER_WITH_UNIT=re.compile(r'([+\-]?(?:\d+(?:\.\d+)?|\.\d+))\s*(.*)')
SECONDARY_LABEL=re.compile(r'^(?:PEAK\s*)?(?:MAX(?:IMUM)?|MIN(?:IMUM)?|AVG|AVERAGE|REF|SET|LIMIT|RANGE|MEM|TIMER|ELAPSED)$',re.I)


def tokens(model, image):
    p=model.predict(image,imgsz=640,conf=.32,agnostic_nms=True,verbose=False)[0]
    return [(p.names[int(i)],float(c),b) for i,c,b in
            zip(p.boxes.cls.tolist(),p.boxes.conf.tolist(),p.boxes.xyxy.cpu().numpy())]


def box_ocr(ocr,image):
    height,width=image.shape[:2]
    view=image
    if max(height,width)>1280:
        scale=1280/max(height,width)
        view=cv2.resize(image,(max(1,round(width*scale)),max(1,round(height*scale))),interpolation=cv2.INTER_AREA)
    coordinate_scale=np.array([width/view.shape[1], height/view.shape[0]])
    result=[]
    for poly,text,c in ocr.readtext(view,min_size=5,detail=1,width_ths=.1):
        p=np.asarray(poly)
        if view is not image:
            p=p*coordinate_scale
        result.append((text,float(c),np.r_[p.min(0),p.max(0)]))
    return result


def historical_row(box,words):
    x,y,_,b=box;height=b-y
    return any(SECONDARY_LABEL.fullmatch(label.strip()) and c>.55 and
               -.2*height<x-q[2]<2.45*height and abs((q[1]+q[3]-y-b)/2)<.52*height for label,c,q in words)


def boxed_statistic(ocr, image, row):
    """Read an outlined AVG/MIN/MAX badge beside a smaller numeric register."""
    left,top,_,bottom = row.box
    h = row.height
    x, y = max(0,int(left-3.8*h)), max(0,int(top-.25*h))
    patch = image[y:min(image.shape[0],round(bottom+.25*h)),x:max(0,int(left))]
    if min(patch.shape[:2]) < 9:
        return False
    gray = cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
    if row.polarity == 'light':
        gray = 255-gray
    k = max(5,round(.4*h)) | 1
    background = cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    ink = cv2.subtract(background,gray)
    peak = np.percentile(ink,96)
    if peak < 12:
        return False
    previous = []
    for fraction in (.50,.65):
        contours, tree = cv2.findContours(np.uint8(ink>fraction*peak),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)
        current = []
        for i, contour in enumerate(contours):
            l,t,w,bh = cv2.boundingRect(contour)
            if (tree[0,i,2] < 0 or not .21*h < bh < .65*h or not 1.6 < w/bh < 4.2
                    or not 0 < left-(x+l+w) < 2.45*h or abs(y+t+bh/2-(top+bottom)/2) > .52*h
                    or cv2.contourArea(contour) < .71*w*bh):
                continue
            pad = max(1,round(.22*bh))
            interior = gray[t+pad:t+bh-pad,l+pad:l+w-pad]
            low,high = np.percentile(interior,[8,85])
            if high-low < 14:
                continue
            letters = np.uint8(np.clip((interior.astype(float)-low)*255/(high-low),0,255))
            view = cv2.resize(letters,(round(36*letters.shape[1]/letters.shape[0]),36),interpolation=cv2.INTER_CUBIC)
            view = cv2.copyMakeBorder(view,5,5,6,6,cv2.BORDER_CONSTANT,value=255)
            words = ocr.recognize(view,detail=1,reformat=False)
            if len(words) == 1:
                _, text, confidence = words[0]
                word = text.strip('[]{}()| ').upper()
                if word in ('AVG','MAX','MIN','REF','MEM') and confidence >= .55:
                    if any(word == s and abs(l-a)+abs(t-b) < .20*h for s,a,b in previous):
                        return True
                    current.append((word,l,t))
        previous = current
    return False


def non_live_row(row):
    return dict(kind='digital',status='unreadable',text=None,value=None,unit=None,
                bbox=row['bbox'],reason='displayed_setting_or_stored_value',alarm=None,acceptance_passed=False)


def clock_row(image, row):
    """Verify the two vertically aligned dots of a time separator in the digit band."""
    if not re.fullmatch(r'\d{2}\.?\d{2}(?:\.?\d{2})?', row.text):
        return False
    digits=row.text.replace('.','')
    if any(int(digits[i:i+2])>=60 for i in range(2,len(digits),2)):
        return False
    left,top,right,bottom=np.rint(row.box).astype(int)
    h,w=image.shape[:2]
    tile=image[max(0,top):min(h,bottom),max(0,left):min(w,right)]
    if min(tile.shape[:2])<9:
        return False
    # Evaluate at the same glyph height on close-ups and distant displays.
    height=56
    width=max(1,round(tile.shape[1]*height/tile.shape[0]))
    gray=cv2.resize(cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY),(width,height),interpolation=cv2.INTER_LINEAR)
    if row.polarity=='light':
        gray=255-gray
    low,high=np.percentile(gray,[8,83])
    if high-low<16:
        return False
    positions=[width*i/len(digits) for i in range(2,len(digits),2)]
    votes=[0]*len(positions)
    for fraction in (.32,.47,.64):
        _,_,stats,_=cv2.connectedComponentsWithStats((gray<low+fraction*(high-low)).astype('uint8'))
        dots=[(x+dw/2,y+dh/2) for x,y,dw,dh,area in stats[1:]
              if .045*height<=min(dw,dh) and max(dw,dh)<.22*height and .48<dw/dh<1.9
              and area>.43*dw*dh and .18*height<y+dh/2<.99*height]
        for i,position in enumerate(positions):
            nearby=[(x,y) for x,y in dots if abs(x-position)<.47*width/len(digits)]
            if any(abs(x-l)<.075*height and .18*height<z-y<.51*height for x,y in nearby for l,z in nearby):
                votes[i]+=1
    return all(v>=2 for v in votes)


def screen_state(words, shape, channel=None):
    """Detect displayed operating states from legends and their positions on this frame."""
    height, width = shape[:2]
    normalized = [(s.strip().upper(), c, box) for s,c,box in words]
    # A sensitivity setting can spell HI SE or LO SE in the same large segment
    # cells used for readings. Its final letters resemble the digits 5 and 6.
    for level, confidence, a in normalized:
        if level not in ('HI','H1','H','H)','H]','HIGH','LO','L0','LOW') or confidence < .2:
            continue
        glyph_height = a[3]-a[1]
        if glyph_height < .16*height:
            continue
        for suffix, score, b in normalized:
            if (suffix in ('SE','SENS','SENSE') and score >= .32 and .6*glyph_height < b[3]-b[1] < 1.6*glyph_height
                    and -.12*glyph_height < b[0]-a[2] < 1.15*glyph_height
                    and abs((a[1]+a[3]-b[1]-b[3])/2) < .30*glyph_height):
                return 'sensitivity_setting'
    ac_dc = {s for s,c,_ in normalized if s in ('AC', 'DC') and c >= .17}
    unit_bank = any(re.search(r'FVA|VAF|AFV|VA.*HZ|HZ.*VA', s) and c >= .10
                    for s,c,_ in normalized)
    if ac_dc == {'AC','DC'} and unit_bank and any(s in ac_dc and c >= .55 for s,c,_ in normalized):
        return 'segment_test'

    for word, confidence, box in normalized:
        if word != 'OL' or confidence < .67:
            continue
        x,y,r,b = box
        if not (.13*height < b-y < .65*height and r-x > .14*width):
            continue
        context = any((s == 'CONTINUITY' or screen_unit(s) in ('Ω','V','A')) and c >= .65
                      and abs((bounds[1]+bounds[3]-y-b)/2) < b-y for s,c,bounds in normalized)
        other_reading = any(NUMBER_WITH_UNIT.fullmatch(s) and c >= .65 and q[3]-q[1] > .75*(b-y)
                            for s,c,q in normalized)
        if context and not other_reading:
            return 'over_range'

    if channel and not channel.get('unit') and not channel.get('channels'):
        text = channel.get('text') or ''
        bounds = channel.get('bbox')
        if re.fullmatch(r'\d{3,7}', text) and bounds is not None:
            # A unitless boot display repeats the identifier printed on the bezel above it.
            model = re.compile(r'[A-Z]{1,5}[- ]?' + text + r'[A-Z]{0,3}')
            top = bounds[1]*height
            if any(model.fullmatch(s) and c >= .84 and q[3] < top for s,c,q in normalized):
                return 'model_identifier'
    return None


def state_result(state):
    return dict(kind='digital', status='unreadable', display_state=state, text=None,
                value=None, unit=None, alarm=None, acceptance_passed=False,
                read_path='display_status_text', reason='meter_indicates_'+state)


def printed_rows(words,shape):
    h,w=shape[:2]; rows=[]; attached=[]
    for token,conf,box in words:
        m=NUMBER_WITH_UNIT.fullmatch(token.strip().replace('−','-'))
        if not m or conf<.72:
            continue
        value,suffix=m.groups()
        if suffix and not screen_unit(suffix):
            continue
        x,y,r,b=box; height=b-y
        if height<max(8,.065*h) or r-x<.045*w:
            continue
        if historical_row(box,words):
            continue
        signs={t.strip().replace('−','-') for t,c,q in words if t.strip() in ('-','−','+') and c>=.75
              and -.13*height<x-q[2]<1.20*height and abs((q[1]+q[3]-y-b)/2)<.36*height}
        if len(signs)>1:
            continue
        if signs and value[0] not in '+-':
            value=next(iter(signs))+value
        rows.append(Register(value,box,height,conf,1,'dark'));attached.append(screen_unit(suffix))
    matched=assign_units(rows,unit_labels(words))
    return [(row,(u,row.box) if u else unit) for row,u,unit in zip(rows,attached,matched) if u or unit]


def graphic_unit(row, words):
    """Let other visible number fields compete for their own labels."""
    rivals=[]
    for token,confidence,box in words:
        match=NUMBER_WITH_UNIT.fullmatch(token.strip())
        if not match or confidence<.65 or (match[2] and not screen_unit(match[2])):
            continue
        height=box[3]-box[1]
        overlap=np.maximum(0,np.minimum(row.box[2:],box[2:])-np.maximum(row.box[:2],box[:2]))
        if overlap.prod()>.40*np.prod(box[2:]-box[:2]) or height<.16*row.height:
            continue
        rivals.append(Register(match[1],box,height,confidence,1,'light'))
    return assign_units([row,*rivals],unit_labels(words))[0]


def read_text_channels(ocr,image,prior,target,words=None):
    if words is None:
        words=box_ocr(ocr,image)
    h,w=image.shape[:2]
    primary_row=None
    first_unit=None
    if prior.get('value') is not None and prior.get('bbox') is not None:
        bounds=np.asarray(prior['bbox'])*[w,h,w,h]
        if historical_row(bounds,words):
            prior=non_live_row(prior)
        elif not prior.get('unit') and prior.get('read_path') in ('matrix_screen_ocr','tft_glyph_row'):
            primary_row=Register(prior['text'],bounds,bounds[3]-bounds[1],1.,1,'light')
            first_unit=graphic_unit(primary_row,words)
    first=printed_rows(words,image.shape)
    if not first and first_unit is None:
        return prior
    factor=min(1.65,960/max(h,w))
    if .93<factor<1.07:factor=.8
    large=cv2.resize(image,None,fx=factor,fy=factor,interpolation=cv2.INTER_CUBIC)
    sx,sy=large.shape[1]/w,large.shape[0]/h
    second_words=[(t,c,b/[sx,sy,sx,sy]) for t,c,b in box_ocr(ocr,large)]
    if first_unit is not None:
        second_unit=graphic_unit(primary_row,second_words)
        if second_unit and second_unit[0]==first_unit[0] and np.max(abs(second_unit[1]-first_unit[1]))<.35*primary_row.height:
            unit,unit_box=first_unit
            prior=dict(prior,unit=unit,quantity=UNIT_QUANTITY[unit],unit_evidence='same_row_ocr_two_scales',
                       unit_bbox=np.clip(unit_box/[w,h,w,h],0,1).tolist())
    second=printed_rows(second_words,image.shape)
    pairs=[(r,u) for r,u in first if any(r.text==s.text and u[0]==v[0]
           and np.max(abs(s.box-r.box))<.32*r.height for s,v in second)]
    if not pairs:
        return prior
    chans=[dict(candidate(r,u,image.shape),read_path='printed_measurement_row') for r,u in pairs]
    heights=[r.height for r,_ in pairs]
    graphic=prior.get('read_path') in ('matrix_screen_ocr','tft_glyph_row') and prior.get('value') is not None
    if graphic:
        # OCR may split the last precision digit off the primary. Keep the verified
        # full primary and add only physically distinct auxiliary registers.
        bounds=np.asarray(prior['bbox'])
        main=prior
        others=[]
        other_heights=[]
        for ch,height in zip(chans,heights):
            box=np.asarray(ch['bbox'])
            intersection=np.maximum(0,np.minimum(bounds[2:],box[2:])-np.maximum(bounds[:2],box[:2])).prod()
            smaller=min(np.prod(bounds[2:]-bounds[:2]),np.prod(box[2:]-box[:2]))
            if smaller>0 and intersection>.5*smaller:
                if ch['text']==prior['text'] and not prior.get('unit'):
                    main=dict(prior,unit=ch['unit'],quantity=ch['quantity'],unit_evidence=ch['unit_evidence'],
                              unit_bbox=ch['unit_bbox'])
            else:
                others.append(ch)
                other_heights.append(height)
        if not others:
            return main
        main=dict(main,quantity=UNIT_QUANTITY.get(main.get('unit')))
        chans=[main,*others]
        heights=[(bounds[3]-bounds[1])*h,*other_heights]
    index=0 if graphic and target is None else pick_channel(chans,heights,target)
    if index is None:
        if len(chans)>1:
            return dict(kind='digital',status='multi_display',text=None,value=None,unit=None,channels=chans,
                        read_path='printed_measurement_rows',alarm=None,acceptance_passed=False)
        return prior
    new=chans[index]
    # A reliable proportional-font primary remains the default; a requested secondary must have its own unit.
    if not graphic and not target and prior.get('value') is not None and prior.get('text')!=new['text']:
        return prior
    return dict(new,channels=chans,selected_channel=index) if len(chans)>1 else new


def unit_patches(image,row):
    """Group neighboring small printed components before reading the unit, keeping its prefix."""
    h,w=image.shape[:2];left,top,right,base=row.box; size=row.height
    x=max(0,int(right-.14*size)); end=min(w,round(right+1.50*size))
    y=max(0,int(top-.26*size)); bottom=min(h,round(base+.34*size))
    if end-x<4 or bottom-y<6:
        return []
    area=cv2.cvtColor(image[y:bottom,x:end],cv2.COLOR_BGR2GRAY)
    if row.polarity=='light':
        area=255-area
    diameter=max(5,round(.25*size))|1
    background=cv2.morphologyEx(area,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(diameter,diameter)))
    signal=cv2.subtract(background,area)
    contrast=np.percentile(signal,96)
    if contrast<12:
        return []
    mask=(signal>max(8,contrast*.46)).astype(np.uint8)
    _,_,stats,_=cv2.connectedComponentsWithStats(mask)
    components=[]
    for xx,yy,ww,hh,n in stats[1:]:
        if (2<=ww<=1.05*size and .035*size<=hh<=.48*size and n>=4
                and n>.10*ww*hh and yy>0 and yy+hh<area.shape[0] and xx>0 and xx+ww<area.shape[1]):
            components.append((xx,yy,xx+ww,yy+hh))
    groups=[]
    for box in sorted(components):
        l,t,r,b=box
        matching=[g for g in groups if l-g[2]<.70*max(b-t,g[3]-g[1]) and
                  min(g[3],b)-max(g[1],t)>-.10*max(b-t,g[3]-g[1])]
        if matching:
            g=matching[-1];g[:]=[min(g[0],l),min(g[1],t),max(g[2],r),max(g[3],b)]
        else:
            groups.append(list(box))
    return [np.asarray(g)+[x,y,x,y] for g in groups if .08*size<g[3]-g[1]<.48*size
            and .28<(g[2]-g[0])/(g[3]-g[1])<4.5]


def crop_units(ocr,image,row):
    results=[]
    for box in unit_patches(image,row):
        x,y,r,b=box
        gray=cv2.cvtColor(image[y:b,x:r],cv2.COLOR_BGR2GRAY)
        if row.polarity=='light':
            gray=255-gray
        lo,hi=np.percentile(gray,[10,85])
        if hi-lo<16:
            continue
        glyph=np.uint8(np.clip((gray.astype(float)-lo)*255/(hi-lo),0,255))
        glyph=cv2.resize(glyph,(max(2,round(40*glyph.shape[1]/glyph.shape[0])),40),interpolation=cv2.INTER_CUBIC)
        glyph=cv2.copyMakeBorder(glyph,6,6,7,7,cv2.BORDER_CONSTANT,value=255)
        word=ocr.recognize(glyph,detail=1,reformat=False)
        if len(word)==1:
            _,s,c=word[0];u=screen_unit(s)
            if u and c>=.78:
                results.append((u,float(c),box))
    return results


def unit_crops_for_register(ocr, image, row, original_rows):
    labels = crop_units(ocr, image, row)
    if labels or not row.bar_verified:
        return labels
    # Measuring the active electrodes tightens the digit box. A compact mA/mV
    # legend can still belong to the slightly wider detector box for the same word.
    for original in original_rows:
        if (original.text == row.text and original.polarity == row.polarity
                and np.max(np.abs(original.box-row.box)) < .12*row.height):
            return crop_units(ocr, image, original)
    return []


def digit_string(text):
    return ''.join(c for c in (text or '') if c.isdigit())


def choose_rows(hits,previous):
    groups=[]
    for hit in sorted(hits,key=lambda v:-v.height):
        if hit.detector:
            if hit.support<.57:
                continue
        elif hit.support<.835:
            continue
        l,t,r,b=hit.box
        group=next((g for g in groups if abs(np.mean(g[0].box[[1,3]])-(t+b)/2)<.35*hit.height
                    and min(r,g[0].box[2])-max(l,g[0].box[0])>0),None)
        if group is None:groups.append([hit])
        else:group.append(hit)
    chosen=[]
    for group in groups:
        widest=max(v.box[2]-v.box[0] for v in group)
        scores={}
        for v in group:
            span=(v.box[2]-v.box[0])/widest
            if span<.82:
                continue
            if len(digit_string(v.text))<2:
                continue
            # A witnessed point or minus on the same row is more informative than its absence.
            score=(v.support if not v.detector else .82+.11*v.support)+.009*min(v.votes,7)+.09*span
            score+=.07*('.' in v.text)+.035*(v.text.startswith('-'))+.014*(v.text==previous)
            if v.shape_confirmed or any(a.detector!=v.detector and a.text==v.text for a in group):
                score+=.10
            if v.text not in scores or score>scores[v.text][0]:
                scores[v.text]=(score,v)
        options=sorted(scores.values(),reverse=True,key=lambda a:a[0])
        if options:
            chosen.append(options[0][1])
    return sorted(chosen,key=lambda v:-v.height)


def candidate(row,unit_info,shape):
    h,w=shape[:2];scale=[w,h,w,h]
    u,unit_box=unit_info if unit_info else (None,None)
    result=dict(kind='digital',status='candidate',text=row.text,value=float(row.text),unit=u,
                quantity=UNIT_QUANTITY.get(u),bbox=np.clip(row.box/scale,0,1).tolist(),
                digit_string=digit_string(row.text),read_path='measurement_row',alarm=None,acceptance_passed=False)
    if u:
        result.update(unit_evidence='same_row_print',unit_bbox=np.clip(unit_box/scale,0,1).tolist())
    if row.bar_verified:
        result['digit_evidence']='active_lcd_segments'
    return result


def window_units(reader,image,prior,target):
    """Look for units beside already-decoded windows without rescoring their numeric strings."""
    channels=prior.get('channels') or [prior]
    h,w=image.shape[:2];size=[w,h,w,h]
    rows=[];indices=[];optical=[]
    for i,ch in enumerate(channels):
        bounds=ch.get('bbox')
        if ch.get('value') is None or bounds is None or len(bounds)!=4:
            continue
        box=np.asarray(bounds)*size
        dh=box[3]-box[1]
        if dh<7 or box[2]<=box[0]:continue
        row=Register(ch.get('text') or str(ch['value']),box,dh,1.,1,'light')
        rows.append(row);indices.append(i)
        if not ch.get('unit'):
            hits,_=printed_labels(image,row);optical.extend(hits)
    if not rows or (not target and not optical and len(channels)==1):
        return prior
    words=box_ocr(reader.matrix_ocr,image)
    matched=assign_units(rows,unit_labels(words))
    updated=[dict(ch) for ch in channels]
    for i,row,entry in zip(indices,rows,matched):
        if historical_row(row.box,words) or clock_row(image,row):
            updated[i]=non_live_row(updated[i])
            continue
        if entry is None or updated[i].get('unit'):continue
        u,box=entry
        if not target and len(channels)==1 and not any(ref==u and
                np.max(abs(q-box))<.35*row.height for ref,_,q in optical):
            continue
        u,box=check_prefix(image,row,u,box)
        if prior.get('read_path')=='led_panel':
            u=panel_prefix_case(image,box,u)
        if u in UNIT_QUANTITY:
            updated[i].update(unit=u,quantity=UNIT_QUANTITY[u],unit_bbox=np.clip(box/size,0,1).tolist(),
                              unit_evidence='same_row_print')
    if not prior.get('channels'):
        return updated[0]
    selected=prior.get('selected_channel')
    if selected is not None and updated[selected].get('value') is None and prior.get('value') is not None:
        return dict(non_live_row(prior),channels=updated)
    return dict(prior,channels=updated)


def pick_channel(channels,heights,target=None):
    indices=[i for i,ch in enumerate(channels) if quantity_matches(ch.get('quantity'),target)]
    if not indices:
        return None
    if target is None:
        typed=[i for i in indices if channels[i].get('quantity')]
        if typed and max(heights[i] for i in typed)>=.80*max(heights):
            indices=typed
    indices.sort(key=lambda i:heights[i],reverse=True)
    if len(indices)>1 and heights[indices[0]]<1.22*heights[indices[1]]:
        return None
    return indices[0]


def prior_numeric_row(prior, digit_tokens, rows, shape):
    """Use the original signed/decimal string only when a tight row contains exactly its digits."""
    text=prior.get('text') or ''
    if (prior.get('value') is None or prior.get('unit') or prior.get('bbox') is None or
            not re.fullmatch(r'[+-]?(?:\d+\.\d+|\.\d+)',text)):
        return None
    digits=digit_string(text)
    if len(digits)<2:return None
    h,w=shape[:2]
    bounds=np.asarray(prior['bbox'])*[w,h,w,h]
    items=[(s,np.asarray(q)) for s,c,q in digit_tokens if s.isdigit() and c>=.52 and
           np.all((np.asarray(q[:2])+q[2:])/2>=bounds[:2]) and
           np.all((np.asarray(q[:2])+q[2:])/2<=bounds[2:])]
    matched=[]
    for band in _band_proposals([box for _,box in items]):
        height=band[3]-band[1]
        selected=sorted(((s,q) for s,q in items if .72*height<q[3]-q[1]<1.28*height
                        and abs(q[3]-band[3])<.20*height),key=lambda v:v[1][0])
        if ''.join(s for s,_ in selected)!=digits:continue
        corners=np.stack([q for _,q in selected])
        box=np.r_[corners[:,:2].min(0),corners[:,2:].max(0)]
        if box[3]-box[1]<.14*h:continue
        matched.append(Register(text,box,float(np.median(corners[:,3]-corners[:,1])),1.,2,'dark',True))
    if matched:return max(matched,key=lambda r:r.height)
    backed=[r for r in rows if r.text==text and r.support>=.82]
    return max(backed,key=lambda r:r.height,default=None)


def select_measurement(reader,image,prior,target=None,geometry=None,require_unit=False):
    if prior.get('display_state'):
        return prior
    if prior.get('channels') or prior.get('read_path') in ('led_row_color_ctc','industrial_led','led_panel_visible_window'):
        return window_units(reader,image,prior,target)
    if prior.get('read_path') in ('matrix_screen_ocr','tft_glyph_row'):
        return read_text_channels(reader.matrix_ocr,image,prior,target)
    d=tokens(reader.digits,image)
    boxes=[b for n,c,b in d if n.isdigit() and c>=.43]
    if not boxes and geometry is not None:
        shapes=geometry
    else:
        shapes=find_registers(image,boxes)
    if not shapes and len(boxes)<2:
        return read_text_channels(reader.matrix_ocr,image,prior,target) if target or prior.get('displays_found')==1 else prior
    s=tokens(reader.symbols,image)
    original_rows=choose_rows(shapes+detector_registers(image,d,s,shapes),prior.get('text'))
    rows=verified_rows(image,boxes,original_rows)
    known=prior_numeric_row(prior,d,rows,image.shape)
    if not rows and known is not None:rows=[known]
    if not rows:
        return read_text_channels(reader.matrix_ocr,image,prior,target) if target or prior.get('displays_found')==1 else prior
    ocr=reader.matrix_ocr
    scene=box_ocr(ocr,image)
    state=screen_state(scene,image.shape,prior)
    if state:
        return state_result(state)
    tallest=max(row.height for row in rows)
    live_rows=[]
    statistic_rows=[]
    for row in rows:
        if clock_row(image,row):
            continue
        if historical_row(row.box,scene) or (row.height < .75*tallest and boxed_statistic(ocr,image,row)):
            statistic_rows.append(row)
        else:
            live_rows.append(row)
    rows=live_rows
    if not rows:
        return prior if prior.get('value') is None else dict(
            kind='digital',status='unreadable',value=None,text=None,unit=None,reason='no_live_measurement_row',
            alarm=None,acceptance_passed=False)
    labels=unit_labels(scene)
    risks=[]
    for row in rows:
        optical,possible_prefix=printed_labels(image,row,statistic_rows)
        labels.extend(optical);risks.append(possible_prefix)
    # A statistical register still owns its nearby unit, even when its value is excluded.
    physical_rows=rows+statistic_rows
    units=assign_units(physical_rows,labels)[:len(rows)]
    for row,u in zip(rows,units):
        if u is None:
            labels.extend(unit_crops_for_register(ocr,image,row,original_rows))
    units=assign_units(physical_rows,labels)[:len(rows)]
    # Resolve a separated prefix even when the text OCR reported an isolated A/V.
    for i,entry in enumerate(units):
        if entry:
            u,box=entry
            u,box=check_prefix(image,rows[i],u,box)
            if u in ('A','V') and any(max(abs(q-box))<.22*rows[i].height for q in risks[i]):
                u=None
            units[i]=(u,box) if u in UNIT_QUANTITY else None
    from .voltage_legend import recover_rows
    detected_units=None
    learned=set()
    if (known is not None and not any(units) and quantity_matches('voltage',target) and
            not historical_row(known.box,scene) and not clock_row(image,known)):
        # A large right-hand V can become a spurious last digit. Recheck just
        # this band against the physically tighter box of the confirmed string.
        others=[r for r in rows if (abs((r.box[1]+r.box[3]-known.box[1]-known.box[3])/2)>.36*known.height
                 or min(known.box[2],r.box[2])<=max(known.box[0],r.box[0]))]
        candidate_rows=[known,*others]
        optical,risks=printed_labels(image,known,statistic_rows)
        visible=assign_units(candidate_rows+statistic_rows,optical+unit_labels(scene))[0]
        if visible and visible[0] in ('V','mV'):
            u,bounds=check_prefix(image,known,*visible)
            if u=='V' and any(np.max(abs(bounds-q))<.22*known.height for q in risks):u=None
            if u in ('V','mV'):
                rows=candidate_rows;units=[(u,bounds)]+[None]*len(others)
        if not any(units) and hasattr(reader,'voltage_legend'):
            maybe=[None]*len(candidate_rows)
            detected_units=reader.voltage_legend.read(image)
            matched=recover_rows(reader,image,candidate_rows,statistic_rows,maybe,target,detected_units)
            if 0 in matched:
                rows=candidate_rows;units=maybe;learned=matched
    if not prior.get('unit') and not learned:
        learned=recover_rows(reader,image,rows,statistic_rows,units,target,detected_units)
    channels=[restore_marks(image,row,candidate(row,u,image.shape)) for row,u in zip(rows,units)]
    rows=[replace(row,text=ch['text']) if row.text!=ch['text'] else row for row,ch in zip(rows,channels)]
    for i in learned:
        from .voltage_legend import check_middle_segments
        channel=channels[i]
        channel['unit_evidence']='localized_voltage_legend_repeated_views'
        checked=check_middle_segments(image,rows[i],channel['text'])
        if checked!=channel['text']:
            channel.update(text=checked,value=float(checked),digit_string=digit_string(checked),
                           digit_evidence='measured_middle_segments')
    bands=_band_proposals(boxes)
    largest=max((b[3]-b[1] for b in bands),default=0.)
    heights=[r.height for r in rows]
    selected=pick_channel(channels,heights,target)
    if selected is None:
        if target and not any(quantity_matches(ch['quantity'],target) for ch in channels):
            recovered=read_text_channels(ocr,image,prior,target,scene)
            if recovered is not prior:
                return recovered
        if len(rows)>1 and (target or sum(u is not None for u in units)>=2):
            return dict(kind='digital',status='multi_display',value=None,text=None,unit=None,channels=channels,
                        reason='requested_quantity_not_unique' if target else 'multiple_measurement_rows',
                        read_path='measurement_rows',acceptance_passed=False,alarm=None)
        return prior
    row=rows[selected];new=channels[selected]
    if require_unit and not new['unit']:
        return prior
    if not target and row.height<.79*largest:
        return prior
    old=prior.get('text');digits=digit_string(row.text)
    if (old and new.get('unit') and not prior.get('unit') and digit_string(old)==digits
            and (('.' in old and '.' not in row.text) or (old.startswith('-') and not row.text.startswith('-')))
            and prior.get('bbox') is not None and prior.get('value') is not None):
        h,w=image.shape[:2]
        bounds=np.asarray(prior['bbox'])*[w,h,w,h]
        # Preserve an independently located point or sign only on the same physical row.
        same_band=[r for r in rows if abs((bounds[1]+bounds[3]-r.box[1]-r.box[3])/2)<.38*r.height]
        overlap=np.maximum(0,np.minimum(row.box[2:],bounds[2:])-np.maximum(row.box[:2],bounds[:2]))
        if len(same_band)==1 and same_band[0] is row and overlap.prod()>.82*np.prod(row.box[2:]-row.box[:2]):
            new=dict(new,text=old,value=prior['value'],decimal_method=prior.get('decimal_method','previous_register'))
            channels[selected]=new
    if set(digits)<=set('18') and '8' in digits and row.text!=old:
        # Startup lights all segments and several annunciators at once. Require a single
        # visible unit and ordinary measured punctuation before promoting an 8-filled display.
        if not new['unit'] or len({u for u,_,_ in labels})!=1 or '.' not in row.text:
            return prior
    if not target and old and new['text']!=old:
        # A row detector can outline only the middle of a previously verified LCD.
        # Compare positions before allowing its shorter, unitless text to replace the window.
        if (prior.get('read_path')=='lcd_verified_row' and prior.get('bbox') is not None
                and old.isdecimal() and not new.get('unit') and len(digits)<len(old)):
            left,top,right,bottom=prior['bbox']
            x,y,r,b=new['bbox']
            if left<=x<r<=right and top<=(y+b)/2<=bottom and r-x<.82*(right-left):
                return prior
        # A whole-screen transcription can contain a correctly read main row plus digits
        # from an auxiliary register even if that auxiliary register could not be decoded.
        multiple_lines=len(rows)>1 or any(.35*row.height<band[3]-band[1] and
            abs((band[1]+band[3]-row.box[1]-row.box[3])/2)>.68*row.height for band in bands)
        if prior.get('unit') and prior.get('read_path') not in ('direct','display_search'):
            return prior
        if '.' in old and '.' not in new['text'] and not multiple_lines:
            return prior
        if old.startswith('-') and not row.text.startswith('-') and digit_string(old)==digits:
            return prior
        if not multiple_lines and len(digits)<len(digit_string(old)) and digit_string(old).startswith(digits):
            return prior
    if old==row.text and prior.get('unit') and not new['unit']:
        new=dict(prior)
    if len(channels)>1:
        new=dict(new,channels=channels,selected_channel=selected)
    state=screen_state(scene,image.shape,new)
    if state:
        return state_result(state)
    return new
