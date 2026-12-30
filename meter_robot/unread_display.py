"""Recover a single register after an automatic full-frame read has abstained."""
import re

import cv2
import numpy as np

from .lcd_screen_locator import area, intersection, iou, rectangle
from .measurement_units import inspection_result


def eligible(prior):
    return (prior.get('value') is None and prior.get('kind') in ('digital','pointer','unknown')
            and prior.get('status') == 'unreadable' and not prior.get('channels')
            and not prior.get('display_state') and not prior.get('scale_selection_uncertain')
            and not prior.get('active_range') and not prior.get('active_terminal')
            and prior.get('reason') not in ('multiple_dials','multiple_displays','displayed_setting_or_stored_value',
                                            'no_live_measurement_row','multiple_matching_measurements',
                                            'requested_quantity_not_visible','undivided_scale_interval'))


def red_windows(image, primary):
    """Bound the coloured glass or the emission itself, including reflections with a white centre."""
    h,w=image.shape[:2]
    l,t,r,b=np.rint(primary).astype(int)
    width,height=r-l,b-t
    if min(width,height)<7:return []
    x0,y0=np.maximum(0,[l-width//5,t-height//3])
    x1,y1=np.minimum([w,h],[r+width//5,b+height//3])
    blue,green,red=cv2.split(image[y0:y1,x0:x1].astype(np.int16))
    excess=red-np.maximum(blue,green)
    kernel=max(3,min(21,round(.14*height)))|1
    masks=[(np.minimum(red-blue,1.45*(red-green))>level)&(red>.68*green+12) for level in (8,22,38)]
    masks.extend((excess>level*red)&(red>38) for level in (.58,.73,.82))
    boxes=[]
    for mask in masks:
        solid=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((kernel,kernel),np.uint8))
        for contour in cv2.findContours(solid,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,dw,dh=cv2.boundingRect(contour)
            if not (.51*width<dw<1.5*width and .30*height<dh<1.65*height and 1.02<dw/dh<6):
                continue
            if mask[y:y+dh,x:x+dw].mean()<.12:continue
            box=np.array([x0+x,y0+y,x0+x+dw,y0+y+dh])
            if intersection(box,primary)<.65*min(area(box),area(primary)):continue
            if not any(np.max(abs(box-old))<.08*dh+1 for old in boxes):boxes.append(box)
    return boxes


def thick_stroke_image(tile):
    green=tile[:,:,1]
    k=max(3,round(.054*green.shape[0]))|1
    return cv2.morphologyEx(green,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))


def led_recovery(reader,image):
    import torch
    from .led_rows import MARGINS, decode_runs, locator_input, locate, row_crop, row_input, tensor_images
    from .row_ctc import prep
    size=np.tile(image.shape[1::-1],2)
    sample=image[::max(1,image.shape[0]//160),::max(1,image.shape[1]//200)].astype(np.int16)
    blue,green,red=cv2.split(sample)
    if np.mean((red-np.maximum(blue,green)>10)&(red>25))<.002:return None
    with torch.inference_mode():
        lit=reader.lit_rows
        mask=lit.locator(tensor_images([locator_input(image)],lit.device)).sigmoid()[0,0].cpu().numpy()
        proposal=locate(mask,image.shape)
        if proposal is None or proposal[1]<.77:return None
        primary=proposal[0]
        windows=red_windows(image,primary)
        if not windows:return None
        crops=[row_crop(image,q,m) for q in [primary,*windows] for m in MARGINS]
        color=decode_runs(lit.recognizer(tensor_images([row_input(c) for c in crops],lit.device)))
        def mono(patches):
            return decode_runs(reader.led(torch.from_numpy(np.stack([prep(c) for c in patches]))[:,None].to(lit.device)))
        gray=mono(crops)
        count=len(MARGINS);matches={}
        for i,box in enumerate(windows,1):
            cut=slice(i*count,(i+1)*count);colors=color[cut];grays=gray[cut]
            for word in {s for s,c in colors if c>.76 and re.fullmatch(r'-?\d+(?:\.\d+)?',s)
                         and 3<=sum(c.isdigit() for c in s)<=8}:
                if sum(s==word and c>.68 for s,c in colors)<2 or sum(s==word and c>.69 for s,c in grays)<2:continue
                if max(c for s,c in colors if s==word)<.78 or max(c for s,c in grays if s==word)<.81:continue
                more=[s for s,c in color[:count] if c>.86 and len(s.replace('.',''))>len(word.replace('.',''))
                      and word.replace('.','') in s.replace('.','')]
                if more:continue
                if '.' not in word:
                    dotted=[s for s,c in gray[:count]+grays+colors if c>.52 and '.' in s and s.replace('.','')==word]
                    if dotted:
                        if (sum(s==word and c>.91 for s,c in color[:count])<2 or
                                sum(s==word and c>.81 for s,c in mono(list(map(thick_stroke_image,crops[cut]))))<2):
                            continue
                elif sum(s==word and c>.74 for s,c in color[:count])<2:continue
                matches[word]=box
    if len(matches)!=1:return None
    word,box=next(iter(matches.items()))
    return dict(kind='digital',status='candidate',text=word,value=float(word),unit=None,
                digit_string=word.lstrip('-').replace('.',''),bbox=(box/size).tolist(),displays_found=1,
                read_path='led_verified_colour_window',decimal_method='independent_color_and_monochrome_rows',
                alarm=None,acceptance_passed=False)


def lcd_recovery(reader,image,screen):
    from .passive_glass import glass_candidates,warp_glass
    from .lcd_register_evidence import (Pane, focused_register, physical_rows, read_legend,
                                        review_state, select_word)
    from .lcd_display_state import lamp_test
    if screen is None or screen.row is None or screen.confidence<.43:return None
    size=np.tile(image.shape[1::-1],2)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    quads=[]
    for q in glass_candidates(gray):
        box=np.r_[q.min(0),q.max(0)]/size
        agreement=iou(box,screen.glass)
        if agreement>.44 and intersection(box,screen.row)>.85*area(screen.row):quads.append((agreement,q))
    if screen.quad is not None:quads.append((1.,screen.quad))
    answers=[]
    for _,q in sorted(quads,key=lambda z:-z[0])[:3]:
        for height in (100,126):
            tile=warp_glass(image,q,height)
            h,w=tile.shape[:2]
            pane=Pane(tile,np.zeros(4),np.ones(4),np.array([w,h,w,h]))
            chosen=select_word(physical_rows(reader,pane),pane) or focused_register(reader,pane)
            if chosen is None:continue
            word,body,point,sign=chosen
            if len(word.lstrip('-').replace('.',''))<3 or lamp_test(tile,body):continue
            transform=cv2.getPerspectiveTransform(rectangle([0,0,w-1,h-1]),q.astype('float32'))
            def restore(points):
                return cv2.perspectiveTransform(np.asarray(points,dtype='float32')[None],transform)[0]/size[:2]
            points=restore(rectangle(body))
            box=np.r_[points.min(0),points.max(0)]
            if intersection(box,screen.row)<.52*min(area(screen.row),area(box)):continue
            dot=restore([point])[0]
            answers.append((word,box,dot,height,pane,body,sign,transform))
            if len({a[0] for a in answers})>1:return None
    if len({a[3] for a in answers})<2:return None
    word,box,dot,_,pane,body,sign,transform=answers[0]
    if any(iou(box,a[1])<.56 or np.linalg.norm((dot-a[2])*size[:2])>.15*(box[3]-box[1])*size[1] for a in answers):
        return None
    if review_state(reader,image):return None
    result=dict(kind='digital',status='candidate',text=word,value=float(word),unit=None,
                digit_string=word.lstrip('-').replace('.',''),bbox=np.clip(box,0,1).tolist(),
                decimal_point=np.clip(dot,0,1).tolist(),displays_found=1,read_path='perspective_lcd_electrodes',
                decimal_method='visible_rectified_contact',alarm=None,acceptance_passed=False,**screen.fields())
    legend=read_legend(reader,pane,body,sign)
    if legend:
        unit,local,_,_=legend
        xy=cv2.perspectiveTransform(rectangle(local)[None],transform)[0]/size[:2]
        result.update(unit=unit,unit_bbox=np.clip(np.r_[xy.min(0),xy.max(0)],0,1).tolist(),unit_evidence='rectified_unit_glyph')
    return result


def review(reader,image,screen,prior,target=None):
    if not eligible(prior):return prior
    updated=led_recovery(reader,image)
    if updated is None and reader.display_ink is not None:
        updated=lcd_recovery(reader,image,screen)
    if updated is None:return prior
    if prior.get('classification') is not None:
        updated.update(classification=dict(family='digital',source=updated['read_path'],
                        initial_family=prior['classification'].get('family')),instrument_type='digital_meter')
    checked=inspection_result(updated,target)
    return checked if checked.get('value') is not None else prior
