"""Check for one obscured digit beyond a detected register, inside the same LCD glass."""
import cv2
import re
import numpy as np
from collections import Counter
from meter_robot import lcd_transfer as lcd
from meter_robot.measurement_units import inspection_result

# Standard seven-segment layout clockwise from the top, then centre.
SEGMENTS=('abcdef','bc','abdeg','abcdg','bcfg','acdfg','acdefg','abc','abcdefg','abcdfg')


def stroke_match(tail,digit):
    h,w=tail.shape
    scores={}
    for name,(cx,cy) in zip('abcdefg',((.44,.13),(.69,.31),(.68,.74),(.39,.92),
                                        (.11,.73),(.14,.31),(.41,.53))):
        x1,x2=round((cx-.09)*w),round((cx+.09)*w)
        y1,y2=round((cy-.04)*h),round((cy+.04)*h)
        scores[name]=np.percentile(tail[y1:y2,x1:x2],60)
    candidates=[]
    for d,lit in enumerate(SEGMENTS):
        # The narrow horizontal crossings can have a weaker response than the stems.
        if all(s>(.14 if k in 'adg' else .28) if k in lit else s<.27 for k,s in scores.items()):
            candidates.append(d)
    return candidates==[int(digit)] and sum(v>.3 for v in scores.values())>=3


def eligible(p):
    return (p.get('read_path')=='lcd_verified_row' and p.get('status')=='candidate'
            and p.get('kind')=='digital' and p.get('value') is not None and p.get('displays_found')==1
            and p.get('primary_row_bbox') is not None and p.get('screen_bbox') is not None
            and not any(p.get(k)for k in ('channels','measurements','state','display_state','alarm',
                                         'requested_quantity','rotation_deg','acceptance_passed'))
            and re.fullmatch(r'-?\d+\.\d+',p.get('text')or ''))


def review(reader,image,prior):
    if not eligible(prior) or reader._over_budget() or reader.target_quantity:return prior
    path=reader.root/'models/lcd_transfer.pt'
    if not path.is_file() or image.ndim!=3:return prior
    word=prior['text']
    count=len(word.replace('.','').lstrip('-'))
    size=np.tile(image.shape[1::-1],2)
    x,y,u,v=np.rint(np.asarray(prior['primary_row_bbox'])*size).astype(int)
    left,top,right,bottom=np.rint(np.asarray(prior['screen_bbox'])*size).astype(int)
    h=v-y;w=u-x
    pitch=round(w/count)
    if not (3<=count<=6 and h>=32 and pitch>=16 and .32*h<pitch<.89*h
            and 0<=left<=x<u and u+pitch<=right<=size[0] and 0<=top<=y<v<=bottom<=size[1]):return prior
    gray=cv2.cvtColor(image[top:bottom,left:right],cv2.COLOR_BGR2GRAY)
    crops=[];tails=[]
    for fraction in (.11,.17,.25,.37):
        k=round(h*fraction)
        d=cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,np.ones((k,k),np.uint8))
        cut=d[y-top:v-top,x-left:u+pitch-left].astype('f')
        q=np.percentile(cut[:,:w],95)
        if q<25:return prior
        tails.append(cut[:,w:]/q)
        for gain in (.35,.50):
            crops.append(np.uint8(255-255*np.clip(cut/(q*gain),0,1)))
    if reader._over_budget():return prior
    if not hasattr(reader,'_transfer_ocr'):
        reader._transfer_ocr=lcd.load(path,reader.device)
    words=Counter(s for s,c in lcd.infer(reader._transfer_ocr,crops,reader.device) if c>=.80)
    if reader._over_budget() or len(words)!=1:return prior
    text,n=words.most_common(1)[0]
    if n<5 or text[:-1]!=word or not text[-1:].isdigit():return prior
    votes=sum(stroke_match(t,text[-1])for t in tails)
    if votes<3:return prior
    row=(np.array([x,y,u+pitch,v])/size).tolist()
    return inspection_result(dict(prior,text=text,value=float(text),digit_string=text.replace('.','').lstrip('-'),
             normalized_text=text,read_path='lcd_verified_tail',primary_row_bbox=row,
             tail_votes=votes,register_votes=n,estimate_only=True,confidence_calibrated=False))
