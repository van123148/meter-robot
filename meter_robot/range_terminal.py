"""Associate an actual connected test lead with a row of printed current or voltage ranges."""
import re
import cv2
import numpy as np

SCALE={'A':1.,'mA':.001,'µA':1.e-6,'V':1.,'mV':.001,'kV':1000.}

def selected_range(image,ocr,quantity_unit):
    if quantity_unit not in SCALE:return None
    xsize=800/image.shape[1]
    view=cv2.resize(image,None,fx=xsize,fy=xsize,interpolation=cv2.INTER_CUBIC)
    h,w=view.shape[:2];gray=cv2.cvtColor(view,cv2.COLOR_BGR2GRAY)
    tok=ocr.readtext(gray,detail=1,paragraph=False,min_size=7,text_threshold=.42,low_text=.23,width_ths=.14)
    labels=[]
    for poly,word,conf in tok:
        t=word.replace(' ','').replace('μ','µ').replace('uA','µA').replace('O','0').replace('o','0')
        # A borderline S/5 or l/1 is interpretable only inside a printed range row beside other terminals.
        t=re.sub(r'^S(?=\d|[mµk]?[AV]$)','5',t)
        match=re.fullmatch(r'(\d+(?:[.,]\d+)?)([mµk]?[AV])',t,re.I)
        if not match or conf<.36:continue
        unit=next((u for u in SCALE if u.casefold()==match[2].casefold()),None)
        if not unit or unit[-1]!=quantity_unit[-1]:continue
        point=np.mean(poly,axis=0)
        labels.append((point,float(match[1].replace(',','.'))*SCALE[unit]/SCALE[quantity_unit],t))
    groups=[]
    for pt,_,_ in labels:
        row=sorted((a for a in labels if abs(a[0][1]-pt[1])<.035*h),key=lambda a:a[0][0])
        if len({a[1] for a in row})<2:continue
        pitch=np.median(np.diff([z[0][0] for z in row]))
        if not .07*w<pitch<.35*w:continue
        groups.append((len(row),pitch,row))
    if not groups:return None
    _,pitch,row=max(groups,key=lambda g:g[0]);b,g,r=cv2.split(view.astype('i2'))
    red=(r>g*1.34+14)&(r>b*1.22+10)
    scores=[]
    for (cx,cy),scale,word in row:
        a,b=int(max(0,cx-.32*pitch)),int(min(w,cx+.32*pitch))
        top,bot=int(max(0,cy-1.90*pitch)),int(min(h,cy-.57*pitch))
        if bot-top<.52*pitch:continue
        band=red[top:bot,a:b]
        # A wire or insulated plug persists over many heights. The paint on an empty rim does not.
        width=np.sum(band,axis=1)/pitch
        persistence=float(np.mean(width>.07));score=persistence*min(1.,np.mean(width)/.14)
        scores.append((score,scale,word,[float(cx/w),float(cy/h)]))
    scores.sort(reverse=True)
    if len(scores)<2 or scores[0][0]<.48 or scores[1][0]>.70*scores[0][0]:return None
    return dict(span=scores[0][1],legend=scores[0][2],xy=scores[0][3],other_ranges=[v[1] for v in scores[1:]])
