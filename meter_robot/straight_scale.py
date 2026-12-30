"""Direct reading of panel needles crossing a *straight* printed tick train.

A flat layout has no usable angular origin. Check the baselines, the complete
tick pattern and the foreground line crossing it, in sensor coordinates. This
reader cannot extrapolate past the ends, or supply a missing range or unit.
"""
import re
import cv2
import numpy as np
from . import face_units as fu, panel_lettering as pl
from .measurement_units import inspection_result, UNIT_QUANTITY

HEADINGS={
    "AMPERES":"A","AMPERE":"A","AMP":"A","AMPS":"A","VOLTS":"V","VOLT":"V",
    "MILLIAMPERES":"mA","MILLIVOLTS":"mV","MICROAMPERES":"µA",
}


def _components(mask):
    return cv2.connectedComponentsWithStats(np.uint8(mask))[2][1:].astype(float)


def _labels(a,mask,folder,expired):
    w=mask.shape[1]
    groups=[]
    for scale in (.022,.014,.034):
        if expired():return []
        kernel=np.ones((max(1,round(w*.0037)),max(1,round(w*scale))),'u1')
        cc=_components(cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel))
        for x,y,u,h,n in cc:
            if (min(x,y,w-x-u,len(a)-y-h)<1 or
                not max(5,.024*w)<=h<.215*w or not .24<u/h<9.8 or u>.63*w
                or n<.14*u*h or not .12*w<x+.5*u<.88*w):continue
            g=np.array([x,y,x+u,y+h])
            if any(np.max(abs(g-v))<max(1.6,h*.08) for v in groups):continue
            groups.append(g)
    groups=sorted(groups,key=lambda g:-np.prod(g[2:]-g[:2]))[:48]
    tags=[pl.pose(g)for g in groups]
    left=pl.inspect_many(a,tags,folder,expired)
    right=pl.inspect_many(a,tags,folder,expired,True)
    sign=fu.words(a,tags,folder,expired)
    found=[]
    for box,u,v,g in zip(groups,left,right,sign):
        if not u or not v or not g or v['word'].upper()!=u['word'].upper():continue
        t=v['word'].upper()
        if min(u["hits"],v["hits"])<5 or min(u['score'],v['score'])<.55:continue
        if t in HEADINGS and (g.get("unit")!=HEADINGS[t] or g['score']<.61 or
             max(u['score'],v['score'])<.74 or g['hits']<6):continue
        if t not in HEADINGS and (not re.fullmatch(r"\d{1,4}",t) or
             g.get("word")!='#' or g['score']<.61 or g['hits']<5):continue
        found.append(dict(text=t,unit=HEADINGS.get(t),box=box,x=(box[0]+box[2])*.5,
                          y=(box[1]+box[3])*.5,h=box[3]-box[1],
                          strength=round(min(u['score'],v['score'],g['score']),4)))
    return found


def _squares(mask):
    """A row of major blocks and shorter strokes of the same height."""
    w=mask.shape[1]
    blob=np.array([r for r in _components(mask) if max(.012*w,4)<r[3]<.12*w
          and .07<r[2]/r[3]<1.35 and .58<r[4]/(r[2]*r[3])<=1.])
    if len(blob)<8:return
    for x,y,u,h,n in blob:
        if u<h*.78:continue
        z=blob[(abs(blob[:,3]/h-1)<.28)&(abs(blob[:,1]-y)<=.47*h)]
        if len(z)<8:continue
        center_y=np.median(z[:,1]+z[:,3]*.5)
        sl=np.uint8(mask[int(round(center_y-.36*h)):int(round(center_y+.36*h))+1].mean(0)>.50)
        pairs=np.flatnonzero(np.diff(np.r_[0,sl,0])).reshape(-1,2)
        widths=np.diff(pairs,axis=1).ravel()
        major=np.flatnonzero((widths>=.73*h)&(widths<=1.39*h))
        if len(major)<3:continue
        for i in range(len(major)-2):
            indices=major[i:]
            sp=indices[1]-indices[0]
            if sp<3 or sp>12:continue
            while len(indices)>=3 and (np.diff(indices)!=sp).any():indices=indices[:-1]
            if len(indices)<3:continue
            a,b=indices[0],indices[-1]
            marked=pairs[a:b+1].mean(1)
            gaps=np.diff(marked[::sp]);pitch=gaps.mean()/sp
            if (not .45<np.ptp(marked)/w<.95 or np.max(abs(gaps/gaps.mean()-1))>.17 or
                pitch<3 or not np.all((np.diff(marked)>.47*pitch)&(np.diff(marked)<1.71*pitch))):continue
            if np.max(np.delete(widths[a:b+1],indices-a))>.52*h:continue
            yield marked,sp,float(center_y),float(h)
            return


def _longstroke(gray,mask,marks,span,y,h):
    """Fit the two sides above the scale; the tip must reach the tick band."""
    pitch=np.median(np.diff(marks))
    x0=max(int(marks[0]-1.7*pitch),0);x1=min(int(marks[-1]+1.7*pitch),mask.shape[1])
    y0=max(0,int(y-7*h));y1=min(len(mask),int(y+1.1*h))
    if y-y0<2.8*h:return
    region=gray[y0:y1,x0:x1]
    segments=cv2.createLineSegmentDetector().detect(region)[0]
    if segments is None:return
    candidates=[]
    for x,t,r,b in segments[:,0]:
        if t>b:x,t,r,b=r,b,x,t
        if b-t<1.2*h:continue
        slope=float((r-x)/(b-t))
        if not .16<=abs(slope)<=1.45:continue
        cross=x0+x+slope*(y-y0-t)
        if not marks[0]-pitch<cross<marks[-1]+pitch:continue
        start=float(t+y0)
        end=float(b+y0)
        for j,(inter,grad,lo,hi) in enumerate(candidates):
            if (abs(inter-cross)<.13*h and abs(grad-slope)<.065 and
                    max(start,lo)-min(end,hi)<.55*h):
                candidates[j]=((inter+float(cross))*.5,(grad+slope)*.5,min(start,lo),max(end,hi))
                break
        else:
            candidates.append((float(cross),slope,start,end))
    hits=[]
    for i,(a,f,ta,ba)in enumerate(candidates[:48]):
        for b,g,tb,bb in candidates[:i]:
            if (abs(f-g)>.095 or not .12*h<abs(b-a)<.82*h or
                min(ba,bb)-max(ta,tb)<1.88*h or max(ba,bb)<y-1.42*h):continue
            z=(a+b)/2
            m=(f+g)/2
            width=abs(a-b)
            yy=np.arange(max(0,int(max(ta,tb))),int(y+.23*h))
            xx=z+m*(yy-y)
            if len(yy)<2.56*h or xx.min()<1.66*width or xx.max()>mask.shape[1]-1-1.66*width:continue
            paths=np.rint(xx[:,None]+width*np.array([-1.36,-.27,0,.27,1.36])).astype(int)
            support=mask[yy[:,None],paths]
            if support[:,2].mean()<.9 or min(support[:,1].mean(),support[:,3].mean())<.72:continue
            if max(support[:,0].mean(),support[:,-1].mean())>.53:continue
            if support[-max(3,int(h)): ,2].mean()<.84:continue
            hits.append((len(yy),float(z),[float(xx[0]),float(yy[0])],float(support[:,2].mean()),float(width)))
    if hits and np.ptp([v[1]for v in hits])<pitch*.48:return max(hits)


def _nearby_number(a,row,ticks,sp,y,h,folder,expired):
    major=ticks[::sp]
    heights=[g["h"]for g in row]
    cy=np.median([g["y"]for g in row])
    ht=np.median(heights)
    if not .72*ht<y-cy<1.57*ht:return
    anchors=[]
    for x in major:
        matches=[v for v in row if abs(v['x']-x)<.78*h]
        if len({m['text']for m in matches})>1:return
        best=max(matches,key=lambda t:t['strength']) if matches else None
        if best is None:
            # This may be under the shaft. Read the actual print: a major
            # block at the left edge need not stand for zero.
            tags=[]
            for dx in np.linspace(-.38,.38,7):
                for aspect in (.42,.82,1.18):
                    c=x+dx*h
                    tags.append(pl.pose([c-ht*aspect*.5,cy-ht*.5,c+ht*aspect*.5,cy+ht*.5]))
            out=[]
            for tag,m,n,v in zip(tags,pl.inspect_many(a,tags,folder,expired),
                    pl.inspect_many(a,tags,folder,expired,True),fu.words(a,tags,folder,expired)):
                if (m and n and v and m['word']==n['word'] and m['word'].isdigit() and v["word"]=="#"
                    and min(m['hits'],n['hits'])>=5 and min(m['score'],n['score'])>.51
                    and max(m['score'],n['score'])>.69):
                    out.append(dict(text=m["word"],x=tag['xy'][0],y=cy,strength=min(m["score"],n["score"])))
            if not out or len({t["text"]for t in out})>1:return
            best=max(out,key=lambda t:t['strength'])
        anchors.append(best)
    vs=[float(t['text'])for t in anchors]
    if not np.allclose(np.diff(vs),vs[1]-vs[0]) or vs[0]==vs[1]:return
    return anchors


def _light_grid(mask,nums,caption):
    """Count both sides of a middle marker in a fan of light ticks."""
    for left in nums:
        for right in nums:
            hh=np.mean([left['h'],right['h']])
            dx=right['x']-left['x']
            if (not .28*mask.shape[1]<dx<.82*mask.shape[1] or not 5*hh<dx<16*hh or
                abs(right["y"]-left["y"])>hh*.74 or abs(right["h"]-left["h"])>.29*hh or
                left["text"]==right["text"] or min(left['strength'],right['strength'])<.68 or
                not 1.95*hh<caption["y"]-left['y']<5.3*hh):continue
            slope=(right["y"]-left["y"])/dx
            blocks=[]
            for x,t,w,h,area in _components(mask):
                cx=x+w/2;cy=t+h/2
                if not (left['x']-.63*hh<cx<right['x']+.63*hh and .40*hh<h<2.18*hh
                    and .033<w/h<1.61 and area>(.041 if h>1.32*hh and abs(cx-(left["x"]+right["x"])*.5)<.55*hh else .082)*hh**2
                    and .84*hh<cy-left['y']-slope*(cx-left['x'])<2.62*hh):continue
                blocks.append((cx,cy,w,h,x,t))
            blocks.sort()
            if len(blocks)<7 or len(blocks)%2==0:continue
            sp=len(blocks)//2;z=np.array(blocks)
            h=np.median(z[:,3])
            big=np.flatnonzero(z[:,3]>1.41*h)
            if list(big)!=[0,sp,2*sp]or np.min(np.delete(z[:,3],big))<.72*h:continue
            y=float(np.median(z[:,1]-slope*(z[:,0]-left["x"])))
            ticks=[]
            for cx,cy,w,b,x,t in blocks:
                ty=round(y+slope*(cx-left['x']))
                strip=mask[ty-2:ty+3,int(x):int(x+w)]
                q=np.flatnonzero(strip.mean(0)>.45)
                if not len(q):break
                ticks.append(float(q.mean()+x))
            if len(ticks)!=len(blocks):continue
            ticks=np.asarray(ticks)
            gaps=np.diff(ticks)
            if min(gaps)<.67*gaps.mean() or max(gaps)>1.33*gaps.mean():continue
            if abs(ticks[sp]-ticks.mean())>.30*gaps.mean():continue
            if max(abs(ticks[0]-left['x']),abs(ticks[-1]-right['x']))>.44*gaps.mean():continue
            if any(left['x']+.50*hh<n['x']<right['x']-.50*hh and abs(n['y']-left['y'])<hh*.62 and
                   (abs(n['x']-ticks[sp])>.52*gaps.mean() or float(n['text'])*2!=float(left['text'])+float(right['text']))for n in nums):continue
            yield ticks,sp,y,slope,[left,right]


def _coloured(a,ticks,sp,y,slope):
    w=ticks[-1]-ticks[0]
    bright=np.percentile(a[::3,::3].max(axis=2),92)
    mask=np.uint8((np.ptp(a,axis=2)>np.clip(.34*bright,54.,86.))&
                    (np.max(a,axis=2)>np.clip(.54*bright,86.,134.)))
    rows=[]
    for l,t,u,h,n in _components(mask):
        if (not .53*w<h<1.9*w or not .018*w<u<.23*w or not .43<n/(u*h)
             or not t+.06*w<y<t+.58*w or t+h<y+.27*w or
             not ticks[0]<l+u*.5<ticks[-1]):continue
        yy=np.arange(int(t+.04*h),int(t+.96*h))
        z=mask[yy,int(l):int(l+u)]
        widths=z.sum(1)
        if (widths>=.55*u).mean()<.91:continue
        centers=(z@np.arange(z.shape[1]))/np.maximum(1,widths)+l
        fit,bias=np.polyfit(yy,centers,1)
        if abs(fit)>.21 or np.std(yy*fit+bias-centers)>.14*u:continue
        cx=(fit*(y-slope*ticks[0])+bias)/(1-slope*fit)
        yy0=y+slope*(cx-ticks[0])
        rows.append((float(cx),float(yy0),[float(fit*(t+h)+bias),float(t+h)],
                     float(np.mean(widths>.5*u)),float(np.median(widths))))
    if len(rows)==1:return rows[0]



def _estimate(p,box,dims,origin,caption,ticks,sp,y,slope,marks,needle,light):
    x,cy,body,support,width=needle
    pitch=np.median(np.diff(ticks))
    if not ticks[0]-.22*pitch<x<ticks[-1]+.22*pitch:return
    if np.linalg.norm(np.array(body)-[x,cy])<2.24*pitch:return
    labels=np.array([float(m['text'])for m in marks])
    indices=np.array([0,len(ticks)-1])if light else np.arange(0,len(ticks),sp)
    if (len(labels)!=len(indices) or len(set(labels))<2 or
            len(labels)>2 and not np.allclose(np.diff(labels),np.diff(labels)[0])):return
    vals=np.interp(np.arange(len(ticks)),indices,labels)
    i=int(np.clip(np.searchsorted(ticks,x)-1,0,len(ticks)-2))
    f=float(np.clip((x-ticks[i])/(ticks[i+1]-ticks[i]),0,1))
    point=ticks[i]+f*(ticks[i+1]-ticks[i])
    result=float(vals[i]+f*(vals[i+1]-vals[i]))
    unit=caption['unit']
    def norm(v):return ((np.array(v)+origin)/dims).tolist()
    xy=[norm([t,y+slope*(t-ticks[0])])for t in ticks]
    anchors=[dict(label=m['text'],value=float(v),numeral=norm([m['x'],m['y']]),tick=xy[ix],
                  print_support=m['strength'])for m,v,ix in zip(marks,labels,indices)]
    data=dict(kind="pointer",status="candidate",read_path="straight_tick_intersection",
          geometry_method="shaft_crossing_tick_row",bbox=box,unit=unit,value=result,
          classification=p.get("classification"),original_kind=p.get('kind'),
          observed_scale_interval=[float(min(labels)),float(max(labels))],
          anchor_values=labels.tolist(),printed_value=result,multiplier=1.,
          quantity=UNIT_QUANTITY[unit],unit_evidence="aligned_printed_word",
          unit_checks={"transcription":caption['text'],"score":caption["strength"]},
          unit_bbox=((caption['box']+np.tile(origin,2))/np.tile(dims,2)).tolist(),
          instrument_type="ammeter" if UNIT_QUANTITY[unit]=="current" else "voltmeter",
          instrument_type_source="printed_legend",reading_basis="with_unit",
          estimate_only=True,experimental=True,confidence=None,confidence_calibrated=False,
          alarm=None,acceptance_passed=False,tip_xy_normalized=norm([x,cy]),
          previous_reason=p.get("reason"),graduation_evidence=dict(
            anchors=anchors,shaft_support=support,visible_shaft_start=norm(body),shaft_width=width,
            minor_marks=xy,near_values=vals[i:i+2].tolist(),position=float(point),
            subdivisions=dict(n=len(ticks)-1,index=[i,i+1],limits=vals[i:i+2].tolist(),
                method="measured_straight_train",fraction=f,step=float(vals[i+1]-vals[i]),result=result),
            shaft_method="extended_colour_line" if light else "paired_line_edges",
            unprinted_subdivisions_assumed=False,
            linear_between_visible_numbers=True))
    return inspection_result(data)


def parse(reader,image,p,box,light,debug=None):
    dims=np.array(image.shape[1::-1])
    x,t,r,b=np.rint(np.clip(box,0,1)*np.tile(dims,2)).astype(int)
    w,h=r-x,b-t
    if w<115 or h<60 or not .68<=w/h<=4.3:return
    a=image[t:b,x:r]
    if w*h>3200000:return
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    if not light:gray=255-gray
    threshold=cv2.threshold(gray,0,255,cv2.THRESH_OTSU)[0]
    mask=np.uint8(gray>threshold)
    if light:mask[(np.ptp(a,axis=2)>70)&(a.min(axis=2)<150)]=0
    if not light:
        candidates=list(_squares(mask))
        if debug is not None:debug['squares']=candidates
        if not candidates:return
    elif not any(h0>.23*w and h0>4*u and n/(h0*u)>.40 for _,_,u,h0,n in
                         _components((np.ptp(a,axis=2)>95)&(a.max(axis=2)>126))):return
    folder=reader.root/'models'
    labels=_labels(a,mask,folder,reader._over_budget)
    numbers=[v for v in labels if not v['unit']]
    legends=[v for v in labels if v['unit'] and v['box'][2]-v['box'][0]>2.6*v["h"]]
    if debug is not None:debug['labels']=labels
    if not legends or len(numbers)<2 or reader._over_budget():return
    if len({v["unit"]for v in legends})!=1:
        heading=_verify_title(legends,a,reader,debug)
        if not heading:return
    else:heading=max(legends,key=lambda g:g["strength"])
    numbers=[q for q in numbers if not any(
        min(q['box'][2],j['box'][2])-max(q['box'][0],j['box'][0])>.82*(q['box'][2]-q['box'][0])
        and abs(q['y']-j['y'])<.24*q['h'] and len(j["text"])>len(q["text"]) for j in numbers)]
    if light:
        opts=list(_light_grid(mask,numbers,heading))
        if debug is not None:debug['grid']=opts
        if not opts:return
        if np.ptp([v[0][0]for v in opts])>w*.035:return
        ticks,sp,y,slope,anchors=opts[0]
        needle=_coloured(a,ticks,sp,y,slope)
        if debug is not None:debug['needle']=needle
        if not needle:return
    else:
        ticks,sp,y,hh=candidates[0]
        slope=0.
        if not (ticks[0]<heading['x']<ticks[-1] and 1.12*hh<heading['y']-y<5.6*hh):return
        row=[v for v in numbers if ticks[0]-hh<v['x']<ticks[-1]+hh and
             .62*v['h']<y-v['y']<1.6*v['h']]
        if len(row)<max(2,(len(ticks)-1)//sp-1):return
        line=_longstroke(gray,mask,ticks,sp,y,hh)
        if debug is not None:debug.update(line=line,row=row)
        if not line:return
        needle=(line[1],y,*line[2:])
        anchors=_nearby_number(a,row,ticks,sp,y,hh,folder,reader._over_budget)
        if debug is not None:debug['anchors']=anchors
        if not anchors:return
    if reader._over_budget():return
    return _estimate(p,box,dims,[x,t],heading,ticks,sp,y,slope,anchors,needle,light)


def review(reader,image,p):
    if (p.get("status")!='unreadable' or p.get("value") is not None or
        any(p.get(k)for k in ("channels","instruments","unit","unit_conflict","display_state",
             "state","active_range","configured_range","observed_unit","station_id","text","token",
             "target_face","selected_channel","ambiguous_scale","ambiguous_target","requested_quantity",
             "terminal_range","active_terminal","alarm","acceptance_passed")) or
          reader._over_budget()):return p
    light=p.get("kind")=="pointer"
    if light:
        boxes=(p.get("localization")or{}).get("face_boxes")or[]
        if len(boxes)!=1 or p.get("reason")in ("multiple_dials","unverified_terminal_range"):return p
        box=boxes[0]
    elif (p.get("kind")=="digital" and p.get("reason")=="display_not_found"
            and p.get('displays_found')==0 and p.get("primary_row_bbox")):
        box=p.get("screen_bbox")
    else:return p
    from .instrument_scene import valid_box
    if not valid_box(box):return p
    return parse(reader,image,p,box,light) or p



def _verify_title(legends,image,reader,debug=None):
    if not (reader.root/'models/ocr/english_g2.pth').is_file():return
    from .housing_title import transcription
    whole=np.stack([l['box']for l in legends])
    bounds=np.r_[whole[:,:2].min(0),whole[:,2:].max(0)]
    if np.ptp([q['y']for q in legends])>.29*(bounds[3]-bounds[1]):return
    x,y,r,b=bounds.astype(int)
    margin=round((b-y)*.13)
    if min(x,y)<margin:return
    gray=cv2.cvtColor(image[y-margin:b+margin,x-margin:r+margin],cv2.COLOR_BGR2GRAY)
    result=transcription(gray,reader)
    if debug is not None:debug["verified"]=result
    if not result:return
    word,_=result
    suffix=re.sub('^(DC|AC)','',word)
    matches=[tag for tag in legends if tag['text']==suffix]
    if not matches:return
    return dict(max(matches,key=lambda g:g["strength"]),box=bounds,text=word)
