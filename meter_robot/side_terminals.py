"""Resolve a shared scale with a vertical bank of numbered, colour-coded sockets.

A plausible digit, the number of leads, or the largest readable graduation on
its own is insufficient. The printed references, aperture geometry and physical
end of the scale must agree before applying a conversion.
"""
from itertools import combinations
from collections import Counter
import math

import cv2
import numpy as np

from . import dial_landmarks as dl
from . import numeral_check as nc
from .measurement_units import UNIT_QUANTITY, inspection_result, live_reading


def eligible(p):
    if (not live_reading(p) or p.get("kind")!="pointer" or not p.get("bbox")
        or p.get("multiplier") not in (None,1) or UNIT_QUANTITY.get(p.get("unit")) not in ("current","voltage")
        or any(p.get(k) for k in ('alarm','acceptance_passed','active_terminal','active_range',
            'terminal_range','channels','station_id','configured_range','unit_conflict','ambiguous_scale','scale_selection_uncertain'))):
        return False
    levels=p.get("anchor_values")or[]
    return len(levels)>=3 and levels[0]==0 and levels[-1]>0 and bool(p.get('pivot_xy_normalized'))


def red_zones(a):
    b,g,r=cv2.split(a.astype('f'))
    return np.uint8((r>1.27*g)&(r>1.21*b)&(r>61)&(r-np.maximum(b,g)>28))


def banks(image,p):
    wh=np.array(image.shape[1::-1])
    left,top,right,bot=np.array(p['bbox'])*np.tile(wh,2)
    width=right-left
    if width<100 or bot-top<55:return
    # Only examine the two strips beside this face. Ignore instruments in other rows.
    for side in [-1,1]:
        l=left-.84*width if side<0 else right-.12*width
        r=left+.12*width if side<0 else right+.84*width
        x,y,x2,y2=np.rint(np.clip([l,top-.46*width,r,bot+.62*width],0,np.tile(wh,2))).astype(int)
        if x2-x<.26*width:continue
        area=image[y:y2,x:x2]
        factor=min(1.,640./max(area.shape[:2]))
        if factor<1:area=cv2.resize(area,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
        red=red_zones(area)
        stats=cv2.connectedComponentsWithStats(red,connectivity=8)[2]
        components=[]
        # A plugged lead in the same colour may join the rim in the image.
        # Keep the original components, then try removing thin extensions
        # from the filled contours. All contacts are re-tested on the raw photo.
        shapes=list(stats[1:])
        if np.count_nonzero(red)>.003*red.size:
            radius=max(3,round(width*factor*.035))
            filled=np.zeros_like(red)
            cv2.drawContours(filled,cv2.findContours(red,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,1,-1)
            cleaned=cv2.morphologyEx(filled,cv2.MORPH_OPEN,
                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1)))
            shapes+=list(cv2.connectedComponentsWithStats(cleaned,connectivity=8)[2][1:])
        for a,b,w,h,size in shapes:
            wide=w/factor/width
            if not .049<wide<.29 or not .71<w/h<1.41 or not .219<size/(w*h)<.915:continue
            center=np.array([a+w/2,b+h/2])/factor+[x,y]
            if not top-.25*width<center[1]<bot+.4*width:continue
            if any(np.linalg.norm(c-center)<.28*d for c,d in components):continue
            components.append((center,float(w+h)/2/factor))
        if not 2<=len(components)<=14:continue
        seen=[]
        for (a,d1),(b,d2) in combinations(sorted(components,key=lambda e:e[0][1]),2):
            if not .78<d1/d2<1.29:continue
            delta=b-a
            for distance in (1,2):
                dy=delta/distance
                pitch=np.linalg.norm(dy)
                if not (.11*width<pitch<.44*width and .41<.5*(d1+d2)/pitch<.89 and dy[1]>.949*pitch):continue
                axis=dy/pitch
                for start in range(3-distance):
                    origin=a-start*dy
                    if not top-.31*width<origin[1]<bot or origin[1]+2*dy[1]>bot+.33*width:continue
                    if any(np.linalg.norm(origin-prev)<.14*pitch and abs(q-pitch)<.11*pitch for prev,q in seen):continue
                    seen.append((origin,pitch))
                    yield dict(origin=origin,pitch=pitch,axis=axis,side=side,diameter=.5*(d1+d2))


def local(image,axis,pitch,center,shape):
    u=np.array([axis[1],-axis[0]])
    m=np.column_stack([u,axis])*pitch
    inv=np.column_stack([m,center-m@(np.asarray(shape)*.5-.5)])
    return cv2.warpAffine(image,inv,shape,flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE)


def contact(image,line,idx):
    v=line['axis'];step=line['pitch']
    center=line['origin']+v*step*idx
    rad=.5*line['diameter']
    if np.any(center-rad<0)or np.any(center+rad>=image.shape[1::-1]):return
    a=local(image,v,rad/24,center,(96,96))
    gy=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    red=red_zones(a)
    y,x=np.mgrid[:96,:96]
    r=np.hypot(x-47.5,y-47.5)/24.
    core=r<.40;ring=(r>.57)&(r<.97)
    mask=(r>1.08)&(r<1.7)&(abs(x-47.5)>14)
    base=np.percentile(gy[mask],86)
    color=float(red[r<1.03].mean())
    dark=float(np.mean(gy[r<.86]<min(base-39,135)))
    depth=float(np.median(gy[ring])-np.median(gy[core]))
    # An open red socket has a dark hole encircled by a brighter red annulus.
    # Require a continuous plug/lead beyond the coloured rim for an occupied pin.
    levels=(gy<min(base-48,143)).astype('f')
    best=0.
    for angle in np.linspace(-1.2,1.2,31):
        dx=math.sin(angle);dy=math.cos(angle)
        d=(x-47.5)*dx+(y-47.5)*dy
        off=(x-47.5)*dy-(y-47.5)*dx
        strip=(d>23)&(d<43)&(np.abs(off)<6)
        best=max(best,float(np.mean(levels[strip])))
    # A black plug in a coloured collar can resemble an open bore. Verify
    # continuity *across* the ring so that a passing wire cannot select it.
    lead_through=bool(best>.93 and red[r<.64].mean()<.08 and red[ring].mean()<.73
               and np.percentile(gy[r<.58],88)<min(114,base-55))
    hole=bool(not lead_through and depth>20 and red[ring].mean()>.45 and red[core].mean()<.48)
    filled=bool((depth<16 or red[core].mean()>.6 or lead_through) and dark>.7 and best>.86)
    return dict(center=center.tolist(),red=round(color,3),dark=round(dark,3),depth=round(depth,2),
        lead=round(best,3),open=hole,occupied=filled)


def wired(image,line):
    step=line['pitch'];axis=line['axis']
    pins=[contact(image,line,i)for i in range(3)]
    if not all(pins) or any(p['red']<.105 for p in pins):return
    filled=[i for i,p in enumerate(pins) if p['occupied'] and not p['open']]
    if len(filled)!=1 or sum(p['open']for p in pins)!=2:return
    common=[]
    for idx in (-1,3):
        pin=contact(image,line,idx)
        if not pin or pin['red']>.11 or pin['dark']<.66 or pin['lead']<.84:continue
        xy=line['origin']+idx*step*axis
        u=np.array([axis[1],-axis[0]])
        panel=local(image,axis,step/64,xy,(102,62))
        mono=cv2.cvtColor(panel,cv2.COLOR_BGR2GRAY)
        if np.percentile(mono[:,38:65],30)>104 or np.percentile(mono,92)<126:continue
        common.append(pin)
    if len(common)!=1:return
    return dict(pins=pins,selected=filled[0],common=common[0])


def ink_limits(image,axis,post,pitch,side):
    # Locate the far end of the inscription first. A tight crop next to a
    # terminal can turn 0.05 into 0.5, or into a perfectly legible bare 5.
    along=np.array([axis[1],-axis[0]])
    roi=local(image,axis,pitch/100,post+along*side*pitch*.90,(180,70))
    if side<0:roi=cv2.flip(roi,1)
    gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
    if np.median(gray[:,52:])<110:gray=255-gray
    background=float(np.percentile(gray[:,55:136],84))
    ink=(gray<background-55).astype('uint8')
    stats=cv2.connectedComponentsWithStats(ink)[2][1:]
    groups=sorted((int(x),int(x+w))for x,y,w,h,a in stats if
          .10*70<h<.73*70 and 2<=w<=35 and a>16 and x>=35 and abs(y+.5*h-35)<15)
    if not groups or groups[0][0]>90:return
    lo,hi=groups[0]
    for x,r in groups[1:]:
        if x-hi>25:break
        hi=max(hi,r)
    return (min(lo,50)*.01,hi*.01)


def read_labels(image,line,net,expired):
    """Recognize the numbers to the same side of each post from aligned native pixels."""
    import torch
    pitch=line['pitch'];v=line['axis'];u=np.array([v[1],-v[0]])
    tiles=[];positions=[]
    for index in range(3):
        if expired():return
        post=line['origin']+index*pitch*v
        for side in (-line['side'],line['side']):
            center=post+u*side*pitch*.83
            if np.any(center<0)or np.any(center>=image.shape[1::-1]):continue
            ext=ink_limits(image,v,post,pitch,side)
            if not ext:continue
            middle=sum(ext)*.5
            width=max(.86,min(1.7,(ext[1]-ext[0])*1.45))
            for w in (width*.94,width*1.08,width*1.24):
                for shift in (middle-.039,middle,middle+.039):
                    for offset in (-.043,.046):
                        c=post+pitch*(shift*side*u+offset*v)
                        a=local(image,v,pitch*w/104,c,(104,48))
                        g=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
                        tiles.append(g);positions.append((index,side,w,shift,offset))
    if not tiles:return
    votes=[]
    with torch.inference_mode():
        for j in range(0,len(tiles),32):
            if expired():return
            x=torch.from_numpy(np.stack(tiles[j:j+32]))[:,None].float()/255.
            score,indices=net(x).softmax(2).max(2)
            for record,idx,p in zip(positions[j:j+32],indices.numpy(),score.numpy()):
                text=''.join(nc.SYMS[t] for t in idx).rstrip('_')
                if not nc.LAYOUT.fullmatch(text) or not 0<float(text)<=10000 or p.min()<.63:continue
                votes.append((record,text,float(p.min())))
    return votes


def agree(votes):
    if not votes:return
    groups=[]
    for side in (-1,1):
        numbers=[]
        for j in range(3):
            group=[(k,t,v)for k,t,v in votes if k[0]==j and k[1]==side]
            if not group:break
            winner,count=Counter(t for k,t,v in group).most_common(1)[0]
            strong=[(k,v)for k,t,v in group if t==winner]
            if (count<4 or count<.57*len(group) or len(set(k[2]for k,v in strong))<2
                    or max(v for k,v in strong)<.88 or np.mean([v for k,v in strong])<.79):break
            numbers.append(dict(text=winner,maximum=float(winner),support=count))
        if len(numbers)!=3:continue
        vals=np.array([p['maximum']for p in numbers])
        if not (np.all(np.diff(vals)>0)or np.all(np.diff(vals)<0)):continue
        if np.max(vals)/np.min(vals)>1e5:continue
        groups.append((numbers,side))
    if len(groups)==1:return groups[0]


def scale_end(reader,image,p,nominal):
    """Do not mistake an obscured last digit for the full scale of the meter."""
    vals=np.array(sorted(set(p['anchor_values'])),float)
    if len(vals)<3 or vals[0]!=0 or vals[-1]>nominal:return
    g=p.get('graduation_evidence')or{}
    if np.isclose(nominal,vals[-1])and len(g.get('anchors',[]))>=3:
        if g['anchors'][-1].get('ocr_votes',0)>=2:return dict(basis='visible_number',upper=float(nominal))
    printed=p.get('printed_matches')or[]
    pairs=[(v,a)for v,a,exact,raw in printed if exact and raw==v]
    if len(pairs)<3:return
    values,angles=np.array(sorted(pairs)).T
    delta=np.diff(values)
    if not np.allclose(delta,delta[0],rtol=.05) or not np.all(np.diff(angles)>.053):return
    missing=(nominal-values[-1])/delta[0]
    if min(abs(missing),abs(missing-1))>.02:return
    hub=p.get('angular_center_xy_normalized')or p['pivot_xy_normalized']
    wh=np.array(image.shape[1::-1])
    center=np.array(hub)*wh
    up=p.get('angular_up_xy_normalized')
    rotation=math.atan2(*((np.array(up)-hub)*wh)[[0,1]]*[1,-1]) if up else 0.
    want=angles[-1]+missing*np.median(np.diff(angles))
    path=reader.root/'models'/'joint_dial.torchscript'
    if not path.is_file() or reader._over_budget():return
    views=dl.predict(dl.load(path,reader.device),reader.device,image,p['bbox'],expired=reader._over_budget)
    ends=[]
    for view in views:
        item=dl.best(view,'end',.28)
        if item:
            d=item['xy']-center
            ends.append(math.atan2(d[0],-d[1])-rotation)
    if len(ends)<2 or abs(np.median(ends)-want)>.36*np.median(np.diff(angles)):return
    return dict(basis='numbered_pitch_and_observed_end',upper=float(nominal),
        expected_angle=round(float(want),4),observed_angle=round(float(np.median(ends)),4),support=len(ends))


def convert(p,selection,labels,check,wh):
    if not check or len(labels)!=3:return p
    printed=p['value'];unit=p['unit'];index=selection['selected']
    factor=labels[index]['maximum']/check['upper']
    terminals=[dict(r,center=(np.array(r['center'])/wh).tolist(),**m) for r,m in zip(selection['pins'],labels)]
    common=selection['common']
    common=dict(common,center=(np.array(common['center'])/wh).tolist())
    info=dict(factor=factor,index=index,labels=terminals,common=common,scale=check,unit=unit)
    return inspection_result(dict(p,printed_value=printed,printed_unit=unit,value=printed*factor,unit=unit,
        multiplier=factor,terminal_range=info,active_range=[0.,labels[index]['maximum']],
        unit_evidence='numbered_side_terminals',read_path='verified_terminal_range',source_read_path=p.get('read_path'),
        quantity=UNIT_QUANTITY[unit],estimate_only=True,acceptance_passed=False,
        confidence=None,confidence_calibrated=False,alarm=None))


def review(reader,image,p):
    if not eligible(p)or reader._over_budget():return p
    path=reader.root/'models'/'number.torchscript'
    if not path.is_file():return p
    found=[];unresolved=[]
    for line in banks(image,p):
        if reader._over_budget():return p
        selection=wired(image,line)
        if not selection:
            pins=[contact(image,line,i)for i in range(3)]
            if not all(pin and pin['red']>.1 and pin['dark']>.49 for pin in pins):continue
            if not any(pin['open'] or pin['occupied']for pin in pins):continue
        votes=read_labels(image,line,dl.load(path,'cpu'),reader._over_budget)
        resolved=agree(votes)
        if not resolved:continue
        labels,side=resolved
        check=scale_end(reader,image,p,max(t['maximum']for t in labels))
        if reader._over_budget():return p
        if not check or not selection:
            unresolved.append(dict(labels=labels,side=side,
                reason='uncertain_connections'if not selection else 'unconfirmed_full_scale'))
            continue
        found.append(convert(p,selection,labels,check,np.array(image.shape[1::-1])))
    if len(found)==1:return found[0]
    if found or unresolved:
        return dict(kind='pointer',status='unreadable',reason='unverified_terminal_range',
               bbox=p['bbox'],value=None,unit=None,printed_value=p.get('value'),printed_unit=p.get('unit'),
               alarm=None,estimate_only=True,acceptance_passed=False,unresolved_terminals=unresolved,
               terminal_candidates=[q['terminal_range']for q in found])
    return p
