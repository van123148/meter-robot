"""Locate a pale coloured working needle against local paper colour on a physically graduated arc."""
import cv2
import numpy as np

from .sector_print import gradients,graduation_ring


def bright_windows(image,prior):
    h,w=image.shape[:2];scale=min(1.,710/max(w,h))
    tile=cv2.resize(image,None,fx=scale,fy=scale) if scale<1 else image
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    boxes=[]
    if prior.get('bbox'):
        a=np.rint(np.array(prior['bbox'])*[w,h,w,h]).astype(int)
        if min(a[2:]-a[:2])>55:boxes.append((.76,a))
    for limit in (153,188,214):
        mask=cv2.morphologyEx(np.uint8(gray>limit),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        for cnt in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,a,b=cv2.boundingRect(cnt);area=cv2.contourArea(cnt)
            if min(a,b)<34 or not .012*gray.size<area<.99*gray.size or not .68<a/b<3.25 or area<.55*a*b:continue
            pad=round(.11*min(a,b));box=np.rint(np.array([x-pad,y-pad,x+a+pad,y+b+pad])/scale).astype(int)
            score=.28+area/(a*b)*.35+.15*min(1,area/gray.size*4)
            boxes.append((score,np.clip(box,0,[w,h,w,h])))
    boxes.append((.05,np.array([0,0,w,h])))
    chosen=[]
    for _,box in sorted(boxes,key=lambda z:-z[0]):
        if any(np.max(abs((box-b)/[w,h,w,h]))<.073 for b in chosen):continue
        chosen.append(box)
        if len(chosen)==4:break
    return chosen


def painted_blade(tile,ring):
    c,R,pts,_=ring
    dirs=pts-c;t=np.arctan2(dirs[:,0],-dirs[:,1]);a=np.arange(np.min(t)-.08,np.max(t)+.08,.004)
    if np.ptp(a)>3.2 or np.ptp(a)<.6:return
    ray=np.stack((np.sin(a),-np.cos(a)),axis=1);norm=np.stack((np.cos(a),np.sin(a)),axis=1)
    tip=c+R*ray;u=np.linspace(.44,.94,40)
    tile=tile.astype('f');b,g,r=cv2.split(tile)
    # Estimate the colour of blank paper without dark ink or bright edge bleed.
    m=(g>130).astype('f');sig=max(6.,.14*R)
    ch=r-.72*g-.28*b
    bg=cv2.GaussianBlur(m*ch,(0,0),sig)/np.maximum(.01,cv2.GaussianBlur(m,(0,0),sig))
    ch=ch-bg
    # Suppress chroma artifacts at antialiased printed edges and specular metal.
    paper=cv2.erode(np.uint8(g>125),np.ones((3,3),np.uint8))
    for_color=np.clip(ch,-5,45)*paper
    for_color=cv2.GaussianBlur(for_color,(0,0),max(1.1,.011*R))
    cvmean=lambda channel,grid:cv2.remap(channel,grid[...,0].astype('f'),grid[...,1].astype('f'),cv2.INTER_LINEAR)
    power=[]
    offsets=np.linspace(-.14,.14,9)
    for offset in offsets:
        p=c+R*offset*norm;grid=p[:,None]+(tip-p)[:,None]*u[None,:,None]
        chrom=cvmean(for_color,grid)
        bands=np.stack([np.mean(v,axis=1) for v in np.array_split(chrom,5,axis=1)])
        # The outer blade often carries paint while the inner stem is bare metal.
        power.append(.50*np.mean(bands[-3:],axis=0)+.30*np.median(bands,axis=0)+.20*np.mean(bands,axis=0))
    power=np.asarray(power);en=power.max(0);i=en.argmax();j=power[:,i].argmax()
    ix=abs(a-a[i])<.105;wt=np.maximum(0,en[ix]-.35*en[i]);theta=np.average(a[ix],weights=wt) if wt.sum() else a[i]
    i=np.argmin(abs(a-theta));alt=np.max(en[abs(a-a[i])>.15],initial=.1)
    strength=float(en[i])
    ratio=strength/max(.7,float(alt))
    if strength<1.9 or ratio<1.65:return None
    return strength,ratio,c+R*offsets[j]*norm[i],tip[i]


def results(image,prior,ocr):
    from .electrical_legends import scan,recognize_labels
    from .electrical_refinement import grid_candidate
    out=[];scene=np.array(image.shape[1::-1])
    for box in bright_windows(image,prior):
        x,y,r,b=box;crop=image[y:b,x:r];f=gradients(crop)
        if f is None:continue
        ring=graduation_ring(f,[],0)
        if ring is None:continue
        c,R,pts,lengths=ring
        tile=cv2.resize(crop,f[0].shape[::-1])
        ray=painted_blade(tile,ring)
        if ray is None and prior.get('value') is None:
            from .translucent_shaft import pale_line
            tick_angles=np.arctan2(pts[:,0]-c[0],c[1]-pts[:,1])
            if .55<float(np.ptp(tick_angles))<2.8:
                recovered=pale_line(tile,c,R,tick_angles)
                if recovered is not None:
                    _,p,q,s=recovered
                    ray=(s,1.60,p,q)
        if ray is None:continue
        strength,ratio,base,tip=ray
        size=np.array(f[0].shape[::-1])
        fan=dict(center=c.tolist(),radius=R,ticks=pts.tolist(),lengths=lengths.tolist(),size=size.tolist(),box=box.tolist(),
                 rays=[[strength,tip.tolist(),base.tolist()]],optical_method='local_paper_colour')
        tokens=scan(ocr,crop,fan)+recognize_labels(ocr,image,fan)
        q=grid_candidate(image,fan,tokens)
        if not q or q['exact']<3 or q['mult']!=1 or q.get('unit') not in ('V','mV','A','mA','kV','µA'):continue
        if prior.get('unit') not in (None,q['unit']):continue
        marks=sorted([(float(v),float(angle)) for v,angle,exact,raw in q['matches'] if exact],key=lambda t:t[1])
        theta=float(np.arctan2(tip[0]-c[0],c[1]-tip[1]))
        angles=np.array([t[1] for t in marks]);vals=np.array([t[0] for t in marks])
        if theta<angles[0]-.033 or theta>angles[-1]+.033:continue
        ix=int(np.clip(np.searchsorted(angles,theta)-1,0,len(marks)-2))
        value=float(np.interp(theta,angles,vals))
        to_frame=lambda xy:((np.array(xy)/size*(box[2:]-box[:2])+box[:2])/scene).tolist()
        out.append(dict(value=value,unit=q['unit'],anchor_values=vals[ix:ix+2].tolist(),scale_values=vals.tolist(),
                        observed_scale_interval=[float(vals.min()),float(vals.max())],bbox=(box/np.tile(scene,2)).tolist(),
                        pivot_xy_normalized=to_frame(base),tip_xy_normalized=to_frame(tip),color_strength=strength,
                        color_peak_ratio=ratio,shaft_evidence='painted_blade',exact_labels=len(marks),rank=len(marks)+min(2.,ratio/2)))
    return out


def select(prior,options):
    """Keep a single calibrated scale and a consistent optical shaft direction."""
    if not options:return prior
    options=sorted(options,key=lambda o:(o['exact_labels'],min(5,o['color_peak_ratio'])) ,reverse=True)
    best=options[0]
    span=float(np.ptp(best['observed_scale_interval']))
    if span<=0:return prior
    for other in options[1:]:
        if other['exact_labels']>=best['exact_labels']-1 and (other['unit']!=best['unit'] or
                abs(other['value']-best['value'])>.085*span):return prior
    old=prior.get('value')
    if old is not None and prior.get('unit')==best['unit']:
        observed=prior.get('observed_scale_interval') or []
        if len(observed)==2 and (min(observed)<min(best['scale_values'])-.05*span or
                max(observed)>max(best['scale_values'])+.05*span):
            old_marks={float(m[0]) for m in prior.get('printed_matches',[]) if m[2]}
            if not set(best['scale_values']).issubset(old_marks):return prior
        if abs(old-best['value'])<=.02*span:return prior
    return dict(kind='pointer',status='candidate',value=best['value'],unit=best['unit'],
                anchor_values=best['anchor_values'],scale_values=best['scale_values'],
                observed_scale_interval=best['observed_scale_interval'],bbox=best['bbox'],
                pivot_xy_normalized=best['pivot_xy_normalized'],tip_xy_normalized=best['tip_xy_normalized'],
                pivot_kind='visible_needle_base',shaft_evidence=best['shaft_evidence'],colour_peak_ratio=best['color_peak_ratio'],
                read_path='coloured_blade_adjacent_marks',experimental=True,estimate_only=True,confidence=None,
                acceptance_passed=False,alarm=None)
