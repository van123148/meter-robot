"""Secondary check where the shaft occludes a terminal number on a dark face."""
import cv2
import numpy as np
from meter_robot.round_recovery import eligible,bearing,analyze
from meter_robot.measurement_units import inspection_result

def wide_labels(g,center,radius,num):
    # Narrow leading strokes: present the whole group at different aspect ratios.
    groups=set()
    for level in np.linspace(*np.percentile(g,[60,99]),10)[1:-2]:
        components=[(x,y,w,h) for x,y,w,h,m in cv2.connectedComponentsWithStats(np.uint8(g>level))[2][1:]
                    if .08*radius<h<.21*radius and .065*h<w<h and .07*w*h<m and
                    .49*radius<np.linalg.norm(np.array([x+w/2,y+h/2])-center)<.85*radius]
        for x,y,w,h in components:
            if w>.31*h:continue
            row=sorted((l,t,l+a,t+b) for l,t,a,b in components
                       if abs(t+b/2-y-h/2)<.14*h and .83<b/h<1.17 and abs(l-x)<1.4*h)
            if len(row)!=2 or row[0][0]!=x or not 0<=row[1][0]-x-w<.33*h:continue
            groups.add((x,min(y,row[1][1]),row[1][2],max(y+h,row[1][3])))
    if not groups:return []
    boxes=sorted(groups)[:40]
    patches=[cv2.resize(255-g[max(0,y-p):b+p,max(0,x-p):r+p],None,fx=s,fy=1)
             for x,y,r,b in boxes for p in (1,3)for s in (1.65,2.,2.25,2.5)]
    readings=num.read(patches)
    result=[]
    for i,(x,y,r,b) in enumerate(boxes):
        v=[q[0]for q in readings[8*i:8*i+8] if q and len(q[0])==2 and q[1]>.83]
        if not v:continue
        word=max(sorted(set(v)), key=v.count)
        if v.count(word)<4:continue
        p=np.array([(x+r)/2,(y+b)/2])-center
        result.append((bearing(p),float(word),np.linalg.norm(p)/radius,.85))
    return result

def extrapolate(marks,axis,peaks):
    """One observed interval only. Require two identical runs of visible minor ticks."""
    proposals={}
    for a,x,d,c in marks:
        for b,y,e,_ in marks:
            delta=b-a;step=y-x
            if not 24<abs(delta)<68 or step==0 or abs(axis-(a-delta))>5:continue
            if abs(e-d)>.09:continue
            subset=[]
            for i in range(5):
                same=[t for t in marks if abs(t[1]-(x+i*step))<1e-6 and abs(t[0]-(a+i*delta))<5 and abs(t[2]-d)<.1]
                if not same:break
                subset.append(min(same,key=lambda v:abs(v[0]-(a+i*delta))))
            if len(subset)<5:continue
            k,anchor=np.polyfit(np.arange(5),[t[0]for t in subset],1)
            if abs(anchor-k-axis)>.08*abs(k) or max(abs(anchor+i*k-t[0])for i,t in enumerate(subset))>.05*abs(k):continue
            # Index individual printed ticks, including the terminal tick at the shaft.
            offsets=np.sort((peaks-axis)/k)
            run=offsets[(offsets>-.07)&(offsets<2.08)]
            if len(run)<5 or len(run)%2!=1:continue
            n=(len(run)-1)//2
            if np.max(np.abs(run-np.arange(2*n+1)/n))>.25/n:continue
            if np.any((offsets<-.5/n)&(offsets>-1.6/n)):continue
            end,first=axis+run[0]*k,axis+run[n]*k
            if abs(axis-end)>.19*abs(k/n):continue
            # A small offset beyond the printed terminal is limited to the end tick.
            fraction=float(max(0.,(axis-end)/(first-end)))
            value=x-step+fraction*step
            proposals[(x,step)]=(value,x-step,x,[(t[0],t[1])for t in subset],n,end,first)
    return next(iter(proposals.values())) if len(proposals)==1 else None

def review(reader,image,prior):
    if (not eligible(prior) or prior.get('geometry_method')!='estimated_pose' or prior.get('unit')
            or reader._over_budget() or reader.optical_dial is None):return prior
    h,w=image.shape[:2]
    l,t,b,d=np.rint(np.clip(prior['bbox'],0,1)*[w,h,w,h]).astype(int)
    if d-t<160 or not .84<(b-l)/(d-t)<1.19:return prior
    tile=image[t:d,l:b]
    a=cv2.resize(tile,(520,round(520*tile.shape[0]/tile.shape[1])),interpolation=2)
    g=cv2.cvtColor(a,6)
    if np.median(g)>85:return prior
    num=reader.optical_dial.numeral
    results=[]
    for j,(center,r,axis,marks,fit) in enumerate(analyze(tile,num)):
        if reader._over_budget() or fit:return prior
        if j%2==0:continue
        theta=np.arange(-180,180,.25)
        direction=np.column_stack([np.sin(np.deg2rad(theta)),-np.cos(np.deg2rad(theta))])
        p=np.float32(center+direction[:,None,:]*r*np.linspace(.765,.968,33)[None,:,None])
        profile=cv2.remap(g,p[:,:,0],p[:,:,1],cv2.INTER_LINEAR,borderMode=1).mean(1)
        baseline=np.median(profile)
        peaks=theta[(cv2.dilate(profile[:,None],np.ones((17,1),np.uint8))[:,0]==profile)&(profile>baseline+18)]
        if len(peaks)<5:continue
        ans=extrapolate(marks+wide_labels(g,center,r,num),axis,peaks)
        if ans:results.append((center,r,axis,ans))
    if len(results)!=1 or reader._over_budget():return prior
    center,r,axis,(value,lo,hi,agree,n,end,first)=results[0]
    if not set(prior['anchor_values']).issubset({v for _,v in agree}):return prior
    def xy(p):return ((np.array([l,t])+p*((b-l)/520))/[w,h]).tolist()
    tip=center+.94*r*np.array([np.sin(np.deg2rad(axis)),-np.cos(np.deg2rad(axis))])
    return inspection_result(dict(kind='pointer',status='candidate',estimate_only=True,unit=None,value=float(value),
        printed_value=float(value),multiplier=1.,bbox=prior['bbox'],anchor_values=[float(lo),float(hi)],
        pivot_xy_normalized=xy(center),tip_xy_normalized=xy(tip),read_path='terminal_tick_consensus',
        geometry_method='circular_scale_and_radial_contrast',scale_support=agree,
        inferred_terminal=True,minor_intervals=n,observed_tick_angles=[float(end),float(first)],
        classification=prior.get('classification'),instrument_type='pointer_unspecified',
        confidence_calibrated=False,acceptance_passed=False,alarm=None))
