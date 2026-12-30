"""Independent visual sanity check for two-anchor reads on circular dials."""
import cv2
import numpy as np
from itertools import combinations
from meter_robot.measurement_units import inspection_result
from meter_robot.scale_numeral import label_chips

def bearing(p):
    return float(np.degrees(np.arctan2(p[0],-p[1])))
def around(g,center,radius,num):
    # Read full groups of adjacent strokes, including a narrow leading 1.
    found=[]
    def inside(p):
        return .49<np.linalg.norm(p*g.shape[::-1]-center)/radius<.85
    base=label_chips(g,inside,num)
    for w,c,p in base:
        xy=np.array(p)*g.shape[::-1]
        if np.ptp(xy[:,1])<.18*radius:
            found.append((float(w),xy.mean(0),c))
    boxes=[]
    region=np.linalg.norm(np.indices(g.shape).transpose(1,2,0)[:,:,::-1]-center,axis=2)/radius
    low,high=np.percentile(g[(region>.46)&(region<.87)],(4,82))
    for fraction in (.22,.36,.48,.60):
        mask=np.uint8(g<low+fraction*(high-low))
        groups=[]
        for x,y,w,h,n in cv2.connectedComponentsWithStats(mask)[2][1:]:
            if not .07*radius<h<.19*radius or w>h or n<.07*h*h:continue
            if not inside(np.array([x+w/2,y+h/2])/g.shape[::-1]):continue
            groups.append((x,y,w,h))
        for x,y,w,h in groups:
            similar=[(l,t,l+a,t+b)for l,t,a,b in groups if abs(t+b/2-y-h/2)<.24*h and .68<b/h<1.4 and abs(x-l)<2.6*h]
            row=sorted(similar)
            if not row or len(row)>4:continue
            if any(right[0]-left[2]>.45*h for left,right in zip(row,row[1:])):continue
            bb=(row[0][0],min(t[1]for t in row),row[-1][2],max(t[3] for t in row))
            if bb not in boxes:boxes.append(bb)
    # Thin leading strokes often disappear when a full word is normalized.
    # Vary optical width before OCR, never invent a numeric prefix.
    normal=cv2.erode(g,np.ones((2,2),np.uint8))
    bold=cv2.erode(g,np.ones((3,3),np.uint8))
    chips=[gray[max(0,t-pad):b+pad,max(0,l-pad):r+pad] for l,t,r,b in boxes
           for gray,pad in ((g,1),(g,2),(normal,2),(normal,4),(bold,3),(bold,5))]
    words=num.read(chips)
    for k,(l,t,r,b)in enumerate(boxes):
        votes={}
        for prediction in words[k*6:k*6+6]:
            if prediction and prediction[1]>.65:
                votes.setdefault(prediction[0],[]).append(prediction[1])
        for numeral,scores in votes.items():
            if len(scores)>=2 and max(scores)>.82:
                found.append((float(numeral),np.array([(l+r)/2,(t+b)/2]),max(scores)))
    marks=[]
    for val,p,conf in sorted(found,key=lambda x:-x[2]):
        ang=bearing(p-center);d=np.linalg.norm(p-center)/radius
        if not any(v==val and abs(a-ang)<5 for a,v,_,_ in marks):marks.append((ang,val,d,conf))
    return sorted(marks)

def ray(a,center,radius):
    # Bright needle on a dark face or warm-colored needle on a neutral face.
    g=cv2.cvtColor(a,6).astype('f')
    sat=a[:,:,2].astype('f')-a[:,:,0]
    theta=np.arange(-153,153,.25)
    direction=np.column_stack([np.sin(np.deg2rad(theta)),-np.cos(np.deg2rad(theta))])
    offsets=np.linspace(.21,.73,45)
    p=np.float32(center+direction[:,None,:]*radius*offsets[None,:,None])
    def at(channel):return cv2.remap(channel,p[:,:,0],p[:,:,1],cv2.INTER_LINEAR,borderMode=1)
    results=[]
    for image in (sat,g):
        m=at(image)
        contrast=m-np.maximum(np.roll(m,44,axis=0),np.roll(m,-44,axis=0))
        hits=(contrast>22)&(m>32)
        scores=(np.clip(contrast,0,90)*hits).mean(1)
        j=int(np.argmax(scores))
        if hits[j].mean()<.75 or scores[j]<32:continue
        if max(scores[abs(theta-theta[j])>8])>.78*scores[j]:continue
        results.append(theta[j])
    if not results or np.ptp(results)>5:return None
    return float(np.mean(results))

def fit(marks,axis):
    if axis is None or len(marks)<5:return None
    fits={}
    for (a,x,r,_),(b,y,s,_) in combinations(marks,2):
        if abs(x-y)<1e-8 or b-a<48 or abs(r-s)>.13:continue
        k=(y-x)/(b-a)
        support={}
        for d,v,m,c in marks:
            err=abs((v-x)/k+a-d)
            if abs(m-(r+s)/2)<.11 and err<4.5 and (v not in support or support[v][0]>err):
                support[v]=(err,d)
        agree=sorted((d,v)for v,(_,d) in support.items())
        if len(agree)<5:continue
        steps=np.diff([v for _,v in agree])
        if not np.all(steps*k>0):continue
        before=[t for t in agree if t[0]<axis]
        after=[t for t in agree if t[0]>=axis]
        if not before or not after:continue
        (l,lo),(u,hi)=max(before),min(after)
        if u-l>100 or lo==hi:continue
        value=lo+(hi-lo)*(axis-l)/(u-l)
        key=(l,u,lo,hi)
        if key not in fits or fits[key][0]<len(agree):
            fits[key]=(len(agree),value,agree)
    if not fits:return None
    best=max(x[0]for x in fits.values())
    chosen=[(k,v)for k,v in fits.items()if v[0]==best]
    if len(chosen)!=1:return None
    (l,u,lo,hi),(_,val,marks)=chosen[0]
    return val,marks,(lo,hi)
def analyze(tile,num):
    a=cv2.resize(tile,(520,round(520*tile.shape[0]/tile.shape[1])),interpolation=2)
    g=cv2.cvtColor(a,6)
    circles=cv2.HoughCircles(cv2.medianBlur(g,5),cv2.HOUGH_GRADIENT,1.3,110,param1=95,param2=60,minRadius=160,maxRadius=259)
    if circles is None:return
    for x,y,r in circles[0][:2]:
        center=np.array([x,y])
        if np.linalg.norm(center-np.array(g.shape[::-1])/2)>.17*r:continue
        hubs=cv2.HoughCircles(cv2.medianBlur(g,5),cv2.HOUGH_GRADIENT,1.1,12,param1=80,param2=20,minRadius=8,maxRadius=47)
        if hubs is not None:
            nearby=[c[:2]for c in hubs[0] if np.linalg.norm(c[:2]-center)<.045*r]
            if len(nearby)==1:center=nearby[0]
        shaft=ray(a,center,r)
        if shaft is None:continue
        for view in (g,255-g):
            marks=around(view,center,r,num)
            yield center,r,shaft,marks,fit(marks,shaft)

def eligible(prior):
    if prior.get('kind')!='pointer' or prior.get('status')!='candidate':return False
    if any(prior.get(k) for k in ('alarm','channels','target_face','active_range','value_bounds',
            'ambiguous_scale','scale_selection_uncertain','state','display_state','requested_quantity')):return False
    if prior.get('unit') not in (None,'','bar','MPa','kPa','psi','Pa'):return False
    return (prior.get('read_path')=='local_angular_bracket' and prior.get('estimate_only')
            and prior.get('multiplier',1)==1 and prior.get('value') is not None
            and len(prior.get('bbox') or [])==4 and len(prior.get('anchor_values') or [])==2
            and prior.get('geometry_method') in ('estimated_pose','visible_needle_and_hub'))

def review(reader,image,prior):
    if not eligible(prior) or reader._over_budget():return prior
    h,w=image.shape[:2]
    l,t,b,d=np.rint(np.clip(prior['bbox'],0,1)*[w,h,w,h]).astype(int)
    if d-t<100 or not .78<(b-l)/(d-t)<1.28:return prior
    optical=reader.optical_dial
    if optical is None:return prior
    candidates=[]
    for center,r,beta,marks,answer in analyze(image[t:d,l:b],optical.numeral):
        if reader._over_budget():return prior
        if answer is not None:candidates.append((center,r,beta,answer))
    if len(candidates)!=1:return prior
    center,r,beta,(value,agree,(low,high))=candidates[0]
    values=[v for a,v in agree]
    span=max(values)-min(values)
    if span<=0 or abs(value-prior['value'])<.05*span:return prior
    common=set(values).intersection(prior['anchor_values'])
    # Either an identified old anchor, or a clearly out-of-range estimate
    # corroborated by a dense scale and no verified engineering multiplier.
    outside=prior['value']<min(values)-span or prior['value']>max(values)+span
    if not common and not (outside and len(agree)>=6 and not prior.get('unit')):return prior
    if not outside and len(common)<2:return prior
    def xy(p):return ((np.array([l,t])+p*((b-l)/520))/[w,h]).tolist()
    end=center+.73*r*np.array([np.sin(np.deg2rad(beta)),-np.cos(np.deg2rad(beta))])
    result=dict(prior)
    for key in ('needle_body_evidence','local_scale_review','anchor_ocr_confidence','anchor_text',
                'instrument_type_score','instrument_type_source','confidence','reason'):
        result.pop(key,None)
    if not prior.get('unit'):
        result.update(instrument_type='pointer_unspecified',quantity=None)
    result.update(value=value,printed_value=value,anchor_values=[low,high],
                  observed_scale_interval=[min(values),max(values)],angular_fraction=(value-low)/(high-low),
                  pivot_xy_normalized=xy(center),tip_xy_normalized=xy(end),read_path='verified_round_arc_consensus',
                  geometry_method='radial_contrast_and_circle',scale_support=agree,measurements=[],
                  estimate_only=True,confidence_calibrated=False,acceptance_passed=False,alarm=None)
    return inspection_result(result)

def reversed_axis(reader,image,prior):
    """Reject an opposite tail vector only with a measured shaft and a corroborating arc."""
    evidence=prior.get('needle_body_evidence') or {}
    if (not eligible(prior) or not evidence.get('direction_reliable') or not evidence.get('axis_reliable')
            or prior.get('unit') or reader._over_budget()):return prior
    if not all(evidence.get(k) for k in ('origin_xy_normalized','tip_xy_normalized')):return prior
    if not prior.get('pivot_xy_normalized') or not prior.get('tip_xy_normalized'):return prior
    scale=np.array(image.shape[1::-1])
    base,tip=np.array([evidence['origin_xy_normalized'],evidence['tip_xy_normalized']])*scale
    old=(np.array(prior['tip_xy_normalized'])-prior['pivot_xy_normalized'])*scale
    norm=np.linalg.norm
    if norm(tip-base)<16 or (tip-base)@old>=-.65*norm(tip-base)*norm(old):return prior
    l,t,r,b=np.rint(np.clip(prior['bbox'],0,1)*np.tile(scale,2)).astype(int)
    if min(r-l,b-t)<100 or reader.optical_dial is None:return prior
    g=cv2.cvtColor(image[t:b,l:r],cv2.COLOR_BGR2GRAY)
    a,c=sorted(prior['anchor_values'])
    if c<=a:return prior
    candidates=[]
    for view in (g,255-g):
        if reader._over_budget():return prior
        groups=[[],[],[]]
        for text,score,box in label_chips(view,lambda p:True,reader.optical_dial.numeral):
            if score<.85:continue
            for seq,value in enumerate((a,(a+c)/2,c)):
                if abs(float(text)-value)<1e-6:
                    groups[seq].append(np.mean(box,axis=0)*g.shape[::-1]+[l,t])
        if not all(len(points)==1 for points in groups):continue
        points=np.array([p[0]for p in groups])
        matrix=np.diff(points,axis=0)
        if np.linalg.cond(matrix)>6:continue
        hub=.5*np.linalg.solve(matrix,np.diff(np.sum(points**2,axis=1)))
        radius=norm(points[1]-hub)
        if not (l<hub[0]<r and t<hub[1]<b and radius>30 and
                norm(base-hub)<.78*radius and .86*radius<norm(tip-hub)<1.55*radius):continue
        if (base-hub)@(tip-hub)<.95*norm(base-hub)*norm(tip-hub):continue
        offsets=np.unwrap(np.deg2rad([bearing(p-hub) for p in points]))
        delta=np.diff(offsets)
        if not (.80<delta[0]/delta[1]<1.25 and .35<abs(delta[1])<1.6):continue
        axis=np.arctan2(np.sin(np.deg2rad(bearing(tip-hub))-offsets[1]),
                        np.cos(np.deg2rad(bearing(tip-hub))-offsets[1]))
        half=0 if axis*delta[0]<0 else 1
        frac=axis/delta[half]+(1-half)
        if not 0<=frac<=1:continue
        low=a+half*(c-a)/2
        value=low+frac*(c-a)/2
        candidates.append((hub,value,frac,low))
    if len(candidates)!=1 or reader._over_budget():return prior
    hub,value,frac,low=candidates[0]
    result=dict(prior)
    for key in ('anchor_ocr_confidence','anchor_text','local_scale_review','confidence'):
        result.pop(key,None)
    result.update(value=value,printed_value=value,anchor_values=[low,low+(c-a)/2],angular_fraction=frac,
                  pivot_xy_normalized=(hub/scale).tolist(),tip_xy_normalized=(tip/scale).tolist(),
                  geometry_method='visible_shaft_and_three_labels',read_path='corroborated_short_arc',
                  measurements=[],estimate_only=True,confidence_calibrated=False,acceptance_passed=False,alarm=None)
    return inspection_result(result)
