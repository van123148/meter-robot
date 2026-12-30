"""Read a bounded strip of small tick cells independently of a detected pivot."""
import cv2
import numpy as np
from scipy.spatial import cKDTree


def _chains(cnt):
    # Neighboring cells have similar spacing, area, style, and turn gradually.
    if len(cnt)<10:return
    p=cnt[:,:2];w=cnt[:,2];h=cnt[:,3]
    dist,idx=cKDTree(p).query(p,k=4)
    connected=[[]for _ in p]
    for i,ns in enumerate(idx):
        for j in ns[1:]:
            if not (.62<w[j]/w[i]<1.63 and .61<h[j]/h[i]<1.62):continue
            delta=p[j]-p[i]
            d=np.linalg.norm(delta)
            if .95*w[i]<d<2.85*w[i] and d<1.65*h[i] and i in idx[j]:
                connected[i].append(j)
    for i,links in enumerate(connected):
        if len(links)!=1:continue
        seq=[i,links[0]]
        while len(seq)<130:
            a,b=seq[-2:];v=p[b]-p[a]
            options=[]
            for c in connected[b]:
                if c in seq:continue
                z=p[c]-p[b]
                if np.dot(v,z)<.86*np.linalg.norm(v)*np.linalg.norm(z):continue
                options.append((np.linalg.norm(z-v)/np.linalg.norm(v),c))
            if not options:break
            err,c=min(options)
            if err>.58:break
            seq.append(c)
        if len(seq)>=9 and p[i,0]<p[seq[-1],0]:yield cnt[seq]


def arcs(image):
    scale=min(2.6,1450/max(image.shape[:2]))
    gray=cv2.cvtColor(cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC),6)
    result=[]
    for off in (-12,-4,1,7,15,30):
        binary=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,35,off)
        for polarity in (binary,255-binary):
            cnts=cv2.findContours(polarity,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
            cells=[]
            for c in cnts:
                area=cv2.contourArea(c)
                if area<7 or area>5000:continue
                center,size,angle=cv2.minAreaRect(c)
                a,b=sorted(size)
                if a<1.6 or not 1.05<b/a<6 or area<.64*a*b:continue
                cells.append((*center,a,b))
            if len(cells)>2400:continue
            for seq in _chains(np.array(cells)/scale):
                p=seq[:,:2]
                cen=p.mean(0)
                q=p-cen
                delta=np.linalg.lstsq(2*q,(q*q).sum(1),rcond=None)[0]
                center=cen+delta
                radius=np.linalg.norm(p-center,axis=1)
                r=radius.mean()
                pitch=np.linalg.norm(np.diff(p,axis=0),axis=1)
                angle=pitch.sum()/r
                if (r<28 or radius.std()>.14*pitch.mean() or pitch.std()>.20*pitch.mean()
                        or not .38<angle<2.7 or delta[1]<.55*r):continue
                result.append((len(seq),center,r,seq))
    return sorted(result,key=lambda x:-x[0])


def unwrap(image,arc):
    n,center,radius,seq=arc
    d=seq[:,:2]-center
    angle=np.unwrap(np.arctan2(d[:,0],-d[:,1]))
    pitch=np.median(np.diff(angle))
    if pitch<=0:return
    # Keep half cells at both endpoints. Reference positions are true adjacent
    # tick boundaries, independent of the endpoints of the printed scale.
    edges=np.r_[angle[0]-pitch*.5,(angle[:-1]+angle[1:])*.5,angle[-1]+pitch*.5]
    angles=np.arange(edges[0]-.13,edges[-1]+.13,1/400)
    rr=np.arange(530,85,-1)/400.
    xy=center+radius*rr[:,None,None]*np.stack([np.sin(angles),-np.cos(angles)],1)
    strip=cv2.remap(image,xy.astype('float32'),None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    return strip,angles,edges,seq[:,3].mean()/radius


def words(strip,angles,edges,cell_height):
    gray=cv2.cvtColor(strip,6)
    floor=int(round(130-200*cell_height))
    result=[]
    for limit,cut in ((6,20),(12,17),(17,14),(9,18)):
        g=gray[max(0,floor-70):floor-cut]
        mask=cv2.adaptiveThreshold(g,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,33,limit)
        boxes=cv2.connectedComponentsWithStats(mask,8)[2][1:]
        picks=[]
        for x,y,w,h,count in boxes:
            if count>=9 and 4<=h<49 and w<=64 and y>1 and x>1:picks.append((x,y,x+w,y+h))
        picks.sort()
        pool=[]
        for x,y,r,b in picks:
            if pool and x<=pool[-1][2]+11 and min(b,pool[-1][3])-max(y,pool[-1][1])>=1:
                X,Y,R,B=pool.pop()
                x,y,r,b=min(X,x),min(Y,y),max(R,r),max(B,b)
            pool.append((x,y,r,b))
        for x,y,r,b in pool:
            if not 11<=b-y<=47 or r-x>75 or b<g.shape[0]-32:continue
            xm=(x+r)*.5
            ix=int(np.argmin(abs((edges-angles[0])*400-xm)))
            if abs((edges[ix]-angles[0])*400-xm)>18:continue
            for pad in (2,):
                patch=g[max(0,y-pad):b+pad,max(0,x-pad):r+pad]
                if patch.std()<2:continue
                result.append((ix,xm,patch))
    return result


def shaft(strip,angles,edges):
    # Require the same thin radial ridge over three consecutive lengths of
    # shaft on the inside of the border, away from any printed graduation.
    gray=cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY).astype('f')
    mid=gray[166:226]
    peaks=[]
    for width in (6,10):
        contrast=np.minimum(np.roll(mid,width,1),np.roll(mid,-width,1))-mid
        parts=contrast.reshape(3,20,-1).mean(axis=1)
        score=.65*parts.min(0)+.35*parts.mean(0)
        score[(angles<edges[0])|(angles>edges[-1])]=0
        best=int(score.argmax())
        rival=score[np.abs(angles-angles[best])>.08].max(initial=0)
        if score[best]<6 or score[best]<1.65*rival or min(parts[:,best])<4:return
        peaks.append(best)
    if abs(peaks[0]-peaks[1])>4:return
    angle=float(np.mean(angles[peaks]))
    return angle,float(np.interp(angle,edges,np.arange(len(edges))))


def _leading_point(patch):
    # Resolve an OCR minus/dot ambiguity only for a compact, low component.
    b=cv2.threshold(patch,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
    t=cv2.connectedComponentsWithStats(b)[2][1:]
    if len(t)<2:return
    i=int(np.argmax(t[:,4]));x,y,w,h,count=t[i]
    for u,v,a,d,s in t:
        if (u+a<=x and v+d*.5>y+.63*h and .58<a/d<1.6 and
                .12*h<=max(a,d)<.52*h and s>=5):
            return patch[:,max(x-1,0):]


def calibration(strip,angles,edges,cell_height,numeral):
    from collections import defaultdict
    labels=words(strip,angles,edges,cell_height)
    if len(labels)<3:return
    chips=[];points=[]
    for idx,x,chip in labels:
        digit=_leading_point(chip)
        chips.append(chip if digit is None else digit)
        points.append(digit is not None)
    votes=defaultdict(list)
    for (i,x,_),dot,rec in zip(labels,points,numeral.read(chips)):
        if not rec:continue
        text,confidence=rec
        if confidence<.67 or text.startswith('-'):continue
        if dot and text.isdigit():text='.'+text
        if not text.replace('.', '', 1).isdigit():continue
        votes[i,float(text)].append(confidence)
    marks=[(i,v) for (i,v),s in votes.items() if len(s)>=2 and max(s)>.78]
    # Fit a linear calibration only where three independently printed values
    # agree in actual cells. In particular, never extrapolate to an absent 0.
    fits={}
    for i,v in marks:
        for j,u in marks:
            if j-i<5 or u<=v:continue
            slope=(u-v)/(j-i)
            agreed=tuple(sorted((x,y) for x,y in marks if abs((y-v)/slope+i-x)<.26))
            if len(agreed)>=3:fits[agreed]=len(agreed)
    if not fits:return
    best=max(fits,key=fits.get)
    if any(other!=best and len(other)==len(best) for other in fits):return
    # Contradictory high-confidence printed decimals or a second scale veto.
    lo,first=best[0];hi,last=best[-1]
    slope=(last-first)/(hi-lo)
    for (i,v),s in votes.items():
        if (i,v) in best or max(s)<=.94 or len(s)<2:continue
        # A lost leading decimal is plausible only with other printed
        # sub-unit labels and an independent endpoint in the same sequence.
        if (len(best)>=4 and sum(0<b<1 for a,b in best)>=2 and
                lo<i<hi and 1<=v<=9 and abs((v/10-first)/slope+lo-i)<=1.05):
            continue
        return
    return best


def _unit(image,center,radius,angle):
    from .unit_glyph import isolated_glyph
    mat=cv2.getRotationMatrix2D(tuple(center),angle*180/np.pi,260/radius)
    mat[:,2]+=[300,360]-center
    tile=cv2.warpAffine(image,mat,(600,440))
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    glyph=isolated_glyph(gray,[])
    if glyph and glyph[1]>.78 and .35<glyph[2][0]<.65 and .27<glyph[2][1]<.62:
        return glyph[0]


def _read(image,arc,numeral):
    n,c,r,seq=arc
    if n<15:return
    band=unwrap(image,arc)
    if band is None:return
    strip,angles,edges,h=band
    if not .015<h<.18 or np.min(np.diff(edges))<.005:return
    found=shaft(strip,angles,edges)
    if found is None:return
    theta,needle=found
    marks=calibration(strip,angles,edges,h,numeral)
    if not marks:return
    for (left,a),(right,b) in zip(marks,marks[1:]):
        if left<=needle<=right:break
    else:return
    i=max(left,min(right-1,int(np.floor(needle))))
    step=(b-a)/(right-left)
    value=a+(needle-left)*step
    unit=_unit(image,c,r,float(edges.mean()))
    size=np.array(image.shape[1::-1])
    def xy(angle,ratio=1.):
        return (c+r*ratio*np.array([np.sin(angle),-np.cos(angle)]))/size
    bbox=np.r_[np.minimum(seq[:,:2].min(0),c)-.22*r,np.maximum(seq[:,:2].max(0),c)+.12*r]
    return dict(kind='pointer',status='candidate',value=value,unit=unit,
        bbox=(bbox/np.tile(size,2)).clip(0,1).tolist(),read_path='verified_closed_tick_strip',
        printed_marks=[[idx,v] for idx,v in marks],anchor_values=[a,b],
        adjacent_tick_values=[a+(i-left)*step,a+(i-left+1)*step],
        tick_xy_normalized=[xy(edges[i]).tolist(),xy(edges[i+1]).tolist()],
        pivot_xy_normalized=(c/size).tolist(),tip_xy_normalized=xy(theta,.91).tolist(),
        observed_scale_interval=[marks[0][1],marks[-1][1]],fraction_between_ticks=needle-i,
        estimate_only=True,alarm=None,acceptance_passed=False)


def review(image,prior,numeral):
    if (prior.get('kind')!='pointer' or prior.get('status')!='unreadable' or prior.get('value') is not None or
        prior.get('reason')=='multiple_dials' or numeral is None or
        any(prior.get(k) for k in ('channels','measurements','target_face','display_state','active_range',
                                    'active_terminal','ambiguous_scale','scale_selection_uncertain'))):
        return prior
    candidates=[arc for arc in arcs(image) if arc[0]>=15]
    if not candidates:return prior
    _,center,r,_=candidates[0]
    if any(np.linalg.norm(c-center)>.23*r for _,c,_,_ in candidates[1:]):return prior
    results=[]
    for arc in candidates[:3]:
        hit=_read(image,arc,numeral)
        if hit:results.append(hit)
    if not results:return prior
    best=results[0]
    step=np.ptp(best['adjacent_tick_values'])
    if len({q['unit'] for q in results if q['unit']})>1:return prior
    units={q['unit'] for q in results if q.get('unit')}
    units.update(prior[k] for k in ('unit','observed_unit') if prior.get(k))
    if len(units)>1:return prior
    # Reuse a face legend only if the recovered tick strip is completely
    # inside the one face where the upstream OCR could have seen it.
    faces=(prior.get('localization') or {}).get('face_boxes') or []
    if len(faces)>1:return prior
    if (not best.get('unit') and prior.get('observed_unit') and len(faces)==1
            and prior.get('instrument_type_source')=='printed_legend'):
        l,t,r,b=faces[0]
        xy=candidates[0][3][:,:2]/image.shape[1::-1]
        if np.all((xy>=[l,t]) & (xy<=[r,b])):
            best=dict(best,unit=prior['observed_unit'],unit_source='single_face_printed_legend')
    if any(abs(q['value']-best['value'])>.55*step for q in results):return prior
    return dict(best,classification=prior.get('classification'),original_refusal=prior.get('reason'))
