"""Register the dial face, then verify the printed range, unit and current needle."""
import cv2
import numpy as np

from .fast_match import DescriptorBank, frame_cache, image_digest
from .sector_stroke import find_stroke
from .sector_ticks import graduated_arc
from .sector_ray import sweep_sector


def band_shaft(photo, marks, values, pivot):
    """Find the dark ridge of a broad electrical pointer, allowing its edges to taper into the tip."""
    gray=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY)
    segments=cv2.createLineSegmentDetector().detect(gray)[0]
    if segments is None:return None
    curve=graduated_arc(marks,75);curve_values=np.interp(np.arange(len(curve))/75,np.arange(len(values)),values)
    span=np.linalg.norm(marks[-1]-marks[0])
    if not np.isfinite(pivot).all():
        mean=marks.mean(0);a=marks-mean
        pivot=mean+np.linalg.lstsq(np.c_[2*a,np.ones(len(a))],np.sum(a*a,axis=1),rcond=None)[0][:2]
    candidates=[]
    for endpoints in segments[:,0].reshape(-1,2,2):
        p,q=endpoints;length=np.linalg.norm(q-p)
        if length<.15*span:continue
        if np.linalg.norm(p-pivot)>np.linalg.norm(q-pivot):p,q=q,p
        u=(q-p)/length;n=np.array([-u[1],u[0]])
        if abs((pivot-p)@n)>.16*span:continue
        positions=p+np.linspace(.13,.88,25)[:,None]*(q-p)
        offsets=np.arange(-10,11)
        grid=(positions[:,None]+offsets[:,None]*n).astype('f')
        vals=cv2.remap(gray,grid[:,:,0],grid[:,:,1],cv2.INTER_LINEAR).astype('f')
        background=np.minimum(vals[:,:3].mean(1),vals[:,-3:].mean(1))
        ink=np.maximum(0,background[:,None]-vals)
        if np.median(ink.max(1))<13:continue
        ink[ink<.45*ink.max(1,keepdims=True)]=0
        good=ink.max(1)>9
        if good.sum()<15:continue
        weight=ink[good];shifts=(weight@offsets)/np.maximum(weight.sum(1),1)
        if np.ptp(np.quantile(shifts,[.1,.9]))>7:continue
        centres=positions[good]+shifts[:,None]*n
        centre=centres.mean(0);_,_,axes=np.linalg.svd(centres-centre,full_matrices=False)
        u=axes[0] if axes[0]@(q-p)>0 else -axes[0]
        side=np.array([-u[1],u[0]])
        dist=(curve-centre)@side
        hits=np.where(dist[:-1]*dist[1:]<=0)[0]
        for k in hits:
            t=abs(dist[k])/(abs(dist[k])+abs(dist[k+1])+1e-6)
            tip=curve[k]*(1-t)+curve[k+1]*t
            if np.linalg.norm(tip-q)>.22*span or np.linalg.norm(tip-p)<.18*span or (tip-centre)@u<0:continue
            value=curve_values[k]*(1-t)+curve_values[k+1]*t
            score=float(np.median(weight.max(1))*min(1.,length/(.58*span)))
            result=dict(value=float(value),tip=(tip/400).tolist(),base=(p/400).tolist(),line_signal=score)
            candidates.append((score,result))
    if not candidates:return None
    candidates.sort(key=lambda a:-a[0]);strength,best=candidates[0]
    if any(s>.60*strength and abs(r['value']-best['value'])>.035*np.ptp(values) for s,r in candidates[1:]):return None
    return best


def normalized(image, size):
    gray=cv2.cvtColor(cv2.resize(image,size,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(2.,(6,6)).apply(gray)


def features(gray, sift):
    points,descriptors=sift.detectAndCompute(gray,None)
    return np.array([p.pt for p in points],np.float32).reshape(-1,2),descriptors


def patch_score(ref, current, box, pad=4):
    l,t,r,b=np.rint(box).astype(int)
    if min(l,t)<pad or max(r,b)>400-pad or min(r-l,b-t)<4:return 0.
    ref=ref[t:b,l:r]
    if ref.std()<9:return 0.
    obs=current[t-pad:b+pad,l-pad:r+pad]
    if obs.std()<9:return 0.
    return float(cv2.matchTemplate(obs,ref,cv2.TM_CCOEFF_NORMED).max())


def ink_all_rows(ref, current, box):
    """Check both printed halves when overall unit agreement is marginal."""
    l,t,r,b=box
    if b-t<12:return False
    mid=.5*(t+b)
    return min(patch_score(ref,current,[l,t,r,mid+1],4),
               patch_score(ref,current,[l,mid-1,r,b],4))>.58


class ElectricalRegistration:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as data:
            self.d={k:data[k] for k in data.files}
        self.sift=cv2.SIFT_create(nfeatures=1250,contrastThreshold=.019)
        self.bank=DescriptorBank(self.d['desc'],self.d['owner'])
        self._key_to_idx={str(k):i for i,k in enumerate(self.d['keys'])}

    def candidates(self, image, omit=()):
        cache=frame_cache()
        cache_key=None
        if cache is not None and isinstance(image,np.ndarray):
            cache_key=('elec_reg_cands',id(self),image_digest(image),tuple(sorted(str(o) for o in omit)))
            if cache_key in cache:
                return cache[cache_key]
        h,w=image.shape[:2];scale=min(2.,940/max(w,h))
        size=np.maximum(1,np.rint(np.array([w,h])*scale)).astype(int)
        gray=normalized(image,tuple(size))
        xy,desc=features(gray,self.sift)
        if desc is None or len(desc)<12:
            if cache is not None and cache_key is not None:cache[cache_key]=[]
            return []
        d=self.d
        candidates=[]
        omit_idx={self._key_to_idx[str(o)] for o in omit if str(o) in self._key_to_idx}
        grouped=self.bank.bank_to_query_knn2_ratio(desc,0.86,omit_owners=omit_idx)
        for idx, (g_idx, l_idx, t_idx, dists) in grouped.items():
            if len(g_idx)<8:continue
            order=np.argsort(dists)
            unique_g=[];unique_t=[];seen_px=set()
            for k in order:
                ti=int(t_idx[k])
                pixel=(int(np.rint(xy[ti,0]/2)),int(np.rint(xy[ti,1]/2)))
                if pixel not in seen_px:
                    seen_px.add(pixel)
                    unique_g.append(int(g_idx[k]))
                    unique_t.append(ti)
            if len(unique_g)<8:continue
            old=d['xy'][unique_g];new=xy[unique_t]
            affine,inliers=cv2.estimateAffine2D(old,new,method=cv2.RANSAC,ransacReprojThreshold=4.2,maxIters=3500)
            if affine is None or inliers.sum()<6:continue
            H=np.vstack((affine,[0,0,1]))
            if inliers.sum()>=11:
                subset=inliers.ravel()>0
                refined,_=cv2.findHomography(old[subset],new[subset],cv2.RANSAC,3.1)
                corners=np.float32([[[0,0],[399,0],[399,399],[0,399]]])
                if refined is not None and np.max(abs(cv2.perspectiveTransform(corners,H)-cv2.perspectiveTransform(corners,refined)))<23:H=refined
            hull=cv2.convexHull(old[inliers.ravel()>0])
            if cv2.contourArea(hull)<400**2*.041:continue
            def project(p):
                return cv2.perspectiveTransform(np.asarray(p,np.float32)[None],H)[0]
            bounds=project([[0,0],[399,0],[399,399],[0,399]])
            if not np.isfinite(bounds).all() or not cv2.isContourConvex(bounds):continue
            area=abs(cv2.contourArea(bounds))
            if area<32**2 or area>gray.size*2.8:continue
            sides=np.linalg.norm(bounds-np.roll(bounds,1,axis=0),axis=1)
            if min(sides)<32 or max(sides)>9*min(sides):continue
            view=cv2.warpPerspective(gray,H,(400,400),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            mask=np.isfinite(d['values'][idx]);marks=d['marks'][idx][mask];values=d['values'][idx][mask]
            label=d['numerals'][idx][mask];unit_box=d['unit_box'][idx]
            points=project(marks);visible=np.all((points>0)&(points<size),axis=1)
            unit_points=project([unit_box[:2],unit_box[2:]])
            if visible.sum()<3 or not np.all((unit_points>0)&(unit_points<size)):continue
            score_unit=patch_score(d['print'][idx],view,unit_box,4)
            if score_unit<.51:continue
            # Verify individual physical legends where manually annotated. For
            # older development frames use a larger patch spanning tick and label.
            scores=[]
            for xy_target,xy_tick in zip(label[visible],marks[visible]):
                p=xy_target if np.isfinite(xy_target).all() else xy_tick
                half=[13,11] if np.isfinite(xy_target).all() else [20,18]
                scores.append(patch_score(d['print'][idx],view,[*(p-half),*(p+half)],4))
            score_ink=float(np.median(scores))
            if score_ink<.60 or sum(s>.50 for s in scores)<3:continue
            matrix=np.diag([w/size[0],h/size[1],1])@H
            detailed=d['detailed'][idx];detailed=detailed[np.isfinite(detailed[:,0])]
            output=dict(quality=float(inliers.sum())*score_ink*score_unit,template=str(d['keys'][idx]),
                        unit=str(d['units'][idx]),unit_score=score_unit,ink_score=score_ink,
                        H=matrix,calibration=marks,detailed=detailed,observed=visible,values=values,pivot=d['pivot'][idx],unit_box=unit_box,
                        bounds=bounds/size,support=int(inliers.sum()),
                        unit_complete=bool(score_unit>=.55 or ink_all_rows(d['print'][idx],view,unit_box)))
            candidates.append(output)
        ranked=sorted(candidates,key=lambda c:-c['quality'])
        if cache is not None and cache_key is not None:cache[cache_key]=ranked
        return ranked

    def measure(self,image,current):
        H=current['H'];marks=current['calibration'];values=current['values']
        # Rectify the whole physical face so the graduations retain their true curve.
        photo=cv2.warpPerspective(image,H,(400,400),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        anchors=np.column_stack([values,marks/400])
        if current['unit']=='mA':
            l,t,r,b=current['unit_box']/400
            unit=np.array([[l,t],[r,t],[r,b],[l,b]])
            line=find_stroke(photo,anchors,(unit,))
            swept=sweep_sector(photo,anchors,unit_polygon=unit)
            if swept and line and abs(line['value']-swept['value'])>.03*np.ptp(values):return None
            shaft=line or swept
            if swept and line:
                # The broad optical ray integrates an entire shaft; the edge
                # fit gets less reliable when only a short low-contrast edge exists.
                optical_weight=np.clip(line['line_signal']/(line['line_signal']+3),.25,.75)
                shaft=dict(line,value=float(optical_weight*line['value']+(1-optical_weight)*swept['value']))
            if shaft is not None and line is None:
                if not np.isclose(shaft['value'],values[[0,-1]],atol=.009*np.ptp(values)).any():
                    return None
            if shaft is not None and (line is None or swept is None) and current['ink_score']<.75:
                return None
            if line and not swept and line['line_signal']<2 and current['ink_score']<.84:return None
            if line and line['line_signal']<2 and current['ink_score']<.80:return None
        else:
            shaft=band_shaft(photo,marks,values,current['pivot'])
            if shaft is None:shaft=find_stroke(photo,anchors)
            # Nonlinear quarter faces need local measured graduations beyond
            # their three or four endpoint legends.
            if len(current['detailed'])<len(marks)+2:return None
        if shaft is None:return None
        tip=np.array(shaft['tip'])*400
        base=np.array(shaft['base'])*400
        details=current['detailed']
        if len(details)>len(marks):
            axis=tip-base
            coords=details[:,1:]-base
            signed=coords[:,0]*axis[1]-coords[:,1]*axis[0]
            crossings=np.flatnonzero(signed[:-1]*signed[1:]<=0)
            if len(crossings)==1:
                k=crossings[0];t=abs(signed[k])/(abs(signed[k])+abs(signed[k+1])+1e-8)
                # The two actually printed flanking marks bound non-uniform AC scales.
                shaft['value']=float(details[k,0]*(1-t)+details[k+1,0]*t)
        def project(p):
            return cv2.perspectiveTransform(np.asarray(p,np.float32)[None],H)[0]/np.array(image.shape[1::-1])
        pos=project([tip,base])
        return dict(value=shaft['value'],unit=current['unit'],values=values.tolist(),
                    tip=pos[0].tolist(),pivot=pos[1].tolist(),ink_score=current['ink_score'],
                    unit_score=current['unit_score'],line_signal=shaft['line_signal'],support=current['support'])

    def read(self,image,omit=()):
        return self._read(image,omit,False)

    def read_verified(self,image,omit=()):
        """Require two source photographs to independently recover the current reading."""
        return self._read(image,omit,True)

    def _read(self,image,omit,verified):
        found=[c for c in self.candidates(image,omit)
               if c['support']>=11 and c['unit_complete']]
        if not found:return None
        # At least one template must optically confirm each visible numeral and
        # the unit. Weak like-shaped faces must not replace a missing label.
        if found[0]['ink_score']<.60:return None
        outcomes=[]
        for c in found[:3]:
            if c['quality']<.50*found[0]['quality']:break
            if c['unit']!=found[0]['unit']:return None
            if c['ink_score']<max(.60,.90*found[0]['ink_score']):continue
            # Match engineering values at shared projected ticks. Partial
            # visibility can remove an endpoint without changing the dial's range.
            first=found[0]
            p=cv2.perspectiveTransform(c['calibration'][None].astype('f'),c['H'])[0]
            q=cv2.perspectiveTransform(first['calibration'][None].astype('f'),first['H'])[0]
            spacing=np.median(np.linalg.norm(np.diff(p,axis=0),axis=1))
            ix,jx=np.where(np.linalg.norm(p[:,None]-q,axis=2)<.28*spacing)
            if len(ix)<2:continue
            if np.any(c['values'][ix]!=first['values'][jx]):return None
            reading=self.measure(image,c)
            if reading is not None:outcomes.append((c['template'],reading))
        if not outcomes:return None
        span=np.ptp(outcomes[0][1]['values'])
        if np.ptp([r['value'] for _,r in outcomes])>.025*span:return None
        if verified:
            # Keep the best-supported result only when a second source confirms
            # it inside the application's precision requirement. A third source
            # outside the existing conflict limit has already caused rejection.
            agreeing={key for key,reading in outcomes if abs(reading['value']-outcomes[0][1]['value'])<=.02*span}
            if len(agreeing)<2:return None
            return dict(outcomes[0][1],supporting_calibrations=len(agreeing))
        return outcomes[0][1]
