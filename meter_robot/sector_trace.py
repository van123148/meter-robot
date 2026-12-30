"""Register printed scale marks and counter outlines; measure the current photograph's needle."""
import cv2
import numpy as np
from .fast_match import DescriptorBank, frame_cache, image_digest
from .sector_ray import sweep_sector
from .sector_stroke import find_stroke
from .sector_ticks import refine_graduations


def view(image):
    gray=cv2.cvtColor(cv2.resize(image,(384,384),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(gray)


def align_features(gray,sift):
    points,desc=sift.detectAndCompute(gray,None)
    xy=np.array([p.pt for p in points],np.float32).reshape(-1,2)
    return xy,desc


def print_agreement(ref,target,points):
    """Allow small registration translations; exclude textureless patches."""
    scores=[]
    for x,y in np.rint(points).astype(int):
        if min(x,y)<15 or max(x,y)>368:continue
        p=ref[y-8:y+9,x-8:x+9]
        q=target[y-12:y+13,x-12:x+13]
        if p.std()<10 or q.std()<8:continue
        scores.append(float(cv2.matchTemplate(q,p,cv2.TM_CCOEFF_NORMED).max()))
    return np.median(scores) if len(scores)>=2 else 0.

def scales_agree(first,second):
    """Require shared physical marks with equal engineering values on the same print."""
    distances=np.linalg.norm(first[:,None,1:]-second[None,:,1:],axis=2)
    local=np.median(np.linalg.norm(np.diff(first[:,1:],axis=0),axis=1))
    pairs=np.where(distances<min(.05,.37*local))
    return len(pairs[0])>=2 and np.allclose(first[pairs[0],0],second[pairs[1],0])


class TracedSector:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as archive:
            self.data={k:archive[k] for k in archive.files}
        self.sift=cv2.SIFT_create(nfeatures=500)
        self.bank=DescriptorBank(self.data['desc'],self.data['owners'])

    def candidates(self,image,*,with_transform=False):
        cache=frame_cache()
        cache_key=None
        if cache is not None and isinstance(image,np.ndarray):
            cache_key=('traced_sector_cands',id(self),image_digest(image),bool(with_transform))
            if cache_key in cache:
                return cache[cache_key]
        gray=view(image);xy,desc=align_features(gray,self.sift)
        if desc is None or len(desc)<12:
            if cache is not None and cache_key is not None:cache[cache_key]=[]
            return []
        d=self.data
        votes=self.bank.vote_owners(desc,len(d['images']),k=3,use_top=2,dist_thresh=260.0)
        result=[]
        for idx in np.argsort(votes)[-9:][::-1]:
            if votes[idx]<6:continue
            li,ti,_=self.bank.owner_to_query_knn2_ratio(idx,desc,0.74)
            if len(li)<10:continue
            g_pos=self.bank.owner_global_idx[int(idx)]
            old=d['xy'][g_pos[li]]
            new=xy[ti]
            H,inlier=cv2.findHomography(old,new,cv2.RANSAC,2.4)
            if H is None or inlier.sum()<10 or inlier.mean()<.52:continue
            if cv2.contourArea(cv2.convexHull(old[inlier.ravel()>0]))<384**2*.048:continue
            def project(pts):
                return cv2.perspectiveTransform(np.asarray(pts,np.float32)[None],H)[0]
            anchors=d['anchors'][idx];anchors=anchors[np.isfinite(anchors[:,0])]
            current=project(anchors[:,1:3])
            if not np.isfinite(current).all() or min(np.linalg.norm(np.diff(current,axis=0),axis=1))<6:continue
            inside=np.all((current>1)&(current<383),axis=1)
            if inside.sum()<3:continue
            aligned=cv2.warpPerspective(gray,H,(384,384),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            ink=print_agreement(d['images'][idx],aligned,anchors[inside,3:])
            if ink<.56:continue
            unit=d['unit_box'][idx]
            unit_ok=False
            projected_unit=None
            if np.isfinite(unit).all():
                left,top,right,bottom=np.rint(unit).astype(int).clip(0,383)
                frame=project([[left,top],[right,top],[right,bottom],[left,bottom]])
                projected_unit=frame/384
                tpl=d['images'][idx,top:bottom,left:right]
                pad=3
                if (np.all((frame>1)&(frame<383)) and left>=pad and top>=pad and right+pad<384 and bottom+pad<384 and min(tpl.shape)>=3 and tpl.std()>7):
                    crop=aligned[top-pad:bottom+pad,left-pad:right+pad]
                    unit_ok=float(cv2.matchTemplate(crop,tpl,cv2.TM_CCOEFF_NORMED).max())>.52
            counter=d['counter'][idx]
            hull=project(counter)/384 if np.isfinite(counter).all() else None
            curr=np.column_stack((anchors[inside,0],current[inside]/384))
            match=(float(inlier.sum())*ink**2,curr,hull,unit_ok,int(inlier.sum()),float(ink),int(idx),projected_unit)
            result.append((*match,H) if with_transform else match)
        ranked=sorted(result,key=lambda r:-r[0])
        if cache is not None and cache_key is not None:cache[cache_key]=ranked
        return ranked

    def read(self,image,candidates=None,shaft_reader=None):
        if candidates is None:candidates=self.candidates(image)
        if not candidates:return None
        peak,anchors,polygon,unit_ok,n,ink,idx,unit_box=candidates[0]
        if not any(c[3] and c[0]>=.4*peak and scales_agree(anchors,c[1]) for c in candidates):return None
        # Matching numbers printed next to the same physical marks must agree
        # across plausible templates, even when either endpoint is cropped.
        for score,other,_,_,_,_,_,_ in candidates[1:]:
            if score<.7*peak:break
            distance=np.linalg.norm(other[:,None,1:]-anchors[None,:,1:],axis=2)
            pairs=np.where(distance<.027)
            if len(pairs[0])>=2 and np.any(other[pairs[0],0]!=anchors[pairs[1],0]):return None
        signal=sweep_sector(image,anchors,counter_polygon=polygon,unit_polygon=unit_box)
        stroke=find_stroke(image,anchors,(polygon,unit_box))
        span=np.ptp(anchors[:,0])
        if stroke is not None and (signal is None or abs(stroke['value']-signal['value'])<=.03*span):
            signal=dict(stroke,method='traced_sector_print_and_stroke')
        else:
            shaft=shaft_reader(image,anchors) if shaft_reader else None
            if shaft is None:return None
            supporting=[candidate for candidate in (signal,stroke) if candidate is not None]
            if supporting and all(abs(c['value']-shaft['value'])>.03*span for c in supporting):
                return None
            signal=dict(shaft,method='registered_sector_trained_shaft')
        evidence=refine_graduations(image,anchors,signal,minor_step=self.data['minor_step'][idx] if 'minor_step' in self.data else None)
        if 'adjacent_marks' in evidence:
            signal=dict(signal,adjacent_marks=evidence['adjacent_marks'],graduation_signal=evidence['graduation_signal'])
        if signal.get("method")=="registered_sector_trained_shaft" and "minor_step" in self.data:
            from .fast_match import over_deadline
            from .sector_fine import observe
            if not over_deadline():
                measured=observe(image,anchors*np.array([1.,*image.shape[1::-1]]),
                                  signal["value"],self.data["minor_step"][idx])
                if measured and not over_deadline():
                    signal=dict(signal,base=measured["base"],tip=measured["tip"],value=measured["value"],
                                adjacent_marks=measured["support"]["ticks"],
                                local_stroke_fit=measured["support"])
        return signal,anchors,n,ink
