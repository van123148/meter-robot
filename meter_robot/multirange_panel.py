"""Read a registered multi-terminal face from one frame, including its selected range."""
from pathlib import Path

import cv2
import numpy as np

from .fast_match import DescriptorBank


# Coordinates on two rectified, separately photographed calibration plates. Each point
# is a numbered major stroke on the outer ring. Both inner rings have the same travel.
PROFILES = {
    'v': ('V', (30, 10, 3, 1, .3), ((93,340),(151,295),(222,267),(299,257),(377,268),(447,298),(505,343)), (299,538)),
    'ua': ('µA', (3000,1000,300,100,30), ((89,350),(151,306),(224,281),(303,274),(380,281),(449,307),(508,351)), (303,545)),
}
FACE = np.float32([[45,235],[545,235],[545,460],[45,460]])
SIZE = (590,485)


def _red_mask(image):
    b,g,r = cv2.split(image.astype(np.int16))
    return (r > 59) & (r > 1.36*g+8) & (r > 1.23*b+5)


def _faces(image):
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    h,w = gray.shape
    kept = []
    for level in (95,135,175,75,115,155,195,215):
        binary = cv2.threshold(gray,level,255,cv2.THRESH_BINARY)[1]
        for c in cv2.findContours(binary,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(c)
            if not max(1700,.009*w*h) < area < .92*w*h:
                continue
            hull = cv2.convexHull(c)
            perimeter = cv2.arcLength(hull,True)
            for eps in (.012,.022,.035,.052):
                points = cv2.approxPolyDP(hull,eps*perimeter,True).reshape(-1,2)
                if len(points)==4:
                    break
            if len(points)!=4 or area < .80*cv2.contourArea(points):
                continue
            s = points.sum(axis=1)
            d = points[:,0]-points[:,1]
            q = points[[s.argmin(),d.argmax(),s.argmax(),d.argmin()]]
            side = np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1)
            if side.min()<20 or not 1.24 < (side[0]+side[2])/(side[1]+side[3]) < 4.8:
                continue
            if abs(q[1,1]-q[0,1])>.45*side[0] or any(np.linalg.norm(q-other,axis=1).mean()<6 for other in kept):
                continue
            kept.append(q)
            yield np.float32(q)


def _ink(gray, region):
    x,y,X,Y=region
    crop=gray[y:Y,x:X].astype(np.float32)
    return cv2.resize(cv2.GaussianBlur(crop,(0,0),4.5)-crop,(32,24),interpolation=cv2.INTER_AREA)


def _match_print(gray, bank, sift):
    mask=np.zeros_like(gray)
    mask[185:482,20:570]=255
    keypoints,descriptors=sift.detectAndCompute(gray,mask)
    if descriptors is None or len(keypoints)<15:
        return None
    xy=np.float32([p.pt for p in keypoints])
    matches=[]
    for name,profile in bank.items():
        grouped=profile['dbank'].bank_to_query_knn2_ratio(descriptors,0.78)
        hit=grouped.get(0)
        if hit is None or len(hit[0])<11:
            continue
        q_idx,_,t_idx,_=hit
        ref=profile['xy'][q_idx].astype(np.float32,copy=False)
        live=xy[t_idx].astype(np.float32,copy=False)
        M,inliers=cv2.findHomography(live,ref,cv2.RANSAC,2.8,maxIters=1500)
        if M is None or inliers is None:
            continue
        support=ref[inliers.ravel().astype(bool)]
        if len(support)<10 or np.ptp(support[:,0])<165 or np.ptp(support[:,1])<48:
            continue
        corners=cv2.perspectiveTransform(FACE[None],M)[0]
        if not np.isfinite(corners).all() or np.max(np.linalg.norm(corners-FACE,axis=1))>120:
            continue
        registered=cv2.warpPerspective(gray,M,SIZE)
        clarity=[]
        for region,reference in zip(profile['regions'],profile['ink']):
            tile=_ink(registered,region)
            clarity.append(float(np.sum(reference*tile)/(np.linalg.norm(reference)*np.linalg.norm(tile)+1e-5)))
        # Similar housings may carry a decade-shifted scale. The endpoint ink and
        # at least one intermediate printed value must both agree with the plate.
        if clarity[0]<.54 or clarity[1]<.46 or max(clarity[2:])<.40:
            continue
        matches.append((len(support)*np.mean(clarity),name,M))
    return max(matches,key=lambda i:i[0]) if matches else None


def _socket(image, templates):
    """Fit the pitch of the six barrels. Find a uniquely protruding dark plug beside the red common."""
    g=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    red=_red_mask(image)
    dark=(g<76) & ~red
    # Projective foreshortening displaces the raised plugs relative to the flat print.
    # Fit the empty row directly in the current frame; the hand and crossing wires may
    # cover one socket, but four empty gaps and the red common still constrain the row.
    best=None
    for y in range(40,177,4):
        red_x=np.flatnonzero(red[y,457:])/1.0+457
        if len(red_x)<7:
            continue
        common=np.median(red_x)
        for pitch in range(82,112,2):
            centers=common-pitch*np.arange(5,0,-1)
            if centers[0]<9:
                continue
            x=centers.astype(int)
            gap=((centers+np.r_[centers[1:],common])/2).astype(int)
            # An empty cylinder is dark just below its open lip and exposed above.
            data=[]
            for dy in (-20,0,16):
                v=dark[y+dy]
                data.append(np.mean(v[x[:,None]+np.arange(-8,9)],axis=1))
            upper,at,below=data
            gap_dark=np.mean(dark[y+6,gap[:,None]+np.arange(-7,8)])
            quality=np.mean(np.sort(below)[1:])+np.mean(np.sort(at)[1:])-np.mean(np.sort(upper)[:4])-gap_dark
            if best is None or quality>best[0]:
                best=(quality,x,y,pitch,float(common))
    if best is None or best[0]<1.13:
        return None
    _,centers,y,pitch,common=best
    # Follow the cable out of the top surface; a wire passing behind a row casts
    # a short horizontal stroke and cannot support most samples along a rising ray.
    strengths=[]
    for x in centers:
        hits=[]
        for slope in np.linspace(-.65,.65,11):
            yy=np.arange(max(1,y-64),y-9,2)
            xx=np.rint(x+(yy-y)*slope).astype(int)
            cols=np.clip(xx[:,None]+np.arange(-6,7),0,g.shape[1]-1)
            hits.append(float(np.mean(dark[yy[:,None],cols])))
        strengths.append(max(hits))
    # A second cable can hang in front of an empty socket. Confirm the annular
    # metal lip is missing at the selected position and visible on its neighbours.
    empty=[]
    positions=[]
    for x in centers:
        left=max(0,x-49)
        top=max(0,y-19)
        roi=g[top:y+55,left:x+45]
        match=(-1,(int(x),y))
        for template in templates:
            response=cv2.matchTemplate(roi,template,cv2.TM_CCOEFF_NORMED)
            _,peak,_,xy=cv2.minMaxLoc(response)
            if peak>match[0]:
                match=(peak,(left+xy[0]+template.shape[1]//2,top+xy[1]+template.shape[0]//2))
        empty.append(match[0])
        positions.append(match[1])
    evidence=np.asarray(strengths)*.53 + (1-np.asarray(empty))
    order=np.argsort(evidence)
    first,second=order[-1],order[-2]
    others=[i for i in range(len(empty)) if i!=first]
    margin=evidence[first]-evidence[second]
    if strengths[first]<.47 or empty[first]>.60 or margin<.13 or np.median(np.asarray(empty)[others])<.55:
        return None
    # Interpolate the row at the occupied position; its own reflective lip is hidden.
    expected=[np.polyval(np.polyfit(others,[positions[i][j] for i in others],1),first) for j in (0,1)]
    return int(first),np.rint(expected).astype(int).tolist(),round(float(margin),3)


def _shaft(image, marks, pivot):
    points=np.array(marks,dtype=float)
    t=np.linspace(-.015,1.015,413)
    # The short interpolation intervals use the printed graduations and preserve the
    # perspective measured on the plate, even with a virtual pivot outside the frame.
    grid=np.linspace(0,1,len(points))
    curve=np.column_stack([np.interp(t,grid,points[:,axis]) for axis in range(2)])
    depth=np.linspace(.16,.63,43)[:,None,None]
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype('f')
    green=image[:,:,1].astype('f')
    contrast=.45*gray+.55*green
    ink=cv2.GaussianBlur(contrast,(0,0),2.6)-contrast
    best=None
    for dx in (-10,0,10):
        for dy in (-10,5,20):
            tip=curve[None,:,:]+depth*(np.asarray(pivot)+[dx,dy]-curve[None,:,:])
            x,y=tip[:,:,0].astype('f'),tip[:,:,1].astype('f')
            sampled=cv2.remap(ink,x,y,cv2.INTER_LINEAR)
            valid=(y<453)& ~((x>259)&(x<342)&(y>352)&(y<421))
            sampled=np.where(valid,np.clip(sampled,-12,65),0)
            counts=valid.sum(0)
            scores=sampled.sum(0)/np.maximum(counts,1)
            scores[(counts<14)|(t<0)|(t>1)]=-100
            peak=int(np.argmax(scores));score=float(scores[peak])
            if best is None or score>best[0]:
                best=(score,peak,scores,curve[peak],tip[29,peak])
    score,j,profile,mark,inside=best
    alternative=np.max(profile[np.abs(t-t[j])>.045])
    if score<5.3 or score<1.27*max(1,float(alternative)):
        return None
    return float(t[j]),np.float32([inside,mark]),round(score,2)


class MultiRangePanel:
    def __init__(self, path):
        with np.load(Path(path),allow_pickle=False) as weights:
            self.bank={k:{field:weights[k+'_'+field] for field in ('xy','desc','regions','ink')} for k in PROFILES}
            self.holes=[cv2.resize(tile,(37,h)) for k in PROFILES for tile in weights[k+'_holes'] for h in (22,28,34)]
        for profile in self.bank.values():
            profile['desc']=profile['desc'].astype(np.float32)
            profile['dbank']=DescriptorBank(profile['desc'],np.zeros(len(profile['desc']),dtype=np.int32))
        self.sift=cv2.SIFT_create(nfeatures=850,contrastThreshold=.016)

    def read(self,image):
        h,w=image.shape[:2]
        scale=min(1,960/max(h,w))
        small=cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA) if scale<1 else image
        if min(small.shape[:2])<100 or _red_mask(small[::3,::3]).sum()<18:
            return None
        found=[]
        for q in _faces(small):
            H=cv2.getPerspectiveTransform(q/np.float32([small.shape[1]/w,small.shape[0]/h]),FACE)
            view=cv2.warpPerspective(image,H,SIZE)
            if _red_mask(view[8:180:3,451:589:3]).sum()<24:
                continue
            hit=_match_print(cv2.cvtColor(view,cv2.COLOR_BGR2GRAY),self.bank,self.sift)
            if hit is None:
                continue
            rank,name,align=hit
            H=align@H
            inverse=np.linalg.inv(H)
            corners=cv2.perspectiveTransform(FACE[None],inverse)[0]
            center=corners.mean(axis=0)
            if any(np.linalg.norm(center-p[0])<.18*np.linalg.norm(corners[1]-corners[0]) for p in found):
                continue
            view=cv2.warpPerspective(image,H,SIZE)
            unit,ranges,marks,pivot=PROFILES[name]
            selected=_socket(view,self.holes)
            shaft=_shaft(view,marks,pivot)
            def original(xy):
                return np.round(cv2.perspectiveTransform(np.float32([xy]),inverse)[0],1).tolist()
            lower=np.clip(corners.min(axis=0)/[w,h],0,1)
            upper=np.clip(corners.max(axis=0)/[w,h],0,1)
            result=dict(kind='pointer',status='unreadable',value=None,unit=unit,
                        bbox=[*lower.tolist(),*upper.tolist()],read_path='registered_range_terminal',
                        estimate_only=True,acceptance_passed=False,alarm=None)
            if shaft is not None:
                frac,line,strength=shaft
                live_line=original(line)
                result.update(needle_xy=live_line,tip_xy_normalized=(np.asarray(live_line[1])/[w,h]).tolist(),
                              needle_fraction=round(frac,5),shaft_contrast=strength)
            if selected is not None:
                index,plug,margin=selected
                span=ranges[index]
                result.update(observed_scale_interval=[0,span],active_range=span,range_socket_index=index+1,
                              range_source='matched_print_and_occupied_socket',range_socket_xy=original([plug])[0],socket_margin=margin)
            if shaft is None or selected is None:
                result['reason']='range_socket_not_visible' if selected is None else 'shaft_not_resolved'
            else:
                result.update(status='candidate',value=round(span*frac,5))
            found.append((center,result))
        return found[0][1] if len(found)==1 else None
