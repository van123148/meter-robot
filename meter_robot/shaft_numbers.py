"""Read small numerals individually, then find the calibrated row crossed by the visible shaft."""
import cv2
import numpy as np

from .electrical_arc_text import loose_text_boxes,read_patches
from .electrical_bracket import cross,dot_value,intersect
from .electrical_needle import legend_unit,segments,read_print


def read_numerals(photo,axis,ocr):
    size=np.array(photo.shape[1::-1]);line=axis*size;L=np.linalg.norm(line[1]-line[0])
    h,w=photo.shape[:2];xy=[];values=[]
    gray=cv2.createCLAHE(2.,(7,7)).apply(photo[:,:,2])
    for angle in (0.,-24.,24.):
        mat=cv2.getRotationMatrix2D(tuple((size/2).tolist()),angle,1.)
        frame=cv2.warpAffine(gray,mat,(w,h),borderValue=246)
        inv=cv2.invertAffineTransform(mat);positions=[]
        for l,t,r,b in loose_text_boxes(frame):
            height=b-t;mid=np.array([(l+r)/2,(t+b)/2])@inv[:,:2].T+inv[:,2]
            near=np.min(np.linalg.norm(line-mid,axis=1))
            if not .024*L<height<.30*L or near>1.82*L:continue
            positions.append((near,(l,t,r,b)))
        boxes=[v[1] for v in sorted(positions)[:150]]
        for word,cf,(l,t,r,b) in read_patches(ocr,frame,boxes):
            if cf<.78:continue
            val=float(word.replace(',','.'));mid=np.array([(l+r)/2,(t+b)/2])@inv[:,:2].T+inv[:,2]
            hchar=b-t
            rect=np.array([[l,t],[r,t],[r,b],[l,b]])
            alternate=dot_value(frame,rect,word)
            if alternate is not None:val=alternate
            xy.append(mid);values.append((val,hchar,cf,angle))
    return xy,values


def numbered_row(xy,values,axis):
    if len(xy)<3:return []
    xy=np.array(xy);opts=[]
    for p,q in (axis,axis[::-1]):
        d=q-p;L=np.linalg.norm(d);d/=L;normal=np.array([-d[1],d[0]])
        for extension in (0.,.3,.7,1.15):
            center=p-d*extension*L;z=xy-center
            ph=np.arctan2(z@normal,z@d);depth=np.linalg.norm(z,axis=1)
            ok=np.flatnonzero((depth>(1+extension)*L*.64)&(depth<(1+extension)*L*1.5)&(abs(ph)<1.36))
            # Several contrasts or rotations can recognize the same physical word.
            unique={}
            for i in ok:
                v,h,c,a=values[i];key=(v,round(ph[i]/.035),round(depth[i]/(.075*L)))
                if key not in unique or c>values[unique[key]][2]:unique[key]=i
            ids=sorted(unique.values(),key=lambda i:ph[i])
            for n,i in enumerate(ids):
                vi,hi,ci,_=values[i]
                for j in ids[n+1:]:
                    vj,hj,cj,_=values[j];gap=ph[j]-ph[i]
                    if vi==vj or not .14<gap<1.25 or max(hi,hj)>1.72*min(hi,hj):continue
                    if abs(depth[i]-depth[j])>.16*(1+extension)*L:continue
                    step=(vj-vi)/gap;refdepth=(depth[i]+depth[j])/2
                    found={}
                    for k in ids:
                        vk,hk,ck,_=values[k]
                        err=abs((vk-vi)/step-(ph[k]-ph[i]))
                        if err>.048 or abs(depth[k]-refdepth)>.115*(1+extension)*L or not .61<hk/hi<1.58:continue
                        if vk not in found or err+.035*(1-ck)<found[vk][0]:found[vk]=(err+.035*(1-ck),k)
                    if len(found)<3:continue
                    indices=sorted((b for _,b in found.values()),key=lambda k:ph[k])
                    vals=np.array([values[k][0] for k in indices]);dvals=np.diff(vals);close=np.abs(dvals)
                    if not ((dvals>0).all() or (dvals<0).all()) or np.ptp(ph[indices])<.40:continue
                    interval=min(close)
                    if max(close)>4.01*interval or np.max(abs(close/interval-np.rint(close/interval)))>.03:continue
                    if len(found)==3 and (min(ci,cj)<.90 or max(close)>1.01*interval or abs(step)*.05>.36*interval):continue
                    left=[k for k in indices if ph[k]<=0];right=[k for k in indices if ph[k]>=0]
                    if not left or not right:continue
                    a,b=left[-1],right[0];hit=intersect([p,q],xy[a],xy[b])
                    if hit is None or not 0<=hit[0]<=1 or not .66<hit[1]<1.85:continue
                    v=values[a][0]+hit[0]*(values[b][0]-values[a][0])
                    merit=len(found)-sum(err for err,k in found.values())-.45*(ph[b]-ph[a])-.20*abs(hit[1]-1)
                    opts.append(dict(value=float(v),anchors=[values[a][0],values[b][0]],mark_xy=xy[[a,b]],
                        labels=vals.tolist(),span=[float(min(vals)),float(max(vals))],axis=np.array([p,q]),rank=float(merit)))
    return sorted(opts,key=lambda o:-o['rank'])


def observe(image,prior,boxes,needle,ocr):
    full=np.array(image.shape[1::-1]);out=[]
    for box in boxes:
        x,y,r,b=box;crop=image[y:b,x:r];_,pred=needle.probabilities(crop)
        lines=segments(pred)
        if not lines or lines[0][0]<.72:continue
        strength,axis=lines[0]
        target=np.maximum(2,np.rint(560*np.array(crop.shape[1::-1])/max(crop.shape[:2])).astype(int))
        view=cv2.resize(crop,tuple(target),interpolation=cv2.INTER_CUBIC)
        xy,words=read_numerals(view,axis,ocr)
        opts=numbered_row(xy,words,axis*target)
        if not opts:continue
        _,tokens=read_print(ocr,view);unit=legend_unit(tokens)
        if unit and prior.get('unit') not in (None,unit):continue
        seen=[]
        for o in opts:
            if any(p['labels']==o['labels'] and abs(o['value']-p['value'])<.012*np.ptp(o['span']) for p in seen):continue
            seen.append(o)
            for key in ('axis','mark_xy'):
                o[key]=((o[key]/target*(box[2:]-box[:2])+box[:2])/full).tolist()
            o.update(unit=unit or prior.get('unit'),shaft_score=strength,bbox=(box/np.tile(full,2)).tolist())
            out.append(o)
            if len(seen)==4:break
    return out
