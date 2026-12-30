"""Short spade pointers in narrow windows with a hidden spindle.

Only consider a model-predicted tip. Unroll the labelled marks and require both
a widening dark head with a thin continuation and a measured subdivision grid.
All coordinates come from this frame. No inferred zero, stop or unit.
"""
import cv2
import numpy as np
from . import dial_landmarks as dl, shaft_review


def unroll(image,q):
    marks=q['anchors']
    if not 4<=len(marks)<=10 or min(m['direct']for m in marks)<2:return
    j=next((i for i,m in enumerate(marks) if m is q['near'][0]),None)
    if j is None or j+1>=len(marks) or q['near'][1] is not marks[j+1]:return
    numbers=np.asarray([m['value'] for m in marks])
    if np.ptp(np.diff(numbers))>1.e-4*q['span'] or not 0.<q['alpha']<1.:return
    ticks=np.array([dl.transform(q['inv'],m['tick']) for m in marks])
    distances=np.linalg.norm(np.diff(ticks,axis=0),axis=1)
    if min(distances)<30 or max(distances)>min(distances)*1.55:return
    scale=np.arange(len(marks))-j
    x,y=[np.polynomial.Polynomial.fit(scale,c,3) for c in ticks.T]
    if np.linalg.norm(ticks-np.column_stack((x(scale),y(scale))),axis=1).max()>.06*min(distances):return
    t=np.arange(-28,133)*.01
    c=np.column_stack([x(t),y(t)])
    normal=np.column_stack([-y.deriv()(t),x.deriv()(t)])
    tail=q["start_of_visible"]-q["tip"]
    if normal[78]@tail<0:normal*=-1
    grid=c+np.arange(-33,80)[:,None,None]/100*normal
    if not np.isfinite(grid).all() or not np.all((grid[:,20:136]>=0)&(grid[:,20:136]<image.shape[1::-1])):return
    projected=[]
    for k in ('tip','start_of_visible'):
        d=np.linalg.norm(grid-q[k],axis=2)
        row,col=np.unravel_index(np.argmin(d),d.shape)
        if d[row,col]>.043*min(distances):return
        projected.append((int(row),int(col)))
    (ty,tx),(by,bx)=projected
    if not (26<=ty<=49 and 38<tx<118 and by-ty>=30 and abs(tx-bx)<.29*(by-ty)):return
    strip=cv2.remap(image,grid.astype('f'),None,cv2.INTER_CUBIC)
    return cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY).astype(float),tx,ty,grid


def silhouette(a,x,y):
    # The lobes must grow on both sides before narrowing to a thin stem.
    roi=a[y-7:y+47,x-25:x+26]
    dark,light=np.percentile(roi,[7,73])
    if light-dark<64:return
    mask=(roi<.69*dark+.31*light).astype('uint8')
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    parts=[]
    for i in range(1,n):
        u,v,w,h,area=stats[i]
        if not (13<=w<=36 and 23<=h<=53 and 210<=area and u>=3 and u+w<=48 and v<=10):continue
        yy,xx=np.where(labels==i)
        widths=np.bincount(yy,minlength=54)
        cy=int(np.argmax(cv2.blur(widths.astype('f')[:,None],(1,5))))
        if not (12<=cy-v<=34 and widths[cy]>=.72*w and widths[cy]>=14):continue
        top=xx[yy<v+6]
        body=xx[np.abs(yy-cy)<5]
        stem=xx[yy>=v+h-8]
        if (len(top)<4 or len(stem)<6 or np.ptp(top)>.48*w or np.ptp(stem)>.5*w
            or len(body)<.5*w*9 or h+v-cy<15 or np.ptp(yy[yy>=cy+12])<4):continue
        tip=float(np.median(top))
        if abs(tip-25)>6 or tip-body.min()<.27*w or body.max()-tip<.27*w:continue
        if abs(np.median(body)-(tip+np.median(stem))*.5)>.20*w:continue
        parts.append(dict(head_width=int(w),height=int(h),contact=x-25+tip,
                       contrast=round(float(light-dark),2),stem_width=int(np.ptp(stem)+1)))
    if len(parts)==1:return parts[0]


def divisions(gray,contact):
    profile=gray[35:46].mean(axis=0)
    peaks=[i for i in range(16,141) if profile[i]<=profile[i-1] and profile[i]<profile[i+1]
           and min(profile[i-4:i].max(),profile[i+1:i+5].max())-profile[i]>13]
    choices=[]
    for start in peaks:
        if abs(start-28)>7:continue
        for end in peaks:
            if abs(end-128)>7 or abs((end-start)-100)>9:continue
            actual=np.array([i for i in peaks if start<i<end and abs(i-contact)>4])
            if (len(actual)<4 or max(profile[start],profile[end])+10>np.median(profile[actual])):continue
            for n in range(5,17):
                step=(end-start)/n
                marks=start+step*np.arange(1,n)
                visible=marks[np.abs(marks-contact)>5]
                if len(visible)!=len(actual) or np.abs(visible-actual).max()>.21*step:continue
                if max(abs(np.diff(np.r_[start,actual,end])))/step>2.38:continue
                locations=np.r_[start,actual,end]
                k=np.searchsorted(locations,contact)
                if not (0<k<len(locations)):continue
                lo,hi=locations[k-1:k+1]
                first,last=round((lo-start)/step),round((hi-start)/step)
                if not 1<=last-first<=2:continue
                alpha=(first+(last-first)*(contact-lo)/(hi-lo))/n
                choices.append((alpha,n,lo,hi,first,last))
    if not choices or len({v[1]for v in choices})>1:return
    return min(choices,key=lambda v:abs(v[0]-.01*(contact-28)))


def check(image,q):
    d=q['diagnostics']
    if (q['direct']<2 or d.get('tip_votes',0)<3 or d.get('contrast',0)<40 or
        d.get('shaft',0)<.55 or q['ink']['dark']<.7 or q['ink']['connected']<.80):return
    v=unroll(image,q)
    if v is None:return
    strip,x,y,grid=v
    head=silhouette(strip,x,y)
    if not head:return
    measured=divisions(strip,head['contact'])
    if not measured:return
    alpha,n,lo,hi,first,last=measured
    if abs(alpha-q['alpha'])>.91/n:return
    left,right=[m['value'] for m in q['near']]
    step=(right-left)/n
    head.update(subdivisions=n,bracket_values=[left+first*step,left+last*step],
                bracket_ticks=(grid[38,[lo,hi]]/image.shape[1::-1]).tolist(),
                previous_fraction=q["alpha"],visible_tip_votes=d['tip_votes'])
    return dict(q,value=left+alpha*(right-left),alpha=alpha,method='short_spade_on_grid',
                short_pointer=head,other_visible_shaft=False,corroboration=0)


def solve(image,attempts,expired):
    for views,box,angle,d in attempts:
        if expired():return
        if (not views or d.get('fail') or d.get('tip_votes',0)<3 or d.get('contrast',0)<40
            or abs(angle)>35 or (d.get("optics")or{}).get("marks") is None):continue
        debug={}
        q=dl.solve(views,debug,image,{})
        if q is None:continue
        q.update(box=box,rotation=angle,inv=views[0]["inv"],tile_views=views,diagnostics=debug)
        shaft_review.shaft_colors(image,q)
        found=check(image,q)
        if found:return found
