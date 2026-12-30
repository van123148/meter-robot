"""Read a broad, lightly painted needle when black lettering dominates the dial."""
import cv2
import numpy as np


def pale_line(photo, center, radius, angles):
    """Measure coloured ink on light paper along both sides of a candidate shaft."""
    if radius < 40:
        return None
    angles=np.linspace(min(angles),max(angles),max(121,round(np.ptp(angles)*235)))
    ray=np.column_stack([np.sin(angles),-np.cos(angles)]).astype('f')
    side=np.column_stack([-ray[:,1],ray[:,0]])
    green=photo[:,:,1].astype('f')
    red=photo[:,:,2].astype('f')
    blue=photo[:,:,0].astype('f')
    paper=(green > 112) & (green > cv2.GaussianBlur(green,(0,0),max(3,radius*.045))-25)
    paper=cv2.erode(paper.astype('uint8'),np.ones((3,3),np.uint8)).astype('f')
    # Compare chroma with the surrounding paper. Regional colour cast or warm lamps
    # affect both sides of a shaft, unlike the red paint.
    chroma=red-.71*green-.29*blue
    weight=cv2.GaussianBlur(paper,(0,0),max(1,radius*.014))
    ch=cv2.GaussianBlur(chroma*paper,(0,0),max(1,radius*.014))/np.maximum(.05,weight)
    light=cv2.GaussianBlur(green*paper,(0,0),max(1,radius*.012))/np.maximum(.05,weight)
    depths=np.linspace(.28,.94,42,dtype='f')[None,:,None]
    best=None
    for drift in (-.065,0,.065):
        grid=(center+radius*(depths*ray[:,None]+drift*(1-depths)*side[:,None])).astype('f')
        def samples(channel, offset):
            xy=grid+np.float32(offset*radius)*side[:,None]
            return cv2.remap(channel,xy[:,:,0],xy[:,:,1],cv2.INTER_LINEAR)
        valid=np.minimum.reduce([samples(weight,s) for s in (-.09,0,.09)])>.69
        delta=samples(ch,0)-.5*(samples(ch,.09)+samples(ch,-.09))
        shade=.5*(samples(light,.09)+samples(light,-.09))-samples(light,0)
        def bands(signal):
            return np.stack([np.sum(np.where(ok,block,0),axis=1)/np.maximum(2,np.sum(ok,axis=1))
                             for block,ok in zip(np.array_split(signal,6,axis=1),np.array_split(valid,6,axis=1))])
        hue=bands(np.clip(delta,-5,22))
        luminance=bands(np.clip(shade,-8,28))
        score=.65*np.sort(hue[-4:],axis=0)[1]+.35*hue[-4:].mean(0)+.25*np.median(luminance,axis=0)
        score[(valid.sum(axis=1)<18)|(np.max(hue[-3:],axis=0)<2.5)] = 0
        k=score.argmax()
        if best is None:
            envelope=score.copy()
        else:
            envelope=np.maximum(envelope,score)
        if best is None or score[k]>best[0]:
            best=(float(score[k]),k,grid[k,5].copy())
    peak,k,base=best
    competing=float(np.max(envelope[abs(angles-angles[k])>.13],initial=0))
    if peak<2.6 or peak<1.60*max(.8,competing):
        return None
    zone=abs(angles-angles[k])<.078
    weights=np.maximum(0,envelope[zone]-.54*peak)
    theta=np.average(angles[zone],weights=weights)
    tip=center+radius*np.array([np.sin(theta),-np.cos(theta)])
    return float(theta),base,tip,peak


def review(photo, prior):
    if prior.get('read_path') not in ('numbered_tick_grid','trained_face_numbered_grid'):
        return prior
    if prior.get('unit') not in ('V','mV','kV','A','mA','µA') or prior.get('multiplier',1)!=1 or prior.get('active_terminal'):
        return prior
    marks=sorted((float(a),float(v)) for v,a,exact,_ in prior.get('printed_matches',[]) if exact)
    if len(marks)<3 or not all(y[1]>x[1] for x,y in zip(marks,marks[1:])):
        return prior
    center=prior.get('angular_center_xy_normalized')
    radial=prior.get('angular_up_xy_normalized')
    if center is None or radial is None:
        return prior
    size=np.array(photo.shape[1::-1])
    # Limit compute on very large camera frames while retaining a faint blade.
    factor=min(1.,1000/max(size))
    tile=cv2.resize(photo,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA) if factor<1 else photo
    sz=np.array(tile.shape[1::-1]);c=np.array(center)*sz
    radius=np.linalg.norm(np.array(radial)*sz-c)
    # Validate against the scale fan, not the prior's self-reported short root.
    # A short graduation is high-contrast throughout its own tiny length too.
    if prior.get('pivot_xy_normalized') is not None and prior.get('tip_xy_normalized') is not None:
        p,q=np.asarray([prior['pivot_xy_normalized'],prior['tip_xy_normalized']])*sz
        from .shaft_alignment import visible_shaft
        if visible_shaft(tile,q,p,c,radius) is not None:
            return prior
    angles,values=np.asarray(marks).T
    line=pale_line(tile,c,radius,angles)
    if line is None:
        return prior
    theta,base,tip,strength=line
    value=float(np.interp(theta,angles,values))
    if prior.get('value') is not None and abs(value-prior['value'])<.014*np.ptp(values):
        return prior
    j=np.clip(np.searchsorted(angles,theta)-1,0,len(angles)-2)
    return dict(prior,value=value,anchor_values=values[j:j+2].tolist(),
                pivot_xy_normalized=(base/sz).tolist(),tip_xy_normalized=(tip/sz).tolist(),
                pivot_kind='visible_needle_base',shaft_evidence='translucent_paint_on_paper',
                read_path='painted_shaft_on_verified_scale',shaft_contrast=round(strength,2))
