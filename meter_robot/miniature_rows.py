"""Colour proposals for tiny self-illuminated rows on multi-instrument panels."""
import cv2
import numpy as np
from . import emitting_rows as er


def seeds(image):
    """Use contrast to the other two channels. Wires, solid patches and single LEDs
    should not be sufficient evidence for a display."""
    h,w=image.shape[:2]
    if min(h,w)<140 or max(h,w)<330:return
    scale=min(1.,1700./max(w,h))
    thumb=image if scale==1 else cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    planes=cv2.split(thumb)
    for k,channel in enumerate(planes):
        score=cv2.subtract(channel,cv2.max(planes[(k+1)%3],planes[(k+2)%3]))
        mask=cv2.bitwise_and(cv2.compare(score,67,cv2.CMP_GE),cv2.compare(channel,125,cv2.CMP_GE))
        joined=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,5),np.uint8))
        # Limit work on noisy frames with saturated backgrounds.
        contours=cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in sorted(contours,key=cv2.contourArea,reverse=True)[:128]:
            x,y,p,q=cv2.boundingRect(c)
            if min(p,q)<4 or not 11<=max(p,q)<=118 or not 46<=p*q<=4750:continue
            box=cv2.minAreaRect(c);length=max(box[1])+1;height=min(box[1])+1
            if not (4.25<=height<=31 and 1.28<=length/height<=5.7):continue
            fg=mask[y:y+q,x:x+p]>0
            density=np.count_nonzero(fg)/(length*height)
            if not .18<=density<=1.06:continue
            lum=channel[y:y+q,x:x+p][fg]
            if lum.size<23 or lum.mean()<153 or lum.std()<12.5:continue
            signal=score[y:y+q,x:x+p][fg]
            if signal.mean()<85:continue
            patch=image[max(0,round((y-2)/scale)):round((y+q+2)/scale),max(0,round((x-2)/scale)):round((x+p+2)/scale)]
            if not patch.size or np.std(patch[:,:,k])<32:continue
            quality=min(1.,lum.std()/36.)*min(1.,signal.mean()/132.)*min(1.,lum.size/72)
            yield (float(quality),np.array(box[0])/scale,height/scale,length/scale,k)


def tiles(image,initial=()):
    """Group nearby emitters in one crop, with a cap on the number of retries."""
    wh=np.array(image.shape[1::-1])
    points=sorted(seeds(image),key=lambda t:-t[0])[:35]
    if not points:return
    proposed=[d["poly"].mean(0) for d in initial if d["height"]<22 and d.get('conf',0)>.5]
    candidates=[]
    for weight,center,h,w,k in points:
        side=int(np.clip(h*28,192,590))
        if side>max(wh)*.87:continue
        near=[item for item in points if np.linalg.norm(item[1]-center,np.inf)<side*.47 and .4<item[2]/h<2.6]
        xy=np.stack([item[1]for item in near])
        mid=(xy.max(0)+xy.min(0))*.5
        # Leave enough margin for the first digit, the unit and the bezel.
        coverage=(xy.max(0)-xy.min(0)).max()
        typical=float(np.median([item[2] for item in near]))
        extent=np.round(np.minimum(wh,max(22*typical,coverage+5.5*typical,186))).astype(int)
        margin=np.clip(np.rint(mid-extent*.5).astype(int),0,wh-extent)
        weight=sum(z[0]for z in near)+.75*int(any(np.linalg.norm(pt-mid,np.inf)<side*.48 for pt in proposed))
        candidates.append((weight,margin,extent))
    used=[]
    for rank,left,size in sorted(candidates,key=lambda z:-z[0]):
        if rank<.5:break
        if any(np.all(abs((left+size*.5)-center)<np.minimum(size,q)*.38)for center,q in used):continue
        used.append((left+size*.5,size))
        yield left,size
        if len(used)>=4:return


def magnified(model,image,device,expired,initial=()):
    for left,size in tiles(image,initial):
        if expired():break
        x,y=left
        w,h=size
        zoom=3 if max(w,h)<=520 else 2
        area=cv2.resize(image[y:y+h,x:x+w],None,fx=zoom,fy=zoom,interpolation=cv2.INTER_CUBIC)
        for res in (416,576,768,960):
            if expired():return
            for d in er.locate(model,area,device,res):
                if d['conf']<.4:continue
                poly=d['poly']
                if not np.all((poly>2)&(poly<area.shape[1::-1]-np.array([2,2]))):continue
                if not 5.2<=d['height']/zoom<=24:continue
                for name in ('poly','unit_quad'):
                    if d.get(name) is not None:d[name]=np.float32((d[name]+.5)/zoom+left-.5)
                d['width']/=zoom;d["height"]/=zoom
                d.update(orientation=0,resolution=int(round(1000*res/max(size))),strength=0.,zoom=zoom)
                yield d

CORNER_WEIGHT = "pinboard.pt"
LINE_WEIGHT = "pixel_ctc.pt"

def proposals(detector,image,device,expired,initial):
    if min(image.shape[:2])<140:return
    for res in (512,736,960,1216):
        if expired():return
        for d in er.locate(detector,image,device,res):
            if d["conf"]<.435 or d["height"]>29:continue
            d.update(orientation=0,strength=0.,stage='panel')
            yield d
    for d in magnified(detector,image,device,expired,initial):
        d["stage"]='focus'
        yield d


def read_again(model,device,image,group,expired):
    from . import field_rows as ff
    if not group or expired():return []
    votes=[]
    for i in range(0,min(7,len(group)),4):
        if expired():return []
        batch=np.concatenate([ff.chips(image,d)for d in group[i:min(i+4,7)]])
        text=er.led_rows.decode_runs(model(er.led_rows.tensor_images(batch,device)))
        for j in range(0,len(text),12):
            votes.append([(s,round(float(c),4),'raw',b,None)for b,(s,c)in enumerate(text[j:j+12])
                          if c>.65 and ff.approved(s)])
    return votes


def focused(image, models, device, expired, known):
    """A missed LED beside other displays can fall between the two pixel scales.
    Revisit compact coloured regions at the expected character-height scale in
    both detectors. Proposals remain subject to the same independent OCR checks.
    """
    peers=[d for d in known if d['height']<27 and d['conf']>.53 and d.get('category',0)==0]
    if len(peers)<2:return
    pos=np.array([d['poly'].mean(0) for d in peers])
    wh=np.array(image.shape[1::-1])
    candidates=[]
    for score,center,h,w,k in seeds(image):
        if score<.79 or not 6<=h<=15 or not 1.75<=w/h<=4.4:continue
        distances=np.linalg.norm(pos-center,axis=1)
        if min(distances)<.58*w or min(distances)>22*h:continue
        candidates.append((score,center,h,w))
    done=[]
    for weight,center,h,w in sorted(candidates,key=lambda x:-x[0]):
        if len(done)>=3 or expired():return
        if any(np.linalg.norm(center-z)<2*h for z in done):continue
        done.append(center)
        for factor,net,sizes in ((26,models[0],(416,512)),(19,models[1],(960,1216)),(26,models[1],(1216,))):
            if expired():return
            side=max(128,min(round(h*factor),360))
            width,height=size=np.minimum(wh,side)
            x,y=left=np.clip(np.rint(center-size*.5).astype(int),0,wh-size)
            zoom=4
            tile=cv2.resize(image[y:y+height,x:x+width],None,fx=zoom,fy=zoom,interpolation=cv2.INTER_CUBIC)
            for res in sizes:
                if expired():return
                for d in er.locate(net,tile,device,res):
                    if d['conf']<.38:continue
                    for name in ('poly','unit_quad'):
                        if d.get(name) is not None:d[name]=np.float32((d[name]+.5)/zoom+left-.5)
                    d['width']/=zoom;d['height']/=zoom
                    if not .55<d['height']/h<1.45 or not .67<d['width']/w<1.45:continue
                    if np.linalg.norm(d['poly'].mean(0)-center)>.67*h:continue
                    d.update(orientation=0,resolution=int(round(1000*res/max(size))),strength=0.,zoom=zoom,stage='micro')
                    yield d
