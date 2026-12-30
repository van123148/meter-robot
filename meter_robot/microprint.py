"""Independent caption OCR for very small dial lettering partly cut by glass trim."""
from collections import Counter

import cv2
import numpy as np
import torch

from . import dial_landmarks as dl

WEIGHT='microprint.torchscript'
ALPHABET='0123456789.-_'
LEGENDS=['?','#','V','A','mA','mV','μA','kV','kA','MV','W','kW','Hz','Ω','VA','°C','MPa','Pa','bar','psi','kg','kPa','mbar','rpm','%','mW','µV','F']


def extract(image,pose,margin):
    chip=dl.axes_read(image,pose,margin)
    if chip is None:return
    gray=cv2.cvtColor(chip,cv2.COLOR_BGR2GRAY)
    gray=cv2.resize(gray,(72,40),interpolation=cv2.INTER_LINEAR)
    left,right=np.percentile(gray,[4,97])
    if right-left<11:return
    if np.median(np.r_[gray[0],gray[-1],gray[:,0],gray[:,-1]])>(left+right)/2:
        gray=255-gray
    a,b=np.percentile(gray,[3,96])
    return np.uint8(np.clip((gray.astype('f')-a)*255/max(b-a,8.),0,255))


@torch.inference_mode()
def decode(net,arrays,device,legends=LEGENDS):
    x=torch.from_numpy(np.stack(arrays)).to(device).float().unsqueeze(1)/255
    scores,values=net(x)
    p=scores.softmax(1).cpu().numpy()
    v=values.softmax(2).cpu().numpy()
    for s,n in zip(p,v):
        k=int(np.argmax(s));text=legends[k]
        prob=float(s[k])
        if k==1:
            text=''.join(ALPHABET[i]for i in np.argmax(n,axis=1)).rstrip('_')
            if not text or '_'in text or text.endswith(('.','-')):yield '',0.;continue
            try:value=float(text)
            except ValueError:yield '',0.;continue
            if not np.isfinite(value):yield '',0.;continue
            prob*=float(n.max(1).min())
        yield (text,prob)


def tokens(image,attempts,folder,device,expired):
    """Vote per original glyph proposal, then cluster positions in camera coordinates."""
    weight=folder/WEIGHT
    if not weight.is_file()or expired():return []
    evidence=[]
    for ix,(views,b,angle,d)in enumerate(attempts):
        if d.get('shaft',0)<.38 or not d.get('optics'):continue
        for i,v in enumerate(views):
            for p in v['items']:
                if p['kind']not in ('numeral','unit') or p['heat']<.205 or 'axes'not in p:continue
                if not (min(np.linalg.norm(p['axes'],axis=1))>2.7):continue
                if not np.all(np.isfinite(p['axes'])) or not np.all(np.isfinite(p['xy'])):continue
                evidence.append(dict(p,view=(ix,i),attempt=ix))
    if not evidence:return []
    evidence=sorted(evidence,key=lambda p:-p['heat'])[:420]
    items=[]
    for p in evidence:
        if expired():return []
        for margin in ((1.44,1.55),(1.16,1.32),(1.68,1.73)):
            crop=extract(image,p,margin)
            if crop is not None:items.append((p,crop))
    if not items or expired():return []
    net=dl.load(weight,device)
    for i in range(0,len(items),72):
        if expired():return []
        batch=items[i:i+72]
        for (p,_),(text,prob)in zip(batch,decode(net,[t for _,t in batch],device)):
            if text and prob>.18:p.setdefault("micro",[]).append((text,prob))
    return evidence


def combined(evidence):
    if not evidence:return []
    radius=max(2.6,float(np.median([np.linalg.norm(p["axes"][1])for p in evidence]))*.62)
    groups=dl.cluster_points(evidence,radius)
    groups=[g for g in groups if len(g)>=2]
    found=[]
    for group in groups:
        mass=Counter();votes=Counter();solid=Counter();scales={}
        direct=Counter();joint=Counter()
        for p in group:
            if p.get("text"):joint[p["text"]]+=p.get('conf',0.)
            for t,c in p.get('direct',[]):direct[t]+=c*.5
            local=Counter()
            for t,c in p.get("micro",[]):
                if t!='?':local[t]+=c/3
            for t,score in local.items():
                mass[t]+=score*p["heat"]**.4
                if score>.21:
                    votes[t]+=1;scales.setdefault(t,set()).add(p["attempt"])
                if score>.53:solid[t]+=1
        if not mass:continue
        found.append(dict(xy=dl.blend(group,'xy'),axes=dl.blend(group,'axes'),group=group,
                 mass=mass,votes=votes,solid=solid,scales=scales,direct=direct,joint=joint))
    return found
