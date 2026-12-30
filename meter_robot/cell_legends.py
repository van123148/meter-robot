"""Look for a separate physical legend belonging to the same register."""
from pathlib import Path

import cv2
import numpy as np

from . import panel_lettering as pl
from . import face_units
from . import unit_print

def view(image,inverse,cell):
    x,y,r,b=cell
    scale=(r-x)/256
    dst=np.array([[scale,0,x-.5*(r-x)],[0,scale,y-.18*(r-x)],[0,0,1.]])
    matrix=inverse@dst
    out=cv2.warpPerspective(image,matrix,(512,568),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP)
    return out,matrix,46+(b-y)/scale

def silhouettes(a,lower):
    gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    small=gray[max(0,round(lower)-40):min(h,round(lower)+140),126:393]
    if small.size==0:return
    layers=[]
    for thr in (67,72,75,77,79,82,92,105,112,145):
        layers.append((gray<thr,False))
    # Small annunciators below the first digit, inside an LCD row.
    for size in (19,31):
        hi=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,np.ones((size,size),np.uint8))
        diff=hi-gray
        for thr in (14,25):layers.append((diff>thr,True))
    for j,(layer,mini)in enumerate(layers):
        if not mini:
            mask=layer
        else:
            mask=layer.copy()
            mask[:max(0,int(lower)-48)]=0
            mask[min(h,int(lower)+74):]=0
            mask[:,:126]=False;mask[:,395:]=False
        _,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(mask))
        for i,(x,y,ww,hh,area) in enumerate(stats[1:],1):
            if mini:
                if not(14<=hh<=43 and .43*hh<ww<1.41*hh and 134<x+ww*.5<214 and lower-35<y<lower+35):continue
            else:
                if (not 45< hh <167 or not .57*hh<ww<1.7*hh or
                    not 181<x+ww*.5<337 or not lower-14<y<lower+282 or y+hh>532):continue
            if not .12*ww*hh<area<.61*ww*hh:continue
            local=labels[y:y+hh,x:x+ww]==i
            # A has two feet with a crossbar; V has one foot and an open top.
            span=lambda block:np.flatnonzero(block.any(0))
            top=span(local[:round(.18*hh)])
            bottom=span(local[-round(.18*hh):])
            if not len(top)or not len(bottom):continue
            if np.ptp(top)<.64*ww and np.ptp(bottom)>.79*ww:
                unit='A'
                if not mini and np.max(local.sum(1))<.41*ww:continue
            elif np.ptp(top)>.72*ww and np.ptp(bottom)<.66*ww:unit='V'
            else:continue
            text,score,gap=unit_print.letter(local)
            if (text!=unit or score<.53) and mini:continue
            if not mini:
                # Treat a large tilted V as two diagonal strokes; allow a
                # connection to the panel border only outside its letter box.
                delta=np.where(local)
                if np.ptp(delta[0])<.87*hh:continue
                if unit=='V':
                    if local[:int(.23*hh),int(.38*ww):int(.62*ww)].mean()>.11:continue
                    if np.ptp(bottom)>.5*ww:continue
            # Exclude adjacent glyphs, particularly m, µ and k. The lower
            # edge can meet a horizontal rule; inspect the central band.
            top0=y+int(.14*hh);end=y+int(.94*hh)
            flank=min(x,int(ww*.77)+5) if mini else round(.33*hh)
            def busy(region):
                return region.size and (region.mean()>.11 or np.max(region.mean(0))>.40)
            if mini:
                if busy(mask[top0:end,x-flank:x]) or busy(mask[top0:end,x+ww:x+ww+flank//2]):continue
            else:
                # Connected glyphs matching the height of a prefix. Ignore
                # full-height binding posts farther to the side.
                nearby=stats[1:,:]
                xx,yy,sw,sh,aa=nearby.T
                if np.any((xx+sw>x-.72*hh)&(xx+sw<=x+.08*ww)&(yy+sh>y+.4*hh)&(yy<y+.69*hh)&
                          (sh>.31*hh)&(sh<1.17*hh)&(aa>.019*hh*hh)&(sw<.96*hh)&(aa<.64*sw*sh)):continue
            yield dict(label=unit,score=score,lead=gap,rect=(x,y,x+ww,y+hh),step=j,mini=mini)

def candidates(a,lower):
    hits=[]
    for item in silhouettes(a,lower):
        frame=np.array(item['rect'])
        for group in hits:
            other=group[0]
            if other['label']==item['label'] and other['mini']==item['mini'] and np.max(abs(frame-other['rect']))<.16*(frame[3]-frame[1]):
                group.append(item)
                break
        else:hits.append([item])
    return hits


def near_row(z,group):
    """A base unit embossed just outside the edge, aligned with this line."""
    hits=[]
    for u in z.get("units",()):
        if (u.get("recognized_unit") not in ('V','A','mV','mA','µA','µV','°C','Ω','kΩ','MΩ')
            or u["matches"]<8 or u["matches"]<.93*u["n"] or u["verify"]<.93 or u["prob"]<.88
            or u["peak"]<.49 or u['rank']<4.4 or not .27<u['edge']<1.48 or abs(u["dy"])>.24):continue
        b=u['box']
        if b[0]<z['box'][2]-.006 or b[2]>group['rect'][2]+.32*(group['rect'][2]-group['rect'][0]):continue
        if any(t["recognized_unit"]!=u["recognized_unit"] and t["matches"]>=3 and t["prob"]>.48 for t in z['units']):continue
        hits.append(u)
    if len(hits)==1:return hits[0]

def body_letter(image,inverse,cell,folder,expired):
    """Two independent alphabets must agree with the geometry of the glyph."""
    if expired():return
    a,m,lower=view(image,inverse,cell)
    groups=[g for g in candidates(a,lower) if len(g)>=2]
    if not 1<=len(groups)<=4:return
    tags=[pl.pose(np.median([r['rect']for r in group],0))for group in groups]
    one=pl.inspect_many(a,tags,folder,expired,True)
    two=face_units.words(a,tags,folder,expired)
    choices=[]
    for g,tag,x,y in zip(groups,tags,one,two):
        s=g[0]['label'];mini=g[0]["mini"]
        if not x or not y or x['word']!=s or y['word']!=s:continue
        if x['score']<.78 or x['hits']<7 or y['hits']<5 or y["score"]<.57:continue
        if mini and (x['score']<.92 or y['score']<.90 or max(q['score'] for q in g)<.72):continue
        center=tag['xy'];w,h=np.diag(tag['axes'])
        if not mini:
            # Only accept a single large, freestanding letter on its own light
            # nameplate. Reject adjacent prefixes or letters in ordinary words.
            xx,yy=np.rint(center).astype(int)
            gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
            l,r=np.rint(center[0]+np.array([-.5,.5])*w).astype(int)
            top,bottom=np.rint(center[1]+np.array([-.35,.35])*h).astype(int)
            area=gray[top:bottom,l:r]
            lo,hi=np.percentile(area,[11,83])
            if hi-lo<68 or hi<128:continue
            col=gray[top:bottom,:]
            ink=(col<lo+.46*(hi-lo)).mean(0)
            space=round(.20*w)
            if ((ink[l-space:l]<.18).mean()<.46 or (ink[r:r+space]<.18).mean()<.26):continue
            # A single A/V may lie between terminal symbols. Coloured
            # plugs and small polarity marks are allowed, letter-size
            # dark strokes alone are not sufficient evidence.
            hsv=cv2.cvtColor(a,cv2.COLOR_BGR2HSV)
            below=hsv[int(lower):min(567,bottom+152),51:461]
            coloured=(below[:,:,1]>95)&(below[:,:,2]>74)
            if coloured.mean()<.027:continue
        corners=np.float32([center+[w*i,h*j]for i in (-.5,.5) for j in (-.5,.5)])
        coords=cv2.perspectiveTransform(corners[None],m)[0]/image.shape[1::-1]
        if np.max(coords)>1 or np.min(coords)<0:continue
        box=np.r_[coords.min(0),coords.max(0)].tolist()
        checks=dict(letter=s,thresholds=len(g),panel_hits=x['hits'],word_hits=y['hits'],small=mini)
        choices.append((s,box,checks))
    if len(choices)==1 and not expired():return choices[0]
    if len(choices)>1 and not expired():
        if len({s for s,_,_ in choices})!=1:return
        # A break at the top of a slanting stroke can produce a shorter
        # second contour for the same letter. Never join adjacent letters.
        from .register_context import coverage
        largest=max(choices,key=lambda z:z[1][3]-z[1][1])
        if all(coverage(z[1],largest[1])>.9 for z in choices):return largest


def check_nearby(image,inverse,cell,folder,expired):
    # The label can be displaced horizontally by more than one glyph
    # for a small residual angle at the edge of a narrow screen.
    first=body_letter(image,inverse,cell,folder,expired)
    if first:return first
    mid=(396.,258.)
    options=[]
    for theta in (-6.,6.,-3.,3.):
        if expired():return
        rotation=np.vstack((cv2.getRotationMatrix2D(mid,theta,1.),[0,0,1]))
        word=body_letter(image,inverse@rotation,cell,folder,expired)
        if word:options.append(word)
    if options and len({s for s,_,_ in options})==1:
        return max(options,key=lambda w:w[2]["word_hits"]+w[2]["panel_hits"])
