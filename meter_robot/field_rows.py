"""Whole numerical rows under tint, low contrast, reflections and light bloom."""
from collections import Counter
import cv2
import numpy as np

from . import emitting_rows as er
from . import compact_led
from . import led_rows
from .measurement_units import inspection_result

CORNER_WEIGHT = "control_window.pt"
LINE_WEIGHT = "control_text.pt"

def normalize(batch):
    """Retain the sign and first cell, including ink in the margin outside the quadrilateral."""
    x=np.asarray(batch,dtype=np.float32)
    lo,hi=np.percentile(x,[2.4,97.6],axis=(1,2),keepdims=True).astype('f')
    return np.clip((x-lo)*(255./np.maximum(31.,hi-lo)),0,255).astype('u1')

def chips(image,d):
    q=np.float32(d['poly'])
    w=76*d['width']/d['height']
    dst=np.float32([[0,0],[160,0],[160,40],[0,40]])
    proj=cv2.getPerspectiveTransform(q,np.float32([[0,0],[w,0],[w,76],[0,76]]))
    patches=[]
    for i,(l,r,t,b) in enumerate(((10,11,9,8),(6,4,4,4),(15,14,13,17),(23,8,7,13),
                                        (4,9,15,6),(15,6,5,6),(26,16,13,13),
                                        (41,9,11,9),(53,8,10,11),(64,14,12,10),
                                        (12,26,8,12),(22,36,11,9))):
        mat=cv2.getPerspectiveTransform(np.float32([[-l,-t],[w+r,-t],[w+r,76+b],[-l,76+b]]),dst)@proj
        interp=cv2.INTER_CUBIC if i in (1,2,4,6,8,10) else cv2.INTER_LINEAR
        patches.append(cv2.warpPerspective(image,mat,(160,40),flags=interp,borderMode=cv2.BORDER_REPLICATE))
    return normalize(patches)


def keypoints(model,image,device,expired):
    # Splitting localization across scales helps a 10 px LCD survive downsampling.
    wh=np.array(image.shape[1::-1])
    for res,deg in ((512,0),(704,0),(960,0),(448,0),(832,31),(832,-31),(1248,0)):
        if expired():return
        small=image
        if deg:
            sz=np.int32(np.rint(wh*min(1.,1040/max(wh))))
            if not np.array_equal(sz,wh):small=cv2.resize(image,tuple(sz),interpolation=cv2.INTER_AREA)
            H=cv2.getRotationMatrix2D(tuple(sz*.5),deg,1.)
            dims=np.ceil(abs(H[:,:2])@sz).astype(int)
            H[:,2]+=(dims-sz)*.5
            small=cv2.warpAffine(small,H,tuple(dims),borderMode=cv2.BORDER_REPLICATE)
            inv=cv2.invertAffineTransform(H)
        for item in er.locate(model,small,device,res):
            if item["conf"]<.44:continue
            if deg:
                for name in ("poly","unit_quad"):
                    if item[name] is not None:
                        item[name]=np.float32(er.dl.transform(inv,item[name])*wh/sz)
                item["width"]*=float(np.mean(wh/sz));item["height"]*=float(np.mean(wh/sz))
                if not np.all((item["poly"]>=0)&(item["poly"]<wh)):continue
            item.update(orientation=deg,strength=0.)
            yield item


def extended(image,d):
    base,w,m=er.map_tile(image,d)
    m[0]+=44*m[2]
    a=cv2.warpPerspective(image,m,(w+231,148),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    return a,w,m

def planes(tile,w):
    """Separate neutral LCD strokes, tinted strokes and the white centre of luminous digits."""
    from .fast_match import byte_percentiles
    gray8=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    gray=gray8.astype('f')
    core=np.s_[41:106,91:91+w]
    low,mid,peak=byte_percentiles(gray8[core],[5,55,97])
    blue,green,red=cv2.split(tile)
    minimum8=cv2.min(blue,cv2.min(green,red))
    minimum=minimum8.astype('f')
    maximum=cv2.max(blue,cv2.max(green,red)).astype('f')
    total=blue.astype('f')+green+red
    tint=maximum-minimum
    neutral=np.percentile(tint[core],76)
    if mid-low>14 and mid-low>.52*(peak-mid):
        # Suppress saturated cables on a neutral screen. Do not discard
        # segments whose ink has the same hue as the rest of this LCD.
        signal=mid-gray
        signal[tint>max(62,neutral+43)]*=.13
        yield np.clip(signal/(mid-low),0.,1.),'dark'
        # Inset glass frequently touches the tops of 1s and 3s. Clipping
        # just inside the two long edges separates ink from that frame.
        if w<152 and mid-low>20:
            for l,t,edge,bot in ((91,37,0,111),(57,29,6,118),(59,34,5,120),(91,40,8,112)):
                crop=np.zeros_like(signal)
                crop[t:bot,l:91+w+edge]=signal[t:bot,l:91+w+edge]
                yield np.clip(crop/(mid-low),0.,1.),'trim'+str(l)+'_'+str(t)
        for step in (18,27):
            kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(step*2+1,step*2+1))
            depth=cv2.morphologyEx(gray8,cv2.MORPH_CLOSE,kernel)-gray
            depth[tint>max(58,neutral+31)]*=.09
            depth=np.minimum(depth,np.maximum(0,mid-gray+.07*(mid-low)))
            if np.percentile(depth[core],93)>.45*(mid-low):
                yield np.clip(depth/(mid-low),0.,1.),'inset'+str(step)
        ch=np.argmax([np.ptp(byte_percentiles(c[core],[7,85])) for c in (blue,green,red)])
        v=tile[:,:,ch].astype('f')
        lo,hi=np.percentile(v[core],[6,63])
        if hi-lo>19:
            sig=(hi-v)/(hi-lo)
            sig[tint>max(62,neutral+43)]*=.12
            yield np.clip(sig,0.,1.),'shadow'
    lo,hi=byte_percentiles(minimum8[core],[35,96])
    if hi-lo>36:
        yield np.clip((minimum-lo)/(hi-lo),0.,1.),"hot"
        gate=(.67*hi+.33*lo)
        if hi>180 and np.mean(minimum[core]>=gate)>.05:
            yield np.clip((minimum-gate)/(hi-gate),0,1),"white"
            median=total-minimum-maximum
            lo2,hi2=np.percentile(median[core],[48,97])
            if hi2-lo2>52:
                yield np.clip((median-lo2-.64*(hi2-lo2))/(.36*(hi2-lo2)),0,1),"core"
    if peak-mid>23:
        yield np.clip((gray-mid)/(peak-mid),0.,1.),"light"
    for ch in range(3):
        p=tile[:,:,ch].astype('f')
        bg=(total-p)*.5
        excess=p-bg
        lo,hi=np.percentile(excess[core],[39,95])
        q,t=np.percentile(p[core],[26,94])
        if hi-lo<27 or hi<28 or t-q<17:continue
        buff=np.minimum((excess-lo)/(hi-lo),(p-q)/(t-q))
        yield np.clip(buff,0.,1.),'color'+str(ch)

def actual_ink(signal,w,mode):
    """Extract full-height strokes and small lower dots without including the bezel."""
    mask=np.uint8(signal>(.53 if mode not in ('hot','dark','shadow')else .50))
    _,lab,stats,_=cv2.connectedComponentsWithStats(mask)
    chunks=[]
    for j,(x,y,b,h,area)in enumerate(stats[1:],1):
        if mode.startswith("trim") and h>63 and (b<4 or (b<35 and x<76 and area/(b*h)>.89)):continue
        if (x+b<20 or x>91+w+34 or x<=1 or area<9 or b<2 or h<3 or y<6 or y+h>143 or
            b>116 or h>119 or y>123 or y+h<25):continue
        if b>43 and h<10:continue
        chunks.append((int(x),int(y),int(x+b),int(y+h),int(area),j))
    if not chunks:return
    parts=[c for c in chunks if c[4]>=74 and c[2]>=92 and c[0]<91+w and c[3]-c[1]>11
            and 25<.5*(c[1]+c[3])<121 and (c[1]<91 and c[3]>54)]
    if not parts:return
    top=min(c[1]for c in parts)
    bottom=max(c[3]for c in parts)
    h=bottom-top
    if not 47<=h<=112 or abs(top+bottom-148)>.42*h:return
    # Reject fragments outside the row and printed units to its right.
    filtered=[]
    for x,y,r,b,pix,idx in chunks:
        if (y<top-.15*h or b>bottom+.15*h or x>91+w+.23*h or r<91-.90*h or
            r>91+w+.51*h or b<top or y>bottom):continue
        if x>91+w-.12*h and b-y<.62*h and not mode.startswith('trim'):continue
        if b-y<.18*h and b<top+.71*h and (r-x<.20*h or r-x>.58*h or pix<61):
            if not ((r-x)>1.62*(b-y) and abs(.5*(b+y-top-bottom))<.17*h and r<=91+.44*h):continue
        if b-y<.14*h and pix<16:continue
        if r<91-.08*h and (b-y<.23*h and (pix<40 or r-x<.18*h)):continue
        filtered.append(idx)
    if len(filtered)<2:return
    good=np.zeros(len(stats),'u1')
    good[filtered]=1
    footprint=good[lab]
    yy,xx=np.nonzero(footprint)
    l,r=int(np.min(xx)),int(np.max(xx))+1
    if r-l<.62*w or not .85*h<r-l<6.45*h or not .059<len(yy)/((r-l)*h)<.59:return
    empty=~footprint[:,l:r].any(0)
    edges=np.diff(np.r_[0,empty.astype(int),0])
    gaps=np.flatnonzero(edges<0)-np.flatnonzero(edges>0)
    if len(gaps) and max(gaps)>.92*h:return
    if np.mean(np.any(footprint[top:bottom,l:r],axis=1))<.79:return
    sig=np.uint8(np.clip((signal-.24)*343,0,255))*cv2.dilate(footprint,np.ones((3,3),'u1'))
    if not sig.any():return
    return sig,(l,top,r,bottom)

def contrast_views(image,d):
    tile,w,mat=extended(image,d)
    for heat,mode in planes(tile,w):
        data=actual_ink(heat,w,mode)
        if data is None:continue
        signal,(x,y,r,b)=data
        h=b-y
        for left,right,space in ((.09,.10,.10),(.24,.12,.11),(.49,.13,.13),(.39,.11,.08)):
            p=np.float32([[x-left*h,y-space*h],[r+right*h,y-space*h],[r+right*h,b+space*h],[x-left*h,b+space*h]])
            m=cv2.getPerspectiveTransform(p,np.float32([[0,0],[160,0],[160,40],[0,40]]))
            chip=cv2.warpPerspective(signal,m,(160,40))
            yield cv2.cvtColor(chip,cv2.COLOR_GRAY2BGR),mode,(x,y,r,b)



def approved(s):
    return bool(er.TOKEN.fullmatch(s) and 2<=sum(c.isdigit()for c in s)<=6)

def one_missing(longer,shorter):
    if longer==shorter or not approved(longer) or not approved(shorter):return False
    if longer.startswith('-') and not shorter.startswith('-') and longer[1:]==shorter:return True
    sign='-'if longer.startswith('-')else ''
    return longer[len(sign):].startswith('1') and sign+longer[len(sign)+1:]==shorter


def read_votes(image,group,models,expired):
    """Only count views from distinct localizations, not each crop as a new detection."""
    field,pin,device=models
    out=[]
    for i,d in enumerate(group):
        if expired():break
        if i>=7:break
        crop=chips(image,d)
        prepared=list(contrast_views(image,d))
        x=led_rows.tensor_images(list(crop)+[b[0]for b in prepared],device)
        line=led_rows.decode_runs(field(x))
        data=[(s,c,'raw',j,None)for j,(s,c)in enumerate(line[:len(crop)])]
        if prepared and not expired():
            for network,pred in [('ink',line[len(crop):]),('segments',led_rows.decode_runs(pin(x[len(crop):])))]:
                data.extend((s,c,network,j,prepared[j][1])for j,(s,c)in enumerate(pred))
        # Read the red/green/blue emission directly, without black/white binarisation.
        tile,w,_=er.map_tile(image,d)
        k=er.visible_band(tile,w)
        if k is not None and not expired():
            detected=list(er.polished(tile,w,k))
            views=list(er.specimens(tile,w,k))+[a for a,_,_ in detected]
            pred=led_rows.decode_runs(pin(led_rows.tensor_images(views,device)))
            data.extend((s,c,'light'if j<9 else 'bound',j,k)for j,(s,c)in enumerate(pred))
        out.append([(s,round(float(c),4),network,j,mode)for s,c,network,j,mode in data
                           if c>.76 and approved(s)])
    return out


def scoreboard(votes):
    scores={}
    totals=Counter()
    for i,data in enumerate(votes):
        context=Counter()
        for s,c,kind,j,mode in data:
            entry=scores.setdefault(s,dict(count=Counter(),views=set(),strong=set(),ink=set(),native=set(),
                                            raw_pose=set(),dot=set(),per=Counter(),top=[],narrow=0,expanded=0))
            entry["count"][kind]+=1
            entry["views"].add(i)
            entry["top"].append(c)
            entry["per"][i]+=1
            if c>.90:entry['strong'].add(i)
            if kind in ('ink','segments'):entry['ink'].add(i)
            else:entry['native'].add(i)
            if kind=='raw':
                entry["raw_pose"].add(i)
                if j in (7,8,9):entry["expanded"]+=1
                if j in (0,1,2,4,5):entry["narrow"]+=1
            if '.' in s and c>.88:entry["dot"].add(i)
            context[s,kind]+=c*c
        for (s,k),f in context.items():
            totals[s]+=min(f,8.)*dict(raw=1.05,light=.86,bound=.94,ink=.84,segments=.79)[k]
    return totals,scores


def confirm(group,votes):
    """Check transitions at both edges, minus, decimal and reliable foreground ink."""
    if len(group)<2 or max(d['conf']for d in group)<.55:return
    amounts,stats=scoreboard(votes)
    if not amounts:return
    choice,score=amounts.most_common(1)[0]
    # A faint first stroke under a cable can be missed in *all* tight crops.
    # Require evidence from both segment networks across independent detections.
    for s,t in amounts.most_common():
        if not one_missing(s,choice):continue
        v=stats[s];c=v["count"]
        if (len(v['views'])>=3 and len(v["ink"])>=2 and c['ink']>=8 and c['segments']>=6
                and c['raw']>=3 and len(v['strong'])>=2 and t>score*.52):
            choice=s;score=t;break
    v=stats[choice]
    counts=v['count'];raw=counts['raw'];ink=counts['ink'];seg=counts['segments']
    light=counts['light']+counts['bound']
    n=len(v['views'])
    strength=len(v['strong'])
    med=float(np.median(v['top']))
    best=max(group[i]['conf']for i in v['views'])
    if (n<2 or best<.54 or med<.876 or strength<1 or len({group[i]['resolution']for i in v['views']})<2):
        return
    if n==2 and min(group[i]['conf'] for i in v['views'])<.505:return
    if '.'in choice and not v['dot']:return
    total=sum(amounts.values())
    share=score/total
    contested=False
    for rival,weight in amounts.items():
        if choice==rival:continue
        if one_missing(choice,rival) and ink>=5 and seg>=5 and raw>=1 and best>.63:
            if (len(v['ink'])>=2 or len(v["raw_pose"])>=2) and weight<score*1.95:continue
        if weight>score*.50:contested=True
        if weight>score*.67:return
        if one_missing(rival,choice) and weight>score*.22 and len(stats[rival]['views'])>=2:return
    clean=raw>=10 and v['narrow']>=4 and len(v['raw_pose'])>=2 and (share>.64 or
          (share>.51 and (ink+seg+light>5 or n>=4)))
    both=(ink>=5 and seg>=5 and ((len(v['ink'])>=2 and raw>=1) or
          (n>=3 and len(v['raw_pose'])>=2 and raw>=4 and med>.94)) and
            (share>.43 or (ink+seg>=30 and n>=3 and (v['expanded']>=2 or light>=6))))
    colour=(light>=12 and len(v['native'])>=2 and
            (raw>=3 or seg+ink>=6) and (share>.46 or light>=42 and share>.4))
    if not(clean or both or colour):return
    if ink+seg+light<4 and (med<.947 or share<.788 or strength<3):return
    if not '.'in choice:
        # Glass reflections vertically magnify the row. Test cell width
        # against its height, not against a camera-specific number of pixels.
        pitch=np.median([group[i]['width']/group[i]['height'] for i in v['views']])/len(choice.lstrip('-'))
        if not .46<pitch<1.44:return
        if (len(choice.lstrip('-'))<3 or n<3 or strength<3 or raw<16 or share<.842 or
                (ink+seg<10 and light<22)):return
    if contested and (strength<2 or len(group)>3 and n<3):return
    if (choice.startswith('.') or choice.startswith('-')) and (n<2 or raw<4 or share<.57):return
    idx=max(v['views'],key=lambda i: group[i]['conf']+.012*min(16,v['per'][i]))
    return choice,group[idx],dict(localized=len(group),agree=n,high=strength,raw=raw,
          narrow=v['narrow'],wide=v['expanded'],ink=ink,segments=seg,light=light,
          share=round(share,4),median=round(med,4),contested=contested)



def axis_tag(q):
    return dict(xy=q.mean(0),axes=np.array([(q[1]-q[0]+q[2]-q[3])*.5,(q[2]-q[1]+q[3]-q[0])*.5]))

def printed(patch,tags,folder,expired):
    from . import face_units as fu, mode_legend
    if not tags or expired():return []
    vocab={u:u for u in ('A','V','mA','mV','µA','µV','kA','kV','W','kW','Hz','kHz','°F','°C','Ω','kΩ','MΩ')}
    vocab.update({n:"V" for n in ("VOLTS","VOLT","VOLTMETER","VOLTAGE","Volts","VDC","VAC","V~","Vdc","Vac")})
    vocab.update({n:"A" for n in ("AMP","AMPS","AMMETER","AMPERES","Amps","ADC","AAC","A~","Adc","Aac")})
    vocab.update(MILLIAMPERES="mA",MILLIVOLTS="mV",MICROAMPERES="µA")
    views=[er.lt.inspect_many(patch,tags,folder,expired,e)for e in (False,True)]
    views.append(fu.words(patch,tags,folder,expired))
    checks=mode_legend.read(patch,tags,folder,expired)
    scored=[]
    for pos,items in enumerate(zip(*views)):
        verifier=checks[pos] if checks else None
        keys=[row for row in items if row and row["hits"]>=6 and row["score"]>.61 and
                    row["runner"]<.205 and row['word'] in vocab]
        if not keys or len({vocab[r['word']]for r in keys})>1:continue
        word=vocab[keys[0]['word']]
        confirmed=verifier and verifier['unit']==word and verifier['score']>.64 and verifier['hits']>=6
        if verifier and verifier["score"]>.54 and verifier['hits']>=5 and verifier['unit']!=word:continue
        if any(len(q["word"])>3 for q in keys) and not confirmed:continue
        if len(keys)<2 and not (confirmed and verifier['score']>.92):continue
        peak=max(v["score"]for v in keys)
        if peak<.84:continue
        best=max(keys,key=lambda x:x['score'])
        scored.append((pos,word,min(3,len(keys)+int(bool(confirmed))),float(peak),best['word']))
    return scored

def active_letter(image,group,folder,expired):
    """Read the actual glyph under the keypoints, not the detector class."""
    labels=[]
    for d in group:
        p=d['unit_quad']
        if p is None or d['unit_score']<.65:continue
        if np.min(p)<0 or np.max(p/image.shape[1::-1])>1.:continue
        # Avoid an icon, mode annunciator or a second row lying above the line.
        _,w,mat=er.map_tile(image,d)
        z=cv2.perspectiveTransform(p[None],mat)[0]
        x,y=z.mean(0)
        if x<w+50 or x>w+141 or not 34<y<122:continue
        if np.ptp(z[:,1])<9 or np.ptp(z[:,1])>72:continue
        labels.append(p)
    if not labels:return
    tags=[axis_tag(p)for p in labels]
    scores=printed(image,tags,folder,expired)
    if not scores or len({s[1]for s in scores})!=1:return
    i,u,n,c,token=max(scores,key=lambda s:(s[2],s[3]))
    if len(scores)<2 and (n<3 or c<.947):return
    if min(np.linalg.norm(tags[i]["axes"],axis=1))<4 and len(scores)<2:return
    return dict(unit=u,unit_bbox=er.bounds(labels[i],image.shape[1::-1]),unit_evidence="verified_suffix",
        unit_checks=dict(position="right",views=len(scores),models=n,score=c,glyph=token))

def aligned_words(image,d):
    # Regions just outside the line. Never reach the next screen horizontally.
    _,w,mat=er.map_tile(image,d)
    mat[1]+=118*mat[2]
    patch=cv2.warpPerspective(image,mat,(w+187,357),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
    rects=[]
    for side,l,t,r,b in (("right",w+45,117,w+148,259),
                          ("above",21,55,w+73,152),("below",21,232,w+73,337)):
        part=gray[t:b,l:r]
        hi,lo=np.percentile(part,[98.8,2.2])
        if hi-lo<15:continue
        for ink in (part,255-part):
            low,high=np.percentile(ink,[32,99.36])
            if high-low<16:continue
            for z in (.49,.74):
                m=np.uint8(ink>low+z*(high-low))
                if m.mean()>.40:continue
                for radius in ((1,4) if side=="right"else (3,10)):
                    closed=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,2*radius+1),'u1'))
                    for x,y,a,h,c in cv2.connectedComponentsWithStats(closed)[2][1:]:
                        if (x==0 or y==0 or x+a==part.shape[1]or y+h==part.shape[0] or
                            not 9<=h<=61 or c<.17*a*h or not .29<a/h<10.7):continue
                        wide=a/h>2.15
                        if side=="right":
                            if x>58 or h<12 or wide or not 140<t+y+h*.5<237:continue
                        else:
                            mid=x+l+a*.5
                            if not 47+.10*w<mid<47+.90*w:continue
                            if h>37 or (not wide and a/h>1.75):continue
                        # A screw, solid triangle or divider cannot supply an A/V.
                        tile=m[y:y+h,x:x+a]
                        density=np.mean(tile)
                        if not .10<density<.79:continue
                        left=x+l;top=y+t
                        q=np.array([left,top,left+a,top+h])
                        if any(max(abs(x[0]-q))<2 for x in rects):continue
                        rects.append((q,side,tile))
    return patch,mat,rects[:54]

def captions(image,d,folder,expired,debug=None):
    """Verify suffixes and printed legends. Upper and lower captions must be words
    or a complete shaped glyph, to distinguish V from a triangular alignment mark.
    """
    patch,m,entries=aligned_words(image,d)
    if not entries or expired():return []
    words=printed(patch,[er.lt.pose(x[0])for x in entries],folder,expired)
    good=[]
    for index,unit,models,score,token in words:
        rect,side,mask=entries[index];h,w=mask.shape
        if debug is not None:debug.append((unit,side,models,score,token,rect.tolist(),er.letter(mask)))
        glyph=len(token)==1
        if side!="right" and not glyph and len(token)<3:continue
        if side!="right" and not glyph and w/h<2.18:continue
        if side!="right" and glyph:
            if models<3 or score<.94 or not .47<w/h<1.76:continue
            # Distinct strokes across the open end. Position symbols are often solid triangles.
            if unit in ("A","V"):
                gap=mask[round(.14*h):round(.45*h),round(.41*w):round(.60*w)]
                if unit=="A":gap=mask[round(.65*h):round(.93*h),round(.41*w):round(.60*w)]
                if not gap.size or gap.mean()>.55:continue
        x,y,r,b=rect
        box=cv2.perspectiveTransform(np.float32([[[x,y],[r,y],[r,b],[x,b]]]),np.linalg.inv(m))[0]
        if not er.valid(box,True):continue
        if np.min(box)<0 or np.max(box/image.shape[1::-1])>1.:continue
        good.append(dict(unit=unit,unit_evidence="local_control_lettering",unit_bbox=er.bounds(box,image.shape[1::-1]),
           unit_checks=dict(position=side,models=models,score=score,glyph=token)))
    return good


def family_unit(image,group,folder,expired):
    from .instrument_scene import same
    if expired():return
    letter=active_letter(image,group,folder,expired)
    if letter:return letter
    proposals=[]
    for j,d in enumerate(group[:4]):
        if expired():return
        entries=captions(image,d,folder,expired)
        alt=compact_led.labels(image,d,folder,expired)
        if alt and (alt["unit_checks"]['position']=="right" or
                (alt['unit_checks']['models']==3 and alt['unit_checks']['score']>.98 and
                 alt['unit']in ('A','V') and any(t['unit']==alt['unit']for t in entries))):
            entries.append(alt)
        for row in entries:
            loc=next((s for s in proposals if same(s[0][0]['unit_bbox'],row['unit_bbox']) and
                      s[0][0]['unit']==row['unit']),None)
            if loc is None:proposals.append([(row,j)])
            elif j not in {t[1]for t in loc}:loc.append((row,j))
    usable=[]
    for values in proposals:
        row=max((r for r,_ in values),key=lambda t:(t["unit_checks"]["models"],t["unit_checks"]["score"]))
        checks=row['unit_checks']
        if len(values)<2:
            if checks['position']!='right' or checks['models']<3 or checks["score"]<.975:continue
        if checks['models']<3 and len(values)<2:continue
        usable.append(dict(row,unit_checks=dict(checks,views=len(values))))
    if len({x['unit']for x in usable})==1:
        return max(usable,key=lambda z:(z['unit_checks']['views'],z['unit_checks']['models'],z['unit_checks']['score']))



def reflection(rows):
    """A distorted unlabelled duplicate of a decimal row is not another meter.

    Do not collapse identical values on two similar, separate instruments.
    """
    def mirror(a,b):
        if a.get('unit') or '.' in a['text'] or '.' not in b['text']:return False
        if a['text']!=b["text"].replace('.',''):return False
        u,v=np.array(a['bbox']),np.array(b['bbox'])
        w,h=u[2:]-u[:2];W,H=v[2:]-v[:2]
        if min(w,h,W,H)<=0:return False
        x,y=(u[2:]+u[:2]-v[2:]-v[:2])*.5
        return abs(x)<.47*max(w,W) and 0.7*h<abs(y)<5*h and h>1.58*H and .61<w/W<1.63
    return [r for r in rows if not any(mirror(r,b)for b in rows if b is not r)]


def measure(image,group,votes,folder,expired,*,data=None,patterns=()):
    from . import lcd_topology
    if data is None:data=confirm(group,votes)
    if not data or expired():return
    word,d,checks=data
    dims=image.shape[1::-1]
    box=er.bounds(d['poly'],dims)
    from .physical_invariants import is_unit_physically_valid
    info,conflict=lcd_topology.control_letter(image,group,folder,expired)
    if info and not is_unit_physically_valid(float(word), info.get('unit')):
        info = None
    if not info:info=dict(unit=None,unit_conflict=True)if conflict else dict(unit=None)
    if expired():return
    if not info.get('unit') and lcd_topology.inconsistent_display(data,votes,patterns):return
    if d.get('stage') and d['height']<16 and sum(c.isdigit() for c in word)<3 and not info.get('unit'):return
    if '.'not in word and not info.get('unit') and checks['light']<10 and checks['ink']<16:return
    if checks.get('conflicting_sign') or checks.get('edge_consensus_only'):
        info=dict(info,review_required=True,optical_only=True)
    if checks.get('observed_centers'):
        # An end cell may fall outside the proposal. Keep the original
        # quadrilateral and publish a separate extent covering its evidence.
        xy=np.asarray(checks['observed_centers'],float)
        margin=.08*d['height']/np.asarray(dims)
        box=np.clip(np.r_[np.minimum(box[:2],xy.min(0)-margin),
                          np.maximum(box[2:],xy.max(0)+margin)],0.,1.).tolist()
    return inspection_result(dict(kind="digital",status="candidate",text=word,value=float(word),
        bbox=box,screen_bbox=box,display_corners=(d['poly']/dims).tolist(),**info,
        sequence_checks=checks,read_path="control_window",confidence=round(min(checks['median'],d["conf"]),4),
        experimental=True,instrument_type="digital_meter",object_detection="independent_screen",
        estimate_only=True,alarm=None,acceptance_passed=False))


def search(reader,image,already=(),*,detected=None):
    from .instrument_scene import same,location
    from . import lcd_topology,miniature_rows,line_consensus,row_verification
    expired=reader._over_budget
    if expired() or not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<40:return []
    models=getattr(reader,'control_screen',None)
    if not models:return []
    import torch
    detector,field,pin,device=models
    seen=[]
    with torch.inference_mode():
        native=list(keypoints(detector,image,device,expired))
        if expired():return []
        pixel=getattr(reader,'pixel_screen',None)
        probes=[]
        if pixel:
            probes=list(miniature_rows.proposals(pixel[0],image,device,expired,native))
            if not expired():
                probes+=list(miniature_rows.focused(image,(detector,pixel[0]),device,expired,native+probes))
        groups=er.clusters(native+probes)
        if detected is not None:detected.extend(groups[:16])
        patterns=[]
        pending=[]
        for group in groups[:16]:
            if expired():break
            d=group[0]
            if len(group)<2 or d['conf']<.55:continue
            rect=er.bounds(d['poly'],image.shape[1::-1])
            if any(same(q["bbox"],rect) for q in seen):continue
            matched=[r for r in already if same(r.get('screen_bbox')or location(r),rect)]
            if matched and any(r.get('unit')or r.get('kind')!='digital' or r.get('display_state') for r in matched):continue
            votes=read_votes(image,group,(field,pin,device),expired)
            if pixel:
                extra=miniature_rows.read_again(pixel[1],device,image,group[:len(votes)],expired)
            else:extra=[]
            if expired():break
            # Keep the indices aligned with all three optical passes. Two
            # small windows can share one tall, spurious detection.
            if extra and len(extra)==len(votes) and getattr(reader,"line_structure",None):
                observed=group[:len(votes)]
                for indices in line_consensus.regroup(observed):
                    if len(indices)<2 or observed[indices[0]]["conf"]<.55 or expired():continue
                    g,v,e=([seq[j] for j in indices] for seq in (observed,votes,extra))
                    if lcd_topology.all_segments(g[0],v):patterns.append(g[0])
                    data=lcd_topology.resolve(g,v,e)
                    data=row_verification.verify(reader,image,g,v,e,data,device,expired)
                    if data:pending.append((g,v,data))
            else:
                if lcd_topology.all_segments(d,votes):patterns.append(d)
                data=lcd_topology.resolve(group,votes,extra) if pixel else confirm(group,votes)
                if data:pending.append((group,votes,data))
        for group,votes,data in pending:
            if expired():break
            q=measure(image,group,votes,reader.root/'models',expired,data=data,patterns=patterns)
            if q and not any(same(q['bbox'],p['bbox']) for p in seen):seen.append(q)
    return reflection(seen) if not expired() else []


def protected(item):
    return (item.get("selected_channel")is not None or
        any(item.get(k)for k in ("channels","instruments","unit","unit_conflict","observed_unit","value_bounds",
            "display_state","state","alarm","configured_range","active_range","requested_quantity","requested_quantities",
            "station_id","ambiguous_scale","acceptance_passed","ambiguous_target","scale_selection_uncertain",
            "active_terminal","unresolved_dials","calibration_required"))
        or item.get('reason') in ('displayed_setting_or_stored_value','multiple_matching_measurements',
           'requested_quantity_not_visible','unverified_terminal_range','multiple_dials'))


def augment(reader,image,rows):
    from .instrument_scene import same,location
    groups=[]
    for q in search(reader,image,rows,detected=groups):
        matches=[i for i,r in enumerate(rows)if same(r.get("screen_bbox")or location(r),q['bbox'])]
        if not matches:
            rows.append(q)
        elif len(matches)==1:
            i=matches[0]
            old=rows[i]
            if old.get('kind')!='digital' or protected(old) or old.get('status')!='candidate':continue
            same_value=old.get('text')==q['text']
            if same_value and q.get('unit'):
                fields={key:q[key]for key in ('unit','unit_bbox','unit_checks','unit_evidence')}
                rows[i]=inspection_result(dict(old,**fields))
            elif (old.get('object_detection') in ('illuminated_window','illuminated_quadrilateral')
                    and q['text'].startswith('.') and q['text'][1:]==old.get('text')):
                proof=q['sequence_checks']
                if proof['agree']>=2 and proof['raw']>=16 and proof['light']>=14 and proof['share']>.73:
                    rows[i]=q
    from . import small_captions
    small_captions.attach(image,rows,groups,reader.root/'models',reader._over_budget)


def fallback(reader,image,prior):
    """The recovered row may not bypass alarms, station selection or a stored-value flag."""
    if (not isinstance(prior,dict) or prior.get('status')!='unreadable' or prior.get('value')is not None
        or prior.get('text') or reader._over_budget() or protected(prior)
        or prior.get('kind')not in ('unknown','digital','pointer')):return prior
    if prior.get('kind')=='pointer' and (prior.get('needle_body_evidence')or {}).get('direction_reliable'):return prior
    if prior.get("target_face") and prior.get('reason')!='Uncertain dial keypoints':return prior
    groups=[]
    found=search(reader,image,detected=groups)
    if (not found and not reader._over_budget() and prior.get("kind")=='digital'
        and prior.get('reason')=='display_not_found' and not prior.get('displays_found') and groups):
        from . import backlit_segments
        q=backlit_segments.read(image,groups,getattr(reader,'control_screen',None),reader._over_budget)
        if q and not reader._over_budget():return dict(q,previous_reason=prior['reason'])
    if len(found)!=1 or reader._over_budget():return prior
    q=found[0]
    c=q['sequence_checks']
    if (c['agree']<2 or c["high"]<2 or c['raw']<3 or c['median']<.908 or
        c['light']+c['ink']+c['segments']<12 or q['confidence']<.59):return prior
    if not q.get('unit') and ('.'not in q['text'] or c['agree']<3 or c['high']<3):return prior
    if prior.get('reason')=='multiple_displays':
        from .instrument_scene import same
        from .register_context import coverage
        # A row of switches or lamps can generate a second proposal.
        # A second readable value, or a label conflict, is never ignored.
        zone=prior.get("screen_bbox")
        if (not q.get('unit') or c['agree']<4 or c['share']<.65 or prior.get('displays_found')!=2
                or not zone or not(same(zone,q['bbox'])or coverage(q['bbox'],zone)>.9)):return prior
    return dict(q,previous_reason=prior.get('reason'),previous_family=prior.get('kind'))
