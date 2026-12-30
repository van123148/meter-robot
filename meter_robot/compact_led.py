"""Localize small and dim LED rows in the native colour planes of an instrument panel."""
from collections import Counter
import cv2
import numpy as np

from . import emitting_rows as er
from . import led_rows
from .measurement_units import inspection_result


def clusters(image,expired):
    """Regional candidates only. A warm table or wire cannot veto an entire red channel."""
    mag=min(1.,1560/max(image.shape[:2]))
    a=cv2.resize(image,None,fx=mag,fy=mag,interpolation=cv2.INTER_AREA) if mag<1 else image
    h,w=a.shape[:2]
    largest=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    for k in [2,0,1]:
        if expired():return
        v=a[:,:,k]
        b,g=[a[:,:,j] for j in range(3) if j!=k]
        t=cv2.subtract(v,cv2.addWeighted(b,.5,g,.5,0.))
        mask=np.uint8((v>60)&(cv2.subtract(v,cv2.max(b,g))>8)&(t>np.maximum(26,v*.20)))
        if mask.sum()<22:continue
        seen=[]
        for height in (10,17,28,46,75):
            if expired():return
            y=round(height*.17)*2+1
            x=round(height*.54)*2+1
            closed=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((y,x),'u1'))
            contours=cv2.findContours(closed,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
            for contour in contours:
                x1,y1,width,bh=cv2.boundingRect(contour)
                if (not .63*height<bh<1.58*height or bh<8 or not 1.19*bh<width<5.65*bh or
                    min(x1,y1,w-x1-width,h-y1-bh)<.12*height):continue
                sy,sx=np.s_[y1:y1+bh,x1:x1+width]
                inside=mask[sy,sx].astype(bool)
                ratio=inside.mean()
                if not .09<ratio<.95:continue
                crop=v[sy,sx]
                background=crop[~inside]
                bd=crop[inside]
                hi=np.percentile(bd,88)
                lo=np.percentile(background,27)
                if np.median(background)>154 or hi-lo<38:continue
                if np.median(largest[sy,sx][~inside])>117:continue
                light=(crop>lo+.55*(hi-lo))&inside
                if not .038<light.mean()<.70:continue
                yy,xx=np.nonzero(light)
                if len(xx)<12 or np.ptp(yy)<.39*bh or np.ptp(xx)<.57*width:continue
                pts=np.float32(np.column_stack((xx+x1,yy+y1)))
                (cx,cy),(bw,dh),angle=cv2.minAreaRect(pts)
                if angle>45:bw,dh=dh,bw;angle-=90
                elif angle< -45:bw,dh=dh,bw;angle+=90
                if dh<5.5 or not 1.27*dh<bw<5.05*dh or abs(angle)>32:continue
                if any(np.hypot(cx-c,cy-z)<.20*dh and abs(bw-l)<.17*bw for c,z,l in seen):continue
                seen.append((cx,cy,bw))
                scale=np.asarray([image.shape[1]/w,image.shape[0]/h])
                ca,sa=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
                mat=np.asarray([[ca,sa],[-sa,ca]])
                poly=([cx,cy]+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*[.5*(bw+1),.5*(dh+1)]@mat)*scale
                yield dict(poly=np.float32(poly),band=k,width=(bw+1)/mag,height=(dh+1)/mag,
                           saturation=round(float(hi-lo),2),angle=float(angle),density=float(ratio))
                if len(seen)>30:break


def chips(image,d):
    tile,w,mat=er.map_tile(image,d)
    k=d['band']
    if er.visible_band(tile,w)!=k:return
    for index,chip in enumerate(er.specimens(tile,w,k)):
        yield chip,0,index
    for ix,(chip,_,mode) in enumerate(er.polished(tile,w,k)):
        yield chip,mode+1,ix


def label_areas(tile,w):
    """Collect compact glyphs to the right and centred captions above or below the same row."""
    # Colour ink may be blue on charcoal. Clip the search to the adjacent band.
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    chroma=cv2.subtract(tile.max(2),tile.min(2))
    layers=[tile.min(2),tile.max(2),gray,chroma,cv2.subtract(tile[:,:,0],tile[:,:,2]),255-gray]
    found=[]
    for side,l,t,r,b in [("right",47+w+3,9,47+w+101,136),
                        ("above",47,-46,47+w,35),("below",47,113,47+w,194)]:
        for plane in layers:
            a=plane[t+50:b+50,l:r]
            lo,hi=np.percentile(a,[43,99.75])
            if hi-lo<14:continue
            for frac in [.48,.68]:
                mask=np.uint8(a>lo+(hi-lo)*frac)
                if mask.mean()>.42:continue
                fill=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,10 if side=='right' else 8),'u1'))
                _,_,stats,_=cv2.connectedComponentsWithStats(fill)
                for x,y,width,height,pixels in stats[1:]:
                    if (x==0 or y==0 or x+width==a.shape[1]or y+height==a.shape[0]or
                        not 9<=height<=48 or not .28<width/height<9 or pixels<.16*width*height):continue
                    if side=='right':
                        if abs(y+t+height/2-74)>26 or x>43 or height<13 or width>2.5*height:continue
                    elif not (.25*w<x+.5*width<.75*w) or height>32:continue
                    rect=np.array([l+x,t+50+y,l+x+width,t+50+y+height],float)
                    if any(np.max(abs(area-rect))<2 for _,area in found):continue
                    found.append((side,rect))
    return found[:22]


def labels(image,d,folder,expired,audit=None):
    wh=image.shape[1::-1]
    _,w,mat=er.map_tile(image,d)
    mat[1]+=50*mat[2]
    patch=cv2.warpPerspective(image,mat,(w+187,248),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    candidates=label_areas(patch,w)
    if not candidates or expired():return
    from . import face_units as fu
    tags=[er.lt.pose(r)for side,r in candidates]
    vocab=dict(VOLTS='V',AMPS='A',VOLT='V',AMP='A',AMPERES='A',
               MILLIAMPERES='mA',MILLIVOLTS='mV',mA='mA',mV='mV',A='A',V='V',kV='kV',kA='kA',
               W='W',kW='kW',Hz='Hz',**{'µA':'µA','µV':'µV','°C':'°C'})
    all_views=[er.lt.inspect_many(patch,tags,folder,expired,e)for e in (False,True)]
    all_views.append(fu.words(patch,tags,folder,expired))
    evidence=[]
    for (side,rect),results in zip(candidates,zip(*all_views)):
        if expired():return
        votes=Counter()
        if audit is not None:audit.append((side,rect.astype(int).tolist(),[(v['word'],v["score"])if v else '-' for v in results]))
        for row in results:
            if not row or row['word']not in vocab:continue
            unit=vocab[row['word']]
            if row['hits']>=6 and row['score']>.65 and row['runner']<.20:votes[unit]+=1
        if not votes:continue
        unit,score=votes.most_common(1)[0]
        if score<2 or len(votes)>1:continue
        x,y,r,b=rect
        q=np.linalg.inv(mat)
        poly=cv2.perspectiveTransform(np.float32([[[x,y],[r,y],[r,b],[x,b]]]),q)[0]
        # Three independent word models can corroborate a short suffix on a
        # low-resolution row. Check its native support, not its resized height.
        if not er.valid(poly,True):
            if (score<3 or side!="right" or not cv2.isContourConvex(poly)
                or cv2.contourArea(poly,oriented=True)<16
                or min(np.linalg.norm(np.roll(poly,-1,axis=0)-poly,axis=1))<3.25
                or min(q["score"]for q in results)<.89):continue
        if np.min(poly)<0 or np.max(poly/wh)>1:continue
        belief=max(z["score"]for z in results if z and vocab.get(z["word"])==unit)
        if belief<.84:continue
        evidence.append((unit,score,side,belief,er.bounds(poly,wh)))
    if not evidence:return
    if any(e[2]=="right" and e[1]==3 and e[3]>.93 for e in evidence):
        evidence=[e for e in evidence if e[2]=="right" or e[1]==3]
    # A suffix independently read as 'A' can also belong to a complete 'mA'.
    # Only absorb it when both hypotheses end at the same physical letter.
    def inside(inner,outer):
        if inner[2]!=outer[2] or inner[2]!="right" or outer[1]<3:return False
        if len(inner[0])!=1 or len(outer[0])!=2 or not outer[0].endswith(inner[0]):return False
        x,y,r,b=inner[-1];l,t,h,u=outer[-1]
        return l<x-.16*(h-l) and abs(r-h)<.27*(h-l) and t<.5*(y+b)<u
    evidence=[e for e in evidence if not any(inside(e,f)for f in evidence)]
    if len({v[0]for v in evidence})!=1:return
    unit,v,side,belief,bb=max(evidence,key=lambda z:(z[1],z[3]))
    return dict(unit=unit,unit_bbox=bb,unit_evidence="associated_led_caption",
                unit_checks=dict(position=side,models=v,score=belief))


def fixed_readout(predictions,variants,other):
    """Verify both ends of a row. A bright speck or connector alone is not a number."""
    valid=lambda s:bool(er.TOKEN.fullmatch(s)and 2<=sum(c.isdigit() for c in s)<=6)
    def votes(pred):return Counter(s for s,c in pred if c>.80 and valid(s))
    body=votes(predictions[:9]);all_votes=votes(predictions)
    corroborate=votes(other)
    if not all_votes:return
    word,count=all_votes.most_common(1)[0]
    strengths=[c for s,c in predictions if word==s]
    raw=body[word]
    ratio=count/max(1,sum(all_votes.values()))
    modes={v[1]for (s,c),v in zip(predictions,variants) if word==s and c>.80 and v[1]}
    if ratio<.62 or count<7 or np.median(strengths)<.91:return
    if (raw<5 or count<10 or len(modes)<2) and (raw<8 or ratio<.83):
        if (len(modes)<2 or count<13 or ratio<.70 or not '.'in word or
            (corroborate[word]<4 and count<18)):return
    if '.' not in word and (len(word)<3 or count<18 or raw<7 or corroborate[word]<6 or ratio<.93):return
    if word.startswith('.') and raw<7:return
    if corroborate:
        second,v=corroborate.most_common(1)[0]
        if (second!=word and v>=7 and v>corroborate[word]*1.5 and
            not (word.startswith('.') and word[1:]==second and raw>=8 and count>=13)):return
    return word,dict(body=raw,support=count,variants=len(predictions),band_count=len(modes),
                    same_clean=corroborate[word],share=round(ratio,3),median=round(float(np.median(strengths)),4))


def read(image,net,clean,device,folder,expired,audit=None):
    import torch
    if not net or not clean or expired():return []
    wh=image.shape[1::-1]
    result=[]
    with torch.inference_mode():
        for d in clusters(image,expired):
            if expired():break
            view=list(chips(image,d))
            if not view:continue
            x=led_rows.tensor_images([t[0]for t in view],device)
            pred=led_rows.decode_runs(net(x))
            if expired():break
            if len([1 for s,c in pred if len(s)>1 and c>.80])<7:continue
            corroboration=led_rows.decode_runs(clean(x))
            q=fixed_readout(pred,view,corroboration)
            if not q:continue
            word,checks=q
            box=er.bounds(d['poly'],wh)
            log=[]if audit is not None else None
            data=labels(image,d,folder,expired,log)or dict(unit=None)
            if audit is not None:audit.append((word,checks,box,log))
            item=inspection_result(dict(kind="digital",status="candidate",text=word,value=float(word),
                bbox=box,screen_bbox=box,display_corners=(d['poly']/wh).tolist(),**data,
                sequence_checks=checks,read_path="small_luminous_digits",confidence=checks["median"],
                experimental=True,instrument_type="digital_meter",object_detection="native_colour_row",
                estimate_only=True,alarm=None,acceptance_passed=False))
            result.append(item)
    kept=[]
    for item in sorted(result,key=lambda p:-(p['sequence_checks']['support']+3*bool(p.get('unit')))):
        if any(er.overlap(item['display_corners']*np.asarray(wh),p['display_corners']*np.asarray(wh))>.5 for p in kept):continue
        kept.append(item)
    return kept
