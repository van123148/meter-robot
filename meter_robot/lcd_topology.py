"""Optical checks for mixed reflective LCDs and small illuminated rows.

Work on the detected line in sensor coordinates. No reference ranges, test
identifiers, values from other gauges or assumed units are used here.
"""
from collections import Counter
import cv2
import numpy as np

from . import emitting_rows as er

def _raw(votes, minimum=.76):
    for i,row in enumerate(votes):
        for s,c,kind,j,mode in row:
            if kind=='raw' and c>minimum:
                yield i,s,c,j


def all_segments(detection, votes):
    """A test-pattern line has the sign and every bar of every cell lit.
    This by itself cannot disprove a measurement. Only use as secondary
    evidence next to another internally inconsistent row.
    """
    if detection.get('category')!=1:return False
    words=list(_raw(votes))
    def fully_lit(s):
        body=s.lstrip('-')
        return len(body)>=3 and all(c=='8' for c in body)
    all_on=[(i,s)for i,s,c,j in words if fully_lit(s) and c>.9]
    signed={i for i,s in all_on if s.startswith('-')}
    return len(signed)>=2 and len(all_on)>=max(10,.61*len(words))


def adjacent(larger,smaller):
    """Require alignment in both axes, including the perspective of the printed row."""
    u=larger['poly'];v=smaller['poly']
    if not er.parallel(u,v):return False
    x=(u[1]+u[2]-u[0]-u[3])*.5
    y=(u[3]+u[2]-u[0]-u[1])*.5
    frame=np.stack((x,y),axis=1)
    if abs(np.linalg.det(frame))<1:return False
    left,right,_,_=np.linalg.solve(frame,(v-u.mean(0)).T).T
    center=np.linalg.solve(frame,v.mean(0)-u.mean(0))
    return bool(abs(center[0])<.36 and -.5<left[0] and right[0]<.52 and
                .25<smaller["height"]/larger['height']<.89 and .49<abs(center[1])<1.36)


def inconsistent_display(row, votes, patterns):
    """A static illustration or self-test may show all prefixes simultaneously.

    A secondary line with every segment lit AND competing decimal placements
    for the same primary digits invalidates this unlabelled integer. Never
    apply this to an isolated row, to a row with a verified unit, or solely
    because the result contains repeated digits.
    """
    word,d,checks=row
    if d.get('category')!=1 or not patterns or '.' in word or checks['light']>0:return False
    alternatives=[(i,s) for i,s,c,j in _raw(votes) if '.' in s and s.replace('.','')==word]
    if len({i for i,_ in alternatives})<2:return False
    return any(adjacent(d,other) for other in patterns)


def small_letters(image,d):
    """Find dark annunciators near the upper or lower edge or following the row.
    Search across the edge so a one-pixel tilt does not cut the unit in two.
    Keep nearby letters attached to their SI prefix.
    """
    tile,w,m=er.map_tile(image,d)
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    local=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    depth=cv2.subtract(local,gray)
    low,high=np.percentile(gray[41:107,47:47+w],[6,74])
    if (high-low)<33:return tile,m,[]
    rects=[]
    for fraction in (.36,.56,.69):
        ink=np.uint8(depth>max(17,(high-low)*fraction))
        # Small digit strokes are excluded by retaining all contacts to the main row.
        joined=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((2,5),'u1'),anchor=(2,0))
        for x,y,a,h,area in cv2.connectedComponentsWithStats(joined)[2][1:].tolist():
            y+=1
            if not (7<=h<=24 and 4<=a<=52 and .42<=a/h<=2.64 and area>=19):continue
            if y<3 or y+h>144:continue
            mx=x+.5*a;my=y+.5*h
            if 47+w<=x+3<=47+w+32 and 39<my<111:side='right'
            elif 47+.18*w<mx<47+w+10 and 13<=my<=34 and y+h<=44:side='above'
            elif 47+.18*w<mx<47+w+10 and 113<=my<=136 and y>=104:side='below'
            else:continue
            rect=np.array((x,y,x+a,y+h))
            raw=ink[y:y+h,x:x+a]
            if not .14<raw.mean()<.77:continue
            # Check for a detached faint prefix at a lower threshold.
            edge=depth[y:y+h,max(0,x-round(h*.95)):max(0,x-1)]
            if edge.size and np.count_nonzero(edge>max(14,(high-low)*.28))>.096*h*h:continue
            if any(np.max(abs(r-rect))<2 for r,_,__ in rects):continue
            rects.append((rect,side,raw))
    return tile,m,rects[:16]


def glyph_ends(mask,word):
    if word not in ('V','A'):return True
    v=cv2.resize(np.float32(mask if word=='V' else mask[::-1]),(12,12),interpolation=cv2.INTER_AREA)
    return bool(v[:5,:5].max()>.62 and v[:5,-5:].max()>.62 and v[8:,3:9].max()>.67
                and v[1:5,5:7].mean()<.38 and v[8:,:2].mean()<.46 and v[8:,-2:].mean()<.46)


def suffix(image,group,folder,expired):
    """Accept small legends only after agreement on glyph, prefix and position."""
    from . import field_rows as ff
    from .instrument_scene import same
    if not group or group[0]['height']<30:return
    cluster=[]
    for i,d in enumerate(group[:5]):
        if expired():return
        tile,m,entries=small_letters(image,d)
        if not entries:continue
        words=ff.printed(tile,[er.lt.pose(r)for r,_,__ in entries],folder,expired)
        for j,unit,n,score,word in words:
            if n<3 or score<.955 or word!=unit:continue
            rect,side,mask=entries[j]
            if not glyph_ends(mask,word):continue
            unit,rect=prefix_word(tile,rect,word,folder,expired)
            if not unit:continue
            x,y,r,b=rect
            box=cv2.perspectiveTransform(np.float32([[[x,y],[r,y],[r,b],[x,b]]]),np.linalg.inv(m))[0]
            if np.min(box)<0 or np.max(box/image.shape[1::-1])>1.:continue
            if not er.valid(box,True):continue
            bounds=er.bounds(box,image.shape[1::-1])
            match=next((c for c in cluster if c['unit']==unit and same(bounds,c['unit_bbox'])),None)
            if match is None:
                match=dict(unit=unit,unit_bbox=bounds,unit_evidence="small_lcd_annunciator",
                    unit_checks=dict(position=side,models=n,score=score,glyph=unit,detached=unit!=word),seen=set())
                cluster.append(match)
            match['seen'].add(i)
    good=[]
    for c in cluster:
        count=len(c.pop('seen'))
        c['unit_checks']['views']=count
        if count>=2:good.append(c)
    if len({x['unit'] for x in cluster})>1:return
    if len({x['unit'] for x in good})==1:
        return max(good,key=lambda t:(t['unit_checks']['views'],t['unit_checks']['score']))


def _normal(s):
    return s.lstrip('-').replace('.','')


def uncertain_edge(text, raw, extra):
    """A narrow last 1 can fall out of the original quadrilateral."""
    left=list(_raw(raw))
    both=left+list(_raw(extra,.72))
    base=[p for p in both if p[1]==text]
    alternatives={s for i,s,c,j in both if _normal(text)+'1'==_normal(s)}
    for other in alternatives:
        longer=[i for i,t,c,j in left if t==other]
        broad=any(j>=10 and s==other for i,s,c,j in left)
        n=sum(s==other for i,s,c,j in both)
        if (len(longer)>=3 and broad and len(set(longer))>=2)or (n>=12 and n>len(base)*.14):return True
    if '.' in text:
        plain=text.replace('.','')
        votes=sum(p[1]==plain for p in left)
        if votes>=5 and votes>.14*sum(p[1]==text for p in left) and sum(t==plain for _,t,_,_ in both)>.34*len(base):
            support=Counter(k for row in raw for t,c,k,j,m in row if t==text and c>.91)
            other=Counter(t for _,t,_,_ in _raw(extra))
            if not (min(support['ink'],support['segments'])>=12 and other[text]>=24
                and other[text]>=4*other[plain]):return True
        if len(_normal(text))>=4 and not any(t==text for _,t,_,_ in _raw(extra,.775)):return True
    return False


def intact(group,raw,pix,prior):
    """Give more weight to a complete untrimmed number when thresholding
    removed the far end. Different crops of the same view are correlated.
    Require spatial agreement across views AND two recognizers.
    """
    a=list(_raw(raw));b=list(_raw(pix))
    if not a or not b:return
    votes=Counter(t for i,t,c,j in b)
    word,count=votes.most_common(1)[0]
    if '.'not in word or len(_normal(word))<3:return
    if prior:
        short=prior[0]
        if word==short or not word.startswith(short) or len(word)-len(short)>3:return
    first=[p for p in a if p[1]==word];second=[p for p in b if p[1]==word]
    seen={i for i,_,_,_ in first}&{i for i,_,_,_ in second}
    if len(seen)<2 or len({group[i]['resolution']for i in seen})<2:return
    single=Counter(s for i,s,c,j in a)
    if single.most_common(1)[0][0]!=word or count<.70*len(b) or count<17:return
    both=first+second
    tight=sum(j in (0,1,2,4,5)for _,_,_,j in both)
    expanded=sum(j in (7,8,9)for _,_,_,j in both)
    right=sum(j in (10,11)for _,_,_,j in both)
    if tight<8 or right<3:return
    med=float(np.median([c for _,_,c,_ in both]))
    high={i for i,s,c,j in both if c>.9}
    if med<.90 or len(high)<2:return
    contour=Counter(m for row in raw for t,c,m,j,z in row if t==word)
    lit=contour["light"]+contour["bound"]
    peak=max(group[i]['conf']for i in seen)
    if peak<.62:return
    shares=[len(first)/len(a),count/len(b)]
    if max(group[i]['height']for i in seen)<28:
        # An extra scale with a faint corner is allowed if both raw models
        # also agree with the independently isolated emission.
        if (med<.94 or lit<12 or len(first)<16 or min(shares)<.84 or
            any(group[i]['conf']<.40 for i in seen)):return
    else:
        if (med<.937 and min(contour['ink'],contour['segments'])<12):return
        if len(seen)<3 or count<32 or shares[0]<.45 or shares[1]<.77:return
        if len(first)<20 and (contour["segments"]<8 or contour["ink"]<8 or len(first)<6):return
    if uncertain_edge(word,raw,pix):return
    d=max((group[i]for i in seen),key=lambda t:t['conf'])
    proof=dict(localized=len(group),agree=len(seen),high=len(high & seen),raw=len(first),
        second_raw=count,narrow=tight,wide=expanded,ink=contour['ink'],segments=contour['segments'],
        light=lit,share=round(len(both)/(len(a)+len(b)),4),median=round(med,4),
        contested=bool(prior),untrimmed=True)
    return word,d,proof


def resolve(group,raw,pix):
    from . import field_rows as ff
    q=ff.confirm(group,raw)
    if not pix:return q
    original=intact(group,raw,pix,q)
    if original:return original
    small=group[0]['height']<=29
    if not small:return q
    if not q:
        alternative=[[p for p in v if p[2]!='raw']+[p for p in u if p[1]>.76]for v,u in zip(raw,pix)]
        q=ff.confirm(group,alternative)
        if q:q[2]['second_reader']=True
    if q and not uncertain_edge(q[0],raw,pix):return q


def adjoining_prefix(tile,rect):
    """A detached m/µ/k glyph can be up to two cap heights away.
    Inspect small components next to the suffix without eating the final digit.
    """
    x,y,r,b=map(int,rect)
    h=b-y
    if h<6 or x<2:return None
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    left=max(0,x-round(3.12*h))
    top=max(0,y-round(1.0*h))
    end=min(len(gray),b+round(.92*h))
    cut=gray[top:end,left:r]
    bg=np.percentile(cut,76)
    ink=np.percentile(gray[y:b,x:r],12)
    if bg-ink<16:return None
    options=[]
    for z in (.30,.44,.56):
        mask=np.uint8(cut<bg-z*(bg-ink))
        _,_,box,ctr=cv2.connectedComponentsWithStats(mask)
        for a,v,u,k,n in box[1:].tolist():
            l=a+left;t=v+top
            if a<1 or v<1 or v+k>=len(cut) or l+u>x:continue
            if not (.36*h<=k<=1.4*h and .22*h<=u<=1.65*h and n>=max(4,.072*h*h)):continue
            if x-l-u>1.96*h or not y+.24*h<t+.5*k<b+.25*h or t+k<y+.51*h:continue
            if t<y-.34*h or t+k>b+.72*h or n/(k*u)>.94:continue
            if n/(k*u)>.83 and u<.37*h:continue
            options.append((l,t,l+u,t+k))
    if not options:return None
    l,t,right,bottom=max(options,key=lambda a:(a[2],a[2]-a[0]))
    nearby=[q for q in options if abs(q[0]-l)+abs(q[2]-right)<.54*h]
    if len(nearby)<2:return False
    return list(np.int32(np.rint(np.median(nearby,0))))


def joint_chip(tile,rect,prefix):
    x,y,r,b=map(int,rect)
    l,t,f,a=map(int,prefix)
    # Repack with a narrow space matching the unit recognizers' typography.
    # Each real glyph keeps its original pixels and relative baseline.
    top=min(y,t);bottom=max(b,a)
    h=bottom-top
    chip=tile[max(0,top-h):bottom+h,l:r]
    bg=np.percentile(chip.reshape(-1,3),78,axis=0)
    w=f-l+max(1,round(.1*h))+r-x
    result=np.full((h*3,w+2*h,3),bg,dtype='u1')
    result[h:h+h,h:h+f-l]=tile[top:bottom,l:f]
    result[h:h+h,h+w-r+x:h+w]=tile[top:bottom,x:r]
    return result,(h,h,w+h,2*h),(l,top,r,bottom)


def prefix_word(tile,rect,symbol,folder,expired):
    from . import field_rows as ff
    if symbol not in ('V','A','Ω','W','F'):return symbol,rect
    prefix=adjoining_prefix(tile,rect)
    if prefix is None:return symbol,rect
    if prefix is False:return None,None
    sample,box,whole=joint_chip(tile,rect,prefix)
    scores=ff.printed(sample,[er.lt.pose(box)],folder,expired)
    reliable=[u for _,u,n,c,s in scores if n==3 and c>.92 and len(u)>1 and u.endswith(symbol)]
    if len(reliable)==1:return reliable[0],whole
    return None,None


def isolated_shapes(tile,w):
 gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY).astype('f')
 lo,bg=np.percentile(gray[38:110,47:47+w],[10,79])
 if bg-lo<18:return []
 gray=cv2.GaussianBlur(gray,(3,3),.68)
 depth=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,37)))-gray
 x0=47+w
 samples=[]
 for th in (.36,.44,.52,.61):
    ink=np.uint8(depth>th*(bg-lo))
    n,labels,stats,ctr=cv2.connectedComponentsWithStats(ink)
    for i,(x,y,a,h,c)in enumerate(stats[1:].tolist(),1):
        if not (x0-6<=x<=x0+40 and 26<=h<=70 and 38<=y and y+h<=131
             and .42<a/h<1.25 and .2<c/(a*h)<.72):continue
        data=np.uint8(labels[y:y+h,x:x+a]==i)
        samples.append((th,[x,y,x+a,y+h],data))
 return samples

def separated_glyph(image,group,folder,expired):
    """A dark A or V touching a rim can be separated by local ink contrast.

    Require a suffix keypoint, the open end of the glyph, votes from distinct
    optical views, and agreement over thresholds. Keep nearby prefixes intact.
    """
    from . import field_rows as ff
    from .instrument_scene import same
    if not group or group[0].get("category")!=1:return
    good=[]
    for i,d in enumerate(group[:6]):
        if expired():return
        if d.get("unit_quad")is None or d.get("unit_score",0)<.83 or d["height"]<21:continue
        tile,w,m=er.map_tile(image,d)
        z=cv2.perspectiveTransform(np.float32([d["unit_quad"]]),m)[0]
        x,y=z.mean(axis=0)
        if not (w+51<x<w+130 and 39<y<113):continue
        options=[]
        for th,(l,t,r,b),mask in isolated_shapes(tile,w):
            h=b-t;u=r-l
            if (not l-.18*u<x<r+.18*u or not t-.22*h<y<b+.22*h
                or h<26 or min(l,t)<4 or b>len(tile)-4):continue
            for symbol in ('V','A'):
                if glyph_ends(mask,symbol):
                    options.append((symbol,(l,t,r,b),mask))
        if len(options)<2 or len({s for s,_,_ in options})!=1:continue
        used=[]
        for symbol,rect,mask in options:
            if expired():return
            l,t,r,b=rect
            h=b-t;u=r-l
            # A mark where an SI prefix might be is deliberately not erased.
            if adjoining_prefix(tile,rect) is not None:continue
            chip=np.full((h*3,u+2*h,3),209,'uint8')
            chip[h:2*h,h:h+u]=np.where(mask[...,None],39,209)
            tags=[dict(xy=np.array([h+.5*u,h*1.5]),axes=np.diag([u*k,h*k]))for k in (.90,1.,1.18)]
            scores=ff.printed(chip,tags,folder,expired)
            if any(unit!=symbol for _,unit,n,c,word in scores):return
            votes=[score for _,unit,n,score,word in scores if n==3 and word==symbol]
            if len(votes)<2 or max(votes)<.94:continue
            box=cv2.perspectiveTransform(np.float32([[[l,t],[r,t],[r,b],[l,b]]]),np.linalg.inv(m))[0]
            if not er.valid(box,True) or np.min(box)<0 or np.max(box/image.shape[1::-1])>1:continue
            used.append((max(votes),symbol,er.bounds(box,image.shape[1::-1])))
        if len(used)<2:continue
        score,symbol,rect=max(used)
        if any(not same(rect,a)for _,_,a in used):continue
        good.append((score,symbol,rect,d.get('resolution'),len(used)))
    if (len(good)<2 or len({e[3]for e in good})<2 or len({e[1]for e in good})!=1):return
    score,symbol,box,_,hits=max(good)
    if not all(same(box,b)for _,u,b,_,_ in good):return
    return dict(unit=symbol,unit_bbox=box,unit_evidence="separated_lcd_suffix",
        unit_checks=dict(position="right",views=len(good),models=3,score=score,glyph=symbol,thresholds=hits))


def control_letter(image,group,folder,expired):
    """Separate the right display legend from units on adjacent rows."""
    from . import field_rows as ff
    from .instrument_scene import same
    first=ff.family_unit(image,group,folder,expired)
    if expired():return None,None
    if first and first.get('unit')not in ('V','A'):return first,None
    smaller=suffix(image,group,folder,expired)
    if smaller and first:
        unit=first["unit"]
        if smaller["unit"]!=unit and same(first['unit_bbox'],smaller['unit_bbox']):
            if smaller['unit'].endswith(unit) and smaller['unit_checks'].get("detached"):return smaller,first
            return None,first
    from . import endcap
    chosen=first or smaller or separated_glyph(image,group,folder,expired)
    return endcap.reconcile(image,group,folder,expired,chosen)
