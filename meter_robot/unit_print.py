"""Read small isolated LCD unit legends and their prefixes from the original screen pixels."""
from functools import lru_cache
import cv2
import numpy as np


def shape(mask):
    return cv2.resize(mask.astype('float32'),(18,24),interpolation=cv2.INTER_AREA).ravel()


@lru_cache(maxsize=1)
def alphabet():
    chars='VACFmunpkM0123456789BDEGHILNORSTWXYZ%µ'
    templates=[];aspect=[]
    for char in chars:
        for face in (cv2.FONT_HERSHEY_SIMPLEX,cv2.FONT_HERSHEY_DUPLEX,cv2.FONT_HERSHEY_TRIPLEX):
            for stroke in (2,4,6):
                tile=np.zeros((94,92),np.uint8)
                cv2.putText(tile,'u' if char=='µ' else char,(10,65),face,1.9,1,stroke,cv2.LINE_8)
                if char=='µ':
                    x,y,w,h=cv2.boundingRect(tile)
                    cv2.line(tile,(x+stroke//2,y+h//2),(x+stroke//2,y+h+max(2,h//4)),1,stroke)
                    if face==cv2.FONT_HERSHEY_SIMPLEX:
                        tile[:]=0
                        cv2.polylines(tile,[np.array([[15,35],[15,61],[41,61],[41,35]],np.int32)],False,1,stroke)
                        cv2.line(tile,(15,58),(15,68),1,stroke)
                x,y,w,h=cv2.boundingRect(tile)
                templates.append(shape(tile[y:y+h,x:x+w]));aspect.append(w/h)
    a=np.stack(templates)
    return chars,a,(a*a).sum(1),np.asarray(aspect)


def letter(mask):
    chars,a,norm,aspect=alphabet();v=shape(mask)
    scores=2*(a@v)/(norm+v@v)-.105*abs(np.log((mask.shape[1]/mask.shape[0])/aspect))
    by_char=scores.reshape(len(chars),-1).max(1);best,second=np.argsort(by_char)[-2:][::-1]
    return chars[best],float(by_char[best]),float(by_char[best]-by_char[second])


def panel_prefix_case(image, box, unit):
    """Check a possible milli/mega OCR substitution against the adjacent capital A or V."""
    if unit not in ('MA', 'MV'):
        return unit
    x, y, right, bottom = np.rint(box).astype(int)
    height = bottom-y
    pad = max(2, round(.12*height))
    patch = image[max(0,y-pad):min(image.shape[0],bottom+pad), max(0,x-pad):min(image.shape[1],right+pad)]
    if height < 8 or patch.size == 0:
        return unit
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray,0,255,cv2.THRESH_OTSU | cv2.THRESH_BINARY)
    if np.median(mask) > 0:
        mask = 255-mask
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    glyphs = sorted((l,t,w,h) for l,t,w,h,area in stats if h >= .34*height and area>=8
                    and 0<l<l+w<mask.shape[1] and 0<t<t+h<mask.shape[0])
    if len(glyphs) == 2:
        l,t,w,h = glyphs[0]
        x2,t2,_,cap = glyphs[1]
        if (0 <= x2-l-w <= .75*cap and abs(t+h-t2-cap) <= .16*cap
                and .50*cap <= h <= .82*cap and w >= .55*cap):
            return 'm' + unit[1:]
    return unit


def raised_prefix(image, row, box):
    """Read a separate SI-prefix cell printed above the A/V at the right end of a register."""
    left,top,right,bottom=map(float,box)
    letter_h=bottom-top
    row_right=row.box[2]
    if (letter_h<5 or not -.18*row.height<left-row_right<.85*row.height
            or (top+bottom)/2<row.box[1]+.60*row.height):
        return None
    h,w=image.shape[:2]
    x=max(0,int(max(row_right-.03*row.height,left-.40*letter_h)))
    y=max(0,int(max(row.box[1]-.10*row.height,top-3.25*letter_h)))
    end=min(w,round(right+2.3*letter_h))
    base=min(h,round(top-.22*letter_h))
    if min(end-x,base-y)<6:
        return None
    patch=cv2.cvtColor(image[y:base,x:end],cv2.COLOR_BGR2GRAY)
    if row.polarity=='light':
        patch=255-patch
    k=max(5,round(.95*letter_h))|1
    bg=cv2.morphologyEx(patch,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    diff=cv2.subtract(bg,patch)
    peak=float(np.percentile(diff,96))
    if peak<10:
        return None
    votes=[]
    for cut in (.36,.43,.50,.57,.64):
        _,ids,stats,_=cv2.connectedComponentsWithStats((diff>max(6.,cut*peak)).astype('uint8'))
        view=[]
        for i,(l,t,dw,dh,n) in enumerate(stats[1:],1):
            if (min(l,t)==0 or l+dw>=end-x or t+dh>=base-y or not .40*letter_h<=dh<=1.05*letter_h
                    or not .44*dh<dw<1.95*dh or n<.22*dw*dh):
                continue
            ch,s,margin=letter(ids[t:t+dh,l:l+dw]==i)
            if ch in ('m','µ','u','k','n','M') and s>=.76 and margin>=.04:
                view.append(('µ' if ch=='u' else ch,np.array([x+l,y+t,x+l+dw,y+t+dh])))
        if len(view)==1:
            votes.append(view[0])
    confirmed=[(u,q) for u,q in votes if sum(v==u and max(abs(q-b))<.32*letter_h for v,b in votes)>=3]
    if confirmed and len({u for u,_ in confirmed})==1:
        return confirmed[0]
    return None


def check_prefix(image,row,unit,box):
    """Some glasses print the prefix below and to the left of a physically separate A or V."""
    if unit not in ('A','V'):return unit,box
    a,t,r,b=map(float,box); sh=b-t
    h,w=image.shape[:2]
    x=max(0,int(a-4.6*sh)); y=max(0,int(t-.55*sh))
    end=min(w,int(a+.15*sh));bottom=min(h,round(b+2.05*sh))
    if end-x<4 or bottom-y<4:return unit,box
    area=cv2.cvtColor(image[y:bottom,x:end],cv2.COLOR_BGR2GRAY)
    if row.polarity=='light':area=255-area
    k=max(5,round(.9*sh))|1
    bg=cv2.morphologyEx(area,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    signal=cv2.subtract(bg,area)
    votes=[]; uncertain=0
    for cut in (.28,.45,.60):
        _,ids,stats,_=cv2.connectedComponentsWithStats((signal>max(6.,np.percentile(signal,95)*cut)).astype('uint8'))
        options=[]
        for i,(l,tt,bw,bh,n) in enumerate(stats[1:],1):
            bx,by=x+l,y+tt
            if (l==0 or tt==0 or bw<2 or .35*sh>bh or bh>1.3*sh or bx+bw>a+.08*sh or
                    n<.14*bh*bw or not .22*bh<bw<2*bh or a-bx-bw>4*sh):
                continue
            ch,score,gap=letter(ids[tt:tt+bh,l:l+bw]==i)
            if ch in ('m','µ','u','k','n','M') and score>.71 and gap>.018:
                options.append(('µ' if ch=='u' else ch,np.array([bx,by,bx+bw,by+bh])))
            elif abs(by+bh/2-(t+b)/2)<.55*sh and a-bx-bw<1.6*sh and not ch.isdigit():
                uncertain+=1
        if len(options)==1:votes.append(options[0])
    raised=raised_prefix(image,row,box)
    for prefix,pbox in votes:
        if sum(p==prefix for p,_ in votes)>=2:
            if raised and raised[0]!=prefix:
                return None,box
            return prefix+unit,np.r_[np.minimum(box[:2],pbox[:2]),np.maximum(box[2:],pbox[2:])]
    if raised:
        prefix,pbox=raised
        return prefix+unit,np.r_[np.minimum(box[:2],pbox[:2]),np.maximum(box[2:],pbox[2:])]
    return (None,box) if uncertain>=2 else (unit,box)


def printed_labels(image,row,other_registers=()):
    hh,ww=image.shape[:2];l,t,r,b=row.box; h=row.height
    x=max(0,int(l+.26*(r-l)));y=max(0,int(t-.65*h))
    right=min(ww,int(r+1.65*h));bottom=min(hh,int(b+.55*h))
    if bottom-y<8 or right-x<8:return [],[]
    g=cv2.cvtColor(image[y:bottom,x:right],cv2.COLOR_BGR2GRAY)
    if row.polarity=='light':g=255-g
    k=max(7,round(.23*h))|1
    bg=cv2.morphologyEx(g,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    diff=cv2.subtract(bg,g)
    peak=np.percentile(diff,94)
    observations=[];prefix_risks=[]
    for fraction in (.31,.49,.63):
        _,ids,stats,_=cv2.connectedComponentsWithStats((diff>max(7.,fraction*peak)).astype('uint8'))
        pieces=[]
        verified_v=set()
        for i,(xs,ys,wid,ht,area) in enumerate(stats[1:],1):
            x0,y0=xs+x,ys+y;cx=x0+wid/2;cy=y0+ht/2
            if (ht<max(3,.035*h) or ht>.50*h or wid<2 or wid>1.25*h or
                    area<.13*wid*ht or xs==0 or ys==0 or xs+wid>=g.shape[1] or ys+ht>=g.shape[0]):
                continue
            if cx<r-.16*h and t+.04*h<cy<b-.06*h:continue
            # A small digit on a separate statistical line can resemble an SI prefix.
            if any(q.box[0]-.08*q.height < cx < q.box[2]+.08*q.height and
                   q.box[1]-.08*q.height < cy < q.box[3]+.08*q.height for q in other_registers):
                continue
            mask=ids[ys:ys+ht,xs:xs+wid]==i
            ch,score,gap=letter(mask)
            if ch in ('V','W','M') and score>=.70 and (ch!='V' or gap<.035):
                # Some displays draw the left arm of V twice. Both strokes converge
                # to one foot; W and M have two separated feet.
                bottom_ink=np.flatnonzero(np.any(mask[max(0,round(.82*ht)):],axis=0))
                if len(bottom_ink) and np.ptp(bottom_ink)<.55*wid:
                    from .lcd_annunciator import classify_unit
                    if classify_unit(mask.astype(np.uint8))=='V':
                        verified_v.add((x0,y0,x0+wid,y0+ht))
            pieces.append((ch,score,gap,np.asarray([x0,y0,x0+wid,y0+ht]),area/(wid*ht)))
        for char,score,margin,box,_ in pieces:
            if tuple(box) in verified_v:
                char='V'
            elif char not in 'VACF' or score<.765 or margin<.035:
                continue
            a,e,z,f=box;sh=f-e
            # Annunciator prefixes may be a separate, lower LCD cell several letter widths away.
            adjacent=[p for p in pieces if not np.array_equal(p[3],box) and
                      -.09*sh<=a-p[3][2]<=max(3.1*sh,.42*h) and
                      abs((p[3][1]+p[3][3]-e-f)/2)<=1.15*sh and p[3][3]-p[3][1]<=1.15*sh]
            # Letters embedded inside an ordinary word such as AUTO are not measurements.
            if any(-.10*sh<q[0]-z<.52*sh and abs((q[1]+q[3]-e-f)/2)<.47*sh
                   and q[3]-q[1]>.5*sh for _,_,_,q,_ in pieces if not np.array_equal(q,box)):
                continue
            put=None;zone=box
            if char in 'AV':
                near=[p for p in adjacent if p[3][3]-p[3][1]>.28*sh and p[3][1]<f-.12*sh]
                if near:
                    prefix_risks.append(box)
                    prefix=max(near,key=lambda p:p[3][2])
                    pchar,ps,pm,pbox,_=prefix
                    if pchar in ('m','µ','u','k','n','M') and ps>=.75 and pm>=.028:
                        put=('µ' if pchar=='u' else pchar)+char
                        zone=np.r_[np.minimum(box[:2],pbox[:2]),np.maximum(box[2:],pbox[2:])]
                else:
                    put=char
            else:
                degree=[p for p in adjacent if .16*sh<=p[3][3]-p[3][1]<=.55*sh and
                        p[3][1]+.5*(p[3][3]-p[3][1])<e+.38*sh and a-p[3][2]<.82*sh
                        and .45<(p[3][2]-p[3][0])/(p[3][3]-p[3][1])<1.75]
                if degree:
                    put='°'+char;zone=np.r_[np.minimum(box[:2],degree[0][3][:2]),box[2:]]
            if put:observations.append((put,score,zone))
    found=[]
    for u,score,box in observations:
        if sum(v==u and max(abs(box-q))<.09*h for v,_,q in observations)>=2:
            if not any(v==u and max(abs(box-q))<.09*h for v,_,q in found):
                found.append((u,score,box))
    return found,prefix_risks
