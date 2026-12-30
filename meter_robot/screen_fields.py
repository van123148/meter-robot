"""Group visible glyphs into independent LCD quantities without choosing a main row."""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from .measurement_units import UNIT_QUANTITY


@dataclass(frozen=True)
class Mark:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def h(self):
        return self.bottom - self.top

    @property
    def w(self):
        return self.right - self.left

    @property
    def x(self):
        return (self.right + self.left) / 2

    @property
    def y(self):
        return (self.bottom + self.top) / 2

    def crop(self, mask):
        return mask[self.top:self.bottom, self.left:self.right]

    def bounds(self):
        return np.array([self.left, self.top, self.right, self.bottom])


def union(parts):
    return Mark(min(a.left for a in parts), min(a.top for a in parts),
                max(a.right for a in parts), max(a.bottom for a in parts))


def _components(ink, join, *, whole=False):
    groups = cv2.dilate(ink, np.ones((join, join), np.uint8)) if join > 1 else ink
    _, labels, stats, _ = cv2.connectedComponentsWithStats(groups)
    for i, (x, y, w, h, n) in enumerate(stats[1:].tolist(), 1):
        if min(w,h)<2 or n<5 or n<.07*w*h or (not whole and max(w,h)>.94*max(ink.shape)):
            continue
        if join > 1:
            pixels = ink[y:y+h,x:x+w] & np.uint8(labels[y:y+h,x:x+w] == i)
            l,t,w,h = cv2.boundingRect(pixels)
            x += l
            y += t
        if min(w,h) >= 2:
            yield Mark(x,y,x+w,y+h)


def _unit_groups(parts, height):
    # Preserve both small rings of % and the raised degree sign. The whole
    # symbol, including a possible SI prefix, is classified in one pass.
    marks = [m for m in parts if .022*height < m.h < 1.35*height and m.w < 1.5*height]
    for a in marks:
        if a.h < .12*height:
            continue
        near = [b for b in marks if b != a and .10*a.h < b.h <= a.h
                and abs(a.y-b.y) < .98*a.h and abs(a.x-b.x) < 1.1*a.h]
        for n in (1,2):
            for neighbors in combinations(sorted(near, key=lambda b: abs(a.x-b.x))[:4], n):
                g = union((a,*neighbors))
                if .38*g.h < g.w < 2.6*g.h and g.h<1.45*height:
                    yield g


def _temperature(mask):
    """Resolve an open C versus an F from the bottom bar beside a raised ring."""
    h,w=mask.shape
    if not .39 < w/h < 1.80 or h<10:
        return None
    for m in _components(mask,1):
        if not (.10*h<m.h<.51*h and m.x<.44*w and m.y<.38*h and .52<m.w/m.h<1.65):
            continue
        if m.w>=6 and m.h>=6 and np.min(m.crop(mask))==255:
            continue
        # Keep a possible stacked degree sign out of the upright's profile.
        rest=mask.copy()
        rest[m.top:m.bottom,m.left:m.right]=0
        x,y,width,height=cv2.boundingRect(rest)
        if not (.24*h<width<h and .52*h<height and x>=m.left and m.bottom<y+.52*height):
            continue
        tile=cv2.resize(rest[y:y+height,x:x+width],(24,32),interpolation=cv2.INTER_AREA)
        if np.count_nonzero(tile[:,:10].max(1))<22 or not np.any(tile[5:12,:10]):
            continue
        def bar(lo,hi):
            return tile[lo:hi,9:21].mean(axis=1).max()/255
        if bar(0,9)>.56:
            if bar(24,32)>.57 and bar(12,20)<.45:
                return '°C'
            if bar(24,32)<.32 and bar(10,20)>.49:
                return '°F'


def _percent(mask):
    """Two enclosed counters on a descending diagonal and a slash across them."""
    h,w=mask.shape
    if min(w,h)<10 or not .46<w/h<1.65:
        return False
    contours,tree=cv2.findContours(mask,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return False
    circles=[]
    for cnt,link in zip(contours,tree[0]):
        if link[3]<0:
            continue
        x,y,cw,ch=cv2.boundingRect(cnt)
        if .07*h<ch<.57*h and .05*w<cw<.57*w:
            circles.append(((x+cw/2)/w,(y+ch/2)/h))
    if not (any(x<.42 and y<.42 for x,y in circles) and any(x>.58 and y>.58 for x,y in circles)):
        # Small LCD percent marks often use two solid dots.
        parts=list(_components(mask,1,whole=True))
        stems=[m for m in parts if m.h>=.70*h and m.w>=.25*w]
        if len(stems)!=1 or len(parts)!=3:
            return False
        dots=sorted((p for p in parts if p!=stems[0]),key=lambda p:p.y)
        if not (dots[0].x<.38*w and dots[1].x>.62*w and dots[0].y<.35*h and dots[1].y>.65*h
                and all(.12*h<p.h<.53*h and .40<p.w/p.h<1.7 for p in dots)):
            return False
        ys,xs=np.nonzero(stems[0].crop(mask))
        if np.mean(xs[ys<.30*stems[0].h]) - np.mean(xs[ys>.70*stems[0].h]) > .32*stems[0].w:
            return True
    patch=cv2.resize(mask,(32,32),interpolation=cv2.INTER_AREA)
    return sum(patch[y, max(1,25-y):min(32,39-y)].max()>100 for y in range(7,25))>=14


def _masks(gray, anchor):
    # Otsu and adjacent cuts use the same local foreground and background.
    level, _ = cv2.threshold(anchor,0,255,cv2.THRESH_OTSU)
    dark,light = np.percentile(anchor,(6,86))
    if light-dark < 22:
        return
    if not dark < level < light:
        level = (dark+light)/2
    for fraction in (0,.1,-.1):
        cut = level + fraction*(light-dark)
        yield np.uint8(gray <= cut)*255


def glyphs(gray, height, classifier, anchor=None):
    batches = []
    patches = []
    for ink in _masks(gray,gray if anchor is None else anchor):
        parts = list(_components(ink,1))
        if len(parts)>280:
            continue
        proposals=set(parts)
        for scale in (.032,.055,.09):
            proposals.update(_components(ink,max(3,round(scale*height))))
        marks=sorted((m for m in proposals if .11*height<m.h<1.75*height
                      and .045<m.w/m.h<1.76 and m.h>=6),key=lambda m:(m.left,m.top,m.h,m.w))
        if len(marks)>140:
            continue
        extras=set(_unit_groups(parts,height)).difference(marks)
        if len(extras)>220:
            continue
        units=sorted(extras,key=lambda m:(m.left,m.top,m.h,m.w))
        start=len(patches)
        patches.extend(m.crop(ink) for m in marks+units)
        batches.append((ink,parts,marks,units,start))
    guesses=classifier.classify(patches)
    for ink,parts,marks,units,start in batches:
        digits=[]
        labels=[]
        for i,m in enumerate(marks+units):
            ch,prob,margin=guesses[start+i]
            if m.h>=.10*height and .40*m.h<m.w<1.82*m.h:
                mask=patches[start+i]
                if ch in ('°C','°F','other','F','%') or i>=len(marks):
                    shape=_temperature(mask)
                    if shape:
                        labels.append((m,shape,1.))
                        continue
                if _percent(mask):
                    labels.append((m,'%',1.))
                    continue
            if prob < .65 or margin < .32:
                continue
            if ch.isdigit() and i < len(marks) and .30*height<m.h and m.w<.92*m.h:
                digits.append((m,ch,prob))
            elif ch in UNIT_QUANTITY and m.w>.27*m.h:
                labels.append((m,ch,prob))
        # A slash and its upper dot alone can resemble a letter with a
        # degree sign. Prefer the entire visible symbol to nested fragments.
        labels=[(m,u,s) for m,u,s in labels if not any(
            other!=m and other.w*other.h>m.w*m.h and _overlap(m,other)>.92
            and prob>=s and symbol=='%' for other,symbol,prob in labels)]
        yield ink,parts,digits,labels


def _overlap(a,b):
    w=max(0,min(a.right,b.right)-max(a.left,b.left))
    h=max(0,min(a.bottom,b.bottom)-max(a.top,b.top))
    return w*h/min(a.w*a.h,b.w*b.h)


def _digits(cells):
    # Prefer a complete glyph to its constituent vertical bars.
    found=[]
    for m,c,prob in sorted(cells,key=lambda q:q[2]*q[0].h,reverse=True):
        if any(_overlap(m,other)>.52 for other,_,_ in found):
            continue
        if c=='1' and m.w>.38*m.h:
            continue
        found.append((m,c,prob))
    return sorted(found,key=lambda t:t[0].left)


def _point(parts, a, b):
    for p in parts:
        if (a.right-.08*a.h <= p.x <= b.left+.08*a.h and abs(p.y-a.bottom)<.18*a.h
                and .025*a.h <= min(p.w,p.h) <= max(p.w,p.h) <= .22*a.h and .30 < p.w/p.h < 2):
            return True
    return False


def _lines(cells, parts):
    # A smaller digit belongs to the previous register only after a decimal
    # point on the baseline. A separate column must retain its own unit.
    for i,(first,char,prob) in enumerate(cells):
        if prob<.76:
            continue
        last=first
        line=[first]
        text=char
        for next_cell,c,score in cells[i+1:]:
            if next_cell.left-last.right>.87*first.h:
                break
            if next_cell.x<=last.x or next_cell.left < last.right-.17*first.h:
                continue
            point=_point(parts,last,next_cell)
            same_level=(.73*last.h<next_cell.h<1.37*last.h
                        and abs(next_cell.y-last.y)<.28*last.h)
            small_fraction=(point and .30*first.h<next_cell.h<.90*first.h
                            and abs(next_cell.bottom-last.bottom)<.23*first.h)
            if not (same_level or small_fraction):
                continue
            if score<.78 or (point and '.' in text):
                break
            if point:
                text+='.'
            text+=c
            line.append(next_cell)
            last=next_cell
            if len(line)>8:
                break
            sign=any(0<first.left-p.right<.63*first.h and .15*first.h<p.w<.62*first.h
                     and .035*first.h<p.h<.20*first.h and p.w>1.65*p.h
                     and abs(first.y-p.y)<.13*first.h for p in parts)
            yield union(line),('-' if sign else '')+text


def _label_for(row, labels):
    choices=[]
    for m,u,score in labels:
        if not .10*row.h <= m.h <= 1.28*row.h or score < .82:
            continue
        gap=(m.left-row.right)/row.h
        offset=(m.y-row.y)/row.h
        beside=-.08<=gap<=.92 and abs(offset)<.65
        above=-.65<=gap<.1 and m.right>row.right-.32*row.h and -.96<offset<-.18 and m.h<.56*row.h
        below=(-.90<=gap<.05 and m.x>=row.left and .44<offset<1.04 and m.h<.67*row.h)
        if not (beside or above or below):
            continue
        distance=max(0,gap)+.42*abs(offset)
        choices.append((score-.19*distance,m,u))
    if choices:
        _,m,unit=max(choices,key=lambda q:(q[0],q[1].w))
        return m,unit
    return None,None


def _from_anchor(box, text, digits, parts):
    """A register terminating in a smaller fractional digit can be split by the base detector."""
    if '.' not in text:
        suffix=[(m,c) for m,c,prob in digits if prob>.78
                and -.06*box.h < m.left-box.right < .55*box.h and .29*box.h<m.h<.87*box.h
                and abs(m.bottom-box.bottom)<.20*box.h and _point(parts,box,m)]
        if len(suffix)==1:
            m,c=suffix[0]
            return union([box,m]),text+'.'+c
    return box,text


def _roi(image, prior):
    h,w=image.shape[:2]
    scale=np.array([w,h,w,h])
    boxes=[np.array(a['bbox'])*scale for a in [prior]+(prior.get('channels')or[])
           if a.get('bbox') is not None and len(a['bbox'])==4 and a.get('value') is not None]
    if not boxes:
        return
    tallest=max(boxes,key=lambda a:a[3]-a[1])
    height=tallest[3]-tallest[1]
    if height<10:
        return
    if prior.get('screen_bbox') is not None:
        boxes.append(np.array(prior['screen_bbox'])*scale)
    left,top=np.min(boxes,axis=0)[:2]
    right,bottom=np.max(boxes,axis=0)[2:]
    padding=height*np.array([-.80,-1.45,1.50,1.45])
    crop=np.array([left,top,right,bottom])+padding
    l,t,r,b=np.rint(np.clip(crop,0,scale)).astype(int)
    if l>=r or t>=b:
        return
    gray=cv2.cvtColor(image[t:b,l:r],cv2.COLOR_BGR2GRAY)
    ratio=min(1.,110/height,720/max(gray.shape))
    gray=cv2.resize(gray,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
    origin=np.array([l,t,l,t])
    x,y,x1,y1=np.rint((tallest-origin)*ratio).astype(int)
    anchor=gray[y:y1,x:x1]
    if min(anchor.shape)<6:
        return
    hints=[]
    for ch in prior.get('channels') or []:
        if ch.get('read_path')!='measurement_row' or not ch.get('text') or not ch.get('bbox'):
            continue
        box=Mark(*np.rint((np.asarray(ch['bbox'])*scale-origin)*ratio).astype(int).tolist())
        hints.append((box,ch['text']))
    return gray,height*ratio,anchor,hints,lambda m:np.clip((m.bounds()/ratio+origin)/scale,0,1).tolist()


def read_fields(image, prior, classifier):
    region=_roi(image,prior)
    if region is None:
        return []
    gray,height,anchor,hints,normalize=region
    groups=[]
    for view,(ink,parts,nums,labels) in enumerate(glyphs(gray,height,classifier,anchor)):
        cells=_digits(nums)
        lines=list(_lines(cells,parts))
        optical=set(lines)
        for m,text in hints:
            if not any(_overlap(m,q)>.8 and abs(m.right-q.right)<.2*m.h for q,_ in lines):
                lines.append(_from_anchor(m,text,cells,parts))
        candidates=sorted(lines,key=lambda q:len(q[1]),reverse=True)
        taken=[]
        for m,text in candidates:
            if any(_overlap(m,a)>.50 for a in taken):
                continue
            taken.append(m)
            unit_box,unit=_label_for(m,labels)
            group=next((g for g in groups if _overlap(g[0][0],m)>.56 and g[-1][-1]!=view),None)
            if group is None:
                group=[]
                groups.append(group)
            degree=unit in ('°C','°F') and _temperature(unit_box.crop(ink))==unit
            group.append((m,text,unit_box,unit,degree,(m,text) in optical,view))
    result=[]
    for g in groups:
        text,votes=Counter(q[1] for q in g).most_common(1)[0]
        if votes<2:
            continue
        row=next(q for q in g if q[1]==text)
        units=Counter(q[3] for q in g if q[1]==text and q[3])
        unit=unit_box=None
        if units and units.most_common(1)[0][1]>=2:
            unit=units.most_common(1)[0][0]
            unit_box=normalize(next(q[2] for q in g if q[3]==unit))
        result.append(dict(text=text,value=float(text),bbox=normalize(row[0]),unit=unit,
                           unit_bbox=unit_box,views=votes,
                           digit_confirmed=sum(q[1]==text and q[5] for q in g)>=2,
                           degree_confirmed=sum(q[3]==unit and q[4] for q in g)>=2))
    return result
