"""Read a physical needle against consistent numeric labels on the same dial."""
import re
from itertools import combinations
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from .dial_labels import SCALE_NUMBER, ink_colour, printed_unit
from .electrical_bracket import dot_value
from .graduation_review import eligible


COARSE_PATHS = {
    "local_angular_bracket", "occlusion_neighbour_ticks", "numbered_tick_grid",
    "matched_print_shaft_consensus", "trained_face_numbered_grid",
}


def applicable(prior):
    return (eligible(prior) and prior.get("read_path") in COARSE_PATHS
            and prior.get("value") is not None and prior.get("multiplier", 1) == 1
            and not prior.get("selected_channel") and not prior.get("active_terminal")
            and (prior.get("visible_tick_pair") or {}).get("agreeing_views", 0) < 2
            and prior.get("pivot_xy_normalized") is not None and prior.get("tip_xy_normalized") is not None)


def face_view(image, prior, max_side=640):
    h, w = image.shape[:2]
    limits = (prior.get("target_face") or {}).get("bbox") or prior.get("bbox") or [0, 0, 1, 1]
    limits = np.asarray(limits, dtype=float)
    if limits.shape != (4,) or not np.isfinite(limits).all():
        return None
    box = np.rint(np.clip(limits, 0, 1) * [w, h, w, h]).astype(int)
    a, b = box[:2], box[2:]
    if (b-a).min() < 45:
        return None
    size = np.maximum(1, np.rint((b-a) * (max_side / max(b-a)))).astype(int)
    crop = image[a[1]:b[1], a[0]:b[0]]
    photo = cv2.resize(crop, tuple(size), interpolation=cv2.INTER_CUBIC if max(b-a) < max_side else cv2.INTER_AREA)
    src = np.asarray([prior["pivot_xy_normalized"], prior["tip_xy_normalized"]], dtype=float)
    if src.shape != (2, 2) or not np.isfinite(src).all():
        return None
    axis = (src * [w, h] - a) * size / (b-a)
    return photo, axis, box


def tokens(photo, ocr, contrast=False):
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    view = cv2.createCLAHE(2.,(8,8)).apply(gray) if contrast else gray
    raw = ocr.readtext(view, detail=1, paragraph=False, text_threshold=.36, low_text=.18,
                       width_ths=.12, min_size=5, mag_ratio=1.15)
    results = []
    for polygon, word, conf in raw:
        text = word.strip().replace("−", "-").replace("–", "-")
        p = np.asarray(polygon, dtype=float)
        if p.shape != (4,2) or not np.isfinite(p).all():
            continue
        clean = text.strip(" '|\"~_").rstrip(" =_")
        value = None
        alt = None
        if len(clean) <= 7 and SCALE_NUMBER.fullmatch(clean) and not re.match(r"[+-]?0\d", clean):
            value = float(clean.replace(",", "."))
            if clean.isdigit() and conf >= .30:
                alt = dot_value(gray, p, clean)
        results.append(dict(text=text, xy=p.mean(0).tolist(), box=p.tolist(), h=float(np.ptp(p[:,1])),
                            value=value, decimal=alt, unit=printed_unit(clean), confidence=float(conf),
                            ink=ink_colour(photo, p)))
    return results


def mask_ring(photo, model):
    from .pointer_mask import SIZE, dial_geometry
    ticks, shaft = model.probabilities(photo)
    geo = dial_geometry(ticks, shaft)
    if geo is None:
        return None
    center, affine, tip, angle = geo
    _, _, stats, pts = cv2.connectedComponentsWithStats((ticks > .44).astype("uint8"))
    pts = pts[1:][(stats[1:,4] >= 3) & (stats[1:,4] < 350)]
    polar = (pts-center) @ affine.T
    used = np.abs(np.linalg.norm(polar,axis=1)-1) < .15
    pts, polar = pts[used],polar[used]
    if len(pts) < 9:
        return None
    phi = np.arctan2(polar[:,1],polar[:,0]) % (2*np.pi)
    order = np.argsort(phi)
    phi = phi[order]
    gaps = np.diff(np.r_[phi, phi[0]+2*np.pi])
    first = (int(np.argmax(gaps))+1) % len(phi)
    arc = 2*np.pi-gaps.max()
    if not 2.2 < arc < 5.85:
        return None
    order = np.roll(order,-first)
    scale = np.array(photo.shape[1::-1]) / SIZE
    return dict(center=(center*scale).tolist(), tip=(tip*scale).tolist(),
                plane=(affine/scale).tolist(), points=(pts[order]*scale).tolist(),
                angles=((np.roll(phi,-first)-phi[first])%(2*np.pi)).tolist(),
                start=float(phi[first]), needle=float((angle-phi[first])%(2*np.pi)))


def physical_views(photo, axis, ring):
    from .sector_print import gradients, graduation_ring, needle_lines
    feat = gradients(photo)
    if feat is None:
        return []
    gray, mid, dirs, normals, lengths = feat
    scale = np.array(gray.shape[::-1])/photo.shape[1::-1]
    views = []
    if ring:
        center = np.array(ring["center"])
        points = np.array(ring["points"])
        views.append(("segmented", center, np.median(np.linalg.norm(points-center,axis=1)),
                      np.array(ring["plane"]), points))
    fan = graduation_ring(feat, [], 0)
    if fan is not None:
        c, radius, pts, _ = fan
        views.append(("radial_strokes", c/scale, radius/scale.mean(), np.diag(scale/radius), pts/scale))
    output = []
    for source, c, radius, affine, pts in views:
        rays = needle_lines(gray,mid,normals,dirs,lengths,c*scale,radius*scale.mean())
        lines = []
        for score, angle, tip, base in rays:
            if score < 3 or any(abs(np.angle(np.exp(1j*(angle-a["angle"])))) < .06 for a in lines):
                continue
            lines.append(dict(score=score,angle=angle,axis=(np.array([base,tip])/scale).tolist()))
            if len(lines) == 5:
                break
        output.append(dict(source=source, center=c.tolist(),radius=float(radius), plane=affine.tolist(),
                           points=pts.tolist(), lines=lines))
    return output


def grouped_numbers(photo, views, ocr):
    """Recognize the individual glyph groups missed by full-frame text detection."""
    from .electrical_legends import text_groups
    if not views:
        return []
    gray = cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY)
    regions = [(np.asarray(v["center"]), np.asarray(v["plane"])) for v in views]
    h,w = gray.shape
    boxes = []
    for l,t,r,b in text_groups(gray):
        height = b-t
        pos = np.array([(l+r)/2,(t+b)/2])
        if not 6 <= height <= 52 or not .24*height < r-l < 4.8*height:
            continue
        if not any(.52 < np.linalg.norm(mat@(pos-c)) < 1.47 for c,mat in regions):
            continue
        pad = max(2,round(.18*height))
        boxes.append([max(0,int(l-pad)),min(w,int(r+pad)),max(0,int(t-pad)),min(h,int(b+pad))])
    boxes.sort(key=lambda b: -(b[3]-b[2]))
    if not boxes:
        return []
    raw = ocr.recognize(gray,horizontal_list=boxes[:90],free_list=[],detail=1,reformat=False,
                        batch_size=12,allowlist="0123456789.,-",contrast_ths=.06)
    words = []
    for poly,word,conf in raw:
        if conf < .45 or not SCALE_NUMBER.fullmatch(word) or len(word)>6 or re.match(r"[+-]?0\d",word):
            continue
        p = np.asarray(poly,float)
        v = float(word.replace(",","."))
        words.append(dict(text=word,value=v,decimal=dot_value(gray,p,word) if word.isdigit() else None,
                          xy=p.mean(0).tolist(),box=p.tolist(),h=float(np.ptp(p[:,1])),
                          confidence=float(conf),ink=ink_colour(photo,p)))
    return words


def _comma(gray, polygon, text):
    if not (2<=len(text)<=4 and text.isdigit()):
        return None
    p=np.asarray(polygon)
    x,y=np.floor(p.min(0)).astype(int)
    r,b=np.ceil(p.max(0)).astype(int)
    h=b-y
    tile=gray[max(0,y-2):min(len(gray),b+max(3,h//5)),max(0,x-2):min(gray.shape[1],r+2)]
    if min(tile.shape)<7 or h<9:
        return None
    _,ink=cv2.threshold(tile,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    _,_,stats,_=cv2.connectedComponentsWithStats(ink)
    big=sorted((gx,gy,gw,gh) for gx,gy,gw,gh,area in stats[1:]
               if .39*h<gh<1.2*h and .16*gh<gw<1.31*gh and gx>0 and gy>0
               and gx+gw<tile.shape[1] and .10*gw*gh<area<.9*gw*gh)
    if len(big)!=len(text):
        return None
    for i,(left,right) in enumerate(zip(big,big[1:]),1):
        high=min(left[3],right[3])
        base=(left[1]+left[3]+right[1]+right[3])/2
        if abs(left[1]+left[3]-right[1]-right[3])>.37*high:
            continue
        for gx,gy,gw,gh,area in stats[1:]:
            if (left[0]+left[2]-.13*high<gx+.5*gw<right[0]+.08*high
                    and -.21*high<gy-base<.22*high and .09*high<=gh<=.44*high
                    and .045*high<=gw<=.27*high and .20<=gw/gh<=1.6 and area>=2):
                return float(text[:i]+"."+text[i:])
    return None


def _paper_ink(photo,word):
    ink=word.get("ink")
    if ink not in ("red","blue"):
        return "neutral"
    p=np.asarray(word["box"])
    x,y=np.maximum(0,np.floor(p.min(0)).astype(int))
    r,b=np.minimum(photo.shape[1::-1],np.ceil(p.max(0)).astype(int)+1)
    tile=photo[y:b,x:r].astype(float)
    if tile.size<18:
        return ink
    light=tile.min(2)
    white=np.median(tile[light>=np.percentile(light,65)],axis=0)
    black=np.median(tile[light<=np.percentile(light,25)],axis=0)
    channel=2 if ink=="red" else 0
    others=[i for i in range(3) if i!=channel]
    def chroma(rgb):return rgb[channel]-max(rgb[others])
    return ink if chroma(black)>chroma(white)+12 else "neutral"


def chip_words(photo,chips):
    size=np.array(photo.shape[1::-1])
    out=[]
    for s,cf,poly in chips:
        if re.match(r"[+-]?0\d",s):
            continue
        p=np.array(poly)*size
        out.append(dict(text=s,confidence=cf,xy=p.mean(0).tolist(),box=p.tolist(),h=float(np.ptp(p[:,1])),
                        value=float(s),ink=ink_colour(photo,p)))
    return out


def read_chips(photo,axis,ring,numeral):
    from .scale_numeral import label_chips
    if numeral is None:
        return []
    size=np.array(photo.shape[1::-1])
    c=axis[0]
    if ring is None:
        radius=np.linalg.norm(axis[1]-c)
        def near(q):return .47*radius<np.linalg.norm(q*size-c)<1.7*radius
    else:
        c=np.asarray(ring["center"])
        mat=np.asarray(ring["plane"])
        def near(q):return .38<np.linalg.norm(mat@(q*size-c))<1.42
    return chip_words(photo,label_chips(cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY),near,numeral))


def _minor_crossing(gray,view,theta,track,j,f):
    """Tie two numbered marks to a repeated series of dark strokes and count to the shaft."""
    from scipy.signal import find_peaks
    phases=track["phase"]; values=track["values"]
    lead,trail=phases[j-1:j+1]+track["origin"]
    span=trail-lead
    if abs(span)>1.9 or abs(span)<.18:
        return None
    c=np.array(view["center"]); inv=np.linalg.inv(view["plane"])
    start=min(-.18,f-.20);end=max(1.18,f+.20)
    grid=np.arange(start,end,.0025)
    headings=lead+grid*span
    rays=np.column_stack((np.cos(headings),np.sin(headings)))@inv.T
    coords=(c+rays[:,None]*np.linspace(.86,1.14,29)[None,:,None]).astype("f")
    if np.mean(np.all((coords>=1)&(coords<np.array(gray.shape[::-1])-2),axis=2))<.97:
        return None
    sample=cv2.remap(gray,coords[...,0],coords[...,1],cv2.INTER_LINEAR).astype(float)
    distance=abs(values[j]-values[j-1])/track["step"]
    options=[]
    for count in (2,4,5,8,10,20):
        divisions=round(count*distance)
        if not 3<=divisions<=36:
            continue
        shift=max(2,round(.32/(divisions*.0025)))
        ink=np.minimum(np.roll(sample,shift,axis=0),np.roll(sample,-shift,axis=0))-sample
        for row in (5,9,13,17):
            profile=ink[:,row:row+6].mean(1)
            peaks,_=find_peaks(profile,distance=max(3,int(.45/(divisions*.0025))),
                                prominence=max(3.,.16*np.percentile(profile,95)),height=3.5)
            pos=grid[peaks]
            if len(pos)<divisions*.8:
                continue
            # Printed digits may sit slightly beside their engraved tick.
            for left in pos[abs(pos)<min(.16,.59/divisions)]:
                for right in pos[abs(pos-1)<min(.16,.59/divisions)]:
                    pitch=(right-left)/divisions
                    q=(pos-left)/pitch
                    order=np.rint(q).astype(int)
                    use=abs(q-order)<.25
                    wanted=np.arange(min(0,int(np.floor((f-left)/pitch))),
                                     max(divisions,int(np.ceil((f-left)/pitch)))+1)
                    available={int(i):k for k,i in enumerate(order) if use[k]}
                    if sum(i in available for i in wanted)<max(4,.83*len(wanted)):
                        continue
                    inside=(pos>=left-.15*pitch)&(pos<=right+.15*pitch)
                    if np.count_nonzero(inside&~use)>divisions*.15:
                        continue
                    location=(f-left)/pitch
                    k=int(np.floor(location))
                    if k not in available or k+1 not in available:
                        continue
                    a,b=pos[[available[k],available[k+1]]]
                    if not a-.02*pitch<=f<=b+.02*pitch:
                        continue
                    v=values[j-1]+(k+(f-a)/(b-a))*(values[j]-values[j-1])/divisions
                    signal=np.median(profile[peaks[inside&use]])
                    options.append((float(v),divisions,row,float(signal)))
    if not options:
        return None
    # A denser observed, repeated graduation run supersedes its coarse harmonics.
    for div in sorted({o[1] for o in options},reverse=True):
        same=[o for o in options if o[1]==div]
        if len({o[2] for o in same})<2:
            continue
        minor=abs(values[j]-values[j-1])/div
        vs=[o[0] for o in same]
        if np.ptp(vs)>.32*minor:
            continue
        return float(np.median(vs)),float(minor)
    return None


def _marks(view, token_groups):
    c, mat = np.asarray(view["center"]), np.asarray(view["plane"])
    result = []
    for method, words in enumerate(token_groups):
        for word in words:
            cf = word["confidence"]
            if cf < .32 or word.get("paper_ink",word.get("ink")) not in (None, "neutral"):
                continue
            xy = np.asarray(word["xy"])
            v = mat@(xy-c)
            r, a = float(np.linalg.norm(v)), float(np.arctan2(v[1],v[0]))
            if not .51 < r < 1.48:
                continue
            val = word.get("value")
            if val is None:
                s = word["text"].strip(" '\"_=~()").replace(",", ".")
                if SCALE_NUMBER.fullmatch(s) and len(s)<=6 and not re.match(r"[+-]?0\d",s):
                    val=float(s)
                else:
                    # Keep the decimal part of a label joined to one leading stroke.
                    match=re.fullmatch(r"[^0-9.\-]?(0\.\d{1,3})[^0-9.]?",s)
                    if not match:
                        continue
                    val=float(match[1])
                    cf*=.85
            for value, confidence in [(val,cf), (word.get("decimal"),cf*.85),
                                      (word.get("comma"),cf*.95)]:
                if value is None or not np.isfinite(value) or abs(value)>1e6:
                    continue
                old = next((m for m in result if m["v"]==value and
                            np.linalg.norm(xy-m["xy"]) < max(5,.043*view["radius"])),None)
                if old is None:
                    result.append(dict(v=value,xy=xy,a=a,r=r,conf=confidence,methods={method},
                                       height=word["h"]))
                else:
                    old["methods"].add(method)
                    if confidence>old["conf"]:
                        old.update(xy=xy,a=a,r=r,conf=confidence,height=word["h"])
    return sorted(result,key=lambda m:-(min(2,len(m["methods"]))*.18+m["conf"]))[:54]


def _angle(x):
    return (x+np.pi)%(2*np.pi)-np.pi


def _tracks(marks):
    """Fit angle versus printed value, retaining distinct, similarly placed numerals."""
    if len(marks)<3:
        return []
    v=np.array([m["v"] for m in marks])
    a=np.array([m["a"] for m in marks])
    r=np.array([m["r"] for m in marks])
    h=np.array([m["height"] for m in marks])
    conf=np.array([m["conf"] for m in marks])
    support=np.array([len(m["methods"]) for m in marks])
    tracks={}
    for i,j in combinations(range(len(marks)),2):
        diff=v[j]-v[i]
        gap=_angle(a[j]-a[i])
        if not diff or not .18<abs(gap)<1.85 or abs(r[i]-r[j])>.21 or max(h[i],h[j])>2.2*min(h[i],h[j]):
            continue
        slope=gap/diff
        target=(v-v[i])*slope
        err=abs(_angle(a-a[i]-target))
        mask=(err<.125)&(abs(r-(r[i]+r[j])/2)<.19)&(abs(target)<5.55)&(conf>.42)
        mask&=(h>.50*min(h[i],h[j]))&(h<2.0*max(h[i],h[j]))
        ids=np.flatnonzero(mask)
        pick={}
        for k in ids:
            merit=.30*min(2,support[k])+.3*conf[k]-3.4*err[k]-abs(r[k]-(r[i]+r[j])/2)
            if v[k] not in pick or merit>pick[v[k]][0]:
                pick[v[k]]=(merit,k)
        if len(pick)<3:
            continue
        indices=np.array([pick[n][1] for n in sorted(pick)])
        vals=v[indices]
        steps=np.diff(vals)
        step=steps.min()
        parts=steps/step
        if max(parts)>5.01 or np.max(abs(parts-np.rint(parts)))>.055:
            continue
        phase=target[indices]+_angle(a[indices]-a[i]-target[indices])
        if np.ptp(phase)>5.7 or np.ptp(phase)<.56 or np.min(np.sign(slope)*np.diff(phase))<.105:
            continue
        fit,bias=np.polyfit(vals-vals[0],phase,1)
        residual=np.max(abs(phase-(bias+fit*(vals-vals[0]))))
        if residual>min(.12,.28*abs(fit*step)):
            continue
        repeats=np.minimum(support[indices]-1,2).sum()
        if len(indices)==3 and (repeats<2 or residual>.068):
            continue
        key=tuple(indices)
        if key not in tracks:
            score=len(indices)+.24*repeats+.26*np.mean(conf[indices])-3*residual
            tracks[key]=dict(indices=indices,values=vals,phase=phase,origin=a[i],step=step,
                             slope=fit,quality=score,repeats=int(repeats))
    return sorted(tracks.values(),key=lambda t:-t["quality"])


def _intersection(axis,c,mat):
    a,b=(np.asarray(axis)-c)@mat.T
    d=b-a
    dd=d@d
    if dd < .01:
        return None
    half=a@d
    discriminant=half*half-dd*(a@a-1)
    if discriminant<=0:
        return None
    t=(-half+np.sqrt(discriminant))/dd
    if t<=0:
        return None
    p=a+t*d
    return float(np.arctan2(p[1],p[0]))


def _on_track(track,theta):
    vals=track["values"]
    phase=track["phase"]
    measured=_angle(theta-track["origin"]-np.mean(phase))+np.mean(phase)
    if phase[-1]<phase[0]:
        phase=-phase
        measured=-measured
    j=int(np.clip(np.searchsorted(phase,measured),1,len(phase)-1))
    frac=(measured-phase[j-1])/(phase[j]-phase[j-1])
    if not -1.35<=frac<=2.35:
        return None
    value=vals[j-1]+frac*(vals[j]-vals[j-1])
    return float(value),j,float(frac)


def _terminal(gray,view,theta,track):
    """Verify a terminal from actual tick ink on its interior side and the gap beyond it."""
    vals=track["values"]
    if len(vals)<3:
        return None
    raw=_on_track(track,theta)
    if raw is None:
        return None
    reading,_,_=raw
    step=track["step"]
    size=abs(track["slope"]*step)
    if not .16<size<1.30:
        return None
    c=np.asarray(view["center"])
    inv=np.linalg.inv(view["plane"])
    for boundary,inside in ((vals[0]-step,1),(vals[-1]+step,-1)):
        if abs(reading-boundary)>.33*step or (min(vals)>=0 and boundary<0):
            continue
        sign=np.sign(track["slope"])*inside
        offsets=np.linspace(-.90,1.42,419)
        angles=theta+sign*size*offsets
        rays=np.column_stack((np.cos(angles),np.sin(angles)))@inv.T
        rr=np.linspace(.88,1.12,19)
        coords=(c+rays[:,None]*rr[None,:,None]).astype("f")
        if np.mean(np.all((coords>=1)&(coords<np.array(gray.shape[::-1])-2),axis=2))<.93:
            continue
        strip=cv2.remap(gray,coords[...,0],coords[...,1],cv2.INTER_LINEAR).astype(float)
        for n in (3,4,5,8,10,20):
            pitch=1/n
            shift=max(2,round(.35*pitch/(offsets[1]-offsets[0])))
            ink=np.minimum(np.roll(strip,shift,axis=0),np.roll(strip,-shift,axis=0))-strip
            scores=np.max([ink[:,a:a+6].mean(1) for a in (3,6,9)],axis=0)
            def height(k):
                where=abs(offsets-k*pitch)<.26*pitch
                return float(scores[where].max(initial=0))
            count=min(6,n)
            live=np.array([height(k) for k in range(1,count+1)])
            beyond=np.array([height(-k) for k in range(1,min(count,round(.8*n))+1)])
            if (height(0)>6 and np.percentile(live,25)>6 and len(beyond)>=2 and
                    np.percentile(beyond,70)<.34*np.percentile(live,40) and
                    height(0)>.53*np.median(live)):
                return float(boundary)
    return None


def _edge_segment(gray,view,theta,track,minor=None):
    """Locate the last run of minor graduations when its end numeral is obscured."""
    from scipy.signal import find_peaks
    vals,phase,step=track["values"],track["phase"],track["step"]
    raw=_on_track(track,theta)
    if raw is None or len(vals)<3:
        return None
    value,_,_=raw
    lower=value<vals[0]
    if not lower and value<=vals[-1]:
        return None
    i,j=(0,1) if lower else (-1,-2)
    inward=step if lower else -step
    end=vals[i]-inward
    if vals[0]>=0 and end<0:
        return None
    slope=(phase[j]-phase[i])/(vals[j]-vals[i])
    signed_gap=slope*inward
    if not .18<abs(signed_gap)<1.3:
        return None
    label=phase[i]+track["origin"]
    expected=label-signed_gap
    needle=_angle(theta-expected)/signed_gap
    if not -.29<needle<.93:
        return None
    grid=np.arange(-.9,1.70,.0025)
    angle=expected+grid*signed_gap
    ray=np.column_stack((np.cos(angle),np.sin(angle)))@np.linalg.inv(view["plane"]).T
    pos=(np.asarray(view["center"])+ray[:,None]*np.linspace(.86,1.16,28)[None,:,None]).astype("f")
    valid=np.all((pos>=1)&(pos<np.array(gray.shape[::-1])-2),axis=2)
    sample=cv2.remap(gray,pos[...,0],pos[...,1],cv2.INTER_LINEAR).astype(float)
    opts=[]
    for n in (3,4,5,8,10,20):
        if minor is not None and not np.isclose(abs(inward)/n,minor,rtol=.015):
            continue
        shift=max(2,round(.36/(n*.0025)))
        ink=np.minimum(np.roll(sample,shift,axis=0),np.roll(sample,-shift,axis=0))-sample
        for row,tilt in ((5,0),(9,0),(13,0),(17,0),(12,-8),(15,-8),(12,8),(15,8),(22,0),(23,0)):
            # An oblique view sweeps the tick band across radii. Follow a
            # continuous sloping strip instead of joining independent dark spots.
            if row<22:
                radial=np.clip(np.rint(row+tilt*(grid-.5)).astype(int),0,sample.shape[1]-6)
                radial=radial[:,None]+np.arange(6)
                profile=np.take_along_axis(ink,radial,axis=1).mean(1)
                profile[~np.take_along_axis(valid,radial,axis=1).all(1)]=0
            else:
                # Sample several radial depths of each stroke. Consecutive
                # angular gaps may vary under perspective, even for equal values.
                bands=range(6+row-22,22,3)
                profile=np.max([np.where(valid[:,b:b+4].all(1),
                                         ink[:,b:b+4].mean(1),0) for b in bands],axis=0)
            pk=find_peaks(profile,distance=max(3,round(.50/(n*.0025))),height=4,
                          prominence=max(3,.12*np.percentile(profile,92)))[0]
            p=grid[pk]
            for start in p[abs(p)<.35]:
                for at in p[abs(p-1)<.19]:
                    pitch=(at-start)/n
                    if not .67 < n*pitch < 1.36:
                        continue
                    chosen=p[(p>=start-1e-8)&(p<=at+1e-8)]
                    if len(chosen)==n+1:
                        gaps=np.diff(chosen)
                        before=start-p[p<start-1e-8]
                        if (np.min(gaps)>.64*pitch and np.max(gaps)<1.41*pitch
                                and (not len(before) or before.min()>1.85*pitch)
                                and chosen[0]-.32*pitch<=needle<=chosen[-1]):
                            value=float(end+inward*np.interp(needle,chosen,np.arange(n+1))/n)
                            opts.append((n,row,value,1.08-.55*abs(at-1)-.16*abs(start),abs(inward)/n))
                            continue
                    q=(p-start)/pitch; ordinal=np.rint(q).astype(int)
                    valid_peaks=abs(q-ordinal)<.25
                    good={int(k):u for u,k in enumerate(ordinal) if valid_peaks[u]}
                    if any(k in good for k in (-1,-2)) or sum(k in good for k in range(n+1))<max(4,.86*(n+1)):
                        continue
                    indoors=(q>-.25)&(q<n+.25)
                    if np.count_nonzero(indoors&~valid_peaks)>0:
                        continue
                    if np.count_nonzero((q<-0.6)&(q>-min(4,n)))>1:
                        continue
                    kt=(needle-start)/pitch
                    if not -.33<=kt<n+.1:
                        continue
                    k=int(np.clip(np.floor(kt),0,n-1))
                    if k not in good or k+1 not in good:
                        continue
                    left,right=p[[good[k],good[k+1]]]
                    fraction=float(np.clip((needle-left)/(right-left),0,1))
                    val=float(end+inward*(k+fraction)/n)
                    score=np.mean([k in good for k in range(n+1)])-.8*abs(at-1)-.18*abs(start)
                    opts.append((n,row,val,float(score),abs(inward)/n))
    for n in sorted({o[0] for o in opts},reverse=True):
        same=sorted((o for o in opts if o[0]==n),key=lambda o:-o[3])
        top=same[0]
        allies=[o for o in same if o[3]>=top[3]-.05]
        if len({o[1] for o in allies})>=2 and np.ptp([o[2] for o in allies])<.50*top[4]:
            return float(np.median([o[2] for o in allies])),top[4],sorted((float(end),float(vals[i])))
    return None


def _image_rays(photo,view,old_axis,ring):
    from .electrical_red_line import red_axis
    from .sector_print import radial_needle
    c=np.array(view["center"])
    radius=view["radius"]
    mat=np.asarray(view["plane"])
    rays=[(np.asarray(l["axis"]),l["score"],"long_dark_line") for l in view["lines"] if l["score"]>=7]
    angles=np.arctan2(*(np.asarray(view["points"])-c).T[::-1])
    gray=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY)
    scan=radial_needle(gray,c,radius,angles)
    if scan:
        rays.append((np.array([scan[3],scan[2]]),float(scan[0]),"continuous_dark_shaft"))
    if not rays and view["source"]=="radial_strokes":
        faint=_faint_shaft(gray,c,radius,angles)
        if faint is not None:
            rays.append(faint)
    if ring is not None:
        seg=np.array([ring["center"],ring["tip"]])
        # The same direction from a segmented shaft and the upstream pose is
        # usable even on a dark face where the edge detector sees no long line.
        a,b=(_intersection(axis,c,mat) for axis in (old_axis,seg))
        if a is not None and b is not None and abs(_angle(a-b))<.13:
            rays.append((old_axis,16.,"shaft_and_mask_agree"))
    red=red_axis(photo,old_axis)
    if red is not None and red[1]>12:
        rays.append((red[0],red[1],"coloured_shaft"))
    return sorted(rays,key=lambda q:-q[1])


def _faint_shaft(gray,c,radius,tick_angles):
    """Look for a narrow dark shaft locally below the paper level, across several radial bands."""
    angles=np.arange(-np.pi,np.pi,.004)
    use=np.min(abs(_angle(angles[:,None]-tick_angles)),axis=1)<.105
    angles=angles[use]
    if not len(angles) or radius<45:
        return None
    rays=np.column_stack((np.cos(angles),np.sin(angles)))
    normal=np.column_stack((-rays[:,1],rays[:,0]))
    depth=np.linspace(.45,.98,51)
    grid=c+radius*rays[:,None]*depth[None,:,None]
    gray=gray.astype("f")
    width=max(2.,radius*.018)
    background=cv2.medianBlur(gray.astype("uint8"),max(7,2*round(.039*radius)+1)).astype("f")
    def sample(im,loc):
        loc=loc.astype("f")
        return cv2.remap(im,loc[...,0],loc[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    best=np.zeros(len(angles))
    offset=np.zeros(len(angles))
    for amount in np.linspace(-.055,.055,13)*radius:
        loc=grid+normal[:,None]*amount
        mid=sample(gray,loc)
        dark=sample(background,loc)-mid
        flank=np.minimum(sample(gray,loc+normal[:,None]*width),sample(gray,loc-normal[:,None]*width))-mid
        # Lines merely bordering a bright reflection have little support relative
        # to the local paper and on the less reflective side of the candidate.
        response=np.minimum(flank,dark)
        bins=np.array([np.median(g,axis=1) for g in np.array_split(response,5,axis=1)])
        score=.65*np.percentile(bins,30,axis=0)+.35*np.median(bins,axis=0)
        improved=score>best
        best[improved]=score[improved]
        offset[improved]=amount
    index=int(best.argmax())
    rival=best[abs(_angle(angles-angles[index]))>.09].max(initial=0)
    if best[index]<4.8 or best[index]<1.48*max(2.,rival):
        return None
    start=c+normal[index]*offset[index]
    return np.array([start,start+radius*rays[index]]),float(best[index]),"dark_shaft_across_five_bands"


def _printed_polarity(view, zero, words):
    """Return the sign of the right branch as printed on a centre-zero scale."""
    center = np.asarray(view["center"])
    plane = np.asarray(view["plane"])
    indications = set()
    for word in words:
        label = word["text"].strip().replace("−", "-").replace("–", "-")
        if word["confidence"] < .78 or not re.fullmatch(r"[+-](?:\d+(?:[.,]\d+)?)?", label):
            continue
        xy = np.asarray(word["xy"])
        projected = plane @ (xy - center)
        radius = np.linalg.norm(projected)
        angle = np.arctan2(projected[1], projected[0])
        if abs(radius - zero["r"]) > .15 or not .14 < abs(_angle(angle - zero["a"])) < 1.35:
            continue
        side = np.sign(xy[0] - zero["xy"][0])
        indications.add(int(side) * (1 if label.startswith("+") else -1))
    if not indications:
        return 1, "left_negative_inferred_from_symmetric_electrical_scale"
    if len(indications) == 1 and 0 not in indications:
        return indications.pop(), "printed_sign_on_scale"
    return None, None


def _signed_zero(view,marks,rays,words=()):
    c,mat=np.array(view["center"]),np.array(view["plane"])
    for axis,strength,method in rays:
        if method!="coloured_shaft":
            continue
        theta=_intersection(axis,c,mat)
        if theta is None:
            continue
        for z in marks:
            if z["v"]!=0 or z["conf"]<.78 or abs(_angle(z["a"]-theta))>.14:
                continue
            kin=[m for m in marks if m["v"]>0 and abs(m["r"]-z["r"])<.18 and
                 .12<abs(_angle(m["a"]-z["a"]))<1.30 and m["conf"]>=.64]
            pairs=[]
            for a,b in combinations(kin,2):
                if a["v"]!=b["v"] or (a["xy"][0]-z["xy"][0])*(b["xy"][0]-z["xy"][0])>=0:
                    continue
                p,q=sorted((a,b),key=lambda m:m["xy"][0])
                left,right=_angle(p["a"]-z["a"]),_angle(q["a"]-z["a"])
                if left*right<0 and abs(left+right)<.12*abs(right-left):
                    pairs.append((p["v"],left,right,p,q))
            if len({p[0] for p in pairs})<2:
                continue
            v,left,right,p,q=min(pairs,key=lambda p:p[0])
            delta=_angle(theta-z["a"])
            polarity,basis=_printed_polarity(view,z,words)
            if polarity is None:
                continue
            value=polarity*v*delta/(right if delta*right>=0 else -left)
            return dict(value=float(value),axis=axis,quality=9.,span=2*max(p[0] for p in pairs),
                        marks=[p,z,q],bounds=[-v,0.] if value<0 else [0.,v],method="signed_centre_zero",
                        shaft=method,polarity=basis)
    return None


def optical_candidates(photo,axis,views,ring,token_groups):
    gray=cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY)
    token_groups=[[dict(w,paper_ink=_paper_ink(photo,w),comma=_comma(gray,w["box"],w["text"]))
                   for w in group] for group in token_groups]
    choices=[]
    for view in views:
        c=np.array(view["center"])
        mat=np.array(view["plane"])
        marks=_marks(view,token_groups)
        rays=_image_rays(photo,view,axis,ring)
        if not rays:
            continue
        signed=_signed_zero(view,marks,rays,[w for group in token_groups[:2] for w in group])
        if signed is not None:
            choices.append(signed)
            continue
        for track in _tracks(marks)[:7]:
            vals=track["values"]
            members=[marks[i] for i in track["indices"]]
            for beam,strength,method in rays[:4]:
                theta=_intersection(beam,c,mat)
                if theta is None:
                    continue
                reading=_on_track(track,theta)
                if reading is None:
                    continue
                value,j,f=reading
                terminal=None
                counted=_minor_crossing(gray,view,theta,track,j,f) if -.8<=f<=1.8 else None
                edge=_edge_segment(gray,view,theta,track,counted[1] if counted else None) if f<-.20 or f>1.20 else None
                if f<-.38 or f>1.38:
                    terminal=_terminal(gray,view,theta,track)
                    if terminal is not None or edge is not None:
                        # A second printed numeral at the predicted angle beyond a
                        # putative stop shows that the physical scale continues.
                        boundary=vals[0]-track["step"] if f<0 else vals[-1]+track["step"]
                        side=np.sign(boundary-(vals[0]+vals[-1])/2)
                        bound_angle=track["origin"]+track["phase"][0 if f<0 else -1]+side*track["slope"]*track["step"]
                        beyond=[m for m in marks if side*(m["v"]-boundary)>.55*track["step"] and
                                abs(m["r"]-np.median([z["r"] for z in members]))<.14 and
                                abs(_angle(m["a"]-bound_angle-track["slope"]*(m["v"]-boundary)))<.19
                                and abs((m["v"]-boundary)*track["slope"])<1.8]
                        if beyond:
                            terminal=None
                            edge=None
                    if terminal is None:
                        if edge is None and counted is None and (len(vals)<4 or track["repeats"]<2 or f<-.62 or f>1.62):
                            continue
                    else:
                        value=terminal
                if counted is not None and terminal is None:
                    value=counted[0]
                if edge is not None:
                    value=edge[0]
                    boundary=edge[2][0] if f<0 else edge[2][1]
                    if abs(value-boundary)<.15*edge[1]:
                        value=boundary
                if vals[0]==0 and value<0:
                    if value<-.12*track["step"]:
                        continue
                    value=0.
                score=track["quality"]+.32*min(1.,strength/35)+int(terminal is not None)*1.3+.45*int(counted is not None)
                peers={name for alt,_,name in rays if (pa:=_intersection(alt,c,mat)) is not None
                       and abs(_angle(theta-pa))<.085}
                bounds=vals[j-1:j+1].tolist()
                if terminal is not None:
                    bounds=sorted((terminal,float(vals[0] if terminal<vals[0] else vals[-1])))
                if edge is not None:
                    bounds=edge[2]
                choices.append(dict(value=value,axis=beam,quality=score,span=float(np.ptp(vals)),
                                    marks=members,bounds=bounds,
                                    method="terminal_graduation_run" if edge is not None else "observed_terminal_tick" if terminal is not None else "photographed_number_track",
                                    shaft=method,view=view["source"],fraction=f,shaft_strength=float(strength),
                                    confirming_shaft_methods=sorted(peers),
                                    counted_minor_step=edge[1] if edge is not None else counted[1] if counted is not None else None))
                break
    return sorted(choices,key=lambda x:-x["quality"])


def registered_candidate(crop,photo,ring,token_groups,reader):
    """Check a contrast-recovered calibration against printed digits in this frame."""
    if ring is None or reader is None:
        return None
    from .pointer_recovery import visible_contrast
    from .pointer_mask import SIZE,dial_geometry
    from .pointer_scale import geometry_points,scale_fit
    size=np.array(photo.shape[1::-1])
    data=dict(center=ring["center"],plane=ring["plane"],radius=float(np.median(
        np.linalg.norm(np.array(ring["points"])-ring["center"],axis=1))))
    marks=_marks(data,token_groups)
    if not marks:
        return None
    enhanced=visible_contrast(crop)
    registration=reader.registered_scale(enhanced)
    if registration is None or registration[4] or registration[2]<12:
        return None
    anchors,unit,support=registration[:3]
    if len(anchors)<4:
        return None
    tick,shaft=reader.mask.probabilities(enhanced)
    geometry=dial_geometry(tick,shaft)
    if geometry is None:
        return None
    center,mat,tip,bearing=geometry
    phi,radii=geometry_points(anchors[:,1:]*SIZE,center,mat)
    real=_intersection([center/SIZE*size,tip/SIZE*size],np.array(ring["center"]),np.array(ring["plane"]))
    observed=float((ring["needle"]+ring["start"])%(2*np.pi))
    if real is None or abs(_angle(real-observed))>.12:
        return None
    local=np.asarray(ring["plane"])
    c=np.asarray(ring["center"])
    positions=(anchors[:,1:]*size-c)@local.T
    stamp_angles=np.arctan2(positions[:,1],positions[:,0])
    observed_numbers=[]
    for (v,x,y),a in zip(anchors,stamp_angles):
        word=next((m for m in marks if np.isclose(v,m["v"],rtol=1e-5,atol=1e-8)
                   and abs(_angle(m["a"]-a))<.19 and .52<m["r"]<1.24 and m["conf"]>=.54),None)
        if word is not None:
            observed_numbers.append(word)
    if len({m["v"] for m in observed_numbers if m["v"]!=0})<2:
        return None
    fit=scale_fit([(a,v,1.) for a,v,r in zip(phi,anchors[:,0],radii) if .42<r<1.27],bearing)
    if fit is None:
        return None
    value,numbers=fit
    vals=sorted(float(n) for n in numbers)
    j=int(np.clip(np.searchsorted(vals,value),1,len(vals)-1))
    return dict(value=float(value),quality=8.,span=vals[-1]-vals[0],bounds=vals[j-1:j+1],
                axis=np.array([center,tip])/SIZE*size,marks=observed_numbers,registration_unit=unit,
                support=support,shaft="contrast_and_original_needle_masks",method="registered_and_reread_scale")


def _scale_continues(candidate, options):
    """A photographed numeral beyond a supposed stop takes precedence on the same scale."""
    lower = candidate["fraction"] < 0
    stop = candidate["bounds"][0 if lower else -1]
    direction = np.subtract(*candidate["axis"][::-1])
    for other in options:
        if other["method"] != "photographed_number_track" or not 0 <= other["fraction"] <= 1:
            continue
        if not other["bounds"][0] <= stop <= other["bounds"][1]:
            continue
        values = {m["v"] for m in other["marks"]}
        if len(values) < 4 or (min(values) >= stop if lower else max(values) <= stop):
            continue
        shared = {m["v"] for m in candidate["marks"]}.intersection(values)
        if len(shared) < 2:
            continue
        other_direction = np.subtract(*other["axis"][::-1])
        if direction @ other_direction > .985 * np.linalg.norm(direction) * np.linalg.norm(other_direction):
            return True
    return False


def choose(prior,options,registered):
    old=prior["value"]
    printed=prior.get("anchor_values") or []
    chosen=None
    for opt in options:
        value=opt["value"]
        if opt["method"]=="signed_centre_zero":
            chosen=opt
            break
        values=sorted({m["v"] for m in opt["marks"]})
        terminal=opt["method"] in ("observed_terminal_tick","terminal_graduation_run")
        if terminal and _scale_continues(opt,options):
            continue
        bounds=opt["bounds"]
        if not bounds[0]-1e-8<=value<=bounds[1]+1e-8:
            continue
        if prior["read_path"] in ("numbered_tick_grid","trained_face_numbered_grid"):
            # A measured endpoint plus several visible decimal glyphs can
            # overturn a grid that interpreted the decimal markings as integers.
            fractional=[v for v in values if not np.isclose(v,round(v))]
            decimal_conflict=any(sum(any(np.isclose(x*factor,y) for y in printed) for x in fractional)>=2
                                 for factor in (10,100))
            if not (terminal and decimal_conflict):
                continue
        if opt["method"]=="photographed_number_track":
            if len(values)<4 or opt["quality"]<5.0:
                continue
            if np.sign(min(values))>=0 and value<0:
                continue
        elif len(values)<3 or opt["quality"]<4.2 and opt.get("counted_minor_step") is None:
            continue
        if (abs(value-old)>.18*opt["span"] and
                len(opt.get("confirming_shaft_methods",[]))<2 and
                opt["shaft"]!="shaft_and_mask_agree" and
                not (opt["method"]=="terminal_graduation_run" and opt.get("counted_minor_step")
                     and opt["shaft"]=="dark_shaft_across_five_bands")):
            continue
        chosen=opt
        break
    if registered:
        if prior.get("unit") is None or registered["registration_unit"]==prior["unit"]:
            compatible=[opt for opt in options if opt["shaft"]!="coloured_shaft" and
                        abs(opt["value"]-registered["value"])<=.055*registered["span"]]
            if compatible:
                o=compatible[0]
                chosen=dict(registered,value=(registered["value"]+o["value"])/2,
                            estimates=[registered["value"],o["value"]])
            elif chosen is None:
                chosen=registered
    if chosen is None or abs(chosen["value"]-old)<=.03*chosen["span"]:
        return None
    return chosen


class OpticalDialReview:
    def __init__(self,root,device):
        self.root=Path(root)
        self.device=device

    @cached_property
    def numeral(self):
        from .scale_numeral import ScaleNumeral
        path=self.root/"models/scale_numeral.torchscript"
        return ScaleNumeral(path,self.device) if path.is_file() else None

    @cached_property
    def standalone_scale(self):
        from .pointer_scale import PointerScaleReader
        return PointerScaleReader(None,self.root,self.device)

    def review(self,image,prior,ocr,scale=None):
        previous=self._review_existing(image,prior,ocr,scale)
        if previous is not prior:
            return previous
        from .painted_arc import review_painted_arc
        return review_painted_arc(image,prior,ocr)

    def _review_existing(self,image,prior,ocr,scale=None):
        if not applicable(prior):
            return prior
        view=face_view(image,prior)
        if view is None:
            return prior
        photo,axis,box=view
        scale=scale if scale is not None else self.standalone_scale
        crop=image[box[1]:box[3],box[0]:box[2]]
        opt,words=self._measure(crop,photo,axis,prior,scale,ocr)
        if opt is not None:
            return publish(image.shape,photo.shape,box,prior,opt,words)
        # A black shaft may have very little luminance contrast on a dark
        # coloured band. Recover local red-channel contrast on the same face.
        gray=cv2.cvtColor(photo[::6,::6],cv2.COLOR_BGR2GRAY)
        if np.percentile(gray,85)>=108:
            return prior
        channel=crop[:,:,2]
        lo,hi=np.percentile(channel,[1,99])
        if hi-lo<12:
            return prior
        red=np.clip((channel.astype(np.float32)-lo)*(255./(hi-lo)),0,255).astype(np.uint8)
        exposed=cv2.cvtColor(red,cv2.COLOR_GRAY2BGR)
        interpolation=cv2.INTER_CUBIC if max(crop.shape[:2])<640 else cv2.INTER_AREA
        view=cv2.resize(exposed,photo.shape[1::-1],interpolation=interpolation)
        opt,extra_words=self._measure(exposed,view,axis,prior,scale,ocr)
        if opt is None or len({m["v"] for m in opt["marks"]})<4:
            return prior
        if len(opt.get("confirming_shaft_methods",[]))<2 and not (
                opt.get("counted_minor_step") and opt["shaft"]=="dark_shaft_across_five_bands"):
            return prior
        opt=dict(opt,exposure="stretched_red_channel")
        return publish(image.shape,photo.shape,box,prior,opt,words+extra_words)

    def _measure(self,crop,photo,axis,prior,scale,ocr):
        ring=mask_ring(photo,scale.mask)
        views=physical_views(photo,axis,ring)
        if not views:
            return None,[]
        raw=tokens(photo,ocr)
        norm=tokens(photo,ocr,True)
        from .backlit_pointer import read_luminous_scale
        backlit=read_luminous_scale(photo,views,raw+norm)
        if backlit and abs(backlit["value"]-prior["value"])>.03*backlit["span"]:
            return backlit,raw+norm
        groups=[raw,norm,grouped_numbers(photo,views,ocr),read_chips(photo,axis,ring,self.numeral)]
        opts=optical_candidates(photo,axis,views,ring,groups)
        reg=None
        if prior["read_path"]=="local_angular_bracket" and ring:
            reg=registered_candidate(crop,photo,ring,groups,scale)
        return choose(prior,opts,reg),raw+norm


def publish(shape,face_shape,box,prior,opt,words):
    from .measurement_units import UNIT_QUANTITY
    from .auto_reader import INSTRUMENTS
    unit=prior.get("unit")
    units={w["unit"] for w in words if w.get("unit") in UNIT_QUANTITY and w["confidence"]>=.62}
    if opt.get("verified_unit") in UNIT_QUANTITY:
        units.add(opt["verified_unit"])
    if unit and units and unit not in units:
        return prior
    if not unit and len(units)==1:
        unit=next(iter(units))
        if opt.get("registration_unit") not in (None,unit):
            return prior
    if len(units)>1:
        return prior
    size=np.array(shape[1::-1]);face=np.array(face_shape[1::-1]);box=np.asarray(box)
    coords=lambda pts:((np.asarray(pts)/face*(box[2:]-box[:2])+box[:2])/size).tolist()
    a,b=coords(opt["axis"])
    value=float(opt["value"])
    if abs(value)<=1e-10*opt["span"]:value=0.
    evidence=dict(method=opt["method"],axis_source=opt["shaft"],prior_read_path=prior.get("read_path"),
                  prior_value=prior["value"],verified_print=[dict(value=m["v"],xy_normalized=coords(m["xy"]))
                                                            for m in opt["marks"]],bounds=opt["bounds"])
    for key in ("confirming_shaft_methods","counted_minor_step","polarity","estimates","support","registration_unit","exposure"):
        if opt.get(key) is not None:evidence[key]=opt[key]
    result=dict(prior,kind="pointer",status="candidate",value=value,unit=unit,anchor_values=opt["bounds"],
                read_path="optical_dial_review",pivot_xy_normalized=a,tip_xy_normalized=b,
                optical_dial_evidence=evidence,estimate_only=True,confidence=None,confidence_calibrated=False,
                alarm=None,acceptance_passed=False)
    for key in ("text","reason","measurements","scale_evidence","angular_fraction","local_scale_interpolation",
                "local_scale_proposal","visible_tick_pair","anchor_xy_normalized","printed_matches","scale_values",
                "observed_scale_interval","local_anchor_values","local_anchor_xy_normalized","printed_value",
                "angular_center","angular_up","scale_basis"):
        result.pop(key,None)
    if unit:
        quantity=UNIT_QUANTITY[unit]
        result.update(quantity=quantity,instrument_type=INSTRUMENTS.get(quantity,"pointer_unspecified"),
                      reading_basis="with_unit")
    else:
        result["reading_basis"]="numeric_only"
    from .signed_travel import CONVENTION,centered_indication
    if evidence.get("polarity")==CONVENTION:
        result.setdefault("polarity",CONVENTION)
        return centered_indication(result)
    return result
