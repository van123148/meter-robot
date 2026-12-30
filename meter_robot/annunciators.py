"""Pixel tests for ambiguous LCD marks. Coordinates refer to the original photograph."""
import cv2
import numpy as np


def dc_breaks(tile, contrast):
    """Look for the *dashed* half of the DC symbol below a suspected minus.

    The candidate horizontal bar must be centered in a rectified 96x80 patch.
    A shadow or one dusty pixel cannot explain both lines of the sign.
    """
    if tile.shape!=(80,96) or contrast<8:return False
    bg=np.percentile(tile[14:66,25:71],78)
    evidence=0
    for fraction in (.35,.50,.64):
        _,_,stats,centers=cv2.connectedComponentsWithStats(np.uint8(bg-tile>fraction*contrast))
        for idx,(x,y,w,h,area) in enumerate(stats[1:],1):
            if not (12<=w<58 and 2<=h<=18 and w>1.6*h and area>.54*w*h):continue
            if abs(centers[idx,0]-48)>.24*w or abs(centers[idx,1]-40)>7:continue
            seq=[]
            for j,(l,t,d,b,n)in enumerate(stats[1:],1):
                if j==idx or n<max(3,.031*area) or not 0.05*w<=d<=.39*w:continue
                if n<.38*d*b or not .23*h<=b<=1.65*h:continue
                if l<x-.13*w or l+d>x+w+.13*w or not y+h<=t<=y+h+.45*w:continue
                seq.append(centers[j])
            if not 2<=len(seq)<=5:continue
            dash=np.stack(seq)
            if (np.ptp(dash[:,0])>.49*w and np.ptp(dash[:,1])<max(2.,.48*h) and
                    abs(dash[:,0].mean()-centers[idx,0])<.16*w):
                evidence+=1
                break
    return evidence>=2


def dc_symbol(image,pos,geometry,contrast,polarity=1):
    from .complete_glass import symbol_patch
    tile=symbol_patch(image,np.asarray(pos),geometry)
    return dc_breaks(tile if polarity==1 else 255-tile,contrast)


def partial_dot(image,z,geometry):
    """An inset bottom bezel can cover the lower half of a decimal point.

    Match a dark island to one and only one inter-digit gap using the upper
    contour. Compare against the *same* band between the other digits.
    """
    from .complete_glass import symbol_patch
    locs,dx,dy,pitch,angle=geometry
    if len(locs)<3 or pitch<17 or "." not in z["text"] or abs(angle)>21:return
    at=len(z["text"].split(".")[0].lstrip("+-"))
    if not 0<at<len(locs):return
    a=np.asarray(z["point"])
    down=(a-locs[at-1])@dy/pitch
    sep=(a-locs[at-1])@dx/pitch
    if not .43<down<1.03 or not .27<sep<.83:return
    chips=[]
    for i in range(len(locs)-1):
        center=locs[i]+dx*pitch*sep+dy*pitch*down
        chip=symbol_patch(image,center,geometry)
        chips.append(chip)
    profiles=[]
    for tile in chips:
        # Estimate the upper edge of the dark rim, not a fixed pixel offset.
        mid=np.median(tile[21:33,37:57])
        row=np.percentile(tile[35:57,27:69],95,axis=1)
        boundary=next((i+35 for i in range(len(row)-3) if max(row[i:i+3])<mid-44),None)
        if boundary is None or not 40<=boundary<=55:return
        fg=tile[boundary-6:boundary-1,28:68]
        ref=tile[boundary-15:boundary-9,28:68]
        delta=np.median(ref,0)-np.median(fg,0)
        profiles.append((boundary,delta))
    x,signal=profiles[at-1]
    if abs(x-40)>11:return
    baseline=np.median(np.stack([v for i,(_,v)in enumerate(profiles)if i!=at-1]),0)
    level=max(24.,float(np.percentile(signal[8:31],90))*.49)
    dark=(signal>level)&(signal-baseline>21)
    runs=np.flatnonzero(np.diff(np.r_[False,dark,False])).reshape(-1,2)
    for l,r in runs:
        if (5<=r-l<=17 and abs(.5*(l+r)-20)<=8 and np.mean(signal[l:r])>32 and
            np.mean(signal[l:r]-baseline[l:r])>30 and l>=3 and r<36 and
            max(np.median(signal[l-3:l]),np.median(signal[r:r+3]))<.6*np.mean(signal[l:r])):
            mid=a+((.5*(l+r)-20)*dx+(x-43)*dy)*(pitch/64)
            return dict(xy=mid.tolist(),index=at,method="above_bezel",
                contrast=round(float(np.mean(signal[l:r]-baseline[l:r])),2),width=int(r-l))


def narrow_unit(image,z):
    """Read a distinct V-shaped stroke with visibly inactive marks at its left.

    Use only for an uncertain prefix where the row and unit detectors both
    report voltage and the display visibly contains multiple unlit symbols.
    """
    if abs(z["angle"])>8 or z['count']<15 or z['dominance']<.9:return
    items=[u for u in z['units'] if u['recognized_unit'] in ('mV','µV','V') and
        u['n']>=6 and u['matches']>=5 and abs(u['dy'])<.4 and .1<u['edge']<.94]
    if len(items)!=1:return
    u=items[0]
    if u['recognized_unit']=='V' or u['prob']>.91:return
    shape=np.tile(image.shape[1::-1],2)
    x,y,r,b=np.array(u["box"])*shape
    w,h=r-x,b-y
    if not 1.36<w/h<3.1 or h<9:return
    c=np.array([(x+r)*.5,(y+b)*.5])
    # Include the entire SI-prefix area. Compare the two halves independently.
    dx=np.array([1.,0.]);dy=np.array([0.,1.])
    coords=c+np.linspace(-.70*w,.61*w,100)[None,:,None]*dx+np.linspace(-.72*h,.73*h,54)[:,None,None]*dy
    if (np.any(coords<0) or np.any(coords>=np.array(image.shape[1::-1])-1)):return
    chip=cv2.cvtColor(cv2.remap(image,coords.astype('f'),None,cv2.INTER_CUBIC),cv2.COLOR_BGR2GRAY).astype('f')
    mask=chip[:,51:]
    bg=np.percentile(mask,77)
    dark=np.percentile(mask,5)
    if bg-dark<18:return
    contrast=bg-dark
    if np.percentile(chip[8:45,6:46],83)-np.percentile(chip[8:45,6:46],2)>.45*contrast:return
    votes=[]
    for frac in (.42,.52,.62):
        _,_,stats,_=cv2.connectedComponentsWithStats(np.uint8(chip<bg-frac*contrast))
        opts=[s for s in stats[1:] if s[0]>=45 and 21<=s[3]<=50 and 16<=s[2]<=47 and s[4]>145]
        if len(opts)!=1:continue
        l,t,d,e,_=opts[0]
        if not 55<=l+d*.5<=85 or d<.55*e:continue
        glyph=chip[t:t+e,l:l+d]<bg-frac*contrast
        # Two strokes at the cap, meeting in one foot without a crossbar.
        broad=glyph[round(.16*e):round(.34*e)].mean(0)>.5
        foot=glyph[round(.78*e):round(.93*e)].mean(0)>.45
        if not foot.any() or not broad.any():continue
        runs=np.flatnonzero(np.diff(np.r_[False,broad,False])).reshape(-1,2)
        if len(runs)!=2 or runs[1,0]-runs[0,1]<.18*d:continue
        if np.ptp(np.nonzero(foot)[0])>.67*d or abs(np.nonzero(foot)[0].mean()-.5*d)>.22*d:continue
        votes.append((l,t,d,e))
    if len(votes)<2:return
    l,t,d,e=np.rint(np.median(votes,0)).astype(int)
    points=coords[t:t+e,l:l+d].reshape(-1,2)
    rect=np.r_[points.min(0),points.max(0)]/shape
    return dict(u,recognized_unit='V',box=rect.tolist(),prefix_rechecked=True,
        isolated_contrast=round(float(contrast),2),shape_votes=len(votes))



def _contrast_layer(image,rect,gain):
    """Lift small low-contrast LCD strokes, clipped to the previously detected glass."""
    x,y,w,h=np.rint(np.array(rect)*np.tile(image.shape[1::-1],2)).astype(int)
    x,y=max(0,x),max(0,y)
    tile=image[y:h,x:w]
    if tile.size==0 or min(tile.shape[:2])<22 or max(tile.shape[:2])>1500:return
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    shade=cv2.GaussianBlur(gray.astype('f'),(0,0),max(3,min(tile.shape[:2])*.076))
    out=image.copy()
    out[y:h,x:w]=np.uint8(np.clip(210+(gray-shade)*gain,0,255))[:,:,None]
    return out


def repeat_tail(fills):
    """Independent contrast passes must agree on the whole number and its decimal."""
    if len(fills)<2 or len({v['text']for v in fills})!=1:return False
    if any(v['count']<12 or v['marks']<.66*v['count'] for v in fills):return False
    return sum(v['marks'] for v in fills)>=.75*sum(v['count'] for v in fills)


def double_check(reader,image,p,group,pair,detail):
    """Reconcile row evidence with glass geometry. Never borrow another display's unit."""
    from . import complete_glass as cg, display_symbols as sc, register_context as reg
    from . import field_review as fr, screen_photometry as light
    from .measurement_units import live_reading
    if (not live_reading(p) or not reg.permitted(p) or reader._over_budget() or
        not p.get("primary_row_bbox") or not reg.within(p["primary_row_bbox"],group["rect"]) or
        p.get("displays_found",1) not in (1,None) or group["panescore"]<.55 or
        p.get("unit_evidence")=="current_sector_and_wired_jack"):return
    summary=detail.get('summary')
    if not summary or not summary.get('text'):return
    previous=p["text"]
    rect=group["rect"]
    row=summary['text']
    if not reg.within(summary["box"],rect) or not sc.same_row(p["primary_row_bbox"],summary["box"]):return
    old=reg.body(previous);body=reg.body(row)
    def selector_check():
        unit=sc.unit_evidence(summary,{})
        if (not unit or not reg.within(unit['box'],rect) or unit['recognized_unit']==p['unit'] or
            unit['recognized_unit'] not in ('A','mA','µA','V','mV','µV') or unit['matches']<9
            or unit['prob']<.88 or unit['verify']<.9 or unit['matches']<.80*unit['n']
            or unit['rank']<4.5 or summary['dominance']<.82):return
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        z,_=light.analyze(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR),group["boxes"],pair,
                        reader.device,reader._over_budget)
        if not z or z['text']!=previous or z['dominance']<.8:return
        second=sc.unit_evidence(z,{})
        if (second and second['recognized_unit']==unit['recognized_unit'] and second['matches']>=7 and
            second['verify']>.88 and second['prob']>.82 and reg.coverage(second['box'],unit['box'])>.58):
            out=sc.refresh(p,summary,0.,unit)
            if out is p:return
            out['unit_checks']['previous_selector']=p['unit']
            return out
    if (previous==row and p.get("unit_source")=="rotary_selector_scale" and
        not p.get('unit_bbox') and p.get('unit') and summary['count']>=12):
        return selector_check()
    # Limit the secondary review to concrete disagreements. The old reading
    # and new observation always have to describe the very same primary row.
    missing=(previous==row and "." not in row and len(body)>=3 and
        not p.get('screen_bbox') and summary['count']>=12 and summary['dominance']>.77)
    signed=(previous[0].isdigit() and previous.endswith(row.lstrip('-')) and
        len(old)==len(body)+1 and len(body)>=3 and '.' in previous and '.' in row
        and summary['count']>=5 and summary['quality']>.62)
    ghost=(not previous.startswith('-') and row.startswith('-') and len(body)==len(old)
        and summary['dominance']>.91 and summary["count"]>=15 and summary['quality']>.76 and
        summary["minuses"]>.86*summary['count'] and detail.get("signed",0)>.44)
    tail=(body.startswith(old) and len(body)==len(old)+1 and len(old)>=3
          and "." in row and row.startswith(previous) and previous.startswith('-')==row.startswith('-')
          and summary['count']>=9 and summary['marks']>=.68*summary['count']
          and summary["dominance"]<.73)
    if not (missing or signed or ghost or tail) or max(image.shape[:2])>2600:return
    path=reader.root/"models"/cg.WEIGHT
    if not path.is_file():return
    net=cg.dl.load(path,'cpu')
    z=cg.consensus(net,image,rect)
    if not z or reader._over_budget():return
    geom=cg.axes(z)
    if geom is None or not cg.local_alignment(image,rect,p,geom):return
    box=cg.ink_box(image,z,geom)
    if reg.coverage(box,rect)<.84:return
    word=z['text'];proof={}
    reset=p.get('unit_source')=='rotary_selector_scale' or p.get('unit_evidence')=='visible_selector_and_decimal'
    unit=None
    if tail:
        # The last digit is optically incomplete. Require two independent
        # hypotheses for the same extra cell, and illumination-normalized ink.
        possible={s for s,_ in summary['alternatives'] if len(reg.body(s))==len(body) and s.startswith(previous)}
        agreed=possible.intersection(s for s,_ in z['alternatives'])
        if not agreed or z['hits']<6 or not z['text'].startswith(previous):return
        fills=[]
        for gain in (8.,10.,12.):
            alt=_contrast_layer(image,rect,gain)
            if alt is None or reader._over_budget():return
            v,_=light.analyze(alt,group['boxes'],pair,reader.device,reader._over_budget)
            if not v or v['text'] not in agreed or v['count']<12 or v['dominance']<.65:continue
            if not sc.same_row(v['box'],summary['box']):continue
            if previous.startswith('-') and v['minuses']<.75*v["count"]:continue
            fills.append(v)
        if not repeat_tail(fills):return
        word=fills[0]["text"]
        if not cg.punctuation(image,z,geom):return
        proof.update(method="contrast_at_row_end",exposures=len(fills),unresolved_digit=previous,
                     dot_votes=sum(v['marks'] for v in fills),total_votes=sum(v['count'] for v in fills))
    elif missing:
        if (not p.get('unit') or reg.body(word)!=old or '.'not in word or
            word.startswith('-')!=previous.startswith('-') or z['hits']<8 or z['original']<5 or
            z['dominance']<.78 or min(z['quality'])<.94):return
        dot=partial_dot(image,z,geom)
        if not dot:return
        proof.update(method="bottom_decimal",decimal=dot)
    else:
        if (z['hits']<12 or min(z['quality'])<.93 or z['dominance']<.93 or '.' not in word
            or word!='-'+row.lstrip('-') or not cg.punctuation(image,z,geom)):return
        bar=cg.short_bar(image,z,geom,pair[1],reader.device,reader._over_budget)
        if not bar:return
        if signed:
            # A dash cannot be part of an extra leading digit with visible
            # vertical sides above and below it.
            patch=cg.symbol_patch(image,np.array(bar['xy']),geom)
            bg=np.percentile(patch[16:64,30:66],70)
            if any(np.mean(tile<bg-.46*bar["contrast"])>.055 for tile in
                   [patch[18:30,31:63],patch[51:63,31:63]]):return
            if not any(t==word for t,_ in summary['alternatives']):return
        if ghost:
            if p.get("unit") in ("MV","mV","µV") and p.get('unit_evidence')=="same_row_print":
                unit=narrow_unit(image,summary)
                if unit and not reg.within(unit['box'],rect):return
                reset=True
            elif p.get("unit") and (not detail.get('unit') or
                 detail['unit']['recognized_unit']!=p.get("unit")):return
        proof.update(method="isolated_minus_and_row",bar=bar)
    if reader._over_budget():return
    mark=dict(text=word,angle=float(geom[-1]),box=box,count=z['hits'],valid=z['views'],
        marks=z['hits'] if '.'in word else 0,minuses=z['hits'] if word.startswith('-') else 0)
    answer=sc.refresh(dict(p,unit=None) if reset else p,mark,detail.get("signed",0.),unit,complete_margin=True)
    if answer.get('text')!=word:return
    answer.update(read_path='independent_glass_and_row',screen_bbox=rect,
                  screen_confidence=group['panescore'],displays_found=1)
    answer['screen_review']['proof']=proof
    if not answer.get('unit') and not reader._over_budget():
        answer=fr.read_selector(image,answer,reader.root/'models',reader._over_budget)
    return answer
