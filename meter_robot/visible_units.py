"""Review the printed SI legend in the pixels of an existing reading.

A prefix changes the unit, not the transcribed digits. A raised exponent
changes a dial's scale, never a numeric display or an already scaled dial.
All changes remain candidates for review.
"""
from typing import NamedTuple
import cv2
import numpy as np

from .fast_match import over_deadline
from .measurement_units import UNIT_QUANTITY, live_reading, screen_unit
from .unit_print import letter


class Glyph(NamedTuple):
    x: int
    y: int
    r: int
    b: int
    char: str

    @property
    def h(self):
        return self.b-self.y


def _glyphs(mask):
    _, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats)>160:
        return []
    glyphs=[]
    for i,(x,y,w,h,n) in enumerate(stats[1:],1):
        if (w<2 or n<5 or x==0 or y==0 or x+w==mask.shape[1] or y+h==mask.shape[0]):
            continue
        char='?'
        if w>2*h and n>.65*w*h:
            char='-'
        elif h>=6 and .18*h<w<1.95*h and .09*w*h<n<.92*w*h:
            component=ids[y:y+h,x:x+w]==i
            label,score,margin=letter(component)
            # O and zero have nearly identical silhouettes. The zero is
            # only used as part of a multiplication sign and a preceding 1.
            if label in ('0','O') and score>.81:
                char='0'
            elif score>.80 and margin>.05:
                char=label
        glyphs.append(Glyph(int(x),int(y),int(x+w),int(y+h),char))
    return sorted(glyphs)


def _exponent(line):
    """A genuine ×10 followed by one elevated signed numeral, never ×103."""
    if len(line) not in (4,5):
        return None
    cross,one,zero,*power=line
    if (cross.char,one.char,zero.char)!=('X','1','0'):
        return None
    h=zero.h
    if (not .45*h<=cross.h<=1.2*h or abs(one.h-h)>.2*h or
            abs(one.b-zero.b)>.17*h or abs(cross.b-zero.b)>.36*h):
        return None
    sup=power[-1]
    if not (sup.char in '123456789' and .30*h<sup.h<.83*h and
            zero.y-.35*h<sup.b<zero.y+.60*h and sup.y<zero.y+.1*h):
        return None
    if len(power)==2:
        sign=power[0]
        if sign.char!='-' or not (sup.y<=(sign.y+sign.b)/2<=sup.b):
            return None
    return int(sup.char)*(-1 if len(power)==2 else 1)


def _lines(parts, digital, extent):
    for cap in parts:
        h=cap.h
        if cap.char not in 'AVW' or h<9:
            continue
        if not (.08*extent<h<.91*extent if digital else .032*extent<h<.34*extent):
            continue
        # Require an isolated label. Never pick the A out of MAX or AC.
        nearby=[p for p in parts if p!=cap and p.y<cap.b-.08*h and p.b>cap.y-.48*h
                and p.h<1.55*h and (p.h>.20*h or p.char=='-')]
        if any(p.x+p.r>cap.x+cap.r and p.x-cap.r<.56*h for p in nearby):
            continue
        line=[]
        left=cap.x
        # Kerning can overlap character bounding boxes even when the ink
        # components are separate. Never drop a prefix touching V's top arm.
        for p in sorted((v for v in nearby if v.x+v.r<=cap.x+cap.r),key=lambda v:-v.r):
            if left-p.r>.72*h:
                break
            if left-p.r<-.25*h:
                line.append(Glyph(0,0,0,0,'?'))
                break
            line.append(p)
            left=p.x
        prefix=''
        if line and line[0].char in 'mMkKuµ':
            p=line.pop(0)
            if not (.44*h<=p.h<=1.2*h and abs(p.b-cap.b)<(.41 if p.char in 'µu' else .2)*h):
                continue
            prefix=p.char
        unit=screen_unit(prefix+cap.char)
        if not unit:
            continue
        exponent=_exponent(line[::-1]) if line and not digital else None
        if line and exponent is None:
            continue
        if not digital and not prefix and exponent is None:
            continue
        group=[p for p in parts if left<=p.x<cap.r and p.b>=cap.y-h and p.y<=cap.b+h/3]
        yield unit,exponent,np.array([left,min(p.y for p in group),cap.r,max(p.b for p in group)])


def _box(row,keys=('primary_row_bbox','bbox')):
    for key in keys:
        b=row.get(key)
        if isinstance(b,(tuple,list,np.ndarray)) and np.shape(b)==(4,):
            q=np.asarray(b,dtype=float)
            if (q>=0).all() and (q<=1).all() and (q[2:]>q[:2]).all():
                return q
    return None


def _observe(image,row,kind):
    box=_box(row)
    digital=kind=='digital'
    suffix=_box(row,('unit_bbox',))
    if box is None:
        if digital and suffix is not None:
            box=suffix
        elif not digital:
            box=_box(row.get('classification') or {})
        if box is None:
            return None
    size=np.tile(image.shape[1::-1],2)
    x,y,r,b=box*size
    h=b-y
    if digital and suffix is not None:
        a,e,z,f=suffix*size
        h=(f-e)*2
        if h<16:
            return None
        roi=[a-h,e-.4*h,z+.75*h,f+.4*h]
    elif min(h,r-x)<16:
        return None
    elif digital:
        # Read the immediate suffix of the digit band, not a different row
        # or the controls on the bezel of the instrument.
        roi=[r-.30*h,y-.32*h,r+2.60*h,b+.32*h]
    else:
        w=r-x
        roi=[x+.06*w,y+.12*h,r-.06*w,b-.10*h]
    l,t,u,v=np.rint(np.clip(roi,0,size)).astype(int)
    if min(u-l,v-t)<12:
        return None
    gray=cv2.cvtColor(image[t:v,l:u],cv2.COLOR_BGR2GRAY)
    scale=min(1.,480/max(gray.shape))
    if scale<1:
        gray=cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    if np.ptp(gray)<28:
        return None
    level,_=cv2.threshold(gray,0,255,cv2.THRESH_OTSU)
    # Two cuts bracket the foreground. Each must independently recover
    # the same letters, exponent and location, with the same polarity.
    candidate=[]
    for inverse in (False,True):
        votes=[]
        for offset in (-9,9):
            if over_deadline():
                return None
            mask=np.uint8((gray>np.clip(level+offset,1,253))!=inverse)
            if mask.mean()>.54:
                break
            options=[]
            for unit,exponent,region in _lines(_glyphs(mask),digital,h*scale):
                region=region/scale+np.array([l,t,l,t])
                cx,cy=(region[:2]+region[2:])/2
                if digital and suffix is not None:
                    if abs(region[2]-z)>.22*h or abs(cy-(e+f)/2)>.30*h:
                        continue
                elif digital:
                    if not (r-.12*h<=region[0] and cx<r+1.52*h and y-.06*h<=cy<=b+.06*h):
                        continue
                elif not (x+.15*(r-x)<cx<r-.15*(r-x) and y+.19*h<cy<b-.14*h):
                    continue
                options.append((unit,exponent,region))
            if len(options)!=1:
                break
            votes.extend(options)
        if len(votes)==2 and votes[0][:2]==votes[1][:2]:
            a,c=votes[0][2],votes[1][2]
            if np.max(np.abs(a-c))<=max(2,.13*(a[3]-a[1])):
                candidate.append((*votes[0][:2],(a/size).tolist()))
    return candidate[0] if len(candidate)==1 else None


def _single(image,row,kind):
    if (kind not in ('digital','pointer') or not live_reading(row)
            or row.get('alarm') is not None or row.get('acceptance_passed')
            or any(row.get(k) for k in ('display_state','station_id','unit_conflict','wiring_conflict',
                    'configured_range','active_terminal','active_range','selected_range','scale_selection_uncertain',
                    'scene_incomplete','ambiguous_target','visible_legend','requested_quantity','requested_quantities'))):
        return row
    prior=row.get('unit')
    if prior not in (None,'','V','A','W') and kind=='digital':
        return row
    if row.get('multiplier') not in (None,1):
        return row
    answer=_observe(image,row,kind)
    if answer is None:
        return row
    unit,exp,box=answer
    quantity=UNIT_QUANTITY[unit]
    if ((unit==prior and exp is None) or row.get('quantity') not in (None,quantity)
            or prior and prior not in (unit,unit[-1])
            or row.get('observed_unit') not in (None,unit)):
        return row
    proof=dict(prior_unit=prior,box=box,unit=unit,exponent=exp)
    out=dict(row,unit=unit,unit_bbox=box,unit_source='two_threshold_print',quantity=quantity,
             visible_legend=proof,review_required=True,acceptance_passed=False,alarm=None,measurements=[])
    if kind=='pointer' and row.get('instrument_type') in (None,'pointer_unspecified'):
        out['instrument_type']={'current':'ammeter','voltage':'voltmeter'}.get(quantity,'pointer_unspecified')
    if exp is not None:
        value=row['value']
        if (row.get('printed_value') not in (None,value) or row.get('value_bounds')
                or len(row.get('anchor_values') or [])<2 or row.get('text') is not None):
            return row
        factor=10.**exp
        if not np.isfinite(value*factor):
            return row
        out.update(value=value*factor,printed_value=value,multiplier=factor)
    return out


def _same(parent,child,field,i):
    if not live_reading(parent) or parent.get('value')!=child.get('value'):
        return False
    selected=parent.get('selected_'+field)
    if selected is not None:
        return selected==i
    box=_box(parent)
    return box is not None and np.array_equal(box,_box(child))


def _sync(row,source):
    fields=('unit','unit_bbox','unit_source','quantity','visible_legend','review_required',
            'acceptance_passed','alarm','value','printed_value','multiplier','instrument_type')
    return dict(row,**{k:source[k] for k in fields if k in source},measurements=[])


def review(image,result):
    """Update a live candidate and its copies while preserving unrelated channels."""
    if (not isinstance(result,dict) or not isinstance(image,np.ndarray) or image.dtype!=np.uint8
            or image.ndim!=3 or image.shape[2]!=3 or over_deadline()
            or result.get('alarm') is not None or result.get('acceptance_passed')
            or any(result.get(k) for k in ('display_state','station_id','scene_incomplete','visible_legend',
                    'requested_quantity','requested_quantities','ambiguous_target','wiring_conflict','unit_conflict'))
            or result.get('status') not in ('candidate','multi_display',None)):
        return result
    kind=result.get('kind')
    out=_single(image,result,kind)
    duplicates=[]
    changed={}
    for field in ('instrument','channel'):
        children=result.get(field+'s')
        if not children:
            continue
        revised=list(children)
        for i,row in enumerate(children):
            if not isinstance(row,dict) or over_deadline():
                return result
            same=_same(result,row,field,i)
            if same:
                duplicates.append((field,i))
            updated=_single(image,row,row.get('kind') or kind)
            if updated is row:
                continue
            if same:
                if 'visible_legend' in out and (out['unit'],out['value'])!=(updated['unit'],updated['value']):
                    return result
                out=_sync(out,updated)
            revised[i]=updated
            changed[field,i]=row
        if any(r is not old for r,old in zip(revised,children)):
            out=dict(out,**{field+'s':revised})
    if 'visible_legend' in out:
        for field,i in duplicates:
            siblings=list(out[field+'s'])
            old=result[field+'s'][i]
            if old.get('unit') not in (None,result.get('unit'),out['unit']) or old.get('alarm') is not None:
                return result
            siblings[i]=_sync(old,out)
            changed[field,i]=old
            out[field+'s']=siblings
    if out is result:
        return result

    def affected(measure):
        for key in ('instrument','channel'):
            idx=measure.get(key+'_index')
            if idx is not None:
                return (key,idx) in changed
        rows=list(changed.values())
        if 'visible_legend' in out:
            rows.append(result)
        return any(measure.get('value')==r.get('value') and
                   (_box(measure) is None or np.array_equal(_box(measure),_box(r))) for r in rows)

    if result.get('measurements'):
        out['measurements']=[m for m in result['measurements'] if not affected(m)]
    return out
