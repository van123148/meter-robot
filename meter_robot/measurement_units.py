"""Read engineering prefixes and associate visible unit labels with a physical screen row."""
import math
import re
import unicodedata

import numpy as np

UNIT_QUANTITY={
    **dict.fromkeys(("A","mA","µA","μA","kA","MA","nA"),"current"),
    **dict.fromkeys(("V","mV","kV","µV","μV","nV","MV"),"voltage"),
    **dict.fromkeys(("Pa","kPa","MPa","hPa","mbar","bar","psi","mmHg","inHg","kg/cm²","kgf/cm²","inH2O","mmH2O","atm"),"pressure"),
    **dict.fromkeys(("°C","°F"),"temperature"),
    **dict.fromkeys(("rpm","r/min"),"rotation_speed"),
    **dict.fromkeys(("km/h","mph","m/s"),"speed"),
    **dict.fromkeys(("g","kg","lb","oz"),"mass"),
    **dict.fromkeys(("kWh","Wh"),"energy"),
    **dict.fromkeys(("Ω","kΩ","MΩ"),"resistance"),
    **dict.fromkeys(("Hz","kHz","MHz","mHz"),"frequency"),
    **dict.fromkeys(("F","mF","µF","nF","pF"),"capacitance"),
    "W":"power","kW":"power","mW":"power","µW":"power","μW":"power","dBm":"power_level","%":"percentage","cm":"length",
}
QUANTITIES=tuple(sorted(set(UNIT_QUANTITY.values())))
INSPECTION_QUANTITIES = ('current', 'temperature', 'voltage')


def normalize_target(value):
    """Keep a single station setting compatible and accept a group at mixed stations."""
    if value is None:
        return None
    choices = [value] if isinstance(value, str) else value
    if not isinstance(choices, (list, tuple)) or not choices:
        raise ValueError('Select at least one measurement quantity')
    if any(not isinstance(q, str) or q not in QUANTITIES for q in choices):
        raise ValueError(f'Unknown measurement quantity in {value!r}')
    unique = tuple(dict.fromkeys(choices))
    return unique[0] if len(unique) == 1 else unique


def quantity_matches(quantity, target):
    if isinstance(target, str):
        return quantity == target
    return target is None or quantity in target


def live_reading(row):
    value = row.get('value')
    return (row.get('status') in (None, 'candidate') and not row.get('display_state')
            and isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value))


def format_digital_row(row):
    """Keep the physical transcription and a conventional signed decimal for display."""
    raw=row.get('text')
    if live_reading(row) and isinstance(raw,str) and re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)',raw):
        return dict(row,normalized_text=re.sub(r'^([+-]?)\.',r'\g<1>0.',raw))
    if 'normalized_text' in row:
        return {k:v for k,v in row.items() if k!='normalized_text'}
    return row


def apply_target(result,target):
    if target is None:
        return result
    request = {'requested_quantity':target} if isinstance(target,str) else {'requested_quantities':list(target)}
    if result.get('status') in ('error','stale') or result.get('display_state'):
        out=dict(result,value=None,text=None,unit=None,quantity=None,**request)
        out.pop('normalized_text',None)
        return out
    quantity = UNIT_QUANTITY.get(result.get('unit'))
    if (result.get('kind')=='pointer' and result.get('value') is None and result.get('value_bounds')
            and quantity_matches(quantity,target)):
        return dict(result,quantity=quantity,**request)
    if live_reading(result) and quantity_matches(quantity,target):
        return dict(result,quantity=quantity,**request)
    channels = result.get('channels',[]) if result.get('kind') in (None,'digital','pointer') else []
    matches=[(i,c) for i,c in enumerate(channels) if live_reading(c)
             and (result.get('kind')!='pointer' or c.get('role')=='instrument')
             and quantity_matches(UNIT_QUANTITY.get(c.get('unit')),target)]
    if len(matches)==1:
        i,ch=matches[0]
        out={k:v for k,v in result.items() if k in ('kind','channels','classification','instrument_type','alarm','acceptance_passed')}
        return dict(out|ch,status='candidate',selected_channel=i,quantity=UNIT_QUANTITY[ch['unit']],**request)
    cleared={k:v for k,v in result.items() if k not in ('normalized_text','digit_string','decimal_method','unit_evidence','unit_bbox','observed_unit','selected_channel','value_bounds')}
    reason='multiple_matching_measurements' if matches else 'requested_quantity_not_visible'
    return dict(cleared,status='multi_display' if matches else 'unreadable',value=None,text=None,unit=None,
                quantity=None,reason=reason,**request)


_REVIEW_FLAGS = ('wiring_conflict','optical_only','unit_inferred','review_required')


def needs_review(row):
    """Keep a useful optical transcription out of automatic measurements."""
    if any(row.get(k) for k in _REVIEW_FLAGS):
        return True
    # Some display parsers copy just the value, text and unit up to the
    # parent. Never lose a per-row warning when that headline is selected.
    # Siblings (other instruments) must remain eligible.
    for key,selection in (('channels','selected_channel'),('instruments','selected_instrument')):
        index=row.get(selection)
        for i,item in enumerate(row.get(key) or ()):
            if not isinstance(item,dict) or not any(item.get(k) for k in _REVIEW_FLAGS):
                continue
            if i==index:
                return True
            if (index is None and row.get('value') is not None and row.get('bbox') is not None
                    and row.get('value')==item.get('value') and row.get('unit')==item.get('unit')
                    and np.array_equal(row['bbox'],item.get('bbox'))):
                return True
    return False


def inspection_result(result, target=None):
    """Publish only live rows with a visible unit for the station's quantities."""
    allowed = target if target is not None else INSPECTION_QUANTITIES
    if any(result.get(k) for k in _REVIEW_FLAGS):
        shown = apply_target(result, target) if target is not None else result
        out = dict(shown, measurements=[], review_required=True, alarm=None, acceptance_passed=False)
        if result.get('wiring_conflict') or result.get('optical_only'):
            out['optical_only'] = True
        return out
    channels = result.get('channels') or []
    matches = []
    if result.get('kind') in ('digital','pointer') and not result.get('display_state') and result.get('status') not in ('error','stale'):
        matches = [(i, ch) for i, ch in enumerate(channels) if live_reading(ch)
                   and (result.get('kind')!='pointer' or ch.get('role')=='instrument')
                   and quantity_matches(UNIT_QUANTITY.get(ch.get('unit')), allowed)]
    chosen = result
    # Neighboring LED windows have independent readings. An OCR omission on one
    # label must not make another window the main value of the entire panel.
    parallel_windows = result.get('read_path') == 'led_panel' and result.get('status') == 'multi_display'
    if target is not None or (matches and not parallel_windows):
        chosen = apply_target(result, allowed)
        if target is None:
            chosen.pop('requested_quantities', None)
    if needs_review(chosen):
        chosen = dict(chosen, review_required=True, alarm=None, acceptance_passed=False)
    digital=chosen.get('kind')=='digital'
    if digital:
        chosen=format_digital_row(chosen)
        if chosen.get('channels'):
            chosen=dict(chosen,channels=[format_digital_row(c) for c in chosen['channels']])
    readings = []
    primary = chosen.get('selected_channel')
    used_primary = False
    for idx, channel in matches:
        row = chosen if idx == primary and live_reading(chosen) else channel
        readings.append((idx, row))
        used_primary |= idx == primary or (row.get('value') == chosen.get('value')
                        and row.get('unit') == chosen.get('unit') and np.array_equal(row.get('bbox'),chosen.get('bbox')))
    if live_reading(chosen) and quantity_matches(UNIT_QUANTITY.get(chosen.get('unit')), allowed) and not used_primary:
        readings.insert(0, (primary, chosen))
    measures = []
    for idx, row in readings:
        if needs_review(row):
            continue
        if digital:
            row=format_digital_row(row)
        measure = {key:row[key] for key in ('text','normalized_text','value','unit','bbox','unit_bbox','estimate_only') if key in row}
        measure['quantity'] = UNIT_QUANTITY[row['unit']]
        if idx is not None:
            measure['channel_index'] = idx
        measures.append(measure)
    return dict(chosen, measurements=measures)


def screen_unit(text):
    # Normalize full-width and single-code-point SI marks before separating
    # the prefix. Case folding the whole token would merge milli and mega.
    word=re.sub(r"\s+", "", unicodedata.normalize("NFKC",text)).replace("μ","µ")
    word=word.replace("cm2","cm²")
    word=re.sub(r"^(?:AC|DC)|(?:AC|DC)$","",word,flags=re.I)
    if word in UNIT_QUANTITY:
        return word
    m=re.fullmatch(r"([pnumµkKM]?)([vVaAwWfFΩ]|[Hh][Zz]|[Oo][Hh][Mm]|[Pp][Aa])",word)
    if m:
        prefix={"u":"µ","K":"k"}.get(m[1],m[1])
        suffix={"hz":"Hz","ohm":"Ω","pa":"Pa"}.get(m[2].lower(),m[2].upper())
        if prefix+suffix in UNIT_QUANTITY:
            return prefix+suffix
    return {"dbm":"dBm","°c":"°C","°f":"°F","%rh":"%","kwh":"kWh"}.get(word.lower())


def unit_labels(tokens):
    words=[(str(s).strip(),float(c),np.asarray(box,float)) for s,c,box in tokens]
    labels=[]
    for word,conf,box in words:
        u=screen_unit(word)
        if (not u and word.lower()!='c') or conf<.50:
            continue
        x,y,r,b=box
        # OCR can separate the prefix from its unit; never return the bare suffix in that case.
        height=b-y
        parts=[(p,c,q) for p,c,q in words if p in ('m','M','k','K','n','p','u','µ','μ','°')
               and -.15*height<=x-q[2]<.60*height
               and abs((q[1]+q[3]-y-b)*.5)<(.68 if p=='°' else .4)*height]
        if parts:
            if len(parts)!=1:
                continue
            p,c,q=parts[0]
            u=screen_unit(p+word)
            if not u or c<.45:
                continue
            box=np.r_[np.minimum(q[:2],box[:2]),np.maximum(q[2:],box[2:])]
            conf=min(c,conf)
        if u:
            labels.append((u,conf,box))
    return labels


def assign_units(rows,labels):
    """Assign each label once. Prefer beside the digits to a legend above the row."""
    labels=[(u,c,np.asarray(bounds,float)) for u,c,bounds in labels]
    assigned=[[] for _ in rows]
    for unit,conf,box in labels:
        if unit in ('V','A') and any(u!=unit and u.endswith(unit) and UNIT_QUANTITY.get(u)==UNIT_QUANTITY[unit]
            and max(abs(q[[1,2,3]]-box[[1,2,3]]))<.65*(box[3]-box[1]) for u,_,q in labels):
            continue
        x,y,r,b=box; cx=(x+r)/2;cy=(y+b)/2
        choices=[]
        for index,row in enumerate(rows):
            l,t,rr,bb=row.box; h=row.height
            if not .055*h < b-y < .88*h:
                continue
            gap=(x-rr)/h; vertical=(cy-(t+bb)/2)/h
            if -.30<gap<1.65 and abs(vertical)<=.65:
                cost=.35*abs(gap)+abs(vertical)
            elif l+(rr-l)*.35<cx<rr+.55*h and (-.55<(t-cy)/h<.54 or -.16<(cy-bb)/h<.48):
                cost=.78+.22*abs(cx-rr)/h+min(abs(cy-t),abs(cy-bb))/h
            else:
                continue
            choices.append((cost,index))
        choices.sort()
        if choices and (len(choices)==1 or choices[1][0]-choices[0][0]>.13):
            cost,index=choices[0];assigned[index].append((cost,unit,conf,box))
    result=[]
    for group in assigned:
        group.sort(key=lambda q:q[0])
        if not group or any(u!=group[0][1] and cost<group[0][0]+.40 for cost,u,_,_ in group[1:]):
            result.append(None)
        else:
            _,u,_,box=group[0];result.append((u,box))
    return result
