"""Read the complete strip between the last LCD digit and its frame.

A unit has to be visible in the display. Cropped text such as 'V' must not
erase a detached 'm'. A label on a nearby rotary switch is not a suffix.
"""
from functools import lru_cache
import cv2
import numpy as np

from . import emitting_rows as er

MODEL="endcap.torchscript"
LABELS=('?', 'V','A','mV','mA','µA','µV','kV','kA','Ω','kΩ','MΩ','Hz','kHz','°C','°F','W','mW','kW')


@lru_cache(maxsize=2)
def load(path):
    import torch
    with path.open("rb") as stream:
        return torch.jit.load(stream, map_location="cpu").eval()


def views(image,group,expired):
    output=[]
    for i,d in enumerate(group[:5]):
        if expired():return []
        if d.get('category')!=1 or d['height']<24 or d["conf"]<.466:continue
        tile,w,m=er.map_tile(image,d)
        for ox,oy,scale in ((0,0,1.),(-3.,2.,.965),(3.,-2.,1.04),(-1.,-1.,.875),(2.,3.,1.115)):
            factor=64./74.*scale
            t=np.array([[factor,0.,16.+ox-factor*(47+w)],[0.,factor,40.+oy-factor*74],[0.,0.,1.]])
            mat=t@m
            chip=cv2.warpPerspective(image,mat,(96,80),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
            output.append((i,np.linalg.inv(mat),cv2.cvtColor(chip,cv2.COLOR_BGR2GRAY)))
    return output


def scans(image,group,folder,expired):
    if expired()or not group or not(folder/MODEL).is_file():return []
    batch=views(image,group,expired)
    if len(batch)<5:return []
    import torch
    with torch.inference_mode():
        x=torch.from_numpy(np.stack([r[2]for r in batch])).float()[:,None]/255.
        out,heat,sz=load(folder/MODEL)(x)
        probs=out.softmax(1).numpy()
        size=sz[:,:2].numpy()*16
        prefix=sz[:,2].sigmoid().numpy()
        x0,y0=np.meshgrid(np.arange(4,96,8),np.arange(4,80,8))
        xy=heat.softmax(1).numpy()@np.stack((x0,y0),-1).reshape(-1,2)
    rows=[]
    for (i,m,_),p,ctr,(w,h),pref in zip(batch,probs,xy,size,prefix):
        best=np.argmax(p)
        quad=np.float32(ctr+np.float32([[-w,-h],[w,-h],[w,h],[-w,h]])*.5)
        ps=cv2.perspectiveTransform(quad[None],m)[0]
        if not np.isfinite(ps).all():continue
        rows.append(dict(i=i,unit=LABELS[best],score=round(float(p[best]),5),prefix=round(float(pref),5),
                  x=round(float(ctr[0]),2),y=round(float(ctr[1]),2),
                  width=round(float(w),2),height=round(float(h),2),
                  box=(np.r_[ps.min(0),ps.max(0)]/np.tile(image.shape[1::-1],2)).tolist()))
    return rows



def credible(rows,group,*,support=None):
    """Median across perturbations first, then count distinct detector views."""
    from collections import Counter
    from .instrument_scene import same,valid_box
    if len(rows)<10 or not group:return
    symbol,n=Counter(t["unit"]for t in rows).most_common(1)[0]
    if symbol not in ("A","V","µA","µV","mA","mV","kA","kV") or n<.79*len(rows):return
    prefixed=len(symbol)>1
    good=[t for t in rows if t["unit"]==symbol]
    if any(t['unit'] not in ('?',symbol) and t['score']>.73 for t in rows):return
    per={}
    for t in good:
        if not (6.5<=t['height']<=44 and 3.5<=t['width']<=42 and
                8<=t['y']<=74 and 18<t['x']<87 and valid_box(t['box'])):continue
        if prefixed and t['prefix']<.75 or not prefixed and t['prefix']>.20:continue
        per.setdefault(t['i'],[]).append(t)
    stable={i:items for i,items in per.items()if len(items)>=3}
    if len({group[i]["resolution"]for i in stable})<2:return
    observations=[v for items in stable.values()for v in items]
    if len(observations)<.69*len(rows):return
    boxes=[np.median([o["box"]for o in st],axis=0)for st in stable.values()]
    bbox=np.median(boxes,axis=0)
    if not all(same(bbox,b)for b in boxes):return
    med,upper=np.percentile([t["score"]for t in good],[50,75])
    high=sum(t['score']>.92 for t in observations)
    corroborated=False
    if support:
        other=support['unit']
        right=support['unit_checks'].get('position')=='right'
        if other==symbol:
            corroborated=(right and same(bbox,support.get("unit_bbox")))or (
                not right and support['unit_checks'].get('models')==3 and
                support['unit_checks'].get('views',0)>=3 and support['unit_checks'].get('score',0)>.985)
        elif (right and prefixed and other==symbol[-1] and same(bbox,support.get('unit_bbox'))):
            corroborated=True
        else:return
    if prefixed:
        if med<.924 or upper<.948 or high<.46*len(rows):return
    elif not (med>.94 and high>=.54*len(rows)):
        # A weak unit can be corroborated by a second printed legend, but
        # a caption alone never creates voltage or current on a blank LCD.
        if (not corroborated or len(stable)<4 or med<.798 or upper<.89 or n<18 or high<2
            or np.median([t['prefix']for t in good])>.055):return
    if not corroborated and (len(stable)<3 or med<.96 or n<.83*len(rows)):return
    checks=dict(position="right",views=len(stable),models=1,score=round(float(med),4),
        glyph=symbol,active_patch=True,repeated=len(observations),prefix_checked=True,
        corroborated=corroborated)
    if corroborated:checks["other_print"]=support["unit"]
    return dict(unit=symbol,unit_bbox=bbox.tolist(),unit_evidence="lcd_strip_with_prefix",unit_checks=checks)


def reconcile(image,group,folder,expired,other):
    """Check a base letter with the complete margin before trusting the SI scale."""
    from .instrument_scene import same
    if not group or group[0].get("category")!=1 or expired():return other,None
    if other and other['unit']not in ('A','V','mV','mA','µA','µV','kA','kV'):return other,None
    rows=scans(image,group,folder,expired)
    found=credible(rows,group,support=other)
    if not found:return other,None
    if other and other['unit']!=found['unit']:
        if (other['unit_checks'].get('position')=='right'
                 and other['unit']in ('A','V') and found['unit'].endswith(other["unit"])
                 and same(found['unit_bbox'],other['unit_bbox'])):return found,other
        return None,other
    if other and other['unit_checks'].get('position')=='right':return other,None
    return found,None


def exact_suffix_row(text, observations):
    """Confirm the entire signed string with a third exposure model.

    Only the missing dot may disagree across low-contrast crops. Conflicting
    digits or a minus cannot be resolved by the unit recognizer.
    """
    if not text or "." not in text or len(observations)<3:
        return False
    seen = [(s,p) for row in observations for s,p,*_ in row if p>.80]
    agreement = sum(s==text for s,p in seen)
    actual = sum(any(s==text and p>.80 for s,p,*_ in row) for row in observations)
    same_digits = sum(s in (text, text.replace(".","")) for s,p in seen)
    return (actual>=3 and agreement>=max(14,.58*len(seen))
            and same_digits>=.915*len(seen))


def attach(reader,image,prior):
    """Only enrich an otherwise complete and unlocked main row. A secondary
    measurement, switch caption or adjacent meter may not lend it a unit.
    """
    from . import field_rows as ff
    from .instrument_scene import same,valid_box
    from .measurement_units import UNIT_QUANTITY,inspection_result
    expired=reader._over_budget
    if (not prior or prior.get("kind")!="digital" or prior.get("status")!="candidate"
            or expired()or prior.get("value")is None or not prior.get("text")or ff.protected(prior)
            or reader.target_quantity is not None or not (reader.root/'models'/MODEL).is_file()):return prior
    screen=prior.get("screen_bbox")
    row=prior.get('primary_row_bbox')or prior.get('bbox')
    if not valid_box(row)or not valid_box(screen):return prior
    wh=image.shape[1::-1]
    if (row[3]-row[1])*wh[1]<24 or row[2]>screen[2]+.015:return prior
    nets=reader.control_screen
    if not nets or expired():return prior
    net,field,pin,device=nets
    potential=list(ff.keypoints(net,image,device,expired))
    hits=[]
    for group in er.clusters(potential):
        if expired():return prior
        g=group[0]
        if (len(group)<2 or g["conf"]<.55 or g["height"]<24 or g.get('category')!=1 or
            not same(row,er.bounds(g["poly"],wh))):continue
        active=scans(image,group,reader.root/'models',expired)
        if not active or expired():continue
        info=credible(active,group)
        if not info:
            aux=ff.family_unit(image,group,reader.root/'models',expired)
            info=credible(active,group,support=aux)
        if not info:continue
        u=np.asarray(info["unit_bbox"])
        ctr=(u[:2]+u[2:])*.5
        if (np.any(ctr<screen[:2]) or np.any(ctr>screen[2:]) or ctr[0]<row[2]-.025*(row[2]-row[0])
            or not row[1]-.06*(row[3]-row[1])<ctr[1]<row[3]+.06*(row[3]-row[1])):continue
        # An independent sequence check must reproduce the selected number
        # including sign, fraction position and displayed leading zeros.
        import torch
        with torch.inference_mode():
            votes=ff.read_votes(image,group,(field,pin,device),expired)
        ids={j for j,v in enumerate(votes) if sum(s==prior['text']and p>.855 and net=='raw'
                     for s,p,net,*_ in v)>=2}
        total=sum(p for v in votes for s,p,net,*_ in v if net=='raw')
        exact=sum(p for v in votes for s,p,net,*_ in v if net=='raw'and s==prior['text'])
        if len(ids)<2 or exact<max(5.4,.63*total):
            # In a low-contrast row the binary views can erase the decimal.
            # Require that both readers see the same signed body and that
            # the raw colour network actually recovers the full string.
            from . import miniature_rows
            text=prior["text"]
            if (expired() or "." not in text or len(ids)<2 or exact<6.4 or
                    g['conf']<.78 or not reader.pixel_screen):continue
            body=sum(p for v in votes for s,p,model,*_ in v if model=="raw" and
                     s in (text,text.replace(".","")))
            if body<.76*total:continue
            with torch.inference_mode():
                aux=miniature_rows.read_again(reader.pixel_screen[1],device,image,group,expired)
            exact_count=sum(s==text and p>.76 for v in aux for s,p,*_ in v)
            repeated=sum(sum(s==text and p>.76 for s,p,*_ in v)>=2 for v in aux)
            if repeated<3 or exact_count<15:continue
            if exact_count<.515*sum(map(len,aux)):
                # This path only verifies an independently observed unit,
                # never edits or normalizes the existing numerical reading.
                if (expired() or not info["unit_checks"].get("corroborated")
                        or body<.93*total or repeated<4 or exact_count<.39*sum(map(len,aux))):continue
                verifier=getattr(reader,"luminous_screen",None)
                if verifier is None:continue
                with torch.inference_mode():
                    third=miniature_rows.read_again(verifier,device,image,group,expired)
                if not exact_suffix_row(text,third):continue
                info["unit_checks"]["additional_sequence_confirmation"]=True
            info['unit_checks'].update(exact_row_views=repeated)
        hits.append(info)
    if expired()or len(hits)!=1:return prior
    return inspection_result(dict(prior,**hits[0],reading_basis="with_unit",
                                  quantity=UNIT_QUANTITY[hits[0]['unit']]))
