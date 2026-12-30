"""Physical unit behind a pointer tail on a wide-sweep pressure dial."""
import numpy as np

from . import field_review as fr, face_units as fu
from .measurement_units import live_reading, UNIT_QUANTITY

TOKENS=fu.WORDS[:16]+("V A mA mV kV kA µA µV Hz RPM VOLT AMP OIL WATER VACUUM PRESSURE").split()
WEIGHT="covered_unit.torchscript"
DIAL="oblique_pressure.torchscript"


def evidence(image,tag,folder,expired):
    xy=tag['xy']
    u,v=tag['axes']
    trials=[dict(xy=xy+delta*u,axes=np.array([scale*u,h*v]))
            for scale in (1.,1.19,1.41) for delta in (-.25,-.13,0,.13,.25) for h in (.88,1.15)]
    obscured=fu.words(image,trials,folder,expired,TOKENS,WEIGHT)
    base=fu.words(image,trials,folder,expired)
    if expired() or len(base)!=len(trials) or len(obscured)!=len(trials):return
    verified=[(i,q)for i,q in enumerate(obscured)if q and q.get('unit') and
        UNIT_QUANTITY.get(q["unit"])=="pressure" and q["score"]>.69 and q["hits"]>=6]
    if len(verified)<3 or len({i//10 for i,_ in verified})<2:return
    rank,top=max(verified,key=lambda t:t[1]["score"])
    unit=top["unit"]
    if top['score']<.87 or any(v["unit"]!=unit for i,v in verified):return
    if any(v and v.get("unit")not in (None,unit) and v['score']>.71 for v in base+obscured):return
    # Missing the initial character can flip the scale by orders of magnitude.
    # Inspect the wider left edge too. Abstain when a different prefix is seen.
    if any(v and v.get("unit")not in (None,unit) and
           UNIT_QUANTITY.get(v["unit"])=="pressure" and v['score']>.47 for v in base+obscured):return
    support=[v for v in base if v and v.get("unit")==unit and v['score']>.33]
    if len(support)<2 or max(v["score"] for v in support)<.47:return
    if unit in ("Pa","bar","atm","psi") and not any(i//2%5<=2 for i,v in verified):return
    return unit,trials[rank],dict(visible=top,face_verifier=max(support,key=lambda t:t["score"]),
            models=2,compatible_proposals=len(verified),baseline_support=len(support),occluded=True)


def review(reader,image,p):
    if (p.get("kind")!="pointer" or not live_reading(p) or p.get("status")!="candidate"
        or p.get("quantity") not in (None,"pressure") or p.get("multiplier") not in (None,1.)
        or not p.get("bbox") or not p.get("tip_xy_normalized") or not p.get("pivot_xy_normalized")
        or any(p.get(k) for k in ("channels","instruments","unit","observed_unit","unit_conflict",
                 "unit_evidence","unit_bbox","active_range","configured_range","alarm","active_terminal",
                 "station_id","ambiguous_target","acceptance_passed","scale_selection_uncertain"))
        or reader._over_budget()):return p
    details=p.get('graduation_evidence')or{}
    if ((details.get('sweep_deg')or 0)<194 or len(details.get('anchors')or[])<3 or
        details.get('agreement',0)<2 or (details.get('shaft_ink')or{}).get("connected",0)<.64):return p
    folder=reader.root/'models'
    if not all((folder/n).is_file()for n in (WEIGHT,DIAL,"face_word.torchscript")):return p
    wh=np.array(image.shape[1::-1])
    pivot,tip=np.array([p['pivot_xy_normalized'],p['tip_xy_normalized']])*wh
    radius=np.linalg.norm(tip-pivot)
    if radius<81:return p
    dl=fr.landmarks
    axis=(pivot-tip)/radius
    # A word occluded by a counterweight must lie along the continuation
    # of the measured shaft, on the opposite side of the pivot.
    views=dl.predict(dl.load(folder/DIAL,reader.device),reader.device,image,p["bbox"],expired=reader._over_budget)
    candidates=[]
    for tag in fu.proposals(views):
        if reader._over_budget():return p
        if tag['support']<3 or tag['heat']<.22:continue
        offset=tag['xy']-pivot
        along=offset@axis
        w,h=np.linalg.norm(tag["axes"],axis=1)
        if not (.24*radius<along<.76*radius and np.linalg.norm(offset-along*axis)<.63*w and
                .086*radius<w<.58*radius and .036*radius<h<.22*radius and 1.05<w/h<6.3):continue
        out=evidence(image,tag,folder,reader._over_budget)
        if out:candidates.append(out)
    if len(candidates)!=1 or reader._over_budget():return p
    u,tag,checks=candidates[0]
    return fr.publish_unit(p,u,'occluded_unit_on_needle_axis',fu.bbox(wh,tag),checks)
