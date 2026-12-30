"""Resolve a downward shaft against graduated marks below its pivot."""
import cv2
import numpy as np
from scipy.signal import find_peaks

from .optical_dial import tokens
from .unit_print import letter


def eligible(prior):
    if (prior.get("kind") != "pointer" or prior.get("status") not in (None,"candidate")
            or prior.get("read_path") != "local_angular_bracket" or prior.get("value") is None
            or prior.get("geometry_method") != "visible_needle_and_hub"
            or prior.get("unit") not in (None,"V") or prior.get("observed_unit") not in (None,"V")
            or prior.get("quantity") not in (None,"voltage")
            or prior.get("channels") or prior.get("selected_channel") is not None
            or prior.get("active_terminal") or prior.get("active_range") is not None
            or prior.get("scale_selection_uncertain") or prior.get("multiplier",1) != 1):
        return False
    axis=np.asarray([prior.get("pivot_xy_normalized"),prior.get("tip_xy_normalized")],float)
    return (axis.shape==(2,2) and np.isfinite(axis).all() and np.all((axis>=0)&(axis<=1))
            and axis[1,1]-axis[0,1]>abs(axis[1,0]-axis[0,0]) and len(prior.get("anchor_values") or [])>=2)


def shaft(gray,hub,tip):
    # Fit the exposed section of the line. The tip and the estimated centre
    # can each be several pixels away from the real shaft on oblique views.
    length=tip[1]-hub[1]
    yy=np.arange(int(hub[1]+.26*length),int(hub[1]+.98*length))
    window=max(3,round(.07*length)); side=max(2,round(.047*length))
    xx=np.rint(hub[0]+(yy-hub[1])*(tip[0]-hub[0])/length).astype(int)[:,None]+np.arange(-window,window+1)
    if yy.size<14 or xx.min()<side or xx.max()+side>=gray.shape[1] or yy[0]<0 or yy[-1]>=gray.shape[0]:
        return None
    dark=np.minimum(gray[yy[:,None],xx-side],gray[yy[:,None],xx+side])-gray[yy[:,None],xx]
    best=dark.argmax(axis=1)
    pts=xx[np.arange(len(yy)),best]
    valid=dark.max(1)>15
    if valid.mean()<.65:
        return None
    line=cv2.fitLine(np.column_stack((pts[valid],yy[valid])).astype("float32"),cv2.DIST_HUBER,0,.01,.01).ravel()
    if abs(line[1])<.75:
        return None
    slope=float(line[0]/line[1]); origin=float(line[2]-slope*line[3])
    inlier=valid & (abs(pts-(origin+slope*yy))<max(1.4,.018*length))
    if inlier.mean()<.65 or any(v.mean()<.4 for v in np.array_split(inlier,3)):
        return None
    return slope,origin


def voltage_glyph(gray,hub,tip,line,ocr):
    length=tip[1]-hub[1]
    y0=max(0,int(hub[1]+.35*length));y1=min(len(gray),int(hub[1]+.98*length))
    x0=max(0,int(hub[0]-.46*length));x1=min(gray.shape[1],int(hub[0]+.46*length))
    if min(y1-y0,x1-x0)<15:return None
    zoom=3
    raw=cv2.resize(gray[y0:y1,x0:x1],None,fx=zoom,fy=zoom,interpolation=cv2.INTER_CUBIC)
    background=cv2.GaussianBlur(raw,(0,0),max(4,.045*length*zoom))
    dark=(background-raw>max(12,float(np.percentile(background-raw,93))*.52)).astype("uint8")
    xshaft=(line[1]+line[0]*(y0+np.arange(len(raw))/zoom)-x0)*zoom
    observations=[]
    for strip in (1.,1.6):
        cleaned=dark.copy()
        cleaned[abs(np.arange(raw.shape[1])[None,:]-xshaft[:,None])<=strip*zoom]=0
        _,lab,stats,_=cv2.connectedComponentsWithStats(cleaned,8)
        for idx,(x,y,w,h,_) in enumerate(stats[1:],1):
            if not (.065*length*zoom<=h<=.26*length*zoom and .49*h<w<1.33*h):
                continue
            glyph=(lab[y:y+h,x:x+w]==idx)
            # An adjacent prefix or letter changes the unit. Examine the same
            # text row in the cleaned mask, including thin strokes like "m".
            adjacent=False
            for j,(ax,ay,aw,ah,area) in enumerate(stats[1:],1):
                if j==idx or area<.05*h*h or ah<.35*h:continue
                overlaps=min(y+h,ay+ah)-max(y,ay)
                gap=max(x-ax-aw,ax-x-w)
                if overlaps>.33*h and -.15*h<gap<.72*h:
                    adjacent=True
            if adjacent:continue
            char,score,margin=letter(glyph)
            patch=cv2.copyMakeBorder(255-255*glyph.astype("uint8"),6,6,6,6,cv2.BORDER_CONSTANT,value=255)
            words=ocr.recognize(patch,detail=1)
            confidence=max((float(c) for _,word,c in words if word.strip()=="V"),default=0)
            box=[x0+x/zoom,y0+y/zoom,x0+(x+w)/zoom,y0+(y+h)/zoom]
            observations.append((np.array(box),score if char=="V" and margin>.01 else 0,confidence))
    for box,shape_score,_ in observations:
        for other,_,confidence in observations:
            if shape_score>.61 and confidence>.85 and np.max(abs(box-other))<.15*(box[3]-box[1]):
                return dict(text="V",ocr=round(confidence,3),shape_score=round(shape_score,3),box=box.tolist())
    return None


def count_between(gray,hub,line,words):
    """Count individual radial strokes between two OCR legends on the same arc."""
    xy=np.array([w["xy"] for w in words])-hub
    angles=np.arctan2(xy[:,0],xy[:,1]); radii=np.linalg.norm(xy,axis=1)
    if angles[1]<=angles[0] or np.ptp(radii)>.29*radii.mean():return None
    steps=int((angles[1]-angles[0]+.14)*radii.mean()*5)+1
    if steps<55:return None
    phi=np.linspace(angles[0]-.07,angles[1]+.07,steps)
    label_r=np.interp(phi,angles,radii)
    fractions=np.linspace(.74,.96,35)
    r=label_r[None,:]*fractions[:,None]
    x=hub[0]+np.sin(phi)[None,:]*r;y=hub[1]+np.cos(phi)[None,:]*r
    if x.min()<0 or x.max()>=gray.shape[1]-1 or y.min()<0 or y.max()>=len(gray)-1:return None
    polar=cv2.remap(gray,x.astype("float32"),y.astype("float32"),cv2.INTER_LINEAR)
    contrasts=cv2.GaussianBlur(polar,(0,1),sigmaX=6)-polar
    # Both short and long strokes cross the middle of the printed track.
    results=[]
    for bottom,top in ((.80,.87),(.82,.88),(.83,.90),(.84,.91)):
        band=(fractions>=bottom)&(fractions<=top)
        response=contrasts[band].mean(0)
        peaks,_=find_peaks(response,distance=6,prominence=max(3.5,.14*float(np.ptp(response))))
        if len(peaks)<5:continue
        dist=np.median(np.diff(phi[peaks]))
        ends=[]
        for a in angles:
            close=peaks[np.abs(phi[peaks]-a)<min(.055,1.1*dist)]
            if not len(close):break
            # Numbered ticks extend outward toward the legend.
            extended=contrasts[(fractions>=.90)&(fractions<=.95)][:,close].mean(0)
            ends.append(close[int(np.argmax(extended))])
        if len(ends)!=2:continue
        ticks=peaks[(peaks>=ends[0])&(peaks<=ends[1])]
        if len(ticks)<5:continue
        spacing=np.diff(phi[ticks]);pitch=float(np.median(spacing))
        if np.min(spacing)<.62*pitch or np.max(spacing)>1.5*pitch:continue
        rr=label_r*float(np.mean(fractions[band]))
        yy=hub[1]+rr*np.cos(phi)
        lateral=hub[0]+rr*np.sin(phi)-(line[1]+line[0]*yy)
        crossings=np.flatnonzero((lateral[:-1]<=0)&(lateral[1:]>0))
        if len(crossings)!=1:continue
        i=crossings[0];angle=float(np.interp(0,lateral[i:i+2],phi[i:i+2]))
        if not phi[ticks[0]]<angle<phi[ticks[-1]]:continue
        position=float(np.interp(angle,phi[ticks],np.arange(len(ticks))))
        values=[float(w['value']) for w in words]
        increment=(values[1]-values[0])/(len(ticks)-1)
        value=values[0]+position*increment
        local=ticks[int(position):int(position)+2]
        tick_xy=np.column_stack((rr[local]*np.sin(phi[local]),rr[local]*np.cos(phi[local])))+hub
        radius=float(np.interp(angle,phi,rr))
        crossing=hub+radius*np.array([np.sin(angle),np.cos(angle)])
        results.append(dict(value=value,intervals=len(ticks)-1,position=position,increment=increment,
                            crossing=crossing,tick_xy=tick_xy))
    if len(results)<2:return None
    compatible=[r for r in results if sum(q['intervals']==r['intervals'] and abs(q['position']-r['position'])<.45 for q in results)>=2]
    if not compatible or len({r['intervals'] for r in compatible})!=1:return None
    return sorted(compatible,key=lambda r:r['value'])[len(compatible)//2]


def review(image,prior,ocr):
    if not eligible(prior) or not callable(getattr(ocr,"recognize",None)) or not callable(getattr(ocr,"readtext",None)):
        return prior
    h,w=image.shape[:2]
    limits=(prior.get("target_face") or {}).get("bbox") or prior.get("bbox")
    if limits is None:return prior
    box=np.asarray(limits,float)
    if box.shape!=(4,) or not np.isfinite(box).all():return prior
    x0,y0,x1,y1=np.rint(np.clip(box,0,1)*[w,h,w,h]).astype(int)
    if min(x1-x0,y1-y0)<55:return prior
    face=image[y0:y1,x0:x1]
    scale=min(1.,720/max(face.shape[:2]))
    if scale<1:face=cv2.resize(face,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    hub,tip=(np.array([prior["pivot_xy_normalized"],prior["tip_xy_normalized"]])*[w,h]-[x0,y0])*scale
    length=tip[1]-hub[1]
    if length<35 or length>face.shape[0]*.74:return prior
    gray=cv2.cvtColor(face,cv2.COLOR_BGR2GRAY).astype("float32")
    line=shaft(gray,hub,tip)
    if line is None:return prior
    glyph=voltage_glyph(gray,hub,tip,line,ocr)
    if glyph is None:return prior
    xmin=max(0,int(hub[0]-1.35*length));xmax=min(face.shape[1],int(hub[0]+1.35*length))
    ymin=max(0,int(hub[1]+.32*length));ymax=min(face.shape[0],int(hub[1]+1.62*length))
    if min(ymax-ymin,xmax-xmin)<18:return prior
    arc=face[ymin:ymax,xmin:xmax]
    words=[]
    before=prior["anchor_values"]
    for width in (480,760):
        zoom=min(4.,width/max(arc.shape[:2]))
        view=cv2.resize(arc,None,fx=zoom,fy=zoom,interpolation=cv2.INTER_CUBIC)
        for item in tokens(view,ocr):
            if item["value"] is None or item["confidence"]<.68:continue
            xy=np.asarray(item["xy"])/zoom+[xmin,ymin];dx,dy=xy-hub
            radius=np.hypot(dx,dy)/length
            if dy>.62*length and 1.03<radius<1.85 and not any(
                    old["value"]==item["value"] and np.linalg.norm(xy-old["xy"])<.10*length for old in words):
                words.append(dict(value=item["value"],xy=xy.tolist(),angle=float(np.arctan2(dx,dy))))
        if set(before).issubset({word['value'] for word in words}):break
    words.sort(key=lambda row:row["angle"])
    pairs=[]
    for a,b in zip(words,words[1:]):
        if a["value"] in before and b["value"] in before and a["value"]!=b["value"]:
            result=count_between(gray,hub,line,[a,b])
            if result:pairs.append((a,b,result))
    if len(pairs)!=1:return prior
    a,b,result=pairs[0]
    glyph=dict(glyph,bbox_normalized=((np.array(glyph['box'])/scale+[x0,y0,x0,y0])/[w,h,w,h]).tolist())
    del glyph["box"]
    position=result["position"];index=int(np.floor(position));increment=result["increment"]
    norm=lambda xy:((xy/scale+[x0,y0])/[w,h]).tolist()
    evidence=dict(printed_values=[a["value"],b["value"]],counted_intervals=result["intervals"],
                  adjacent_values=[a["value"]+index*increment,a["value"]+(index+1)*increment],
                  fraction=position-index,unit_legend=glyph,
                  adjacent_xy_normalized=norm(result["tick_xy"]),shaft_crossing_xy_normalized=norm(result["crossing"]))
    out=dict(prior,value=result["value"],printed_value=result["value"],unit="V",observed_unit="V",quantity="voltage",
             instrument_type="voltmeter",instrument_type_source="visible_scale",read_path="lower_arc_local_graduations",
             observed_scale_interval=sorted(evidence["adjacent_values"]),lower_arc_graduations=evidence)
    # The earlier angular fraction refers to the coarse OCR bracket.
    out["tip_xy_normalized"]=evidence["shaft_crossing_xy_normalized"]
    for key in ("angular_fraction","measurements","text","local_scale_review","local_scale_interpolation"):
        out.pop(key,None)
    return out
