"""Read an upper electrical fan from its numbered row and visible shaft crossing."""
import re

import cv2
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import theilslopes

from .irregular_graduations import numeral_boxes
from .measurement_units import inspection_result
from .optical_dial import face_view


def eligible(prior):
    return bool(prior.get("kind") == "pointer" and prior.get("value") is not None
                and prior.get("read_path") == "electrical_scale_sequence"
                and prior.get("geometry_method") == "graduation_fan"
                and prior.get("unit") in (None, "V") and prior.get("observed_unit") in (None, "V")
                and prior.get("quantity") in (None, "voltage") and prior.get("multiplier", 1) == 1
                and prior.get("instrument_type") in (None, "voltmeter", "pointer_unspecified")
                and prior.get("observed_instrument") in (None, "voltmeter", "pointer_unspecified")
                and prior.get("status") in (None, "candidate") and prior.get("selected_channel") is None
                and prior.get("active_terminal") is None and not prior.get("channels")
                and not prior.get("scale_selection_uncertain")
                and len(prior.get("scale_values") or []) >= 3
                and prior.get("pivot_xy_normalized") is not None and prior.get("tip_xy_normalized") is not None)


def _scale_words(strip, ocr):
    boxes = [(l,t,r,b) for l,t,r,b in numeral_boxes(strip)
             if 10 < t < b < 135 and 8 < b-t < 52 and 10 < l < r < strip.shape[1]-10]
    # A dense background of text is poor evidence of a single scale.
    if not 4 <= len(boxes) <= 64:
        return []
    crops = [[l-4,r+4,t-4,b+4] for l,t,r,b in boxes]
    results = ocr.recognize(strip, horizontal_list=crops, free_list=[], detail=1, reformat=False,
                            allowlist="0123456789.-", batch_size=8)
    marks = []
    for polygon, word, conf in results:
        if conf >= .83 and re.fullmatch(r"-?(?:0|[1-9]\d{0,3})(?:\.\d{1,3})?", word):
            x,y = np.mean(polygon, axis=0)
            marks.append((float(x), float(y), float(word)))
    return sorted(marks)


def _numbered_runs(marks, crossing, prior_values):
    """Seek equally numbered *major labels*. Minor tick angles may vary."""
    runs = []
    for start in range(len(marks)):
        for stop in range(start+4, len(marks)+1):
            region = np.asarray(marks[start:stop])
            cols,rows,values = region.T
            gaps = np.diff(cols)
            if (not cols[0] < crossing < cols[-1] or min(gaps) < 25 or max(gaps) > 2*min(gaps)
                    or np.ptp(rows) > 50 or len(set(values).intersection(prior_values)) < 2):
                continue
            steps = np.diff(values)
            if steps[0] > 0 and np.allclose(steps, steps[0], rtol=.001, atol=1e-8):
                runs.append(region)
    return sorted(runs, key=len, reverse=True)


def _shaft_column(strip, row, col, pitch):
    """Follow the dark shaft inward from the ticks, then intersect its fitted centerline."""
    offsets,centers = [],[]
    half = max(9, round(.95*pitch))
    l,r = round(col)-half, round(col)+half+1
    if l < 0 or r > strip.shape[1]:
        return None
    for y in range(row+27, min(strip.shape[0],row+85), 3):
        sample = strip[y,l:r].astype(float)
        dark,light = np.percentile(sample, [10,80])
        if light-dark < 35:
            continue
        edges = np.diff(np.r_[False,sample<dark+.48*(light-dark),False].astype(int))
        bands = [(a,b) for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))
                 if a > 0 and b < len(sample) and 2 <= b-a < 1.15*pitch]
        if len(bands) == 1:
            a,b = bands[0]
            offsets.append(y-row)
            centers.append(l+(a+b-1)/2)
    if len(offsets)<9 or np.ptp(offsets)<28:
        return None
    slope,intercept,*_ = theilslopes(centers, offsets, method="joint")
    residual = np.abs(np.asarray(centers)-(slope*np.asarray(offsets)+intercept))
    if np.mean(residual < .15*pitch) < .8 or abs(slope) > .45 or abs(intercept-col) > pitch:
        return None
    return float(intercept)


def _row_measurement(strip, row, group, old_col):
    cols,ys,values = group.T
    if not np.all((row-ys>22)&(row-ys<112)):
        return None
    profile = strip[row-2:row+3].mean(0)
    local = profile[round(cols[0]):round(cols[-1])+1]
    contrast = np.ptp(np.percentile(local,[6,82]))
    if contrast<42:
        return None
    peaks = find_peaks(-profile, distance=5, prominence=max(20,.33*contrast))[0]
    if len(peaks)<8:
        return None
    indices = np.array([np.argmin(abs(peaks-c)) for c in cols])
    if max(abs(peaks[indices]-cols)) > .17*np.median(np.diff(cols)) or min(np.diff(indices))<=0:
        return None
    k = int(np.searchsorted(peaks[indices],old_col))-1
    if not 0<=k<len(indices)-1:
        return None
    # Establish the number of divisions in *other* labeled intervals. The shaft
    # can hide one crossbar or add a dark line between two crossbars.
    counts = []
    for j,(i0,i1) in enumerate(zip(indices,indices[1:])):
        if j == k:
            continue
        gaps = np.diff(peaks[i0:i1+1])
        if 2 <= len(gaps) <= 16 and np.min(gaps)>.50*np.median(gaps) and np.max(gaps)<1.60*np.median(gaps):
            counts.append(len(gaps))
    if len(counts)<2 or len(set(counts))!=1:
        return None
    divisions = counts[0]
    ticks = peaks[indices[k]:indices[k+1]+1]
    pitch = (ticks[-1]-ticks[0])/divisions
    needle = _shaft_column(strip,row,old_col,pitch)
    if needle is None or not ticks[0]<needle<ticks[-1]:
        return None
    left = ticks[ticks < needle-.58*pitch]
    right = ticks[ticks > needle+.58*pitch]
    if not len(left) or not len(right):
        return None
    # The enclosing crossbars must be visible away from the shaft. The difference
    # in their indices is determined independently by counting from each printed end.
    width = divisions-len(left)-len(right)+2
    if width not in (1,2) or abs((right[0]-left[-1])/pitch-width) > .45:
        return None
    gaps = np.r_[np.diff(left),np.diff(right)]
    if len(gaps) and (min(gaps)<.53*pitch or max(gaps)>1.5*pitch):
        return None
    step = (values[k+1]-values[k])/divisions
    low = values[k]+(len(left)-1)*step
    bounds = [float(low),float(low+width*step)]
    fraction = float((needle-left[-1])/(right[0]-left[-1]))
    return dict(value=low+fraction*width*step, bounds=bounds, fraction=fraction, step=float(step),
                columns=[int(left[-1]),int(right[0])], shaft_column=needle, row=row,
                numbering=values.tolist(), labeled_pair=values[k:k+2].tolist(), subdivisions=divisions)


def _common_reading(strip, marks, old_col, prior_values):
    for group in _numbered_runs(marks,old_col,prior_values):
        views = [sample for row in range(123,186,4)
                 if (sample:=_row_measurement(strip,row,group,old_col)) is not None]
        if len(views)<3 or np.ptp([v["row"] for v in views])<8:
            continue
        views.sort(key=lambda v:v["value"])
        chosen = views[len(views)//2]
        if (len({(v["subdivisions"],tuple(v["bounds"])) for v in views})!=1
                or views[-1]["value"]-views[0]["value"]>.27*chosen["step"]):
            continue
        return dict(chosen, agreeing_ribbons=len(views))
    return None


def _printed_volts(gray, ocr):
    """A clipped suffix can be a search hint. Require an observed whole legend."""
    h,w = gray.shape
    words = ocr.readtext(gray,detail=1,min_size=5,text_threshold=.32,low_text=.17,mag_ratio=1.3,width_ths=.12)
    for polygon,word,confidence in words:
        text = word.strip().upper()
        if text not in ("VOLTS","OLTS","LTS") or confidence < .30:
            continue
        p = np.asarray(polygon)
        x,y = np.floor(p.min(0)).astype(int)
        r,b = np.ceil(p.max(0)).astype(int)
        height = b-y
        if not .18*w < (x+r)/2 < .82*w or not .24*h < (y+b)/2 < .8*h or height<8:
            continue
        # Include space for prefixes such as MILLI or KILO. A component that
        # continues left of the five-letter legend invalidates a suffix-only read.
        glyph_width = (r-x)/len(text)
        left = max(0, x-round((5-len(text)+.65)*glyph_width))
        right = min(w, r+2)
        a,z = y+round(.09*height),b-round(.07*height)
        margin = gray[a:z,max(0,left-round(glyph_width)):left+1]
        patch = gray[a:z,left:right]
        if margin.size==0 or patch.size==0:
            continue
        ink,paper = np.percentile(patch,[9,82])
        if paper-ink<30 or np.mean(margin<ink+.45*(paper-ink))>.06:
            continue
        guesses = ocr.recognize(gray,horizontal_list=[[left,right,a,z]],free_list=[],detail=1,
                                reformat=False,batch_size=1)
        for _,guess,conf in guesses:
            if guess.strip().upper()=="VOLTS" and conf >= .60:
                return {"text":"VOLTS", "confidence":float(conf), "bbox_in_face":[left,a,right,z]}
    return None


def review(image, prior, ocr):
    if (not eligible(prior) or not callable(getattr(ocr,"recognize",None))
            or not callable(getattr(ocr,"readtext",None))):
        return prior
    view = face_view(image,prior)
    if view is None:
        return prior
    face,axis,box = view
    base,tip = axis
    direction = tip-base
    radius = np.linalg.norm(direction)
    if radius<55 or direction[1]>=0:
        return prior
    angles = np.linspace(-1.55,1.55,1150)
    distances = radius*np.linspace(1.52,.70,247)
    grid_x = (base[0]+distances[:,None]*np.sin(angles)).astype("f")
    grid_y = (base[1]-distances[:,None]*np.cos(angles)).astype("f")
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    strip = cv2.remap(gray,grid_x,grid_y,cv2.INTER_LINEAR,borderValue=235)
    old_col = (np.arctan2(direction[0],-direction[1])-angles[0])/(angles[1]-angles[0])
    evidence = _common_reading(strip,_scale_words(strip,ocr),old_col,prior["scale_values"])
    if evidence is None:
        return prior
    title = None
    if not prior.get("unit"):
        title = _printed_volts(gray,ocr)
        if title is None:
            return prior
        roi = np.reshape(title.pop("bbox_in_face"), (2,2))
        title["bbox"] = ((roi/np.array(face.shape[1::-1])*(box[2:]-box[:2])+box[:2])
                         /np.array(image.shape[1::-1])).ravel().tolist()
        evidence["printed_unit"] = title
    y = evidence["row"]
    cols = evidence["columns"]+[round(evidence["shaft_column"])]
    xy = np.column_stack((grid_x[y,cols],grid_y[y,cols]))
    points = ((xy/np.array(face.shape[1::-1])*(box[2:]-box[:2])+box[:2])/np.array(image.shape[1::-1])).tolist()
    value = float(evidence["value"])
    result = dict(prior,value=value,printed_value=value,unit="V",instrument_type="voltmeter",quantity="voltage",
                  read_path="voltmeter_local_ticks",reading_basis="with_unit",anchor_values=evidence["bounds"],
                  angular_fraction=evidence["fraction"],anchor_xy_normalized=points[:2],tip_xy_normalized=points[2],
                  scale_values=evidence["numbering"],observed_scale_interval=[min(evidence["numbering"]),max(evidence["numbering"])],
                  local_tick_evidence=dict(evidence,prior_value=prior["value"],anchor_xy_normalized=points[:2],
                                           shaft_crossing_xy_normalized=points[2]))
    for key in ("local_scale_review","measurements","text"):
        result.pop(key,None)
    if title is not None:
        result.update(unit_source="printed_face_ocr",unit_bbox=title["bbox"],observed_unit="V",
                      instrument_type_source="visible_scale")
    return inspection_result(result)
