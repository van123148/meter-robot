"""Confirm an old pressure-unit legend where the superscript is smaller than the OCR text."""
import re
from itertools import combinations

import cv2
import numpy as np

from .dial_labels import printed_unit
from .measurement_units import inspection_result
from .optical_dial import face_view


UNIT = "kg/cm²"
TITLES = {"MANOMETRO", "MANOMETER", "MANOMETRE"}


def eligible(prior):
    return bool(prior.get("kind") == "pointer" and prior.get("value") is not None
                and prior.get("status") in (None, "candidate") and prior.get("read_path") == "numbered_tick_grid"
                and prior.get("unit") is None and prior.get("observed_unit") in (None, UNIT)
                and prior.get("quantity") in (None, "pressure")
                and prior.get("instrument_type") in (None, "pointer_unspecified", "pressure_gauge")
                and prior.get("observed_instrument") in (None, "pointer_unspecified", "pressure_gauge")
                and prior.get("multiplier",1)==1 and not prior.get("scale_selection_uncertain")
                and not prior.get("channels") and prior.get("active_terminal") is None
                and prior.get("selected_channel") is None and prior.get("exact_labels",0)>=3
                and prior.get("pivot_xy_normalized") is not None and prior.get("tip_xy_normalized") is not None)


def _unit_rows(words):
    """Allow split OCR boxes on the same baseline, keeping the printed per separator."""
    rows = []
    for i,(text,cf,box) in enumerate(words):
        if cf < .30 or not text.lower().startswith("kg"):
            continue
        combinations = [(text,box)]
        for j,(other,score,b) in enumerate(words):
            height = min(box[3]-box[1], b[3]-b[1])
            if (i!=j and score>=.30 and -.4*height <= b[0]-box[2] < .65*height
                    and abs((box[1]+box[3]-b[1]-b[3])/2)<.45*height):
                combinations.append((text+" "+other, np.r_[np.minimum(box[:2],b[:2]),np.maximum(box[2:],b[2:])]))
        for raw,bounds in combinations:
            clean = re.sub(r"[\s,.=:;·]", "", raw.lower())
            if re.fullmatch(r"kgf?(?:p|per|/)cm[2²?]?", clean):
                rows.append((raw,bounds))
    return rows


def _raised_ink(gray, box):
    """Require adjacent baseline 'c'/'m'-sized components and an upper-right print mark."""
    l,t,r,b = np.rint(box).astype(int)
    h,w = gray.shape
    l,r = np.clip([l,r],0,w)
    t,b = np.clip([t,b],0,h)
    if b-t<12 or r-l<24:
        return None
    patch = gray[t:b,l:r]
    scale = max(5,round(.26*(b-t))|1)
    bg = cv2.morphologyEx(patch,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(scale,scale)))
    ink = cv2.subtract(bg,patch)
    # Collect connected letter shapes at two levels so surface grain in the
    # faint superscript position cannot supply the only evidence for the exponent.
    marks = []
    level = float(np.percentile(ink,96))
    if level<15:
        return None
    for limit in (.50*level,.72*level):
        stats = cv2.connectedComponentsWithStats((ink>limit).astype("B"))[2][1:]
        letters = [(x,y,c,d) for x,y,c,d,area in stats if area>=6 and .15*(b-t)<d<.60*(b-t)]
        raised = []
        for x,y,c,d in letters:
            if not (.57*patch.shape[1] < x and 1.08*d<c<2.3*d):
                continue
            if not any(.55*d<dh<1.4*d and .4*dh<cw<1.15*dh and -.08*d<x-(cx+cw)<.52*d
                       and abs(cy+dh-y-d)<.36*d for cx,cy,cw,dh in letters):
                continue
            for sx,sy,sw,sh,area in stats:
                if (-.24*d <= sx-x-c <= .62*d and .23*d <= sh <= .83*d and .13*d <= sw <= .85*d
                        and .16*d <= y-sy <= .9*d and sy+sh < y+.55*d and area > .22*sw*sh):
                    raised.append(np.array([l+sx,t+sy,l+sx+sw,t+sy+sh]))
        if len(raised)!=1:
            return None
        marks.append(raised[0])
    return marks[-1] if np.max(abs(marks[0]-marks[1])) <= .16*(b-t) else None


def review(image, prior, ocr):
    if not eligible(prior) or not callable(getattr(ocr,"readtext",None)):
        return prior
    view = face_view(image,prior)
    if view is None:
        return prior
    face,axis,crop = view
    gray = cv2.cvtColor(face,cv2.COLOR_BGR2GRAY)
    readings = []
    for variant in (gray,cv2.createCLAHE(2,(8,8)).apply(gray)):
        raw = ocr.readtext(variant,detail=1,min_size=5,text_threshold=.32,low_text=.17,mag_ratio=1.3,width_ths=.14)
        words = []
        for polygon,word,confidence in raw:
            pts = np.asarray(polygon)
            if confidence >= .62 and printed_unit(word) not in (None,UNIT):
                return prior
            words.append((word.strip(),confidence,np.r_[pts.min(0),pts.max(0)]))
        # Two numeric banks at the same angular location can imply another range.
        radius = np.linalg.norm(axis[1]-axis[0])
        numbered = []
        for word,conf,bb in words:
            if conf >= .45 and re.fullmatch(r"-?\d+(?:[.,]\d+)?",word):
                d = (bb[:2]+bb[2:])/2-axis[0]
                if .38*radius<np.linalg.norm(d)<1.28*radius:
                    numbered.append((np.arctan2(d[1],d[0]),np.linalg.norm(d)))
        if any(abs(np.angle(np.exp(1j*(a-c))))<.12 and abs(b-d)>.16*radius
               for (a,b),(c,d) in combinations(numbered,2)):
            return prior
        titles = [w for w in words if w[0].upper() in TITLES and w[1]>=.43]
        if len(titles)!=1:
            return prior
        rows = [(s,b) for s,b in _unit_rows(words)
                if titles[0][2][3]<b[1] and .17*face.shape[1]<(b[0]+b[2])/2<.83*face.shape[1]]
        if len(rows)!=1:
            return prior
        text,box = rows[0]
        mark = _raised_ink(gray,box)
        if mark is None:
            return prior
        readings.append((text,box,mark,titles[0][0]))
    text,box,mark,title = readings[-1]
    if np.max(abs(mark-readings[0][2])) > .12*(box[3]-box[1]):
        return prior

    def frame_box(bounds):
        xy = np.reshape(bounds,(2,2))/np.array(face.shape[1::-1])*(crop[2:]-crop[:2])+crop[:2]
        return (xy/np.array(image.shape[1::-1])).ravel().tolist()

    evidence = dict(title=title,unit_text_views=[v[0] for v in readings],raised_mark_bbox=frame_box(mark),
                    exponent_basis="inferred_area_from_pressure_title_kg_per_cm_and_visible_superscript")
    return inspection_result(dict(prior,unit=UNIT,observed_unit=UNIT,quantity="pressure",instrument_type="pressure_gauge",
                                  unit_source="legacy_printed_pressure_legend",unit_bbox=frame_box(box),
                                  reading_basis="with_unit",instrument_type_source="visible_scale",
                                  legacy_pressure_evidence=evidence))
