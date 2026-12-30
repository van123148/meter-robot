"""Read a vertical centimetre tape alongside a single liquid column."""
from functools import cached_property
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np


def fit_scale(words, height):
    """Find a column of at least three numerals with constant spacing per unit."""
    labels = []
    for word in words:
        if (word['confidence'] < .24 or not word['text'].isdigit() or
                len(word['text']) > 3 or int(word['text']) > 150):
            continue
        box = np.array(word['box'])
        center = box.mean(axis=0)
        labels.append((float(center[0]), float(center[1]), int(word['text']), box))
    best = None
    for a, b in combinations(labels, 2):
        delta = b[2] - a[2]
        if not delta:
            continue
        step = (b[1] - a[1]) / delta
        if not .10 * height < step < .44 * height:
            continue
        intercept = a[1] - a[2] * step
        match = [r for r in labels if abs(r[1] - (intercept + step*r[2])) < .12*abs(step)
                 and abs(r[0]-a[0]) < .32*abs(step)]
        distinct = len({r[2] for r in match})
        if distinct < 2 or max(r[2] for r in match)-min(r[2] for r in match) > 9:
            continue
        if distinct == 2 and (abs(delta) != 1 or min(r[3][0][1] for r in match) < 1):
            continue
        err = np.mean([abs(r[1]-intercept-r[2]*step) for r in match])
        score = (len(match), -err)
        if best is None or score > best[0]:
            best = (score, match)
    if best is None:
        return None
    rows = sorted(best[1], key=lambda r: r[1])
    step, intercept = np.polyfit([r[2] for r in rows], [r[1] for r in rows], 1)
    return rows, float(step), float(intercept)


def printed_ticks(image, rows, step):
    """Locate the full-width graduation underneath each numeral, in reading order."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pitch = abs(step)
    # The text centres follow the tape's long axis. Project the horizontal
    # stroke positions onto this axis before comparing them to the liquid.
    tilt = float(np.polyfit([r[1] for r in rows], [r[0] for r in rows], 1)[0])
    if abs(tilt) > .21:
        return None
    ticks = []
    for x,y,value,_ in rows:
        xx = np.arange(max(0,round(x-.34*pitch)),min(gray.shape[1],round(x+.34*pitch)))
        if xx.size < .45*pitch:
            continue
        base = np.rint(-tilt*(xx-x)).astype(int)
        best = None
        for yy in range(round(y+.20*pitch),round(y+.52*pitch)):
            index = base+yy
            jump = max(2,round(.037*pitch))
            if index.min()-jump < 0 or index.max()+jump >= gray.shape[0]:
                continue
            diff = gray[index,xx] - .5*(gray[index-jump,xx]+gray[index+jump,xx])
            contrast = abs(float(np.median(diff)))
            if np.mean(np.sign(np.median(diff))*diff > max(4.,contrast*.30)) < .68:
                continue
            if best is None or contrast > best[0]:
                best = (contrast, yy)
        if best and best[0] >= 6:
            ticks.append((value, best[1], x))
    if len(ticks) < 2:
        return None
    pitch_ticks, origin = np.polyfit([t[0] for t in ticks],[t[1] for t in ticks],1)
    if abs(pitch_ticks-step)>.09*pitch or any(abs(origin+pitch_ticks*v-y)>.08*pitch for v,y,x in ticks):
        return None
    return ticks, float(pitch_ticks), float(origin), tilt


def liquid_surface(image, center, pixels_per_cm):
    """Search left of the tape for a localized horizontal colour or intensity step."""
    h,w = image.shape[:2]
    step = abs(pixels_per_cm)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edge = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    activity = cv2.blur(np.mean(edge, axis=0)[None,:], (7,1))[0]
    left = max(0, round(center-1.8*step))
    right = max(left, min(w, round(center-.31*step)))
    if right-left < .24*step:
        return None
    # The ruler begins where closely spaced printed ticks create a sustained
    # horizontal gradient. The transparent tube is immediately to its left.
    band = activity[left:right]
    peak = np.percentile(band, 88)
    if peak < 10:
        return None
    ticks = np.where(band > .54*peak)[0]
    if not len(ticks):
        return None
    tape_left = left + int(ticks[0])
    x0 = max(0,round(tape_left-.69*step))
    x1 = min(w,round(tape_left-.09*step))
    if x1-x0 < .48*step or x0 == 0:
        return None
    strip = image[:, x0:x1].astype(np.float32)
    gap = max(2,round(.035*step))
    strip = cv2.blur(strip, (3,gap))
    distance = np.linalg.norm(strip[2*gap:] - strip[:-2*gap], axis=2)
    strength = np.median(distance, axis=1)
    margin = max(3,round(.08*h))
    strength[:margin] = 0
    strength[-margin:] = 0
    index = int(np.argmax(strength))
    score = float(strength[index])
    if score < max(3., 2.4*float(np.median(strength))):
        return None
    # A tube edge should extend vertically next to the liquid. This helps
    # distinguish the actual tube from its shadow on the other side of a tape.
    vertical = np.abs(cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3))
    wall_start = max(0,round(tape_left-1.25*step))
    wall_end = min(w,round(tape_left-.35*step))
    if wall_end <= wall_start:
        return None
    wall = np.mean(vertical[:,wall_start:wall_end],axis=0).max()
    return (x0,x1,index+gap,round(score,2),score*min(1.,float(wall)/65))


def glyph_boxes(image, words):
    """Separate tall printed digits from the side ticks that confuse generic OCR."""
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    h,w = gray.shape
    centers = [np.array(word['box']).mean(axis=0) for word in words if word['text']]
    if len(centers) < 2:
        return []
    xmedian = np.median([p[0] for p in centers])
    centers = sorted([p for p in centers if abs(p[0]-xmedian)<.12*w],key=lambda p:p[1])
    gaps = [b[1]-a[1] for a,b in zip(centers,centers[1:]) if .08*h < b[1]-a[1] < .5*h]
    if not gaps:
        return []
    pitch = float(np.median(gaps))
    patches = []
    for x,y in centers:
        x0,x1 = max(0,round(x-.64*pitch)),min(w,round(x+.64*pitch))
        y0,y1 = max(0,round(y-.40*pitch)),min(h,round(y+.40*pitch))
        if x1-x0 < 10 or y1-y0 < .53*pitch:
            continue
        crop = gray[y0:y1,x0:x1]
        _,binary = cv2.threshold(crop,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        candidates = []
        for polarity in (binary,255-binary):
            _,_,stats,_ = cv2.connectedComponentsWithStats(polarity,8)
            chars = [(a,b,c,d) for a,b,c,d,area in stats[1:]
                     if .34*pitch<d<.84*pitch and .042*pitch<c<.5*pitch
                     and area>.015*pitch**2 and a>0 and a+c<crop.shape[1]]
            if 1 <= len(chars) <= 3:
                chars.sort()
                if max(b+d for a,b,c,d in chars)-min(b+d for a,b,c,d in chars) < .14*pitch:
                    candidates.append(chars)
        if len(candidates) != 1:
            continue
        chars = candidates[0]
        left, top = min(a for a,b,c,d in chars),min(b for a,b,c,d in chars)
        right, bottom = max(a+c for a,b,c,d in chars), max(b+d for a,b,c,d in chars)
        if abs((left+right)/2+x0-xmedian)>.27*pitch:
            continue
        pad = max(2,round(.045*pitch))
        bounds = list(map(int,(x0+left,x0+right,y0+top,y0+bottom)))
        patch = gray[max(0,bounds[2]-pad):min(h,bounds[3]+pad),max(0,bounds[0]-pad):min(w,bounds[1]+pad)]
        patches.append((bounds,patch))
    return patches


def has_metric_ticks(image, ticks, pitch):
    """Check for ten subdivisions per numeral interval on the printed tape."""
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32)
    x = float(np.median([t[2] for t in ticks]))
    minor = pitch / 10
    # Subdivisions run in strips on either side of the numerals. Seek the
    # same repetition throughout the height rather than a single strong edge.
    for xx in np.arange(x-.98*pitch, x-.37*pitch, max(2, minor*.6)):
        col = round(xx)
        if col < 2 or col+2 >= gray.shape[1]:
            continue
        series = np.mean(gray[:,col-2:col+3],axis=1)
        filtered = series - cv2.blur(series[:,None],(1,max(3,round(minor*1.2))))[:,0]
        if np.std(filtered) < 3:
            continue
        lag = round(minor)
        err = np.mean((filtered[:-lag]-filtered[lag:])**2)
        half = max(1,round(minor/2))
        opposite = np.mean((filtered[:-half]-filtered[half:])**2)
        if opposite > 0 and err < .63*opposite:
            return True
    return False


class LiquidColumnReader:
    def __init__(self, root=None, gpu=False):
        self.root = Path(root or Path(__file__).resolve().parents[1])
        self.gpu = bool(gpu)

    @cached_property
    def ocr(self):
        import easyocr
        import torch
        from .frame_ocr import FrameOCR
        use_gpu = bool(self.gpu and torch.cuda.is_available())
        directory = str(self.root/'models/ocr')
        base = easyocr.Reader(['en'], gpu=use_gpu, model_storage_directory=directory,
                              user_network_directory=directory, download_enabled=False, verbose=False)
        return FrameOCR(base) if use_gpu else base

    def warmup(self):
        _ = self.ocr

    @staticmethod
    def resize(image):
        h,w = image.shape[:2]
        scale = 320 / max(w,h)
        return cv2.resize(image, (max(1,round(w*scale)), max(1,round(h*scale))), interpolation=cv2.INTER_AREA)

    def words(self, image):
        found = self.ocr.readtext(image, allowlist='0123456789', canvas_size=320, width_ths=.1, link_threshold=.35)
        words = [dict(box=np.asarray(box).tolist(), text=text, confidence=float(confidence))
                 for box,text,confidence in found]
        return self.refine_words(image,words)

    def refine_words(self,image,words):
        refined = []
        for (x0,x1,y0,y1),patch in glyph_boxes(image,words):
            found = self.ocr.recognize(patch,allowlist='0123456789')
            if found and found[0][1].isdigit():
                _,text,conf = found[0]
                refined.append(dict(box=[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],text=text,confidence=float(conf)))
        return [*words,dict(refined=refined)]

    def measure(self, image, words):
        result = dict(status='unreadable', kind='linear', value=None, unit=None, alarm=None,
                      acceptance_passed=False, quantity='single_leg_level', read_path='metric_tape_and_meniscus')
        h,w = image.shape[:2]
        refined = words[-1].get('refined',[]) if words else []
        full = [word for word in words if 'box' in word]
        raw_fit = fit_scale(full,h)
        clean_fit = fit_scale(refined,h)
        fit = clean_fit or raw_fit
        if fit is None:
            return dict(result, reason='insufficient_consistent_tape_labels')
        if raw_fit is not None and clean_fit is not None:
            raw,scaled = (h*.5-raw_fit[2])/raw_fit[1], (h*.5-clean_fit[2])/clean_fit[1]
            if abs(raw-scaled)>1.4:
                return dict(result,reason='independent_numeral_crops_disagree')
        if fit is raw_fit:
            positions = [(np.mean(np.array(word['box']),axis=0)[1],int(word['text'])) for word in full
                         if word['text'].isdigit() and 0<int(word['text'])<=150 and word['confidence']>.35]
            for y,number in positions:
                if .09*h<y<.91*h and abs((y-raw_fit[2])/raw_fit[1]-number)>5:
                    return dict(result,reason='conflicting_tape_numbers')
        rows,step,_ = fit
        center = float(np.median([r[0] for r in rows]))
        result['scale_labels'] = [dict(value=r[2],center=[round(r[0]/w,3),round(r[1]/h,3)]) for r in rows]
        graduations = printed_ticks(image,rows,step)
        if graduations is None:
            return dict(result,reason='ruler_graduations_not_verified')
        ticks,tick_pitch,tick_origin,tilt = graduations
        if not has_metric_ticks(image,ticks,tick_pitch):
            return dict(result, reason='ten_minor_divisions_not_verified')
        surfaces = []
        left_side = liquid_surface(image,center,step)
        if left_side:
            surfaces.append(left_side)
        right_side = liquid_surface(image[:,::-1],w-1-center,step)
        if right_side:
            left,right,y,contrast,score = right_side
            surfaces.append((w-right,w-left,y,contrast,score))
        surfaces.sort(key=lambda s:s[4], reverse=True)
        if (len(surfaces)==2 and surfaces[1][4]>.80*surfaces[0][4]
                and abs(surfaces[1][2]-surfaces[0][2])>.22*abs(step)):
            return dict(result,reason='ambiguous_liquid_side')
        surface = surfaces[0] if surfaces else None
        if surface is None:
            return dict(result, reason='no_distinct_liquid_boundary')
        left,right,y,strength,_ = surface
        # Compare the meniscus to graduations at the tube's lateral position.
        y_on_scale = y + tilt*((left+right)/2-center)
        lower_line_coordinate = (y_on_scale-tick_origin)/tick_pitch
        # UTM labels reference the numbered band. Lab calibration against
        # the training split gives a median offset of 0.46 cm.
        value = lower_line_coordinate + .46
        result['graduations'] = [dict(band=t[0],lower_line_y=round(t[1]/h,4),x=round(t[2]/w,4)) for t in ticks]
        if not min(r[2] for r in rows)-1 <= value <= max(r[2] for r in rows)+1 or not 0 <= value <= 150:
            return dict(result, reason='boundary_outside_verified_scale')
        result.update(status='candidate', value=round(value,1), unit='cm', unit_source='utm_metric_tape_profile',
                      lower_line_coordinate_cm=round(lower_line_coordinate,2), calibration_offset_cm=.46,
                      meniscus=[round(left/w,3),round(right/w,3),round(y/h,3)], edge_contrast=strength,
                      observed_scale_interval=[min(t[0] for t in ticks),max(t[0] for t in ticks)],
                      bbox=[max(0,min(left,center-.55*abs(step))/w),max(0,rows[0][1]/h-.1),min(1,max(right,center+.55*abs(step))/w),
                            min(1,rows[-1][1]/h+.1)])
        return result

    def recheck_bands(self, image, words):
        """Reread complete numeral bands and verify their pitch before discarding an OCR outlier."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        confirmed = []
        for word in words:
            if 'box' not in word:
                continue
            box = np.asarray(word['box'])
            x, y = np.maximum(0, np.floor(box.min(0)).astype(int))
            r, b = np.minimum([w, h], np.ceil(box.max(0)).astype(int))
            if y < 2 or b >= h-1 or not 12 < b-y < .26*h or not .48 < (r-x)/(b-y) < 2:
                continue
            # Compressed tape print can turn a diagonal 7 into a vertical 1.
            # Two horizontally expanded crops retain the crossbar at different margins.
            seen = []
            for fraction in (.035, .075):
                pad = max(1, round(fraction*(b-y)))
                tile = cv2.normalize(gray[y+pad:b-pad, x+pad:r-pad], None, 0, 255, cv2.NORM_MINMAX)
                wide = cv2.resize(tile, None, fx=1.65, fy=1, interpolation=cv2.INTER_CUBIC)
                result = self.ocr.recognize(wide, allowlist='0123456789')
                if len(result) == 1:
                    _, text, confidence = result[0]
                    if text.isdigit() and len(text)<=3 and int(text)<=150 and confidence>.54:
                        seen.append((text, float(confidence)))
            if len(seen)==2 and seen[0][0]==seen[1][0] and max(v for _,v in seen)>.75:
                confirmed.append(dict(word, text=seen[0][0], confidence=min(v for _,v in seen)))
        fit = fit_scale(confirmed, h)
        if fit is None:
            return None
        matching, step, origin = fit
        values = sorted({r[2] for r in matching})
        if (len(values)<3 or not any(c-a==2 for a,c in zip(values,values[2:]))
                or len(values)*2<=len(confirmed)):
            return None
        inliers = [q for q in confirmed if abs(np.mean(q['box'],axis=0)[1]-origin-step*int(q['text']))<.12*step]
        return self.measure(image, inliers)

    def read_frame(self, image, kind=None):
        image = self.resize(image)
        words = self.words(image)
        result = self.measure(image, words)
        if result.get('reason') in ('conflicting_tape_numbers','independent_numeral_crops_disagree',
                                    'insufficient_consistent_tape_labels'):
            checked = self.recheck_bands(image, words)
            if checked is not None and checked.get('value') is not None:
                return dict(checked, scale_evidence='reread_consecutive_tape_bands')
        return result

    def read(self, path, kind=None):
        image = cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Cannot decode image')
        return self.read_frame(image)
