"""Read isolated V/A annunciators and resolve punctuation on the same LCD."""
import cv2
import numpy as np

from .rectified_lcd import visible_points


def normalized_shape(mask):
    shape = cv2.resize(mask.astype(np.float32), (20, 24), interpolation=cv2.INTER_AREA)
    return shape > .38


def glyph_prototypes():
    result = []
    for char in 'VvUAHYXr70':
        for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
            for thickness in (2, 4, 6):
                canvas = np.zeros((64, 64), np.uint8)
                cv2.putText(canvas, char, (6, 50), font, 1.6, 255, thickness, cv2.LINE_8)
                x, y, w, h = cv2.boundingRect(canvas)
                result.append((char.upper(), normalized_shape(canvas[y:y+h, x:x+w] > 0)))
    # A common annunciator font draws V with two parallel strokes on one side.
    for offset in (4, 6, 8):
        for thickness in (2, 3, 4):
            canvas = np.zeros((48, 40), np.uint8)
            for x in (3, 3+offset):
                cv2.line(canvas, (x, 3), (x+11, 42), 1, thickness)
            cv2.line(canvas, (14+offset, 42), (34, 3), 1, thickness)
            x, y, w, h = cv2.boundingRect(canvas)
            result.append(('V', normalized_shape(canvas[y:y+h, x:x+w] > 0)))
    return result


PROTOTYPES = glyph_prototypes()


def classify_unit(mask):
    shape = normalized_shape(mask)
    top = np.flatnonzero(shape[4])
    bottom = np.flatnonzero(shape[19])
    scores = sorted(((np.count_nonzero(shape & p)/np.count_nonzero(shape | p), char)
                     for char, p in PROTOTYPES), reverse=True)
    best, char = scores[0]
    if best - max(score for score, other in scores if other != char) < .08:
        return None
    if not len(top) or not len(bottom):
        return None
    if (char == 'V' and best >= .52 and (top[-1]-top[0]) >= 1.35*(bottom[-1]-bottom[0]) and
            np.mean(shape[3:7]) < .85 and np.any(shape[17:22, 8:12])):
        return char
    if (char == 'A' and best >= .68 and len(bottom) >= 3 and
            (bottom[-1]-bottom[0]) > 1.4*(top[-1]-top[0]) and
            np.any(shape[11:17, 8:12]) and not np.any(shape[19:23, 8:12])):
        return char
    return None


def single_row(model, crop, confidence=.66):
    pred = model.predict(crop, imgsz=480, conf=confidence, agnostic_nms=True, verbose=False)[0]
    digits = pred.boxes.cls.cpu().numpy() < 10
    cells = pred.boxes.xyxy.cpu().numpy()[digits]
    if not 3 <= len(cells) <= 8:
        return None
    order = cells[:, 0].argsort()
    cells = cells[order]
    heights = cells[:, 3]-cells[:, 1]
    height = np.median(heights)
    pitch = np.diff(cells[:, [0, 2]].mean(axis=1))
    if (height < 16 or np.ptp(heights) > .30*height or np.ptp(cells[:, 3]) > .23*height or
            min(pitch) < .53*max(pitch)):
        return None
    word = ''.join(str(int(c)) for c in pred.boxes.cls.cpu().numpy()[digits][order])
    return word, cells


def inspect_glass(crop, cells, *, rectified=False):
    """Find a printed unit and optional leading decimal at their physical positions."""
    height = np.median(cells[:, 3]-cells[:, 1])
    left, top, _, base = cells[0]
    right = cells[-1, 2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Locally normalize uneven illumination; reject inscriptions bordering another unit prefix.
    blurred = cv2.GaussianBlur(gray, (0, 0), max(2., height*.11))
    ink = (blurred.astype(np.int16)-gray > max(8., .13*(np.percentile(gray, 85)-np.percentile(gray, 10)))).astype(np.uint8)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(ink)
    components = list(zip(stats[1:], centers[1:]))
    leading_dot = False
    minus = False
    found = []
    for label, ((x, y, w, h, area), (cx, cy)) in enumerate(components, 1):
        if (abs(cx-left) < .12*height and base-.17*height < cy < base+.07*height and
                .04*height <= min(w, h) <= max(w, h) < .18*height and
                max(w, h) <= 1.9*min(w, h) and area >= .65*w*h):
            leading_dot = True
        if (left-.86*height < cx < left-.06*height and top+.32*height < cy < top+.68*height
                and .06*height < h < .22*height and .16*height < w < .70*height
                and w > 1.7*h and area > .66*w*h):
            minus = True
        if not (.082*height < h < .36*height and 5 <= h and 4 <= w and .46*h <= w <= 1.18*h):
            continue
        if not (right-.55*height < cx < right+(1.06 if rectified else .75)*height and
                cells[-1, 1]+(.08 if rectified else .25)*height <= cy <= cells[-1, 3]+.40*height):
            continue
        if x <= 0 or y <= 0 or x+w >= gray.shape[1] or y+h >= gray.shape[0]:
            continue
        glyph = labels[y:y+h, x:x+w] == label
        unit = classify_unit(glyph)
        if unit is None and rectified:
            # Thin printed A has an open top or a flat cap in several LCD fonts.
            shape = normalized_shape(glyph)
            scores = sorted(((np.count_nonzero(shape & proto) / np.count_nonzero(shape | proto), char)
                             for char, proto in PROTOTYPES), reverse=True)
            best, char = scores[0]
            if (char == 'A' and best >= .72 and best-max(v for v,k in scores if k != char) >= .19
                    and np.any(shape[11:17,8:12]) and not np.any(shape[20:23,8:12])):
                unit = 'A'
        if not unit:
            continue
        # Nearby m/k/μ could modify the unit. Its printed region must be isolated.
        if any(x-1.8*h <= x2+w2 <= x+1 and abs(y2+h2/2-cy) <= .5*h and h2 >= .36*h
               for (x2, y2, w2, h2, _), _ in components):
            continue
        found.append((unit, [int(x), int(y), int(x+w), int(y+h)]))
    if len(found) != 1:
        return None
    # On a high-resolution dot-matrix LCD the thin space between the initial
    # dot and the slanted bottom-left digit segment can vanish at one threshold.
    if not leading_dot:
        ix = max(0, int(left-.20*height))
        ax = min(gray.shape[1], int(left+.19*height))
        iy = max(0, int(base-.23*height))
        ay = min(gray.shape[0], int(base+.11*height))
        small = gray[iy:ay, ix:ax]
        if small.size:
            reference = np.percentile(gray, 20)
            for threshold in (reference, np.percentile(gray, 13)):
                binary = (small < threshold).astype(np.uint8)
                _, _, blobs, _ = cv2.connectedComponentsWithStats(binary)
                for l,t,ww,hh,pixels in blobs[1:]:
                    if (0 < l and l+ww < small.shape[1] and 0 < t and t+hh < small.shape[0]
                            and .04*height < min(ww,hh) <= max(ww,hh) < .17*height
                            and max(ww,hh) <= 2.0*min(ww,hh) and pixels >= .67*ww*hh
                            and ix+l+.5*ww < left+.045*height):
                        leading_dot = True
    unit, box = found[0]
    return unit, box, leading_dot, minus


def verify_annunciator(reader, image, prior):
    bounds = prior.get('bbox')
    if not bounds or prior.get('unit') or prior.get('status') == 'multi_display':
        return prior
    h, w = image.shape[:2]
    x, y, r, b = np.clip(np.rint(np.array(bounds)*[w,h,w,h]).astype(int), 0, [w,h,w,h])
    if b-y < 20 or r-x < 45 or (b-y) > .85*(r-x):
        return prior
    crop = image[y:b, x:r]
    if np.percentile(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 67) < 75:
        return prior
    first = single_row(reader.symbols, crop)
    if first is None:
        return prior
    word, cells = first
    ch = np.median(cells[:,3]-cells[:,1])
    ex,ey = max(0, x-round(.45*ch)), max(0,y-round(.10*ch))
    er,eb = min(w,r+round(.85*ch)), min(h,b+round(.40*ch))
    glass = image[ey:eb, ex:er]
    aligned = cells + [x-ex,y-ey,x-ex,y-ey]
    evidence = inspect_glass(crop, cells)
    if evidence is not None:
        unit, box, leading, minus = evidence
        evidence = unit, [box[0]+x-ex,box[1]+y-ey,box[2]+x-ex,box[3]+y-ey], leading, minus
    else:
        evidence = inspect_glass(glass, aligned)
    if evidence is None:
        return prior
    second = single_row(reader.digits, crop, confidence=.5)
    if second is None or second[0] != word or np.max(np.abs(cells-second[1])) > .20*np.median(cells[:,3]-cells[:,1]):
        return prior
    unit, unit_box, leading, minus = evidence
    gaps = visible_points(crop, cells)
    if leading:
        if gaps:
            return prior
        point = 0
    elif len(gaps) == 1:
        point = gaps.pop()
    else:
        return prior
    text = ('-' if minus else '') + word[:point] + '.' + word[point:]
    old = prior.get('text')
    if old and old.startswith('-') and not minus:
        return prior
    if old != text and not leading and not (minus and text[1:] == old):
        return prior
    result = dict(prior, status='candidate', value=float(text), text=text, digit_string=word, unit=unit,
                  read_path='lcd_annunciator', unit_evidence='isolated_lcd_glyph',
                  unit_bbox=[(unit_box[0]+ex)/w,(unit_box[1]+ey)/h,(unit_box[2]+ex)/w,(unit_box[3]+ey)/h])
    result.pop('reason', None)
    return result
