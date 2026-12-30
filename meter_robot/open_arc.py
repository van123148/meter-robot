"""Verify a single open voltage scale by unwrapping its arc of printed numbers."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from .fast_match import over_deadline
from .measurement_units import inspection_result


@lru_cache(maxsize=1)
def _recognizer():
    import torch
    path = Path(__file__).resolve().parents[1] / 'models/engraved_numerals.torchscript'
    if not path.is_file():
        return None
    with path.open('rb') as weights:
        return torch.jit.load(weights, map_location='cpu').eval()


def _strip(image, fan, scale):
    """Keep each physical graduation at normalized depth one, despite slight skew."""
    l, t, r, b = fan['box']
    center = np.asarray(fan['center'])
    pts = np.asarray(fan['ticks']) - center
    angles = np.arctan2(pts[:, 0], -pts[:, 1])
    order = angles.argsort()
    phi = np.arange(angles.min()-.30, angles.max()+.30, 1/scale)
    radius = np.interp(phi, angles[order], np.linalg.norm(pts[order], axis=1))
    radius = cv2.GaussianBlur(radius[None], (0, 1), .11*scale)[0]
    depth = np.arange(1.42, .26, -1/scale)
    direction = np.stack([np.sin(phi), -np.cos(phi)], axis=-1)
    xy = center + direction*radius[:, None]*depth[:, None, None]
    xy = (xy * (np.array([r-l, b-t])/fan['size']) + [l, t]).astype('f')
    view = cv2.remap(image, xy[:, :, 0], xy[:, :, 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(view, cv2.COLOR_BGR2GRAY), float(phi[0])


def _printed_voltage(g, scale):
    """Check a central, isolated V across successive binarization levels."""
    from .unit_print import letter
    ink = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((27, 27), np.uint8))
    peak = np.percentile(ink, 99)
    hits = []
    for level in (.20, .35, .50, .65):
        _, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(ink > max(12, peak*level)))
        for j, (x, y, w, h, n) in enumerate(stats[1:], 1):
            depth = 1.42 - (y+h*.5)/scale
            if not .3 < depth < .8 or not .1*scale < h < .35*scale or not .45*h < w*depth < 1.7*h:
                continue
            if not .25*g.shape[1] < x+w/2 < .75*g.shape[1]:
                continue
            # A neighbouring lowercase prefix could turn volts into millivolts.
            if any(x-.65*w < l+dw < x and y < t+dh/2 < y+h and dh > .35*h
                   for l, t, dw, dh, _ in stats[1:]):
                continue
            tile = np.float32(ids[y:y+h, x:x+w] == j)
            char, score, margin = letter(cv2.resize(tile, (int(w*depth), h)))
            if char == 'V' and score > .80 and margin > .05:
                hits.append([x+w/2, y+h/2])
                break
    return len(hits) >= 3 and np.max(np.ptp(hits, axis=0)) < .03*scale


def _labels(g, scale, net):
    """Read complete numeral groups beyond the graduations, with two paddings."""
    import torch
    from .engraved_scale_ocr import pack
    ink = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((17, 21), np.uint8))
    peak = np.percentile(ink, 99)
    coords = {}
    for fraction in (.20, .32, .45, .58):
        binary = np.uint8(ink > max(10, fraction*peak))
        for width in (4, 9):
            joined = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((2, width), np.uint8))
            for x, y, w, h, mass in cv2.connectedComponentsWithStats(joined)[2][1:]:
                if not 7 <= h <= 36 or not .20*h <= w <= 2.7*h or not .17*w*h <= mass <= .90*w*h:
                    continue
                if not 1.05 < 1.42-(y+h*.5)/scale < 1.32:
                    continue
                key = round((x+w*.5)/5), round((y+h*.5)/5), round(w/6), round(h/6)
                coords.setdefault(key, []).append([x, y, x+w, y+h])
    if len(coords) > 160:
        return []
    boxes = [np.rint(np.median(group, axis=0)).astype(int) for group in coords.values()]
    patches = []
    for i, (x, y, r, b) in enumerate(boxes):
        for pad in (1, 3):
            tile = g[max(0,y-pad):b+pad, max(0,x-pad):r+pad]
            dark = np.percentile(tile, 90) - tile.astype('f')
            lo, hi = np.percentile(dark, (7, 95))
            if hi-lo >= 6:
                patches.append((i, pack(np.uint8(((dark-lo)*255/(hi-lo)).clip(0, 255)))))
    votes = {}
    with torch.inference_mode():
        for j in range(0, len(patches), 64):
            if over_deadline():
                return []
            batch = patches[j:j+64]
            probs = net(torch.from_numpy(np.stack([a for _, a in batch]))).softmax(-1).numpy()
            for (i, _), prob in zip(batch, probs):
                votes.setdefault(i, []).append(prob)
    labels = []
    for i, posterior in votes.items():
        avg = np.mean(posterior, axis=0)
        val = avg.argmax(1)
        score = float(np.prod(avg.max(1)))
        if len(posterior) != 2 or score < .70 or val[0] == 10 or (val[1] == 10 and val[2] != 10):
            continue
        text = ''.join(str(v) for v in val if v != 10)
        if text != str(int(text)):
            continue
        x, y, r, b = boxes[i]
        labels.append((int(text), float((x+r)*.5), float((y+b)*.5), int(b-y), score))
    return sorted(labels)


def _shaft(g, pos, scale):
    """Track the continuous dark shaft independently of the small marks at the rim."""
    center, radius = round(pos), round(.12*scale)
    if center-radius < 0 or center+radius >= g.shape[1]:
        return None
    path = []
    for depth in np.arange(.64, .94, .02):
        y = round((1.42-depth)*scale)
        row = g[y-2:y+3, center-radius:center+radius+1].astype('f').mean(0)
        base, dark = np.percentile(row, [85, 6])
        if base-dark < 15:
            continue
        bounds = np.flatnonzero(np.diff(np.r_[False, row < (base+dark)*.5, False].astype(int)))
        for a, b in sorted(bounds.reshape(-1, 2), key=lambda q:abs((q[0]+q[1])/2-radius)):
            if not .01*scale < b-a < .17*scale or a == 0 or b == len(row):
                continue
            if abs((a+b)/2-radius) < .06*scale:
                path.append(((a+b-1)*.5+center-radius, depth))
                break
    if len(path) < 11 or np.ptp([x for x, _ in path]) > .07*scale:
        return None
    exterior = [x for x, depth in path if depth >= .82]
    return float(np.median(exterior)) if len(exterior) >= 4 else None


def _grid(g, labels, pos, scale):
    """Require ordered OCR labels and a visible minor-tick pitch on the same strip."""
    from scipy.signal import find_peaks
    zone = g[int(.38*scale):int(.47*scale)]
    kernel = np.ones((1, max(7, round(.055*scale)) | 1), np.uint8)
    ink = cv2.morphologyEx(zone, cv2.MORPH_BLACKHAT, kernel)
    line = np.percentile(ink, 67, axis=0)
    peaks, _ = find_peaks(line, prominence=max(5, np.percentile(line, 95)*.15), distance=.012*scale)
    # At an oblique angle, printed words are displaced from their own ticks.
    # Long strokes and triangular major marks extend farther toward the labels.
    outer = g[round(.32*scale):round(.42*scale)]
    strength = cv2.morphologyEx(outer, cv2.MORPH_BLACKHAT, np.ones((1,round(.10*scale)|1),np.uint8)).mean(0)
    majors, _ = find_peaks(strength, prominence=max(5, np.percentile(strength,95)*.20), distance=.022*scale)
    aligned = []
    for v, x, y, h, conf in labels:
        near = majors[abs(majors-x) < .8*h]
        if len(near):
            tick = max(near, key=lambda j: strength[j]/(1+.5*abs(j-x)/h))
            aligned.append((v, float(tick), y, h, conf))
    labels = aligned
    results = []
    for a, b in combinations(labels, 2):
        va, xa, ya, ha, _ = a
        vb, xb, yb, hb, _ = b
        step, pitch = vb-va, xb-xa
        if step <= 0 or not .06*scale < pitch < .70*scale or abs(yb-ya) > max(ha, hb)*.5:
            continue
        matches = {}
        for v, x, y, h, c in labels:
            k, remainder = divmod(v-va, step)
            if remainder or abs(x-xa-k*pitch) > .24*pitch:
                continue
            if abs(y-ya) > .6*ha or not .50*ha < h < 1.8*ha:
                continue
            if k not in matches or matches[k][-1] < c:
                matches[k] = (v, x, c)
        if len(matches) < 4 or not any(i+1 in matches and i+2 in matches for i in matches):
            continue
        marks = sorted(matches.values())
        left = [v for v in marks if v[1] <= pos]
        right = [v for v in marks if v[1] > pos]
        if not left or not right or right[0][0]-left[-1][0] > 4*step:
            continue
        l, r = marks[0][1], marks[-1][1]
        ticks = peaks[(peaks >= l) & (peaks <= r)]
        gaps = np.diff(ticks)
        if len(gaps) < 10:
            continue
        minor = float(np.median(gaps))
        if np.mean(abs(gaps-minor)<.35*minor)<.75:
            continue
        counts = (marks[-1][0]-marks[0][0])//step
        if counts > 30:
            continue
        # Count intervals on the actual marks. The edge of a printed triangle
        # can otherwise look like a fine tick and bias a median pitch.
        divisions = []
        for parts in range(3, 21):
            expected = np.interp(np.linspace(marks[0][0],marks[-1][0],counts*parts+1),
                                 [m[0] for m in marks], [m[1] for m in marks])
            pitch_expected = (r-l)/(counts*parts)
            if not .6*minor < pitch_expected < 1.5*minor:
                continue
            # find_peaks returns integer samples. Compare each predicted mark
            # to the observed pixel's interval rather than its centre alone.
            distance = np.maximum(0., abs(expected[:,None]-ticks)-.5)/pitch_expected
            hits = min(np.mean(distance.min(1)<.30), np.mean(distance.min(0)<.30))
            if hits >= .75:
                divisions.append((hits, parts))
        if not divisions:
            continue
        parts = max(divisions)[1]
        lo, hi = left[-1], right[0]
        value = lo[0]+(hi[0]-lo[0])*(pos-lo[1])/(hi[1]-lo[1])
        results.append(dict(value=value, step=step, anchors=[lo[0], hi[0]], subdivisions=round(parts),
                            labels=[v for v, x, c in marks], support=sum(c for v, x, c in marks)))
    if not results:
        return None
    best = max(results, key=lambda q:q['support'])
    if any(abs(q['value']-best['value']) > .25*best['step']
           for q in results if q['support'] > .85*best['support']):
        return None
    return best


def _read(image, fan, known, model):
    center = np.asarray(fan['center'])
    ray = np.asarray(fan['rays'][0][1])-center
    theta = float(np.arctan2(ray[0], -ray[1]))
    readings = []
    for scale in (240, 300):
        strip, start = _strip(image, fan, scale)
        if not known and not _printed_voltage(strip, scale):
            return None
        x = _shaft(strip, (theta-start)*scale, scale)
        if x is None or over_deadline():
            return None
        result = _grid(strip, _labels(strip, scale, model), x, scale)
        if result is None:
            return None
        readings.append((result, x/scale+start))
    (first, a), (second, b) = readings
    if (first['step'] != second['step'] or first['subdivisions'] != second['subdivisions']
            or abs(first['value']-second['value']) > .15*second['step'] or abs(a-b) > .02):
        return None
    l, t, r, bottom = fan['box']
    size = np.array(image.shape[1::-1])
    ratio = np.array([r-l, bottom-t])/fan['size']
    pivot = (center*ratio+[l, t])/size
    angle = (a+b)*.5
    tip = pivot + fan['radius']*np.array([np.sin(angle), -np.cos(angle)])*ratio/size
    return dict(kind='pointer', status='candidate', value=(first['value']+second['value'])*.5,
                unit='V', quantity='voltage', instrument_type='voltmeter', instrument_type_source='printed_legend',
                unit_source='observed_unit' if known else 'polar_voltage_legend',
                bbox=(np.array(fan['box'])/np.tile(size,2)).tolist(),
                pivot_xy_normalized=pivot.tolist(), tip_xy_normalized=tip.tolist(),
                read_path='open_arc_graduations', anchor_values=second['anchors'],
                observed_scale_interval=[min(second['labels']), max(second['labels'])],
                arc_evidence=[first,second], estimate_only=True, experimental=True,
                alarm=None, acceptance_passed=False)


def review(image, prior):
    """Recover only abstentions. Multiple or contradictory instruments stay unresolved."""
    if (prior.get('status') != 'unreadable' or prior.get('kind') != 'pointer'
            or prior.get('value') is not None or prior.get('channels') or prior.get('display_state')
            or prior.get('scale_selection_uncertain') or prior.get('requested_quantity')
            or prior.get('requested_quantities') or prior.get('active_terminal') or prior.get('active_range')
            or prior.get('reason') not in ('need at least three visible scale labels', 'unverified_shaft_or_scale')
            or prior.get('observed_unit') not in (None,'V') or prior.get('unit') not in (None,'V')
            or prior.get('quantity') not in (None,'voltage') or over_deadline()):
        return prior
    from .electrical_fan import make_fans
    model = _recognizer()
    if model is None:
        return prior
    fans = make_fans(image, prior)
    if len(fans) != 1 or over_deadline():
        return prior
    known = (prior.get('observed_unit') or prior.get('unit')) == 'V'
    result = _read(image, fans[0], known, model)
    if result is None or over_deadline():
        return prior
    result.update(classification=prior.get('classification'), original_refusal=prior.get('reason'))
    return inspection_result(result)
