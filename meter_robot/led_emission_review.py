"""Verify one tilted, red seven-segment register using the emitted red signal."""
from collections import Counter

import cv2
import numpy as np
import torch

from .fast_match import over_deadline
from .industrial_led import red_window
from .led_rows import MARGINS, NUMBER, decode_runs, row_input, tensor_images
from .measurement_units import inspection_result
from .row_ctc import prep


def eligible(prior):
    if (prior.get('kind') != 'digital' or prior.get('unit') or prior.get('display_state')
            or prior.get('channels') or prior.get('requested_quantity') or prior.get('requested_quantities')
            or prior.get('adjacent_display_clipped') or (prior.get('displays_found') or 0) > 1):
        return False
    if prior.get('status') == 'unreadable':
        return (prior.get('value') is None and prior.get('read_path') == 'display_search'
                and prior.get('reason') == 'display_not_found')
    text = prior.get('text') or ''
    return (prior.get('status') == 'candidate' and prior.get('read_path') == 'led_row_color_ctc'
            and prior.get('value') is not None and NUMBER.fullmatch(text) is not None
            and not text.startswith(('-', '1')) and len(text.replace('.', '')) >= 2
            and any(d in text for d in '68'))


def emission_angle(image, box):
    """Estimate a common display tilt across multiple glow thresholds."""
    l, t, r, b = np.rint(box).astype(int)
    if min(r-l, b-t) < 12:
        return None
    blue, green, red = cv2.split(image[t:b, l:r].astype(np.float32))
    signal = np.minimum(red, 2*(red-np.maximum(blue, green)))
    peak = np.percentile(signal, 99)
    if peak < 50:
        return None
    angles = []
    for fraction in np.arange(.25, .66, .05):
        points = cv2.findNonZero(np.uint8(signal > fraction*peak))
        if points is None or len(points) < 24:
            continue
        _, _, angle = cv2.minAreaRect(points)
        angles.append(angle-90 if angle > 45 else angle)
    if len(angles) < 6:
        return None
    tilt = float(np.median(angles))
    if not 3 <= abs(tilt) <= 18 or sum(abs(a-tilt) < 2 for a in angles) < 6:
        return None
    return tilt


def _crop(image, box, angle, margin):
    # Warp directly into the small ROI. No full-resolution rotated copy is kept.
    size = box[2:] - box[:2]
    lo = np.maximum(0, np.floor(box[:2] - size*margin)).astype(int)
    hi = np.minimum(image.shape[1::-1], np.ceil(box[2:] + size*margin)).astype(int)
    matrix = cv2.getRotationMatrix2D(tuple((box[:2]+box[2:])*.5), angle, 1)
    matrix[:, 2] -= lo
    return cv2.warpAffine(image, matrix, tuple(hi-lo), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def dark_lower_left(tile, digits, index):
    """A 6/8 can only lose its lower-left bar if the other verticals really emit."""
    blue, green, red = cv2.split(tile.astype(np.float32))
    excess = red-np.maximum(blue, green)
    yy, xx = np.nonzero((red >= max(25, .58*np.percentile(red, 98))) & (excess >= 12))
    if len(xx) < 40:
        return False
    top, bottom = np.percentile(yy, [.5, 99.5])
    height = bottom - top
    if height < 14:
        return False
    mid = (top+bottom)/2
    iy, ix = np.indices(red.shape, dtype=np.float32)
    y = (iy-top)/height
    # Strict agreement across plausible small slants of the digit cells.
    supported = 0
    for shear in (0., .12, .24, .36):
        left, right = np.percentile(xx+shear*(yy-mid), [.5, 99.5])
        pitch = (right-left)/(len(digits)-.30)
        if not .40*height <= pitch <= 1.10*height:
            return False
        x = (ix+shear*(iy-mid)-left)/pitch-index
        strengths = []
        for cx, cy in ((.08, .25), (.62, .75), (.08, .75)):
            mask = (abs(x-cx) < .13) & (abs(y-cy) < .092)
            if mask.sum() < 4:
                return False
            strengths.append([np.percentile(red[mask], 88), np.mean(excess[mask])])
        on = np.minimum(strengths[0], strengths[1])
        dark = strengths[2]
        if on[0] < 75 or on[1] < 12:
            continue
        if dark[0] >= .70*on[0] or dark[1] >= .45*on[1]:
            return False
        supported += 1
    return supported >= 3


def _gray(led, crops, device):
    views = torch.from_numpy(np.stack([prep(c) for c in crops]))[:, None].to(device)
    return decode_runs(led(views))


def _check_bar(image, boxes, angle, reader, old):
    # Validate only one missing segment. Preserve the sign, digit count and point.
    crops = [_crop(image, b, a, m)[:, :, 2] for a in (0., angle) for b in boxes for m in MARGINS]
    votes = _gray(reader.led, crops, reader.lit_rows.device)
    choices = Counter(w for w, p in votes if p >= .75 and NUMBER.fullmatch(w))
    if len(choices) != 1:
        return None
    word, count = choices.most_common(1)[0]
    if (len(word) != len(old) or count < 8
            or any(sum(w == word and p >= .75 for w, p in votes[i:i+3]) < 2 for i in range(0, 12, 3))):
        return None
    diff = [i for i, (a, b) in enumerate(zip(old, word)) if a != b]
    if len(diff) != 1 or (old[diff[0]], word[diff[0]]) not in (('6', '5'), ('8', '9')):
        return None
    tile = _crop(image, boxes[0], angle, (.02, .025))
    if dark_lower_left(tile, old.replace('.', ''), len(old[:diff[0]].replace('.', ''))):
        return word
    return None


def _read_missing(image, boxes, angle, reader, evidence):
    # Require native evidence first. Never invent a point from deskewing alone.
    initial = Counter(w for w, p in evidence[0]['color'] if p >= .75 and NUMBER.fullmatch(w)
                      and '.' in w and len(w.replace('.', '').lstrip('-')) >= 3)
    if len(initial) != 1:
        return None
    word, support = initial.most_common(1)[0]
    if (support < 2 or any(w != word and p >= .70 and NUMBER.fullmatch(w)
                           and w.replace('.', '').lstrip('-') == word.replace('.', '').lstrip('-')
                           for view in evidence for w, p in view['color'])):
        return None
    lit = reader.lit_rows
    crops = [_crop(image, b, a, m) for a in (angle, 1.4*angle) for b in boxes for m in MARGINS]
    color = decode_runs(lit.recognizer(tensor_images([row_input(c) for c in crops], lit.device)))
    votes = [sum(w == word and p >= .85 for w, p in color[i:i+3]) for i in range(0, len(color), 3)]
    if min(votes) == 0 or sum(votes) < 9 or min(sum(votes[:2]), sum(votes[2:])) < 4:
        return None
    if any(w != word and p >= .80 and NUMBER.fullmatch(w) for w, p in color):
        return None
    gray = _gray(reader.led, crops, lit.device)
    agreement = [score for w, score in gray if w == word and score >= .55]
    if len(agreement) >= 2 and max(agreement) >= .8:
        return word
    return None


@torch.inference_mode()
def review(reader, image, prior):
    """Check a single unassigned red LED row. Pass the automatic reader."""
    if reader.target_quantity is not None or not eligible(prior) or over_deadline():
        return prior
    red = red_window(image)
    if red is None:
        return prior
    angle = emission_angle(image, red)
    if angle is None:
        return prior
    digital = reader.digital
    evidence = digital.lit_rows.evidence(image, digital.led, red)
    if len(evidence) != 2 or evidence[0]['strength'] < .90 or over_deadline():
        return prior
    primary = np.asarray(evidence[0]['bbox']) * np.tile(image.shape[1::-1], 2)
    lo = np.maximum(primary[:2], red[:2])
    hi = np.minimum(primary[2:], red[2:])
    span = np.maximum(primary[2:], red[2:]) - np.minimum(primary[:2], red[:2])
    if np.maximum(0, hi-lo).prod() < .65 * span.prod():
        return prior
    boxes = (primary, red)
    old = prior.get('text')
    if old:
        if sum(w == old and p >= .75 for w, p in evidence[0]['color']) < 2:
            return prior
        word = _check_bar(image, boxes, angle, digital, old)
        method = 'red_channel_dark_segment'
    else:
        word = _read_missing(image, boxes, angle, digital, evidence)
        method = 'deskewed_color_and_gray'
    if not word or over_deadline():
        return prior
    revised = dict(prior, status='candidate', value=float(word), text=word, unit=None,
                   digit_string=word.replace('.', '').lstrip('-'), bbox=evidence[0]['bbox'],
                   displays_found=1, read_path='led_emission_review', instrument_type='digital_meter',
                   led_review=dict(method=method, tilt_deg=round(angle, 2), previous_text=old))
    revised.pop('reason', None)
    revised.pop('weakest_glyph_support', None)
    if not old:
        revised['decimal_method'] = 'native_and_deskewed_ctc'
    return inspection_result(revised)
