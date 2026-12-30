"""Localize a lit number row and recognize all its visible digits and punctuation."""
from pathlib import Path
from collections import Counter
import re

import cv2
import numpy as np
import torch
from torch import nn

from .row_ctc import ALPHABET, prep


ROOT = Path(__file__).resolve().parents[1]
GRID = (192, 112)
ROW = (160, 40)
NUMBER = re.compile(r'-?\d+(?:\.\d+)?')
MARGINS = ((.06, .12), (.13, .22), (.025, .055))

SEGMENT_PATTERNS = ('1110111','0010010','1011101','1011011','0111010',
                    '1101011','1101111','1010010','1111111','1111011')


def single_led_shape(image, box, digit):
    """A single CTC digit must exhibit the expected lit and dark bars in its box."""
    h,w=image.shape[:2]
    x,y,r,b=np.clip(np.rint(np.asarray(box)*[w,h,w,h]).astype(int),0,[w,h,w,h])
    if r-x<3 or b-y<6:
        return False
    tile=cv2.resize(image[y:b,x:r],(80,112),interpolation=cv2.INTER_LINEAR)
    blue,green,red=cv2.split(tile.astype(np.float32))
    # Include the white-hot centre of an emitting bar, whose neighbours glow red.
    excess=red-np.maximum(blue,green)
    neighbours=cv2.dilate((excess>18).astype(np.uint8),np.ones((5,5),np.uint8))!=0
    for signal in (red, (red+green+blue)/3):
        low,high=np.percentile(signal,(25,97))
        if high-low < 22:
            continue
        # A glass proposal can surround a narrow digit with a bright rim.
        # The hotter core retains the actual segments when the halo joins the rim.
        for fraction in (.54,.72):
            ink=(signal>low+fraction*(high-low)) & neighbours
            if segment_layout_matches(ink, r-x, b-y, digit):
                return True
    return False


def segment_layout_matches(ink, width, height, digit):
    yy,xx=np.nonzero(ink)
    if len(xx)<36:
        return False
    l,t=np.percentile(xx,1),np.percentile(yy,1)
    a,d=np.percentile(xx,99),np.percentile(yy,99)
    if (a-l)/80*width > 1.25*(d-t)/112*height:
        return False
    if digit=='1':
        return (a-l)/80*width < .44*(d-t)/112*height
    probes=((.5,.06),(.10,.25),(.89,.25),(.5,.5),(.10,.75),(.89,.75),(.5,.94))
    support=[]
    for px,py in probes:
        ix=l+px*(a-l);iy=t+py*(d-t)
        wx=max(2,.13*(a-l));hy=max(2,.072*(d-t))
        region=ink[max(0,int(iy-hy)):min(112,round(iy+hy)+1),max(0,int(ix-wx)):min(80,round(ix+wx)+1)]
        support.append(float(region.mean()) if region.size else 0.)
    expected=SEGMENT_PATTERNS[int(digit)]
    on=[s for s,c in zip(support,expected) if c=='1']
    off=[s for s,c in zip(support,expected) if c=='0']
    return min(on)>.16 and np.mean(on)>.41 and (not off or max(off)<.58*np.mean(on))


def block(inputs, outputs, stride=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(outputs), nn.ReLU(inplace=True))


def locator_input(frame):
    bgr = cv2.resize(frame, GRID, interpolation=cv2.INTER_AREA)
    blue, green, red = cv2.split(bgr.astype(np.float32))
    excess = np.maximum(0, red - np.maximum(blue, green))
    return np.dstack((bgr, np.sqrt(excess * 255))).astype(np.uint8)


class RowLocator(nn.Module):
    """Binary mask of the illuminated row. The surrounding buttons are background."""

    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(block(4, 16, 2), block(16, 16))
        self.second = nn.Sequential(block(16, 24, 2), block(24, 24))
        self.third = nn.Sequential(block(24, 40, 2), block(40, 40))
        self.context = nn.Sequential(block(40, 56, 2), block(56, 56))
        self.up3 = block(96, 40)
        self.up2 = block(64, 24)
        self.up1 = block(40, 16)
        self.mask = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        def join(coarse, fine):
            up = nn.functional.interpolate(coarse, size=fine.shape[-2:], mode='bilinear', align_corners=False)
            return torch.cat((up, fine), 1)
        a = self.first(x)
        b = self.second(a)
        c = self.third(b)
        c = self.up3(join(self.context(c), c))
        b = self.up2(join(c, b))
        return self.mask(self.up1(join(b, a)))


def locate(probabilities, shape):
    """Return a single row in native coordinates or abstain on competing displays."""
    foreground = (probabilities >= .5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground)
    components = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < 5 or height < 2:
            continue
        support = probabilities[labels == index]
        strength = float(support.mean())
        components.append((area * strength, strength, np.array((x, y, x + width, y + height))))
    components.sort(key=lambda item: -item[0])
    if not components or (len(components) > 1 and components[1][0] >= .28 * components[0][0]):
        return None
    _, strength, box = components[0]
    height, width = probabilities.shape
    h, w = shape[:2]
    return box * np.array([w/width, h/height] * 2), strength


def row_crop(image, box, margin):
    mx, my = margin
    size = box[2:] - box[:2]
    a = np.maximum(0, np.floor(box[:2] - size * [mx, my])).astype(int)
    b = np.minimum(image.shape[1::-1], np.ceil(box[2:] + size * [mx, my])).astype(int)
    return image[a[1]:b[1], a[0]:b[0]]


def row_input(crop):
    image = cv2.resize(crop, ROW, interpolation=cv2.INTER_AREA if crop.shape[1] > ROW[0] else cv2.INTER_LINEAR)
    blue, green, red = cv2.split(image.astype(np.float32))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Preserve white-hot stroke centres alongside the dimmer red edges and decimal point.
    channels = np.stack((red, red - .5 * (blue + green), gray), axis=-1)
    low, high = np.percentile(channels, (3, 98), axis=(0, 1))
    return np.clip((channels - low) * (255 / np.maximum(8, high - low)), 0, 255).astype(np.uint8)


class LedTranscriber(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(block(3, 24), block(24, 32, 2), block(32, 48, 2),
                                      block(48, 64, (2, 1)), block(64, 72, (2, 1)), block(72, 72))
        self.context = nn.GRU(144, 80, bidirectional=True, batch_first=True)
        self.characters = nn.Linear(160, len(ALPHABET) + 1)

    def forward(self, x):
        from .optical_inference import rnn_cudnn_context
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (2, x.shape[-1]))
        with rnn_cudnn_context(x.device):
            x, _ = self.context(x.flatten(1, 2).transpose(1, 2))
        return self.characters(x)


def decode_runs(logits):
    """Each CTC emission uses its peak posterior across the full contiguous run."""
    probs, indices = logits.softmax(-1).max(-1)
    results = []
    for chars, scores in zip(indices.cpu().tolist(), probs.cpu().tolist()):
        text = []
        peaks = []
        for i, char in enumerate(chars):
            if char == 0:
                continue
            if i == 0 or char != chars[i - 1]:
                text.append(ALPHABET[char - 1])
                peaks.append(scores[i])
            else:
                peaks[-1] = max(peaks[-1], scores[i])
        results.append((''.join(text), min(peaks, default=0.)))
    return results


def tensor_images(images, device):
    return torch.from_numpy(np.ascontiguousarray(np.stack(images).transpose(0, 3, 1, 2))).to(device).float().div_(255)


class LitRows:
    def __init__(self, device):
        self.device = device
        self.locator = RowLocator().to(device).eval()
        self.recognizer = LedTranscriber().to(device).eval()
        for model, name in ((self.locator, 'led_row_locator.pt'), (self.recognizer, 'led_row_color_ctc.pt')):
            model.load_state_dict(torch.load(ROOT/'models'/name, map_location=device, weights_only=True))
        try:
            self.recognizer.context.flatten_parameters()
        except Exception:
            pass

    @torch.inference_mode()
    def verify_integer(self, image, gray_recognizer, box, digits):
        """Check an LCD reader's integer against both LED readers on the full emitting row."""
        crops = [row_crop(image,box,margin) for margin in MARGINS]
        if any(min(c.shape[:2]) == 0 for c in crops):
            return None
        color = decode_runs(self.recognizer(tensor_images([row_input(c) for c in crops],self.device)))
        gray_input = torch.from_numpy(np.stack([prep(c) for c in crops]))[:,None].to(self.device)
        return consensus_punctuation(digits, color, decode_runs(gray_recognizer(gray_input)))

    @torch.inference_mode()
    def evidence(self, image, gray_recognizer, red_box):
        mask = self.locator(tensor_images([locator_input(image)], self.device)).sigmoid()[0,0].cpu().numpy()
        proposal = locate(mask, image.shape)
        if proposal is None:
            return []
        learned, strength = proposal
        boxes = [('mask', learned)]
        if red_box is not None:
            boxes.append(('red', red_box))
        crops = [row_crop(image, box, margin) for _, box in boxes for margin in MARGINS]
        if any(min(c.shape[:2]) == 0 for c in crops):
            return []
        color_views = tensor_images([row_input(c) for c in crops], self.device)
        gray_views = torch.from_numpy(np.stack([prep(c) for c in crops]))[:,None].to(self.device)
        color = decode_runs(self.recognizer(color_views))
        gray = decode_runs(gray_recognizer(gray_views))
        h,w = image.shape[:2]
        proposals = []
        for i,(source,box) in enumerate(boxes):
            s = slice(i*len(MARGINS),(i+1)*len(MARGINS))
            proposals.append(dict(source=source, bbox=(box/[w,h,w,h]).tolist(), strength=strength,
                                  color=color[s], gray=gray[s]))
        return proposals


def consensus_punctuation(digits, color, gray):
    supported = []
    for views in (color,gray):
        options = {word for word,_ in views if NUMBER.fullmatch(word) and word.replace('.','') == digits}
        group = set()
        for word in options:
            peaks = [peak for text,peak in views if text == word and peak >= .55]
            if len(peaks) >= 2 and max(peaks) >= .72:
                group.add(word)
        supported.append(group)
    common = supported[0] & supported[1]
    return common.pop() if len(common) == 1 else None


def aligned_lit_row(image, bounds):
    """Count aligned emitting bodies independently of the CTC sequence models."""
    height, width = image.shape[:2]
    x, y, right, bottom = np.rint(np.clip(bounds, 0, 1) * [width, height, width, height]).astype(int)
    if right-x < 8 or bottom-y < 8:
        return None
    tile = cv2.resize(image[y:bottom, x:right], (max(1, min(960, round(96*(right-x)/(bottom-y)))), 96),
                      interpolation=cv2.INTER_AREA)
    blue, green, red = cv2.split(tile.astype(np.float32))
    # The stroke centre may be nearly white. Require neighbouring red emission to
    # discard unrelated glass edges without removing those white stroke centres.
    emissive = cv2.dilate((red-np.maximum(blue, green) > 24).astype(np.uint8),
                          np.ones((5, 5), np.uint8)).astype(bool)
    if emissive.sum() < 32:
        return None
    brightness = (red+green+blue)/3
    low, high = np.percentile(brightness[emissive], (20, 97))
    if high-low < 24:
        return None
    observations = {}
    for fraction in (.4, .5, .6):
        ink = ((brightness > low+fraction*(high-low)) & emissive).astype(np.uint8)
        # Row edges, decimal points, and minus signs do not occupy full-height digit slots.
        ink[:14] = 0
        ink[79:] = 0
        ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3)))
        ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((5,3), np.uint8))
        components = cv2.connectedComponentsWithStats(ink)[2][1:]
        cells = sorted((xx, yy, xx+w, yy+h) for xx,yy,w,h,area in components
                       if h >= 31 and 4 <= w <= 86 and area > .12*w*h)
        if len(cells) < 2:
            continue
        left, tops, rights, baselines = np.asarray(cells).T
        pitch = np.diff((left + rights)/2)
        if min(pitch) >= .58*max(pitch) and np.ptp(baselines) <= .35*np.median(baselines-tops):
            observations.setdefault(len(cells), []).append([min(left),min(tops),max(rights),max(baselines)])
    for count, boxes in observations.items():
        if len(boxes) >= 2:
            scale = np.tile([(right-x)/tile.shape[1], (bottom-y)/tile.shape[0]], 2)
            return count, np.median(boxes, axis=0)*scale + [x,y,x,y]
    return None


def emission_gray(crop):
    """Attenuate neutral reflections but retain white stroke centres near red light."""
    h, w = crop.shape[:2]
    reduction = min(1., 256/h, 1024/w)
    if reduction < 1.:
        crop = cv2.resize(crop, (max(1,round(w*reduction)),max(1,round(h*reduction))),
                          interpolation=cv2.INTER_AREA)
    blue, green, red = cv2.split(crop.astype(np.float32))
    excess = red - np.maximum(blue, green)
    seeds = (excess > max(12., .2*np.percentile(excess, 97))).astype(np.uint8)
    radius = max(1, round(.06*crop.shape[0]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    near = cv2.dilate(seeds, kernel)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Keep a low-contrast original outside the halo. Hard masking loses dim
    # punctuation and introduces new vertical edges where a halo is interrupted.
    return np.where(near, gray, np.rint(.45*gray)).astype(np.uint8)


def disputed_punctuation(word, native):
    """A fallback must not suppress a possible decimal point or minus sign."""
    digits = word.replace('.', '').lstrip('-')
    alternatives = [w for w, p in native if p >= .55 and w != word and
                    w.replace('.', '').lstrip('-') == digits and
                    (('-' in w) != ('-' in word) or ('.' in w) != ('.' in word)
                     or (NUMBER.fullmatch(w) and '.' in word and '.' in w))]
    return len(alternatives) >= 2


@torch.inference_mode()
def check_emission_views(image, proposals, lit_rows, gray_recognizer):
    """Recover a missed reading from two localized views and a soft emission view."""
    if not proposals or proposals[0]['strength'] < .86:
        return None
    h, w = image.shape[:2]
    scale = np.array([w, h, w, h])
    primary = proposals[0]
    boxes = [np.asarray(primary['bbox'])*scale]
    evidence = [primary]
    slot_count = None
    if len(proposals) == 2:
        second = proposals[1]
        bounds = np.asarray(second['bbox'])*scale
        lo = np.maximum(boxes[0][:2], bounds[:2])
        hi = np.minimum(boxes[0][2:], bounds[2:])
        spread = np.maximum(boxes[0][2:], bounds[2:]) - np.minimum(boxes[0][:2], bounds[:2])
        if np.maximum(0, hi-lo).prod() < .65*spread.prod():
            return None
        evidence.append(second)
        boxes.append(bounds)
    else:
        visible = aligned_lit_row(image, primary['bbox'])
        if visible is None:
            return None
        slot_count, bounds = visible
        boxes.append(bounds)
        crops = [row_crop(image, bounds, margin) for margin in MARGINS]
        color = decode_runs(lit_rows.recognizer(tensor_images([row_input(c) for c in crops],lit_rows.device)))
        gray_input = torch.from_numpy(np.stack([prep(c) for c in crops]))[:,None].to(lit_rows.device)
        evidence.append(dict(color=color, gray=decode_runs(gray_recognizer(gray_input))))

    # The untouched gray reader must agree twice on each geometry. In addition,
    # both regions must support this exact transcription (sign and point included) in color.
    words = [{word for word,p in view['gray'] if p >= .70 and NUMBER.fullmatch(word)
              and sum(c.isdigit() for c in word) >= 2} for view in evidence]
    native = [entry for view in evidence for branch in ('color','gray') for entry in view[branch]]
    candidates = []
    for word in words[0] & words[1]:
        if slot_count is not None and slot_count != sum(c.isdigit() for c in word):
            continue
        color = [[p for w,p in view['color'] if w == word] for view in evidence]
        gray = [[p for w,p in view['gray'] if w == word and p >= .70] for view in evidence]
        if (min(map(len, gray)) < 2 or any(max(peaks, default=0.) < .50 for peaks in color)
                or sum(p >= .80 for peaks in color for p in peaks) < 2 or disputed_punctuation(word, native)):
            continue
        native_support = max(sorted(peaks, reverse=True)[1] for peaks in gray)
        candidates.append((word, native_support))
    if len(candidates) != 1:
        return None
    word, native_support = candidates[0]
    # Reuse the two strong native gray votes when available. Requiring a
    # transformed view as well can suppress a real point visible in the original.
    if native_support >= .75:
        return word, native_support, 'two_native_regions'
    for box in boxes:
        filtered = [prep(emission_gray(row_crop(image, box, margin))) for margin in MARGINS]
        batch = torch.from_numpy(np.stack(filtered))[:,None].to(lit_rows.device)
        peaks = sorted((p for w,p in decode_runs(gray_recognizer(batch)) if w == word),reverse=True)
        if len(peaks) >= 2 and peaks[1] >= .75:
            return word, peaks[1], 'native_and_emission_views'
    return None


@torch.inference_mode()
def check_edge_repeat(image, proposals, word, models=None):
    """Require separate emitting positions and independent strings before removing an edge repeat."""
    if len(proposals) != 2:
        return None
    primary, red = proposals
    if word is None:
        if models is None or primary['strength'] < .86:
            return None
        word, votes = Counter(w for w,p in primary['color']).most_common(1)[0]
        if votes < 2 or not NUMBER.fullmatch(word):
            return None
    body = word.lstrip('-')
    if len(body) < 3 or (body[0] != body[1] and body[-1] != body[-2]):
        return None
    # The shorter numeral must already have been transcribed from unmodified pixels.
    options = {w for proposal in proposals for branch in ('color','gray') for w,p in proposal.get(branch, [])
               if p >= .70 and NUMBER.fullmatch(w) and w.startswith('-') == word.startswith('-')}
    shorter = {w for w in options if body in (w.lstrip('-')[0]+w.lstrip('-'), w.lstrip('-')+w[-1])}
    if len(shorter) != 1:
        return None
    target = shorter.pop()
    p, q = np.array(primary['bbox']), np.array(red['bbox'])
    overlap = np.maximum(0, np.minimum(p[2:],q[2:])-np.maximum(p[:2],q[:2])).prod()
    union = np.r_[np.minimum(p[:2], q[:2]), np.maximum(p[2:], q[2:])]
    if overlap < .70*np.prod(union[2:]-union[:2]):
        return None
    visible = aligned_lit_row(image, union)
    if visible is None or visible[0] != sum(c.isdigit() for c in target):
        return None
    # Use the original color region if both independent networks confirm the full string twice.
    peaks = [sorted((s for w,s in red[k] if w == target), reverse=True) for k in ('color','gray')]
    if all(len(v) >= 2 and v[1] >= .70 for v in peaks):
        return target, min(v[1] for v in peaks)
    if models is None:
        return None
    # Rectify the row boundary, keeping all original pixels inside it, including real repeated digits.
    lit_rows, gray_recognizer = models
    crops = [row_crop(image, visible[1], margin) for margin in MARGINS]
    color = decode_runs(lit_rows.recognizer(tensor_images([row_input(c) for c in crops],lit_rows.device)))
    supported = sorted((s for w,s in color if w == target), reverse=True)
    if len(supported) < 2 or supported[1] < .80:
        return None
    original_gray = [view for prop in proposals for view in prop['gray']]
    gray_views = torch.from_numpy(np.stack([prep(c) for c in crops]))[:,None].to(lit_rows.device)
    gray = decode_runs(gray_recognizer(gray_views)) + original_gray
    witness = max((s for w,s in gray if w == target), default=0.)
    if witness >= .70:
        return target, min(witness, supported[1])
    return None


def select_reading(proposals):
    """Select a supported whole string from native-pixel crops of a single lit row."""
    if not proposals or proposals[0]['strength'] < .86:
        return None
    primary = proposals[0]
    color, gray = primary['color'], primary['gray']
    word, votes = Counter(w for w, _ in color).most_common(1)[0]
    if votes < 2 or not NUMBER.fullmatch(word):
        return None
    # Require two agreeing views in which even the weakest glyph has a credible peak.
    support = sorted((p for w,p in color if w == word), reverse=True)[1]
    if support < .70:
        return None
    other_color = [item for proposal in proposals[1:] for item in proposal['color']]
    other_gray = [item for proposal in proposals[1:] for item in proposal['gray']]
    gray_votes = sum(w == word for w,p in gray)
    color_votes = sum(w == word for w,p in other_color)
    if votes == 2:
        if max(gray_votes, color_votes) < 2:
            return None
        if gray_votes < 2 and any(w != word and w.replace('.','') == word.replace('.','') for w,p in color):
            return None
    contrary = gray[0][0]
    if (contrary != word and NUMBER.fullmatch(contrary)
            and all(w == contrary and p > .75 for w,p in gray)
            and sum(w == contrary for w,p in other_gray) >= 2 and color_votes < 2):
        return None
    if '.' not in word:
        # A dim point may split into two CTC runs. Repeated evidence for the same
        # digits with punctuation makes publishing an integer unsafe.
        dotted = sum('.' in w and w.replace('.','') == word and p >= .55
                     for w,p in color + gray + other_color + other_gray)
        if dotted >= 2:
            return None
    return word, support
