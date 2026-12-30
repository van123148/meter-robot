"""Mechanical rolling-digit / flip-drum counter reader (water, gas, electric odometers).

Uses a compact 11-class TorchScript CNN (`models/rolling_digit_drum.torchscript`:
classes 0..9 + class 10 = mid-roll transition) paired with:
1. Color-aware inner-slot contrast normalization (handles black-on-white,
   white-on-black, red-on-white, and white-on-red fractional wheels without
   vertical divider bars crushing dynamic range),
2. Fast batched vertical/horizontal digit-locked uniform-pitch slot alignment
   plus per-slot micro-centering (handles non-uniform spacers between black
   integer and red fractional drum sections),
3. Configured wheel layout or a separate check of count and red suffix
   evidence. An ambiguous layout keeps the transcript for review only,
4. Explicit refusal of detected mid-roll transitions
   (`display_state="rolling_transition"`, `value=None`) in strict mode.
"""
import io
import math
from pathlib import Path
import cv2
import numpy as np
import torch


IMG_H, IMG_W = 48, 32
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "rolling_digit_drum.torchscript"
DEFAULT_LOCATOR_PATH = Path(__file__).resolve().parent.parent / "models" / "rolling_strip_locator.pt"


def _fast_quantiles_u8(arr_u8, q_lo, q_hi):
    """Exact fast quantile pair on a small uint8 array using bincount (~5x faster than np.percentile)."""
    flat = arr_u8.ravel()
    n = flat.size
    if n == 0:
        return 0.0, 0.0
    hist = np.bincount(flat, minlength=256)
    cdf = np.cumsum(hist)
    lo = int(np.searchsorted(cdf, q_lo * n))
    hi = int(np.searchsorted(cdf, q_hi * n))
    return float(min(255, lo)), float(min(255, hi))


def _slot_channels_to_drum_patch(sl_gray, sl_g, sl_b):
    """Fast contrast-normalized (48, 32) patch from pre-split (gray, g, b) slot views."""
    h, w = sl_gray.shape[:2]
    y1, y2 = int(0.14 * h), max(int(0.14 * h) + 2, int(0.86 * h))
    x1, x2 = int(0.16 * w), max(int(0.16 * w) + 2, int(0.84 * w))
    if sl_g is None or sl_b is None:
        best_ch = sl_gray
    else:
        best_ch = sl_gray
        best_span = -1.0
        for ch in (sl_gray, sl_g, sl_b):
            lo_c, hi_c = _fast_quantiles_u8(ch[y1:y2, x1:x2], 0.05, 0.95)
            span = hi_c - lo_c
            if span > best_span:
                best_span = span
                best_ch = ch
    iy1, iy2 = int(0.12 * h), max(int(0.12 * h) + 2, int(0.88 * h))
    ix1, ix2 = int(0.12 * w), max(int(0.12 * w) + 2, int(0.88 * w))
    lo, hi = _fast_quantiles_u8(best_ch[iy1:iy2, ix1:ix2], 0.03, 0.97)
    interp = cv2.INTER_AREA if (h > IMG_H or w > IMG_W) else cv2.INTER_CUBIC
    p = cv2.resize(best_ch, (IMG_W, IMG_H), interpolation=interp)
    if hi - lo > 8.0:
        p = np.clip((p.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    return p


def _grid_patches(planes, spans):
    """Reuse column histograms across the overlapping hypotheses of one band."""
    if not spans:
        return []
    h, w = planes[0].shape
    if len(spans) < 48 or w > 2048 or h * w > 512_000:
        return [_slot_channels_to_drum_patch(*(p[:, a:b] for p in planes)) for a, b in spans]

    # A slot's percentile window has the same vertical extent for every
    # horizontal hypothesis. Prefix sums avoid rescanning shared pixels.
    start, end = np.asarray(spans).T
    widths = end - start
    columns = np.arange(w, dtype=np.int32) * 256
    def limits(plane, y0, y1, x0, x1, low, high):
        left = start + (widths * x0).astype(int)
        right = np.maximum(left + 2, start + (widths * x1).astype(int))
        y0, y1 = int(y0*h), max(int(y0*h)+2, int(y1*h))
        codes = plane[y0:y1] + columns
        hist = np.bincount(codes.ravel(), minlength=w*256).reshape(w, 256)
        prefix = np.zeros((w+1, 256), np.int32)
        np.cumsum(hist, axis=0, out=prefix[1:])
        cdf = prefix[right] - prefix[left]
        np.cumsum(cdf, axis=1, out=cdf)
        size = ((right-left) * (y1-y0))[:, None]
        return (cdf < low*size).sum(1), (cdf < high*size).sum(1)

    ranges = []
    for p in planes:
        lo, hi = limits(p, .14, .86, .16, .84, .05, .95)
        ranges.append(hi-lo)
    choice = np.argmax(ranges, axis=0)
    levels = [limits(p, .12, .88, .12, .88, .03, .97) for p in planes]
    lo, hi = np.asarray(levels)[choice, :, np.arange(len(spans))].T
    span = hi-lo
    lut = np.arange(256, dtype=np.float32)
    tables = np.clip((lut - lo[:, None].astype(np.float32)) *
                     (255. / np.maximum(span, 1))[:, None].astype(np.float32), 0, 255).astype(np.uint8)
    patches = []
    for i, (a, b) in enumerate(spans):
        interp = cv2.INTER_AREA if (h > IMG_H or b-a > IMG_W) else cv2.INTER_CUBIC
        p = cv2.resize(planes[choice[i]][:, a:b], (IMG_W, IMG_H), interpolation=interp)
        patches.append(cv2.LUT(p, tables[i]) if span[i] > 8 else p)
    return patches


def _slot_to_drum_patch(slot_bgr):
    """Convert a single BGR/gray drum slot to a (48, 32) contrast-normalized patch."""
    if slot_bgr.ndim == 2:
        return _slot_channels_to_drum_patch(slot_bgr, None, None)
    gray = cv2.cvtColor(slot_bgr, cv2.COLOR_BGR2GRAY)
    return _slot_channels_to_drum_patch(gray, slot_bgr[:, :, 1], slot_bgr[:, :, 0])


def _slot_redness(slot_bgr):
    """Measure how strongly red a wheel slot is (red ink on white or white ink on red)."""
    if slot_bgr.ndim != 3 or slot_bgr.shape[2] != 3:
        return 0.0
    h, w = slot_bgr.shape[:2]
    inner = slot_bgr[
        int(0.12 * h):max(int(0.12 * h) + 2, int(0.88 * h)),
        int(0.12 * w):max(int(0.12 * w) + 2, int(0.88 * w)),
    ]
    b = inner[:, :, 0].astype(np.float32)
    g = inner[:, :, 1].astype(np.float32)
    r = inner[:, :, 2].astype(np.float32)
    red_excess = r - np.maximum(g, b)
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    return float(((red_excess > 24.0) & (sat > 55.0)).mean())


def _ink_variants(slot):
    """Isolate coloured strokes from shadows and dark housing in a weak slot."""
    b, g, r = cv2.split(slot.astype(np.float32))
    ink = r - np.maximum(g,b)
    base, top = np.percentile(ink, (35, 96))
    if top - base < 10 or top <= 12:
        return []
    mask = (ink > (base+top)/2).astype(np.uint8)
    h,w = mask.shape
    # Locate the main glyph. Disconnected edge specks and punctuation do
    # not define its height or width.
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) <= 1:
        return []
    x,y,gw,gh,area = max(stats[1:],key=lambda z:z[4])
    if not (.12*w <= gw <= .85*w and gh >= .35*h and area > .04*w*h):
        return []
    plane = np.clip((top - ink) * (255. / (top - base)), 0, 255).astype(np.uint8)
    # Preserve the full vertical context, including partial neighbouring digits.
    patches = []
    for span in (max(gw*1.4, gh*.55), max(gw*1.8,gh*.7)):
        for dx in (-.08, 0, .08):
            center = x + gw/2 + span*dx
            crop = cv2.getRectSubPix(plane, (max(4,round(span)),h), (center,(h-1)/2))
            patches.append(_slot_to_drum_patch(crop))
    return patches


def _grid_evidence(gray, grids):
    """Score how well adjacent drum cells repeat at the proposed pitch.

    Column contrast peaks within glyphs, while divider ribs have little
    vertical texture. Correlate the high-pass trace at a one-cell lag and
    measure how consistently it falls at each cut.
    """
    trace = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1)).mean(axis=0)
    trace = cv2.GaussianBlur(trace[None], (0, 0), max(.6, len(gray)*.035))[0]
    trace -= cv2.GaussianBlur(trace[None], (0, 0), max(2., len(gray)*.45))[0]
    trace = np.clip(trace / max(1., trace.std()), -2, 2)
    result = {}
    for n, left, right in grids:
        pitch = (right - left) / n
        step = int(round(pitch))
        a, b = trace[left:right-step], trace[left+step:right]
        repeat = float(a @ b) / max(1., float(np.linalg.norm(a)*np.linalg.norm(b)))
        cuts = np.rint(left + pitch*np.arange(1, n)).astype(int)
        result[n,left,right] = .5 * repeat - .15 * float(trace[cuts].mean())
    return result


def _leading_margin(band):
    """Find upright strokes repeating up to the fractional end of the window.

    A locator can include an adjacent caption. Never trim the right end or
    assume the number of strokes is the number of wheels.
    """
    h, w = band.shape[:2]
    green = band[:, :, 1]
    light = cv2.GaussianBlur(green, (0, 0), max(1., .13*h))
    for plane in (cv2.subtract(light, green), cv2.subtract(green, light)):
        _, ink = cv2.threshold(plane, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        parts = cv2.connectedComponentsWithStats(ink)[2][1:]
        centers = sorted(x + a*.5 for x, y, a, b, area in parts
                         if b > .35*h and .04*h < a < .89*h and area > .025*h*h
                         and abs(y+b*.5 - h*.5) < .22*h)
        if len(centers) < 4:
            continue
        gaps = np.diff(centers)
        step = np.median(gaps)
        if not .25*h <= step <= 1.55*h:
            continue
        breaks = np.flatnonzero(gaps > 1.85*step)
        run = centers[breaks[-1]+1:] if len(breaks) else centers
        if len(run) < 4 or run[-1]-run[0] < .45*w or w-run[-1] > 1.5*step:
            continue
        if np.std(np.diff(run)) < .22*step and run[0] > max(.16*w, 2*step):
            return round(run[0] - .6*step)
    return 0


def _periodic_span(band, counts):
    """Estimate drum centers from repeated strokes despite an uneven bezel.

    Clip strong reflections and remove the slow variation in contrast. Fit
    one period per wheel, with minima at the cuts and maxima inside slots.
    """
    h, w = band.shape[:2]
    gray = cv2.cvtColor(band[h//7:h-h//7], cv2.COLOR_BGR2GRAY)
    edges = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    trace = np.minimum(edges, np.percentile(edges, 94)).mean(axis=0)
    trace -= cv2.GaussianBlur(trace[None], (0,0), max(3.,h*.45))[0]
    energy = np.abs(trace).sum()
    if energy < w:
        return None
    x = np.arange(w, dtype=np.float32) + .5
    best = None
    for count in counts:
        # Search sub-cell margins on the left and right.
        trim = np.linspace(0, .8*w/count, 16, dtype=np.float32)
        left, right = np.meshgrid(trim, w-trim)
        left, right = left.reshape(-1,1), right.reshape(-1,1)
        phase = (x-left)*(2*np.pi*count/(right-left))
        scores = -(np.cos(phase) @ trace)/energy
        i = int(scores.argmax())
        if best is None or scores[i] > best[0]:
            best = (float(scores[i]), count, round(float(left[i,0])), round(float(right[i,0])))
    return best if best and best[0] >= .25 else None


def _reduce_glare(strip, radius):
    """Undo local white veiling light, using dark strokes as a reference.

    White reflections attenuate all three distances from white by the
    same factor. Bound the gain so saturated pixels cannot invent detail.
    """
    size = max(3, round(len(strip)*radius) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size,size))
    floor = cv2.erode(strip.min(axis=2), kernel)
    field = cv2.GaussianBlur(floor, (0,0), size*.4).astype(np.float32)
    gain = np.clip((255.-np.median(field))/np.maximum(24.,255.-field), 1., 3.)
    if np.percentile(gain,98) < 1.5:
        return None
    corrected = 255. - (255.-strip.astype(np.float32))*gain[:,:,None]
    return np.clip(corrected, 0, 255).astype(np.uint8)


def _relative_redness(band, boxes):
    """Estimate the red ink coverage relative to the illuminant of the strip."""
    b, g, r = cv2.split(band.astype(np.float32))
    # Chroma ratios handle faded ink and underexposure. The integer end of
    # the display provides the neutral reference under coloured illumination.
    chroma = (r - np.maximum(g, b)) / (r + g + b + 48.)
    samples = []
    for left, _, right, _ in boxes:
        pad = round(.2 * (right-left))
        samples.append(chroma[:, left+pad:right-pad])
    neutral = np.hstack(samples[:max(1,len(samples)//3)])
    median = float(np.median(neutral))
    cut = max(.025, median + max(.035, 3 * float(np.median(np.abs(neutral - median)))))
    return np.array([float((s > cut).mean()) for s in samples])


def _colour_boundary(coverage):
    """Locate a single step in red coverage, allowing for different stroke areas."""
    candidates = []
    for split in range(1, len(coverage)):
        left, right = coverage[:split], coverage[split:]
        separation = right.mean() - left.mean()
        if separation < .10 or right.min() <= left.max():
            continue
        scatter = np.hypot(left.std(), right.std())
        if separation >= 2 * scatter:
            candidates.append((split * len(right) * separation**2, len(right)))
    return max(candidates)[1] if candidates else None


def _reflectance_boundary(band, boxes):
    """A white veil scales distances to white equally across RGB channels.

    Estimate the colour step over two interior apertures. Avoid clipped
    highlights and the outer ribs. A coloured surround is not a suffix.
    """
    b, g, r = cv2.split(band.astype(np.float32))
    neutral = np.maximum(g, b)
    chroma = (r - neutral) / np.maximum(255. - neutral, 32.)
    strengths = []
    for margin in (.15, .25):
        dy = int(margin * len(band))
        peaks = []
        for left, _, right, _ in boxes:
            dx = int(margin * (right - left))
            pixels = chroma[dy:len(band)-dy, left+dx:right-dx].ravel()
            rank = int(.93 * (len(pixels)-1))
            peaks.append(np.partition(pixels, rank)[rank])
        split = _colour_boundary(np.asarray(peaks))
        if not split or min(peaks[-split:]) < .14:
            return None
        strengths.append(split)
    return strengths[0] if strengths[0] == strengths[1] else None


def _ink_boundary(band, boxes):
    """Find a colour step independent of the width of the printed digits.

    A narrow stroke can have little total red area. Require agreement on
    both excess intensity and normalized chroma, away from the frame.
    """
    b, g, r = cv2.split(band.astype(np.float32))
    excess = r - np.maximum(g, b)
    chroma = excess / (r + g + b + 48.)
    pad = len(band) // 4
    peaks = []
    for left, _, right, _ in boxes:
        dx = (right - left) // 4
        center = np.s_[pad:len(band)-pad, left+dx:right-dx]
        peaks.append((np.percentile(excess[center], 95), np.percentile(chroma[center], 97)))
    strength, colour = np.asarray(peaks).T
    # Reject marginal differences attributable to illumination / sensor noise.
    split = _colour_boundary(strength / 180.)
    if (split and min(strength[-split:]) > 12
            and colour[-split:].min() > colour[:-split].max()
            and colour[-split:].mean() - colour[:-split].mean() > .06):
        return split
    return None


def _edge_patches(band, left, right, *, chromatic=False):
    """Tighter horizontal apertures suppress frame rails and side graduations.

    Keep the entire drum height so two partial digits remain visible.
    """
    pitch = right - left
    x0 = max(0, left - round(.25 * pitch))
    x1 = min(band.shape[1], right + round(.25 * pitch))
    src = band[:, x0:x1]
    h, w = src.shape[:2]
    patches = []
    if chromatic:
        _, green, red = cv2.split(src.astype(np.float32))
        ink = red-green
        if np.ptp(ink) < 12:
            return []
        planes = [cv2.normalize(p, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                  for p in (ink, ink / (red+green+32.))]
    else:
        planes = (src[:, :, 1], cv2.cvtColor(src, cv2.COLOR_BGR2GRAY))
    for plane in planes:
        for width in (.48, .64, .80):
            for pos in (.28, .38, .5, .62, .72):
                roi = cv2.getRectSubPix(plane, (max(4, round(w*width)), h),
                                       (w * pos, (h-1) * .5))
                patches.append(_slot_to_drum_patch(roi))
    return patches


def _edge_vote(votes, transition):
    """Require consistent evidence from multiple alignments and both planes."""
    top = np.vstack([plane[np.argsort(plane.max(axis=1))[-2:]]
                     for plane in np.split(votes, 2)])
    digit = int(top[0].argmax())
    if digit == 10 or not np.all(top.argmax(axis=1) == digit):
        return None
    if top[:,digit].mean() < (.9 if transition else .84):
        return None
    return top.mean(axis=0)


def _split_ink(slot):
    """Detect two substantial, vertically separated glyphs on one red drum.

    Work in the untrimmed window: optimizing the band for the stationary
    wheels can hide the bottom or top of the moving one.
    """
    h, w = slot.shape[:2]
    b, g, r = cv2.split(slot.astype(np.float32))
    colour = (r - np.maximum(g, b)) / (r + g + b + 48.)
    low, high = np.percentile(colour, (10, 92))
    if high - low < .05 or high <= 0:
        return False
    ink = (colour > (low+high)*.5).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, _, parts, _ = cv2.connectedComponentsWithStats(ink)
    pieces = [(x+w0/2, y, y+h0, area) for x,y,w0,h0,area in parts[1:]
              if .16*w < w0 and h0 >= .16*h and area >= .04*w*h]
    if len(pieces) != 2:
        return False
    (x, t, b, a), (u, y, end, c) = sorted(pieces, key=lambda p: p[1])
    return bool(abs(u-x) < .2*w and y-b > .065*h and end-t > .60*h
                and min(a,c) >= .25*max(a,c) and b < .75*h and y > .25*h)


def _upright_box(box, turns):
    """Map a normalized box back from a counterclockwise quarter turn."""
    l, t, r, b = box
    if turns == 1:
        return [round(1-b, 4), l, round(1-t, 4), r]
    return [t, round(1-r, 4), b, round(1-l, 4)]


def _map_window_boxes(result, wh, origin, angle, trim, tilt):
    """Undo the window trim and both rotations on corners before taking bounds."""
    if not (angle or trim or tilt):
        return
    size = np.asarray(wh, dtype=float)
    rotation = cv2.getRotationMatrix2D(tuple(size / 2), -tilt, 1.)
    local = cv2.getRotationMatrix2D(origin, -angle, 1.)
    def project(box):
        l, t, r, b = box
        corners = np.array([[l,t], [r,t], [r,b], [l,b]]) * size + (0,trim)
        for mat in (local, rotation):
            corners = corners @ mat[:, :2].T + mat[:, 2]
        corners = np.clip(corners / size, 0., 1.)
        return np.r_[corners.min(0), corners.max(0)].round(4).tolist()
    result["bbox"] = project(result["bbox"])
    if "digit_boxes" in result:
        result["digit_boxes"] = [project(b) for b in result["digit_boxes"]]


def _separate_dials(image, box):
    """Count similarly sized red hubs surrounded by a printed scale below the register."""
    x, y, u, v = box
    span = u - x
    zone = image[v:v+span*2, max(0,x-span//2):u+span//2]
    if zone.size == 0:
        return 0
    scale = min(1., 240. / span)
    if scale < 1.:
        zone = cv2.resize(zone, (round(zone.shape[1]*scale), max(1,round(len(zone)*scale))),
                          interpolation=cv2.INTER_AREA)
    width = span * scale
    b, g, r = cv2.split(zone.astype(np.float32))
    hubs = (r - np.maximum(b, g) > np.maximum(24., r / 3)).astype(np.uint8)
    gray = cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY)
    _, _, stats, centers = cv2.connectedComponentsWithStats(hubs)
    radii = []
    for (_, _, w, h, area), center in zip(stats[1:], centers[1:]):
        radius = math.sqrt(area / np.pi)
        if not .03*width < radius < .12*width or area < .4*w*h or max(w,h) > 2*min(w,h):
            continue
        # A plain red dot has no dark graduations outside its perimeter.
        ring = cv2.warpPolar(gray, (32, 36), tuple(center), 4*radius,
                             cv2.WARP_POLAR_LINEAR | cv2.WARP_FILL_OUTLIERS | cv2.INTER_LINEAR)
        if np.median(np.ptp(ring[:, 13:], axis=1)) > 32:
            radii.append(radius)
    return max((sum(.7*r <= s <= 1.4*r for s in radii) for r in radii), default=0)


def _uniform_ink(band, count):
    """Require a common colour distribution, including faint and narrow strokes.

    Relative ink levels cancel a uniform colour cast. A missing red-suffix
    detection alone is not evidence that all wheels use the same ink.
    """
    b, g, r = cv2.split(band.astype(np.float32))
    excess = r - np.maximum(g, b)
    levels = [np.percentile(cell, (5, 50, 95)) for cell in np.array_split(excess, count, axis=1)]
    # Use the same colour-noise allowance as the ink boundary detector.
    return bool(np.ptp(levels, axis=0).max() < 12)


def _score_reading(result):
    """Score only the final reading. Never change the detector or acceptance gates."""
    mean = result["confidence"]
    weakest = min(result["slot_confidences"])
    # Whole-string reliability cannot exceed that of its weakest digit.
    # Offset votes are correlated and refinements may use different views.
    # Retain them for diagnosis rather than counting them as independent.
    support = min(result["offset_support"])
    result["reading_evidence"] = dict(mean_digit=mean, weakest_digit=weakest,
                                      weakest_support=support)
    result["confidence"] = weakest


def _assess_layout(n, count_scores, red_scores, num_wheels, frac_wheels):
    """Separate digit recognition from evidence for the number's magnitude."""
    evidence = {
        "count_source": "configured" if num_wheels is not None else "grid",
        "fraction_source": "configured" if frac_wheels is not None else "red_suffix",
    }
    reason = None
    if num_wheels is not None and int(num_wheels) != n:
        reason = "invalid_wheel_count"
    elif num_wheels is None:
        alternatives = [score for count, score in count_scores.items() if count != n]
        # Scores are mean log digit scores with a geometry penalty. Require
        # a twofold separation over the chosen length, not a calibrated probability.
        margin = (count_scores[n] - max(alternatives)) * n if alternatives else None
        evidence["count_log_margin"] = round(margin, 4) if margin is not None else None
        if margin is None or margin < math.log(2):
            reason = "wheel_count_ambiguous"

    if frac_wheels is not None:
        frac = int(frac_wheels)
        if not 0 <= frac < n:
            return 0, evidence, "invalid_fraction_count"
    else:
        # Faded fractional wheels may look like an integer-only display.
        # Require a distinct red suffix to infer the decimal position.
        evidence["red_fractions"] = [round(x, 3) for x in red_scores]
        base_red = float(np.median(red_scores[:max(1, n - 3)]))
        frac = 0
        for red in reversed(red_scores[1:]):
            if red < max(0.14, base_red + 0.11) or frac == 3:
                break
            frac += 1
        if not frac or min(red_scores[-frac:]) - max(red_scores[:-frac]) < 0.11:
            reason = reason or "decimal_position_ambiguous"
    return frac, evidence, reason


def _trim_vertical_band(strip_bgr):
    """Trim outer top/bottom housing or header text above/below the drum row."""
    h, w = strip_bgr.shape[:2]
    if h < 18:
        return 0, h
    gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    x1, x2 = int(0.06 * w), max(int(0.06 * w) + 4, int(0.94 * w))
    row_e = gx[:, x1:x2].mean(axis=1)
    row_e = cv2.GaussianBlur(row_e.reshape(-1, 1), (1, 5), 1.0).ravel()
    peak = float(np.percentile(row_e, 90))
    if peak < 2.0:
        return int(round(0.08 * h)), max(int(round(0.08 * h)) + 8, int(round(0.92 * h)))

    active = row_e >= (0.35 * peak)
    best_y = int(np.argmax(row_e))
    y1 = best_y
    while y1 > 0 and active[y1 - 1]:
        y1 -= 1
    y2 = best_y + 1
    while y2 < h and active[y2]:
        y2 += 1

    band_h = y2 - y1
    if band_h < int(0.38 * h):
        return int(round(0.10 * h)), max(int(round(0.10 * h)) + 8, int(round(0.90 * h)))
    pad = max(1, int(round(0.05 * band_h)))
    return max(0, y1 - pad), min(h, y2 + pad)


def _straighten_window(strip_bgr, max_deg=24.0):
    """Deskew a slightly tilted counter strip and trim outer top/bottom bezel margins."""
    h, w = strip_bgr.shape[:2]
    if h < 18 or w < 60:
        return strip_bgr, 0., 0, h
    gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY)
    sc = min(1.0, 240.0 / w)
    g_s = cv2.resize(gray, (round(w*sc), max(4, round(h*sc))), interpolation=cv2.INTER_AREA)
    sh, sw = g_s.shape[:2]
    best_a, best_s = 0.0, -1.0
    cx, cy = sw * 0.5, sh * 0.5
    for ang in np.arange(-max_deg, max_deg+1):
        mat = cv2.getRotationMatrix2D((cx, cy), float(ang), 1.0)
        rot = cv2.warpAffine(g_s, mat, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # Straighten the vertical dividers and the horizontal glyph rows together.
        # Ignore filled-in corners when comparing competing angles.
        center = rot[sh//6:sh-sh//6, sw//10:sw-sw//10]
        gx = cv2.Sobel(center, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(center, cv2.CV_32F, 0, 1)
        sc_val = float(np.std(gx.mean(axis=0)) + np.std(np.abs(gy).mean(axis=1)))
        if sc_val > best_s:
            best_s = sc_val
            best_a = float(ang)
    out = strip_bgr
    if abs(best_a) >= 1.2:
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), best_a, 1.0)
        out = cv2.warpAffine(strip_bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        best_a = 0.
    oh, ow = out.shape[:2]
    if ow / max(1.0, float(oh)) >= 3.8:
        return out, best_a, 0, h
    ogray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(ogray, cv2.CV_32F, 1, 0, ksize=3))
    ogy = np.abs(cv2.Sobel(ogray, cv2.CV_32F, 0, 1, ksize=3))
    x1, x2 = int(0.08 * ow), int(0.92 * ow)
    sig = gx[:, x1:x2].mean(axis=1) - 0.15 * ogy[:, x1:x2].mean(axis=1)
    cs = np.concatenate([[0.0], np.cumsum(sig)])
    best = None
    for bh_f in (0.45, 0.55, 0.65, 0.78):
        bh = max(18, int(round(oh * bh_f)))
        if ow / float(bh) < 3.4:
            continue
        for y1 in range(0, oh - bh + 1, max(2, oh // 32)):
            s = float(cs[y1 + bh] - cs[y1]) / bh
            if best is None or s > best[0]:
                best = (s, y1, y1 + bh)
    if best is None:
        return out, best_a, 0, h
    _, y1, y2 = best
    pad = max(2, int(0.06 * (y2 - y1)))
    return out, best_a, max(0, y1 - pad), min(oh, y2 + pad)


def _deskew_and_trim_strip(strip_bgr, max_deg=24.0):
    window, _, top, bottom = _straighten_window(strip_bgr, max_deg)
    return window[top:bottom]


def _locate_strip_in_full_image(image):
    """Roughly locate a horizontal mechanical drum strip inside a full meter photograph."""
    h, w = image.shape[:2]
    if w / max(1.0, float(h)) >= 2.0:
        return 0, 0, w, h

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gx = np.abs(cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
    igx = cv2.integral(gx)
    igy = cv2.integral(gy)

    def box_mean(integ, x1, y1, x2, y2):
        area = max(1, (x2 - x1) * (y2 - y1))
        return float(integ[y2, x2] - integ[y1, x2] - integ[y2, x1] + integ[y1, x1]) / area

    best = None
    for bh_frac in (0.08, 0.12, 0.16, 0.22):
        bh = max(18, int(round(bh_frac * h)))
        for aspect in (3.5, 5.0, 6.5):
            bw = int(round(bh * aspect))
            if bw > int(0.92 * w) or bw < int(0.22 * w):
                continue
            step_y = max(4, bh // 4)
            step_x = max(6, bw // 8)
            for y1 in range(int(0.08 * h), max(int(0.08 * h) + 1, int(0.75 * h) - bh), step_y):
                y2 = y1 + bh
                for x1 in range(int(0.04 * w), max(int(0.04 * w) + 1, int(0.96 * w) - bw), step_x):
                    x2 = x1 + bw
                    mx = box_mean(igx, x1, y1, x2, y2)
                    my = box_mean(igy, x1, y1, x2, y2)
                    cx_pen = 1.0 - 0.25 * abs((x1 + x2) * 0.5 - 0.5 * w) / (0.5 * w)
                    score = (mx - 0.25 * my) * cx_pen
                    if best is None or score > best[0]:
                        best = (score, x1, y1, x2, y2)
    if best is not None:
        return best[1], best[2], best[3], best[4]
    return 0, 0, w, h


def _trim_horizontal_span(band_bgr):
    """Estimate tight horizontal [x1, x2] covering the digit wheel slots inside a trimmed band."""
    h, w = band_bgr.shape[:2]
    gray = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    col_e = gy[int(0.15 * h):max(int(0.15 * h) + 2, int(0.85 * h)), :].mean(axis=0)
    col_rng = np.percentile(gray, 92, axis=0) - np.percentile(gray, 8, axis=0)
    sig = 0.55 * (col_e / max(1e-6, float(np.percentile(col_e, 92)))) + 0.45 * (col_rng / max(1e-6, float(np.percentile(col_rng, 92))))
    sig = cv2.GaussianBlur(sig.reshape(1, -1), (1, max(3, int(round(h * 0.25)) | 1)), 1.0).ravel()

    xs = np.where(sig >= 0.24)[0]
    if len(xs) < max(16, int(0.40 * w)):
        return int(round(0.02 * w)), max(int(round(0.02 * w)) + 8, int(round(0.98 * w)))
    x1 = max(0, int(xs[0]) - max(1, int(round(0.06 * h))))
    x2 = min(w, int(xs[-1]) + 1 + max(1, int(round(0.06 * h))))
    if x2 - x1 < int(0.50 * w):
        return int(round(0.02 * w)), max(int(round(0.02 * w)) + 8, int(round(0.98 * w)))
    return x1, x2


class RollingCounterReader:
    """Reader for mechanical rolling-digit counters (water/gas/electric/hour meters)."""

    def __init__(self, model_path=None, *, locator_path=None, root=None, gpu=True, min_slot_conf=0.35, min_mean_conf=0.55,
                 transition_prob=0.30, strict_transition=True, num_wheels=None, frac_wheels=None):
        if model_path is not None:
            self.model_path = Path(model_path)
        elif root is not None:
            self.model_path = Path(root) / "models" / "rolling_digit_drum.torchscript"
        else:
            self.model_path = DEFAULT_MODEL_PATH
        if locator_path is not None:
            self.locator_path = Path(locator_path)
        elif root is not None:
            self.locator_path = Path(root) / "models" / "rolling_strip_locator.pt"
        else:
            self.locator_path = DEFAULT_LOCATOR_PATH
        self.gpu = bool(gpu and torch.cuda.is_available())
        self.device = torch.device("cuda" if self.gpu else "cpu")
        self.min_slot_conf = float(min_slot_conf)
        self.min_mean_conf = float(min_mean_conf)
        self.transition_prob = float(transition_prob)
        self.strict_transition = bool(strict_transition)
        self.default_num_wheels = num_wheels
        self.default_frac_wheels = frac_wheels
        self._model = None
        self._locator = None
        self._locator_tried = False
        self._joint_locator = False

    def _load(self):
        if self._model is None:
            if not self.model_path.exists():
                raise FileNotFoundError(f"Rolling digit model not found: {self.model_path}")
            buf = io.BytesIO(self.model_path.read_bytes())
            self._model = torch.jit.load(buf, map_location=self.device).eval()
        return self._model

    def _load_locator(self):
        if not self._locator_tried:
            self._locator_tried = True
            if self.locator_path.is_file():
                from .inference_yolo import YOLO
                self._locator = YOLO(str(self.locator_path))
                self._joint_locator = self._locator.names == {
                    0: "counter_strip", **{i+1: str(i) for i in range(10)}}
        return self._locator

    def _locate_strip_yolo(self, image):
        """Detect mechanical counter strip inside a full uncropped water-meter photo."""
        locator = self._load_locator()
        if locator is None:
            return None
        dev = 0 if self.gpu else "cpu"
        preds = locator.predict(image, imgsz=480, conf=0.25, device=dev, verbose=False,
                                iou=.7, agnostic_nms=False,
                                classes=[0] if self._joint_locator else None)
        if not preds or preds[0].boxes is None or len(preds[0].boxes) == 0:
            return None
        boxes = preds[0].boxes
        best_i = int(boxes.conf.argmax().item())
        x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[best_i].cpu().numpy().tolist()]
        conf = float(boxes.conf[best_i].item())
        h, w = image.shape[:2]
        bw, bh = x2 - x1, y2 - y1
        if bw < 28 or bh < 12 or bw / max(1.0, bh) < 1.2:
            return None
        px1 = max(0, int(round(x1)))
        px2 = min(w, int(round(x2)))
        py1 = max(0, int(round(y1)))
        py2 = min(h, int(round(y2)))
        return px1, py1, px2, py2, conf

    def warmup(self):
        model = self._load()
        dummy = torch.zeros(16, 1, IMG_H, IMG_W, device=self.device)
        with torch.inference_mode():
            for _ in range(3):
                _ = model(dummy)
        loc = self._load_locator()
        if loc is not None:
            loc.predict(np.zeros((480, 480, 3), dtype=np.uint8), imgsz=480, conf=0.25,
                        device=0 if self.gpu else "cpu", verbose=False)
        if self.gpu:
            torch.cuda.synchronize()

    def _infer_patches(self, patches):
        """Run single batched CNN inference on a list of (48, 32) uint8 patches -> (N, 11) probs."""
        if not patches:
            return np.zeros((0, 11), dtype=np.float32)
        arr = np.stack(patches, axis=0).astype(np.float32)
        x = torch.from_numpy(arr).div_(255.0).sub_(0.5).div_(0.5).unsqueeze(1).to(self.device)
        model = self._load()
        with torch.inference_mode():
            probs = torch.softmax(model(x), dim=1).cpu().numpy()
        return probs

    def classify_slot(self, slot_img):
        """Classify a single drum slot crop into 0..9 or 'transition'."""
        patch = _slot_to_drum_patch(slot_img)
        probs = self._infer_patches([patch])[0]
        cls = int(np.argmax(probs))
        p_trans = float(probs[10])
        is_trans = (cls == 10 and p_trans >= self.transition_prob) or (p_trans >= max(0.55, self.transition_prob))
        if is_trans:
            return {"label": "?", "is_transition": True, "confidence": p_trans, "p_transition": p_trans, "probs": probs}
        digit_cls = int(np.argmax(probs[:10]))
        return {
            "label": str(digit_cls),
            "is_transition": False,
            "confidence": float(probs[digit_cls]),
            "p_transition": p_trans,
            "probs": probs,
        }

    def read_frame(self, image, kind="rolling_digits", *, num_wheels=None, frac_wheels=None, roi_bbox=None, strict_transition=None):
        """Read a mechanical rolling-digit counter strip or full meter image (BGR ndarray)."""
        if num_wheels is None:
            num_wheels = self.default_num_wheels
        if frac_wheels is None:
            frac_wheels = self.default_frac_wheels
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 16:
            return {
                "kind": "rolling_digits",
                "instrument_type": "rolling_counter",
                "status": "unreadable",
                "display_state": "invalid_image",
                "value": None,
                "text": None,
                "unit": None,
                "confidence": 0.0,
                "reason": "invalid_image",
                "read_path": "rolling_drum_cnn",
                "alarm": None,
                "acceptance_passed": False,
            }

        strict = self.strict_transition if strict_transition is None else bool(strict_transition)
        img_h, img_w = image.shape[:2]
        loc_source = "tight_crop"
        turns = 0
        tilt = angle = trim = 0
        aligned = None
        if roi_bbox is not None and len(roi_bbox) == 4:
            rx1, ry1, rx2, ry2 = [int(round(v)) for v in roi_bbox]
            rx1, ry1 = max(0, rx1), max(0, ry1)
            rx2, ry2 = min(img_w, max(rx1 + 16, rx2)), min(img_h, max(ry1 + 12, ry2))
            loc_source = "roi_bbox"
        elif img_w / max(1.0, float(img_h)) < 2.0:
            yolo_hit = self._locate_strip_yolo(image)
            if yolo_hit is None and self._locator is not None:
                # A sideways camera can defeat the horizontal strip detector.
                # Prefer the orientation with a distinct fractional end.
                proposals = []
                for k in (1, 3):
                    rotated = np.ascontiguousarray(np.rot90(image, k))
                    hit = self._locate_strip_yolo(rotated)
                    if hit is None:
                        continue
                    x, y, u, v, conf = hit
                    if conf < .5 or u-x < 1.5*(v-y):
                        continue
                    crop = rotated[y:v, x:u]
                    side = max(1, (u-x)//4)
                    bias = _slot_redness(crop[:, -side:]) - _slot_redness(crop[:, :side])
                    proposals.append((conf + bias, k, hit))
                if proposals:
                    _, turns, yolo_hit = max(proposals)
                    image = np.rot90(image, turns)
                    img_h, img_w = image.shape[:2]
                else:
                    # The local deskewer covers +/-24 degrees around a detected
                    # horizontal row. Fill the diagonal gaps only on a miss.
                    for deg in (-45, 45):
                        m = cv2.getRotationMatrix2D((img_w/2, img_h/2), deg, 1.)
                        view = cv2.warpAffine(image, m, (img_w, img_h), borderMode=cv2.BORDER_REPLICATE)
                        hit = self._locate_strip_yolo(view)
                        if hit and hit[2]-hit[0] >= 2*(hit[3]-hit[1]):
                            x, y, u, v, _ = hit
                            proposal = _straighten_window(view[y:v, x:u])
                            spacing = _periodic_span(proposal[0], range(3, min(12, (u-x)//8)+1))
                            if spacing and spacing[0] >= .5:
                                tilt, image, yolo_hit, aligned = deg, view, hit, proposal
                                break
            if yolo_hit is not None:
                rx1, ry1, rx2, ry2, _ = yolo_hit
                loc_source = "yolo11n_strip"
            else:
                rx1, ry1, rx2, ry2 = _locate_strip_in_full_image(image)
                loc_source = "sobel_fallback"
        else:
            rx1, ry1, rx2, ry2 = 0, 0, img_w, img_h

        raw = strip = image[ry1:ry2, rx1:rx2]
        if self._joint_locator and loc_source == "yolo11n_strip":
            row = self._read_detected_row(image, (rx1, ry1, rx2, ry2), num_wheels, frac_wheels, strict)
            if row is not None:
                return self._project_result(row, (img_w, img_h), (0., 0.), 0., 0, tilt, turns)
            if not (turns or tilt):
                # A sideways instrument may contain horizontal lettering.
                # Prefer a complete row of wheels to a window without digits.
                for k in (1, 3):
                    view = np.ascontiguousarray(np.rot90(image, k))
                    hit = self._locate_strip_yolo(view)
                    if hit:
                        row = self._read_detected_row(view, hit[:4], num_wheels, frac_wheels, strict)
                        if row is not None:
                            return self._project_result(row, (img_h, img_w), (0., 0.), 0., 0, 0, k)
        if loc_source == "yolo11n_strip":
            window, angle, trim, bottom = aligned or _straighten_window(raw)
            strip = window[trim:bottom]
        result = self._read_strip(strip, rx1, ry1, img_w, img_h, num_wheels, frac_wheels, strict)
        # Bezel texture can generate a second pitch. Re-estimate on the
        # active band only if all glyphs are legible and the count is in doubt.
        if (result.get("reason") == "wheel_count_ambiguous" and num_wheels is None
                and not result["transition_indices"] and min(result["slot_confidences"]) >= .75):
            # Keep the entire horizontal span so the first estimate cannot
            # silently exclude an extra wheel from its own cross-check.
            t, b = [round(result["bbox"][i]*img_h) for i in (1, 3)]
            if 14 <= b-t <= .75 * strip.shape[0]:
                active = strip[t-ry1:b-ry1]
                check = self._read_strip(active, rx1, t, img_w, img_h, None, frac_wheels, strict)
                if check["status"] == "candidate" and result["digits"] == check["digits"]:
                    check["layout_evidence"]["count_source"] = "grid_and_active_band"
                    result = check
        if loc_source == "yolo11n_strip" and result.get("digits"):
            transitions = result["transition_indices"]
            if not transitions:
                result = self._verify_span(strip, rx1, ry1, img_w, img_h, num_wheels, frac_wheels,
                                           strict, result)
                result = self._verify_glare(strip, rx1, ry1, img_w, img_h, num_wheels, frac_wheels,
                                            strict, result)
                check = self._check_pitch(window, image, rx1, ry1, num_wheels, frac_wheels, strict, result)
                if check is not None:
                    result, trim = check, 0
            elif (angle and len(transitions) == 1 and 0 < transitions[0] < result["num_wheels"]-1
                  and result["slot_confidences"][transitions[0]] < .8):
                # Interpolation can blend narrow interior strokes. Verify a
                # suspected carry on the unwarped image, keeping both end drums.
                check = self._read_strip(raw, rx1, ry1, img_w, img_h, num_wheels, frac_wheels, strict)
                if (check["status"] == "candidate" and not check["transition_indices"]
                        and check["num_wheels"] == result["num_wheels"]
                        and check["frac_wheels"] == result["frac_wheels"]
                        and min(check["slot_confidences"]) >= .8
                        and all(a in ("?", b) for a,b in zip(result["digits"], check["digits"]))):
                    result, angle, trim = check, 0., 0
                    result["layout_evidence"]["native_window"] = True
        if result.get("status") == "candidate" and result.get("offset_support"):
            _score_reading(result)
        center = ((rx1+rx2)/2, (ry1+ry2)/2)
        return self._project_result(result, (img_w, img_h), center, angle, trim, tilt, turns)

    @staticmethod
    def _project_result(result, size, center, angle, trim, tilt, turns):
        _map_window_boxes(result, size, center, angle, trim, tilt)
        if tilt:
            result["rotation_ccw"] = tilt % 360
        if turns:
            result["rotation_ccw"] = turns * 90
            result["bbox"] = _upright_box(result["bbox"], turns)
            if "digit_boxes" in result:
                result["digit_boxes"] = [_upright_box(b, turns) for b in result["digit_boxes"]]
        return result

    def _read_detected_row(self, image, window, wheels, fraction, strict):
        """Use measured centers, including non-uniform gaps, instead of a guessed grid."""
        from .rolling_row import detect_row, wheel_tiles

        row = detect_row(self._locator, image, window, 0 if self.gpu else "cpu")
        if row is None:
            return None
        boxes, scores, _, _, _ = row
        n = len(boxes)
        if wheels is not None and int(wheels) != n:
            return None
        tiles = wheel_tiles(image, row)
        votes = self._infer_patches([_slot_to_drum_patch(t) for t in tiles]).reshape(n, 2, 11)
        probs = votes.mean(axis=1)
        # The detector learns digits only. Let it contribute proportionally
        # to the evidence at each position, never outvote a detected carry.
        fused = (probs[:, :10] + scores) / (1. + scores.sum(axis=1, keepdims=True))
        split = _split_ink(tiles[-1])
        moving = probs[:, 10] >= self.transition_prob
        moving[-1] |= split
        transitions = np.flatnonzero(moving).tolist()
        digits = ["?" if m else str(d) for m, d in zip(moving, fused.argmax(axis=1))]
        confs = np.where(moving, probs[:, 10], fused.max(axis=1)).tolist()
        band = np.hstack(tiles[::2])
        spans = [(32*i, 0, 32*(i+1), 48) for i in range(n)]
        redness = [_slot_redness(t) for t in tiles[::2]] if fraction is None else []
        h, w = image.shape[:2]
        scale = np.array([w, h, w, h])
        rect = np.array(window)
        rect[:2] = np.minimum(rect[:2], np.floor(boxes[:, :2].min(axis=0)))
        rect[2:] = np.maximum(rect[2:], np.ceil(boxes[:, 2:].max(axis=0)))
        rect = (rect / scale).clip(0, 1).round(4).tolist()
        normalized = (boxes / scale).clip(0, 1).round(4).tolist()
        result = self._format_row(digits, confs, transitions, [], split, band, spans, redness,
                                  {}, n, fraction, strict, rect, normalized)
        evidence = result["layout_evidence"]
        evidence["count_source"] = "detected_centers" if wheels is None else "configured"
        result["read_path"] = "rolling_detected_row"
        if (result.get("reason") == "decimal_position_ambiguous" and fraction is None and not result["frac_wheels"]
                and _uniform_ink(band, n)):
            dials = _separate_dials(image, window)
            if dials >= 3:
                evidence.update(fraction_source="separate_subdials", subdial_count=dials)
                result.update(status="candidate", value=float(result["text"]), integer_text=result["text"],
                              display_state="ok", reason=None, reading_scope="integer_register")
                result.pop("review_required", None)
        if result["status"] == "candidate":
            result["confidence"] = min(result["slot_confidences"])
        return result

    def _check_pitch(self, window, image, x, y, wheels, fraction, strict, prior):
        """Verify a disputed grid on the full aperture and the active glyph band."""
        h, w = window.shape[:2]
        height, width = image.shape[:2]
        dials = 0
        if prior["display_state"] == "layout_ambiguous":
            # A neutral row alone does not establish a decimal position.
            # Look for separate analogue scales before attempting an integer.
            if (fraction is not None or prior["frac_wheels"]
                    or prior["reason"] not in ("decimal_position_ambiguous", "wheel_count_ambiguous")):
                return None
            dials = _separate_dials(image, (x, y, x+w, y+h))
            if dials < 3:
                return None
        elif (prior["status"] != "candidate" or wheels is not None
              or min(prior["slot_confidences"][0], prior["slot_confidences"][-1]) >= .8):
            return None
        top, bottom = _trim_vertical_band(window)
        if top == 0 and bottom == h:
            top, bottom = h//10, h-h//10
        if bottom-top < 14 or (top == 0 and bottom == h):
            return None
        counts = [wheels] if wheels is not None else range(3, min(12, w//8)+1)
        fit = _periodic_span(window, counts)
        inner = _periodic_span(window[top:bottom], counts)
        if not fit or not inner or fit[1] != inner[1]:
            return None
        strength, n, left, right = fit
        if min(strength, inner[0]) < .5 or max(abs(left-inner[2]), abs(right-inner[3])) > .15*w/n:
            return None
        # Do not infer a shorter string from a periodic fragment of the window.
        if any((w-r+l)*n >= r-l for _,_,l,r in (fit,inner)):
            return None
        if dials and not _uniform_ink(window[top:bottom, left:right], n):
            return None
        reads = [self._read_strip(window[t:b,l:r], x+l, y+t, width, height, n, fraction, strict)
                 for t,b,(_,_,l,r) in ((0,h,fit), (top,bottom,inner))]
        if any(not p.get("digits") or p["transition_indices"] or min(p["slot_confidences"]) < .8
               for p in reads) or reads[0]["text"] != reads[1]["text"]:
            return None
        result = reads[0]
        evidence = result["layout_evidence"]
        if not dials:
            # A bezel may masquerade as an extra edge digit. Never discard
            # an established digit, move the decimal, or change the interior.
            if not all(p["status"] == "candidate" for p in reads):
                return None
            old = prior["text"]
            if not (len(old) == len(result["text"])+1 and
                    ((old[1:] == result["text"] and prior["slot_confidences"][0] < .8)
                     or (old[:-1] == result["text"] and prior["slot_confidences"][-1] < .8))):
                return None
        else:
            if any(p.get("reason") != "decimal_position_ambiguous" or p["frac_wheels"] for p in reads):
                return None
            evidence.update(fraction_source="separate_subdials", subdial_count=dials)
            result.update(status="candidate", value=float(result["text"]), integer_text=result["text"],
                          display_state="ok", reason=None, reading_scope="integer_register")
            result.pop("review_required", None)
        if wheels is None:
            evidence["count_source"] = "periodic_grid"
        evidence["periodic_support"] = round(strength, 3)
        return result

    def _verify_glare(self, strip, x0, y0, width, height, wheels, fraction, strict, prior):
        """Check a weak glyph or colour boundary under two illumination scales."""
        unresolved = prior.get("reason") == "decimal_position_ambiguous"
        if not unresolved and (prior["status"] != "candidate" or (
                min(prior["slot_confidences"]) >= .8
                and prior["layout_evidence"]["fraction_source"] != "relative_red_suffix")):
            return prior
        first = None
        for radius in (.16,.25):
            view = _reduce_glare(strip, radius)
            if view is None:
                return prior
            check = self._read_strip(view, x0, y0, width, height, wheels, fraction, strict)
            if (check["status"] != "candidate" or check["num_wheels"] != prior["num_wheels"]
                    or check["text"] == prior["text"] or check["transition_indices"]):
                return prior
            if first is not None and check["text"] != first["text"]:
                return prior
            changed = [i for i,(a,b) in enumerate(zip(check["digits"],prior["digits"])) if a != b]
            if changed and (len(changed)>1 or prior["slot_confidences"][changed[0]] >= .8
                            or unresolved or check["frac_wheels"] != prior["frac_wheels"]):
                return prior
            if not unresolved and check["confidence"] <= prior["confidence"]:
                return prior
            relative = check["layout_evidence"].get("relative_red_fractions")
            if relative and _colour_boundary(np.asarray(relative)) not in (None,check["frac_wheels"]):
                return prior
            first = check
        first["layout_evidence"]["glare_consensus"] = True
        return first

    def _verify_span(self, strip, x0, y0, width, height, wheels, fraction, strict, prior):
        """Recheck ambiguous layouts or weak strokes against the optical pitch."""
        info = prior["layout_evidence"]
        relative = info.get("relative_red_fractions")
        alternative = _colour_boundary(np.asarray(relative)) if relative else None
        disputed = alternative is not None and alternative != prior["frac_wheels"]
        ambiguous = prior.get("display_state") == "layout_ambiguous"
        if not ambiguous and (prior["status"] != "candidate" or
                              (min(prior["slot_confidences"]) >= .9 and not disputed)):
            return prior
        top, base = [round(height*prior["bbox"][i])-y0 for i in (1,3)]
        n = prior["num_wheels"]
        counts = [n]
        if wheels is None and prior.get("reason") == "wheel_count_ambiguous" and n < 12:
            counts.append(n+1)
        if wheels is None and prior["slot_confidences"][0] < .8:
            margin = _leading_margin(strip[top:base])
            if margin:
                check = self._read_strip(strip[:, margin:], x0+margin, y0, width, height,
                                         None, fraction, strict)
                # Only discard a prefix when all retained digits agree
                # and the new grid has stronger support at its weakest slot.
                if (check["status"] == "candidate" and check["num_wheels"] < n
                        and max(prior["slot_confidences"][:-check["num_wheels"]]) < .9
                        and prior["digits"][-check["num_wheels"]:] == check["digits"]
                        and check["confidence"] > prior["confidence"]
                        and min(check["slot_confidences"]) > min(prior["slot_confidences"])
                        and (ambiguous or check["frac_wheels"] == prior["frac_wheels"])):
                    check["layout_evidence"]["count_source"] = "regular_stroke_run"
                    return check
        fit = _periodic_span(strip[top:base], counts)
        if not fit:
            return prior
        strength, count, l, r = fit
        if l == 0 and r == strip.shape[1]:
            return prior
        def read(t,b):
            return self._read_strip(strip[t:b,l:r], x0+l, y0+t, width, height, wheels, fraction, strict)
        full = read(0,len(strip))
        if full.get("num_wheels") != count or full.get("transition_indices"):
            return prior
        if full["status"] != "candidate" and full.get("reason") != "decimal_position_ambiguous":
            return prior
        if not ambiguous:
            if full["confidence"] <= prior["confidence"] or full["text"] == prior["text"]:
                return prior
            if full["frac_wheels"] != prior["frac_wheels"] and full["frac_wheels"] != alternative:
                return prior
        inner = read(top,base) if (top,base) != (0,len(strip)) else full
        if inner["status"] != "candidate" or inner["digits"] != full["digits"]:
            return prior
        if full["status"] == "candidate" and inner["text"] != full["text"]:
            return prior
        if not ambiguous and any(a != b and c >= min(p,q) for a,b,c,p,q in zip(
                prior["digits"], inner["digits"], prior["slot_confidences"],
                full["slot_confidences"], inner["slot_confidences"])):
            return prior
        selected = full if full["status"] == "candidate" else inner
        selected["layout_evidence"]["periodic_support"] = round(strength, 3)
        return selected

    def _read_strip(self, strip, rx1, ry1, img_w, img_h, num_wheels, frac_wheels, strict):
        sh, sw_tot = strip.shape[:2]
        by1_auto, by2_auto = _trim_vertical_band(strip)

        # Evaluate 2-3 clean vertical band candidates + horizontal anchor refinements in ONE batched GPU pass
        y_cands = [(by1_auto, by2_auto)]
        y_std = (int(round(0.08 * sh)), max(int(round(0.08 * sh)) + 12, int(round(0.92 * sh))))
        if abs(y_std[0] - by1_auto) > 2 or abs(y_std[1] - by2_auto) > 2:
            y_cands.append(y_std)

        # Pre-compute grayscale + G/B channel views ONCE on the entire strip (avoids 300+ redundant cvtColor/split calls!)
        strip_gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        strip_g = strip[:, :, 1]
        strip_b = strip[:, :, 0]

        cand_meta = []
        all_patches = []
        seen_grids = set()
        grid_scores = {}
        for (by1, by2) in y_cands:
            if by2 - by1 < 14:
                continue
            band = strip[by1:by2, :]
            band_gray = strip_gray[by1:by2, :]
            band_g = strip_g[by1:by2, :]
            band_b = strip_b[by1:by2, :]
            bh, bw = band.shape[:2]
            bx1_0, bx2_0 = _trim_horizontal_span(band)
            base_span = bx2_0 - bx1_0
            if num_wheels is not None and int(num_wheels) >= 2:
                cand_ns = [int(num_wheels)]
            else:
                est = base_span / max(1.0, bh * 0.72)
                lo_n = max(3, min(10, int(math.floor(est)) - 2))
                hi_n = min(12, int(math.ceil(est)) + 2)
                cand_ns = list(range(lo_n, hi_n + 1))

            anchors = [(bx1_0, bx2_0)]
            if bx1_0 > int(0.03 * bw) or bx2_0 < int(0.97 * bw):
                anchors.append((int(round(0.015 * bw)), int(round(0.985 * bw))))

            grids = []
            slots = []
            for n in cand_ns:
                for ax1, ax2 in anchors:
                    sw0 = (ax2 - ax1) / float(n)
                    for dl in (-0.18, 0.0, 0.18):
                        for dr in (-0.18, 0.0, 0.18):
                            cx1 = max(0, int(round(ax1 + dl * sw0)))
                            cx2 = min(bw, int(round(ax2 + dr * sw0)))
                            if cx2 - cx1 < n * 8:
                                continue
                            # Deduplicate near-identical horizontal spans across overlapping anchors
                            gkey = (n, by1, by2, cx1 // 2, cx2 // 2)
                            if gkey in seen_grids:
                                continue
                            seen_grids.add(gkey)
                            grids.append((n,cx1,cx2))
                            sw = (cx2 - cx1) / float(n)
                            idx0 = len(all_patches) + len(slots)
                            for k in range(n):
                                sx1 = int(round(cx1 + k * sw))
                                sx2 = max(sx1 + 4, int(round(cx1 + (k + 1) * sw)))
                                slots.append((sx1, sx2))
                            cand_meta.append((idx0, n, by1, by2, cx1, cx2, sw / max(1.0, float(bh))))
            all_patches.extend(_grid_patches((band_gray, band_g, band_b), slots))
            grid_scores[by1, by2] = _grid_evidence(band_gray, grids)

        if not all_patches:
            return {
                "kind": "rolling_digits",
                "instrument_type": "rolling_counter",
                "status": "unreadable",
                "display_state": "no_slots",
                "value": None,
                "text": None,
                "unit": None,
                "confidence": 0.0,
                "reason": "no_drum_slots_detected",
                "read_path": "rolling_drum_cnn",
                "bbox": [round(rx1 / img_w, 4), round(ry1 / img_h, 4),
                         round((rx1+sw_tot) / img_w, 4), round((ry1+sh) / img_h, 4)],
                "alarm": None,
                "acceptance_passed": False,
            }

        all_probs = self._infer_patches(all_patches)
        best = None
        count_scores = {}
        for (idx0, n, by1, by2, cx1, cx2, aspect) in cand_meta:
            probs = all_probs[idx0:idx0 + n]
            # Score strictly on clean digit probs (0..9) with 0.12 floor so a genuinely half-rolled wheel
            # never distorts grid alignment, AND misaligned splits cannot game class 10 ('transition')!
            dig_p = probs[:, :10].max(axis=1)
            aspect_pen = 0.0
            if aspect < 0.45:
                aspect_pen = (0.45 - aspect) * 1.4
            elif aspect > 0.96:
                aspect_pen = (aspect - 0.96) * 1.4
            sc = float(np.mean(np.log(np.clip(dig_p, 0.12, 1.0)))) - aspect_pen
            sc += grid_scores[by1, by2][n,cx1,cx2]
            count_scores[n] = max(count_scores.get(n, -math.inf), sc)
            if best is None or sc > best[0]:
                best = (sc, n, by1, by2, cx1, cx2)

        _, n_wheels, by1, by2, cx1, cx2 = best
        band = strip[by1:by2, :]
        band_gray = strip_gray[by1:by2, :]
        band_g = strip_g[by1:by2, :]
        band_b = strip_b[by1:by2, :]
        bh, bw = band.shape[:2]
        sw = (cx2 - cx1) / float(n_wheels)

        # Stage 2: Per-slot local horizontal micro-centering (single batched GPU pass!)
        # Handles non-uniform physical divider ribs between black integer and red fractional drums.
        shifts = (-0.14, -0.07, 0.0, 0.07, 0.14)
        ref_patches = []
        rel_boxes = []
        for k in range(n_wheels):
            base_x1 = cx1 + k * sw
            base_x2 = cx1 + (k + 1) * sw
            rel_boxes.append((int(round(base_x1)), 0, int(round(base_x2)), bh))
            for sh_f in shifts:
                sx1 = max(0, int(round(base_x1 + sh_f * sw)))
                sx2 = min(bw, max(sx1 + 4, int(round(base_x2 + sh_f * sw))))
                ref_patches.append(_slot_channels_to_drum_patch(band_gray[:, sx1:sx2], band_g[:, sx1:sx2], band_b[:, sx1:sx2]))

        ref_probs = self._infer_patches(ref_patches).reshape(n_wheels, len(shifts), 11)
        center_prior = np.array([0.93, 0.98, 1.00, 0.98, 0.93], dtype=np.float32)

        digit_boxes = []
        red_scores = []
        digits = []
        slot_confs = []
        supports = []
        transition_indices = []
        split_ink = False

        for k in range(n_wheels):
            sx1, sy1, sx2, sy2 = rel_boxes[k]
            digit_boxes.append([
                round((rx1 + sx1) / img_w, 4),
                round((ry1 + by1 + sy1) / img_h, 4),
                round((rx1 + sx2) / img_w, 4),
                round((ry1 + by1 + sy2) / img_h, 4),
            ])
            if frac_wheels is None:
                red_scores.append(_slot_redness(band[:, sx1:sx2]))

            p_grid = ref_probs[k]  # (5, 11)
            p_center = p_grid[2]
            # Check center-aligned slot (and average over inner 3 shifts) BEFORE horizontal micro-centering,
            # so a genuine mid-roll transition is never hidden by shifting sideways to a neighboring wheel edge.
            p_tr_center = float(p_center[10])
            p_tr_inner = float(np.mean(p_grid[1:4, 10]))
            if p_tr_center >= self.transition_prob or p_tr_inner >= max(0.32, self.transition_prob):
                p = p_center
            else:
                best_s = int(np.argmax(p_grid[:, :10].max(axis=1) * center_prior))
                p = p_grid[best_s]

            cls = int(np.argmax(p))
            p_tr = float(p[10])
            is_tr = (cls == 10 and p_tr >= self.transition_prob) or (p_tr >= max(self.transition_prob, 0.32))
            if k in (0, n_wheels - 1) and p_tr < .55 and p.max() < .8:
                votes = self._infer_patches(_edge_patches(band[:, cx1:cx2], sx1-cx1, sx2-cx1))
                refined = _edge_vote(votes, is_tr)
                # A luminance edge across the window may have cut a digit
                # in half. Re-check its ink through the original aperture.
                if (refined is None and not is_tr and k == n_wheels-1
                        and bh < sh <= bh*1.5):
                    patches = _edge_patches(strip[:, cx1:cx2], sx1-cx1, sx2-cx1, chromatic=True)
                    if patches:
                        refined = _edge_vote(self._infer_patches(patches), False)
                if refined is not None:
                    p, is_tr = refined, False
            if not is_tr and k == n_wheels - 1:
                pad = round(.22*bh)
                if _split_ink(strip[max(0, by1-pad):by2+pad, sx1:sx2]):
                    is_tr = True
                    split_ink = True
                    p_tr = float(p[10])
            if is_tr:
                digits.append("?")
                slot_confs.append(p_tr)
                transition_indices.append(k)
            else:
                d = int(np.argmax(p[:10]))
                if p[d] < .85:
                    patches = _ink_variants(band[:, sx1:sx2])
                    if patches:
                        votes = self._infer_patches(patches)
                        pooled = votes.mean(axis=0)
                        alt = int(np.argmax(pooled))
                        if (alt < 10 and pooled[alt] > p[d]
                                and np.count_nonzero(votes.argmax(axis=1) == alt) >= 5):
                            p, d = pooled, alt
                digits.append(str(d))
                slot_confs.append(float(p[d]))
                # The original five offsets sample the same digit. Treat
                # their agreement as stability evidence, not five observations.
                supports.append(float(np.mean(np.argmax(p_grid, axis=1) == d)))

        bbox = [
            round((rx1 + cx1) / img_w, 4),
            round((ry1 + by1) / img_h, 4),
            round((rx1 + cx2) / img_w, 4),
            round((ry1 + by2) / img_h, 4),
        ]
        return self._format_row(digits, slot_confs, transition_indices, supports, split_ink, band,
                                rel_boxes, red_scores, count_scores, num_wheels, frac_wheels,
                                strict, bbox, digit_boxes)

    def _format_row(self, digits, slot_confs, transition_indices, supports, split_ink, band,
                    rel_boxes, red_scores, count_scores, num_wheels, frac_wheels, strict, bbox, digit_boxes):
        """Share the same decimal, transition and output rules across both layouts."""
        n_wheels = len(digits)
        n_frac, layout, layout_reason = _assess_layout(
            n_wheels, count_scores, red_scores, num_wheels, frac_wheels)
        if split_ink:
            layout["split_ink_slot"] = n_wheels - 1
        if frac_wheels is None and layout_reason == "decimal_position_ambiguous":
            relative = _relative_redness(band, rel_boxes)
            peak_frac = _ink_boundary(band, rel_boxes)
            relative_frac = peak_frac or _colour_boundary(relative)
            if relative_frac is not None:
                n_frac, layout_reason = relative_frac, None
                layout["fraction_source"] = "ink_red_suffix" if peak_frac else "relative_red_suffix"
                layout["relative_red_fractions"] = relative.round(3).tolist()
        # Reflections can wash out one end of the observed red suffix.
        # Never supply a missing layout, or override an explicit configuration.
        if frac_wheels is None and not layout_reason and n_frac and not transition_indices:
            split = _reflectance_boundary(band, rel_boxes)
            if split and split > n_frac:
                n_frac = split
                layout["fraction_source"] = "reflectance_step"
        n_int = n_wheels - n_frac

        raw_str = "".join(digits)
        int_str = raw_str[:n_int]
        frac_str = raw_str[n_int:] if n_frac > 0 else ""
        fmt_text = f"{int_str}.{frac_str}" if n_frac > 0 else int_str
        mean_conf = float(np.mean(slot_confs))
        int_transitions = [i for i in transition_indices if i < n_int]
        has_blocking_transition = bool(transition_indices) if strict else bool(int_transitions)
        result = {
            "kind": "rolling_digits",
            "instrument_type": "rolling_counter",
            "status": "unreadable",
            "value": None,
            "text": fmt_text,
            "integer_text": int_str if not int_transitions and not layout_reason else None,
            "layout_evidence": layout,
            "digits": digits,
            "num_wheels": n_wheels,
            "int_wheels": n_int,
            "frac_wheels": n_frac,
            "transition_indices": transition_indices,
            "slot_confidences": [round(c, 3) for c in slot_confs],
            "unit": None,
            "confidence": round(mean_conf, 3),
            "reason": None,
            "read_path": "rolling_drum_cnn",
            "bbox": bbox,
            "digit_boxes": digit_boxes,
            "alarm": None,
            "acceptance_passed": False,
        }
        if supports and not transition_indices:
            result["offset_support"] = supports
        if has_blocking_transition:
            return dict(result, display_state="rolling_transition", reason="rolling_digit_in_transition")
        active_confs = slot_confs[:n_int] if transition_indices else slot_confs
        if float(np.mean(active_confs)) < self.min_mean_conf or float(np.min(active_confs)) < self.min_slot_conf:
            return dict(result, display_state="low_confidence", reason="low_slot_confidence")
        if layout_reason:
            return dict(result, display_state="layout_ambiguous", reason=layout_reason, review_required=True)
        out_text = int_str if transition_indices else fmt_text
        return dict(result, status="candidate", display_state="ok", text=out_text,
                    value=round(float(out_text), n_frac))

    def read(self, source, kind="rolling_digits", **kwargs):
        """Read from either a file path (str/Path) or an already-decoded BGR ndarray."""
        if isinstance(source, np.ndarray):
            return self.read_frame(source, kind=kind, **kwargs)
        img = cv2.imdecode(np.frombuffer(Path(source).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Cannot decode rolling counter image")
        return self.read_frame(img, kind=kind, **kwargs)


def read_rolling_counter(image, **kwargs):
    """Convenience single-call wrapper around RollingCounterReader."""
    return RollingCounterReader().read(image, **kwargs)
