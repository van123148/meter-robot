"""Locate a line of light proportional-font digits by cap height and baseline."""
import cv2
import numpy as np
from .lcd_annunciator import classify_unit


def color_display(image):
    small = cv2.resize(image, (80, 60), interpolation=cv2.INTER_AREA)
    hue, sat, val = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    blue = (hue >= 85) & (hue <= 124) & (sat > 42) & (val > 55)
    amber = (hue >= 12) & (hue <= 42) & (sat > 50) & (val > 120)
    red = ((hue < 10) | (hue > 170)) & (sat > 80) & (val > 65)
    # Overexposed red LED segments have yellow centres surrounded by a wider red halo.
    return blue.mean() > .30 or (amber.mean() > max(.018, red.mean()) and (val < 90).mean() > .42)


def right_unit(labels, stats, right, base, height):
    """Look for a standalone V or A near the right edge, checking for a unit prefix."""
    units = []
    for i, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if not (right < x < right + 1.18 * height and .13 * height < h < .48 * height
                and .46 * h < w < 1.15 * h and base - .7 * height < y + h/2 < base + .25 * height):
            continue
        unit = classify_unit(labels[y:y+h, x:x+w] == i)
        if unit is None:
            continue
        if any(x - 1.7*h < xx+ww <= x+1 and abs(yy+hh/2-y-h/2) < .48*h and hh > .32*h
               for xx, yy, ww, hh, _ in stats[1:]):
            continue
        units.append(unit)
    return units[0] if len(units) == 1 else None


def light_registers(image):
    oh, ow = image.shape[:2]
    w = 480
    h = round(oh*w/ow)
    if not 100 <= h <= 520:
        return []
    small = cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA)
    lum = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    if np.percentile(lum,50)>156:
        return []
    kernel = max(15,round(h*.18)|1)
    bg = cv2.morphologyEx(lum,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(kernel,kernel)))
    light = cv2.subtract(lum,bg)
    hits = []
    peak_light = np.percentile(light, 98)
    for level in (.40,.50,.59):
        cut = max(24, level * peak_light)
        mask=(light>=cut).astype(np.uint8)
        _,labels,stats,_=cv2.connectedComponentsWithStats(mask)
        caps=[(i,x,y,bw,bh) for i,(x,y,bw,bh,area) in enumerate(stats[1:],1)
              if .145*h<bh<.5*h and .14*bh<bw<1.04*bh and .12*bw*bh<area<.89*bw*bh
              and x>1 and x+bw<w-2 and .15*h<y+bh*.5<.71*h]
        bands={}
        for _, _, y, _, bh in caps:
            row=sorted((c for c in caps if abs(c[4]/bh-1)<.12 and abs(c[2]+c[4]-y-bh)<.13*bh),key=lambda c:c[1])
            if 3 <= len(row) <= 8:
                bands[tuple(c[0] for c in row)] = row
        if len(bands) != 1:
            continue
        row = next(iter(bands.values()))
        ht = np.median([c[4] for c in row])
        base = np.median([c[2] + c[4] for c in row])
        left = row[0][1]
        right = row[-1][1] + row[-1][3]
        if right - left < .27 * w:
            continue
        gaps = np.array([after[1] - (before[1] + before[3]) for before, after in zip(row, row[1:])])
        if min(gaps) < -.02*ht or max(gaps) > 1.25*ht:
            continue
        center_y=base-.5*ht
        dots = []
        signs = []
        for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
            cx, cy = x+bw/2, y+bh/2
            if (left-.38*ht < cx < right and .065*ht <= min(bw,bh) <= max(bw,bh) < .26*ht
                    and min(bw,bh) > .65*max(bw,bh) and area > .58*bw*bh and abs(cy-base+.08*ht) < .11*ht):
                gap=sum(c[1]+c[3]/2 < cx for c in row)
                if (gap==0 or x>row[gap-1][1]+row[gap-1][3]-.04*ht) and (gap==len(row) or x+bw<row[gap][1]+.04*ht):
                    dots.append(gap)
            if left-1.1*ht<x and x+bw<left and abs(cy-center_y)<.22*ht:
                if .22*ht<bw<.9*ht and .04*ht<bh<.2*ht and area>.6*bw*bh:
                    signs.append('-')
                elif .25*ht<bw<.92*ht and .76<bw/bh<1.25 and .18<area/(bw*bh)<.60:
                    mark=(labels[y:y+bh,x:x+bw]==i)
                    if mark[bh//2].mean() > .79 and mark[:,bw//2].mean() > .79:
                        signs.append('+')
        if len(dots) > 1 or len(signs) > 1:
            continue
        if any(gap > .75*ht and (i+1) not in dots for i, gap in enumerate(gaps)):
            continue
        # Keep glyphs isolated: punctuation is read directly from the original baseline.
        digits=[(labels[y:y+bh,x:x+bw]==i).astype(np.uint8) for i,x,y,bw,bh in row]
        unit = right_unit(labels, stats, right, base, ht)
        hits.append((digits,dots[0] if dots else None,signs[0] if signs else '',[left/w,(base-ht)/h,right/w,base/h],unit))
    return hits


def read_register(views, ocr):
    if len(views) < 2:
        return None
    readings = []
    for digits, dot, sign, bounds, unit in views:
        glyphs = [cv2.resize((1-g)*255, (max(1, round(g.shape[1]*56/g.shape[0])), 56),
                             interpolation=cv2.INTER_CUBIC) for g in digits]
        strip = np.full((68, sum(g.shape[1]+4 for g in glyphs)+12), 255, np.uint8)
        left = 6
        for glyph in glyphs:
            strip[6:62, left:left+glyph.shape[1]] = glyph
            left += glyph.shape[1]+4
        words = ocr.recognize(strip, allowlist='0123456789', detail=1, reformat=False)
        if len(words) != 1:
            continue
        _, word, support = words[0]
        if support < .55 or not word.isascii() or not word.isdigit() or len(word) != len(digits):
            continue
        text = sign + (word if dot is None else word[:dot]+'.'+word[dot:])
        readings.append((text, bounds, unit, support))
    if len(readings) < 2 or len({r[0] for r in readings}) != 1 or max(r[3] for r in readings) < .70:
        return None
    if np.max(np.ptp([r[1] for r in readings], axis=0)) > .06:
        return None
    text, box = readings[0][:2]
    units = [r[2] for r in readings if r[2]]
    unit = units[0] if len(units) >= 2 and len(set(units)) == 1 else None
    return dict(kind='digital', status='candidate', read_path='tft_glyph_row',
                text=text, value=float(text), unit=unit, bbox=list(map(float, box)), displays_found=1,
                decimal_method='visible_glyph_positions', confidence_calibrated=False,
                experimental=True, acceptance_passed=False, alarm=None)
