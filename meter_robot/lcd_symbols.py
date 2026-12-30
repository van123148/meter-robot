"""Verify a raised degree mark, its letter, and small fractional LCD digits.

These measurements use pixel geometry local to one detected number. They
never infer the unit from the magnitude, instrument name or value range.
"""
from collections import Counter

import cv2
import numpy as np

from .screen_fields import Mark, _components, union


# Seven segments in scan-line order (top, upper pair, middle, lower pair, bottom).
_CODES = ('1110111', '0010010', '1011101', '1011011', '0111010',
          '1101011', '1101111', '1010010', '1111111', '1111011')


def _letter(mask):
    """C has a lower bar and open centre, F has the converse."""
    if min(mask.shape) < 4 or not .28 < mask.shape[1] / mask.shape[0] < 1.23:
        return
    a = cv2.resize(mask, (32, 48), interpolation=cv2.INTER_AREA) / 255.
    if (a[:, :14].max(1) > .45).mean() < .65:
        return
    # Test the two open quadrants separately. An F legitimately reaches
    # the right edge at mid-height, whereas a closed digit has an upright.
    if max(a[10:17, 21:].mean(), a[31:38, 21:].mean()) > .18:
        return
    def stroke(t, b):
        return a[t:b, 11:26].mean(1).max()
    if stroke(0, 13) < .51:
        return
    if stroke(35, 48) > .52 and stroke(17, 30) < .35:
        return '°C'
    if stroke(34, 48) < .35 and stroke(14, 32) > .54:
        return '°F'


def _rings(mask, row):
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return
    for contour, link in zip(contours, tree[0]):
        if link[2] < 0 or link[3] >= 0:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if not (.045 * row.h < h < .39 * row.h and .53 < w/h < 1.7):
            continue
        if x < row.right - .81 * row.h or x > row.right + .87 * row.h:
            continue
        if not row.top - row.h < y < row.y + .19 * row.h:
            continue
        hole = cv2.contourArea(contours[link[2]])
        if .035 < hole / (w*h) < .60 and cv2.contourArea(contour) > .38*w*h:
            yield Mark(x, y, x+w, y+h)


def _labels(mask, row):
    for ring in _rings(mask, row):
        clean = mask.copy()
        ring.crop(clean).fill(0)
        # Do not require the ring to be beside the C/F. The small LCD can
        # stack the two, leaving a gap between the ring and the letter.
        for join in {1, max(2, round(.25*ring.h)), max(2, round(.50*ring.h))}:
            for char in _components(clean, join):
                if not max(6, 1.28*ring.h) <= char.h <= min(6*ring.h, 1.12*row.h):
                    continue
                stacked = char.top > ring.bottom and abs(char.x-ring.x) < .5*char.w
                if not stacked and not -.23*char.h < char.left-ring.x < .80*char.h:
                    continue
                if not -.34*char.h < char.top-ring.y < 1.3*char.h:
                    continue
                if char.bottom > row.bottom + .24*row.h or char.bottom < row.top - .48*row.h:
                    continue
                unit = _letter(char.crop(clean))
                if unit:
                    yield unit, union([char, ring])


def _segment(mask):
    h, w = mask.shape
    if h < 13 or not .30 < w/h < .87:
        return
    a = cv2.resize(mask, (40, 64), interpolation=cv2.INTER_AREA) / 255.
    # Use peak cross-stroke occupancy so thin and thick LCDs have comparable votes.
    bars = [a[lo:hi, 13:27].mean(1).max() for lo,hi in ((0,15),(23,41),(49,64))]
    sides = [a[t:t+12, l:l+15].mean(0).max() for t in (10,42) for l in (0,25)]
    levels = [bars[0], *sides[:2], bars[1], *sides[2:], bars[2]]
    if any(.24 < v < .60 for v in levels):
        return
    code = ''.join('1' if v >= .60 else '0' for v in levels)
    if code in _CODES:
        return str(_CODES.index(code))


def _fraction(mask, row, label):
    """Require a distinct point and a smaller, complete digit below the unit."""
    if label.bottom > row.y + .12*row.h:
        return
    parts = list(_components(mask, 1))
    # Use the smallest join that spans inter-segment gaps without linking
    # the decimal point or a display border to the digit.
    sizes = sorted({1, 2, max(2, round(.02*row.h)), max(2, round(.04*row.h))})
    for digit in (m for k in sizes for m in _components(mask, k)):
        if not .28*row.h < digit.h < .70*row.h:
            continue
        if digit.top < label.bottom or abs(digit.x-label.x) > .35*digit.h:
            continue
        if abs(row.bottom-digit.bottom) > .25*row.h or abs(row.right-digit.right) > .27*row.h:
            continue
        if not any(.04*row.h <= m.h < .36*digit.h and .56 < m.w/m.h < 1.6
                   and 0 <= digit.left-m.right < .35*digit.h
                   and abs(m.y-digit.bottom) < .22*digit.h for m in parts):
            continue
        symbol = _segment(digit.crop(mask))
        if symbol:
            return symbol


def lcd_temperature(image, prior):
    """Return a verified temperature label, optionally with a corrected fractional digit."""
    h, w = image.shape[:2]
    scale = np.array([w,h,w,h])
    box = np.rint(np.array(prior['bbox'])*scale).astype(int)
    height = box[3]-box[1]
    if height < 16:
        return
    l,t,r,b = np.clip(box + np.rint(height*np.array([-.1,-1,1.1,.3])).astype(int), 0, scale)
    gray = cv2.cvtColor(image[t:b,l:r],cv2.COLOR_BGR2GRAY)
    ratio = min(1., 180/height)
    if ratio < 1:
        gray = cv2.resize(gray,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
    offset = np.array([l,t,l,t])
    row = Mark(*np.rint((box-offset)*ratio).astype(int).tolist())
    focus = row.crop(gray)
    if min(focus.shape) < 5:
        return
    low, high = np.percentile(focus, [7, 83])
    if high-low < 15:
        return
    votes = []
    # Dense black outlines may join a neighbouring symbol at mid contrast.
    for fraction in (.20, .28, .36, .47, .61, .73):
        level = low + (high-low)*fraction
        mask = np.uint8(gray < level)*255
        labels = set(_labels(mask, row))
        if len(labels) != 1:
            continue
        unit, glyph = labels.pop()
        votes.append((unit, glyph, _fraction(mask,row,glyph)))
    if len(votes) < 2 or len(set(v[0] for v in votes)) != 1:
        return
    unit, glyph, _ = votes[0]
    if any(abs(glyph.x-m.x)+abs(glyph.y-m.y) > .32*glyph.h for _,m,_ in votes):
        return
    result = dict(unit=unit, unit_bbox=np.clip((glyph.bounds()/ratio+offset)/scale, 0, 1).tolist())
    suffixes = Counter(c for _,_,c in votes if c)
    text = prior.get('text') or ''
    if len(suffixes) == 1 and sum(suffixes.values()) >= 2 and text[-2:-1] == '.':
        result['text'] = text[:-1]+next(iter(suffixes))
    return result
