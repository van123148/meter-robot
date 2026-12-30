"""Read a dominant passive LCD register when the photograph is filled by the glass."""
from collections import defaultdict

import cv2
import numpy as np

from .lcd_annunciator import inspect_glass
from .lcd_geometry import tile_candidates


def recover_closeup(image, prior):
    if prior.get('channels') or prior.get('display_state') or prior.get('status') == 'multi_display':
        return prior
    height, width = image.shape[:2]
    if min(height, width) < 48 or not 1.05 < width / height < 4.5:
        return prior
    # Tight passive LCD images have a large, fairly neutral and diffuse backing.
    small = cv2.resize(image, (64, 40), interpolation=cv2.INTER_AREA)
    _, sat, val = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    if np.mean((sat < 85) & (val > 66) & (val < 247)) < .65:
        return prior

    votes = defaultdict(list)
    for top, bottom in ((0, 1), (.16, .90), (.26, .98)):
        start, stop = round(top * height), round(bottom * height)
        scale = min(1.8, 72 / (stop - start))
        for word, (_, support, weakest, boxes) in tile_candidates(image[start:stop]):
            if support < .90 or weakest < .77 or set(word.strip('-.')) == {'8'}:
                continue
            cells = boxes.astype(float)
            cells[:, 2:] += cells[:, :2]
            cells /= scale
            cells[:, [1, 3]] += start
            if cells[-1, 2] - cells[0, 0] < .42 * width:
                continue
            votes[word].append(cells)
    confirmed = []
    for word, views in votes.items():
        if len(views) < 2:
            continue
        cells = np.median(views, axis=0)
        digit_height = np.median(cells[:, 3] - cells[:, 1])
        if np.max(np.abs(np.array(views) - cells)) < .12 * digit_height:
            confirmed.append((word, cells))
    if len(confirmed) != 1:
        return prior
    word, cells = confirmed[0]
    found = inspect_glass(image, cells, rectified=True)
    if prior.get('text') == word and (prior.get('unit') or not found):
        return prior
    # A separately visible minus conflicts with an unsigned template reading.
    if found and found[3] and not word.startswith('-'):
        return prior
    unit = found[0] if found else None
    bounds = [cells[:, 0].min()/width, cells[:, 1].min()/height,
              cells[:, 2].max()/width, cells[:, 3].max()/height]
    return dict(kind='digital', status='candidate', value=float(word), text=word, unit=unit,
                digit_string=word.replace('.', '').lstrip('-'), bbox=bounds, displays_found=1,
                read_path='closeup_lcd_segments', decimal_method='visible_decimal_and_segment_geometry',
                experimental=True, confidence_calibrated=False, acceptance_passed=False, alarm=None)
