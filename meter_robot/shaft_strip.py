"""Read the needle crossing in the band around a verified graduated scale."""
from pathlib import Path

import cv2
import numpy as np

from .sector_ticks import graduated_arc


WIDTH = 201


def scale_band(bank, index, view):
    valid = np.isfinite(bank['values'][index])
    values, marks = bank['values'][index, valid], bank['marks'][index, valid]
    arc = graduated_arc(marks, 48)
    values_at_column = np.linspace(values[0], values[-1], WIDTH)
    positions = 48 * np.interp(values_at_column, values, np.arange(len(values)))
    curve = np.column_stack([np.interp(positions, np.arange(len(arc)), arc[:, j]) for j in range(2)])
    inward = bank['pivot'][index] - curve
    inward /= np.maximum(.01, np.linalg.norm(inward, axis=1, keepdims=True))
    depth = np.linspace(-.12, .39, 48)[:, None, None] * np.linalg.norm(curve[-1] - curve[0])
    xy = (curve + depth * inward).astype(np.float32)
    gray = view.astype(np.float32)
    local = cv2.GaussianBlur(gray, (0, 0), 6) - gray
    def sample(layer):
        return cv2.remap(layer, xy[:, :, 0], xy[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    dark = sample(local)
    fixed = sample(bank['background'][index].astype(np.float32))
    layers = np.stack([sample(gray), 128 + 2.6 * dark, 128 + 2.8 * (dark - .85 * fixed)])
    return np.uint8(np.clip(layers, 0, 255)), xy


class ShaftStrip:
    def __init__(self, path):
        self.path = Path(path)
        self.model = None

    def predict(self, bank, hits):
        views = {}
        for hit in sorted(hits, key=lambda h: -h['rank']):
            i = hit['index']
            if (bank['units'][i] == 'mA' and hit['inliers'] >= 15 and hit['ink'] > .58
                    and np.isfinite(bank['pivot'][i]).all()):
                views.setdefault(i, hit)
        if not views or not self.path.is_file():
            return None
        best = next(iter(views.values()))
        upper = np.nanmax(bank['values'][best['index']])
        selected = [h for h in views.values() if h['rank'] > .18 * best['rank']
                    and np.nanmax(bank['values'][h['index']]) == upper][:6]
        if not selected or upper <= 0:
            return None
        import torch
        if self.model is None:
            with self.path.open('rb') as file:
                self.model = torch.jit.load(file, map_location='cpu').eval()
        bands, grids = zip(*(scale_band(bank, h['index'], h['view']) for h in selected))
        with torch.inference_mode():
            probabilities = self.model(torch.from_numpy(np.stack(bands))).softmax(1).numpy()
        scale = np.linspace(0, upper, WIDTH)
        distributions, weight = [], []
        for h, probability in zip(selected, probabilities):
            v = bank['values'][h['index']]
            distributions.append(np.interp(scale, np.linspace(np.nanmin(v), upper, WIDTH), probability, left=0, right=0))
            weight.append(np.sqrt(min(110, h['inliers'])) * h['ink'] ** 2 * max(.50, h['unit_score']))
        average = np.average(distributions, axis=0, weights=weight)
        smooth = cv2.GaussianBlur(average[None], (0, 1), 1.5).ravel()
        peak = int(smooth.argmax())
        near = np.abs(scale - scale[peak]) <= .025 * upper
        value = float(np.average(scale[near], weights=average[near]))
        agreement = np.abs(scale[np.argmax(distributions, axis=1)] - value) <= .028 * upper
        if not agreement.any():
            return None
        voters = [i for i, yes in enumerate(agreement) if yes]
        j = max(voters, key=lambda i: weight[i])
        hit = selected[j]
        start = np.nanmin(bank['values'][hit['index']])
        column = int(np.clip(round((WIDTH-1)*(value-start)/(upper-start)), 0, WIDTH-1))
        line = cv2.perspectiveTransform(np.float32([[grids[j][31, column], grids[j][11, column]]]), hit['H'])[0]
        return dict(value=value, upper=float(upper), mass=float(average[near].sum()/average.sum()),
                    ratio=float(smooth[peak]/max(1e-5, smooth[np.abs(scale-scale[peak]) > .07*upper].max())),
                    votes=len(voters), inliers=max(selected[i]['inliers'] for i in voters),
                    unit_score=max(selected[i]['unit_score'] for i in voters), line=line, bounds=hit['bounds'])

    def resolve(self, image, bank, prior, optical, hits):
        if prior.get('unit') not in (None, 'mA') or optical.get('unit') not in (None, 'mA') or not hits:
            return optical
        top = max(hits, key=lambda h: h['rank'])
        if bank['units'][top['index']] != 'mA' or any(
            np.linalg.norm(h['bounds'].mean(0) - top['bounds'].mean(0)) > .18
            for h in hits if h['rank'] > .40 * top['rank']
        ):
            return optical
        old, measured = prior.get('value'), optical.get('value')
        independent = optical.get('read_path') == 'registered_moving_shaft'
        result = self.predict(bank, hits)
        if result is None:
            return optical
        span, value = result['upper'], result['value']
        strong = result['mass'] >= .52 and result['ratio'] >= 2.5 and result['inliers'] >= 21
        if prior.get('unit') is None and result['unit_score'] < .56:
            return optical
        agreed = independent and abs(measured-value) <= .032*span
        if not agreed and strong and result['votes'] >= 2 and (old is None or abs(old-value) > .045*span):
            witnesses = {}
            for hit in hits:
                m = hit.get('shaft_measurement')
                if m is None or m['span'] != [0., span] or hit['inliers'] < 20 or hit['ink'] < .66:
                    continue
                if (m['strength'] >= 8 and m['ratio'] >= 1.25 and abs(m['value']-value) <= .028*span):
                    witnesses[hit['index']] = (m['value'], m['short_trace_agrees'])
            if len(witnesses) >= 2 or any(both for _, both in witnesses.values()):
                measured = float(np.median([v for v, _ in witnesses.values()]))
                agreed = True
        if old is not None:
            if independent and abs(old-value) <= .025*span and abs(measured-value) > .04*span and strong:
                return dict(prior, unit=prior.get('unit') or optical.get('unit'))
            if not (strong and agreed and result['votes'] >= 2 and abs(old-value) > .045*span):
                return optical
        elif not (strong and result['unit_score'] >= .56 and
                  (agreed or result['votes'] >= 2 and result['mass'] >= .63 and result['ratio'] >= 4)):
            return optical
        value = (.6*value + .4*measured) if agreed else value
        size = np.array(image.shape[1::-1]);bounds=np.clip(result['bounds'],0,1)
        return dict(kind='pointer',status='candidate',value=float(value),unit='mA',
                    read_path='learned_registered_scale_band',estimate_only=True,acceptance_passed=False,alarm=None,
                    bbox=[*bounds.min(0).tolist(),*bounds.max(0).tolist()],observed_scale_interval=[0.,span],
                    pivot_kind='visible_needle_base',pivot_xy_normalized=(result['line'][0]/size).tolist(),
                    tip_xy_normalized=(result['line'][1]/size).tolist(),strip_votes=result['votes'],
                    strip_mass=round(result['mass'],3),strip_peak_ratio=round(result['ratio'],2),
                    optical_agreement=bool(agreed))
