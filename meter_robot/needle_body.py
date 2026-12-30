"""Independent visible measurement-needle segmentation; coordinates are image pixels.

The model does not infer an occluded hub, select a scale, or produce a meter value.
Sparse training marks distinguish the measurement shaft from setpoint pointers,
counterweights and printed strokes. Unlabelled real pixels are not background.
"""
from pathlib import Path
import json

import cv2
import numpy as np
import torch
from torch import nn

from .pointer_mask import DialMask

ROOT = Path(__file__).resolve().parents[1]
SIZE = 320
RELIABILITY = dict(min_score=.68, min_coverage=.90, min_rank=.28,
                   max_competing_ratio=.72, direction_alignment=.88,
                   direction_magnitude=.50, direction_enabled=True)


def cross2(a, b):
    return a[0]*b[1]-a[1]*b[0]


class NeedleBodyNet(DialMask):
    def __init__(self):
        super().__init__()
        self.head = nn.Conv2d(16, 3, 1)
        self.context = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(64, 64, 1), nn.Tanh())

    def forward(self, x):
        def merge(x, skip):
            return torch.cat((nn.functional.interpolate(x, size=skip.shape[-2:],
                              mode='bilinear', align_corners=False), skip), 1)
        a = self.a(x); b = self.b(a); c = self.c(b); d = self.d(c); e = self.e(d)
        e = e + self.context(e)
        d = self.ud(merge(e, d)); c = self.uc(merge(d, c)); b = self.ub(merge(c, b))
        return self.head(self.ua(merge(b, a)))


def _line_score(prob, points):
    """Sample only the proposed visible segment; do not extrapolate through a hub."""
    points = np.asarray(points, np.float32)
    if points.shape != (2, 2):
        return dict(score=0., coverage=0., length=0.)
    length = float(np.linalg.norm(points[1] - points[0]))
    if length < 4:
        return dict(score=0., coverage=0., length=length)
    unit = (points[1] - points[0]) / length
    normal = np.array([-unit[1], unit[0]])
    loc = points[0] + np.linspace(.03, .97, max(12, int(length)))[:, None] * (points[1] - points[0])
    samples = []
    for offset in (-1., 0., 1.):
        xy = loc + offset * normal
        samples.append(cv2.remap(prob, xy[:, 0].astype('float32')[:, None],
                                 xy[:, 1].astype('float32')[:, None], cv2.INTER_LINEAR).ravel())
    values = np.max(samples, axis=0)
    coverage = float(np.mean(values > .45))
    quality = float(np.mean(np.minimum(values, .95)))
    return dict(score=quality * (.55 + .45 * coverage), coverage=coverage, length=length)


def segment_candidates(prob, limit=5):
    """Fit visible fragments, rejecting broad blobs and isolated scale marks."""
    prob = np.asarray(prob, np.float32)
    h, w = prob.shape
    scale = min(w, h)
    proposed = []
    binary = (prob > .45).astype('uint8')
    n, components, stats, _ = cv2.connectedComponentsWithStats(binary)
    for k in np.argsort(-stats[1:, 4])[:18] + 1:
        if stats[k, 4] < max(12, .035 * scale):
            continue
        yy, xx = np.where(components == k)
        pts = np.column_stack((xx, yy)).astype('float32')
        weights = prob[yy, xx] ** 2
        center = np.average(pts, axis=0, weights=weights)
        eig, vectors = np.linalg.eigh(((pts-center)*weights[:, None]).T @ (pts-center))
        if eig[1] < 12 * max(eig[0], 1):
            continue
        axis = vectors[:, 1]
        lo, hi = np.percentile((pts-center) @ axis, [2, 98])
        proposed.append(np.array([center+lo*axis, center+hi*axis]))
    # Fragmented thin shafts can be split at glare or a printed stroke. Hough
    # proposals are still required to have observed probability along the line.
    lines = cv2.HoughLinesP(binary, 1, np.pi/360, max(12, int(.055*scale)),
                            minLineLength=max(14, int(.11*scale)), maxLineGap=max(3, int(.018*scale)))
    if lines is not None:
        proposed.extend(np.asarray(l[0], float).reshape(2, 2) for l in lines[:80])
    found = []
    for points in proposed:
        info = _line_score(prob, points)
        if info['length'] < .105*scale or info['coverage'] < .70 or info['score'] < .51:
            continue
        # A real long visible shaft is stronger evidence than a short high pixel.
        info['rank'] = info['score'] * min(1., info['length']/(.32*scale))
        info['points'] = points.tolist()
        found.append(info)
    unique = []
    for row in sorted(found, key=lambda r:-r['rank']):
        p = np.asarray(row['points']); u = p[1]-p[0]; u /= np.linalg.norm(u)
        duplicate = False
        for other in unique:
            q = np.asarray(other['points']); v = q[1]-q[0]; v /= np.linalg.norm(v)
            if abs(u@v) > .994 and abs(cross2(u, q.mean(0)-p.mean(0))) < .018*scale:
                duplicate = True
                break
        if not duplicate:
            unique.append(row)
        if len(unique) >= limit:
            break
    return unique


class NeedleBody:
    """Lightweight inference. Boxes, candidates and returned points use original pixels.

    ``observe(image, dial_box_xyxy, candidates)`` accepts optional candidates as
    ``[[x0,y0],[x1,y1]]`` arrays. ``selected_candidate_index`` is advisory and is
    null when there is insufficient margin. A visible segment endpoint is not
    necessarily the physical pivot or the tip of an occluded needle.
    """
    def __init__(self, device='cpu', weights=None, model_dir=ROOT/'models'):
        self.device = torch.device(device)
        path = Path(weights) if weights is not None else Path(model_dir)/'needle_body.pt'
        metadata = path.with_suffix('.json')
        info = json.loads(metadata.read_text(encoding='utf8')) if metadata.exists() else {}
        if info.get('backend') == 'visible_core_pose':
            from .needle_pose import NeedlePose
            self.pose = NeedlePose(path, device=str(self.device), thresholds=info.get('reliability_thresholds'))
            return
        self.net = NeedleBodyNet().to(self.device).eval()
        self.net.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
        self.reliability = dict(RELIABILITY)
        if metadata.exists():
            self.reliability.update(info.get('reliability_thresholds', {}))

    @torch.inference_mode()
    def fields(self, image):
        if hasattr(self, 'pose'):
            raise NotImplementedError('The production visible-core pose exposes observe(), not a dense pixel mask')
        if image is None or image.size == 0:
            raise ValueError('A non-empty BGR image is required')
        im = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(im.transpose(2, 0, 1).copy()).to(self.device).float()[None]/255
        output = self.net(x)[0]
        return output[0].sigmoid().cpu().numpy(), output[1:].cpu().numpy()

    def probabilities(self, image):
        return self.fields(image)[0]

    def observe(self, image, dial_box_xyxy=None, candidates=None):
        if hasattr(self, 'pose'):
            return self.pose.observe(image, dial_box_xyxy, candidates)
        h, w = image.shape[:2]
        box = np.array(dial_box_xyxy if dial_box_xyxy is not None else [0, 0, w, h], float)
        box = np.rint(np.clip(box, 0, [w, h, w, h])).astype(int)
        if min(box[2:]-box[:2]) < 16:
            return dict(segments=[], candidate_scores=[], selected_candidate_index=None,
                        reason='dial_region_too_small', dial_box_xyxy=box.tolist())
        prob, direction = self.fields(image[box[1]:box[3], box[0]:box[2]])
        scale = (box[2:]-box[:2])/SIZE
        segments = segment_candidates(prob)
        thresholds = getattr(self, 'reliability', RELIABILITY)
        # Retain the proposals for diagnostics, but only the dominant supported
        # axis may be used to change a reading. Competing distinct axes abstain.
        for row in segments:
            p = np.array(row['points']); u = p[1]-p[0]; u /= np.linalg.norm(u)
            competing = []
            for other in segments:
                if other is row:
                    continue
                q = np.array(other['points']); v = q[1]-q[0]; v /= np.linalg.norm(v)
                same_axis = abs(u@v) >= .996 and abs(cross2(u, q.mean(0)-p.mean(0))) <= .020*SIZE
                if not same_axis:
                    competing.append(other['rank'])
            row['competing_rank'] = float(max(competing, default=0.))
            row['axis_reliable'] = bool(row['score'] >= thresholds['min_score'] and row['coverage'] >= thresholds['min_coverage']
                                        and row['rank'] >= thresholds['min_rank']
                                        and row['competing_rank'] < thresholds['max_competing_ratio']*row['rank'])
        for row in segments:
            points = np.array(row['points']); axis = points[1]-points[0]; axis /= np.linalg.norm(axis)
            loc = points[0]+np.linspace(.05, .95, 50)[:, None]*(points[1]-points[0])
            xy = np.rint(loc).astype(int); xy[:, 0] = np.clip(xy[:, 0], 0, SIZE-1); xy[:, 1] = np.clip(xy[:, 1], 0, SIZE-1)
            vectors = direction[:, xy[:, 1], xy[:, 0]].T
            strength = np.linalg.norm(vectors, axis=1)
            unit = vectors / np.maximum(strength[:, None], .001)
            average = np.mean(unit, axis=0)
            parallel = float(abs(average@axis))
            row['direction_alignment'] = parallel
            row['direction_magnitude'] = float(np.median(strength))
            row['direction_reliable'] = bool(thresholds['direction_enabled'] and row['axis_reliable']
                                              and parallel >= thresholds['direction_alignment']
                                              and np.median(strength) >= thresholds['direction_magnitude']
                                              and row['score'] >= .67 and row['coverage'] >= .85)
            if row['direction_reliable'] and average@axis < 0:
                points = points[::-1]
            row['points'] = (points*scale+box[:2]).tolist()
            row['length_model_pixels'] = row.pop('length')
            row['length_px'] = float(np.linalg.norm(np.diff(np.asarray(row['points']), axis=0)))
            row['origin_kind'] = 'visible_base' if row['direction_reliable'] else 'undirected_visible_segment'
            row['score_kind'] = 'uncalibrated'
        scores = []
        for i, candidate in enumerate(candidates or []):
            points = (np.asarray(candidate, float)-box[:2])/scale
            score = _line_score(prob, points)
            score['length_model_pixels'] = score.pop('length')
            score['length_px'] = float(np.linalg.norm(np.diff(np.asarray(candidate), axis=0)))
            scores.append(dict(index=i, **score))
        selected = None
        if scores:
            ranked = sorted(scores, key=lambda s:-s['score'])
            if ranked[0]['score'] >= .65 and ranked[0]['coverage'] >= .85 and (
                    len(ranked) == 1 or ranked[0]['score']-ranked[1]['score'] >= .16):
                selected = ranked[0]['index']
        return dict(segments=segments, candidate_scores=scores, selected_candidate_index=selected,
                    dial_box_xyxy=box.tolist(), coordinate_system='original_image_pixels',
                    model='needle_body', pivot_inferred=False)
