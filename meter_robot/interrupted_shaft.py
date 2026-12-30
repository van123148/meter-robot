"""Find a pointer whose near and far portions remain visible across a gap."""
import cv2
import numpy as np


def _interrupted_ink(gray, hub, direction, length):
    normal = np.array([-direction[1], direction[0]])
    fractions = np.linspace(.06, .98, 64)
    distances = fractions * length
    offsets = np.linspace(-.045, .045, 15) * length
    grid = (hub + distances[:, None, None] * direction + offsets[None, :, None] * normal).astype('f')
    samples = cv2.remap(gray, grid[:, :, 0], grid[:, :, 1], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE).astype(float)
    flank = np.minimum(samples[:, 0], samples[:, -1])
    contrast = flank - samples[:, 3:-3].min(axis=1)
    dark = contrast > 22
    inside = samples[:, 2:-2] < (flank - .49 * np.maximum(contrast, 1))[:, None]
    midpoints = (inside * offsets[2:-2]).sum(1) / np.maximum(inside.sum(1), 1)
    gaps = np.flatnonzero(np.diff(np.r_[False, contrast < 12, False].astype(int))).reshape(-1, 2)
    for start, end in gaps:
        if not (4 <= end-start <= 24 and start >= 11 and end <= len(contrast)-10):
            continue
        first = slice(max(0, start-18), start)
        second = slice(end, min(end+18, len(contrast)))
        support = min(dark[first].mean(), dark[second].mean())
        if support < .77 or min(np.median(contrast[first]), np.median(contrast[second])) < 34:
            continue
        # Fit the middle of the ink on both sides. A single edge on a thick,
        # tapered needle would bias the angle towards one side of the shaft.
        usable = np.zeros(len(dark), bool)
        usable[first] = dark[first]
        usable[second] = dark[second]
        slope, shift = np.polyfit(distances[usable], midpoints[usable], 1)
        if abs(slope) > .09:
            continue
        ray = direction + normal * slope
        score = .40 * dark.mean() + .002 * min(105, np.percentile(contrast[dark], 55)) + .33 * support
        yield score, hub + normal * shift, ray / np.linalg.norm(ray), length


def interrupted_ray(gray, center=None, tip=None):
    """Require a single well-supported ray. With no pose, use both segment orientations."""
    height, width = gray.shape
    diameter = min(width, height)
    if diameter < 90:
        return None
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 35, 105)
    segments = cv2.HoughLinesP(edges, 1, np.pi/360, max(12, round(.045*diameter)),
                               minLineLength=max(18, .19*diameter), maxLineGap=max(5, .115*diameter))
    if segments is None:
        return None
    candidates = []
    for line in segments[:, 0]:
        a, b = line.reshape(2, 2).astype(float)
        size = np.linalg.norm(b-a)
        if not .22*diameter < size < .89*diameter:
            continue
        for start, end in ((a, b), (b, a)):
            direction = (end-start)/size
            if center is not None:
                length = np.linalg.norm(tip-center)
                if length < 33 or direction @ (tip-center) < .86*length:
                    continue
                normal = np.array([-direction[1], direction[0]])
                offset = (start-center) @ normal
                if abs(offset) > .29*length or not -.57*length <= (start-center) @ direction <= .32*length:
                    continue
                hub = center + normal*offset
                if (end-hub) @ direction < .62*length:
                    continue
            else:
                # A bezel edge also has a gap, but does not start near the hub
                # and point towards the graduation band.
                radial = np.linalg.norm(np.array([start, end])/[width, height]-[.50, .55], axis=1)
                if radial[0] > .40 or radial[1]+.035 < radial[0]:
                    continue
                hub, length = start, size
            for score, origin, ray, reach in _interrupted_ink(gray, hub, direction, length):
                candidates.append((score+.15*size/diameter, origin, ray, reach))
    if not candidates:
        return None
    candidates.sort(key=lambda item: -item[0])
    quality, origin, ray, length = candidates[0]
    if quality < .82:
        return None
    if any(v >= quality-.035 and (u @ ray < .993 or np.linalg.norm(o-origin) > .12*diameter)
           for v, o, u, _ in candidates[1:]):
        return None
    return origin, ray, length
