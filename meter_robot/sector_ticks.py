"""Refine a needle intersection against the current photograph's minor graduations."""
import cv2
import numpy as np


def graduated_arc(knots, subdivisions):
    """Sample a curve through physical major marks, retaining perspective foreshortening."""
    t = np.arange(subdivisions)[:, None] / subdivisions
    curve = []
    for i, (a, b) in enumerate(zip(knots, knots[1:])):
        previous = knots[max(0, i - 1)]
        following = knots[min(len(knots) - 1, i + 2)]
        ta = (b - previous) / (2 if i else 1)
        tb = (following - a) / (2 if i + 2 < len(knots) else 1)
        curve.append((2*t**3 - 3*t*t + 1)*a + (t**3 - 2*t*t + t)*ta +
                     (-2*t**3 + 3*t*t)*b + (t**3 - t*t)*tb)
    return np.vstack([*curve, knots[-1]])


def _ink_profiles(gray, curve, chord):
    tangent = np.gradient(curve, axis=0)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), .001)
    profiles = []
    for angle in (0, -.35, .35):
        # A photographed radial stroke need not be perpendicular to the apparent ellipse.
        axis = normal + angle * np.column_stack((normal[:, 1], -normal[:, 0]))
        offsets = np.linspace(-.037, .037, 29) * chord
        locations = curve[None, :, :] + offsets[:, None, None] * axis
        strip = cv2.remap(gray, locations[:, :, 0].astype('f'), locations[:, :, 1].astype('f'),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        baseline = cv2.GaussianBlur(strip, (0, 1), 5)
        ink = baseline - cv2.GaussianBlur(strip, (0, 1), 1.)
        # The long curved border is present across all arc positions, whereas each
        # actual tick contributes a local dark maximum across a group of nearby rows.
        for start in (5, 10, 15):
            profiles.append(np.mean(ink[start:start+9], axis=0))
    return profiles


def _grid(profile, divisions, samples, periods):
    pitch = samples / divisions
    centres = np.arange(periods * divisions + 1) * pitch
    radius = round(.36*pitch)
    windows = np.clip(np.rint(centres).astype(int)[:, None] + np.arange(-radius, radius+1),
                      0, len(profile)-1)
    indices = windows[np.arange(len(windows)), np.argmax(profile[windows], axis=1)]
    left = profile[np.maximum(0, indices-1)]
    right = profile[np.minimum(len(profile)-1, indices+1)]
    curvature = 2*profile[indices] - left - right
    correction = np.clip(.5*(right-left)/np.maximum(.1, curvature), -.5, .5)
    peaks = indices + np.where((curvature > .1) & (indices>0) & (indices<len(profile)-1), correction, 0.)
    low = np.clip(np.rint(indices[:, None] + np.array([-.46, .46])*pitch).astype(int), 0, len(profile)-1)
    strengths = profile[indices] - profile[low].mean(axis=1)
    # Half-frequency aliases find only alternate ticks; their supposed gaps still contain ink.
    interior = strengths[1:-1]
    fraction = np.mean(interior > 4.)
    regularity = float(np.median(abs(np.diff(peaks) / pitch - 1)))
    score = np.median(interior) * fraction**2 / (1 + regularity*5)
    return score, peaks, strengths


def refine_graduations(image, anchors, signal, minor_step=None):
    samples = 96
    height, width = image.shape[:2]
    f = min(1., 850 / max(height, width))
    target = cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else image
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY).astype('f')
    scale = np.array([target.shape[1], target.shape[0]])
    ticks = anchors[:, 1:] * scale
    chord = np.linalg.norm(ticks[-1] - ticks[0])
    if chord < 72 or len(ticks) < 3:
        return signal
    curve = graduated_arc(ticks, samples)
    tip, base = np.asarray([signal['tip'], signal['base']]) * scale
    direction = tip - base
    if np.linalg.norm(direction) < 4:
        return signal
    cross = (curve[:, 0] - tip[0])*direction[1] - (curve[:, 1] - tip[1])*direction[0]
    crossings = np.flatnonzero(cross[1:]*cross[:-1] <= 0)
    if not len(crossings):
        return signal
    hit = min(crossings, key=lambda i: np.linalg.norm(curve[i]-tip))
    index = hit + abs(cross[hit]) / (abs(cross[hit])+abs(cross[hit+1])+1e-9)
    if np.linalg.norm(curve[hit] - tip) > .05*chord:
        return signal
    periods = len(ticks)-1
    profiles = _ink_profiles(gray, curve, chord)
    increments=np.abs(np.diff(anchors[:,0]))
    if minor_step is None or not np.isfinite(minor_step) or not np.allclose(increments, increments[0]):
        return signal
    divisions=round(increments[0]/minor_step)
    if not 2<=divisions<=16 or not np.isclose(divisions*minor_step,increments[0]):
        return signal
    options = []
    for count in (divisions,):
        # At this resolution individual graduations must occupy distinct pixels.
        if np.median(np.linalg.norm(np.diff(ticks, axis=0), axis=1)) / count < 2.2:
            continue
        fits = [_grid(profile, count, samples, periods) for profile in profiles]
        best = max(fits, key=lambda fit: fit[0])
        options.append((best[0], count, best[1], best[2]))
    if not options:
        return signal
    options.sort(key=lambda fit: -fit[0])
    score, count, peaks, strengths = options[0]
    if score < 5:
        return signal
    right = int(np.searchsorted(peaks, index))
    if not 0 < right < len(peaks) or np.min(strengths[right-1:right+1]) < 4:
        return signal
    values = np.interp(np.arange(len(peaks))/count, np.arange(len(ticks)), anchors[:, 0])
    value = float(np.interp(index, peaks, values))
    return dict(signal, value=value, minor_divisions=count, adjacent_marks=values[right-1:right+1].tolist(),
                graduation_signal=float(score))
