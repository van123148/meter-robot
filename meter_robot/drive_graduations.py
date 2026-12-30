"""Read adjacent printed graduations on a dashboard, including changes of scale pitch."""
import re

import cv2
import numpy as np


def isolated_numerals(face, words, ocr):
    """Verify a digit that the text detector grouped with a bezel or a tick stroke."""
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    seen, recovered = [], []
    for box, word, confidence in sorted(words, key=lambda item: -item[2]):
        word="".join(word.split())
        if confidence < .45 or not re.fullmatch(r"(?:[^\d.\-][0-9]|[0-9][^\d.])", word):
            continue
        points = np.asarray(box)
        left, top = np.maximum(np.floor(points.min(0)).astype(int), 0)
        right, bottom = np.minimum(np.ceil(points.max(0)).astype(int) + 1, gray.shape[::-1])
        patch = gray[top:bottom, left:right]
        if min(patch.shape, default=0) < 8:
            continue
        word_center = np.array([(left+right)/2, (top+bottom)/2])
        if any(np.linalg.norm(word_center - old) < 8 for old in seen):
            continue
        seen.append(word_center)
        _, ink = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        if np.mean(ink) > 127:
            ink = 255 - ink
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
        digit_first = word.strip()[0].isdigit()
        value = word.strip()[0 if digit_first else -1]
        for x, y, w, h, area in sorted(stats[1:], key=lambda s: -int(s[4])):
            # Keep a complete glyph on the indicated side, excluding the joined stroke.
            if (x < 1 or y < 1 or x+w >= patch.shape[1] or y+h >= patch.shape[0]
                    or h < .38*patch.shape[0] or not .17*h < w < 1.15*h or area < 12):
                continue
            if (x+w/2 < patch.shape[1]/2) != digit_first:
                continue
            glyph = cv2.copyMakeBorder(255-ink[y:y+h, x:x+w], 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
            read = ocr.recognize(glyph, allowlist="0123456789", detail=1)
            if read and read[0][1] == value and read[0][2] >= .75:
                recovered.append((float(value), np.array([left+x+w/2, top+y+h/2])))
                break
    return recovered


def radial_segments(face):
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return None
    endpoints = lines[:, 0].reshape(-1, 2, 2)
    xy = endpoints.mean(axis=1)
    axes = endpoints[:, 1] - endpoints[:, 0]
    length = np.linalg.norm(axes, axis=1)
    keep = length >= 4
    return xy[keep], axes[keep]/length[keep, None], length[keep]


def shaft_direction(segments, center, radius):
    """Follow two long edges of the needle out to the scale; discard bezel tangents."""
    if segments is None:return None
    xy,axes,length=segments
    endpoints=np.stack((xy-axes*length[:,None]/2,xy+axes*length[:,None]/2),axis=1)-center
    distances=np.linalg.norm(endpoints,axis=2)
    near=distances.min(1);far=distances.max(1)
    normal_distance=abs((xy[:,0]-center[0])*axes[:,1]-(xy[:,1]-center[1])*axes[:,0])
    valid=(length>.37*radius)&(near<.69*radius)&(far>.71*radius)&(far<1.55*radius)&(normal_distance<.21*radius)
    if valid.sum()<2:return None
    idx=np.flatnonzero(valid); dist=distances[idx]
    outer=endpoints[idx,dist.argmax(1)];inner=endpoints[idx,dist.argmin(1)]
    unit=(outer-inner)/length[idx,None]
    along=np.sum(outer*unit,axis=1)
    cross=outer + unit*(np.sqrt(np.maximum(0,(1.14*radius)**2-normal_distance[idx]**2))-along)[:,None]
    ang=np.arctan2(cross[:,1],cross[:,0])
    diff=abs((ang[:,None]-ang+np.pi)%(2*np.pi)-np.pi)
    # A genuine shaft typically has two distinct, almost parallel sides.
    neighbor=(diff<.115)&(diff>.004)&(abs(unit@unit.T)>.975)
    quality=length[idx]/radius-.6*normal_distance[idx]/radius
    score=np.where(neighbor,quality[:,None]+quality,-np.inf)
    if not np.any(np.isfinite(score)):return None
    i,j=np.unravel_index(np.argmax(score),score.shape)
    if score[i,j]<.90:return None
    separated=(diff[i]>.18)&(diff[j]>.18)
    if separated.any() and score[separated].max()>score[i,j]-.17:return None
    angle=float(np.angle(np.exp(1j*ang[[i,j]]).mean()))
    return angle, float(min(1.8,score[i,j]))


def local_graduations(marks, center, angles, values, radius, needle, segments):
    """Use physical strokes beside independently observed numerals on one monotone ring."""
    if segments is None or len(values) < 3:
        return None
    direction = np.sign(angles[-1]-angles[0])
    arc = direction*(angles-angles[0])
    typical_step = min(np.diff(values))
    typical_pitch = np.median(np.diff(arc)/np.diff(values)) * typical_step
    # Use the established ring for order and radius. A change of pitch is allowed.
    numerals = {}
    for v, position in marks:
        ray = np.asarray(position) - center
        distance = np.linalg.norm(ray)
        edge = v < values[0] or v > values[-1]
        if v < 0 or abs(distance-radius) > (.36 if edge else .23)*radius or distance < 1:
            continue
        theta = np.arctan2(ray[1], ray[0])
        expected = np.interp(v, values, arc)
        if v < values[0]:
            expected -= typical_pitch*(values[0]-v)/typical_step
        if v > values[-1]:
            expected += typical_pitch*(v-values[-1])/typical_step
        offset = expected + (direction*(theta-angles[0])-expected+np.pi)%(2*np.pi)-np.pi
        if abs(offset-expected) > max(.25, .85*typical_pitch):
            continue
        if abs((v-values[0])/typical_step - round((v-values[0])/typical_step)) > .04:
            continue
        cost = abs(offset-expected) + abs(distance-radius)/radius
        if v not in numerals or cost < numerals[v][0]:
            numerals[v] = (cost, ray/distance, distance, offset)
    if len(numerals) < 3:
        return None
    xy, axes, lengths = segments
    relative = xy-center
    signed = direction*(needle-angles[0])
    needle_offset = arc[-1]/2 + (signed-arc[-1]/2+np.pi)%(2*np.pi)-np.pi
    proposals = []
    for side in (1,-1):
        matched = []
        for value, (_, radial, distance, offset) in sorted(numerals.items()):
            depth = relative@radial
            sideways = abs(relative[:,0]*radial[1] - relative[:,1]*radial[0])
            separation = side*(depth-distance)
            alignment = abs(axes@radial)
            valid = ((alignment>.88) & (separation>.05*radius) & (separation<.56*radius)
                     & (sideways<.15*radius) & (lengths>.039*radius) & (lengths<.32*radius))
            if not valid.any():
                continue
            merit = .58*lengths*alignment - sideways - .22*abs(separation-.22*radius)
            best = np.argmax(np.where(valid, merit, -np.inf))
            theta = np.arctan2(relative[best,1],relative[best,0])
            mark_offset = offset + (direction*(theta-angles[0])-offset+np.pi)%(2*np.pi)-np.pi
            matched.append((mark_offset, value, np.linalg.norm(relative[best])/radius))
        if len(matched) < 3:
            continue
        offsets, scale, depths = np.asarray(matched).T
        if np.ptp(depths) > .53 or np.max(abs(np.diff(depths))) > .30 or np.min(np.diff(offsets)) < .06:
            continue
        right = int(np.clip(np.searchsorted(offsets, needle_offset),1,len(scale)-1))
        left = right-1
        if not offsets[left]-.012 <= needle_offset <= offsets[right]+.012:
            continue
        # Never interpolate across a known, unmatched label next to the needle.
        if any(scale[left] < v < scale[right] for v in numerals):
            continue
        slope = np.diff(offsets)/np.diff(scale)
        if np.max(slope) > 3.5*np.min(slope):
            continue
        val = float(np.interp(needle_offset, offsets, scale))
        proposals.append((len(scale), -np.std(depths), val, scale.tolist(),
                          [float(scale[left]),float(scale[right])], offsets.tolist()))
    if not proposals:
        return None
    proposals.sort(reverse=True)
    n, _, value, marks_used, bracket, offsets = proposals[0]
    if any(other[0]==n and abs(other[2]-value)>.15*typical_step for other in proposals[1:]):
        return None
    return dict(value=value, marks=marks_used, bracket=bracket, offsets=offsets)
