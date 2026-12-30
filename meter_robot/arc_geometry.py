"""Rectify round dials and estimate directed needle rays without reading scale text.

Angles in the canonical plane increase clockwise from the positive x axis.
All candidates retain a homography to the original, unresized input.
"""

import cv2
import numpy as np

_CENTER = np.array([320.0, 320.0])
_RADIUS = 300.0
_SIDE = 640


def _ellipse(contour):
    # Symmetric stretch removes foreshortening without introducing a rotation
    # or a discontinuity when the major and minor axes swap.
    center, axes, angle = cv2.fitEllipse(contour)
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    basis = np.array([[c, -s], [s, c]])
    stretch = (basis * (np.array(axes) / 2)) @ basis.T
    return np.array(center), stretch


def _outlines(gray):
    blur = cv2.GaussianBlur(gray, (5, 5), 1)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    edges = cv2.Canny(blur, 25, 65)
    for layer in (edges, mask):
        curves, _ = cv2.findContours(layer, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        yield from curves


def _rings(gray):
    h, w = gray.shape
    min_diameter = max(36.0, min(h, w) * 0.12)
    for contour in _outlines(gray):
        if len(contour) < min_diameter * 1.7:
            continue
        _, _, width, height = cv2.boundingRect(contour)
        if min(width, height) < min_diameter or (width == w and height == h):
            continue
        center, stretch = _ellipse(contour)
        if not np.isfinite(stretch).all() or not np.isfinite(center).all():
            continue
        lo, hi = np.linalg.eigvalsh(stretch)
        if not min_diameter * 0.4 < lo <= hi <= 0.56 * max(h, w) or lo < 0.43 * hi:
            continue
        extent = np.linalg.norm(stretch, axis=0)
        if (center < extent * 0.92).any() or (center + extent * 0.92 > [w, h]).any():
            continue
        local = (contour[:, 0, :] - center) @ np.linalg.inv(stretch)
        err = np.abs(np.linalg.norm(local, axis=1) - 1)
        close = err < max(0.028, 1.8 / lo)
        if close.mean() < 0.53:
            continue
        angles = np.arctan2(*local[close].T[::-1])
        coverage = np.unique(np.floor((angles + np.pi) * 36 / np.pi)).size / 72.0
        if coverage < 0.58:
            continue
        fit = coverage * np.exp(-6 * np.median(err))
        size = min(1.0, np.sqrt(lo * hi) / (0.43 * min(h, w)))
        yield fit * (0.50 + 0.5 * size), center, stretch


def _warp(image, matrix):
    return cv2.warpPerspective(
        image,
        matrix,
        (_SIDE, _SIDE),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _hub(gray):
    # Detect a circular cap independently from the outer ellipse. A smaller
    # concentric circle is useful even on a face with an annular centre.
    choices = []
    for contour in _outlines(gray[232:408, 232:408]):
        if len(contour) < 22 or len(contour) > 390:
            continue
        pivot, ellipse = _ellipse(contour)
        pivot = pivot + 232.0
        if not np.isfinite(pivot).all() or not np.isfinite(ellipse).all():
            continue
        a, b = np.linalg.eigvalsh(ellipse)
        delta = np.linalg.norm(pivot - _CENTER)
        if a < 4 or b > 50 or a < 0.68 * b or delta > 44:
            continue
        fill = cv2.contourArea(contour) / (np.pi * a * b)
        if not 0.8 < fill < 1.14:
            continue
        quality = (a / b) * min(1.0, a / 11.0) * np.exp(-delta / 44)
        choices.append((quality, pivot))
    best = max(choices, key=lambda x: x[0]) if choices else (0.0, _CENTER)
    if best[0] > 0.45:
        return best
    # On printed or solid-colour hands the cap can be joined to the needle,
    # so there is no closed cap contour. Look for consistent radial gradients
    # along the remaining arcs and reject text-like, partial circle votes.
    patch = cv2.GaussianBlur(gray[224:416, 224:416], (5, 5), 1.2)
    rings = cv2.HoughCircles(
        patch,
        cv2.HOUGH_GRADIENT,
        1,
        10,
        param1=60,
        param2=13,
        minRadius=6,
        maxRadius=46,
    )
    if rings is None:
        return best
    theta = np.arange(72) * np.pi / 36
    dirs = np.column_stack((np.cos(theta), np.sin(theta)))
    for x, y, r in rings[0, :7]:
        delta = np.hypot(x - 96, y - 96)
        if delta > 50:
            continue
        rr = r + np.arange(-5, 6)
        loc = np.array([x, y]) + dirs[:, None, :] * rr[None, :, None]
        levels = cv2.remap(patch, loc.astype("f"), None, cv2.INTER_LINEAR).astype("f")
        diff = levels[:, 2:] - levels[:, :-2]
        strength = np.abs(diff).max(1)
        distance = rr[1:-1][np.abs(diff).argmax(1)]
        selected = (strength > 16) & (np.abs(distance - r) <= 3)
        if selected.mean() < 0.6:
            continue
        # Remove the first harmonic of radial distance error.
        residual = np.linalg.lstsq(
            np.column_stack((dirs[selected], np.ones(selected.sum()))),
            distance[selected],
            rcond=None,
        )[0]
        score = selected.mean() * min(1.0, r / 12) * np.exp(-delta / 76.0)
        if score > best[0]:
            best = (score, np.array([x + 224, y + 224]) + residual[:2])
    return best


def _recenter(pivot):
    """Unit-disk projective transform that sends the origin to the hub.

    Its inverse rectifies the hub while preserving the fitted outer circle.
    """
    shift = (pivot - _CENTER) / _RADIUS
    m = np.eye(3)
    gamma = 1 / np.sqrt(1 - shift @ shift)
    m[:2, :2] += np.outer(shift, shift) * gamma**2 / (1 + gamma)
    m[2, :2] = m[:2, 2] = gamma * shift
    m[2, 2] = gamma
    frame = np.array([[_RADIUS, 0, 320], [0, _RADIUS, 320], [0, 0, 1]])
    return frame @ m @ np.linalg.inv(frame)


def find_faces(image):
    """Return at most three rectified BGR views from an 8-bit BGR photograph.

    The fitted circumference is mapped to radius 300 about (320, 320).
    A face with several strong concentric rims may admit multiple crops.
    The quality field ranks the geometric support, not the reading itself.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 40
    ):
        return []
    h, w = image.shape[:2]
    scale = min(1.0, 1024 / max(h, w))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    rings = sorted(_rings(gray), key=lambda r: -r[0])
    seen = []
    results = []
    for strength, center, stretch in rings:
        if len(seen) >= 8:
            break
        radius = np.sqrt(np.linalg.det(stretch))
        if any(
            np.linalg.norm(center - c) < 0.05 * radius
            and abs(radius - r) < 0.125 * radius
            for c, r in seen
        ):
            continue
        seen.append((center, radius))
        matrix = np.eye(3)
        matrix[:2, :2] = stretch / (_RADIUS * scale)
        matrix[:2, 2] = (center + 0.5) / scale - 0.5 - matrix[:2, :2] @ _CENTER
        face = _warp(image, matrix)
        mono = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        hub_score, pivot = _hub(mono)
        if hub_score > 0.36 and np.linalg.norm(pivot - _CENTER) > 2.0:
            matrix = matrix @ _recenter(pivot)
            face = _warp(image, matrix)
            mono = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        # Blank rims, circular logos and caps rarely have radial printing.
        strip = cv2.warpPolar(mono, (300, 720), (320, 320), 300, cv2.INTER_LINEAR)
        strokes = np.abs(np.diff(strip[:, 145:282].astype("f"), axis=0))
        detail = min(1.0, float((strokes > 17).mean()) / 0.08)
        if detail < 0.04:
            continue
        rank = 0.60 * strength + 0.27 * detail + 0.13 * hub_score
        results.append(
            {"face": face, "quality": float(np.clip(rank, 0, 1)), "to_image": matrix}
        )
    return sorted(results, key=lambda k: -k["quality"])[:3]


def _rays(face, pivot):
    # Measure both thin and broad needles in the same physical units. A
    # one-sided brightness edge alone cannot support a shaft.
    angles = np.arange(1440, dtype=np.float32) * (np.pi / 720)
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    r = np.arange(48, 274, 3, dtype=np.float32)
    xy = pivot.astype("f") + directions[:, None, :] * r[None, :, None]
    normal = directions[:, ::-1] * np.array([-1, 1], dtype=np.float32)

    def sample(dx):
        pts = xy + normal[:, None, :] * dx
        return cv2.remap(
            face, pts, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ).astype("f")

    core = sample(0)
    trace = np.zeros(xy.shape[:2], dtype=np.float32)
    for offset in (5, 12, 23):
        left = core - sample(-offset)
        right = core - sample(offset)
        # Positive correlation allows either contrast polarity, including
        # chromatic contrast between saturated paint and the background.
        similarity = np.sqrt(np.maximum((left * right).mean(2), 0))
        trace = np.maximum(trace, similarity)
    support = np.clip((trace - 7) / 55, 0, 1)
    # A long, narrow edge gives continuous evidence across several annuli.
    bands = np.stack([s.mean(axis=1) for s in np.array_split(support, 5, axis=1)], 1)
    score = (
        0.52 * bands.mean(1)
        + 0.30 * np.sort(bands[:, :4], axis=1)[:, 1]
        + 0.18 * bands[:, 2:4].mean(1)
    )
    score = 0.5 * score + 0.25 * (np.roll(score, 1) + np.roll(score, -1))
    return score, support, r


def needle(face):
    """Return directed rays in canonical coordinates, sorted by shaft contrast.

    The tip is a point on the estimated ray at the end of its longest
    continuous stroke. Use the ray to intersect the graduated arc. Its
    apparent length can change when the hand touches printed markings.
    Scores order the hypotheses, they are not calibrated probabilities.
    """
    if (
        not isinstance(face, np.ndarray)
        or face.dtype != np.uint8
        or face.shape != (_SIDE, _SIDE, 3)
    ):
        return []
    mono = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    quality, pivot = _hub(mono)
    if quality < 0.36 or np.linalg.norm(pivot - _CENTER) > 16:
        pivot = _CENTER
    score, support, radii = _rays(face, pivot)
    candidates = []
    # Local centroid avoids choosing the first edge of a broad plateau.
    for _ in range(4):
        index = int(score.argmax())
        strength = float(score[index])
        if strength < 0.16:
            break
        ids = np.arange(index - 12, index + 13) % len(score)
        weights = score[ids] ** 4
        shift = np.average(np.arange(-12, 13), weights=weights)
        angle = float((index + shift + len(score)) % len(score)) * 0.25
        ray = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        evidence = support[round(index + shift) % len(score)]
        solid = np.flatnonzero(np.convolve(evidence, np.ones(6) / 6, "same") > 0.42)
        if len(solid):
            # A distant piece of type or a tick can be collinear with the
            # shaft. Do not extend the tip across a wide unsupported gap.
            parts = np.split(solid, np.flatnonzero(np.diff(solid) > 8) + 1)
            shaft = max(parts, key=len)
            tip = pivot + ray * radii[shaft[-1]]
            candidates.append(
                {
                    "angle": angle,
                    "score": min(strength, 1.0),
                    "pivot": tuple(map(float, pivot)),
                    "tip": tuple(map(float, tip)),
                }
            )
        score[np.arange(index - 44, index + 45) % len(score)] = 0
    return candidates
