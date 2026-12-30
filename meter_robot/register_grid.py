"""Joint pitch and aperture reconstruction from multi-resolution wheel evidence."""

import cv2
import numpy as np


def detect(locator, im, window, device):
    x, y, u, v = window
    views = []
    maps = []
    for width in (208, 300, 328):
        scale = width / (u - x)
        a = 192 - scale * (x + u) / 2
        b = 112 - scale * (y + v) / 2
        crop = cv2.warpAffine(
            im,
            np.float32([[scale, 0, a], [0, scale, b]]),
            (384, 224),
            borderValue=(114,) * 3,
        )
        if width == 328:
            # Restore local contrast in only one of the three correlated views.
            lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = cv2.createCLAHE(2.0, (5, 3)).apply(lab[:, :, 0])
            crop = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        views.append(crop)
        maps.append((scale, [a, b, a, b]))
    out = locator.predict(
        views,
        imgsz=384,
        classes=list(range(1, 11)),
        conf=0.035,
        iou=0.43,
        agnostic_nms=True,
        device=device,
        verbose=False,
    )
    det = []
    for z, (s, offset) in zip(out, maps):
        pred = z.boxes.data.cpu().numpy().copy()
        pred[:, :4] = (pred[:, :4] - offset) / s
        det.append(pred)
    return proposals(np.vstack(det), window, im)


def trace(image, win, slope, intercept, height):
    """Native image evidence along the estimated drum axis, independent of detector scores."""
    l, _t, r, _b = win
    # Canonical 360 samples along the axis and 48 across its normal.
    width = r - l
    u = np.linspace(l, r, 360, endpoint=False) + width / 720
    if image is None:
        return u, np.zeros(len(u)), 0.0
    dy = (np.arange(48) - 23.5) * height / 48
    xx = u[None, :] - slope * dy[:, None]
    yy = intercept + slope * u[None, :] + dy[:, None]
    row = cv2.remap(
        image,
        xx.astype("f"),
        yy.astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    channels = row.astype("f")
    # Horizontal ink edges are a strong cue on both polarities. Vertical rails
    # do not produce energy along the normal of an aligned strip.
    z = np.max(np.abs(cv2.Sobel(channels, cv2.CV_32F, 0, 1)), axis=2)
    raw = np.minimum(z, np.percentile(z, 94)).mean(0)
    smooth = cv2.GaussianBlur(raw[None], (0, 0), 1.35)[0]
    contrast = smooth - cv2.GaussianBlur(smooth[None], (0, 0), 18.0)[0]
    strength = np.clip(
        float(np.mean(np.abs(contrast))) / (float(raw.mean()) + 0.1) * 2.4, 0.0, 1.0
    )
    return u, contrast / (np.abs(contrast).sum() + 1.0e-5), float(strength)


def proposals(dets, win, image=None):
    """Fit a row with unique assignments. Penalise unexplained evidence in both directions."""
    l, t, r, b = win
    w = r - l
    x, y = ((dets[:, :2] + dets[:, 2:4]) * 0.5).T
    inside = (
        (x > l - 0.055 * w)
        & (x < r + 0.055 * w)
        & (y >= t)
        & (y <= b)
        & (dets[:, 5] >= 1)
    )
    x = x[inside]
    y = y[inside]
    d = dets[inside]
    if len(x) < 3:
        return []
    i, j = np.where(x[:, None] - x[None, :] > w * 0.24)
    if len(i) < 1:
        return []
    slope = np.median((y[i] - y[j]) / (x[i] - x[j]))
    ht = np.median(d[:, 3] - d[:, 1])
    wd = np.median(d[:, 2] - d[:, 0])
    if min(wd, ht) < 2 or abs(slope) > 1.1:
        return []
    intercept = np.median(y - slope * x)
    dy = (y - intercept - slope * x) / ht
    conf = d[:, 4].clip(0.03, 1) * np.exp(-5 * dy**2)
    if conf.sum() < 0.4:
        return []
    u, energy, contrast = trace(
        image, win, slope, intercept, max(0.70 * ht, ht - 0.5 * abs(slope) * wd)
    )
    # Correct for the extra width of the bounding box of a tilted window.
    # Search possible left AND right endpoints jointly. A single centred
    # initialisation can converge to the double-pitch solution before either
    # edge wheel participates in the fit.
    endpoints = np.linspace(-0.43, 0.65, 7)
    dl, dr = np.meshgrid(endpoints, endpoints)
    dl = dl.reshape(-1, 1)
    dr = dr.reshape(-1, 1)
    result = []
    for n in range(3, 13):
        pitch = w / (n - 0.23)
        # Axis-aligned boxes include portions of adjacent wheels under roll.
        # They must never veto a centre spacing supported by the full row.
        pos = np.arange(n) - (n - 1) / 2
        base = (l + r) / 2 + pitch * pos
        f = np.linspace(0.0, 1.0, n)
        slant = (
            0.27
            * abs(slope)
            * max(0.0, ht - 0.55 * wd * abs(slope))
            / (1 + slope * slope)
        )
        initial = base + slant * (1.0 - 2 * f)
        guesses = initial + pitch * (dl * (1.0 - f) - dr * f)
        gaps = np.diff(guesses, axis=1).mean(1)
        phase0 = (x[:, None] - guesses[None, :, 0]) / np.maximum(gaps, 1.0)
        idx = phase0.round().clip(0, n - 1)
        explained = (np.exp(-0.5 * ((phase0 - idx) / 0.16) ** 2) * conf[:, None]).sum(
            0
        ) / conf.sum()
        penalty = np.square((guesses[:, [0, -1]] - initial[[0, -1]]) / pitch).mean(1)
        utility = explained - 0.38 * penalty
        utility[(gaps < 0.6 * pitch) | (gaps > 1.38 * pitch)] = -1.0
        target = guesses[utility.argmax()]
        X = np.stack([np.ones(n), pos / n, (pos / n) ** 2], 1)
        for _ in range(4):
            gap = (x[:, None] - target[None, :]) / pitch
            valid = np.abs(gap) < 0.45
            # A physical observation may only support its nearest wheel.
            col = np.argmin(np.abs(gap), axis=1)
            att = (
                conf[:, None]
                * np.exp(-0.5 * (gap / 0.165) ** 2)
                * valid
                * (np.arange(n) == col[:, None])
            )
            mass = att.sum(0)
            off = np.linalg.solve(
                X.T @ (X * mass[:, None]) + np.diag([0.22, 0.17, 0.14]),
                X.T @ ((att * (x[:, None] - initial)).sum(0)),
            )
            target = initial + X @ off
        step = np.diff(target)
        if min(step) < 0.55 * pitch or max(step) > 1.55 * pitch:
            continue
        centers = np.r_[target[0] - step[0], target, target[-1] + step[-1]]
        # Continuous phase extends to the two window margins. Compare ink in
        # all cells with ink at every cut, including those without detections.
        phase = np.interp(u, centers, np.arange(-1, n + 1))
        periodic = float(energy @ np.cos(phase * (2 * np.pi)))
        supported = mass > 0.18
        covered = float(mass.sum() / conf.sum())
        if supported.sum() < 3:
            continue
        # An optical peak can fill a missing slot. It cannot stand in for an arbitrary empty row.
        if supported.sum() < 0.54 * n and periodic * contrast < 0.32:
            continue
        support = np.minimum(mass / 0.65, 1.0).mean()
        span = np.square((target[[0, -1]] - initial[[0, -1]]) / pitch).mean()
        # Use intrinsic glyph dimensions to disambiguate harmonics near 2x or 1/2 pitch.
        normal_height = (ht - abs(slope) * min(0.75 * pitch, wd)) / (1 + slope * slope)
        ratio = normal_height / pitch
        lateral = max(0.0, wd - abs(slope) * ht) / (pitch * (1 + slope * slope))
        shape = max(0.53 - ratio, ratio - 1.75, 0.0) + max(
            0.23 - wd / pitch, lateral - 1.06, 0.0
        )
        missed_end = np.maximum(0.0, 0.27 - mass[[0, -1]]).sum()
        fit = (
            2.15 * covered
            + 0.75 * support
            + 1.04 * contrast * periodic
            - 2.25 * span
            - 0.30 * min(0.9, shape)
            - 0.12 * missed_end
        )
        votes = att / (mass + 1.0e-7)
        cx = target + 0.67 * (votes * (x[:, None] - target)).sum(0) * np.minimum(
            1.0, mass
        )
        cy = (
            intercept
            + cx * slope
            + 0.39
            * (votes * (y[:, None] - intercept - cx * slope)).sum(0)
            * np.minimum(1.0, mass)
        )
        height = ht + 0.5 * (votes.T @ (d[:, 3] - d[:, 1] - ht)).clip(
            -0.35 * ht, 0.35 * ht
        )
        width = wd + 0.5 * (votes.T @ (d[:, 2] - d[:, 0] - wd)).clip(
            -0.35 * wd, 0.35 * wd
        )
        height = np.minimum(height, np.median(step) * (1.57 + 0.70 * abs(slope)))
        width = np.minimum(width, np.median(step) * (0.96 + 1.35 * abs(slope)))
        boxes = np.stack(
            [cx - width * 0.5, cy - height * 0.5, cx + width * 0.5, cy + height * 0.5],
            1,
        )
        scores = votes.T @ np.eye(10)[d[:, 5].astype(int) - 1]
        scores *= np.minimum(1.0, mass / 2.3)[:, None]
        meta = {
            "pitch": round(float(np.median(step)), 3),
            "slope": round(float(slope), 3),
            "inferred_centers": np.flatnonzero(~supported).tolist(),
            "periodic": round(periodic, 3),
            "coverage": round(covered, 3),
            "fit": round(float(fit), 4),
        }
        result.append((boxes, scores, meta))
    return sorted(result, key=lambda z: -z[2]["fit"])


def views(image, boxes):
    """Keep a fixed wheel axis. Sample both the body of each glyph and the full aperture."""
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    delta = centers[-1] - centers[0]
    axis = delta / max(np.linalg.norm(delta), 1)
    normal = np.array([-axis[1], axis[0]])
    step = np.diff(centers @ axis)
    pitch = np.median(step)
    local = np.convolve(np.pad(step, (1, 1), mode="edge"), [0.5, 0.5], mode="valid")
    local = np.clip(local, 0.78 * pitch, 1.22 * pitch)
    # Invert the height of a rotated bounding rectangle, allowing for variable printed widths.
    hh = (boxes[:, 3] - boxes[:, 1] - abs(axis[1]) * 0.55 * local) / max(0.8, axis[0])
    med = max(np.median(hh), 0.59 * pitch, 3.0)
    tiles = []
    for c, p, h in zip(centers, local, hh):
        a = axis * (0.93 * p)
        row_height = 0.5 * (med + np.clip(h, 0.8 * med, 1.25 * med))
        for s in (1.10, 1.38):
            b = normal * row_height * s
            mat = np.column_stack((a / 32, b / 48, c - (a + b) / 2))
            tiles.append(
                cv2.warpAffine(
                    image,
                    mat,
                    (32, 48),
                    flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            )
    return tiles
