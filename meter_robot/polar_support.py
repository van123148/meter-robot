"""Recover a blurred run of luminous major and minor graduations from an angular strip.
There are no templates for a particular number of ticks or a particular scale.
"""

import cv2
import numpy as np

N = 2400
STEP = 2.0 * np.pi / N


def polar(plane):
    theta = np.arange(N) * STEP
    r = np.arange(205, 409)
    xx = 448.0 + np.cos(theta)[:, None] * r
    yy = 448.0 + np.sin(theta)[:, None] * r
    return cv2.remap(plane, xx.astype("f"), yy.astype("f"), cv2.INTER_LINEAR)


def patches(mask):
    edges = np.diff(np.r_[mask[-1], mask].astype("i"))
    idx = np.flatnonzero(edges > 0)
    end = np.flatnonzero(edges < 0)
    if not len(idx):
        return []
    if end[0] < idx[0]:
        end = np.r_[end[1:], len(mask) + end[0]]
    return np.column_stack([idx, end])


def pulse_train(z, cut):
    q = patches(z > cut)
    if not len(q):
        return
    w = q[:, 1] - q[:, 0]
    ok = (w >= 6) & (w <= 58)
    q = q[ok]
    w = w[ok]
    if not 8 <= len(q) <= 36:
        return
    x = q.mean(1)
    gaps = np.diff(np.r_[x, x[0] + N])
    k = np.argmax(gaps)
    if not 153 < gaps[k] < 1120:
        return
    u = np.r_[np.arange(k + 1, len(q)), np.arange(k + 1)]
    theta = np.r_[x[k + 1 :], x[: k + 1] + N]
    if theta[0] >= N:
        theta -= N
    widths = w[u]
    dt = np.diff(theta)
    if np.ptp(dt) > 0.192 * np.median(dt) or max(widths) > 2.18 * min(widths):
        return
    if widths.max() > 0.491 * np.median(dt):
        return
    contrast = np.percentile(z, 99.4) - np.percentile(z, 54.0)
    if contrast < 0.37:
        return
    return theta


def count_minor(z, marks):
    """Fold each adjacent pair to measure the small-stroke period.
    A rim or ring alone cannot produce a repeated pattern between major marks."""
    seq = []
    for a, b in zip(marks[:-1], marks[1:]):
        x = np.rint(a + np.arange(120) * (b - a) / 120.0).astype(int) % N
        seq.append(z[x, :])
    m = np.stack(seq)
    # For each candidate period require a sequence of interleaved maxima
    # and minima in at least 74 percent of all major intervals.
    raw = np.median(m, axis=0)
    opts = []
    for size in range(2, 13):
        if 120 / size < 8:
            continue
        pos = np.rint(np.arange(1, size) * (120.0 / size)).astype(int)
        mid = np.rint((np.arange(size) + 0.5) * (120.0 / size)).astype(int)
        samples = raw[pos]
        outside = raw[mid]
        swing = samples - np.maximum(outside[1:], outside[:-1])
        odds = (np.maximum(swing, 0) * np.minimum(1, 5 * np.maximum(0, swing - 0.10))).mean(0)
        if np.max(odds) < 0.124:
            continue
        ix = int(np.argmax(cv2.blur(odds.reshape(1, -1), (10, 1))[0]))
        area = slice(max(0, ix - 6), ix + 6)
        v = m[:, :, area].mean(-1)
        d = v[:, pos] - np.maximum(v[:, mid[1:]], v[:, mid[:-1]])
        # Reject subharmonics and a visible discontinuity in the number of strokes.
        agreement = (d > 0.086).mean(1)
        if (agreement >= 0.73).mean() < 0.78 or np.min(agreement) < 0.38:
            continue
        if np.min(np.median(d, axis=0)) < 0.117:
            continue
        # Each interleaved half step must be the bottom of one valley.
        row = np.median(v, axis=0)
        above = patches(row > (np.median(row[pos]) + np.median(row[mid])) * 0.5)
        if len(above) != size:
            continue
        opts.append((size, ix, float(np.median(d)), float(np.mean(agreement))))
    if len(opts) == 1:
        return opts[0]


def runs(view, needle, expired):
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    rot = polar(gray).astype("f")
    low, high = np.percentile(rot, (34.0, 99.74))
    if high - low < 85:
        return []
    z = np.clip((rot - low) / (high - low), 0.0, 1.0)
    ck = []
    for k in range(69, 176, 6):
        if expired():
            return []
        light = z[:, k - 6 : k + 6].mean(1)
        for cut in (0.42, 0.61, 0.725):
            t = pulse_train(light, cut)
            if t is None:
                continue
            nd = needle / STEP
            nd += N * round((t.mean() - nd) / N)
            d = min(abs(nd - t[0]), abs(nd - t[-1])) / np.median(np.diff(t))
            if d > 0.212:
                continue
            ck.append((k, cut, t, d, nd))
    if len(ck) < 5:
        return []
    levels = {}
    for k, cut, t, d, nd in ck:
        levels.setdefault(len(t), []).append((k, cut, t, d, nd))
    strong = [a for a in levels.values() if len({q[0] for q in a}) >= 3 and len({q[1] for q in a}) >= 2]
    if len(strong) != 1:
        return []
    group = strong[0]
    T = np.stack([t for k, c, t, d, n in group])
    T += np.rint((T[0].mean() - T.mean(1))[:, None] / N) * N
    mean = np.median(T, axis=0)
    if np.max(abs(T - mean)) > np.median(np.diff(mean)) * 0.055:
        return []
    small = count_minor(z, mean)
    if small is None:
        return []
    step, ix, contrast, support = small
    nd = needle / STEP + N * round((mean.mean() - needle / STEP) / N)
    ind = np.arange(len(mean)) * step
    seq = np.zeros(ind[-1] + 1)
    out = []
    for plane in sorted(set(q[0] for q in group)):
        if abs(plane - ix) < 12:
            continue
        major = np.median(T[[j for j, q in enumerate(group) if q[0] == plane]], axis=0)
        pitch = np.median(np.diff(major)) / step
        pos = np.interp(np.arange(len(seq)), ind, major)
        delta = min(abs(nd - major[0]), abs(nd - major[-1])) / pitch
        if delta > 1.065:
            continue
        out.append(
            dict(
                seq=seq,
                angles=pos * STEP,
                majors=ind,
                step=int(step),
                pitch=float(pitch * STEP),
                gap=float((N - major[-1] + major[0]) * STEP),
                tip=float(nd * STEP),
                delta=float(delta),
                arc_measurement="polar_support",
                major_radius=205 + plane,
                minor_radius=205 + ix,
                minor_contrast=round(contrast, 4),
                minor_support=round(support, 4),
            )
        )
    if len(out) < 2:
        return []
    return out
