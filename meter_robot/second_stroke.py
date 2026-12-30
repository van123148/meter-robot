"""Reject multiple contacts even if a printed word interrupts the edge of a hand."""

import numpy as np


def conflicting_core(gray, axis, step, row):
    # Examine columns across the entire extended polar strip. An ordinary
    # graduation cannot reach either of the first two support intervals.
    y = np.arange(row - round(3.4 * step), row - round(0.73 * step))
    c = np.arange(16, gray.shape[1] - 16, 2)
    c = c[abs(c - axis) > 0.69 * step]
    if len(c) == 0:
        return False
    for deriv in (0.0, -0.083, 0.083, -0.164, 0.164):
        x = c[None, :] + np.rint(deriv * (y - row))[:, None].astype(int)
        mask = (x.min(0) >= 13) & (x.max(0) < gray.shape[1] - 13)
        if not mask.any():
            continue
        x = x[:, mask]
        ys = y[:, None]
        stroke = gray[ys, x].astype("f")
        shoulder = np.minimum(gray[ys, x - 12], gray[ys, x + 12])
        gap = shoulder - stroke
        ok = gap > 37
        # Require a long streak, terminal support at the scale and a
        # generally aligned trace above and below a crossing inscription.
        valid = (ok.mean(0) > 0.63) & (ok[-16:].mean(0) > 0.8) & (ok[:14].mean(0) > 0.78)
        valid &= np.median(gap, axis=0) > 51
        for mid in c[mask][valid]:
            if min(mid, gray.shape[1] - 1 - mid) < step + 1:
                continue
            ids = np.r_[mid - step : mid - 8, mid + 9 : mid + step + 1]
            # Check darker line bordered by lighter material.
            trace = gray[row - step : row, ids].astype("f")
            dip = np.minimum(trace[:4].mean(0), trace[-4:].mean(0)) - trace[5:-5].min(0)
            if (dip > 18).mean() > 0.56:
                return True
    return False
