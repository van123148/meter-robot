"""Synthesise lit LED rows including all-dark and partially occupied 7-segment modules.
The visible active sequence may start or end anywhere. False friends include
non-emitting 8s, cropped letters, status lamps and split neighbouring rows.
"""

import numpy as np, cv2


def signal_views(image):
    """One global black/white calibration per sample, plus active light and opponent colour."""
    a = image.astype(np.float32)
    b, g, r = cv2.split(a)
    vmax = np.maximum(np.maximum(g, r), b)
    vmin = np.minimum(np.minimum(g, r), b)

    def normalized(x, low=9, high=98):
        # Avoid an amplification of sensor noise when emission has no contrast.
        lo, hi = np.percentile(x, (low, high))
        return np.uint8(np.clip((x - lo) * (255.0 / max(48.0, hi - lo)), 0.0, 255.0))

    # R,G overlap (amber) has high chroma. White hot cores are not suppressed.
    sat = vmax - vmin
    heat = vmax + 0.33 * vmin + 0.08 * sat
    return np.stack(
        [normalized(heat), normalized(sat, 20, 97), np.uint8(np.clip(0.67 * vmax + 0.33 * vmin, 0, 255))],
        -1,
    )


WIDTH = 112
HEIGHT = 32
ALPHABET = "0123456789.-"
CELLSIZE = 9 + HEIGHT * WIDTH * 3


def when_lit(a):
    return signal_views(cv2.resize(a, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA))
