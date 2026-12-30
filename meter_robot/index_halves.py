"""Create two aligned endpoint windows with a valid-image mask from handle geometry."""

import cv2, numpy as np


def pair(gray, mid, end, offset=0.0):
    """Normalize the grip but keep differences that are visible in just one direction."""
    r = np.linalg.norm(end)
    if r < 12:
        return
    tile = 48
    length = 1.037
    perp = np.array([-end[1], end[0]])
    y = mid + offset * perp
    marked = []
    valid = []
    for orient in [1.0, -1.0]:
        u = end * orient
        m = np.column_stack(
            [
                length * u / tile,
                length * perp / tile,
                y + 0.785 * u - (0.5 - 0.5 / tile) * length * (u + perp),
            ]
        )
        chip = cv2.warpAffine(gray, m, (tile, tile), flags=17, borderMode=cv2.BORDER_REPLICATE)
        h, w = gray.shape
        z = np.array([[0, 0, tile - 1, tile - 1], [0, tile - 1, tile - 1, 0], [1, 1, 1, 1]])
        q = m @ z
        if q.min() >= 1 and np.all(np.max(q, 1) < [w - 1, h - 1]):
            availability = np.full((tile, tile), 255, dtype=np.uint8)
        else:
            full = np.full(gray.shape, 255, dtype=np.uint8)
            availability = cv2.warpAffine(full, m, (tile, tile), flags=17, borderMode=0)
        marked.append(chip)
        valid.append(availability)
    return np.stack([marked, valid], 1)
