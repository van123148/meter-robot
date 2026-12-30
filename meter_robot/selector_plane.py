"""Rectify a photographed rotary meter with the LCD baseline and the display-to-pivot direction.
The ring of mode legends remains the only source of the unit."""

import cv2, numpy as np


def view(image, center, w, theta, origin, aspect=0.93, size=452):
    vx = np.float64([np.cos(np.radians(theta)), np.sin(np.radians(theta))])
    vy = np.asarray(center) - origin
    # Columns map the nominal gauge plane to the observed (possibly skewed)
    # camera image. The grip and surrounding captions undergo the same warp.
    v = np.column_stack([vx * w, vy / aspect])
    s = round(size * 0.736)
    m = v / s
    mat = np.column_stack([m, np.asarray(center) - m @ np.array([size * 0.5, size * 0.5])])
    img = cv2.warpAffine(
        image, mat, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=1
    )
    return img, mat


def baseline(p, image):
    box = p.get("screen_bbox") or p.get("primary_row_bbox") or p.get("bbox")
    if box is None or len(box) != 4:
        return
    return np.array(image.shape[1::-1]) * (0.5 * np.array(box[:2]) + 0.5 * np.array(box[2:]))


def project(m, xy):
    return np.asarray(xy) @ m[:, :2].T + m[:, 2]
