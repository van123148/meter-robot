"""Views of the physical LCD row with room for clipped end strokes."""

import cv2
import numpy as np

WIDTH = 160
HEIGHT = 40
ALPHABET = "0123456789.-"
WEIGHT = "reflective_band.torchscript"
CELL = WIDTH * HEIGHT * 3 + 9


def grey_stack(band):
    a = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY) if band.ndim == 3 else band
    dark, light = np.percentile(a, (4.4, 79.0))
    span = max(float(light - dark), 12.0)
    y = (np.float32(light) - a.astype("f")) / span
    bg = cv2.GaussianBlur(y, (19, 15), 3.4)
    target = cv2.GaussianBlur(y, (3, 3), 0.54)
    gain = target - bg
    # Keep the subpixel signal aligned with the darker digit strokes and
    # avoid binarizing inactive segments into apparently solid black bars.
    ink = np.uint8(np.clip(194.0 * y + 24.0, 0.0, 255.0))
    edges = np.uint8(np.clip(202.0 * gain + 92.0, 0.0, 255.0))
    depth = np.uint8(np.clip(255.0 - 0.762 * a + 69.0 * gain, 0.0, 255.0))
    return cv2.merge((ink, edges, depth))


def sample(image, quad, width, height, left=0.485, right=0.517, top=0.182, bottom=0.187, interpolation=1):
    v = float(width) / max(float(height), 0.001)
    src = np.float32(quad)
    mat = cv2.getPerspectiveTransform(src, np.float32([[0, 0], [v, 0], [v, 1], [0, 1]]))
    box = np.float32([[-left, -top], [v + right, -top], [v + right, 1 + bottom], [-left, 1 + bottom]])
    out = np.float32([[0.0, 0.0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]])
    transform = cv2.getPerspectiveTransform(box, out) @ mat
    return cv2.warpPerspective(
        image, transform, (WIDTH, HEIGHT), flags=interpolation, borderMode=cv2.BORDER_REPLICATE
    )
