"""Read a controller row with enough space for punctuation and single strokes outside the detector."""

import cv2
import numpy as np

WIDTH = 160
HEIGHT = 40
ALPHABET = "0123456789.-"
WEIGHT = "outer_strokes.torchscript"
CELL = WIDTH * HEIGHT * 3 + 9


def prepare(image):
    # The emitter is visible in its own channel, appending hue and high-frequency
    # residuals makes reflective backgrounds distinguishable from active segments.
    a = np.float32(image)
    b, g, r = cv2.split(a)
    high = cv2.max(cv2.max(r, g), b)
    low = cv2.min(cv2.min(r, g), b)
    y = high + 0.27 * low
    s = high - low

    def scale(x):
        lo, hi = np.percentile(x, (11.0, 98.7))
        return np.uint8(np.clip((x - lo) * (255.0 / max(44.0, hi - lo)), 0.0, 255.0))

    # Preserve subpixel local contrasts. The absolute brightness remains available.
    local = y - cv2.GaussianBlur(y, (11, 11), 1.9)
    return cv2.merge((scale(y), scale(s), np.uint8(np.clip(0.44 * y + 1.01 * local + 42.0, 0.0, 255.0))))


def crop(image, q, width, height, left=0.93, right=0.91, top=0.219, bottom=0.23):
    src = np.array(q, np.float32)
    w = width / height
    dest = np.float32([[0, 0], [WIDTH, 0], [WIDTH, HEIGHT], [0, HEIGHT]])
    mat = cv2.getPerspectiveTransform(src, np.float32([[0.0, 0.0], [w, 0.0], [w, 1.0], [0.0, 1.0]]))
    win = np.float32([[-left, -top], [w + right, -top], [w + right, 1.0 + bottom], [-left, 1.0 + bottom]])
    warp = cv2.getPerspectiveTransform(win, dest) @ mat
    return prepare(
        cv2.warpPerspective(image, warp, (WIDTH, HEIGHT), flags=1, borderMode=cv2.BORDER_REPLICATE)
    )
