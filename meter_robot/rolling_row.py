"""Decode a counter row from the joint window / digit detector.

Only the image and the predicted window enter this module. The two zooms
sample one network and are correlated observations, not independent votes.
"""
import cv2
import numpy as np


def detect_row(locator, image, window, device):
    """Look at the native pixels on either side of the predicted aperture."""
    x, y, right, bottom = window
    views, transforms = [], []
    for width in (224, 320):
        scale = width / (right - x)
        dx = 192 - scale * (right + x) / 2
        dy = 112 - scale * (bottom + y) / 2
        mat = np.float32([[scale, 0, dx], [0, scale, dy]])
        views.append(cv2.warpAffine(image, mat, (384, 224), borderValue=(114, 114, 114)))
        transforms.append((np.array([dx, dy, dx, dy]), scale))
    # Ultralytics retains predictor settings, including the previous window filter.
    results = locator.predict(views, imgsz=384, classes=list(range(1, 11)),
                              conf=.05, iou=.45, agnostic_nms=True,
                              device=device, verbose=False)
    detections = []
    for result, (offset, scale) in zip(results, transforms):
        rows = result.boxes.data.cpu().numpy()
        digits = rows[rows[:, 5] > 0].copy()
        digits[:, :4] = (digits[:, :4] - offset) / scale
        detections.append(digits)
    return merge_row(np.vstack(detections), window)


def merge_row(detections, window):
    """Fuse coincident detections, then check for missing wheels and stray text."""
    x, y, right, bottom = window
    if len(detections) < 3:
        return None
    centers = (detections[:, :2] + detections[:, 2:4]) / 2
    # Permit the end glyphs to extend into the context. A window proposal
    # can truncate a narrow leading or trailing wheel.
    margin = .75 * np.median(detections[:, 2] - detections[:, 0])
    inside = ((centers >= (x - margin, y)) & (centers <= (right + margin, bottom))).all(axis=1)
    rows = detections[inside]
    if len(rows) < 3:
        return None
    widths = rows[:, 2:4] - rows[:, :2]
    centers = centers[inside]
    groups = []
    unused = np.ones(len(rows), dtype=bool)
    for i in np.argsort(-rows[:, 4]):
        if not unused[i]:
            continue
        overlap = (np.abs(centers - centers[i]) < .5 * np.minimum(widths[i], widths)).all(axis=1)
        mask = overlap & unused
        unused[mask] = False
        votes = rows[mask]
        if not len(votes) or (len(votes) < 2 and rows[i, 4] < .20):
            continue
        bbox = np.average(votes[:, :4], weights=votes[:, 4], axis=0)
        scores = np.bincount(votes[:, 5].astype(int) - 1, weights=votes[:, 4], minlength=10)
        groups.append((bbox, scores / len(votes)))
    if not 3 <= len(groups) <= 12:
        return None
    boxes, scores = map(np.stack, zip(*groups))
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    order = centers[:, 0].argsort()
    centers = centers[order]
    axis = centers[-1] - centers[0]
    axis /= max(1., np.linalg.norm(axis))
    normal = np.array([-axis[1], axis[0]])
    distances = np.diff(centers @ axis)
    pitch = np.median(distances)
    height = np.median(boxes[:, 3] - boxes[:, 1])
    if (min(pitch, height) < 4 or distances.min() < .5 * pitch or distances.max() > 1.65 * pitch
            or np.ptp(centers @ normal) > .6 * height
            or max(centers[0, 0] - x, right - centers[-1, 0]) > 1.25 * pitch):
        return None
    return boxes[order], scores[order], axis, pitch, height


def wheel_tiles(image, row):
    """Deskew around each wheel center. Keep a taller view for carry detection."""
    boxes, _, axis, pitch, height = row
    normal = np.array([-axis[1], axis[0]])
    tiles = []
    for x, y, right, bottom in boxes:
        center = np.array([x + right, y + bottom]) / 2
        a = axis * pitch
        b = normal * np.clip(bottom - y, .85 * height, 1.2 * height)
        for scale in (1., 1.25):
            mat = np.column_stack((a / 32, b * scale / 48, center - (a + b * scale) / 2))
            tiles.append(cv2.warpAffine(image, mat, (32, 48),
                         flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return tiles
