"""Separation of an LCD minus from annunciators immediately above the bar."""

import cv2
import numpy as np


def sign_proof(image, mapping, word, marks):
    if word.startswith("-") or len(word) < 4:
        return
    positions = np.array([t[3] for _, r in marks for t in r if t[1] == "-" and t[2] >= 0.16])
    if len(positions) < 4:
        return
    cells = np.array([p for c, p in zip(word, mapping["xy"]) if c.isdigit()])
    if len(cells) < 3:
        return
    ori = cells[-1] - cells[0]
    pitch = float(np.median(np.linalg.norm(np.diff(cells, axis=0), axis=1)))
    if pitch < 14:
        return
    axis = ori / np.linalg.norm(ori)
    normal = np.array([-axis[1], axis[0]])
    pos = np.median(positions, axis=0)
    offset = (cells[0] - pos) @ axis / pitch
    if not 0.45 < offset < 1.8 or abs((cells[0] - pos) @ normal / pitch) > 0.18:
        return
    radius = np.linalg.norm(positions - pos, axis=1) / pitch
    if np.mean(radius < 0.071) < 0.60:
        return
    delta = np.arange(-22, 23) / 52.0
    coords = pos + pitch * axis * delta[None, :, None] + pitch * normal * delta[:, None, None]
    if coords.min() < 0 or (coords >= image.shape[1::-1]).any():
        return
    patch = cv2.remap(image, np.float32(coords), None, cv2.INTER_CUBIC)
    gray = cv2.cvtColor(patch, 6).astype("f") if patch.ndim == 3 else patch.astype("f")
    return gray, pitch, pos, axis, normal, offset


def horizontal_bar(image, mapping, word, marks, contrast):
    info = sign_proof(image, mapping, word, marks)
    if info is None:
        return
    g, pitch, pos, axis, normal, offset = info
    # Measure a short, flat, isolated depression on the central scan line.
    # Require a separation from the mode text above AND another boundary
    # below the line. A dark bezel has no comparable upper/lower whitening.
    body = g[12:32, 17:28].mean(1)
    cy = int(np.argmin(body[5:14])) + 17
    center = float(g[cy - 1 : cy + 2, 17:28].mean())
    top = g[cy - 9 : cy - 2, 17:28].mean(1)
    low = g[cy + 3 : cy + 10, 17:28].mean(1)
    a = int(top.argmax()) + cy - 9
    b = int(low.argmax()) + cy + 3
    depth1 = float(top.max() - center)
    depth2 = float(low.max() - center)
    if min(depth1, depth2) < max(5.0, 0.125 * contrast):
        return
    shoulder = g[cy - 1 : cy + 2].mean(0)
    above = g[a - 1 : a + 2].mean(0)
    below = g[b - 1 : b + 2].mean(0)
    on = ((above - shoulder) > 0.35 * depth1) & ((below - shoulder) > 0.35 * depth2)
    on &= shoulder < center + 0.62 * min(depth1, depth2)
    changes = np.flatnonzero(np.diff(np.r_[False, on, False])).reshape(-1, 2)
    spans = [(l, r) for l, r in changes if l <= 20 and r >= 24 and 10 <= r - l <= 31]
    if len(spans) != 1:
        return
    l, r = spans[0]
    if l < 4 or r >= 41 or abs((l + r) / 2 - 22) > 4:
        return
    left = float(shoulder[l - 4 : l].mean() - center)
    right = float(shoulder[r : r + 4].mean() - center)
    if min(left, right) < 0.61 * min(depth1, depth2):
        return
    ridge = g[:, l + 2 : r - 2].mean(1)
    narrow = np.where(ridge[a : b + 1] < center + 0.51 * min(depth1, depth2))[0]
    if len(narrow) < 2 or np.ptp(narrow) + 1 > min(12, 0.51 * (r - l)):
        return
    # Check the cross section as well as the horizontal profile. A printed
    # '+' is just as dark on the midline but a stem crosses both shoulders.
    # Work in pitch coordinates so rotated displays receive the same test.
    mid = int(round((l + r - 1) / 2))
    guard = max(3, int(np.ceil((np.ptp(narrow) + 1) / 2)) + 1)
    depth = min(depth1, depth2)
    for col in range(mid - 2, mid + 3):
        flank = g[:, [l + 1, l + 2, r - 3, r - 2]].mean(1)
        stem = g[:, col - 1 : col + 2].mean(1)
        cross = (flank - stem > max(3.0, 0.35 * depth)) & (stem < center + 0.54 * depth)
        if (
            cross[cy - guard - 3 : cy - guard + 1].sum() >= 2
            and cross[cy + guard : cy + guard + 4].sum() >= 2
        ):
            return
    # A large brightness change within the bar also suggests a mode icon.
    if np.std(shoulder[l + 2 : r - 2]) > 0.45 * min(depth1, depth2):
        return
    coord = pos + normal * pitch * ((cy - 22.0) / 52.0) + axis * pitch * ((0.5 * (l + r) - 22.0) / 52.0)
    return dict(
        xy_normalized=(coord / image.shape[1::-1]).round(7).tolist(),
        depth_above=round(depth1, 2),
        depth_below=round(depth2, 2),
        width=round((r - l) / 52, 3),
        height=round((np.ptp(narrow) + 1) / 52, 3),
        offset=round(float(offset), 3),
    )
