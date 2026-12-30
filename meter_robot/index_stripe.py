"""Find a recessed contrasting line near one end of a selector under oblique viewing."""

import cv2, math
import numpy as np


def bright_line(image, g, phi):
    r = g["r"]
    mid = np.asarray(g["mid"])
    if r < 30:
        return []
    axis = np.asarray([math.cos(math.radians(phi)), math.sin(math.radians(phi))])
    up = np.array([-axis[1], axis[0]])
    affine = np.column_stack([axis * r / 100.0, up * r / 100.0, mid + r * (0.45 * axis - 0.62 * up)])
    tile = cv2.warpAffine(image, affine, (114, 125), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    if tile.ndim == 3:
        tile = cv2.cvtColor(tile, 6)
    smooth = cv2.GaussianBlur(tile, (3, 3), 0.6)
    ret = []
    for plane in (smooth, 255 - smooth):
        if np.ptp(plane) < 80:
            continue
        b = cv2.morphologyEx(
            plane, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
        )
        for level in (36, 62, 91):
            m = np.uint8(b > level)
            count, labels, s, centers = cv2.connectedComponentsWithStats(m)
            for i, (x, y, w, h, n) in enumerate(s[1:], 1):
                if n < 34 or n > 370 or w < 10 or w > 37 or n < 0.32 * w * h:
                    continue
                if min(x, y) < 3 or x + w >= 111 or y + h >= 122:
                    continue
                p, q = centers[i]
                radial = np.hypot(p + 45, q - 62) / 100.0
                if not 0.682 < radial < 1.27:
                    continue
                offset = np.degrees(np.arctan2(q - 62, p + 45))
                if abs(offset) > 24:
                    continue
                pos = np.transpose(np.where(labels == i))[:, ::-1]
                s1, s2 = np.linalg.eigh(np.cov(pos.T))
                v = s2[:, -1]
                if v[0] < 0:
                    v = -v
                theta = np.degrees(np.arctan2(v[1], v[0]))
                coords = (pos - [p, q]) @ np.column_stack([v, [-v[1], v[0]]])
                long, short = np.ptp(coords, axis=0) + 1.0
                if abs(theta) > 39 or abs(theta - offset) > 32 or long / short < 1.41 or long / short > 6:
                    continue
                if n < 0.52 * long * short or not 3.5 <= short <= 15.8:
                    continue
                contrast = np.percentile(b[labels == i], 45)
                if contrast < 51:
                    continue
                midline = np.linspace(-0.33 * long, 0.33 * long, 9)[:, None] * v
                xy = midline + [p, q]
                flank = xy[:, None, :] + np.array([-0.92, 0.92])[None, :, None] * short * [-v[1], v[0]]
                if flank.min() < 0 or np.any(flank >= plane.shape[::-1]):
                    continue
                color = (
                    cv2.remap(plane, np.float32(xy[:, None, :]), None, cv2.INTER_LINEAR)
                    .astype("f")
                    .reshape(-1)
                )
                adj = cv2.remap(plane, np.float32(flank), None, cv2.INTER_LINEAR).astype("f")
                intensity = float(np.median(color - adj.max(1)))
                if intensity < 39:
                    continue
                position = affine @ [p, q, 1.0]
                if min(position) < 0.18 * r or np.min(image.shape[1::-1] - position) < 0.18 * r:
                    continue
                ret.append(
                    dict(
                        xy=position,
                        angle=(phi + offset + 180) % 360.0 - 180.0,
                        bright=plane is smooth,
                        delta=round(intensity, 2),
                        depth=round(float(contrast), 2),
                        length=round(float(long), 2),
                        width=round(float(short), 2),
                        radius=round(float(radial), 3),
                        tilt=round(float(theta), 1),
                    )
                )
    out = []
    for q in sorted(ret, key=lambda q: -q["delta"]):
        if all(np.linalg.norm(z["xy"] - q["xy"]) > 0.083 * r for z in out):
            out.append(q)
    return out
