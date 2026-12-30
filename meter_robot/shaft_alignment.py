"""Check visible shaft ink against a centre inferred from the graduation fan."""
import cv2
import numpy as np

from .sector_print import gradients, graduation_ring, needle_lines


def scale_geometry(photo, labels):
    """Use many graduation edges, independently of any proposed needle root."""
    features = gradients(photo)
    if features is None:
        return None
    size = np.array(photo.shape[1::-1], dtype=float)
    scaled = np.array(features[0].shape[::-1]) / size
    ring = graduation_ring(features, [(v, p * scaled) for v, p in labels], 3)
    if ring is None:
        return None
    center, radius, ticks, _ = ring
    gray, mid, directions, normals, lengths = features
    recovered = needle_lines(gray, mid, normals, directions, lengths, center, radius)
    return dict(center=center / scaled, radius=float(radius / scaled[0]),
                ticks=len(ticks),
                recovered=[(float(q[0]), q[2] / scaled, q[3] / scaled) for q in recovered])


def visible_shaft(photo, tip, base, center, radius):
    """Require a substantial visible radial stroke; its actual pivot may be hidden.

    The supplied candidate base sets only the line direction. It cannot set the
    centre or shorten the verification interval to a tiny printed graduation.
    """
    tip, base, center = np.asarray([tip, base, center], dtype=float)
    delta = tip - base
    length = np.linalg.norm(delta)
    if radius < 35 or length < 4:
        return None
    direction = delta / length
    side = np.array([-direction[1], direction[0]])
    offset = float((base - center) @ side)
    if abs(offset) > .08 * radius or (tip - center) @ direction < .65 * radius:
        return None
    foot = center + offset * side
    depths = np.linspace(.22, 1.02, 97)
    along = foot + depths[:, None] * radius * direction
    offsets = np.array([-.065, -.042, -.012, 0, .012, .042, .065]) * radius
    grid = (along[:, None] + offsets[None, :, None] * side).astype('f')
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype('f')
    blue, green, red = cv2.split(photo.astype('f'))
    chroma = red - np.maximum(blue, green)
    def sample(channel):
        return cv2.remap(channel, grid[:, :, 0], grid[:, :, 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    light, color = sample(gray), sample(chroma)
    dark = np.minimum(light[:, :2].mean(1), light[:, -2:].mean(1)) - light[:, 2:5].mean(1)
    red_ink = color[:, 2:5].mean(1) - np.maximum(color[:, :2].mean(1), color[:, -2:].mean(1))
    signal = np.maximum(dark / 10., red_ink / 6.)
    inside = ((grid >= 0) & (grid < np.array(gray.shape[::-1]) - 1)).all(axis=(1, 2))
    supported = (signal >= 1.) & inside
    # Seven adjacent windows cover 0.28 radius, with small antialiasing gaps
    # allowed. A major tick confined to the outer ring cannot pass this test.
    blocks = np.array([np.mean(a) >= .85 for a in np.array_split(supported, 20)])
    runs = np.split(np.flatnonzero(blocks), np.where(np.diff(np.flatnonzero(blocks)) > 1)[0] + 1)
    valid = [run for run in runs if len(run) >= 7 and run[0] <= 12]
    if not valid:
        return None
    run = max(valid, key=len)
    inner = .22 + .8 * run[0] / 20
    outer = .22 + .8 * (run[-1] + 1) / 20
    return dict(center_offset_fraction=abs(offset) / radius,
                visible_radius_interval=[float(inner), float(outer)],
                base=foot + inner * radius * direction)
