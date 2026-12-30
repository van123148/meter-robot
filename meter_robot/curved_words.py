"""Optically read whole unit words on oblique dials and along a curved baseline."""

import cv2
import numpy as np
import math
import io
from functools import lru_cache

WEIGHT = "curved_units.torchscript"
LABELS = ("A", "mA", "µA", "kA", "V", "mV", "µV", "kV", "?")


@lru_cache(1)
def model(path):
    import torch

    return torch.jit.load(io.BytesIO(path.read_bytes()), map_location="cpu").eval()


@lru_cache(1)
def bounds():
    y, x = np.mgrid[:56, :168]
    return ((x + 0.5) / 168.0 - 0.5).astype("f"), ((y + 0.5) / 56.0 - 0.5).astype("f")


def sample(image, point, angle, width, height, inv_radius=0.0):
    u = np.array([math.cos(angle), math.sin(angle)])
    v = np.array([-u[1], u[0]])
    x, y = bounds()
    q = x * width
    s = y * height + 0.5 * inv_radius * q * q
    xy = point + u * q[:, :, None] + v * s[:, :, None]
    img = cv2.remap(image, np.float32(xy), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def read(net, imgs, expired=lambda: False):
    import torch

    labels = []
    with torch.inference_mode():
        for i in range(0, len(imgs), 48):
            if expired():
                return []
            data = torch.from_numpy(np.array(imgs[i : i + 48])[:, None]).float() / 255.0
            prob, idx = net(data).softmax(-1).max(-1)
            labels.extend((LABELS[k], round(z, 6)) for k, z in zip(idx.tolist(), prob.tolist()))
    return labels


def legends(image, pt, angle, width, folder, expired, centered=False, curved=False):
    """Test several widths and baselines around one proposed word."""
    if expired() or not (folder / WEIGHT).is_file():
        return []
    u = np.array([math.cos(angle), math.sin(angle)])
    v = np.array([-u[1], u[0]])
    r = (0.49, 0.68, 0.86, 1.085) if not centered else (0.33, 0.43, 0.55, 0.66)
    h = (0.13, 0.209, 0.316) if not centered else (0.084, 0.124, 0.187)
    if not curved:
        offsets = (0.0, -0.033, 0.033)
    else:
        offsets = (0.0, -0.011, 0.026, -0.028)
    batch = []
    for w in r:
        for y in h:
            for shift in offsets:
                for dt in [0.0, 0.09, -0.09] if not curved else [0.0, 0.054, -0.054]:
                    if expired():
                        return []
                    center = pt + v * width * shift
                    batch.append(
                        (w, y, shift, dt, sample(image, center, angle + dt, width * w, width * y, curved))
                    )
    z = read(model(folder / WEIGHT), [item[-1] for item in batch], expired)
    return [(*item[:4], s, q) for item, (s, q) in zip(batch, z)]


def arc(image, row):
    ev = row.get("graduation_evidence") or {}
    if row.get("kind") != "pointer" or row.get("value") is None:
        return
    if not (52 < ev.get("sweep_deg", 0) < 140):
        return
    anchors = ev.get("anchors") or []
    if len(anchors) < 4:
        return
    tt = [d.get("tick") for d in anchors]
    if np.shape(tt) != (len(anchors), 2) or np.shape(row.get("pivot_xy_normalized")) != (2,):
        return
    wh = np.array(image.shape[1::-1])
    o = np.array(row["pivot_xy_normalized"]) * wh
    q = np.asarray(tt) * wh
    u = q[-1] - q[0]
    if u[0] < 0:
        u = -u
    length = np.linalg.norm(u)
    if length < 67:
        return
    u = u / length
    v = np.array([-u[1], u[0]])
    if abs(u[1]) > 0.54 or not (min((o - q) @ v) > 0.217 * length):
        return
    # Local quadratic fit to the printed arc avoids assuming a front-on circle.
    mid = 0.5 * (q[0] + q[-1])
    dx = (q - mid) @ u
    dy = (q - mid) @ v
    if not all(x > 0 for x in np.diff(dx)) and not all(x < 0 for x in np.diff(dx)):
        return
    c, m, h = np.polyfit(dx, dy, 2)
    if (
        abs(m) > 0.16
        or c * length < 0.33
        or c * length > 2.6
        or np.std(c * dx * dx + m * dx + h - dy) > 0.022 * length
    ):
        return
    if not np.isfinite([m, c, h]).all():
        return
    pt = mid + v * (h - 0.123 * length)
    if np.min(np.minimum(pt, wh - pt)) < 0.06 * length:
        return
    return pt, math.atan2(u[1], u[0]) + m, float(length), float(c * 1.5)


def confirm(image, pt, theta, w, folder, expired, curved=0.0, arc_words=False):
    """Require consistency across vertical shifts, word heights and baseline angles."""
    if w < 46 or not np.isfinite([*pt, theta, w, curved]).all():
        return
    ops = legends(image, pt, theta, w, folder, expired, arc_words, curved)
    signals = [z for z in ops if z[-2] != "?" and z[-1] > 0.985]
    if len(signals) < 9 or len({z[-2] for z in signals}) != 1:
        return
    word = signals[0][-2]
    # A short centre crop can see just AMPERES within MILLIAMPERES.
    # Only prefer a longer word when the full prefix itself is observed
    # repeatedly on wider views. A plausible prefix on a full view vetoes
    # a bare unit, even if the latter has more votes.
    for size, _, _, _, other, prob in ops:
        if other in ("?", word) or prob <= 0.94:
            continue
        if (
            arc_words
            and len(word) > 1
            and word[-1] == other
            and len(signals) >= 16
            and size < 0.66 * min(z[0] for z in signals)
            and prob < 0.97
        ):
            continue
        return
    quality = float(np.median([z[-1] for z in signals]))
    evidence = [len(set(z[j] for z in signals)) for j in range(4)]
    if min(evidence[1:]) < 2 or quality < 0.993:
        return
    if not arc_words and evidence[0] < 2:
        return
    avg = np.array([z[:4] for z in signals])
    mx, dy, shift, dt = np.median(avg, axis=0)
    u = np.array([np.cos(theta), np.sin(theta)])
    v = np.array([-u[1], u[0]])
    c = pt + v * shift * w
    # Check the native contrast. An entirely saturated, flat badge
    # must not be interpreted through the model's language prior.
    gray = sample(image, c, theta + dt, mx * w, dy * w, curved)
    if np.ptp(np.percentile(gray, [3, 97])) < 18:
        return
    dh = (mx * w) ** 2 * abs(curved) * 0.125
    ext = abs(u) * mx * 0.5 * w + abs(v) * (0.5 * dy * w + dh)
    bounds = np.r_[c - ext, c + ext] / np.tile(image.shape[1::-1], 2)
    if min(bounds) < 0.0 or max(bounds) > 1.0:
        return
    info = dict(
        unit=word,
        reads=len(signals),
        angles=evidence[3],
        heights=evidence[1],
        positions=evidence[2],
        full_word_quality=round(quality, 5),
        curve_per_pixel=round(float(curved), 7),
        angle_deg=round(math.degrees(theta + dt), 3),
    )
    return (
        word,
        bounds.tolist(),
        "whole_printed_unit_on_arc" if arc_words else "whole_printed_unit_on_face",
        info,
    )
