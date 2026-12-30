"""Verify LCD marks in the original pixel coordinates using local centres.
This head sees a rectified strip but has no access to the CTC transcript.
"""

import cv2
import numpy as np
from .reflective_stack import ALPHABET, WIDTH, HEIGHT, sample, grey_stack
from .reflective_lcd import WINDOWS, digits

LANDMARKS = "glass_landmarks.torchscript"


def inverse(d, opt):
    left, right, up, down = opt[:4]
    v = d["width"] / d["height"]
    x0 = left * WIDTH / (left + right + v)
    x1 = WIDTH - right * WIDTH / (left + right + v)
    y0 = up * HEIGHT / (up + down + 1.0)
    y1 = HEIGHT - down * HEIGHT / (up + down + 1.0)
    src = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return cv2.getPerspectiveTransform(src, np.float32(d["poly"]))


def locate(net, frame, group, expired, options=WINDOWS):
    import torch
    from torch.nn import functional as F

    n = min(len(group), 7)
    out = []
    for ix in range(0, n, 4):
        if expired():
            return []
        patches = []
        maps = []
        for d in group[ix : min(ix + 4, n)]:
            if d["height"] <= 0 or d["width"] <= 0:
                return []
            for opt in options:
                strip = sample(frame, d["poly"], d["width"], d["height"], *opt)
                patches.append(grey_stack(strip))
                maps.append(inverse(d, opt))
        with torch.inference_mode():
            z = net(torch.from_numpy(np.stack(patches)).permute(0, 3, 1, 2).float().div_(255.0))
            heat = z[:, :3].sigmoid()
            pos = (heat == F.max_pool2d(heat, 3, 1, 1)) & (heat > 0.15)
            confidence, indices = z[:, 5:].softmax(1).max(1)
            b, k, y, x = (pos & (confidence > 0.56).unsqueeze(1)).nonzero(as_tuple=True)
            label = indices[b, y, x]
            px = 4 * (z[b, 3, y, x] + x + 0.5)
            py = 4 * (z[b, 4, y, x] + y + 0.5)
            prob = confidence[b, y, x] * heat[b, k, y, x]
        result = [[] for _ in maps]
        points = np.stack([px.numpy(), py.numpy(), np.ones(len(x))], axis=1)
        xyz = np.einsum("ijk,ik->ij", np.stack(maps)[b.numpy()], points)
        for i, f, cat, pt, score, u in zip(
            b.tolist(), label.tolist(), k.tolist(), xyz, prob.tolist(), px.tolist()
        ):
            if (
                cat != (0 if f < 10 else 1 if f == 11 else 2)
                or not np.isfinite(pt).all()
                or abs(pt[2]) < 1.0e-6
            ):
                continue
            result[i].append((u, ALPHABET[f], round(score, 4), pt[:2] / pt[2]))
        for j, r in enumerate(result):
            out.append((ix + j // len(options), sorted(r, key=lambda m: m[0])))
    return out


def localized_text(items, threshold=0.44):
    return "".join(t[1] for t in items if t[2] >= threshold)


def consensus(items, word):
    rows = []
    for ix, r in items:
        q = [t for t in r if t[2] >= 0.44]
        if not q or "".join(t[1] for t in q) != word:
            continue
        rows.append((ix, q))
    if not rows:
        return
    xy = np.asarray([[t[3] for t in row] for ix, row in rows])
    center = np.median(xy, axis=0)
    errors = np.linalg.norm(xy - center, axis=2)
    conf = np.array([[t[2] for t in row] for ix, row in rows])
    return dict(
        text=word,
        poses=len(set(i for i, r in rows)),
        detections=len(rows),
        frames=len(items),
        xy=center,
        stability=np.percentile(errors, 80, axis=0),
        minimum=float(np.median(conf.min(1))),
        median=np.median(conf, axis=0),
        votes=[i for i, r in rows],
    )


def visible_dot(image, word, mapping, height):
    """Demand a projected dark island at the baseline and a measured contrast.
    An inactive electrode or a shadow at the bezel alone cannot insert a dot.
    """
    if word.count(".") != 1 or height < 12 or len(digits(word)) < 3:
        return
    i = word.index(".")
    if not i or not word[i - 1].isdigit() or i == len(word) - 1:
        return
    obs = mapping["xy"]
    cells = np.array([c for c, s in zip(obs, word) if s.isdigit()])
    span = cells[-1] - cells[0]
    length = np.linalg.norm(span)
    if length < 0.61 * height:
        return
    axis = span / length
    normal = np.array([-axis[1], axis[0]])
    ahead = np.diff(cells @ axis) / height
    if min(ahead) < 0.167 or max(ahead) > 1.38 or np.ptp(cells @ normal) > 0.19 * height:
        return
    center = obs[i]
    h = float((center - cells.mean(0)) @ normal / height)
    pos = (center - obs[i - 1]) @ axis / ((obs[i + 1] - obs[i - 1]) @ axis)
    if not 0.28 <= h <= 0.68 or not 0.018 <= pos <= 0.925:
        return
    # Work in a tiny patch at the native resolution. Sample the adjacent
    # shoulder in 12 directions so a lone long vertical edge is insufficient.
    x, y = np.rint(center).astype(int)
    size = max(5, int(np.ceil(0.24 * height)))
    if x < size or y < size or x + size >= image.shape[1] or y + size >= image.shape[0]:
        return
    patch = image[y - size : y + size + 1, x - size : x + size + 1]
    if patch.ndim == 3:
        patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    scale = float(np.clip(height * 0.117, 2.4, 18.0))
    vec = np.exp((2.0j * np.pi / 12) * np.arange(12))
    unit = np.vstack([vec.real, vec.imag]).T
    offsets = np.concatenate([np.zeros((1, 2)), 0.26 * scale * unit, 0.52 * scale * unit[::2]])
    trial = center + offsets
    circle = np.r_[np.zeros((1, 2)), 0.23 * scale * unit[::2], 0.82 * scale * unit, 1.1 * scale * unit]
    xy = np.float32(circle[None, :, :] + trial[:, None, :] + [size - x, size - y])
    vals = cv2.remap(patch, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype("f")
    dark = vals[:, :7].mean(1)
    flank = vals[:, 7:].reshape(len(vals), 2, 12).mean(1)
    delta = flank - dark[:, None]
    depths = np.median(delta, axis=1)
    score = depths + 0.35 * np.percentile(delta, 18, axis=1) - 2 * np.linalg.norm(offsets, axis=1) / scale
    index = int(np.argmax(score))
    count = int((delta[index] > 4.5).sum())
    depth = float(depths[index])
    if count < 8 or depth < 8.0:
        return
    return dict(
        xy=trial[index].round(3).tolist(),
        depth=round(depth, 2),
        sectors=count,
        gap=round(float(pos), 3),
        below=round(h, 3),
        after=sum(v.isdigit() for v in word[:i]),
    )


def tone(image, group):
    d = group[0]
    a = sample(image, d["poly"], d["width"], d["height"], 0, 0, 0, 0, 1)
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    lo, med, bg = np.percentile(a, [5, 50, 87])
    return float(bg - lo), float((med - lo) / max(1.0, bg - lo))
