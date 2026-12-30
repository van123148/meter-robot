"""Verify a live shaft against the printed scale and a second, possibly coloured index."""

import cv2
import numpy as np

WEIGHT = "sector_axis.torchscript"
POINTS = (
    "pivot",
    "crossing",
    "ink_end",
    "visible",
    "first",
    "last",
    "label_first",
    "label_last",
    "label_next",
    "major_next",
    "minor_next",
    "unit",
    "marker",
    "middle",
)
FLAGS = (
    "valid",
    "coaxial_index",
    "starts_zero",
    "nonzero",
    "start_hidden",
    "inside",
    "actual_colour",
    "palette",
    "square",
    "compressed",
    "marked",
    "centre_zero",
    "inverted",
    "short",
)
D = 160

from .optical_inference import load as load


def geometry(net, image, box, expired, extended=False, *, count=14):
    import torch

    lim = np.array(image.shape[1::-1])
    l, t, r, b = np.asarray(box) * np.tile(lim, 2)
    size = max(r - l, b - t)
    if not (min(r - l, b - t) >= 29 and size >= 58 and 0.41 < (r - l) / (b - t) < 4.7):
        return
    center = np.array([l + r, t + b]) * 0.5
    frames = []
    mats = []
    variants = [
        (1.14, 0.0, 0.0, 0.0),
        (1.0, 0.024, -0.018, 0.02),
        (1.29, -0.028, 0.038, -0.025),
        (1.08, -0.047, -0.018, 0.021),
        (1.18, 0.055, 0.026, -0.04),
    ]
    if extended:
        variants += [(0.91, 0.009, -0.014, 0.008), (1.46, -0.01, 0.038, 0.012)]
    for zoom, theta, dx, dy in variants:
        if expired():
            return
        m = cv2.getRotationMatrix2D((0.0, 0.0), theta * 57.29578, size * zoom / D)
        m[:, 2] = center + np.array([dx, dy]) * size - m[:, :2] @ [D * 0.5, D * 0.5]
        a = cv2.warpAffine(
            image, m, (D, D), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        frames.append(a)
        mats.append(m)
    if expired():
        return
    with torch.inference_mode():
        batch = torch.from_numpy(np.asarray(frames)).permute(0, 3, 1, 2).float().div_(255.0)
        z, quality = net(batch)
        B = len(frames)
        prob, idx = z[:, :count].sigmoid().flatten(2).max(-1)
        delta = (
            z[:, count:]
            .reshape(B, count, 2, -1)
            .gather(-1, idx[:, :, None, None].expand(-1, -1, 2, 1))
            .squeeze(-1)
        )
        xy = 4.0 * (torch.stack([idx % 40, idx // 40], -1) + delta + 0.5)
        q = quality.sigmoid().numpy()
        xy = xy.numpy()
        scores = prob.numpy()
    all_xy = np.einsum(
        "nij,nkj->nki", np.asarray(mats), np.concatenate([xy, np.ones((B, count, 1))], axis=2)
    )
    med = np.median(all_xy, 0)
    residual = np.linalg.norm(all_xy - med[None], axis=2) / size
    weight = scores**2 / (0.00023 + residual**2)
    est = (all_xy * weight[:, :, None]).sum(0) / (weight.sum(0)[:, None] + 1.0e-12)
    scatter = np.linalg.norm(all_xy - est[None], axis=2) / size
    hits = (scores > 0.30) & (scatter < 0.032)
    strength = np.median(scores, 0)
    return dict(
        box=box,
        side=float(size),
        center=center,
        points=est,
        probs=strength,
        support=hits.sum(0),
        spread=np.quantile(scatter, 0.75, axis=0),
        signals=q.mean(0),
        count=len(frames),
        samples=all_xy,
        confidence=scores,
    )


def candidate_boxes(p, layout):
    from .instrument_scene import valid_box

    wh = np.asarray(layout["size"])

    def ok(b):
        if not valid_box(b):
            return False
        w, h = (np.array(b[2:]) - b[:2]) * wh
        return min(w, h) >= 29 and max(w, h) >= 58 and 0.41 < w / h < 4.7

    primary = [p.get(k) for k in ("proposal_bbox", "target_face", "bbox")] + [
        (p.get("classification") or {}).get("bbox")
    ]
    boxes = [b for b in primary if ok(b)]

    def same(a, b):
        ax = np.asarray(a[:2])
        bx = np.asarray(b[:2])
        a0 = np.asarray(a[2:]) - ax
        b0 = np.asarray(b[2:]) - bx
        delta = (np.minimum(a[2:], b[2:]) - np.maximum(ax, bx)).clip(min=0)
        return float(np.prod(delta) / min(np.prod(a0), np.prod(b0)))

    def equivalent(a, b):
        a = np.asarray(a)
        b = np.asarray(b)
        return np.linalg.norm((a - b) * np.tile(wh, 2)) < 0.19 * max((a[2:] - a[:2]) * wh)

    obs = [
        d for g in ("face", "cab") for d in layout.get(g, []) if d.get("score", 0) >= 0.52 and ok(d["bbox"])
    ]
    obs.sort(key=lambda a: -a["score"])
    for d in obs:
        if boxes and same(boxes[0], d["bbox"]) < 0.72:
            continue
        if not any(equivalent(d["bbox"], b) for b in boxes):
            boxes.append(d["bbox"])
    if not boxes and p["kind"] == "pointer":
        boxes = [[0.0, 0.0, 1.0, 1.0]]
    out = []
    for b in boxes:
        if any(equivalent(b, q) for q in out):
            continue
        out.append(b)
    return out[:4]


def scores(g):
    if not g:
        return 0.0
    a = [1, 3, 4, 5]
    return float(
        g["signals"][0]
        * np.median(g["probs"][a])
        * np.min(g["support"][a])
        / g["count"]
        / (1.0 + 60.0 * np.median(g["spread"][a]))
    )


def select(net, a, p, layout, expired):
    best = None
    for b in candidate_boxes(p, layout):
        g = geometry(net, a, b, expired)
        if expired():
            return
        if g and (not best or scores(g) > scores(best)):
            best = g
        if scores(g) > 0.5:
            break
    return best


def shaft_patch(image, edge, end, size):
    # Sample along the extension of the visible half of the hand.
    delta = edge - end
    L = np.linalg.norm(delta)
    if not 0.11 * size < L < 0.873 * size:
        return
    axis = delta / L
    normal = np.array([-axis[1], axis[0]])
    d = np.linspace(-0.35, 1.0, 108)
    n = np.arange(-24, 25) / 300
    pos = end + delta * d[:, None, None] + normal * n[None, :, None] * size
    valid = (pos.min(2) >= 0) & (pos < image.shape[1::-1]).all(2)
    if np.mean(valid) < 0.86:
        return
    patch = cv2.remap(image, pos.astype("f"), None, cv2.INTER_LINEAR, borderMode=1)
    b, g, r = cv2.split(patch.astype("f"))
    gray = 0.228 * r + 0.62 * g + 0.152 * b
    gray_bg = np.max(np.stack([np.median(gray[:, j : j + 9], axis=1) for j in (1, 40)]), axis=0)
    neutral = gray_bg[:, None] - gray
    red = r - 0.5 * (g + b)
    return patch, neutral, red


def line_evidence(image, g, kind=1):
    z = g["points"]
    size = g["side"]
    orig = z[3] if kind == 1 else (z[0] + z[kind]) * 0.5
    data = shaft_patch(image, z[kind], orig, size)
    if data is None:
        return
    _, e, red = data
    # Find the single ridge that stays on the projected direction across a
    # sizeable length. Allow a local tilt and a small parallel shadow.
    res = {}
    sub = slice(9, 94)
    for colour, m in [("black", e - np.maximum(red - 9.0, 0.0) * 1.54), ("red", red)]:
        m = np.float32(m)
        peaks = cv2.dilate(m, np.ones((1, 5), "u1"))[sub]
        rr = np.arange(len(peaks))
        inds = np.int32(
            np.round(
                np.linspace(
                    np.arange(15, 34, 2)[:, None], np.arange(17, 32, 2)[None, :], len(peaks)
                ).reshape(len(peaks), -1)
            )
        )
        v = peaks[rr[:, None], inds]
        best = np.argmax(np.minimum(np.maximum(v - 9.0, 0.0), 78.0).sum(0))
        col = inds[:, best]
        vals = v[:, best]
        support = np.mean(vals > 21.0)
        cuts = np.round([np.mean(q > 16.0) for q in np.array_split(vals, 4)], 3).tolist()
        e1 = col[0]
        e2 = col[-1]
        res[colour] = dict(
            contrast=round(float(np.percentile(vals, 45)), 1),
            support=round(float(support), 4),
            sections=cuts,
            offset=[int(e1) - 24, int(e2) - 24],
        )
    return res


def lettering(image, g, folder, expired, indices=(6, 8, 7), variants=False):
    from . import arc_text, arc_symbols, tangent_symbols
    import math

    z = g["points"]
    w = np.linalg.norm(z[5] - z[4])
    horizontal = z[5] - z[4]
    if g["signals"][8] > 0.65 and g["signals"][12] < 0.35:
        horizontal = z[0] - z[4]
        if abs(horizontal[1]) > 0.34 * w:
            horizontal = z[5] - z[4]
    angle = math.degrees(math.atan2(horizontal[1], horizontal[0]))
    if abs(angle) > 141:
        angle -= math.copysign(180, angle)
    if g["signals"][8] > 0.70 and abs(angle) > 30:
        angle += math.copysign(-45, angle)
    notes = []
    for j in indices:
        pt = z[j]
        if g["support"][j] < 2 or min(pt) < 1.0 or min(image.shape[1::-1] - pt) < 1.0:
            continue
        phi = math.degrees(math.atan2(pt[0] - z[0, 0], z[0, 1] - pt[1]))
        if abs(phi) > 110:
            phi -= math.copysign(180, phi)
        if j == 11:
            phi = angle
        angles = (angle, 0.45 * angle + 0.55 * phi, phi)
        scales = (
            (0.104, 0.137, 0.178, 0.224, 0.287, 0.362) if j != 11 else (0.221, 0.302, 0.423, 0.57, 0.747)
        )
        if j == 11:
            angles = (angle, angle - 8, angle + 8)
        for deg in angles:
            for scale in scales:
                for off in (-0.007, 0, 0.007):
                    notes.append((j, deg, scale, off, pt + np.array([off * w, 0.0])))
    if not notes:
        return []
    results = []
    for module, loader in [
        (tangent_symbols, tangent_symbols.model),
        (arc_symbols, arc_text.load_variant),
        (arc_text, arc_text.load),
    ][: 3 if variants else 1]:
        path = folder / module.WEIGHT
        if expired() or not path.is_file():
            return results
        net = loader(path)
        words = []
        for j in range(0, len(notes), 80):
            if expired():
                return results
            batch = [arc_text.tile(image, pt, scale * w, deg) for i, deg, scale, t, pt in notes[j : j + 80]]
            words += arc_text.read(net, batch, module.CAP)
        results.append(
            {
                int(k): [
                    (s, sc, round(deg, 1), scale, dx)
                    for (s, sc), (idx, deg, scale, dx, _) in zip(words, notes)
                    if idx == k and s != "?" and sc > 0.49
                ]
                for k in indices
            }
        )
    return results
