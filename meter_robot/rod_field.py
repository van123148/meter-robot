"""Localize the live pointer using a directed shaft field in the original photograph."""

import numpy as np
import cv2
from . import axis_evidence as ax, graduations as labels, imprint
from .instrument_scene import valid_box

WEIGHT = "visible_shaft.torchscript"
from .optical_inference import load as model


def bright_windows(image):
    # Small glazed aperture on the same panel as a large digital or text region.
    wh = np.array(image.shape[1::-1])
    size = np.rint(wh * min(1.0, 792 / max(wh))).astype(int)
    if min(size) < 70:
        return
    x = cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA)
    y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    h, w = y.shape
    for level in (168, 208, 98):
        mask = cv2.inRange(y, level, 255)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        for cnt in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            r = cv2.minAreaRect(cnt)
            (cx, cy), (bw, bh), angle = r
            if min(bw, bh) < 0.059 * min(size) or max(bw, bh) > 0.51 * max(size) or min(bw, bh) < 24:
                continue
            if cv2.contourArea(cnt) < 0.736 * bw * bh or not 1.08 < max(bw, bh) / min(bw, bh) < 4.0:
                continue
            left, top, right, bottom = (*cv2.boxPoints(r).min(0), *cv2.boxPoints(r).max(0))
            if left < 3 or top < 3 or right > w - 4 or bottom > h - 4:
                continue
            if right - left < 0.84 * (bottom - top):
                continue
            sub = y[int(top) : int(bottom), int(left) : int(right)]
            if sub.std() < 12 or np.quantile(sub, 0.82) - np.quantile(sub, 0.12) < 12:
                continue
            yield [float(left / w), float(top / h), float(right / w), float(bottom / h)]


def proposals(image, p, layout):
    wh = np.array(image.shape[1::-1])
    if not layout:
        return []
    views = ax.boxes(image, p, layout)
    proposals = []

    def add(b, kind, conf):
        if not valid_box(b):
            return
        size = (np.array(b[2:]) - b[:2]) * wh
        if min(size) < 24 or max(size) < 50 or not 0.38 < size[0] / size[1] < 4.25:
            return
        mid = (np.array(b[2:]) + b[:2]) * 0.5 * wh
        span = max(size)
        if any(
            0.71 < s["side"] / span < 1.39 and np.linalg.norm(s["center"] - mid) < 0.116 * span
            for s in proposals
        ):
            return
        proposals.append(
            dict(box=list(b), center=mid, side=float(span), proposed=kind, proposal_score=float(conf))
        )

    for b, k, c, z, f in views:
        if k not in ("circle", "frame"):
            add(b, k, f)
    for z in layout.get("face", []) + layout.get("cab", []):
        if z["score"] > 0.22:
            add(z["bbox"], "window", z["score"])
    for k, score, b in layout.get("panes", []):
        if k == 0 and score > 0.56:
            add(b, "glass", score)
    if len(proposals) < 6:
        for b in bright_windows(image):
            add(b, "rect", 0.32)
            if len(proposals) >= 8:
                break
    for b, k, c, z, f in views:
        if k in ("circle", "frame"):
            add(b, k, f)
    return proposals[:11]


def poses(image, g):
    wh = np.array(image.shape[1::-1])
    s = g["side"]
    w, h = (np.array(g["box"][2:]) - g["box"][:2]) * wh
    M = 1.0 if w / h > 0.78 else max(0.58, w / h + 0.09)
    # A narrow side view can be broadened without moving the recovered axis.
    scales = [
        (1.07, 0.0, 0.0, 0.0, 1.0),
        (1.225, 6.0, 0.01, -0.026, M),
        (0.96, -6.0, -0.026, 0.026, M),
        (1.115, 2.5, 0.032, 0.014, M),
        (1.33, -2.1, -0.01, 0.055, 1.0),
    ]
    for k, (size, angle, x, y, f) in enumerate(scales):
        m = cv2.getRotationMatrix2D((0.0, 0.0), angle, s * size / 256)
        m[0, :2] *= f
        m[:, 2] = g["center"] + [x * s, y * s] - m[:, :2] @ [128.0, 128.0]
        z = cv2.warpAffine(
            image,
            m,
            (256, 256),
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if k == 3:
            v = cv2.cvtColor(z, cv2.COLOR_BGR2LAB)
            v[:, :, 0] = cv2.createCLAHE(clipLimit=2.1, tileGridSize=(6, 6)).apply(v[:, :, 0])
            z = cv2.cvtColor(v, cv2.COLOR_LAB2BGR)
        yield z, m


def infer(net, image, g, expired):
    import torch

    if expired():
        return
    pics, mats = zip(*poses(image, g))
    mats = np.array(mats)
    if expired():
        return
    with torch.inference_mode():
        x = torch.from_numpy(np.stack(pics)).permute(0, 3, 1, 2).float().div_(255.0)
        h, v = net(x)
        h = h.flatten(2)
        q = (torch.arange(64, dtype=torch.float32) + 0.5) * 4.0
        grid = torch.stack(torch.meshgrid(q, q, indexing="xy"), 2).reshape(-1, 2)
        peaks = h[:, :5].argmax(-1)
        scatter = (grid[None, None] - grid[peaks][:, :, None]).square().sum(-1) / 16.0
        loc = (torch.softmax(h[:, :5] - scatter * 0.051, 2) @ grid).numpy()
        peak = h[:, :5].softmax(2).amax(-1).numpy()
        confidence = v.sigmoid().numpy()
        weights = h[:, 5].sigmoid().pow(3.0)
        strength = weights.sum(1).numpy()
        dirs = (
            (weights[:, None] * h[:, 6:8]).sum(2) / weights.sum(1, keepdim=True).clamp_min(0.001)
        ).numpy()
        pos = (weights @ grid / weights.sum(1, keepdim=True).clamp_min(0.001)).numpy()
        nodal = grid[None] - torch.from_numpy(pos)[:, None]
        norm = (nodal.transpose(1, 2) @ (nodal * weights[:, :, None])) / weights.sum(1)[
            :, None, None
        ].clamp_min(0.001)
        cov = norm.numpy()
    s = g["side"]
    points = loc @ mats[:, :, :2].transpose(0, 2, 1) + mats[:, None, :, 2]
    xy = np.median(points, 0)
    delta = np.linalg.norm(points - xy[None], axis=2) / s
    support = (delta < 0.039).sum(0)
    spread = np.quantile(delta, 0.75, axis=0)
    piv, tip, st, en, mid = xy
    mass = pos[:, None] @ mats[:, :, :2].transpose(0, 2, 1) + mats[:, None, :, 2]
    u = np.median(mass[:, 0], 0)
    field = (dirs[:, None] @ mats[:, :, :2].transpose(0, 2, 1))[:, 0]
    field = field / np.linalg.norm(field, axis=1, keepdims=True).clip(min=1.0e-7)
    directional = np.mean(field, axis=0)
    directed = directional / max(np.linalg.norm(directional), 1.0e-6)
    big = mats[:, :, :2] @ cov @ mats[:, :, :2].transpose(0, 2, 1)
    val, vec = np.linalg.eigh(big)
    axes = vec[:, :, -1]
    axes *= np.where((axes @ directed) > 0, 1.0, -1.0)[:, None]
    axis = np.mean(axes, 0)
    extent = np.sqrt(np.median(val, 0).clip(min=0)) / s
    return dict(
        points=xy,
        spread=spread,
        support=support,
        confidence=confidence.mean(0),
        peak=np.median(peak, 0),
        mass=u,
        field=directional,
        axis=axis,
        strength=float(np.median(strength)),
        elongation=extent,
        **g,
    )


def numeric(image, g, net, expired):
    d = labels.decode(net, image, g, expired, True)
    if not d or expired():
        return
    return d


def measure(image, p, layout, folder, expired, *, evidence=()):
    if not all((folder / t).is_file() for t in (WEIGHT, labels.WEIGHT, labels.LOCAL, imprint.WEIGHT)):
        return []
    if expired():
        return []
    shared = {tuple(t["g"]["box"]): t["d"] for t in evidence}
    rod = model(folder / WEIGHT)
    result = []
    for candidate in proposals(image, p, layout):
        if expired():
            return []
        g = infer(rod, image, candidate, expired)
        if not g or g["support"][1] < 2 or g["strength"] < 0.1:
            continue
        # Tick OCR depends only on the source crop. Reuse identical regions
        # without letting the shaft classifier mutate the arc evidence.
        d = shared.get(tuple(g["box"]))
        if d is not None:
            d = dict(d, rows=[dict(r) for r in d["rows"]])
        else:
            d = numeric(image, g, ax.model(folder / labels.WEIGHT), expired)
            if not d:
                continue
            if not labels.recheck(ax.model(folder / labels.LOCAL), image, d, expired, True) or expired():
                continue
        tags = [imprint.word(r["xy"], r["dx"], r["dy"]) for r in d["rows"]]
        for r, n in zip(
            d["rows"], imprint.recognize(imprint.load(folder / imprint.WEIGHT), image, tags, expired, True)
        ):
            r["imprint"] = n
        result.append(dict(g=g, d=d))
    return result
