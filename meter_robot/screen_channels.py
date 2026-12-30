"""Pair a display line with its own legend and annunciator.

An image of a bench may contain separately illuminated readouts, vertically
stacked rows sharing one aperture, and neighbouring settings. Decode peaks
in native coordinates; never assign an engineering unit from a row number.
"""

import cv2
import numpy as np
from collections import defaultdict

WEIGHT = "screen_channels.torchscript"
LABELS = "? A V mA mV µA kA kV µV W mW kW Wh kWh Ah mAh Hz kHz °C °F % Ω kΩ MΩ bar kPa psi F µF nF pF Pa MPa VA H s rpm kg dB V/A mbar B".split()
ROLE = "none PV SV SET out hold MAX min VOLT AMP AC DC in".split()
K, M = len(LABELS), len(ROLE)


def probabilities(x):
    y = np.exp(x - x.max())
    return y / y.sum()


def norm(x):
    return float(np.linalg.norm(x))


def quad(c, x, y):
    return np.array([c - 0.5 * (x + y), c + 0.5 * (x - y), c + 0.5 * (x + y), c + 0.5 * (y - x)])


def bounds(q, wh):
    return np.clip(np.hstack([q.min(0) / wh, q.max(0) / wh]), 0, 1).tolist()


def work_image(image, length, deg=0, crop=None, tone=None):
    wh = np.array(image.shape[1::-1])
    left, top, right, bottom = crop if crop is not None else (0, 0, *wh)
    c = np.array([left + right - 1, top + bottom - 1]) * 0.5
    size = np.subtract([right, bottom], [left, top])
    R = cv2.getRotationMatrix2D(tuple(c), deg, 1.0)
    q = np.abs(R[:, :2]) @ size
    scale = length / max(q)
    dim = np.ceil(q * scale / 16.0).astype(int) * 16 + 16
    R[:, :2] *= scale
    R[:, 2] = (dim - 1.0) * 0.5 - R[:, :2] @ c
    # A short prefilter avoids aliasing individual high-contrast LED pixels.
    src = image
    if scale < 0.64 and crop is None:
        shrink = np.maximum(np.int32(wh * min(1.0, scale * 1.56)), 1)
        src = cv2.resize(image, tuple(shrink), interpolation=cv2.INTER_AREA)
        A = R.copy()
        A[:, 2] += A[:, :2] @ (0.5 * (wh / shrink - 1.0))
        A[:, :2] *= wh / shrink
    else:
        A = R
    tile = cv2.warpAffine(src, A, tuple(dim), flags=cv2.INTER_LINEAR, borderMode=1)
    if tone == "gray":
        t = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
        tile = cv2.cvtColor(cv2.createCLAHE(2.0, (8, 8)).apply(t), cv2.COLOR_GRAY2BGR)
    return tile, cv2.invertAffineTransform(R), scale


def peaks(net, tile):
    import torch

    with torch.inference_mode():
        x = torch.from_numpy(np.ascontiguousarray(tile)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        z, v = net(x)
        h = z[0, :3].sigmoid()
        w = h * (h == torch.nn.functional.max_pool2d(h, 3, 1, 1))
        score, idx = w.flatten(1).topk(min(48, w[0].numel()))
        boxes = z[0].flatten(1)[:, idx].permute(1, 2, 0).numpy()
        words = v[0].flatten(1)[:, idx].permute(1, 2, 0).numpy()
        xy = torch.stack([idx % h.shape[2], idx // h.shape[2]], 2).numpy().astype("f")
        score = score.numpy()
    out = []
    for j in range(3):
        active = score[j] > (0.243 if j == 0 else 0.198)
        centers = 4.0 * (xy[j, active] + 0.5 + boxes[j, active, 3 + 2 * j : 5 + 2 * j]) - 0.5
        out.append((centers, score[j, active], boxes[j, active, 9:], words[j, active]))
    return out


def link(c, target, dimensions, unit, dx, dy, inv, det):
    loc, scores, _, words = det
    h = norm(dy)
    if not len(loc) or min(dimensions) < 0.62 or max(dimensions) > max(6 * h, 76):
        return
    wh = np.maximum(dimensions, 1.0)
    delta = np.linalg.norm(loc - target, axis=1)
    scale = max(4.5, 0.37 * h, 0.32 * norm(wh))
    penalty = delta / scale - 0.58 * scores
    idx = np.argmin(penalty)
    if delta[idx] > max(6.75, 1.54 * scale) or delta[idx] > 0.68 * h + 4.8:
        return
    centre = loc[idx]
    coeff = np.linalg.solve(np.stack([dx, dy], 1), centre - c)
    if unit:
        if abs(coeff[0]) < 0.421 or abs(coeff[1]) > 0.892:
            return
        labels = LABELS
        prob = probabilities(words[idx, :K])
    else:
        if abs(coeff[0]) < 0.45 and abs(coeff[1]) < 0.44:
            return
        labels = ROLE
        prob = probabilities(words[idx, K : K + M])
    A = inv[:, :2]
    x = dx * wh[0] / norm(dx)
    y = dy * wh[1] / norm(dy)
    p = quad(centre, x, y) @ A.T + inv[:, 2]
    return dict(
        location=(centre @ A.T + inv[:, 2]).tolist(),
        poly=p.tolist(),
        token=labels[int(prob.argmax())],
        confidence=round(float(prob.max()), 5),
        strength=round(float(scores[idx]), 5),
        miss=round(float(delta[idx] / scale), 4),
        index=int(idx),
        relative=coeff.tolist(),
    )


def decode(detections, inv, wh, scale, key):
    loc, scores, rect, words = detections[0]
    A = inv[:, :2]
    rows = []
    for c, score, r, v in zip(loc, scores, rect, words):
        dx, dy = r[:4].reshape(2, 2) * (256.0 / 7.0)
        w = norm(dx)
        h = norm(dy)
        if min(h, w) < 4.7 or min(h, w) / scale < 5.2 or not 0.27 < w / h < 8.75:
            continue
        if (dx[0] * dy[1] - dx[1] * dy[0]) < 0.55 * w * h:
            continue
        if not (np.isfinite(r).all() and np.isfinite(v).all()):
            continue
        p = quad(c, dx, dy) @ A.T + inv[:, 2]
        if np.any(p < -h * 0.126 / scale) or np.any(p > wh + h * 0.126 / scale):
            continue
        unit = link(c, c + r[4:6] * (256.0 / 7.0), r[6:8] * (256.0 / 11), True, dx, dy, inv, detections[1])
        role = link(
            c, c + r[8:10] * (256.0 / 7.0), r[10:12] * (256.0 / 11), False, dx, dy, inv, detections[2]
        )
        own = probabilities(v[:K])
        caption = probabilities(v[K : K + M])
        extra = v[K + M :]
        modes = probabilities(extra[:3])
        length = probabilities(extra[3:13])
        flags = 1.0 / (1.0 + np.exp(-np.clip(extra[13:], -30, 30)))
        item = dict(
            center=(c @ A.T + inv[:, 2]),
            dx=dx @ A.T,
            dy=dy @ A.T,
            poly=p,
            width=w / scale,
            height=h / scale,
            rect=bounds(p, wh),
            view=key,
            conf=round(float(score), 5),
            size=h,
            unit=unit,
            role=role,
            tag=LABELS[int(own.argmax())],
            tag_conf=round(float(own.max()), 5),
            state=ROLE[int(caption.argmax())],
            state_conf=round(float(caption.max()), 5),
            mode=int(modes.argmax()),
            mode_conf=round(float(modes.max()), 5),
            length=int(length.argmax()),
            len_conf=round(float(length.max()), 5),
            minus=float(flags[0]),
            dot=float(flags[1]),
            lit=float(flags[2]),
        )
        rows.append(item)
    # A single physical symbol should never serve two simultaneously shown
    # values. Retain the proposed row whose predicted offset fits it better.
    for kind in ("unit", "role"):
        pool = defaultdict(list)
        for d in rows:
            if d[kind]:
                pool[d[kind]["index"]].append(d)
        for competitors in pool.values():
            if len(competitors) < 2:
                continue
            for d in sorted(competitors, key=lambda z: z[kind]["miss"] - 0.33 * z["conf"])[1:]:
                d[kind] = None
    return rows


def same(a, b):
    w = max(a["width"], b["width"])
    h = max(a["height"], b["height"])
    if min(a["height"], b["height"]) < 0.51 * h or min(a["width"], b["width"]) < 0.46 * w:
        return False
    vector = a["dx"] / a["width"]
    other = b["dx"] / b["width"]
    if vector @ other < 0.9:
        return False
    dist = np.subtract(b["center"], a["center"])
    if norm(dist) > 0.34 * w + 0.2 * h:
        return False
    return bool(
        abs(vector @ dist) < 0.213 * w + 0.092 * h and abs(dist @ [vector[1], -vector[0]]) < 0.34 * h
    )


def bundles(rows):
    groups = []
    for d in sorted(rows, key=lambda z: -(z["conf"] + 0.048 * min(1.0, z["size"] / 14.0))):
        near = next((g for g in groups if same(g[0], d)), None)
        if near is None:
            groups.append([d])
        elif all(t["view"] != d["view"] for t in near):
            near.append(d)

    def key(g):
        return min(len(g), 5) * 0.089 + g[0]["conf"] + 0.073 * min(1.0, g[0]["height"] / 30.0)

    return sorted(groups, key=key, reverse=True)


def focused(layout, wh):
    regions = []
    for index, prob, box in layout.get("panes", []):
        if prob < 0.368:
            continue
        x1, y1, x2, y2 = np.asarray(box) * np.tile(wh, 2)
        w = max(x2 - x1, 1.0)
        h = max(y2 - y1, 1.0)
        if w * h < 29.0 * 13.0 or not 0.55 < w / h < 12.0:
            continue
        D = max(w * 1.85, h * 3.0)
        if D > 0.79 * max(wh) or D < 64:
            continue
        center = np.array([x1 + x2, y1 + y2]) * 0.5
        if any(norm(c - center) < 0.244 * max(d, D) and 0.41 < d / D < 2.47 for c, d, b in regions):
            continue
        corners = np.concatenate([center - D * np.array([0.5, 0.383]), center + D * np.array([0.5, 0.383])])
        regions.append((center, D, corners))
    return [b for _, _, b in regions[:5]]


def locate(net, image, layout, expired, rich=False):
    wh = np.array(image.shape[1::-1])
    rows = []
    if min(wh) < 30:
        return []

    def add(size, deg=0, box=None, tone=None):
        if expired():
            return
        tile, inv, scale = work_image(image, size, deg, box, tone)
        step = peaks(net, tile)
        rows.extend(decode(step, inv, wh, scale, len(keys)))
        keys.append((size, deg))

    keys = []
    for size in (256, 368, 512, 704) if rich else (288, 448, 624):
        if expired():
            return []
        add(size)
    if rich:
        add(448, 0, None, "gray")
    if not rows and not layout.get("panes") and not rich:
        return []
    for box in focused(layout, wh):
        if expired():
            return []
        add(248, 0, box)
        if rich:
            add(320, 0, box, "gray")
    groups = bundles(rows)
    if rich and (len([g for g in groups if len(g) > 1 and g[0]["conf"] > 0.58]) < 2):
        for d in (-37, 37):
            add(480, d)
    return [] if expired() else bundles(rows)
