"""Fast numeral centres for an opt-in view of a descending liquid scale.

The network cannot estimate the liquid level. Its only outputs are the
locations, pitch and digits of printed numbers. Measurement still requires a
metric graduation series and a separate liquid boundary in the original photo.
"""

from functools import lru_cache
import io
import cv2
import numpy as np
from .liquid_column import fit_scale

WEIGHT = "ruler_preview.torchscript"
VIEWS = ((1.0, 0, 0), (0.96, 3.2, 1.7), (0.98, -2.8, -3.5), (1.044, -0.4, 4.3), (0.93, 0, -2.1))


@lru_cache(1)
def model(path):
    import torch

    return torch.jit.load(io.BytesIO(path.read_bytes()), map_location="cpu").eval()


def peaks(image, net):
    import torch

    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    poses = []
    batch = []
    for scale, x, y in VIEWS:
        gain = 176.0 * scale / max(h, w)
        matrix = np.array(
            [[gain, 0.0, 88.0 + x - w * 0.5 * gain], [0.0, gain, 88.0 + y - h * 0.5 * gain]], "f"
        )
        batch.append(
            cv2.warpAffine(
                gray, matrix, (176, 176), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        )
        poses.append((gain, matrix[0, 2], matrix[1, 2]))
    with torch.inference_mode():
        z = net(torch.from_numpy(np.stack(batch))[:, None].float() / 255.0)
        heat = z[:, 0].sigmoid()
        active = (torch.nn.functional.max_pool2d(heat[:, None], 3, 1, 1)[:, 0] == heat) & (heat >= 0.28)
        ix, iy, ic = torch.where(active)
        if len(ix) > len(VIEWS) * 14:
            return []
        data = z[ix, :, iy, ic]
        probs, dig = data[:, 4:].reshape(-1, 3, 11).softmax(2).max(2)
        grades = probs.min(1).values
        targets = torch.stack(
            (ix, iy, ic, heat[ix, iy, ic], grades, data[:, 1], data[:, 2], data[:, 3].exp()), 1
        )
    out = []
    for row, num in zip(targets.tolist(), dig.tolist()):
        i, r, c, prob, conf, dx, dy, step = row
        if conf < 0.48 or num[0] == 10 or (num[1] == 10 and num[2] != 10):
            continue
        text = "".join(str(a) for a in num if a < 10)
        if str(int(text)) != text or int(text) > 150:
            continue
        gain, x0, y0 = poses[int(i)]
        x = ((c + dx + 0.5) * 8 - x0) / gain
        y = ((r + dy + 0.5) * 8 - y0) / gain
        pitch = step * 176.0 / (4.8 * gain)
        if 0.08 * h < pitch < 0.49 * h and 0.032 * w < x < 0.968 * w and 0.035 * h < y < 0.965 * h:
            out.append((prob * conf, int(i), x, y, text, pitch, conf))
    return sorted(out, reverse=True)


def labels(candidates, height):
    clusters = []
    for item in candidates:
        score, i, x, y, text, pitch, conf = item
        for g in clusters:
            _, _, gx, gy, _, p, _ = g[0]
            if abs(x - gx) < 0.26 * p and abs(y - gy) < 0.21 * p:
                if not any(j[1] == i for j in g):
                    g.append(item)
                break
        else:
            clusters.append([item])
    words = []
    for group in clusters:
        votes = {v[4]: sum(t[0] for t in group if t[4] == v[4]) for v in group}
        label = max(votes, key=votes.get)
        matching = [r for r in group if r[4] == label]
        n = len(matching)
        if n < 3 or votes[label] < 0.75 * sum(votes.values()):
            continue
        x, y, pitch, confidence = np.median([[r[2], r[3], r[5], r[6]] for r in matching], axis=0).tolist()
        if confidence < 0.79 or votes[label] < 1.06:
            continue
        a, b = 0.15 * len(label) * pitch, 0.21 * pitch
        words.append(
            dict(
                text=label,
                confidence=confidence,
                pitch=pitch,
                hits=n,
                box=[[x - a, y - b], [x + a, y - b], [x + a, y + b], [x - a, y + b]],
            )
        )
    fit = fit_scale(words, height)
    if fit is None:
        return []
    pts, pitch, zero = fit
    if len(pts) * 2 <= len(words) or len({v[2] for v in pts}) != len(pts):
        return []
    if not any(1 == b[2] - a[2] for a, b in zip(pts, pts[1:])):
        return []
    # Do not let one clipped endpoint outrank a long, contiguous run.
    series = sorted(r[2] for r in pts)
    strong = (
        len(series) >= 4
        and len(pts) >= len(words) - 1
        and any(v - a == 3 for a, v in zip(series, series[3:]))
        and all(abs(y - zero - v * pitch) < 0.075 * pitch for x, y, v, _ in pts)
    )
    good = []
    for item in words:
        _, y = np.mean(item["box"], axis=0)
        diff = abs((y - zero) / pitch - int(item["text"]))
        if diff > 0.13 or abs(item["pitch"] / pitch - 1.0) > 0.22:
            end_outlier = (
                strong
                and min(y, height - y) < 0.16 * height
                and (y < pts[0][1] - 0.7 * pitch or y > pts[-1][1] + 0.7 * pitch)
            )
            if item["hits"] >= 4 and item["confidence"] > 0.94 and not end_outlier:
                return []
            continue
        if len(pts) == 2 and (item["hits"] < 4 or item["confidence"] < 0.965):
            return []
        good.append(item)
    return good if len(good) == len(pts) else []


def quick(column, image):
    p = column.root / "models" / WEIGHT
    if not p.is_file():
        return {}
    a = column.resize(image)
    h, w = a.shape[:2]
    if w < 0.42 * h or w > 1.65 * h:
        return {}
    words = labels(peaks(a, model(p)), h)
    if len(words) < 2:
        return {}
    result = column.measure(a, words)
    if result.get("value") is None:
        return {}
    return dict(
        result,
        scale_evidence="printed_ruler_with_minor_ticks",
        numeral_consensus=[q["hits"] for q in words],
        profile_required="utm_metric_tape_profile",
        optical_only=True,
        review_required=True,
        preview_only=True,
    )
