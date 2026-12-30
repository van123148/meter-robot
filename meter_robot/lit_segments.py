"""Extract active segments while suppressing grey ghosts and nearby light sources."""

import cv2
import numpy as np
from . import line_evidence as le, decimal_readout as dr, electrode_strip as es

HEIGHT = 68


def straight(a, d):
    w = round(d["width"] * HEIGHT / d["height"])
    if w < 36 or w > 445:
        return
    pad = 53
    ref = np.float32([[pad, 39], [pad + w, 39], [pad + w, 39 + HEIGHT], [pad, 39 + HEIGHT]])
    m = cv2.getPerspectiveTransform(ref, np.float32(d["poly"]))
    x = cv2.warpPerspective(
        a, m, (w + pad * 2, 146), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=1
    )
    return x, m


def scale(a, b, w=1.0):
    return np.uint8(np.clip((a - b) * w, 0, 255))


def emission(t):
    a = t.astype("f")
    b = a[40:106, 54:-54]
    lo, mid, hi = np.percentile(b, [9, 49, 96], axis=(0, 1))
    diff = b * 1.5 - 0.5 * b.sum(2, keepdims=True)
    cut = np.percentile(diff, 95, axis=(0, 1))
    n = int(cut.argmax())
    p = float(cut[n])
    v = float(hi[n] - lo[n])
    if (p < 48 or v < 61) and n not in (1, 2):
        return
    if p < 40 or v < 42:
        return
    signal = a[:, :, n]
    others = np.delete(a, n, axis=2)
    least = others.min(2)
    rest = others.mean(2)
    center = signal[40:106, 54:-54]
    raw = signal - 0.73 * rest
    bg = float(np.percentile(raw[40:106, 54:-54], 22))
    s = float(np.percentile(raw[40:106, 54:-54], 97))
    # A white-hot core may be brighter than the coloured stroke halo.
    ref = cv2.dilate(signal - rest, np.ones((11, 11), "u1"))
    pwr = (signal - 0.66 * least + 0.34 * np.maximum(0, ref)) * (signal / (hi[n] + 7.0))
    p0, p1 = np.percentile(pwr[40:106, 54:-54], [26, 97])
    if s - bg < 31.0 or p1 - p0 < 32:
        return
    warm = scale(pwr, p0 + 0.15 * (p1 - p0), 264.0 / max(14.0, 0.78 * (p1 - p0)))
    narrow = scale(raw, bg + 0.17 * (s - bg), 260.0 / (0.79 * (s - bg)))
    core = scale(signal, lo[n] + v * 0.273, 250.0 / (0.73 * v))
    # penalize white crack edges disconnected from any strongly coloured ink
    envelope = np.clip((ref - 9.0) / max(17.0, p * 0.71), 0.0, 1.0)
    core = np.uint8(core * envelope)
    power = np.maximum(core, warm)
    return n, [power, core, warm, narrow], round(p, 2)


def passive(t):
    a = t.astype("f")
    b = a[42:103, 54:-54]
    lo, mid, hi = np.percentile(b, [6, 52, 88], axis=(0, 1))
    gain = (hi - lo) * np.minimum(1.0, mid / 140.0)
    channel = int(np.argmax(gain))
    if gain[channel] < 22.0 or mid.max() < 106:
        return
    v = a[:, :, channel]
    span = hi[channel] - lo[channel]
    core = scale(hi[channel] - v, span * 0.18, 265.0 / (0.78 * span))
    local = cv2.GaussianBlur(v, (31, 31), 7.0) - v
    sharp = scale(local, 0.048 * span, 345.0 / max(15.0, 0.64 * span))
    q = 1.5 * v - 0.5 * a.sum(2)
    rng = np.percentile(q[42:103, 55:-55], [13, 72])
    if rng[1] - rng[0] < 8:
        chroma = core
    else:
        chroma = scale(rng[1] - q, 0.07 * (rng[1] - rng[0]), 242.0 / max(18.0, rng[1] - rng[0]))
    return (
        channel,
        [core, sharp, chroma, cv2.addWeighted(core, 0.52, sharp, 0.48, 0.0)],
        round(float(gain[channel]), 2),
    )


def fragments(v):
    """Use only the central band to define support, including any trailing one."""
    mask = np.uint8(v > 107)
    mask[:29] = 0
    mask[116:] = 0
    mask[:, :40] = 0
    mask[:, -40:] = 0
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    support = []
    for l, t, w, h, area in stats[1:]:
        if h > 82 or area < 25 or w > max(70, v.shape[1] * 0.72):
            continue
        if (l <= 41 or l + w >= v.shape[1] - 41) and h > 52:
            continue
        if max(t, 37) > min(t + h, 110) - 3:
            continue
        support.append([int(l), int(t), int(l + w), int(t + h), int(area)])
    return sorted(support)


def bound(v, components):
    q = [s for s in components if s[-1] > 42 and (s[2] - s[0]) * (s[3] - s[1]) > 68]
    if len(q) < 2:
        return
    left = min(z[0] for z in q)
    top = min(z[1] for z in q)
    right = max(z[2] for z in q)
    bottom = max(z[3] for z in q)
    if not 38 < bottom - top < 88 or right - left < 37:
        return
    if len(q) > 31 or right - left > 396:
        return
    return [left, top, right, bottom]


def maps(a, d):
    out = straight(a, d)
    if out is None:
        return
    t, m = out
    active = d["lit"] > 0.48
    ans = (emission if active else passive)(t)
    if ans is None:
        return
    n, z, s = ans
    boxes = fragments(z[0])
    rect = bound(z[0], boxes)
    return dict(tile=t, m=m, active=active, channel=n, images=z, strength=s, boxes=boxes, rect=rect)


def qualify(d, g):
    if len(g) < 2 or d["mode"] != 0 or d["conf"] < 0.719 or d["height"] < 13.4:
        return False
    aspect = d["width"] / d["height"]
    return 0.60 < aspect < 6.3


def narrow(t, d, left, right, top, bottom):
    n, m = t.shape[:2]
    roi = np.float32([[left, top], [right, top], [right, bottom], [left, bottom]])
    return dict(d, poly=roi, width=float(right - left), height=float(bottom - top))


def pixels(image, d, small=False):
    p = maps(image, d)
    if p is None:
        return []
    t = p["tile"]
    m = p["m"]
    z = p["images"]
    h, w = t.shape[:2]
    base = 53
    end = w - 53
    candidates = []
    for j in [1, 0, 3] if not small else [1, 0]:
        q = z[j]
        H, W = q.shape
        rect = bound(q, fragments(q))
        if not rect:
            continue
        x, y, u, v = rect
        if u < end - 30 or v - y < 47 or v - y > 85 or abs(0.5 * (y + v) - 73) > 11:
            continue
        # The labels and an adjacent channel are outside the detected row.
        if x < 43 or u > w - 40:
            continue
        if not 0.75 < (u - x) / (v - y) < 5.62:
            continue
        if p["active"] and len(candidates) == 0 and u - x > 2.25 * (v - y):
            # Do not call the open upper side of a segment U a final zero.
            projection = (q[y:v] > 118).sum(0)
            on = projection > max(3, 0.081 * (v - y))
            runs = np.where(np.diff(np.r_[0, on.astype(int), 0]))[0].reshape(-1, 2)
            runs = [(l, r) for l, r in runs if r - l > 6 and l >= x - 3 and r <= u + 3]
            if len(runs) >= 3:
                l, r = runs[-1]
                width = r - l
                last = q[y:v, l:r]
                area = last.shape[0]

                def occupancy(left, top, right, bottom):
                    b = last[int(top * area) : int(bottom * area), int(left * width) : int(right * width)]
                    return float((b > 110).mean())

                if (
                    0.48 < width / area < 1.14
                    and l - runs[-2][1] >= 0.065 * area
                    and occupancy(0.31, 0, 0.69, 0.69) < 0.056
                    and occupancy(0.33, 0.74, 0.67, 1.0) > 0.34
                    and min(occupancy(0, 0.09, 0.37, 0.78), occupancy(0.63, 0.09, 1.0, 0.78)) > 0.32
                ):
                    p["suffix_open"] = (int(l), int(r))
        suffix = p.get("suffix_open")
        if suffix is not None:
            u = int(suffix[0]) - 3
            if u - x < 59:
                continue
        # Clip marks outside the active stripe before OCR. Preserve point and sign.
        v0 = np.zeros_like(q)
        x0 = max(0, x - 7)
        x1 = u + 5
        v0[max(0, y - 5) : v + 6, x0:x1] = q[max(0, y - 5) : v + 6, x0:x1]
        if suffix:
            v0[:, suffix[0] :] = 0
        width = float(u - x)
        height = float(v - y)
        if width < 42.0 or height < 31.0:
            continue
        info = narrow(t, d, x, u, y, v)
        box = cv2.perspectiveTransform(info["poly"][None], m)[0]
        crop = cv2.cvtColor(v0, cv2.COLOR_GRAY2BGR)
        candidates.append(
            (
                crop,
                info,
                m,
                dict(
                    active=p["active"],
                    channel=p["channel"],
                    strength=p["strength"],
                    box=box,
                    suffix_open=bool(suffix),
                    left_gap=round((x - base) / height, 3),
                    right_gap=round((end - u) / height, 3),
                    map=j,
                ),
            )
        )
    return candidates


def decode(image, g, folder, expired):
    import torch

    samples = []
    stroke = []
    meta = []
    maps0 = []
    keys = []
    for j, d in enumerate(g[:5]):
        if expired():
            return
        for a, z, m, key in pixels(image, d, j >= 3):
            maps0.append(key)
            for left, right, sy in ((0.76, 1.24, 0.34), (0.65, 1.49, 0.42), (0.53, 1.15, 0.265)):
                samples.append(dr.patch(a, z, left, right, sy, sy, "native"))
                keys.append((0, j, len(maps0) - 1))
            for l, r, b in ((0.84, 0.53, 0.016), (0.64, 0.42, -0.06)):
                s, proj = es.gray_tile(a, z, l, r, b, b, "gray")
                stroke.append(s)
                meta.append((j, m @ proj, "filtered", len(maps0) - 1))
    if len(maps0) < 2 or expired():
        return
    out = []
    with torch.inference_mode():
        ar = torch.from_numpy(np.stack(samples)[:, None]).float().div_(255.0)
        for weight in [dr.WEIGHT, "decimal_photo.torchscript"]:
            if expired():
                return
            pred = le.load(folder / weight)(ar)
            votes = dr.decode(pred, keys)
            out.append(dr.summarize([v[1:] for v in votes]))
        if expired():
            return
        sr = torch.from_numpy(np.stack(stroke)[:, None]).float().div_(255.0)
        z = es.parse(le.load(folder / es.WEIGHT)(sr), meta)
        b = es.summary(g, z, False)
        stable = bool(es.summary(g, z))
    return dict(original=out[0], photo=out[1], verified=b, stable=stable, maps=maps0)


def collect(image, groups, records, folder, expired):
    ls = {e["index"]: e for e in records}
    results = {}
    for j, g in enumerate(groups[:14]):
        d = g[0]
        if expired():
            return {}
        if not qualify(d, g):
            continue
        e = ls.get(j, {})
        a = e.get("read") or {}
        b = e.get("verified") or {}
        if (
            a.get("text") == b.get("text")
            and min(a.get("strong", 0), b.get("strong", 0)) >= 5
            and min(a["share"], b["share"]) > 0.74
            and e.get("stable")
        ):
            continue
        if d["lit"] < 0.5 and len(g) < 3:
            continue
        t = decode(image, g, folder, expired)
        if t:
            results[j] = t
    return results if not expired() else {}
