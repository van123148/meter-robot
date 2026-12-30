"""Stacked small fractional digit with a degree symbol directly above it."""

import io, cv2
import numpy as np
from functools import lru_cache

WEIGHT = "split_fraction.torchscript"
TAGS = ["?", "°C", "°F", "V", "A"]


@lru_cache(1)
def model(path):
    import torch

    return torch.jit.load(io.BytesIO(path.read_bytes()), map_location="cpu").eval()


def contrast_roi(image, bb):
    scale = np.tile(image.shape[1::-1], 2)
    x, y, r, b = np.rint(np.asarray(bb) * scale).astype(int)
    h = b - y
    w = r - x
    if h < 23 or w < 34 or not 0.8 <= w / h <= 4.73 or max(w, h) > 1060:
        return
    l, t = max(0, x - round(0.65 * h)), max(0, y - round(0.61 * h))
    v = image[t : b + round(0.61 * h), l : r + round(0.71 * h)]
    g = cv2.cvtColor(v, 6)
    if min(g.shape) < 0.99 * h:
        return
    f = 100.0 / h
    dims = tuple(np.int32(np.rint(np.array(g.shape[1::-1]) * f)))
    z = cv2.resize(g, dims, interpolation=3 if f < 1 else 2)
    if np.median(z) > 151 or np.percentile(z, 5) > 98:
        return
    return z, f, np.array([l, t]), (np.array([[x, y], [r, b]]) - [l, t]) * f


def local_ink(gray, size):
    return cv2.morphologyEx(
        gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    )


def main_figures(ink, rect):
    ink = ink.copy()
    # Tall neighboring components define the horizontal direction.
    lo, hi = rect
    loc = ink[max(0, round(lo[1])) : round(hi[1]), max(0, round(lo[0])) : round(hi[0])]
    depth = float(np.percentile(loc, 96)) if loc.size else 0.0
    if depth < 14 or depth > 124:
        return
    for threshold in (0.46, 0.38, 0.58):
        n, lab, stats, centers = cv2.connectedComponentsWithStats(np.uint8(ink >= depth * threshold))
        if n > 220:
            continue
        groups = []
        for j, (x, y, w, h, c) in enumerate(stats[1:], 1):
            if not (52 < h < 116 and 0.32 * h < w < 0.907 * h and 0.153 * w * h < c < 0.72 * w * h):
                continue
            mid = np.array([x + w * 0.5, y + h * 0.5])
            if np.max(np.abs((mid - lo) / (hi - lo) - 0.5)) > 0.655:
                continue
            groups.append((mid, w, h, j))
        for p, w, h, j in groups:
            for q, wi, ht, i in groups:
                d = q - p
                if not 0.434 * h < d[0] < 0.96 * h or abs(d[1]) > 0.39 * d[0] or not 0.85 < ht / h < 1.16:
                    continue
                if any(k != j and k != i and abs(pt[1] - p[1]) < 0.39 * h for pt, _, _, k in groups):
                    continue
                axis = d / np.linalg.norm(d)
                normal = np.array([-axis[1], axis[0]])
                y, x = np.where((lab == j) | (lab == i))
                coords = np.stack((x, y), axis=1)
                ab = coords @ np.stack([axis, normal], axis=1)
                x0, y0 = ab.min(0)
                x1, y1 = ab.max(0)
                h0 = y1 - y0
                if not 1.003 < (x1 - x0) / h0 < 1.685:
                    continue
                side = h0 / 96.0
                m = np.c_[
                    axis * side, normal * side, axis * (x0 - side * 53.0) + normal * (y0 - side * 25.0)
                ]
                yield m, depth, float(threshold), float((x1 - x0) / side + 53.0)


def projection(z, m):
    return cv2.warpAffine(z, m, (316, 154), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=1)


def candidates(a, bbox):
    raw = contrast_roi(a, bbox)
    if not raw:
        return
    g, f, off, rect = raw
    for size in (35, 27, 41):
        ink = local_ink(g, size)
        for m, depth, thresh, end in main_figures(ink, rect):
            view = projection(ink, m)
            pts0 = m[:, :2] / f
            offset = m[:, 2] / f + off
            yield view, depth, end, np.c_[pts0, offset], size, thresh


def chips(row):
    x, y, r, b = row
    for pad in (2, 6, 10):
        for sh in (0.0, 0.157):
            sx = (144 - 2 * pad) / (r - x)
            sy = (64 - pad) / (b - y)
            warp = np.array(
                [
                    [sx, sh * sy, 72 - sx * (x + r) * 0.5 - sh * sy * (y + b) * 0.5],
                    [0, sy, 32 - sy * (y + b) * 0.5],
                ],
                "f",
            )
            yield warp


def read(net, chips):
    import torch

    with torch.inference_mode():
        k, t, d = net(torch.from_numpy(np.stack(chips))[:, None].float() / 255.0)
        kp, ki = k.softmax(1).max(1)
        tp, ti = t.softmax(1).max(1)
        dp, di = d.softmax(2).max(2)
        rows = []
        for s, scores, pair in zip(
            di.tolist(), dp.tolist(), zip(ki.tolist(), kp.tolist(), ti.tolist(), tp.tolist())
        ):
            k, q, sign, sg = pair
            a = "".join(str(x) if x != 10 else "_" for x in s).lstrip("_")
            if not k or "_" in a or len(a) < 2:
                rows.append(None)
                continue
            word = ("-" if sign else "") + a[:-1] + "." + a[-1]
            rows.append((word, TAGS[k], round(q, 5), round(min(scores), 5), round(sg, 5)))
        return rows


def glyphs(view, depth, end):
    mask = np.uint8(view > depth * 0.34)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    dots = []
    letters = []
    small = []
    for x, y, w, h, n in stats[1:]:
        dx = x - end
        if (
            5 <= w <= 21
            and 5 <= h <= 19
            and n >= 0.56 * w * h
            and 0.58 < h / w < 1.61
            and -0.064 * 96 <= dx <= 0.28 * 96
            and 99 < y + h * 0.5 < 126
        ):
            dots.append((x, y, w, h))
        if 11 < w < 59 and 15 < h < 45 and 6 < dx < 56 and 12 < y < 45 and n > 0.21 * w * h:
            letters.append((x, y, w, h))
        if (
            12 < w < 58
            and 33 < h < 72
            and 4 < dx < 49
            and 46 < y < 85
            and 97 < y + h < 135
            and n > 0.193 * w * h
        ):
            small.append((x, y, w, h))
    if not len(dots) == len(letters) == len(small) == 1:
        return
    (x, y, w, h), (l, t, r, b), (i, j, k, z) = dots[0], letters[0], small[0]
    if (
        x + w * 0.71 >= i
        or abs((l + r * 0.5) - (i + k * 0.5)) > 28
        or t + b >= j
        or max(l + r, i + k) - end > 91
        or min(l, i) <= x + w * 0.32
        or j + z < y + h * 0.5 - 9
        or max(i + k, l + r) < end + 28
    ):
        return
    # Guard a preceding sign/digit outside the full-size component pair.
    if np.mean(mask[31:110, 6:49]) > 0.046:
        return
    if mask[57:94, 7:46].mean() > 0.079:
        return
    return np.array([x + w * 0.5, y + h * 0.5]), (l, t, l + r, t + b), (i, j, i + k, j + z)


def solve(net, image, bb, expired):
    from .instrument_scene import valid_box

    if not valid_box(bb) or expired():
        return
    accepted = []
    conflict = set()
    tries = 0
    for v, depth, end, m, size, thresh in candidates(image, bb):
        if expired() or tries >= 14:
            break
        positions = glyphs(v, depth, end)
        if positions is None:
            continue
        tries += 1
        dot, unit, digit = positions
        right = max(unit[2], digit[2]) + 2
        ink = np.uint8(np.clip(v.astype("f") * 203 / depth, 0, 255))
        views = [cv2.warpAffine(ink, t, (144, 64)) for t in chips((53, 25, right, 124))]
        scores = read(net, views)
        conflict.update(n[:2] for n in scores if n and min(n[2:]) > 0.68)
        if len(conflict) > 1:
            return
        high = [n for n in scores if n and min(n[2:]) > 0.914]
        if len(high) < 3 or max(min(z[2:]) for z in high) < 0.982:
            continue
        word, u = high[0][:2]
        if u not in ("°C", "°F") or len(word) != 4 or word[2] != "." or word[0] in ("-", "+"):
            continue
        accepted.append((word, u, len(high), size, m, dot, unit, digit))
    if expired() or len(accepted) < 3 or len({r[3] for r in accepted}) < 2:
        return
    wh = np.array(image.shape[1::-1])
    word, u, n, _, m, dot, unit, digit = max(accepted, key=lambda x: x[2])

    def trans(pt):
        return ((m[:, :2] @ np.asarray(pt).T).T + m[:, 2]) / wh

    def polygon(x, y, r, t):
        pts = trans([(x, y), (r, y), (r, t), (x, t)])
        if min(pts.ravel()) < 0 or max(pts.ravel()) > 1:
            return None, None
        return np.r_[pts.min(0), pts.max(0)].tolist(), pts.tolist()

    label, _ = polygon(*unit)
    fraction, _ = polygon(*digit)
    b, poly = polygon(53, 25, max(unit[2], digit[2]), max(121, digit[3]))
    if not b or not fraction or not label:
        return
    return dict(
        kind="digital",
        status="candidate",
        value=float(word),
        text=word,
        normalized_text=word,
        quantity="temperature",
        unit=u,
        unit_bbox=label,
        decimal_point=trans(dot).tolist(),
        bbox=b,
        instrument_type="digital_meter",
        display_corners=poly,
        read_path="stacked_fraction",
        unit_evidence="above_fraction",
        unit_checks=dict(
            views=sum(v[2] for v in accepted),
            scales=len({z[3] for z in accepted}),
            fraction_bbox=fraction,
        ),
        decimal_method="separate_baseline_blob",
        digit_string=word.replace(".", ""),
        estimate_only=True,
        experimental=True,
        alarm=None,
        measurements=[],
        acceptance_passed=False,
        optical_only=True,
        review_required=True,
        confidence=None,
    )


def append(image, p, info, folder, expired):
    from . import scene_route as sr, panel_roles as pr

    rows = p.get("instruments") or []
    if (
        not info
        or not rows
        or not (folder / WEIGHT).is_file()
        or not all(v.get("read_path") == "rectified_paired_rows" for v in rows)
    ):
        return p
    other = []
    for cat, score, b in info.get("panes", ()):
        if cat != 1 or score < 0.18 or any(sr.common(b, v["bbox"]) for v in rows):
            continue
        if not 0.0014 <= sr.size(b) <= 0.128 or expired():
            continue
        q = solve(model(folder / WEIGHT), image, b, expired)
        if q and not any(sr.common(q["bbox"], v["bbox"]) for v in rows + other):
            other.append(q)
    if len(other) != 1 or expired():
        return p
    result = pr.result_pack(p, rows + other, [])
    return dict(
        result,
        measurements=[],
        optical_only=True,
        review_required=True,
        acceptance_passed=False,
        alarm=None,
    )
