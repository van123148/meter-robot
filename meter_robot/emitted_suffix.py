"""Read segment-only suffixes on illuminated panel meters.

Model the two vertical pairs separately from the three crossbars. An open
top by itself is insufficient: the U must be paired with a complete A
on a matching neighbouring channel. Disallow decimal points in the suffix.
"""

import numpy as np
import cv2
from . import lit_segments as ls


def face(image, d):
    h = 72
    w = int(round(h * d["width"] / d["height"]))
    if w > 420 or w < 1.4 * h:
        return
    # Retain the gutter, including a final unit not inside the numeric box.
    local = np.float32([[42, 26], [42 + w, 26], [42 + w, 26 + h], [42, 26 + h]])
    m = cv2.getPerspectiveTransform(local, np.float32(d["poly"]))
    tile = cv2.warpPerspective(
        image, m, (w + 164, 124), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=1
    )
    t = tile.astype("f")
    u = t[32:90, 50 : 36 + w]
    hi = np.percentile(u * 1.5 - 0.5 * u.sum(2, keepdims=True), 92, axis=(0, 1))
    n = int(np.argmax(hi))
    if hi[n] < 49:
        return
    strength = t[:, :, n]
    side = np.delete(t, n, 2).max(2)
    near = cv2.dilate(strength - np.delete(t, n, 2).mean(2), np.ones((9, 9), "u1"))
    mask = np.clip((near - 19.0) / (hi[n] * 0.52), 0.0, 1.0)
    core = (0.41 * strength + 0.59 * side) * mask
    v = core[29:93, 43 : 41 + w]
    low, high = np.percentile(v, [26, 95])
    if high - low < 69:
        return
    result = ls.scale(core, low + 0.16 * (high - low), 281.0 / (0.83 * (high - low)))
    result[:16] = 0
    result[110:] = 0
    return result, m, w + 42, n


def runs(q, cut):
    mask = np.uint8(q > cut)
    count = mask[24:101].sum(0)
    edges = (count >= 7).astype(int)
    p = np.where(np.diff(np.r_[0, edges, 0]))[0].reshape(-1, 2)
    groups = []
    for a, b in p:
        if b - a < 3:
            continue
        if groups and a < groups[-1][1] + 4:
            groups[-1][1] = b
        else:
            groups.append([a, b])
    return [(int(l), int(r)) for l, r in groups if r - l >= 10]


def code(q, span, cut):
    l, r = span
    if not 26 <= r - l <= 79:
        return
    src = q[17:110, l:r]
    _, nz = np.nonzero(src > cut)
    pts = np.argwhere(src > cut)
    if len(pts) < 214:
        return
    top, bottom = np.percentile(pts[:, 0], [0.86, 99.3])
    t = int(top) + 17
    b = int(bottom) + 18
    h = b - t
    w = r - l
    if not 47 <= h <= 88 or not 0.45 < w / h < 1.15:
        return
    glyph = q[t:b, l:r]
    # Compensate for lean using centroids across the two vertical pairs.
    occ = []
    for y0, y1 in [(0.14, 0.41), (0.59, 0.84)]:
        x = np.where((glyph[int(h * y0) : int(h * y1)] > cut).sum(0) > h * 0.047)[0]
        if len(x) < 6 or x.max() - x.min() < 0.56 * w:
            return
        occ.append((x.min() + x.max()) * 0.5 - 0.5 * w)
    if abs(occ[0] - occ[1]) > 0.36 * w:
        return
    M = np.float32(
        [[w / 60.0, (occ[1] - occ[0]) / 32.0, occ[0] - (occ[1] - occ[0]) * 0.57], [0, h / 70.0, 0.0]]
    )
    z = cv2.warpAffine(glyph, M, (60, 70), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    mask = z > cut
    part = lambda a, b, c, d: float(mask[b:d, a:c].mean())
    left = min(part(0, 11, 21, 31), part(0, 39, 21, 60))
    right = min(part(39, 11, 60, 31), part(39, 39, 60, 60))
    if min(left, right) < 0.214:
        return
    bars = [part(20, y, 40, y + 13) for y in (0, 28, 57)]
    holes = [part(23, y, 37, y + 10) for y in (14, 46)]
    if max(holes) > 0.25:
        return
    key = None
    if max(bars[:2]) < 0.13 and bars[2] > 0.42:
        key = "U"
    if min(bars[:2]) > 0.275 and bars[2] < 0.14:
        key = "A"
    if key:
        return key, (l, t, r, b), bars


def read(image, d):
    val = face(image, d)
    if val is None:
        return
    q, m, end, color = val
    for cut in (138, 114, 166, 90, 191):
        options = runs(q, cut)
        if len(options) < 3:
            continue
        for i in range(len(options) - 1, 1, -1):
            left, right = options[i]
            if left > end + 67 or right < end - 26:
                continue
            if i + 1 < len(options) and options[i + 1][0] < right + 21:
                continue
            test = code(q, options[i], cut)
            if not test:
                continue
            key, (l, t, r, b), bars = test
            last = options[i - 1][1]
            gap = l - last
            start = next((x for x, y in options if y >= 49), None)
            if not 7 <= gap <= 66 or start is None or last - start < 61 or abs(start - 42) > 22:
                continue
            box = np.float32([[l, t], [r, t], [r, b], [l, b]])
            native = cv2.perspectiveTransform(box[None], m)[0]
            # The numeric crop excludes the explicit unit by construction.
            body = np.zeros_like(q)
            body[18:109, start - 6 : last + 4] = q[18:109, start - 6 : last + 4]
            seg = ls.narrow(body, d, start, last, 23, 101)
            return dict(
                key=key,
                source=color,
                body=cv2.cvtColor(body, cv2.COLOR_GRAY2BGR),
                seg=seg,
                m=m,
                rect=native,
                crossbars=bars,
            )


def try_row(image, g):
    from collections import Counter

    rows = [(j, t) for j, d in enumerate(g[:6]) if (t := read(image, d)) is not None]
    if len(rows) < 2:
        return
    code, votes = Counter(t["key"] for j, t in rows).most_common(1)[0]
    if votes < len(rows):
        return
    return rows


def verify(g, rows, folder, expired):
    import torch

    crops = []
    keys = []
    strips = []
    meta = []
    for i, (j, t) in enumerate(rows):
        x = t["body"]
        d = t["seg"]
        for k, (l, r, b) in enumerate(
            ((0.82, 1.26, 0.345), (0.57, 0.88, 0.235), (0.75, 1.5, 0.399), (0.51, 1.1, 0.47))
        ):
            crops.append(ls.dr.patch(x, d, l, r, b, b, "native"))
            keys.append((0, j, k))
        for l, r, b in ((0.94, 0.65, 0.0), (0.71, 0.525, -0.042), (0.59, 0.40, 0.063)):
            s, m = ls.es.gray_tile(x, d, l, r, b, b, "gray")
            strips.append(s)
            meta.append((j, t["m"] @ m, "luminous", i))
    result = []
    with torch.inference_mode():
        for name in [ls.dr.WEIGHT, "decimal_photo.torchscript", ls.es.WEIGHT]:
            if expired():
                return
            patches = strips if name == ls.es.WEIGHT else crops
            x = torch.from_numpy(np.stack(patches)[:, None]).float().div_(255.0)
            pred = ls.le.load(folder / name)(x)
            if name != ls.es.WEIGHT:
                out = ls.dr.decode(pred, keys)
                result.append(ls.dr.summarize([k[1:] for k in out]))
            else:
                z = ls.es.parse(pred, meta)
                result.append(ls.es.summary(g, z, False))
    return result


def inspect(image, rows, folder, expired):
    from . import row_letters as ink
    from .instrument_scene import valid_box

    wh = np.asarray(image.shape[1::-1])
    cases = []
    for row in rows:
        g = row["g"]
        if (
            len(g) < 2
            or g[0]["height"] < 13.4
            or g[0]["conf"] < 0.72
            or g[0]["lit"] < 0.66
            or min(row["reality"]["median"], row["context"]["median"]) < 0.68
        ):
            continue
        d = ink.describe(g, wh)
        if d and d["aspect"] > 1.83:
            cases.append((row, d))
    if len(cases) < 2:
        return
    clues = []
    for v, d in cases[:10]:
        if expired():
            return
        runs0 = try_row(image, v["g"])
        if runs0:
            clues.append((v, d, runs0))
    if len(clues) < 2:
        return
    for v, d, reads in clues:
        if expired():
            return
        if not any(
            reads[0][1]["key"] != t[0][1]["key"]
            and d["dir"] @ q["dir"] > 0.958
            and 0.59 < d["h"] / q["h"] < 1.65
            and abs(ink.inside(d, q["center"])[0]) < 1.35
            and 0.68 < abs(ink.inside(d, q["center"])[1]) < 2.8
            for _, q, t in clues
        ):
            continue
        checked = verify(v["g"], reads, folder, expired)
        if not checked or not checked[1] or not checked[2]:
            continue
        a, p, b = checked
        if p["text"] != b["text"] or p["strong"] < 3 or min(p["support"], b["support"]) < 2:
            continue
        if min(p["share"], b["share"]) < 0.83 or b["votes"] < 5 or b["strong"] < 2:
            continue
        # A previous complete string is an independent check of the crop.
        uncut = v["e"].get("read") or {}
        if not (
            uncut.get("text") == b["text"]
            and uncut["strong"] >= 2
            or a
            and a["text"] == b["text"]
            and a["strong"] >= 4
            and a["share"] > 0.84
        ):
            continue
        if b["text"].startswith("-") or len(b["text"].replace(".", "")) < 2:
            continue
        poly = np.median([t["rect"] for _, t in reads], 0)
        rect = np.clip(np.r_[poly.min(0), poly.max(0)] / np.tile(wh, 2), 0, 1).tolist()
        if not valid_box(rect):
            continue
        key = reads[0][1]["key"]
        v["edge"] = dict(
            read=p,
            verified=b,
            unit=dict(
                code={"U": "V", "A": "A"}[key],
                character=key,
                rect=rect,
                n=len(reads),
                rank=4,
                clear=len(reads),
                power=p["strong"] + b["strong"],
                source="open_segment_pair",
            ),
            hue=reads[0][1]["source"],
        )


def associate(rows):
    from . import row_letters as ink

    for v in rows:
        x = v.get("edge")
        if not x or v["role"] or v["text"] != x["verified"]["text"]:
            continue
        unit = x["unit"]
        if v["unit"] and v["unit"]["code"] != unit["code"]:
            continue
        for q in rows:
            y = q.get("edge")
            if q is v or not y or q["role"] or y["unit"]["code"] == unit["code"]:
                continue
            if q["text"] != y["verified"]["text"] or q["unit"] and q["unit"]["code"] != y["unit"]["code"]:
                continue
            dx, dy = ink.inside(v, q["center"])
            if not (abs(dx) < 1.35 and 0.68 < abs(dy) < 2.8 and v["dir"] @ q["dir"] > 0.958):
                continue
            uv = np.asarray(ink.point(unit["rect"])) * v["wh"]
            pq = np.asarray(ink.point(y["unit"]["rect"])) * v["wh"]
            if abs((pq - uv) @ v["dir"]) > v["h"] * 0.56:
                continue
            v["unit"] = unit
            v["edge_confirmed"] = True
            break
