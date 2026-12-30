"""Foreground strokes on one bounded face. Separate coloured emission from
white reflections, keep original coordinates for every connected component.
"""

import cv2
import numpy as np
from . import numbered_arc as arc

norm = np.linalg.norm


def normalize(image, o, R, scale=288):
    n = 2 * round(scale * 1.58)
    c = n / 2
    k = R / scale
    mat = np.array([[k, 0, o[0] - k * c], [0, k, o[1] - k * c]])
    a = cv2.warpAffine(
        image, mat, (n, n), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )
    return a, c, k


def layers(a):
    b, g, r = np.asarray(cv2.split(a), np.float32)
    gray = 0.239 * r + 0.614 * g + 0.147 * b
    value = np.maximum.reduce([b, g, r])
    red = r - (0.58 * g + 0.42 * b)
    white = np.minimum.reduce([b, g, r])
    return dict(red=red, white=white, ink=255 - gray, **{"lum": gray})


def strokes(a, threshold, c, radius, shaft):
    im = np.uint8(a > threshold)
    if im.mean() > 0.56:
        return [], []
    cnt, labels, stats, centroids = cv2.connectedComponentsWithStats(im)
    ticks = []
    glyphs = []
    for j, (x, y, w, h, n) in enumerate(stats[1:], 1):
        if n < 0.00025 * radius**2 or n > 0.091 * radius**2 or min(w, h) < 0.007 * radius:
            continue
        z = centroids[j] - c
        d = norm(z)
        rr = d / radius
        if not 0.45 < rr < 1.61:
            continue
        angle = arc.diff(arc.angle(z) - shaft)
        pts = cv2.findNonZero(np.uint8(labels[y : y + h, x : x + w] == j)).reshape(-1, 2) + [x, y]
        e = z / d
        rm = cv2.minAreaRect(pts.astype("f"))
        W, H = rm[1]
        ang = rm[2] + (90 if W < H else 0)
        L = max(W, H) / radius
        B = min(W, H) / radius
        direction = np.array([np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))])
        cos = abs(e @ direction)
        fill = n / ((W + 1) * (H + 1))
        row = dict(
            x=float(angle),
            r=rr,
            bbox=[int(x), int(y), int(x + w), int(y + h)],
            size=[w, h],
            xy=centroids[j],
            area=int(n),
            length=L,
            width=B,
            fill=fill,
            align=cos,
            dir=direction * np.sign(e @ direction),
        )
        if 0.037 < L < 0.27 and B < 0.101 and cos > 0.80 and L > 1.37 * B and fill > 0.465:
            ticks.append(row)
        if max(w, h) < 0.43 * radius and min(w, h) > 0.008 * radius:
            glyphs.append(row)
    return sorted(ticks, key=lambda t: t["x"]), sorted(glyphs, key=lambda t: t["bbox"][0])


from . import imprint
from .measurement_units import UNIT_QUANTITY


def tracks(ticks):
    # A sequence of nearly radial strokes with a smoothly varying radius.
    # A tick DOES NOT need to have the same separation as its neighbours.
    pool = [
        v
        for v in ticks
        if 0.858 < v["r"] < 1.24
        and v["align"] > 0.958
        and v["length"] > 0.044
        and v["width"] > 0.008
        and v["fill"] > 0.58
        and abs(v["x"]) < 165
    ]
    groups = []
    for t in pool:
        if groups:
            z = groups[-1][-1]
            dx = t["x"] - z["x"]
            if (
                2.4 < dx < 25
                and abs(z["r"] - t["r"]) < 0.101
                and 1 / 2.54 < t["length"] / z["length"] < 2.54
                and 0.27 < t["width"] / z["width"] < 3.7
            ):
                groups[-1].append(t)
                continue
        groups.append([t])
    for a in groups:
        if len(a) < 5 or a[0]["x"] >= 0 or a[-1]["x"] <= 0:
            continue
        steps = np.diff([z["x"] for z in a])
        if np.max(steps) > 2.81 * np.min(steps):
            continue
        if np.max(abs(np.diff(np.log(steps)))) > 0.58:
            continue
        if np.ptp([z["r"] for z in a]) > 0.30:
            continue
        yield a


def stroke_point(m, o, c, f):
    return o + (m["xy"] - c) * f


def interpolate(a, values, s, origin, c, f, lo, hi):
    """At the contact radius project onto the actual line of the shaft.
    Endpoint snaps are restricted to the optically visible line widths.
    """
    line = s["f"]
    axis = line["crossing"] - line["mid"]
    axis /= norm(axis)
    ortho = np.array([-axis[1], axis[0]])
    coords = [stroke_point(t, origin, c, f) for t in a]
    gap = np.array([(pt - line["crossing"]) @ ortho for pt in coords])
    i = min(range(len(a)), key=lambda j: abs(a[j]["x"]))
    ii = i + (1 if gap[i] < 0 else -1)
    if not (lo <= i <= hi and 0 <= ii < len(a)):
        return
    h = abs(gap[i] - gap[ii])
    if h < 0.027 * s["radius"] or h > 0.47 * s["radius"]:
        return
    contact = (line["width"] * s["width"] + a[i]["width"] * s["radius"]) * 0.5
    near = abs(gap[i]) <= min(0.234 * h, contact + 0.45)
    if near:
        return float(values[i]), [i], 0.0
    if not lo <= ii <= hi or gap[i] * gap[ii] >= 0:
        return
    frac = abs(gap[i]) / h
    if not 0.0 < frac < 1.0:
        return
    return float(values[i] + frac * (values[ii] - values[i])), [i, ii], float(frac)


def anchors(q, labels, stencil, s, wh, c, f):
    # Refine the earlier image-space text anchors using a new measurement
    # of strokes. Avoid background text and real units in the same crop.
    o = s["pivot"]
    xs = np.array([a["x"] for a in stencil])
    if not 5 <= len(xs) <= 41:
        return
    matched = []
    for v in labels:
        if (
            not isinstance(v.get("tick"), (list, tuple))
            or len(v["tick"]) != 2
            or v.get("views", 0) < 2
            or not np.isfinite(v.get("value", np.nan))
        ):
            continue
        pt = np.asarray(v["tick"]) * wh
        ds = np.array([norm(pt - stroke_point(t, o, c, f)) / s["radius"] for t in stencil])
        i = int(ds.argmin())
        if ds[i] > 0.084:
            continue
        if any(a[0] == i for a in matched):
            return
        matched.append((i, float(v["value"]), v))
    if len(matched) < 3 or sum(v.get("ocr_votes", 0) >= 2 for _, _, v in matched) < 3:
        return
    matched.sort()
    ii, nums, marks = zip(*matched)
    step = np.diff(ii)
    if min(step) != max(step) or not 2 <= step[0] <= 10:
        return
    pitch = np.diff(nums) / step
    if not (np.isfinite(pitch).all() and pitch[0] != 0.0 and np.max(abs(pitch / pitch[0] - 1)) < 0.01):
        return
    # Every long line in the matched range must coincide with a label.
    sizes = np.array([v["length"] * np.sqrt(v["width"]) for v in stencil])
    letters = np.array(ii)
    minors = [x for x in range(ii[0], ii[-1] + 1) if x not in ii]
    if min(sizes[letters]) < 1.23 * max(sizes[minors]):
        return
    if min(sizes[letters]) < 0.57 * max(sizes[letters]):
        return
    if xs[ii[0]] >= 0.0 or xs[ii[-1]] <= 0.0:
        return
    vals = nums[0] + pitch[0] * (np.arange(len(stencil)) - ii[0])
    z = interpolate(stencil, vals, s, o, c, f, ii[0], ii[-1])
    if not z:
        return
    pred, index, fraction = z
    if not min(nums) <= pred <= max(nums):
        return
    if abs(pred - q["value"]) > abs(1.08 * pitch[0]):
        return
    evidence = [
        dict(
            x=stencil[i]["x"],
            value=num,
            # Keep a canonical representation of the measured tick. The
            # interpolation already requires finite numeric OCR anchors.
            text=format(num, ".12g"),
            position=stroke_point(stencil[i], o, c, f),
            support=t.get("views", 0),
        )
        for i, num, t in matched
    ]
    return dict(
        method="recount_visible_subdivisions",
        value=pred,
        used=evidence,
        bracket=[dict(position=stroke_point(stencil[j], o, c, f), value=float(vals[j])) for j in index],
        fraction=fraction,
        step=float(pitch[0]),
        inferred=False,
    )


def read_letters(image, stencil, glyphs, s, c, f, net, expired):
    pool = []
    reject = {id(v) for v in stencil}
    for g in glyphs:
        w, h = g["size"]
        if id(g) in reject or not 17 <= h <= 94 or not 0.16 * h < w < 2.45 * h:
            continue
        if g["r"] > 1.44 or g["r"] < 0.499 or abs(g["x"]) > 150:
            continue
        x, y, X, Y = g["bbox"]
        pool.append((x, y, X, Y))
    if not pool or len(pool) > 46:
        return []
    regions = []
    ranges = []
    for i, (x, y, X, Y) in enumerate(pool):
        xx = X
        yy = y
        YY = Y
        for j in range(i, min(i + 4, len(pool))):
            if j != i:
                a, b, A, B = pool[j]
                if (
                    a < xx - 0.14 * (Y - y)
                    or a > xx + 0.385 * (Y - y)
                    or abs(y - b) + abs(Y - B) > 0.48 * (Y - y)
                ):
                    break
                if B - b < 0.771 * (Y - y) or B - b > 1.3 * (Y - y):
                    break
                yy = min(b, yy)
                YY = max(B, YY)
                xx = A
            regions.append(
                imprint.word(
                    s["pivot"] + (np.array([x + xx, yy + YY]) / 2 - c) * f,
                    [(xx - x) * f, 0],
                    [0, (YY - yy) * f],
                )
            )
            ranges.append((i, j))
    if not regions or len(regions) > 70:
        return []
    outs = imprint.recognize(net, image, regions, expired, True)
    items = []
    for v, p, ij in zip(outs, regions, ranges):
        if not v:
            continue
        unit = None
        if v["kind"] == "#" and v["support"] >= 3 and v["share"] > 0.57 and v["text"].isdigit():
            if ij[1] - ij[0] + 1 > len(v["text"]):
                continue
            txt = v["text"]
        elif (
            v["unit_strong"] >= 5
            and v["unit_share"] > 0.75
            and not v["text"]
            and UNIT_QUANTITY.get(v["unit"]) in ("current", "voltage", "pressure")
        ):
            unit = v["unit"]
            txt = unit
        else:
            continue
        items.append(
            dict(
                text=txt,
                unit=unit,
                xy=p[0],
                w=float(norm(p[1])),
                h=float(norm(p[2])),
                score=v["support"] + v["strong"] * 0.6,
                support=v["support"],
                strong=v["strong"],
                start=ij[0],
                end=ij[1],
            )
        )
    return items


def label_series(words):
    # Use whole-word recognition and corroborating single-character crops.
    nums = {
        w["start"]: w
        for w in words
        if not w["unit"] and w["start"] == w["end"] and len(w["text"]) == 1 and w["support"] >= 3
    }
    series = [v for v in words if v["unit"] or v["end"] > v["start"] or len(v["text"]) > 1]
    for i, a in nums.items():
        b = nums.get(i + 1)
        if not b or b["support"] < 3 or a["text"] == "0":
            continue
        gap = b["xy"] - a["xy"]
        if (
            not -0.04 * a["h"] < gap[0] - 0.5 * (a["w"] + b["w"]) < 0.36 * a["h"]
            or abs(gap[1]) > 0.235 * a["h"]
        ):
            continue
        if not 0.812 < a["h"] / b["h"] < 1.25:
            continue
        val = a["text"] + b["text"]
        if any(
            w["start"] == i and w["end"] == i + 1 and w["text"] != val and w["score"] >= 7.0 for w in series
        ):
            continue
        h = max(a["h"], b["h"])
        size = gap[0] + 0.5 * (a["w"] + b["w"])
        pos = a["xy"] + 0.5 * np.array([size - a["w"], gap[1]])
        series.append(
            dict(
                text=val,
                unit=None,
                start=i,
                end=i + 1,
                xy=pos,
                w=size,
                h=h,
                score=0.54 * (a["score"] + b["score"]),
                support=min(a["support"], b["support"]),
                strong=min(a["strong"], b["strong"]),
            )
        )
    return list(nums.values()) + series


def unit_at(word):
    return dict(
        unit=word["unit"], xy=word["xy"], w=word["w"], h=word["h"], votes=2, source="adjacent_imprint"
    )


def adjacent(words, stencil, s, c, f):
    """Numbers, larger strokes and a same-baseline suffix provide calibration.
    There is no scale assumption outside the printed run.
    """
    units = [w for w in words if w["unit"] and w["strong"] >= 6]
    if not units:
        return
    o = s["pivot"]
    R = s["radius"]
    size = np.array([v["length"] * v["width"] for v in stencil])
    locs = np.array([stroke_point(v, o, c, f) for v in stencil])
    proposals = []
    for u in units:
        for a in words:
            if a["unit"] or a["support"] < 4 or int(a["text"]) == 0:
                continue
            delta = u["xy"] - a["xy"]
            if not 0.40 < u["h"] / a["h"] < 1.39 or abs(delta[1]) > 0.43 * a["h"]:
                continue
            if not -0.18 * a["h"] < delta[0] - 0.5 * (u["w"] + a["w"]) < 0.51 * a["h"]:
                continue
            dist = np.linalg.norm(locs - a["xy"], axis=1) / R
            if min(dist) > 0.34:
                continue
            end = dist.argmin()
            for step in range(2, 9):
                for direction in (1, -1):
                    idx = np.arange(end, end + direction * len(stencil), direction * step)
                    idx = idx[(idx >= 0) & (idx < len(stencil))]
                    if len(idx) < 3:
                        continue
                    left, right = int(min(idx)), int(max(idx))
                    if not stencil[left]["x"] < 0.0 < stencil[right]["x"]:
                        continue
                    minor = [i for i in range(left, right + 1) if i not in idx]
                    if min(size[idx]) < 1.27 * max(size[minor]):
                        continue
                    if max(size[idx]) > 1.72 * min(size[idx]):
                        continue
                    selected = [a]
                    for j in idx[1:]:

                        def cost(v):
                            loc = norm(v["xy"] - locs[j]) / R
                            radius = norm(v["xy"] - o) / R
                            if (
                                abs(stencil[j]["r"] - radius - (stencil[end]["r"] - norm(a["xy"] - o) / R))
                                > 0.15
                            ):
                                return -1.0
                            if norm(v["xy"] - locs[j]) > min(norm(v["xy"] - w) for w in locs) + 0.014 * R:
                                return -1.0
                            if not 0.62 * a["h"] < v["h"] < 1.49 * a["h"] or loc > 0.361:
                                return -1.0
                            return 3.0 * len(v["text"]) + 0.28 * v["score"] - 5 * loc

                        pool = [v for v in words if not v["unit"] and v["support"] >= 4]
                        b = max(pool, key=cost)
                        if cost(b) <= 0:
                            break
                        selected.append(b)
                    if len(selected) != len(idx):
                        continue
                    nums = np.array([int(v["text"]) for v in selected])
                    if nums[0] == nums[1] or np.ptp(np.diff(nums)) != 0:
                        continue
                    if len({z for v in selected for z in range(v["start"], v["end"] + 1)}) < sum(
                        v["end"] - v["start"] + 1 for v in selected
                    ):
                        continue
                    pitch = (nums[1] - nums[0]) / (idx[1] - idx[0])
                    vals = nums[0] + (np.arange(len(stencil)) - end) * pitch
                    z = interpolate(stencil, vals, s, o, c, f, left, right)
                    if not z:
                        continue
                    value, indices, fraction = z
                    evidence = [
                        dict(
                            x=stencil[i]["x"],
                            value=float(num),
                            text=v["text"],
                            position=locs[i],
                            support=v["support"],
                            numeral=v["xy"],
                        )
                        for i, num, v in zip(idx, nums, selected)
                    ]
                    proposals.append(
                        (
                            dict(
                                method="coincident_scale_letters",
                                value=value,
                                used=evidence,
                                bracket=[dict(position=locs[j], value=float(vals[j])) for j in indices],
                                fraction=fraction,
                                step=float(pitch),
                                inferred=False,
                            ),
                            unit_at(u),
                        )
                    )
    if len({(round(t["value"], 5), u["unit"]) for t, u in proposals}) == 1:
        return proposals[0]


def symmetric(words, a, s, c, f, glyphs):
    """Signed scales may use equal unsigned end markings and a pair of +/- signs."""
    if len(a) % 2 != 1 or not 5 <= len(a) <= 23:
        return
    mid = len(a) // 2
    x = np.array([v["x"] for v in a])
    steps = np.diff(x)
    if max(steps) > 1.22 * min(steps) or abs(x[mid]) > min(steps) * 0.18:
        return
    if min(v["length"] for v in a) < 0.72 * max(v["length"] for v in a):
        return
    o = s["pivot"]
    R = s["radius"]
    if abs(a[0]["r"] - a[-1]["r"]) > 0.061:
        return
    locs = np.array([stroke_point(v, o, c, f) for v in a])
    for va in words:
        if va["unit"] or va["strong"] < 5 or int(va["text"]) <= 0 or norm(va["xy"] - locs[0]) > 0.428 * R:
            continue
        for vb in words:
            if vb["text"] != va["text"] or vb["strong"] < 5 or norm(vb["xy"] - locs[-1]) > 0.428 * R:
                continue
            da, db = va["xy"] - locs[0], vb["xy"] - locs[-1]
            if (
                abs(norm(da) - norm(db)) > 0.067 * R
                or max(abs(va["xy"][1] - vb["xy"][1]), abs(va["h"] - vb["h"])) > 0.15 * R
            ):
                continue
            if abs(va["xy"][0] + vb["xy"][0] - 2 * o[0]) > 0.22 * R or vb["xy"][0] - va["xy"][0] < 0.71 * R:
                continue

            def signs(v, plus):
                for t in glyphs:
                    pos = stroke_point(t, o, c, f)
                    d = (pos - v["xy"]) / v["h"]
                    w, h = t["size"]
                    if not 0.66 < d[1] < 1.56 or abs(d[0]) > 0.53 or not 0.34 < w * f / v["h"] < 0.86:
                        continue
                    if plus and 0.63 < h / w < 1.34 and 0.22 < t["fill"] < 0.68:
                        return True
                    if not plus and h / w < 0.32 and t["fill"] > 0.66:
                        return True

            if not signs(va, False) or not signs(vb, True):
                continue
            mx = int(va["text"])
            vals = np.linspace(-mx, mx, len(a))
            loc = interpolate(a, vals, s, o, c, f, 0, len(a) - 1)
            if not loc or loc[1] != [mid]:
                continue
            edges = [
                dict(
                    x=t["x"],
                    value=float(v),
                    text=word["text"],
                    position=p,
                    support=word["support"],
                    numeral=word["xy"],
                )
                for word, v, p, t in ((va, -mx, locs[0], a[0]), (vb, mx, locs[-1], a[-1]))
            ]
            return dict(
                method="signed_endpoints_and_central_tick",
                value=loc[0],
                used=edges,
                bracket=[dict(position=locs[mid], value=loc[0])],
                fraction=0.0,
                step=mx / mid,
                inferred=True,
            )


def inspect(image, g, s, old, folder, expired):
    if not s["strong"] or s["radius"] < 61.0 or expired():
        return
    track = old.get("read_path")
    labels = (old.get("graduation_evidence") or {}).get("anchors") or []
    refine = track in ("joint_shaft_scale", "measured_minor_graduations") and len(labels) >= 3
    recover = old.get("status") == "unreadable" or track == "local_angular_bracket" and not old.get("unit")
    if not refine and not recover:
        return
    R = s["radius"]
    o = s["pivot"]
    wh = np.array(image.shape[1::-1])
    if refine:
        tip = old.get("tip_xy_normalized")
        if not tip or norm(wh * tip - s["tip"]) > 0.225 * R:
            return
    tile, c, f = normalize(image, o, R)
    signal = layers(tile)
    bright = np.median(signal["lum"][125:-125:5, 125:-125:5])
    theta = arc.angle(s["f"]["crossing"] - o)
    if bright < 125:
        channel = "white"
        levels = (211, 172, 149)
    else:
        if not refine:
            return
        channel = "ink"
        levels = (128, 148, 102)
    net = None
    for threshold in levels:
        if expired():
            return
        ticks, chars = strokes(signal[channel], threshold, c, 288, theta)
        for a in tracks(ticks):
            if refine:
                ans = anchors(old, labels, a, s, wh, c, f)
                if ans:
                    return ans, None
            if not recover or channel != "white" or folder is None or len(a) > 24 or len(chars) > 145:
                continue
            if not (folder / imprint.WEIGHT).is_file():
                continue
            if net is None:
                net = imprint.load(folder / imprint.WEIGHT)
            words = label_series(read_letters(image, a, chars, s, c, f, net, expired))
            ans = adjacent(words, a, s, c, f)
            if ans:
                return ans
            ans = symmetric(words, a, s, c, f, chars)
            if ans:
                return ans, None


def arc_ribbon(layer, c, scale, radial=0.87):
    # Clockwise in image coordinates corresponds to right-to-left on the
    # bottom of a circular dial. Sample the ink with increasing image x.
    walk = np.linspace(176, 4, 752)
    dist = np.linspace(radial - 0.256, radial + 0.256, 148)
    angle = np.deg2rad(walk)
    ux, uy = np.cos(angle), np.sin(angle)
    xy = c + np.dstack([dist[:, None] * u[None] * scale for u in (ux, uy)])
    patch = cv2.remap(layer, xy.astype("f"), None, cv2.INTER_LINEAR)
    return patch, xy


def ribbon_words(a):
    height, width = a.shape
    out = []
    for t in (100, 139, 166):
        n, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(a > t))
        glyphs = sorted(
            [
                (int(x), int(y), int(x + w), int(y + h))
                for x, y, w, h, m in stats[1:]
                if m > 62
                and 18 <= h < 74
                and 4 <= w < 221
                and 9 < y
                and y + h < height - 7
                and x > 0.105 * width
                and x + w < 0.895 * width
            ]
        )
        groups = []
        for x, y, r, b in glyphs:
            if (
                not groups
                or x - groups[-1][2] > max(10, 0.32 * (b - y))
                or abs((y + b) - (groups[-1][1] + groups[-1][3])) > 0.68 * (b - y)
            ):
                groups.append([x, y, r, b])
            else:
                v = groups[-1]
                v[1] = min(y, v[1])
                v[2] = max(r, v[2])
                v[3] = max(b, v[3])
        for x, y, r, b in groups:
            if not 1.32 < (r - x) / (b - y) < 4.95 or r - x < 44:
                continue
            if any(abs(p[0] - x) + abs(p[1] - y) + abs(p[2] - r) + abs(p[3] - b) < 10 for p in out):
                continue
            out.append((x, y, r, b))
    return out[:9]


def red_units(image, s, folder, expired):
    """Two readings of the same curved unit, in colour and in red excess.
    The VAC legend is not itself an electrical volts indication.
    """
    o = s["pivot"]
    R = s["radius"]
    netpath = folder / imprint.WEIGHT
    if expired() or not netpath.is_file() or R < 80:
        return
    t, c, f = normalize(image, o, R)
    layers0 = layers(t)
    signal = layers0["red"]
    if np.mean(signal[::4, ::4] > 130) < 0.023:
        return
    red, xy = arc_ribbon(signal, c, 288)
    red = np.uint8(red.clip(0, 255))
    regions = ribbon_words(red)
    if not regions:
        return
    tags = [imprint.word([0.5 * (x + r), 0.5 * (y + b)], [r - x, 0], [0, b - y]) for x, y, r, b in regions]
    net = imprint.load(netpath)
    tags_a = imprint.recognize(net, red, tags, expired, True)
    colour, _ = arc_ribbon(t, c, 288)
    tags_b = imprint.recognize(net, colour, tags, expired, True)
    found = []
    for region, a, b in zip(regions, tags_a, tags_b):
        if not a or not b or a["unit"] != b["unit"] or a.get("text") or b.get("text"):
            continue
        unit = a["unit"]
        if UNIT_QUANTITY.get(unit) != "pressure":
            continue
        if a["unit_strong"] < 5 or a["unit_share"] < 0.86 or a["unit_count"] < 7:
            continue
        if b["unit_strong"] < 2 or b["unit_share"] < 0.56 or b["unit_count"] < 4:
            continue
        x, y, r, bot = region
        pix = (xy[y:bot, x:r] - c) * f + o
        pts = pix.reshape(-1, 2)
        w, h = np.ptp(pts, axis=0)
        if np.any(pts < 0) or np.any(pts >= image.shape[1::-1]):
            continue
        found.append(
            dict(
                unit=unit,
                xy=pts.mean(0),
                w=w,
                h=h,
                votes=2,
                source="rectified_pressure_legend",
                support=a["unit_strong"] + b["unit_strong"],
            )
        )
    if not found or len({v["unit"] for v in found}) != 1:
        return
    return max(found, key=lambda q: q["support"]), signal, c, f


def minor_stop(s, anchors, signal, c, f):
    """Check the hidden first mark by locating the visible minor before the
    first numeral and all observed subdivisions of the next labelled intervals.
    """
    markers = [t for t in anchors if t["score"] >= 2.4 and t["support"] >= 1]
    if not 4 <= len(markers) <= 11 or not s["strong"]:
        return
    if len(s["edges"]) != 2:
        return
    start, end = sorted(s["edges"], key=lambda q: abs(q["x"]))
    if not start["forward"] or not end["forward"] or abs(start["x"]) > 4.12 or abs(end["x"]) < 68:
        return
    sign = np.sign(end["x"])
    markers.sort(key=lambda t: sign * t["x"])
    if sum(t["support"] >= 2 and t["score"] >= 4.0 for t in markers) < 4:
        return
    if abs(markers[-1]["x"] - end["x"]) > 8.0:
        return
    x = np.array([sign * p["x"] for p in markers])
    v = np.array([p["value"] for p in markers])
    step = np.diff(v)
    if min(step) <= 0 or np.ptp(step) > 0.002 * min(step) or abs(step[0] - v[0]) > 1e-6:
        return
    if min(np.diff(x)) < 11 or max(np.diff(x)) > 1.24 * min(np.diff(x)):
        return
    sep = np.median(np.diff(x))
    if not 0.88 < x[0] / sep < 1.15:
        return
    if abs(start["x"]) > 0.134 * sep:
        return
    ticks, _ = strokes(signal, 105, c, 288, s["heading"])
    points = [
        (sign * t["x"], t)
        for t in ticks
        if t["align"] > 0.97
        and 0.85 < t["r"] < 1.167
        and t["fill"] > 0.62
        and 0.012 < t["width"] < 0.096
        and -0.27 * sep < t["x"] * sign < x[-1] + 0.29 * sep
    ]
    points.sort(key=lambda t: t[0])
    if len(points) != len(x) * 2:
        return
    xs = np.array([a[0] for a in points])
    dr = np.diff(xs) / (sep * 0.5)
    if min(dr) < 0.78 or max(dr) > 1.21 or not 0.375 * sep < xs[0] < 0.63 * sep:
        return
    if np.max(abs(xs[1::2] - x)) > 0.069 * sep:
        return
    if min(p[1]["length"] for p in points[1:-1:2]) < 1.22 * max(p[1]["length"] for p in points[::2]):
        return
    if max(abs(np.diff([p[1]["r"] for p in points]))) > 0.094:
        return
    return dict(
        method="visible_subdivision_at_stop",
        used=markers,
        step=float(step[0] * 0.5),
        bracket=[
            dict(position=stroke_point(points[0][1], s["pivot"], c, f), value=float(v[0] * 0.5)),
            dict(position=markers[0]["position"], value=float(v[0])),
        ],
        inferred=True,
        value=float(v[0] - step[0]),
        end_offset=start["x"],
    )


def wrapped_endpoint(image, s, observed, u):
    """Follow the longer calibrated arc past ±180 degrees. Never interpolate
    across its empty gap. At least four consistent printed values and physical
    major AND minor stroke trains must agree for an obscured non-zero end.
    """
    if not u or UNIT_QUANTITY.get(u["unit"]) != "pressure" or not s["strong"]:
        return
    if len(s["edges"]) != 2 or not all(z["paired"] for z in s["edges"]):
        return
    last, start = sorted(s["edges"], key=lambda q: abs(q["x"]))
    if not (abs(last["x"]) < 3.7 and 43 < abs(start["x"]) < 155):
        return
    sign = 1 if start["x"] > 0 else -1
    width = (sign * (last["x"] - start["x"])) % 360.0
    if not 209.0 < width < 308.0:
        return

    def progress(x):
        return (sign * (x - start["x"]) + 12.0) % 360.0 - 12.0

    o = s["pivot"]
    R = s["radius"]
    if R < 63:
        return
    sample, c, f = normalize(image, o, R)
    channels = layers(sample)
    bright = np.median(channels["lum"][155:-155:5, 155:-155:5]) < 118
    if bright:
        choices = [("white", 210), ("white", 159), ("red", 127)]
    else:
        choices = [("ink", 133), ("ink", 91), ("ink", 166)]
    for source, level in choices:
        strokes0, _ = strokes(channels[source], level, c, 288, s["heading"])
        pool = sorted(
            [
                (progress(t["x"]), t)
                for t in strokes0
                if t["align"] > 0.981
                and 0.836 < t["r"] < 1.23
                and t["fill"] > 0.634
                and -0.035 * width < progress(t["x"]) < 1.025 * width
            ],
            key=lambda z: z[0],
        )
        if not 28 <= len(pool) <= 180:
            continue
        lengths = np.array([z["length"] for x, z in pool])
        big = np.flatnonzero(lengths > 1.46 * np.median(lengths))
        if not 7 <= len(big) <= 34:
            continue
        major = np.array([pool[i][0] for i in big])
        spacing = np.diff(major)
        sd = np.median(spacing)
        if max(spacing) > 1.22 * min(spacing) or min(spacing) < 5.1:
            continue
        if max(abs(major[0]), abs(major[-1] - width)) > 0.18 * sd:
            continue
        if np.ptp(np.diff(big)) or min(np.diff(big)) < 2:
            continue
        if max(lengths[big]) > 1.27 * min(lengths[big]):
            continue
        if np.ptp([z["r"] for _, z in pool]) > 0.158:
            continue
        selected = []
        for t in observed:
            x = progress(t["x"])
            i = int(np.argmin(abs(major - x)))
            if abs(major[i] - x) < 0.164 * sd and t["support"] >= 2 and t["score"] >= 4.2:
                selected.append((i, t))
        if len(selected) < 4:
            continue
        selected.sort(key=lambda z: z[0])
        ids = np.array([i for i, t in selected])
        values = np.array([t["value"] for i, t in selected])
        if min(np.diff(ids)) <= 0 or np.ptp(np.diff(ids)) > 0 or min(np.diff(values)) <= 0:
            continue
        step = np.diff(values) / np.diff(ids)
        if np.ptp(step) > 0.006 * step[0]:
            continue
        if not len(major) - 1 - ids[-1] == ids[1] - ids[0] or ids[0] > ids[1] - ids[0]:
            continue
        if values[0] - ids[0] * step[0] < -1.0e-7:
            continue
        endval = values[-1] + (len(major) - 1 - ids[-1]) * step[0]
        # The first numeric label can be displaced or omitted. Check that
        # all other strongly read numerals support this calibration.
        conflict = False
        for t in observed:
            if t["score"] < 5.4 or t["support"] < 2:
                continue
            delta = progress(t["x"])
            predicted = major[-1] + (t["value"] - endval) / step[0] * sd
            if abs(predicted - delta) > 0.89 * sd:
                conflict = True
        if conflict:
            continue
        if abs(last["x"]) > 0.21 * sd:
            continue
        minor = float(step[0] / (big[1] - big[0]))
        a = pool[big[-1] - 1][1]
        b = pool[big[-1]][1]
        if not min(a["x"], b["x"]) < 0.047 * sd or not max(a["x"], b["x"]) > -0.047 * sd:
            continue
        result = float(np.interp(0.0, [sign * a["x"], sign * b["x"]], [endval - minor, endval]))
        if not endval - 1.001 * minor <= result <= endval:
            continue
        return dict(
            method="continuous_long_sweep",
            value=result,
            used=[u for i, u in selected],
            bracket=[
                dict(position=stroke_point(t, o, c, f), value=float(q))
                for t, q in ((a, endval - minor), (b, endval))
            ],
            inferred=True,
            step=minor,
            end_offset=last["x"],
        )
