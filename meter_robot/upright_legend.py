"""Cross-check upright unit imprints on a dial. Always use both axes, including for A and V."""

import math

import cv2
import numpy as np

from .dial_landmarks import blend, extent, group, summarize
from .measurement_units import UNIT_QUANTITY
from .unit_spelling import verify

IMPRINTS = (
    "V",
    "mV",
    "kV",
    "A",
    "mA",
    "µA",
    "kA",
    "bar",
    "MPa",
    "kPa",
    "psi",
    "Pa",
    "mbar",
    "kg/cm²",
    "°C",
    "Hz",
    "kgf/cm²",
    "inH2O",
    "-",
)


def close(a, b):
    l, t, r, d = a
    x, y, z, h = b
    return abs(x + z - l - r) < 0.88 * max(z - x, r - l) and abs(y + h - t - d) < 0.91 * max(h - y, d - t)


def groups(views):
    for g in group(views, "unit", 0.045, 0.105)[:5]:
        if len(g) < 2:
            continue
        names, _, _, support = summarize(g)
        if not names or support < 0.108 * len(views):
            continue
        label, s = names.most_common(1)[0]
        yield (
            blend(g, "xy"),
            blend(g, "axes"),
            dict(
                label=label,
                views=len(g),
                fraction=s / support,
                strength=support / len(views),
                from_dial=True,
            ),
        )


def boxes(rows, wh):
    for e in rows:
        if e["label"] not in IMPRINTS or e["support"] < 3 or e["conf"] < 0.45:
            continue
        x, y, z, h = np.asarray(e["box"]) * np.tile(wh, 2)
        if min(z - x, h - y) < 4:
            continue
        yield (
            np.array([(x + z) / 2, (y + h) / 2]),
            np.diag([z - x, h - y]),
            dict(
                label=e["label"],
                views=e["support"],
                fraction=e["spelling"],
                strength=e["conf"],
                from_dial=False,
            ),
        )


def verify_prints(net, image, tile_sets, rows, device="cpu", expired=lambda: False, inspect=None):
    wh = np.array(image.shape[1::-1])
    cards = []
    info = []

    def one(pos, axes, e, region):
        u, v = axes
        w, h = map(np.linalg.norm, axes)
        if min(w, h) < 3.7 or max(w, h) / max(min(w, h), 0.001) > 14.6:
            return
        if u[0] * v[1] - u[1] * v[0] < 0.48 * w * h:
            return
        if w < 0.36 * h or max(w, h) > 0.65 * region:
            return
        corners = (pos + np.array([[dx, dy] for dx in (-0.5, 0.5) for dy in (-0.5, 0.5)]) @ axes) / wh
        if np.any(corners < -0.007) or np.any(corners > 1.007):
            return
        rect = np.clip(np.r_[corners.min(0), corners.max(0)], 0, 1)
        if min(rect[2:] - rect[:2]) < 0.001:
            return
        start = len(cards)
        for pixels in (21.0, 17.0, 26.0):
            mat = np.column_stack([u * h / w, v]) * max(w / h / 125, 1.0 / pixels)
            mat = np.column_stack([mat, pos - mat @ [92, 27.5]])
            crop = cv2.warpAffine(image, mat, (176, 56), flags=1 | cv2.WARP_INVERSE_MAP, borderMode=1)
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            lo, hi = np.percentile(g, (3.0, 97.0))
            eq = np.uint8(np.clip(8 + (g.astype("f") - lo) * 236 / max(19.0, hi - lo), 0.0, 255.0))
            cards.extend([g, eq])
        e.update(
            box=rect.tolist(),
            slope=math.degrees(math.atan2(u[1], u[0])),
            height=float(h),
            ratio=float(w / h),
        )
        info.append(e)
        if inspect is not None:
            inspect.append((e, cards[start + 1]))

    for views in tile_sets:
        if expired():
            return []
        if not views:
            continue
        for a, b, c in groups(views):
            if len(info) < 20:
                one(a, b, c, extent(views[0]))
    for a, b, c in boxes(rows, wh):
        if len(info) < 26:
            one(a, b, c, max(wh))
    if not cards or expired():
        return []
    vals = verify(net, cards, device)
    for item, chunk in zip(info, np.split(vals, len(info))):
        a = chunk.mean(0)
        i = int(a.argmax())
        item.update(
            name=IMPRINTS[i],
            conf=float(a[i]),
            count=int((chunk.argmax(1) == i).sum()),
            peak=float(chunk[:, i].max()),
        )
    return info


def elect(info, rows, existing=None):
    good = []
    for e in info:
        lab = e["name"]
        conf = e["conf"]
        if lab == "-" or lab not in UNIT_QUANTITY or conf < 0.61 or e["count"] < 4:
            continue
        support = e["strength"]
        fraction = e["fraction"]
        near = [
            r
            for r in rows
            if close(e["box"], r["box"]) and r["label"] == lab and r["support"] >= 3 and r["conf"] > 0.45
        ]
        agree = e["label"] == lab and fraction > 0.39
        positive = e["from_dial"] and agree
        if not e["from_dial"] and abs(e["slope"]) < 1.0:
            # Inverted lettering can turn a V into a delta or A. The sign of the axes is independent of the crop rotation.
            continue
        echoes = [
            other
            for other in info
            if other is not e
            and close(e["box"], other["box"])
            and other["conf"] > 0.63
            and other["name"] == lab
            and other["from_dial"]
        ]
        if not near and not echoes and (conf < 0.91 or support < 0.35):
            continue
        if (
            positive
            and (support > 0.21 or (support > 0.12 and echoes and fraction > 0.68))
            and (conf > 0.69 or (conf > 0.61 and echoes))
            and (fraction > 0.66 or near or echoes)
        ):
            strength = 0.53 * conf + 0.20 * fraction + 0.27 * support
        elif near and conf > 0.84 and support > 0.17 and (echoes or e["ratio"] > 1.48 or conf > 0.96):
            strength = 0.57 * conf + 0.07 * fraction + 0.26 * support
        elif (
            echoes
            and support > 0.28
            and conf > 0.91
            and (e["ratio"] > 2.25 or any(t["label"] == lab and t["fraction"] > 0.31 for t in echoes))
        ):
            strength = 0.53 * conf + 0.28 * support
        else:
            continue
        if near:
            strength += 0.065
        if echoes:
            strength += 0.045 * min(4, len(echoes))
        if strength < 0.57:
            continue
        good.append(
            dict(
                label=lab,
                box=e["box"],
                conf=support,
                spelling=conf,
                agree=e["count"],
                support=e["views"],
                landmark=positive,
                rank=strength,
                slope=e["slope"],
                confirmations=len(echoes),
            )
        )
    if not good:
        return existing
    good.sort(key=lambda v: -v["rank"])
    top = good[0]
    if any(a["label"] != top["label"] and a["rank"] > 0.78 * top["rank"] for a in good[1:]):
        if (
            existing
            and existing.get("landmark")
            and existing["label"] == top["label"]
            and top["confirmations"] >= 2
        ):
            return existing
        return None
    if existing and existing["label"] != top["label"]:
        if not top["landmark"] or top["rank"] < 0.76 or existing.get("landmark"):
            return None
    if not existing or top["label"] != existing["label"] or top["rank"] > existing["rank"]:
        return top
    return existing


def roundel(a, origin, r):
    offset = np.maximum(np.rint(origin - 0.74 * r).astype(int), 0)
    x, y = offset
    z, b = np.minimum(np.rint(origin + 0.74 * r).astype(int), a.shape[1::-1])
    q = a[y:b, x:z]
    if min(q.shape[:2]) < 35 or max(q.shape[:2]) > 1800:
        return
    g = cv2.cvtColor(q, cv2.COLOR_BGR2GRAY)
    base = np.median(g)
    hi = np.percentile(g, 95)
    if hi - base < 49:
        return
    for threshold in (0.54, 0.73):
        out = cv2.findContours(
            np.uint8(g > base + threshold * (hi - base)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        for c in out:
            area = cv2.contourArea(c)
            cx, cy, w, h = cv2.boundingRect(c)
            sz = (w + h) * 0.5
            factor = area / (w * h)
            if (
                min(w, h) < 11
                or not 0.17 < sz / r < 0.45
                or not 0.68 < w / h < 1.44
                or not 0.58 < factor < 0.92
            ):
                continue
            pos = offset + [cx + w / 2, cy + h / 2]
            if not 0.19 < np.linalg.norm(pos - origin) / r < 0.71:
                continue
            yield pos, sz


def rectify(a, c, sz, ang):
    M = cv2.getRotationMatrix2D(tuple(c), ang, 96 / sz)
    M[:, 2] += [48 - c[0], 48 - c[1]]
    b = cv2.warpAffine(a, M, (96, 96), flags=2)
    g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    t = np.arange(96) - 47.5
    inside = t[:, None] ** 2 + t**2 < 41.0**2
    l, h = np.percentile(g[inside], [4, 89])
    g[~inside] = int(h)
    v = np.uint8(np.clip(5 + ((g.astype("f") - l) * 245 / max(h - l, 15)), 0, 255))
    return v


def badge_read(net, image, origin, r, device="cpu", expired=lambda: False):
    if not 36.0 < r < 1.3 * max(image.shape[:2]) or not np.all(np.isfinite(origin)):
        return
    tested = []
    found = []
    for pos, diameter in roundel(image, origin, r):
        if expired() or len(tested) >= 10:
            break
        if any(np.linalg.norm(pos - c) < diameter * 0.24 for c in tested):
            continue
        tested.append(pos)
        tile = rectify(image, pos, diameter, 0.0)
        y, x = np.nonzero(tile < 122)
        if not 420 < len(x) < 2350:
            continue
        _, axes = np.linalg.eigh(np.cov(np.stack([x, y])))
        angle = (np.rad2deg(np.arctan2(*axes[::-1, -1])) + 90) % 180 - 90
        if abs(angle) > 55:
            continue
        upright = rectify(image, pos, diameter, angle)
        # Reject screw slots, a cross or a solid hub even if the classifier is confident.
        blobs = cv2.connectedComponentsWithStats(np.uint8(upright < 126))[2][1:]
        letters = [
            (l, t, w, h)
            for l, t, w, h, n in blobs
            if 15 < h < 69 and 3 < w < 42 and n > 80 and 27 < t + h * 0.5 < 68
        ]
        if not 2 <= len(letters) <= 5 or np.ptp([l + w * 0.5 for l, t, w, h in letters]) < 25:
            continue
        cards = []
        for theta in (angle, angle - 7, angle + 7):
            normalized = rectify(image, pos, diameter, theta)
            for height in (64, 70, 78, 84):
                side = round(88 * height / 56) - 48
                card = cv2.copyMakeBorder(normalized, 0, 0, side, side, 0, value=250)
                cards.append(
                    cv2.resize(
                        card[48 - height // 2 : 48 + height // 2], (176, 56), interpolation=cv2.INTER_AREA
                    )
                )
        if expired():
            return
        val = verify(net, cards, device)
        avg = val.mean(0)
        i = int(avg.argmax())
        name = IMPRINTS[i]
        count = int((val.argmax(1) == i).sum())
        if (
            UNIT_QUANTITY.get(name) != "pressure"
            or not 2 <= len(name) <= 5
            or abs(len(name) - len(letters)) > 1
        ):
            continue
        if count < 10 or avg[i] < 0.76 or val[:, i].max() < 0.955:
            continue
        if any(avg[j] > 0.115 for j in range(len(avg) - 1) if j != i):
            continue
        box = np.clip(
            np.r_[pos - 0.5 * diameter, pos + 0.5 * diameter] / np.tile(image.shape[1::-1], 2), 0, 1
        )
        found.append(
            dict(
                label=name,
                box=box.tolist(),
                conf=float(avg[i]),
                spelling=float(val[:, i].max()),
                agree=count,
                support=len(cards),
                rank=float(avg[i]),
                slope=float(angle),
                landmark=True,
            )
        )
    if len(found) == 1 and not expired():
        return found[0]
