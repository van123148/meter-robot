"""Cross-view endpoint fusion for an open fan with obscured intermediate numbers.
Both printed endpoint values and a complete, near-periodic row of tick marks are mandatory.
"""

import cv2
import numpy as np

from . import dial_landmarks as d


def ruler(image, left, right, tip):
    v = right - left
    w = tip - left
    span = np.linalg.norm(v)
    if not 130 < span < 2450 or abs(v[1]) > 0.30 * span or v[0] <= 0:
        return
    if (
        not 0.16 < (v @ w) / span**2 < 0.84
        or not 0.063 * span**2 < v[1] * w[0] - v[0] * w[1] < 0.355 * span**2
    ):
        return
    center = left + np.linalg.solve(2 * np.stack([v, w]), [v @ v, w @ w])
    radius = np.linalg.norm(left - center)
    points = np.stack([left, tip, right]) - center
    lo, mid, hi = np.unwrap(np.arctan2(points[:, 1], points[:, 0]))
    alpha = (mid - lo) / (hi - lo)
    if not 0.62 < hi - lo < 2.20 or not 0.10 < alpha < 0.90:
        return
    length = (hi - lo) * radius
    count = round(length * 3)
    theta = np.linspace(lo, hi, count)
    steps = np.linspace(-0.08, 0.08, 100) * span
    samples = (
        center + np.column_stack([np.cos(theta), np.sin(theta)])[None] * (radius + steps)[:, None, None]
    )
    if np.any(samples < 0) or np.any(samples > np.array(image.shape[1::-1]) - 1):
        return
    polar = cv2.remap(image, np.float32(samples[:, :, 0]), np.float32(samples[:, :, 1]), cv2.INTER_LINEAR)
    pol = cv2.cvtColor(polar, cv2.COLOR_BGR2GRAY).astype("f")

    def extract(start, finish):
        signal = np.mean(pol[start:finish], 0)
        prom = np.median(signal) - signal
        peaks = np.flatnonzero((prom >= cv2.dilate(prom[None], np.ones((1, 13), "u1"))[0]) & (prom > 11))
        if not 13 <= len(peaks) <= 107:
            return
        pitch = np.median(np.diff(peaks))
        target = alpha * (count - 1)
        if pitch < 12:
            return
        # Suppress a distinct shaft crossing only when it splits a normal interval.
        j = int(np.argmin(abs(peaks - target)))
        if (
            0 < j < len(peaks) - 1
            and abs(peaks[j] - target) < pitch * 0.20
            and min(np.diff(peaks[j - 1 : j + 2])) < 0.68 * pitch
            and abs(peaks[j + 1] - peaks[j - 1] - pitch) < 0.20 * pitch
        ):
            peaks = np.delete(peaks, j)
        dist = np.diff(peaks)
        pitch = float(np.median(dist))
        if (
            max(peaks[0], count - 1 - peaks[-1]) > 0.32 * pitch
            or max(abs(dist - pitch)) > 0.28 * pitch
            or np.std(dist) > 0.102 * pitch
            or min(prom[peaks[[0, -1]]]) < 0.91 * np.median(prom[peaks])
        ):
            return
        idx = int(np.searchsorted(peaks, target))
        x, y = peaks[idx - 1 : idx + 1]
        t = (target - x) / (y - x)
        return (
            int(len(dist)),
            float((idx - 1 + t) / len(dist)),
            idx - 1,
            idx,
            float(np.std(dist) / pitch),
            [samples[50, x], samples[50, y]],
        )

    a, b = extract(36, 62), extract(42, 62)
    if not a or not b or a[0] != b[0] or abs(a[1] - b[1]) > 0.15 / a[0]:
        return
    return dict(
        divisions=a[0],
        fraction=a[1],
        lower=a[2],
        upper=a[3],
        variation=a[4],
        ticks=a[5],
        center=center,
        sweep=float(np.degrees(hi - lo)),
    )


def adjacent(image, attempts, expired):
    rays = []
    ends = []
    for views, box, angle, dbg in attempts:
        if expired():
            return
        if (
            dbg.get("fail") != "labels"
            or dbg.get("shaft", 0) < 0.5
            or not dbg.get("marks")
            or not any(o[2] > 0.84 and (o[1] < 0.06 or o[1] > 0.94) for o in dbg["marks"])
        ):
            continue
        known = d.geometry(views)
        arc, mask = d.field(views)
        inv = views[0]["inv"]
        axis = d._shaft_axis(views[0]["patch"], mask, arc, known, {})
        if not axis:
            continue
        tip, unit, length = axis
        ray = d.transform(inv, tip)
        start = d.transform(inv, tip - unit * length * 0.88)
        geo = d._arc_system(arc, known, *axis, {})
        if not geo:
            continue
        origin, coord, _, sweep = geo
        if dbg["shaft"] > 0.86 and dbg["cross_support"] > 0.55:
            rays.append((ray, start, box, views, dbg, angle))
        for m in d.make_anchors(views, arc, coord, sweep):
            if (
                m["score"] < 0.83
                or m["votes"] < 2
                or m["direct"] < 1
                or not (m["at"] < 0.047 or m["at"] > 0.953)
            ):
                continue
            ends.append(dict(m, xy=d.transform(inv, m["xy"]), tick=d.transform(inv, m["tick"]), ray=ray))
    if len(rays) < 3 or len(ends) < 4:
        return
    tip = np.median([r[0] for r in rays], 0)
    near = [r for r in rays if np.linalg.norm(r[0] - tip) < 0.056 * np.linalg.norm(r[0] - r[1])]
    if len(near) < 3:
        return
    centers = []
    for m in ends:
        if any(np.linalg.norm(m["tick"] - t["tick"]) < 8 and m["value"] == t["value"] for t in centers):
            continue
        group = [
            t
            for t in ends
            if abs(t["value"] - m["value"]) < 1e-6
            and np.linalg.norm(t["tick"] - m["tick"]) < 8
            and np.linalg.norm(t["ray"] - tip) < 7
        ]
        if len(group) >= 2 and sum(t["direct"] for t in group) >= 3:
            centers.append(dict(m, tick=np.median([g["tick"] for g in group], 0)))
    if len(centers) != 2:
        return
    left, right = sorted(centers, key=lambda m: m["tick"][0])
    a, b = left["value"], right["value"]
    if b <= a or left["xy"][0] > left["tick"][0] or right["xy"][0] < right["tick"][0]:
        return
    if expired():
        return
    z = ruler(image, left["tick"], right["tick"], tip)
    if not z:
        return
    center = z["center"]
    direction = d.direction(tip - center)
    near = [r for r in near if d.direction(r[0] - r[1]) @ direction > 0.977]
    if len(near) < 2:
        return
    _, start, box, views, dbg, angle = max(near, key=lambda r: r[4]["shaft"] * r[4]["cross_support"])
    for m in centers:
        if abs(d.direction(m["tick"] - center) @ d.direction(m["xy"] - m["tick"])) < 0.83:
            return
    step = (b - a) / z["divisions"]
    reading = a + (b - a) * z["fraction"]
    lo, hi = [dict(value=a + i * step) for i in (z["lower"], z["upper"])]
    rect = np.r_[
        np.min([left["xy"], right["xy"], start, tip], 0), np.max([left["xy"], right["xy"], start, tip], 0)
    ]
    rect = np.clip(
        (rect + np.tile([np.linalg.norm(right["xy"] - left["xy"])], 4) * [-0.09, -0.10, 0.09, 0.13])
        / np.tile(image.shape[1::-1], 2),
        0,
        1,
    )
    evidence = dict(
        divisions=z["divisions"],
        pitch_variation=z["variation"],
        indices=[z["lower"], z["upper"]],
        bracket_ticks=[(pt / image.shape[1::-1]).tolist() for pt in z["ticks"]],
    )
    return dict(
        value=reading,
        near=(lo, hi),
        anchors=[left, right],
        direct=2,
        diagnostics=dict(dbg, sweep=z["sweep"], position=z["fraction"]),
        alpha=z["fraction"],
        inv=np.eye(2, 3),
        origin=center,
        tip=tip,
        start_of_visible=start,
        corroboration=len(near) - 1,
        method="verified_endpoint_grid",
        graduations=evidence,
        angular_value=reading,
        other_visible_shaft=False,
        box=rect.tolist(),
        tile_views=views,
        rotation=angle,
    )
