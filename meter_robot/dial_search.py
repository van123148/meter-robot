"""Independent face proposals. A circular rim, panel window or earlier box is a search cue only."""

import math

import cv2
import numpy as np

from . import dial_landmarks as core


def overlap(a, b):
    pos = np.maximum(np.asarray(a[:2]), b[:2])
    end = np.minimum(np.asarray(a[2:]), b[2:])
    total = np.prod(np.maximum(0, end - pos))
    aa = max(0.000001, (a[2] - a[0]) * (a[3] - a[1]))
    bb = max(0.000001, (b[2] - b[0]) * (b[3] - b[1]))
    return total / min(aa, bb), min(aa, bb) / max(aa, bb)


def panel_windows(base):
    # Compact light windows surrounded by a dark housing. A specular edge by itself is insufficient.
    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    candidates = []
    for threshold in (135, 178, 213):
        mask = cv2.morphologyEx(np.uint8(gray > threshold), cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if not 0.0028 * w * h < area < 0.105 * w * h:
                continue
            rect = cv2.minAreaRect(c)
            u, v = rect[1]
            if min(u, v) < 24 or not 0.46 < u / v < 2.17 or area < 0.56 * u * v:
                continue
            x, y, b, d = cv2.boundingRect(c)
            if x < 3 or y < 3 or x + b > w - 3 or y + d > h - 3:
                continue
            border = max(4, round(0.1 * min(b, d)))
            outer = gray[
                max(0, y - border) : min(h, y + d + border), max(0, x - border) : min(w, x + b + border)
            ]
            rim = np.r_[outer[0], outer[-1], outer[1:-1, 0], outer[1:-1, -1]]
            core = gray[y + d // 5 : y + 4 * d // 5, x + b // 5 : x + 4 * b // 5]
            level = np.median(core)
            if level - np.median(rim) < 45 or level - np.percentile(core, 3) < 36:
                continue
            score = area / (u * v) + min(0.4, float(level - np.median(rim)) * 0.002)
            for scale in (1.12, 1.5):
                half = np.array([b / w, d / h]) * 0.5 * scale
                ctr = np.array([(x + 0.5 * b) / w, (y + 0.5 * d) / h])
                box = np.clip(np.r_[ctr - half, ctr + half], 0.0, 1.0).tolist()
                candidates.append((score, box))
    keep = []
    for _, box in sorted(candidates, reverse=True):
        if any(min(overlap(b, box)) > 0.72 for b in keep):
            continue
        keep.append(box)
        if len(keep) == 5:
            break
    return keep


def face_candidates(image, prior):
    h, w = image.shape[:2]
    maxside = min(620.0, float(max(w, h)))
    ww, hh = np.rint(maxside / max(h, w) * np.array([w, h])).astype(int)
    if min(hh, ww) < 64:
        return []
    base = cv2.resize(image, (ww, hh), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 1.0)
    eq = cv2.createCLAHE(2.0, (7, 7)).apply(g)
    scores = []

    def offer(l, t, r, b, s):
        x = (r + l) / 2
        y = (b + t) / 2
        ext = max(r - l, b - t)
        if ext < 0.115 * min(ww, hh) or ext * max(h, w) / maxside < 60:
            return
        box = np.clip([l / ww, t / hh, r / ww, b / hh], 0.0, 1.0).tolist()
        if (box[2] - box[0]) * (box[3] - box[1]) < 0.008:
            return
        center = 1.0 - math.hypot(x / ww - 0.5, y / hh - 0.5)
        coverage = min(1.0, math.sqrt((r - l) * (b - t) / (hh * ww)))
        scores.append((s + 0.28 * center + 0.51 * coverage, box))

    def props(masks):
        for mask in masks:
            contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            for c in contours:
                if len(c) < 69:
                    continue
                area = abs(cv2.contourArea(c))
                if area < 0.006 * ww * hh or area > 0.945 * ww * hh:
                    continue
                x, y, s, t = cv2.boundingRect(c)
                if not 0.45 < s / t < 2.84 or area < 0.33 * s * t:
                    continue
                if area > 0.745 * s * t:
                    error = cv2.arcLength(c, True) / max(1.0, 2 * (s + t))
                    q = min(1.0, area / (s * t)) - 0.15 * abs(error - 1)
                    offer(x - 0.08 * s, y - 0.14 * t, x + 1.08 * s, y + 1.14 * t, q)
                    if s > 1.32 * t:
                        offer(x - 0.08 * s, y - 0.1 * t, x + 1.08 * s, y + 1.78 * t, q - 0.09)
                try:
                    (cx, cy), (a, b), theta = cv2.fitEllipse(c[::2])
                except cv2.error:
                    continue
                if min(a, b) < 25 or min(a, b) < 0.50 * max(a, b) or max(a, b) > 1.20 * maxside:
                    continue
                if not 0.75 < area / (a * b * math.pi * 0.25) < 1.11:
                    continue
                rad = math.radians(theta)
                mat = np.array([[math.cos(rad), math.sin(rad)], [-math.sin(rad), math.cos(rad)]])
                sides = (c[::3, 0] - [cx, cy]) @ mat.T * 2 / [a, b]
                err = abs(np.linalg.norm(sides, axis=1) - 1)
                if np.median(err) > 0.091 or np.percentile(err, 90) > 0.28:
                    continue
                level = 1.32 - 2.4 * np.median(err)
                off = 0.57 * max(a, b)
                offer(cx - off, cy - off, cx + off, cy + off, level)

    edge = cv2.Canny(eq, 44, 120)
    masks = [edge, cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))]
    for v in [64, 123, 184]:
        masks.append(cv2.threshold(eq, v, 255, cv2.THRESH_BINARY)[1])
    props(masks)
    # The rim may be interrupted by glare, a mounting clip or a translucent cover.
    circles = cv2.HoughCircles(
        g,
        cv2.HOUGH_GRADIENT,
        1.22,
        max(24, 0.145 * min(ww, hh)),
        param1=115,
        param2=45,
        minRadius=max(23, int(min(ww, hh) * 0.085)),
        maxRadius=int(0.54 * min(ww, hh)),
    )
    if circles is not None:
        for i, (x, y, r) in enumerate(circles[0, :6]):
            b = float(r) * 1.17
            offer(x - b, y - b, x + b, y + b, 1.22 - min(0.4, 0.092 * i))
    candidates = []
    for score, box in sorted(scores, key=lambda r: -r[0]):
        if any(s > 0.896 and ratio > 0.68 for s, ratio in [overlap(v, box) for v in candidates]):
            continue
        candidates.append(box)
        if len(candidates) >= 9:
            break
    out = []

    def add(box):
        if box is None or len(box) != 4 or not np.all(np.isfinite(box)):
            return
        if any(min(overlap(v, box)) > 0.862 for v in out):
            return
        out.append(np.clip(box, 0.0, 1.0).tolist())

    for box in core.choose_boxes(prior):
        add(box)
    for region in (prior.get("localization") or {}).get("face_boxes", [])[:4]:
        add(region)
    add((prior.get("classification") or {}).get("bbox"))
    for b in (prior.get("electrical_face_proposals") or [])[:2]:
        add(b["bbox"])
    add([0, 0, 1, 1])
    for box in candidates:
        add(box)
    if prior.get("value") is None:
        for box in panel_windows(base):
            add(box)
    return out


def impression(raw):
    items, planes = raw

    def top(tag):
        return max([p["heat"] for p in items if p["kind"] == tag] or [0.0])

    marks = [p for p in items if p["kind"] == "numeral" and p["heat"] > 0.25]
    if len(marks) < 2:
        return 0.0
    letter = sum(m["heat"] * (0.54 + m["conf"] * 0.46) for m in marks)
    shaft = float(np.count_nonzero(planes[1] > 0.31))
    return (
        min(6.2, letter) * 0.44
        + 0.6 * top("hub")
        + 1.27 * top("cross")
        + 0.57 * min(top("start"), top("end"))
        + 0.28 * top("unit")
        + 0.65 * min(1.0, shaft / 21.0)
    )


def shortlist(net, device, image, prior, expired=lambda: False, limit=5):
    boxes = face_candidates(image, prior)
    if expired() or not boxes:
        return []
    trials = []

    def check(rows):
        batch = []
        pairs = []

        def scan():
            if not batch or expired():
                return
            ls = core.locate(net, device, pairs)
            for (b, t), raw in zip(batch, ls):
                s = impression(raw)
                if s > 1.2:
                    trials.append((s, b, t, raw))
            batch.clear()
            pairs.clear()

        for box, angle in rows:
            if expired():
                return
            pairs_i = list(core.roi_tiles(image, box, [(0.985, angle, 0.28, False)]))
            if pairs_i:
                batch.append((box, angle))
                pairs.extend(pairs_i)
            if len(batch) == 4:
                scan()
        scan()

    check([(b, 0.0) for b in boxes])
    trials.sort(key=lambda t: -t[0])
    # The endpoint chord provides a rotation without assuming an upright instrument.
    extra = []
    for s, box, theta, (items, _) in trials[:4]:
        a = next((v for v in items if v["kind"] == "start" and v["heat"] > 0.25), None)
        b = next((v for v in items if v["kind"] == "end" and v["heat"] > 0.25), None)
        if a and b:
            v = b["xy"] - a["xy"]
            tilt = math.degrees(math.atan2(v[1], v[0]))
            if abs(tilt) > 14:
                extra.append((box, tilt))
    if not trials or trials[0][0] < 4.75:
        seeds = [t[1] for t in trials[:3]]
        for b in boxes[:5]:
            if b not in seeds:
                seeds.append(b)
        for b in seeds[:4]:
            extra += [(b, z) for z in (90.0, -90.0, 180.0)]
    if extra:
        check(extra)
    trials.sort(key=lambda t: -t[0])
    winners = []
    for s, b, t, _ in trials:
        if s < max(1.85, trials[0][0] * 0.57):
            break
        if any(
            min(overlap(a, b)) > 0.855 and abs((t - angle + 180) % 360 - 180) < 15 for a, angle in winners
        ):
            continue
        winners.append((b, t))
        if len(winners) >= limit:
            break
    return winners
