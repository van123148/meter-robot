"""Backlit dials: separate luminous strokes from housings, read printed factors and decimal markings."""

from collections import Counter

import cv2
import numpy as np

UNITS = ["kPa", "MPa", "Pa", "bar", "psi", "V", "A", "mA", "mV", "rpm"]
FACTORS = ["10", "100", "1000"]
KEYS = (
    ["other"]
    + [f + " " + u for f in FACTORS for u in UNITS]
    + [str(i) + ".0" for i in range(21)]
    + [str(i) + ".5" for i in range(10)]
    + ["0", "1", "2", "4", "6", "8", "10", "20", "30", "40", "50", "60", "75", "80", "100"]
)


def light_mask(frame):
    peak = frame.max(2)
    sat = peak - frame.min(2)
    top = cv2.morphologyEx(peak, cv2.MORPH_TOPHAT, cv2.getStructuringElement(2, (35, 35)))
    score = peak.astype("f") + 0.5 * (sat.astype("f") + top)
    return np.uint8((sat > 45) & (score > np.percentile(score, 95)))


def candidates(frame, m):
    key = min(m.shape)
    boxes = []
    for w in (max(4, round(key / 47)), max(3, round(key / 83))):
        u = cv2.dilate(m, np.ones((3, w), "u1"))
        stats = cv2.connectedComponentsWithStats(u)[2][1:]
        for x, y, l, h, n in stats:
            x, y, l, h = map(int, (x + w // 2, y + 1, l - w + 1, h - 2))
            if (
                n < m.size * 0.00054
                or not 0.73 < l / max(h, 1) < 6.8
                or not 8 <= h <= 0.135 * key
                or l < 0.039 * key
            ):
                continue
            if x < 0 or y < 0 or min(m.shape[1] - x - l, m.shape[0] - y - h) < 2:
                continue
            if any(np.linalg.norm(np.subtract([x, y, l, h], z)) < 0.13 * h for z in boxes):
                continue
            boxes.append((x, y, l, h))
    return boxes[:40]


def cards(frame, boxes, m):
    words = []
    ids = []
    peak = frame.max(2)
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    s = peak - frame.min(2)
    for i, (x, y, w, h) in enumerate(boxes):
        for ch in (peak, g, m * 255, s):
            a = ch[y : y + h, x : x + w]
            for factor in (1.0, 0.88, 1.11) if w / h > 2.6 else (1.0, 0.84):
                ht = 29
                wide = round(np.clip(w / h * ht * factor, 18, 126))
                tile = np.full((48, 144), int(np.percentile(a, 12)), "u1")
                l = (144 - wide) // 2
                tile[9 : 9 + ht, l : l + wide] = cv2.resize(a, (wide, ht), interpolation=2)
                words.append(tile)
                ids.append(i)
    return words, ids


def opinions(net, device, frame, boxes, m, expired=lambda: False):
    import torch

    if not boxes:
        return []
    imgs, ids = cards(frame, boxes, m)
    scores = []
    with torch.inference_mode():
        for i in range(0, len(imgs), 48):
            if expired():
                return []
            scores.extend(
                net(torch.from_numpy(np.stack(imgs[i : i + 48]))[:, None].float().to(device) / 255)
                .softmax(-1)
                .cpu()
                .numpy()
            )
    groups = []
    for i, b in enumerate(boxes):
        zz = np.array([v for j, v in zip(ids, scores) if j == i])
        idx = np.argsort(-zz.mean(0))[:4]
        groups.append(
            (
                b,
                [
                    (KEYS[t], float(zz[:, t].mean()), float(zz[:, t].max()), int(np.sum(zz.argmax(1) == t)))
                    for t in idx
                ],
            )
        )
    return groups


def elliptical_ticks(m, expired=lambda: False):
    d = min(m.shape)
    h, w = m.shape
    _, idx, stats, centers = cv2.connectedComponentsWithStats(m)
    pts = np.float32(
        [
            c
            for c, (x, y, a, b, s) in zip(centers[1:], stats[1:])
            if 0.000012 * d * d < s < 0.0012 * d * d and 0.007 * d < max(a, b) < 0.092 * d
        ]
    )
    if not 30 <= len(pts) < 680:
        return
    rng = np.random.default_rng(12)
    answers = []
    for trial in range(450):
        if trial % 25 == 0 and expired():
            return
        sel = pts[rng.choice(len(pts), 6, False)]
        for step in range(3):
            try:
                ctr, wh, tilt = cv2.fitEllipse(sel)
            except cv2.error:
                break
            if not (
                0.26 * d < min(wh)
                and max(wh) < 1.48 * d
                and min(wh) > 0.48 * max(wh)
                and 0.1 * w < ctr[0] < 0.9 * w
                and 0.1 * h < ctr[1] < 0.9 * h
            ):
                break
            t = np.deg2rad(tilt)
            rot = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
            mat = rot.T @ np.diag(2 / np.array(wh)) @ rot
            z = (pts - ctr) @ mat.T
            dist = np.linalg.norm(z, axis=1)
            ix = abs(dist - 1.0) < (0.055, 0.038, 0.028)[step]
            sel = pts[ix]
            if len(sel) < 21:
                break
        else:
            angle = np.arctan2(z[ix, 1], z[ix, 0])
            bins = len(np.unique(np.floor(angle * 36 / np.pi)))
            if bins >= 20:
                answers.append((bins - 0.18 * np.sum(dist > 1.12) + 0.13 * len(sel), np.array(ctr), mat))
    if not answers:
        return
    score, ctr, mat = max(answers, key=lambda x: x[0])
    return ctr, mat, score


def shaft(m, ctr, mat):
    d = min(m.shape)
    rev = np.linalg.inv(mat)
    lines = cv2.HoughLinesP(
        m * 255, 1.0, np.pi / 360, int(0.082 * d), minLineLength=int(0.17 * d), maxLineGap=int(0.011 * d)
    )
    if lines is None:
        return
    paths = []
    for line in lines[:65]:
        a, b = sorted((line.reshape(2, 2) - ctr) @ mat.T, key=np.linalg.norm)
        if np.linalg.norm(a) > 0.35 or not 0.64 < np.linalg.norm(b) < 1.16:
            continue
        r = b - a
        r /= np.linalg.norm(r)
        norm = np.array([-r[1], r[0]])
        off = norm @ a
        if abs(off) > 0.17:
            continue
        steps = (np.linspace(0.21, 0.85, 60)[:, None] * r + off * norm) @ rev.T + ctr
        if np.any(steps < 1) or np.any(steps >= np.array(m.shape[1::-1]) - 1):
            continue
        x, y = np.rint(steps).astype(int).T
        if np.mean(m[y, x]) < 0.71:
            continue
        pt = r * np.sqrt(1 - off**2) + off * norm
        paths.append(np.degrees(np.arctan2(pt[1], pt[0])) % 360)
    if len(paths) < 3:
        return
    z = ((np.array(paths) - paths[0] + 180) % 360) - 180
    if np.ptp(z) > 8:
        return
    return (paths[0] + np.median(z)) % 360


def ring_angles(m, ctr, mat, min_signal=84):
    angles = np.arange(0, 360, 0.25)
    arc = np.deg2rad(angles)
    vec = np.c_[np.cos(arc), np.sin(arc)] @ np.linalg.inv(mat).T
    z = np.float32(ctr + np.linspace(0.856, 1.032, 34)[:, None, None] * vec)
    signal = cv2.remap(m * 255, z[:, :, 0], z[:, :, 1], 1).mean(0)
    sig = np.tile(signal, 3)
    indices = np.flatnonzero((sig > min_signal) & (sig == cv2.dilate(sig[None], np.ones((1, 25), "u1"))[0]))
    peaks = []
    for i in sorted(indices, key=lambda j: -sig[j]):
        if i < 1440 or i >= 2880 or any(abs((a - i / 4 + 180) % 360 - 180) < 3 for a, h in peaks):
            continue
        peaks.append((float(angles[i - 1440]), float(sig[i])))
    return peaks


def numerals(net, device, a, boxes, m, expired=lambda: False):
    import torch

    syms = "_0123456789.-"
    tiles = []
    idx = []
    for c in (a.max(2), cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), m * 255):
        for i, (x, y, w, h) in enumerate(boxes):
            for fac in (0.88, 1.12, 0.72, 1.0):
                ht = round(28 * fac)
                width = round(min(88, w / h * ht))
                patch = c[y : y + h, x : x + w]
                card = np.full((48, 104), np.percentile(patch, 8), "u1")
                sx = (104 - width) // 2
                sy = (48 - ht) // 2
                card[sy : sy + ht, sx : sx + width] = cv2.resize(patch, (width, ht), interpolation=2)
                tiles.extend([card, 255 - card])
                idx.extend([i, i])
    votes = [Counter() for _ in boxes]
    with torch.inference_mode():
        for j in range(0, len(tiles), 48):
            if expired():
                return []
            conf, chars = (
                net(torch.from_numpy(np.stack(tiles[j : j + 48]))[:, None].float().to(device) / 255)
                .softmax(-1)
                .max(-1)
            )
            for k, p, l in zip(idx[j : j + 48], conf.cpu().numpy(), chars.cpu().numpy()):
                word = "".join(syms[v] for v in l).rstrip("_")
                if not word.replace(".", "", 1).isdigit() or p.min() < 0.5:
                    continue
                votes[k][word] += 1
    return votes


def num_tracks(boxes, ctr, mat, peaks, votes):
    from itertools import combinations

    obs = []
    for (x, y, w, h), counts in zip(boxes, votes):
        rel = mat @ (np.array([x + w * 0.5, y + h * 0.5]) - ctr)
        a = float(np.degrees(np.arctan2(rel[1], rel[0])) % 360)
        if not 0.55 < np.linalg.norm(rel) < 0.91 or not 1.2 < w / h < 4.5:
            continue
        nearby = [
            (abs((theta - a + 180) % 360 - 180) - 0.020 * r, theta)
            for theta, r in peaks
            if abs((theta - a + 180) % 360 - 180) < 9 and r > 125
        ]
        if not nearby:
            continue
        for txt, n in counts.most_common(4):
            if n >= 4 and "." in txt and not txt.endswith(".") and float(txt) > 0:
                obs.append((min(nearby)[1], float(txt), n, [x + w * 0.5, y + h * 0.5]))
    if len(obs) > 22:
        return
    tracks = []
    for a, b, c, d in combinations(sorted(obs, key=lambda o: o[1]), 4):
        marks = [a, b, c, d]
        vals = np.array([m[1] for m in marks])
        intervals = np.diff(vals)
        if intervals.min() <= 0 or np.ptp(intervals) > 0.0001:
            continue
        angles = np.unwrap(np.deg2rad([m[0] for m in marks])) * 180 / np.pi
        dif = np.diff(angles)
        if min(dif) < 14 or max(dif) > 95 or min(dif) < 0.78 * max(dif) or sum(m[2] for m in marks) < 25:
            continue
        tracks.append((marks, angles, vals))
    if len({tuple(q[2]) for q in tracks}) == 1:
        return max(tracks, key=lambda z: sum(m[2] for m in z[0]))


def end_label(frame, mask, ctr, mat, theta, marks, net, device, expired):
    # Resolve a partly covered final numeral from lettering in the same colour as
    # the other print. Preserve the unprocessed image for the pointer itself.
    pt = ctr + np.linalg.solve(mat, [0.74 * np.cos(np.radians(theta)), 0.74 * np.sin(np.radians(theta))])
    r = np.linalg.norm(pt - ctr)
    ch = frame.argmax(2)
    cols = []
    for _, _, _, p in marks:
        x, y = np.int32(p)
        t = int(max(4, r * 0.12))
        sl = np.s_[max(0, y - t) : y + t, max(0, x - t) : x + t]
        cols.extend(ch[sl][mask[sl] > 0].tolist())
    if not cols:
        return
    channel, n = Counter(cols).most_common(1)[0]
    if n < 0.62 * len(cols):
        return
    ink = np.uint8((ch == channel) & (mask > 0))
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    pieces = []
    for x, y, w, h, count in stats:
        center = np.array([x + w * 0.5, y + h * 0.5])
        rad = np.linalg.norm(mat @ (center - ctr))
        if (
            0.43 < rad < 0.92
            and abs(center[0] - pt[0]) < 0.43 * r
            and abs(center[1] - pt[1]) < 0.13 * r
            and 0.069 * r < h < 0.28 * r
            and 0.018 * r < w < 0.35 * r
            and count > 0.0013 * r * r
        ):
            pieces.extend([(x, y), (x + w - 1, y + h - 1)])
    if len(pieces) < 6:
        return
    x, y, w, h = cv2.boundingRect(np.int32(pieces))
    fh, fw = mask.shape
    if not 2.0 < w / h < 4.8 or h < 10 or min(x, y, fw - x - w, fh - y - h) < 0.2 * h:
        return
    g = frame[:, :, channel].copy()
    rivals = [k for k in range(3) if k != channel]
    other = min(rivals, key=lambda k: float(np.mean(frame[:, :, k][ink > 0])))
    g[frame[:, :, other] > g] = int(np.min(g[y : y + h, x : x + w]))
    boxes = [
        (x - i, y - j, w + 2 * i, h + 2 * j)
        for i in (0, round(0.06 * h), round(0.12 * h))
        for j in (0, round(0.06 * h), -round(0.06 * h))
    ]
    votes = numerals(net, device, cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), boxes, ink, expired)
    # Distinguish an occluded decimal point from a change of scale: require a
    # separately read exact number as well as a consistent sequence of ticks.
    return [x + w / 2, y + h / 2], votes


def with_terminal(frame, mask, ctr, mat, marks, angles, vals, peaks, net, device, expired):
    step = float(np.median(np.diff(angles)))
    expected = angles[-1] + step
    nearby = [
        (abs((t - expected + 180) % 360 - 180), t)
        for t, s in peaks
        if s > 155 and abs((t - expected + 180) % 360 - 180) < step * 0.10
    ]
    if len(nearby) != 1:
        return
    end = expected + (nearby[0][1] - expected + 180) % 360 - 180

    # Need matching *measured* subdivisions in the preceding interval and
    # final interval. Do not extrapolate from the preceding labels alone.
    def complete(a, b, n):
        gap = (b - a) / n
        return all(
            any(
                abs((t - (a + i * gap) + 180) % 360 - 180) < 0.16 * gap and strength > 105
                for t, strength in peaks
            )
            for i in range(1, n)
        )

    if not any(
        complete(angles[-2], angles[-1], n) and complete(angles[-1], end, n) for n in (4, 5, 6, 8, 10)
    ):
        return
    opt = end_label(frame, mask, ctr, mat, end, marks, net, device, expired)
    if not opt:
        return
    pt, votes = opt
    value = vals[-1] + (vals[-1] - vals[-2])
    valid = [sum(n for t, n in vote.items() if float(t) == value) for vote in votes]
    if sum(valid) < 5 or sum(n > 0 for n in valid) < 3:
        return
    return marks + [(end, float(value), sum(valid), pt)], np.append(angles, end), np.append(vals, value)


def read(image, prior, folder, device, expired):
    from . import dial_landmarks as landmarks
    from .measurement_units import UNIT_QUANTITY, inspection_result

    if (
        prior.get("kind") != "pointer"
        or prior.get("unit")
        or prior.get("observed_unit")
        or prior.get("target_face")
        or prior.get("reason") == "multiple_dials"
        or prior.get("confidence_calibrated")
        or prior.get("multiplier") not in (None, 1)
        or prior.get("channels")
        or prior.get("alarm")
        or prior.get("station_id")
        or prior.get("acceptance_passed")
        or len((prior.get("localization") or {}).get("face_boxes") or []) > 1
    ):
        return
    if min(image.shape[:2]) < 200 or expired():
        return
    sample = cv2.resize(image, (168, 168), interpolation=cv2.INTER_AREA)
    if (
        np.median(cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)) > 110
        or np.mean(np.ptp(sample, axis=2) > 60) < 0.025
    ):
        return
    factor_file = folder / "illuminated_print2.torchscript"
    num_file = folder / "number.torchscript"
    if not factor_file.is_file() or not num_file.is_file():
        return
    scale = min(1.0, 1600 / max(image.shape[:2]))
    frame = (
        image if scale == 1 else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    )
    m = light_mask(frame)
    boxes = candidates(frame, m)
    if len(boxes) < 5:
        return
    fitted = elliptical_ticks(m, expired)
    if not fitted or fitted[2] < 25 or expired():
        return
    ctr, mat, score = fitted
    theta = shaft(m, ctr, mat)
    if theta is None:
        return
    peaks = ring_angles(m, ctr, mat)
    if len(peaks) < 12:
        return
    possible = []
    for b in boxes:
        x, y, w, h = b
        if w / h > 1.65 and np.linalg.norm(mat @ (np.array([x + 0.5 * w, y + 0.5 * h]) - ctr)) < 0.60:
            possible.append(b)
    if not possible or expired():
        return
    units = []
    for box, ops in opinions(landmarks.load(factor_file, device), device, frame, possible, m, expired):
        label, avg, peak, n = ops[0]
        if " " in label and n >= 8 and peak > 0.969 and avg > 0.68:
            units.append((label, n, avg, box))
    if expired() or len(set(o[0] for o in units)) != 1:
        return
    label, n, avg, (x, y, w, h) = max(units, key=lambda o: o[2])
    factor, u = label.split()
    factor = float(factor)
    if UNIT_QUANTITY.get(u) != "pressure":
        return
    net = landmarks.load(num_file, device)
    seq = num_tracks(boxes, ctr, mat, peaks, numerals(net, device, frame, boxes, m, expired))
    if not seq or expired():
        return
    marks, ang, vals = seq
    theta = ang[0] + (theta - ang[0]) % 360
    if theta > ang[-1]:
        if theta - ang[-1] > 1.1 * np.median(np.diff(ang)):
            return
        seq = with_terminal(frame, m, ctr, mat, marks, ang, vals, peaks, net, device, expired)
        if not seq or expired():
            return
        marks, ang, vals = seq
    if not ang[0] <= theta <= ang[-1]:
        return
    k = int(np.clip(np.searchsorted(ang, theta), 1, len(ang) - 1))
    value = float(np.interp(theta, ang, vals))
    wh = np.array(frame.shape[1::-1])

    def rim(t):
        return ctr + np.linalg.solve(mat, [np.cos(np.radians(t)), np.sin(np.radians(t))])

    tip = rim(theta) / wh
    if np.any(tip < 0) or np.any(tip > 1):
        return
    anchors = [
        dict(
            label=str(v),
            value=v,
            tick=(rim(t) / wh).tolist(),
            numeral=(np.array(pt) / wh).tolist(),
            ocr_votes=count,
        )
        for t, v, count, pt in marks
    ]
    return inspection_result(
        dict(
            kind="pointer",
            status="candidate",
            read_path="illuminated_scale_multiplier",
            printed_value=value,
            value=value * factor,
            multiplier=factor,
            unit=u,
            quantity="pressure",
            instrument_type="pressure_gauge",
            classification=prior.get("classification"),
            reading_basis="with_unit",
            unit_evidence="backlit_multiplier_and_print",
            unit_bbox=(np.array([x, y, x + w, y + h]) / np.tile(wh, 2)).tolist(),
            unit_checks=dict(matched_crops=n, views=12 if w / h > 2.6 else 8, mean_score=avg),
            estimate_only=True,
            acceptance_passed=False,
            alarm=None,
            confidence=None,
            confidence_calibrated=False,
            experimental=True,
            bbox=prior.get("bbox") or [0.0, 0.0, 1.0, 1.0],
            pivot_xy_normalized=(ctr / wh).tolist(),
            tip_xy_normalized=tip.tolist(),
            anchor_values=vals.tolist(),
            observed_scale_interval=[float(vals[0]), float(vals[-1])],
            geometry_method="luminous_tick_ellipse",
            graduation_evidence=dict(
                near_values=vals[k - 1 : k + 1].tolist(),
                anchors=anchors,
                visible_peaks=len(peaks),
                sweep_deg=float(ang[-1] - ang[0]),
                pointer_deg=float(theta % 360),
                angle_labels=ang.tolist(),
                prior_estimate=prior.get("value"),
            ),
        )
    )


def red_scale(image, prior, folder, device, expired):
    """A red shaft on a dark pressure dial can reverse a weak two-number interpretation.

    Trust only a connected colour ray, a complete train of *observed* long marks,
    two independent numeral crops per label, and agreement with prior printed anchors.
    Short marks cannot vote for a new shaft direction.
    """
    from . import dial_landmarks as landmarks
    from .measurement_units import inspection_result

    old = prior.get("anchor_values") or []
    if (
        prior.get("quantity") != "pressure"
        or prior.get("instrument_type_source") != "printed_legend"
        or not prior.get("unit")
        or prior.get("multiplier") not in (None, 1)
        or prior.get("target_face")
        or not prior.get("estimate_only")
        or len(old) != 2
        or not prior.get("tip_xy_normalized")
        or not prior.get("pivot_xy_normalized")
        or min(image.shape[:2]) < 230
        or expired()
        or not (folder / "number.torchscript").is_file()
    ):
        return
    preview = cv2.resize(image, (120, 120), interpolation=cv2.INTER_AREA)
    if np.median(preview) > 74 or np.mean(preview.min(2) > 142) < 0.005:
        return
    scale = min(1.0, 1250 / max(image.shape[:2]))
    a = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image
    b, g, r = cv2.split(a)
    red = np.uint8((cv2.subtract(r, np.maximum(b, g)) > 66) & (r > 135))
    if not 0.001 < red.mean() < 0.07:
        return
    white = np.uint8(a.min(2) > 139)
    ell = elliptical_ticks(white, expired)
    if not ell or ell[2] < 20 or expired():
        return
    ctr, mat, score = ell
    theta = shaft(red, ctr, mat)
    if theta is None:
        return
    wh = np.array(a.shape[1::-1])
    hub = np.array(prior["pivot_xy_normalized"]) * wh
    if np.linalg.norm(mat @ (hub - ctr)) > 0.30:
        return
    old_vec = mat @ (np.array(prior["tip_xy_normalized"]) * wh - ctr)
    if np.linalg.norm(old_vec) < 0.45 or np.dot(
        old_vec, [np.cos(np.radians(theta)), np.sin(np.radians(theta))]
    ) > -0.55 * np.linalg.norm(old_vec):
        return

    def ray(t):
        return np.linalg.solve(mat, [np.cos(np.radians(t)), np.sin(np.radians(t))])

    # An actual white second shaft or a red limit marker must not override the first.
    points = ctr + np.linspace(0.26, 0.75, 32)[:, None] * ray(np.degrees(np.arctan2(*old_vec[::-1])))
    if (
        np.any(points < 1)
        or np.any(points >= wh - 1)
        or np.mean(white[tuple(np.rint(points).astype(int).T[::-1])]) > 0.22
    ):
        return
    peaks = ring_angles(white, ctr, mat, min_signal=65)
    main = np.array(sorted(t for t, v in peaks if v > 155))
    if not 5 <= len(main) <= 14 or len(peaks) < 2 * len(main):
        return
    gaps = np.diff(np.r_[main, main[0] + 360])
    cut = int(np.argmax(gaps))
    angles = np.roll(main, -cut - 1)
    angles = np.degrees(np.unwrap(np.radians(angles)))
    steps = np.diff(angles)
    if min(steps) < 12 or max(steps) > 1.20 * min(steps) or max(gaps) < 1.45 * max(steps):
        return
    theta = angles[0] + (theta - angles[0]) % 360
    if not angles[0] <= theta <= angles[-1]:
        return
    counts = []
    for left, right in zip(angles, angles[1:]):
        minor = sorted(
            (t - left) % 360 / (right - left)
            for t, v in peaks
            if 0.08 < (t - left) % 360 / (right - left) < 0.92
        )
        if (
            len(minor) < 2
            or len(minor) > 12
            or np.max(np.abs(np.array(minor) * (len(minor) + 1) - np.arange(1, len(minor) + 1))) > 0.33
        ):
            return
        counts.append(len(minor))
    if len(set(counts)) != 1 or expired():
        return
    yy, xx = np.nonzero(white)
    boxes = []
    centres = []
    radius = float(1 / np.sqrt(np.linalg.det(mat)))
    for t in angles:
        c = ctr + 0.70 * ray(t)
        centres.append(c)
        for u in (0.127, 0.177):
            take = (np.abs(xx - c[0]) < u * radius) & (np.abs(yy - c[1]) < 0.131 * radius)
            box = cv2.boundingRect(np.int32(np.column_stack([xx[take], yy[take]])))
            if min(box[2:]) < 5:
                return
            boxes.append(box)
    votes = numerals(
        landmarks.load(folder / "number.torchscript", device), device, a, boxes, white, expired
    )
    if len(votes) != len(boxes) or expired():
        return
    results = regular_prints(votes, old)
    if results is None:
        return
    vals, support = results
    k = int(np.clip(np.searchsorted(angles, theta), 1, len(angles) - 1))
    val = float(np.interp(theta, angles, vals))
    tip = (ctr + ray(theta)) / wh
    if np.any(tip < 0) or np.any(tip > 1):
        return
    anchors = [
        dict(
            label=str(v),
            value=float(v),
            numeral=(c / wh).tolist(),
            tick=((ctr + ray(t)) / wh).tolist(),
            ocr_votes=int(n),
        )
        for v, c, t, n in zip(vals, centres, angles, support)
    ]
    if any(not all(0 <= v <= 1 for v in item["tick"] + item["numeral"]) for item in anchors):
        return
    detail = dict(
        near_values=vals[k - 1 : k + 1].tolist(),
        anchors=anchors,
        visible_peaks=len(peaks),
        sweep_deg=float(np.ptp(angles)),
        pointer_deg=float(theta % 360),
        angle_labels=angles.tolist(),
        prior_estimate=prior["value"],
        subdivisions=counts[0] + 1,
    )
    out = {
        k: prior[k]
        for k in (
            "classification",
            "bbox",
            "unit",
            "unit_bbox",
            "instrument_type",
            "instrument_type_source",
            "unit_evidence",
            "quantity",
        )
        if k in prior
    }
    out.update(
        kind="pointer",
        status="candidate",
        read_path="coloured_shaft_white_graduations",
        value=val,
        printed_value=val,
        reading_basis="with_unit",
        estimate_only=True,
        experimental=True,
        confidence=None,
        acceptance_passed=False,
        alarm=None,
        confidence_calibrated=False,
        multiplier=1.0,
        anchor_values=vals.tolist(),
        pivot_xy_normalized=(ctr / wh).tolist(),
        tip_xy_normalized=tip.tolist(),
        observed_scale_interval=[float(vals[0]), float(vals[-1])],
        graduation_evidence=detail,
        geometry_method="white_graduation_ellipse",
    )
    return inspection_result(out)


def regular_prints(votes, prior_marks):
    """Every predicted value has to be present in both OCR views, including the occluded end."""
    if len(votes) < 10 or len(votes) % 2:
        return
    tracks = []
    for left, right in zip(votes[::2], votes[1::2]):
        pair = []
        for word, n in left.items():
            if right.get(word, 0) >= 2 and n >= 2 and n + right[word] >= 6:
                pair.append((float(word), n + right[word]))
        if not pair:
            return
        tracks.append(pair)
    options = []
    for v0, n0 in tracks[0]:
        for v1, n1 in tracks[1]:
            if v1 <= v0:
                continue
            vals = v0 + (v1 - v0) * np.arange(len(tracks))
            if not all(np.min(abs(vals - e)) < 1e-5 for e in prior_marks):
                continue
            hits = [
                max([n for word, n in pair if abs(word - v) < 1e-5] or [0]) for v, pair in zip(vals, tracks)
            ]
            if min(hits) >= 6 and sum(n >= 18 for n in hits) >= len(hits) - 1:
                options.append((vals, hits))
    if len(options) == 1:
        return options[0]
