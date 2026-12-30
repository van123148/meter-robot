"""Read two independently labelled, aligned rows in one backlit pane."""

from functools import lru_cache
import io, re
import numpy as np
import cv2

DIG = "0123456789.-"
UN = [
    "?",
    "A",
    "V",
    "B",
    "mA",
    "mV",
    "µA",
    "kV",
    "W",
    "kW",
    "°C",
    "Hz",
    "Ω",
    "kΩ",
    "%",
    "°F",
    "bar",
    "VDC",
]
HT, WD = 56, 192


def boxes(image):
    h, w = image.shape[:2]
    ratio = min(1.0, 1440.0 / max(h, w))
    thumb = (
        cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        if ratio < 1.0
        else image
    )
    hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
    seen = []
    for thr in (61, 39):
        mask = cv2.inRange(hsv, (75, thr, 71), (135, 255, 255))
        close = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), "u1"))
        regions = sorted(
            cv2.findContours(close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
            key=cv2.contourArea,
            reverse=True,
        )
        for c in regions[:14]:
            a = cv2.contourArea(c)
            if a < 1420:
                break
            if a > 0.82 * mask.size:
                continue
            hull = cv2.convexHull(c)
            if a < 0.825 * cv2.contourArea(hull):
                continue
            poly = cv2.approxPolyDP(hull, 0.023 * cv2.arcLength(hull, True), True).reshape(-1, 2)
            if len(poly) != 4:
                continue
            d = np.roll(poly, -1, axis=0) - poly
            span = np.linalg.norm(d, axis=1)
            if span.min() < 30 or np.max(span / np.roll(span, 2)) > 1.39:
                continue
            e = d / span[:, None]
            if np.max(np.abs((e * np.roll(e, 1, axis=0)).sum(axis=1))) > 0.46:
                continue
            i = next(
                (
                    i
                    for i in range(4)
                    if e[i, 0] > 0.62
                    and e[(i + 1) % 4, 1] > 0.59
                    and 1.09
                    <= span[[i, (i + 2) % 4]].sum() / span[[(i + 1) % 4, (i + 3) % 4]].sum()
                    <= 2.53
                ),
                None,
            )
            if i is None:
                continue
            q = np.float32(np.roll(poly, -i, axis=0))
            if any(np.mean(np.linalg.norm(o - q, axis=1)) < 0.059 * span.mean() for o in seen):
                continue
            seen.append(q)
            yield q / ratio
            if len(seen) >= 5:
                return


def rectify(image, q):
    d = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    width = 440
    height = round(width * d[1::2].sum() / d[::2].sum())
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    m = cv2.getPerspectiveTransform(q, target)
    return cv2.warpPerspective(image, m, (width, height), flags=cv2.INTER_CUBIC), np.linalg.inv(m)


def remove_edge(gray, positive):
    f = gray.astype("f")
    if not positive:
        f = -f
    lo, mid, hi = np.percentile(f, [8, 47, 96])
    if hi - mid < 28:
        return None
    ink = np.clip((f - mid) / (hi - mid), 0.0, 1.0)
    return np.uint8(ink * 255.0)


def runs(b):
    edges = np.diff(np.r_[0, b, 0].astype("i"))
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))


def line_bounds(ink):
    h, w = ink.shape
    z = ink.copy()
    z[:, : round(0.075 * w)] = 0
    z[:, round(0.985 * w) :] = 0
    z[round(0.953 * h) :] = 0
    b = z >= 118
    v = b[:, round(0.39 * w) :].mean(1) > 0.078
    v = cv2.morphologyEx(v.astype("u1"), cv2.MORPH_CLOSE, np.ones((round(h * 0.058), 1), "u1")).reshape(
        -1
    )
    spans = []
    for y, e in runs(v):
        ht = e - y
        if not 0.146 * h < ht < 0.45 * h:
            continue
        # A thin vertical rule can delimit a sidebar of settings.
        start = round(0.064 * w)
        cols = np.flatnonzero((z[round(0.06 * h) : round(0.734 * h)] > 59).mean(0) > 0.834)
        if cols.size and max(cols) > 0.42 * w:
            continue
        if cols.size:
            start = max(start, int(max(cols)) + max(1, int(0.026 * ht)))
        line = b[y:e].copy()
        line[:, :start] = 0
        col = line.sum(0) > ht * 0.089
        rr = [(x, r) for x, r in runs(col) if r - x > ht * 0.031]
        if len(rr) < 2:
            continue
        left, right = rr[-1]
        for x, r in reversed(rr[:-1]):
            if left - r > ht * 0.524:
                break
            left = x
        if right - left < ht * 1.33 or right - left > ht * 6.33 or right < 0.728 * w:
            continue
        density = line[:, left:right].mean()
        if not 0.105 < density < 0.629:
            continue
        spans.append(tuple(map(int, (left, y, right, e))))
    return spans


def lines(ink):
    rows = line_bounds(ink)
    for r, s in zip(rows, rows[1:]):
        ht = r[3] - r[1]
        if not 0.7 < (s[3] - s[1]) / ht < 1.36:
            continue
        if abs(s[2] - r[2]) > 0.282 * ht or s[1] - r[3] > 0.82 * ht:
            continue
        yield r, s


@lru_cache(1)
def model(path):
    import torch

    return torch.jit.load(io.BytesIO(path.read_bytes()), map_location="cpu").eval()


def crops(ink, rect):
    x, y, r, e = rect
    margin = max(1, round(0.034 * (e - y)))
    a = cv2.copyMakeBorder(ink, margin, margin, margin, margin, 0, value=0)[
        y : e + 2 * margin, x : r + 2 * margin
    ]
    for i in range(7):
        b = a
        if i == 1:
            b = np.uint8(np.clip((a.astype("f") - 32) * 1.46, 0, 255))
        if i == 2:
            b = cv2.dilate(a, np.ones((3, 3), "u1"))
        if i == 3:
            b = cv2.erode(a, np.ones((3, 3), "u1"))
        if i == 4:
            b = np.uint8(np.clip((a.astype("f") - 69) * 1.76, 0, 255))
        ph, pw = (3, 5) if i < 4 else (5, 8) if i < 6 else (3, 13)
        sx = min((WD - pw * 2) / b.shape[1], (HT - ph * 2) / b.shape[0] * (1.04 if i % 2 == 0 else 2.0))
        tw = round(sx * b.shape[1])
        th = HT - ph * 2
        u = (WD - tw) // 2
        tile = np.zeros((HT, WD), "u1")
        tile[ph : ph + th, u : u + tw] = cv2.resize(b, (tw, th), interpolation=cv2.INTER_AREA)
        yield tile, (u, tw, margin)


def scan(net, items):
    import torch

    with torch.inference_mode():
        x = torch.from_numpy(np.stack([a for a, _ in items]))[:, None].float() / 255.0
        logits, u, edge = net(x)
        p, a = logits.softmax(2).max(2)
        q, b = u.softmax(1).max(1)
        ans = []
        for i, (_, (start, width, pad)) in enumerate(items):
            t = a[i].numpy()
            use = (t != np.r_[0, t[:-1]]) & (t != 0)
            chars = t[use]
            if not len(chars) or chars[-1] < 13 or max(chars[:-1], default=0) > 12:
                ans.append(None)
                continue
            tag = chars[-1] - 13
            if tag != int(b[i]):
                ans.append(None)
                continue
            text = "".join(DIG[n - 1] for n in chars[:-1])
            if not re.fullmatch(r"-?\d{1,6}(?:\.\d{1,5})?", text):
                ans.append(None)
                continue
            conf = float(np.min(p[i].numpy()[use]))
            ans.append(
                (
                    text,
                    UN[tag],
                    round(conf, 5),
                    round(float(q[i]), 5),
                    round((float(edge[i]) * WD - start) / width, 4),
                )
            )
        return ans


WEIGHT = "row_suffix.torchscript"


def map_quad(rect, inverse, dims):
    l, t, r, b = rect
    pts = np.float32([[[l, t], [r, t], [r, b], [l, b]]])
    poly = cv2.perspectiveTransform(pts, inverse)[0] / dims
    poly = np.clip(poly, 0, 1)
    return np.r_[poly.min(0), poly.max(0)].tolist(), poly.tolist()


def decode_row(ink, row, net):
    chips = list(crops(ink, row))
    # Only count geometrically or photometrically distinct tests.
    votes = scan(net, chips)
    seen = set()
    strong = []
    for v, (a, _) in zip(votes, chips):
        key = a.tobytes()
        if v is None or key in seen:
            continue
        seen.add(key)
        if v[2] > 0.54 and v[3] > 0.966:
            strong.append(v)
    if len(strong) < 5 or len({v[:2] for v in strong}) != 1:
        return
    s, unit = strong[0][:2]
    if unit == "?" or len(s.replace(".", "").lstrip("-")) < 2:
        return
    if any(v and v[:2] != (s, unit) and v[2] > 0.48 for v in votes):
        return
    if max(v[2] for v in strong) < 0.93 or np.median([v[2] for v in strong]) < 0.70:
        return
    edges = [v[4] for v in strong]
    if np.ptp(edges) > 0.057:
        return
    x, y, r, e = row
    t = round(float(np.median(edges)) * (r - x) + x)
    h = e - y
    if not h * 0.247 < r - t < h * 1.72 or t - x < 0.76 * h:
        return
    # The model's divider must agree with an actual inter-glyph gap.
    cols = (ink[y:e, x:r] > 119).mean(0)
    where = np.flatnonzero((cols < 0.098) & (abs(x + np.arange(r - x) - t) < h * 0.092))
    if where.size == 0:
        return
    split = x + int(where[np.argmin(abs(where + x - t))])
    v, u = np.where(ink[y:e, split:r] > 114)
    if len(v) < 0.020 * h * h or np.ptp(v) < 0.292 * h or np.ptp(u) < 0.173 * h:
        return
    l, t, r, b = split + int(u.min()), y + int(v.min()), split + int(u.max()) + 1, y + int(v.max()) + 1
    return dict(
        text=s,
        glyph=unit,
        hits=len(strong),
        peak=max(v[2] for v in strong),
        number=(x, y, split, e),
        suffix=(l, t, r, b),
    )


def make_rows(bundle, mat, dims, window):
    from .measurement_units import UNIT_QUANTITY

    if len(bundle) != 2 or not all(bundle):
        return
    symbols = [r["glyph"] for r in bundle]
    if symbols.count("B") and symbols not in (["A", "B"], ["B", "A"]):
        return
    if any(s not in UNIT_QUANTITY and s not in ("B", "VDC") for s in symbols):
        return
    # B is visually indistinguishable from Cyrillic В. Even beside
    # an ammeter this is an interpretation, not a verified SI label.
    suffixes = [{"B": "V", "VDC": "V"}.get(u, u) for u in symbols]
    kinds = [UNIT_QUANTITY[t] for t in suffixes]
    if set(kinds) not in (
        {"current", "voltage"},
        {"frequency", "voltage"},
        {"power", "voltage"},
        {"power", "current"},
        {"current", "temperature"},
        {"temperature", "voltage"},
    ):
        return
    if not all("." in z["text"] for z in bundle) and max(v["peak"] for v in bundle) < 0.999:
        return
    x1, y1, x2, y2 = bundle[0]["suffix"]
    l, t, r, e = bundle[1]["suffix"]
    if abs((r + l - x1 - x2) * 0.5) > 0.36 * (bundle[1]["number"][3] - bundle[1]["number"][1]) or t <= y2:
        return
    answers = []
    for j, (row, unit, qty) in enumerate(zip(bundle, suffixes, kinds)):
        b, poly = map_quad(row["number"], mat, dims)
        ub, _ = map_quad(row["suffix"], mat, dims)
        text = row["text"]
        checks = dict(
            views=row["hits"],
            sequence_peak=row["peak"],
            position="same_row_right",
            glyph=row["glyph"],
            row=j,
            other_glyph=symbols[1 - j],
        )
        a = dict(
            kind="digital",
            status="candidate",
            text=text,
            normalized_text=text,
            digit_string=re.sub("[^0-9]", "", text),
            value=float(text),
            unit=unit,
            quantity=qty,
            unit_bbox=ub,
            bbox=b,
            display_corners=poly,
            screen_corners=window,
            unit_checks=checks,
            instrument_type="digital_meter",
            unit_evidence="same_line_suffix",
            read_path="rectified_paired_rows",
            review_required=True,
            optical_only=True,
            estimate_only=True,
            confidence_calibrated=False,
            confidence=None,
            experimental=True,
            acceptance_passed=False,
            measurements=[],
            alarm=None,
        )
        if row["glyph"] == "B":
            a.update(
                unit_inferred=True,
                observed_unit_glyph="B/В",
                unit_evidence="possible_cyrillic_volt_beside_ampere",
                unit_alternatives=["V", None],
            )
        answers.append(a)
    return answers


def detached(q):
    """Is the proposed suffix over the top or below the baseline of this row?"""
    from .instrument_scene import valid_box

    if not valid_box(q.get("unit_bbox")):
        return False
    quad = np.asarray(q.get("display_corners"), dtype="f")
    if quad.shape != (4, 2) or not np.isfinite(quad).all():
        return False
    pt = np.asarray(q["unit_bbox"]).reshape(2, 2).mean(0)
    u = (quad[1] + quad[2] - quad[0] - quad[3]) / 2.0
    v = (quad[2] + quad[3] - quad[0] - quad[1]) / 2.0
    m = np.stack([u, v], axis=1)
    if abs(np.linalg.det(m)) < 1.0e-7:
        return False
    x, y = np.linalg.solve(m, pt - quad.mean(0))
    return bool(0.32 < x < 1.65 and 0.525 < abs(y) < 1.52)


def review(image, p, folder, expired):
    from . import panel_roles
    from .instrument_scene import valid_box

    if (
        p.get("kind") != "digital"
        or p.get("instruments")
        or p.get("channels")
        or p.get("measurements")
        and p.get("status") != "candidate"
        or p.get("alarm") is not None
        or p.get("station_id")
        or not panel_roles.valid_input(p)
        or p.get("selected_channel") is not None
        or p.get("selected_instrument") is not None
    ):
        return p
    miss = (
        p.get("status") == "unreadable"
        and p.get("value") is None
        and p.get("reason")
        in ("display_not_found", "no_visible_digits", "no_display", "no_readable_digits")
    )
    skew = (
        p.get("status") == "candidate"
        and p.get("read_path") == "control_window"
        and detached(p)
        and valid_box(p.get("bbox"))
    )
    if not (miss or skew) or expired() or not (folder / WEIGHT).is_file():
        return p
    dims = np.asarray(image.shape[1::-1])
    solutions = []
    for box in boxes(image):
        if expired():
            return p
        if skew:
            pt = dims * np.asarray(p["bbox"]).reshape(2, 2).mean(0)
            if cv2.pointPolygonTest(box, tuple(pt), False) < 0:
                continue
        panel, mat = rectify(image, box)
        gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
        for on in (False, True):
            if expired():
                return p
            ink = remove_edge(gray, on)
            if ink is None:
                continue
            for spans in lines(ink):
                net = model(folder / WEIGHT)
                if expired():
                    return p
                one = decode_row(ink, spans[0], net)
                if not one or expired():
                    continue
                two = decode_row(ink, spans[1], net)
                rows = make_rows([one, two], mat, dims, (box / dims).tolist())
                if not rows:
                    continue
                if skew:
                    match = [
                        v
                        for v in rows
                        if v["text"] == p.get("text")
                        and np.max(
                            np.abs(
                                (np.mean(np.array(v["bbox"]).reshape(2, 2), 0) - pt / dims)
                                / np.maximum(np.asarray(p["bbox"][2:]) - p["bbox"][:2], 0.00001)
                            )
                        )
                        < 0.39
                    ]
                    if len(match) != 1 or match[0]["unit"] == p.get("unit"):
                        continue
                    other = rows[1 - rows.index(match[0])]
                    if other["unit"] != p.get("unit"):
                        continue
                solutions.append(rows)
    if expired() or len(solutions) != 1:
        return p
    result = panel_roles.result_pack(p, solutions[0], [])
    return dict(
        result,
        scene_route="paired_screen",
        measurements=[],
        review_required=True,
        optical_only=True,
        alarm=None,
        acceptance_passed=False,
    )
