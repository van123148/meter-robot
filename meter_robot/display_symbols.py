"""Locate primary LCD digits with their signs, decimal points and SI symbols.
Output remains an uncalibrated observation, not an alarm decision.
"""

import math
from collections import Counter

import cv2
import numpy as np

from .measurement_units import UNIT_QUANTITY

WORDS = tuple("0123456789.-") + tuple("V mV µV kV A mA µA kA Ω kΩ MΩ Hz kHz MHz °C °F nF µF mF %".split())
W, H = 320, 160


def parse(net, images, device, expired=lambda: False):
    import torch
    import torch.nn.functional as fn

    with torch.inference_mode():
        for start in range(0, len(images), 10):
            if expired():
                return
            x = torch.from_numpy(np.stack(images[start : start + 10]))
            out = net(x[:, None].to(device).float() / 255.0)
            heat = out[:, :4].sigmoid()
            valid = (heat == fn.max_pool2d(heat, 3, 1, 1)) & (heat > 0.16)
            valid = valid & (heat.amax(1, True) == heat)
            b, c, r, l = torch.where(valid)
            params = out[b, 4:, r, l]
            probs = fn.softmax(params[:, 6:], 1)
            vc, idx = probs.max(1)
            ids = idx.clamp(min=9, max=12) - 9
            score = heat[b, c, r, l]
            ok = (ids == c) & (vc * score > 0.115)
            records = (
                torch.cat([torch.stack([b, idx, l, r, score, vc], 1), params[:, :6]], 1)[ok].cpu().numpy()
            )
            for i in range(len(x)):
                rows = []
                for _, id_, x0, y0, s, v, dx, dy, u, z, angle, tilt in records[records[:, 0] == i].tolist():
                    number = int(id_)
                    rows.append(
                        dict(
                            label=WORDS[number],
                            score=s,
                            prob=v,
                            x=(x0 + 0.5 + dx) * 4,
                            y=(y0 + 0.5 + dy) * 4,
                            w=math.exp(max(-3.0, min(2.0, u))) * 20.0,
                            h=math.exp(max(-3.0, min(2.0, z))) * 20.0,
                            angle=math.atan(angle),
                            shear=tilt,
                        )
                    )
                yield rows


def norm(a):
    return np.linalg.norm(a)


def xy(o):
    return np.array([o["x"], o["y"]])


def ext(o, inv, wh):
    a = o["angle"]
    n = np.array([math.cos(a), math.sin(a)]) * 0.5 * o["w"]
    v = np.array([o["shear"], 1.0])
    v = v * (0.5 * o["h"] / norm(v))
    corners = np.array([xy(o) + s * n + t * v for s in (-1, 1) for t in (-1, 1)])
    pix = corners @ inv[:, :2].T + inv[:, 2]
    return np.clip(np.r_[pix.min(0) / wh, pix.max(0) / wh], 0, 1)


def union(boxes):
    b = np.asarray(boxes)
    return np.r_[b[:, :2].min(0), b[:, 2:].max(0)].tolist()


def combine(rows, inv, shape):
    digits = [
        r for r in rows if r["label"].isdigit() and r["h"] > 19 and r["prob"] > 0.49 and r["score"] > 0.225
    ]
    if len(digits) < 2 or len(digits) > 12:
        return
    h = float(np.median([o["h"] for o in digits]))
    angle = float(np.median([o["angle"] for o in digits]))
    u = np.array([math.cos(angle), math.sin(angle)])
    v = np.array([-u[1], u[0]])
    y = float(np.median([xy(o) @ v for o in digits]))
    digits = [o for o in digits if abs(xy(o) @ v - y) < 0.21 * h and 0.57 * h < o["h"] < 1.56 * h]
    if len(digits) < 2:
        return
    keep = []
    for o in sorted(digits, key=lambda r: -r["prob"] * r["score"]):
        if not any(abs((xy(o) - xy(r)) @ u) < 0.248 * h for r in keep):
            keep.append(o)
    if not 2 <= len(keep) <= 7:
        return
    digits = sorted(keep, key=lambda r: xy(r) @ u)
    centers = np.array([xy(d) for d in digits])
    u = centers[-1] - centers[0]
    u = u / norm(u)
    v = np.array([-u[1], u[0]])
    pitch = np.diff(centers @ u) / h
    if max(pitch) > 1.025 or min(pitch) < 0.275 or max(pitch) / min(pitch) > 1.86:
        return
    if len(keep) >= 3 and np.ptp(centers @ v) > 0.16 * h:
        return
    dot = []
    sign = []
    words = []
    whit = np.asarray(shape[1::-1])

    def detail(o):
        center = inv[:, :2] @ xy(o) + inv[:, 2]
        zoom = math.sqrt(abs(np.linalg.det(inv[:, :2])))
        return dict(xy=center.tolist(), size=[o["w"] * zoom, o["h"] * zoom])

    for o in rows:
        sym = o["label"]
        if sym.isdigit():
            continue
        a = (xy(o) - centers[0]) / h
        x = a @ u
        dy = a @ v
        last = (xy(o) - centers[-1]) @ u / h
        if sym == ".":
            if not -0.6 < x or last > -0.015 or not 0.214 < dy < 0.724:
                continue
            c = centers + np.stack([(np.float32([d["shear"], 1])) * (h * dy) for d in digits])
            before = int(np.sum(c @ u < xy(o) @ u))
            if before == len(digits):
                continue
            if before == 0 and x > -0.10:
                continue
            dot.append((o, before))
        elif sym == "-":
            if -0.99 < x < -0.19 and abs(dy) < 0.269:
                sign.append(o)
        elif abs(dy) < 1.125 and -0.23 < x and last < 1.47 and (last > -0.105 or abs(dy) > 0.43):
            q = dict(
                label=sym,
                box=ext(o, inv, whit).tolist(),
                conf=o["score"] * o["prob"],
                height=o["h"] / h,
                left=float(x),
                edge=float(last),
                dy=float(dy),
                detector=o["score"],
                probability=o["prob"],
            )
            q.update(detail(o))
            words.append(q)
    digits_only = "".join(o["label"] for o in digits)
    text = digits_only
    if dot:
        mark, index = max(dot, key=lambda z: z[0]["score"])
        text = text[:index] + "." + text[index:]
    if sign:
        text = "-" + text
    score = float(np.mean([o["score"] * o["prob"] for o in digits]))
    weakest = min(o["score"] * o["prob"] for o in digits)
    row = union([ext(o, inv, whit) for o in digits])
    baseline = inv[:, :2] @ u
    origin = inv[:, :2] @ centers.mean(0) + inv[:, 2]
    height = h * math.sqrt(abs(np.linalg.det(inv[:, :2])))
    out = dict(
        text=text,
        body=digits_only,
        minimum=weakest,
        mean=score,
        height=float(height),
        bbox=row,
        center=origin.tolist(),
        angle=float(math.degrees(math.atan2(baseline[1], baseline[0]))),
        point=max([o["score"] for o, i in dot] or [0.0]),
        minus=max([o["score"] for o in sign] or [0.0]),
        marks=len(dot),
        words=words,
        sign=detail(max(sign, key=lambda q: q["score"])) if sign else None,
    )
    return out


def scenes(image, prior, locator=None, expired=lambda: False):
    h, w = image.shape[:2]
    scale = np.array([w, h, w, h])
    boxes = []

    def add(b, score, pane=False):
        if b is None or len(b) != 4 or not np.all(np.isfinite(b)):
            return
        b = np.clip(b, 0.0, 1.0) * scale
        left, top, right, bot = b
        if min(right - left, bot - top) < 10 or right - left < (bot - top) * 0.52:
            return
        if any(np.max(abs(b - bx)) < 0.11 * (bot - top) for bx, _, _ in boxes):
            return
        boxes.append((b, score, pane))

    if prior.get("kind") == "digital" and not (
        locator and prior.get("reason") == "display_not_found" and prior.get("value") is None
    ):
        add(prior.get("primary_row_bbox"), 1.0)
        add(prior.get("bbox"), 0.91)
        add(prior.get("screen_bbox"), 0.9, True)
    if (
        locator is not None
        and not expired()
        and (not boxes or not prior.get("value") and not prior.get("primary_row_bbox"))
    ):
        for cls, prob, b in locator.detections(image):
            if prob < 0.165:
                continue
            add(b, prob, not cls)
    return boxes[:5]


def crop(image, origin, angle, mag, boost=False):
    mat = cv2.getRotationMatrix2D(tuple(origin), angle, mag)
    mat[:, 2] += [W * 0.5 - origin[0], H * 0.5 - origin[1]]
    a = cv2.warpAffine(image, mat, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    if boost:
        g = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(7, 4)).apply(g)
    return g, cv2.invertAffineTransform(mat)


def starters(image, boxes):
    cfg = []
    for b, score, pane in boxes:
        x, y, u, v = b
        origin = (b[:2] + b[2:]) * 0.5
        w = u - x
        h = v - y
        height = max(0.27 * w, min(h * (0.61 if pane else 0.91), w * 0.69))
        for theta, z, contrast in [
            (0.0, 56.0, False),
            (0.0, 71.0, True),
            (0.0, 45.0, False),
            (-27.0, 59.0, False),
            (27.0, 59.0, True),
        ]:
            mag = min(z / height, 263.0 / max(w, h) * (1.15 if pane else 1.0))
            cfg.append((origin, theta, mag, contrast))
        if h > w * 0.57:
            for theta in (-37.0, 37.0, -19.0, 19.0):
                cfg.append((origin, theta, min(148.0 / max(w, h), 228.0 / w), False))
    return cfg


def read_views(net, image, device, boxes, expired=lambda: False):
    settings = starters(image, boxes)
    results = []
    tried = []

    def scan(group):
        pairs = []
        for xy0, angle, mag, boost in group:
            if expired():
                return
            if not np.all(np.isfinite([*xy0, angle, mag])) or not 0.013 < mag < 12.0:
                continue
            if any(
                abs(m / mag - 1.0) < 0.06 and abs(a - angle) < 3 and norm(c - xy0) * mag < 9 and k == boost
                for c, a, m, k in tried
            ):
                continue
            tried.append((xy0, angle, mag, boost))
            pairs.append(crop(image, xy0, angle, mag, boost))
        if not pairs:
            return
        for z, (_, inv) in zip(parse(net, [p[0] for p in pairs], device, expired), pairs):
            record = combine(z, inv, image.shape)
            if record is not None:
                results.append(record)

    scan(settings)
    if not results or expired():
        return results
    leaders = sorted(results, key=lambda q: -(q["mean"] + 0.23 * q["minimum"] + 0.13 * len(q["body"])))
    clusters = []
    for item in leaders:
        center = np.array(item["center"])
        angle = item["angle"]
        ht = item["height"]
        if ht < 8 or item["mean"] < 0.35:
            continue
        if any(norm(center - b) < 0.6 * ht and abs(angle - t) < 13 for b, t in clusters):
            continue
        clusters.append((center, angle))
        if len(clusters) >= 2:
            break
        refine = []
        for scale, rot in [(45.0, 2.0), (57.0, -4.0), (64.0, 0.0), (71.0, 3.0), (82.0, -1.0)]:
            zoom = min(scale, 235.0 / (0.61 * len(item["body"]))) / ht
            refine.extend([(center, angle + rot, zoom, False), (center, angle + rot, zoom, True)])
        scan(refine)
    return results


SYMBOLS = WORDS[12:] + ("-", "AC", "DC", "~", "none")


def verify(net, image, views, device, expired=lambda: False):
    import torch

    if not views:
        return
    centers = []
    cards = []

    def flush():
        if not cards:
            return
        with torch.inference_mode():
            values = torch.from_numpy(np.stack(cards))[:, None].to(device).float().div_(255.0)
            out = net(values).softmax(1).cpu().numpy().reshape(len(centers), -1, len(SYMBOLS))
        for q, v in zip(centers, out):
            avg = v.mean(0)
            k = int(avg.argmax())
            q["symbol"] = SYMBOLS[k]
            q["likelihood"] = float(avg[k])
            q["matches"] = int((v.argmax(1) == k).sum())
            want = q.get("label", "-")
            q["support"] = float(avg[SYMBOLS.index(want)])
            if want == "-":
                q["ac"] = float(avg[-4:-1].sum())
        cards.clear()
        centers.clear()

    for z in views:
        if expired():
            return
        for q in ([z["sign"]] if z["sign"] else []) + [c for c in z["words"] if c["conf"] > 0.14][:6]:
            if expired():
                return
            width, height = q["size"]
            mx = max(width * 0.68, height, 1.7)
            if width < 1.5 or height < 1.0:
                continue
            pos = np.array(q["xy"])
            for sz, rot, enhance in ((19, 0, False), (24, -3.0, False), (28, 2.0, False), (23, 0, True)):
                mat = cv2.getRotationMatrix2D(tuple(pos), z["angle"] + rot, sz / mx)
                mat[:, 2] += [48 - pos[0], 40 - pos[1]]
                a = cv2.warpAffine(
                    image, mat, (96, 80), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                )
                g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
                if enhance:
                    g = cv2.createCLAHE(2.7, (3, 3)).apply(g)
                cards.append(g)
            centers.append(q)
            if len(cards) >= 48:
                flush()
    flush()


def strong_unit(items):
    groups = {}
    for i, z in enumerate(items):
        for q in z["words"]:
            if q.get("support") is None or q["height"] > 0.80:
                continue
            if abs(q["dy"]) > 1.13 or q["edge"] >= 1.46:
                continue
            if q["edge"] <= -0.47 and not (0.51 < abs(q["dy"]) < 0.90 and q["height"] > 0.10):
                continue
            if q["conf"] < 0.15:
                continue
            group = groups.setdefault(q["label"], {})
            if i not in group or q["conf"] * q["support"] > group[i]["conf"] * group[i]["support"]:
                group[i] = q
    res = []
    for name, obs in groups.items():
        peers = list(obs.values())
        best = max(peers, key=lambda q: q["conf"] * (0.3 + q["support"]))
        cluster = [
            q for q in peers if abs(q["dy"] - best["dy"]) < 0.26 and abs(q["edge"] - best["edge"]) < 0.29
        ]
        n = len(cluster)
        if n < 2:
            continue
        probs = [q["conf"] for q in cluster]
        v = [q["support"] for q in cluster]
        hits = sum(q["matches"] >= 3 and q["symbol"] == name and q["likelihood"] > 0.58 for q in cluster)
        rank = sum(np.sqrt(probs) * (0.13 + np.array(v)) ** 0.73)
        res.append(
            dict(
                recognized_unit=name,
                n=n,
                peak=max(probs),
                det=float(np.mean(probs)),
                prob=float(np.mean(v)),
                verify=max(v),
                matches=hits,
                rank=float(rank),
                box=best["box"],
                dy=best["dy"],
                edge=best["edge"],
            )
        )
    return sorted(res, key=lambda z: -z["rank"])


def verified_sign(v):
    it = v.get("sign")
    return bool(
        it
        and it.get("support", 0.0) > 0.61
        and it.get("matches", 0) >= 3
        and it["symbol"] == "-"
        and it["ac"] < 0.24
    )


def summarize(views):
    valid = [v for v in views if v["mean"] >= 0.44 and v["minimum"] >= 0.18]
    votes = Counter()
    for v in valid:
        text = v["text"]
        if text.startswith("-") and not verified_sign(v):
            text = text[1:]
        v["checked_text"] = text
        votes[text] += v["mean"] ** 1.32 * (0.35 + 0.65 * v["minimum"]) * len(v["body"]) ** 0.63
    if not votes:
        return
    text, top = votes.most_common(1)[0]
    chosen = [v for v in valid if v["checked_text"] == text]
    units = strong_unit([v for v in valid if v["body"] == chosen[0]["body"]])
    # Many LCDs stack the mode (AC/DC) and the unit. Corroborate distinct glyphs on the same column.
    for u in units:
        u["mode_neighbors"] = sum(
            any(
                c.get("symbol") in ("AC", "DC")
                and c.get("matches", 0) >= 3
                and c.get("likelihood", 0) > 0.56
                and abs(c["edge"] - u["edge"]) < 0.14
                and 0.20 < u["dy"] - c["dy"] < 0.52
                for c in v["words"]
            )
            for v in chosen
        )
    y = sorted(chosen, key=lambda q: q["angle"])
    avg = y[len(y) // 2]
    ret = dict(
        text=text,
        count=len(chosen),
        valid=len(valid),
        dominance=top / sum(votes.values()),
        bottom=float(np.median([q["minimum"] for q in chosen])),
        quality=float(np.mean([q["mean"] for q in chosen])),
        height=avg["height"],
        marks=sum(v["point"] > 0.38 and v["marks"] == 1 for v in chosen),
        minuses=sum(verified_sign(v) for v in chosen),
        angle=avg["angle"],
        box=avg["bbox"],
        units=units,
        alternatives=votes.most_common(3),
    )
    return ret


def sign_contrast(image, z):
    s = z["sign"]
    height = z["height"]
    pos = np.array(s["xy"])
    mat = cv2.getRotationMatrix2D(tuple(pos), z["angle"], 80 / height)
    mat[:, 2] += [35.0 - pos[0], 58.0 - pos[1]]
    g = cv2.warpAffine(image, mat, (229, 116), flags=2, borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    neg = gray[42:75, 28:42].astype("f").mean(1)
    diff = abs(neg - np.median(np.r_[neg[:5], neg[-5:]]))
    fg = np.percentile(diff, 95)
    active = gray[28:87, 65:169]
    return float(fg / (np.ptp(np.percentile(active, [10, 91])) + 1)), float(fg)


def signed_ink(image, views):
    ratios = []
    for z in views:
        if not verified_sign(z):
            continue
        strength, span = sign_contrast(image, z)
        if span > 12.0:
            ratios.append(strength)
    return float(np.median(ratios)) if len(ratios) >= 3 else 0.0


def unit_evidence(z, p):
    if (
        p.get("unit_source") == "rotary_selector_scale"
        and not p.get("unit_bbox")
        and not p.get("observed_unit")
        and z["text"] == p.get("text")
        and z["dominance"] > 0.82
        and z["quality"] > 0.7
    ):
        symbol = unit_evidence(z, {})
        if (
            symbol
            and symbol["recognized_unit"] in ("A", "V", "mA", "mV", "µA", "µV")
            and symbol["matches"] >= max(8, 0.6 * z["count"])
            and symbol["prob"] > 0.86
            and symbol["verify"] > 0.93
            and symbol["rank"] > 5
        ):
            return symbol
    if (
        p.get("unit_source") == "verified_lcd_voltage_annunciator"
        and p.get("unit") == "V"
        and not p.get("observed_unit")
        and p.get("unit_bbox")
        and p.get("primary_row_bbox")
        and z["text"] == p.get("text")
        and z["dominance"] > 0.9
        and z["quality"] > 0.7
        and p["unit_bbox"][3] < z["box"][1]
        and same_row(p["primary_row_bbox"], z["box"])
    ):
        symbol = unit_evidence(z, {})
        if (
            symbol
            and symbol["recognized_unit"] in ("A", "mA", "µA")
            and symbol["edge"] > 0
            and 0 < symbol["dy"] < 0.86
            and symbol["matches"] >= max(10, 0.6 * z["count"], 0.9 * symbol["n"])
            and symbol["prob"] > 0.92
            and symbol["verify"] > 0.95
            and symbol["box"][1] > p["unit_bbox"][3]
        ):
            return symbol
    allowed = p.get("unit") or p.get("observed_unit")
    family = UNIT_QUANTITY.get(allowed) or p.get("quantity")
    valid = []
    for item in z["units"]:
        name = item["recognized_unit"]
        count = item["n"]
        if family and UNIT_QUANTITY.get(name) != family:
            continue
        if item["matches"] < max(3, 0.35 * count) or item["prob"] < 0.53 or item["verify"] < 0.76:
            continue
        if count < 4 and (item["peak"] < 0.57 or item["matches"] < count):
            continue
        adjacent = (
            item.get("mode_neighbors", 0) >= 3
            and item["matches"] >= 4
            and item["prob"] > 0.65
            and item["verify"] > 0.82
            and item["peak"] > 0.39
            and abs(item["dy"]) < 0.55
            and item["edge"] > 0.0
        )
        if (
            item["peak"] < 0.47
            and not adjacent
            and not (count >= 8 and item["prob"] > 0.9 and item["peak"] > 0.30)
        ):
            continue
        if name in ("A", "V") and item["edge"] < -0.49 and (item["dy"] < 0.50 or item["matches"] < 6):
            continue
        if item["dy"] < -0.9 or item["dy"] > 1.0:
            continue
        if item["edge"] < -0.17 and abs(item["dy"]) < 0.42:
            continue
        # Compare primary-row symbols, avoiding ancillary labels in the bottom corners.
        weight = item["rank"] * (1.0 - 0.13 * min(1.0, abs(item["dy"])))
        if item["recognized_unit"] in ("MHz", "kHz") and (count < 5 or item["prob"] < 0.9):
            weight *= 0.55
        valid.append((weight, item))
    if not valid:
        return
    valid.sort(key=lambda r: -r[0])
    score, u = valid[0]
    for rank, item in valid[1:]:
        if rank > 0.59 * score:
            return
    if allowed and u["recognized_unit"] != allowed:
        # Dropping an existing prefix must never follow an incomplete crop.
        if (
            allowed not in ("V", "A", "MA", "MV")
            or u["recognized_unit"] not in ("µA", "mA", "mV", "µV", "kV", "kA")
            or u["matches"] < 6
            or u["matches"] < 0.41 * z["count"]
            or u["prob"] < 0.72
            or u["rank"] < 4.5
        ):
            return
    return u


def same_row(a, b):
    l, t, r, d = a
    x, y, z, h = b
    common = max(0.0, min(r, z) - max(l, x)) * max(0.0, min(d, h) - max(t, y))
    return common > 0.54 * max((r - l) * (d - t), (z - x) * (h - y), 1e-9)


def same_switch(p):
    if (
        p.get("reason") != "multiple_dials"
        or p.get("status") != "unreadable"
        or p.get("kind") != "pointer"
        or p.get("value") is not None
        or p.get("target_face")
        or p.get("observed_unit")
        or p.get("unit")
        or p.get("electrical_recheck") != "insufficient_numeric_labels"
        or p.get("distinct_numeric_labels_in_best_view", 9) > 1
    ):
        return False
    loc = p.get("localization") or {}
    faces = loc.get("face_boxes") or []
    channels = p.get("channels") or []
    if len(faces) != 1 or loc.get("pose_boxes") or len(channels) < 2:
        return False
    l, t, r, d = faces[0]
    for item in channels:
        if (
            item.get("value") is not None
            or item.get("reason") != "unverified_shaft_or_scale"
            or item.get("status") != "unreadable"
            or not item.get("bbox")
        ):
            return False
        x, y, z, h = item["bbox"]
        if max(0, min(z, r) - max(x, l)) * max(0, min(h, d) - max(y, t)) < 0.88 * (r - l) * (d - t):
            return False
    return True


def above_switch(answer, p):
    proof = answer.get("screen_review") or {}
    units = answer.get("unit_checks") or {}
    if (
        answer.get("kind") != "digital"
        or not answer.get("primary_row_bbox")
        or not answer.get("unit")
        or proof.get("consistent", 0) < 15
        or proof["consistent"] < 0.87 * proof["examined"]
        or proof["decimal_votes"] < 0.72 * proof["consistent"]
        or units.get("matched_crops", 0) < 3
        or units.get("prefix_quality", 0) < 0.89
    ):
        return False
    l, t, r, b = p["localization"]["face_boxes"][0]
    x, y, z, h = answer["primary_row_bbox"]
    return h < t and t - h < 1.4 * (b - t) and l < (x + z) * 0.5 < r


def verify_row(p, z, signed, unit):
    if not z:
        return False
    txt = z["text"]
    prior = p.get("text") or ""
    if z.get("split_sign_views") and txt == "-1" + prior and signed > 0.59 and unit:
        return True
    if z.get("verified_extension") and unit and txt.startswith(prior) and len(txt) == len(prior) + 1:
        return True
    if z.get("leading_evidence") and txt == "1" + prior:
        return True
    if z.get("closed_last_digit") and not prior.startswith("+") and prior[:-1] == txt[:-1]:
        return True
    if len(z["alternatives"]) > 1 and z["dominance"] < 0.58:
        return False
    if z["quality"] < 0.64 or z["bottom"] < 0.40 or z["count"] < 6:
        return False
    if txt.startswith("-") and not prior.startswith("-"):
        if signed < 0.43 or z["minuses"] < 0.69 * z["count"] or prior.startswith("+"):
            return False
    if p.get("kind") != "digital" or p.get("value") is None:
        if z.get("pane_and_row") and p.get("value") is None:
            return True
        if (
            p.get("kind") == "unknown"
            and p.get("value") is None
            and unit
            and unit["matches"] >= 3
            and unit["matches"] == unit["n"]
            and unit["prob"] > 0.92
            and z["count"] >= 16
            and z["dominance"] > 0.93
            and z["marks"] > 0.8 * z["count"]
            and z["quality"] > 0.79
        ):
            return True
        if not unit or unit["matches"] < 4 or z["count"] < 8:
            # Conflicting unit symbols do not erase a well isolated, readable decimal row.
            return bool(
                p.get("value") is None
                and not p.get("unit")
                and not p.get("observed_unit")
                and (p.get("screen_bbox") or (txt.startswith("-") and z["minuses"] >= 9))
                and "." in txt
                and len(txt.lstrip("+-").replace(".", "")) >= 3
                and z["count"] >= 12
                and z["quality"] > 0.725
                and z["dominance"] > 0.94
                and z["bottom"] > 0.52
                and z["marks"] >= 0.43 * z["count"]
                and any(g["matches"] >= 3 and g["prob"] > 0.62 for g in z["units"])
            )
        if p.get("kind") == "pointer" and p.get("value") is not None:
            if (
                unit["matches"] < 7
                or z["count"] < 12
                or z["dominance"] < 0.8
                or z["quality"] < 0.73
                or not p.get("estimate_only")
                or p.get("unit") not in (None, unit["recognized_unit"])
            ):
                return False
        if "." in txt and z["marks"] < 0.43 * z["count"]:
            return False
        if not "." in txt and z["dominance"] < 0.80:
            return False
        return True
    if (
        prior
        and txt.startswith(prior + ".")
        and set(txt[len(prior) + 1 :]) == {"0"}
        and float(txt) == p.get("value")
        and z["count"] >= 14
        and z["dominance"] > 0.84
        and z["quality"] > 0.75
        and z["marks"] >= 0.8 * z["count"]
        and p.get("screen_bbox")
        and p.get("primary_row_bbox")
        and same_row(p["primary_row_bbox"], z["box"])
    ):
        return True
    if not prior or prior == txt or float(txt) == p.get("value") or z["count"] < 8:
        return False
    if z["dominance"] < 0.72:
        # Keep a faint minus when both the complete printed unit and the independent sign crop agree.
        return bool(
            txt == "-" + prior
            and not prior.startswith(("+", "-"))
            and unit
            and p.get("unit") == unit["recognized_unit"]
            and unit["matches"] >= 10
            and unit["prob"] > 0.90
            and z["dominance"] > 2 / 3
            and z["minuses"] >= 12
            and signed > 0.53
            and z["quality"] > 0.74
        )
    if prior.startswith("-") and not txt.startswith("-"):
        return False
    if prior.startswith("+"):
        return False
    if "." in prior and "." not in txt:
        return False
    old = prior.lstrip("+-")
    new = txt.lstrip("+-")
    if not old.replace(".", "").isdigit():
        return False
    if old == new and txt.startswith("-"):
        return bool(unit and unit["matches"] >= 4)
    if "." not in old and "." in new and old == new.replace(".", ""):
        return bool(unit and z["marks"] >= 0.58 * z["count"])
    # A reading with an extra or missing boundary digit must preserve the entire visible suffix.
    if "." in old and "." in new and len(new) >= 4:
        if (
            new.startswith(old)
            and len(new) == len(old) + 1
            and len(old) >= 3
            and unit
            and unit["matches"] >= 4
            and unit["prob"] > 0.8
            and z["count"] >= 12
            and z["marks"] >= 0.7 * z["count"]
            and z["dominance"] > 0.81
            and z["quality"] > 0.74
            and p.get("primary_row_bbox")
            and same_row(p["primary_row_bbox"], z["box"])
        ):
            return True
        if new.endswith(old) and len(new) == len(old) + 1 and len(old) >= 3:
            return bool(unit and z["quality"] > 0.7)
        if old == "1" + new and z["dominance"] > 0.86 and z["quality"] > 0.73 and p.get("screen_bbox"):
            return True
    return False


def suffix_collision(p, row, text):
    """An unverified full-height suffix may actually be the lost last digit.

    Compare with the new ink bounds, including the recovered digit.  Small
    annunciators often overlap an axis-aligned row box when the LCD tilts.
    Keep them and all separately confirmed sources.
    """
    unit = p.get("unit_bbox")
    if (not p.get("unit") or not unit or not row or len(row) != 4 or len(unit) != 4 or
            p.get("unit_evidence") or p.get("unit_source") not in (None,"emissive_vfd_ocr")
            or p.get("observed_unit")
            or p.get("configured_range") or p.get("active_range") or p.get("unit_checks")):
        return False
    if (p.get("text") or "").lstrip("+-") == text.lstrip("+-"):
        return False
    x1, y1, x2, y2 = unit
    a, b, c, d = row
    if min(x2-x1, y2-y1, c-a, d-b) <= 0 or y2-y1 < .60*(d-b):
        return False
    common = max(0., min(x2,c)-max(x1,a)) * max(0., min(y2,d)-max(y1,b))
    return x1 > a + .48 * (c-a) and common > .19 * (x2-x1) * (y2-y1)


def refresh(p, z, signed, unit, *, complete_margin=False):
    from .measurement_units import inspection_result

    replacement = complete_margin or verify_row(p, z, signed, unit)
    if not replacement and (p.get("kind") != "digital" or p.get("value") is None):
        return p
    # An independently read unit can confirm an existing row even when an inactive
    # sign on a reflective panel cannot be distinguished reliably.
    if not replacement:
        if not unit or unit["recognized_unit"] == p.get("unit"):
            return p
        old = p.get("text", "") or ""
        if not old or z["text"].lstrip("+-") != old.lstrip("+-") or z["dominance"] < 0.53:
            return p
    if replacement:
        txt = z["text"]
        result = {
            k: p[k]
            for k in ("classification", "screen_bbox", "screen_confidence", "displays_found")
            if k in p
        }
        prev = p.get("unit") if p.get("kind") == "digital" else None
        if prev and suffix_collision(p, z["box"], txt):
            result["discarded_suffix"] = dict(unit=prev, bbox=p["unit_bbox"], reason="overlaps_recovered_digit")
            prev = None
        result.update(
            status="candidate",
            kind="digital",
            value=float(txt),
            text=txt,
            bbox=z["box"],
            primary_row_bbox=z["box"],
            rotation_deg=z["angle"],
            read_path="verified_display_symbols",
            instrument_type="digital_meter",
            instrument_type_source="digit_row_and_symbols",
            digit_string=txt.lstrip("+-").replace(".", ""),
            decimal_method="observed_display_symbols",
            unit=prev,
            quantity=UNIT_QUANTITY.get(prev),
            reading_basis="with_unit" if prev else "numeric_only",
        )
        if prev:
            for k in ("unit_evidence", "unit_bbox", "unit_source", "unit_checks", "rotary_knob_bbox"):
                if p.get(k) is not None:
                    result[k] = p[k]
        if p.get("kind") != "digital":
            result["rerouted_from"] = p.get("kind")
    else:
        result = dict(p)
    if unit:
        result.update(
            unit_source="visible_display_glyph",
            unit=unit["recognized_unit"],
            quantity=UNIT_QUANTITY[unit["recognized_unit"]],
            unit_bbox=unit["box"],
            unit_evidence="screen_row_and_symbol",
            reading_basis="with_unit",
            unit_checks=dict(
                views=unit["n"],
                matched_crops=unit["matches"],
                prefix_quality=round(unit["prob"], 4),
                previous=p.get("unit"),
            ),
        )
    result.update(
        estimate_only=True,
        experimental=True,
        acceptance_passed=False,
        confidence_calibrated=False,
        alarm=None,
        confidence=None,
        screen_review=dict(
            replaced=replacement,
            previous=p.get("text"),
            consistent=z["count"],
            examined=z["valid"],
            decimal_votes=z["marks"],
            sign_votes=z["minuses"],
            sign_contrast=round(signed, 3),
            angle=round(z["angle"], 3),
        ),
    )
    if z.get("leading_evidence"):
        result["screen_review"]["leading_evidence"] = z["leading_evidence"]
    if z.get("closed_last_digit"):
        result["screen_review"]["closed_terminal_digit"] = True
    for flag in ("zero_sign_ambiguous", "verified_extension", "split_sign_views", "chroma_confirmed"):
        if z.get(flag):
            result["screen_review"][flag] = z[flag]
    if unit and unit.get("prefix_rechecked"):
        result["unit_checks"]["border_prefix_removed"] = True
    if z.get("pane_consensus"):
        result["screen_review"]["pane_verified"] = True
    return inspection_result(result)


def restore_box(box, clockwise):
    l, t, r, b = box
    return [t, 1.0 - r, b, 1.0 - l] if clockwise else [1.0 - b, l, 1.0 - t, r]


def full_pane(net, control, image, boxes, z, device, expired):
    # A much smaller secondary row and unpowered segments can win some crops.
    # Re-read the glass at its own contrast range; require independent agreement
    # in the raw image on sign, point, row and a complete neighbouring symbol.
    if (
        z["dominance"] >= 0.58
        or z["count"] < 4
        or z["marks"] < 0.65 * z["count"]
        or z["quality"] < 0.72
        or z["bottom"] < 0.52
        or "." not in z["text"]
        or not z["text"][0].isdigit()
    ):
        return
    units = {
        u["recognized_unit"]
        for u in z["units"]
        if u["matches"] >= 3 and u["prob"] > 0.83 and u["verify"] > 0.91
    }
    if len(units) != 1:
        return
    scale = np.tile(image.shape[1::-1], 2)
    center = (np.array(z["box"][:2]) + z["box"][2:]) * 0.5 * scale[:2]
    candidates = [
        b
        for b, c, pane in boxes
        if pane and c > 0.54 and b[0] < center[0] < b[2] and b[1] < center[1] < b[3]
    ]
    if len(candidates) != 1:
        return
    x, y, r, b = np.rint(candidates[0]).astype(int)
    a = image[y:b, x:r]
    if min(a.shape[:2]) < 48 or max(a.shape[:2]) > 1640:
        return
    lo, hi = np.percentile(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), [1, 96])
    if hi - lo < 32:
        return
    adjusted = np.uint8(np.clip(10 + (a.astype("f") - lo) * 235 / (hi - lo), 0, 255))
    pairs = []
    for h in (0.27, 0.36, 0.45, 0.50, 0.59):
        if expired():
            return
        for width in (185, 225, 265, 300):
            for angle in (0.0, -4.0, 5.0):
                ctr = np.array([0.48 * a.shape[1], a.shape[0] * h])
                pairs.append(crop(adjusted, ctr, angle, width / a.shape[1]))
    views = []
    for records, (_, inv) in zip(parse(net, [t[0] for t in pairs], device, expired), pairs):
        inv[:, 2] += [x, y]
        e = combine(records, inv, image.shape)
        if e and e["minimum"] > 0.56 and e["mean"] > 0.74:
            views.append(e)
    if len(views) < 18 or expired():
        return
    verify(control, image, views, device, expired)
    second = summarize(views)
    if (
        not second
        or second["text"] != z["text"]
        or not same_row(second["box"], z["box"])
        or second["count"] < 18
        or second["dominance"] < 0.74
        or second["marks"] < 0.68 * second["count"]
    ):
        return
    u = unit_evidence(second, {})
    if (
        u
        and u["recognized_unit"] in units
        and u["matches"] >= 12
        and u["prob"] > 0.79
        and u["matches"] > 0.55 * second["count"]
        and not expired()
    ):
        second["pane_consensus"] = True
        return second


def sideways(net, control, image, prior, locator, device, expired):
    frame = prior.get("classification") or {}
    probable_switch = (
        prior.get("kind") == "pointer"
        and frame.get("frame_family") == "digital"
        and (frame.get("frame_score") or 0) > 0.78
        and len(prior.get("anchor_values") or []) == 2
        and not any(
            prior.get(k)
            for k in ("observed_unit", "unit_bbox", "unit_evidence", "target_face", "active_range")
        )
    )
    if (
        locator is None
        or prior.get("displays_found", 1) not in (None, 1)
        or (
            prior.get("value") is not None
            and (not prior.get("estimate_only") or (prior.get("unit") and not probable_switch))
        )
    ):
        return prior
    alternatives = []
    for cw in (True, False):
        if expired():
            return prior
        a = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE if cw else cv2.ROTATE_90_COUNTERCLOCKWISE)
        answer = read(net, control, a, dict(kind="unknown", status="unreadable"), locator, device, expired)
        proof = answer.get("screen_review") or {}
        symbols = answer.get("unit_checks") or {}
        txt = answer.get("text", "")
        if (
            proof.get("consistent", 0) < 9
            or (not proof.get("pane_verified") and proof["consistent"] < 0.77 * proof["examined"])
            or symbols.get("matched_crops", 0) < 5
            or symbols.get("prefix_quality", 0) < 0.7
            or "." not in txt
            or len(answer["digit_string"]) < 3
            or (prior.get("observed_unit") and prior["observed_unit"] != answer.get("unit"))
        ):
            continue
        if prior.get("unit") and (
            proof["consistent"] < 14
            or symbols["matched_crops"] < 9
            or proof["decimal_votes"] < 0.8 * proof["consistent"]
            or proof["consistent"] < 0.92 * proof["examined"]
        ):
            continue
        for key in ("bbox", "primary_row_bbox", "unit_bbox"):
            answer[key] = restore_box(answer[key], cw)
        angle = answer["rotation_deg"] + (-90.0 if cw else 90.0)
        answer.update(
            rotation_deg=angle, rerouted_from=prior.get("kind"), classification=prior.get("classification")
        )
        proof.update(angle=round(angle, 3), rotation_trial=90 if cw else -90)
        alternatives.append(answer)
    if len(alternatives) == 1 and not expired():
        return alternatives[0]
    return prior


def read(net, control, image, prior, locator, device, expired=lambda: False, get_ocr=None):
    boxes = scenes(image, prior, locator, expired)
    if not boxes or expired():
        return prior
    if prior.get("kind") == "pointer" and prior.get("value") is not None:
        hub = prior.get("pivot_xy_normalized")
        if not hub:
            return prior
        px, py = np.asarray(hub) * image.shape[1::-1]
        if not any(
            conf > 0.55 and b[3] < py and b[0] - (b[2] - b[0]) * 0.36 < px < b[2] + (b[2] - b[0]) * 0.36
            for b, conf, pane in boxes
        ):
            return prior
    views = read_views(net, image, device, boxes, expired)
    if expired():
        return prior
    verify(control, image, views, device, expired)
    z = summarize(views)
    from . import digit_evidence as guard
    from . import symbol_crosscheck as cross

    if not z or z["count"] < 4:

        def compare(raw, enhanced, regions):
            answers = []
            for frame in (raw, enhanced):
                if expired():
                    return
                alternatives = read_views(net, frame, device, regions, expired)
                verify(control, frame, alternatives, device, expired)
                evidence = summarize(alternatives)
                if not evidence:
                    return
                answers.append(evidence)
            return answers

        alt = cross.luminous_row(image, prior, expired, compare)
        if alt and not expired():
            sym = unit_evidence(alt, prior)
            if (
                sym
                and sym["matches"] >= 7
                and sym["prob"] > 0.86
                and -0.5 < sym["dy"] < 0.44
                and sym["edge"] > 0
            ):
                return refresh(prior, dict(alt, chroma_confirmed=True), 0.0, sym)
    if prior.get("kind") == "unknown" and not prior.get("value") and not prior.get("text"):
        z = cross.zero_consensus(views, z)

    if (
        z
        and z["count"] < 4
        and get_ocr
        and prior.get("value") is None
        and not expired()
        and not prior.get("observed_unit")
        and not prior.get("unit")
        and not prior.get("target_face")
        and prior.get("reason") != "multiple_dials"
        and len([p for p in views if p["mean"] > 0.40]) >= 2
    ):
        row = guard.read_line(image, views, boxes, get_ocr, expired)
        if row and not expired():
            from .measurement_units import inspection_result

            txt = row["text"]
            sym = row["unit"]
            return inspection_result(
                dict(
                    kind="digital",
                    status="candidate",
                    text=txt,
                    value=float(txt),
                    unit=sym,
                    quantity=UNIT_QUANTITY.get(sym),
                    primary_row_bbox=row["bbox"],
                    bbox=row["bbox"],
                    screen_bbox=row["screen_bbox"],
                    screen_confidence=row["screen_confidence"],
                    displays_found=1,
                    unit_bbox=row["unit_bbox"],
                    reading_basis="with_unit",
                    classification=prior.get("classification"),
                    rotation_deg=row["angle"],
                    read_path="verified_matrix_row",
                    digit_string=txt.lstrip("+-").replace(".", ""),
                    unit_evidence="ocr_mode_and_prefix",
                    instrument_type="digital_meter",
                    estimate_only=True,
                    confidence=None,
                    alarm=None,
                    experimental=True,
                    confidence_calibrated=False,
                    acceptance_passed=False,
                    unit_checks=dict(
                        visible_words=row["words"], ocr_digit_agreement=row["ocr"], views=row["views"]
                    ),
                )
            )
    if not z or z["count"] < 4 or expired():
        return prior
    if prior.get("kind") == "unknown" and prior.get("value") is None and not prior.get("observed_unit"):
        z = full_pane(net, control, image, boxes, z, device, expired) or z
    # Multiple live rows with unrelated positions cannot be merged into one reading.
    box = z["box"]
    conflict = sum(
        e["mean"] > 0.6
        and (
            e["bbox"][1] > box[3] or e["bbox"][3] < box[1] or e["bbox"][0] > box[2] or e["bbox"][2] < box[0]
        )
        for e in views
    )
    if conflict > max(4, z["count"] * 0.31):
        return prior
    signed = signed_ink(image, views) if z["text"].startswith("-") else 0.0
    u = cross.border_symbol(image, z, unit_evidence(z, prior))
    if cross.tail_votes(views, z, prior, u):
        z = dict(z, verified_extension=True)
    pair = cross.signed_suffix(image, views, z, prior, u, verified_sign, sign_contrast)
    if pair:
        z, signed = pair
    z = guard.reflective_leading_stroke(image, views, z, prior, u) or z
    if (
        prior.get("primary_row_bbox")
        and same_row(prior["primary_row_bbox"], box)
        and guard.closed_loop(image, z, prior)
    ):
        z["closed_last_digit"] = True
    if (
        prior.get("reason") == "display_not_found"
        and prior.get("value") is None
        and prior.get("primary_row_bbox")
    ):
        # A failed search may have centred on a barcode or model number. Require
        # distinct readings of the LCD pane and its digit line at the new position.
        def includes(b):
            l, t, r, d = np.asarray(b) / np.tile(image.shape[1::-1], 2)
            x, y, a, h = box
            return l < (x + a) / 2 < r and t < (y + h) / 2 < d

        if not same_row(prior["primary_row_bbox"], box):
            if (
                not all(
                    any(is_row == pane and conf > 0.39 and includes(b) for b, conf, is_row in boxes)
                    for pane in (True, False)
                )
                or z["marks"] < 0.51 * z["count"]
                or z["count"] < 12
                or z["dominance"] < 0.72
            ):
                return prior
            if not u or u["matches"] < 8 or u["prob"] < 0.9:
                u = None
                if not (
                    z["quality"] > 0.71
                    and z["bottom"] > 0.55
                    and z["count"] >= 14
                    and "." in z["text"]
                    and len(z["text"].replace(".", "").lstrip("+-")) >= 4
                    and not prior.get("observed_unit")
                ):
                    return prior
                z["pane_and_row"] = True
            pane, confidence = next((b, conf) for b, conf, yes in boxes if yes and includes(b))
            prior = dict(
                prior,
                screen_bbox=(np.asarray(pane) / np.tile(image.shape[1::-1], 2)).tolist(),
                screen_confidence=confidence,
                displays_found=1,
            )
    return prior if expired() else refresh(prior, z, signed, u)
