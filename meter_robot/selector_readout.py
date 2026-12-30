"""Manual switch reading. Geometry and printed legends, with no per-model position map."""

import math
import re

import cv2
import numpy as np

from .dmm_rotary_unit import estimate_lcd_tilt_deg

S = 256
SIZE_CLASSES = (
    "OFF",
    "2",
    "20",
    "200",
    "2000",
    "500",
    "600",
    "750",
    "1000",
    "10",
    "400",
    "40",
    "4",
    "other",
)
PREFIXES = ("-", "m", "µ", "k", "M", "X")
SYMBOLS = ("V", "A", "Ω", "other")
KINDS = ("hub", "head", "range", "label")


def norm(v):
    return float(np.linalg.norm(v))


def unitless(v):
    return v / max(norm(v), 1.0e-6)


def angle(v):
    x, y = v
    return math.degrees(math.atan2(y, x))


def distance(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def orient(v):
    return np.array([-v[1], v[0]])


def pose(image, p):
    s = p.get("screen_bbox")
    box = s or p.get("primary_row_bbox") or p.get("bbox")
    if not box or len(box) != 4:
        return
    h, w = image.shape[:2]
    x, y, r, b = np.asarray(box) * [w, h, w, h]
    mag = r - x
    dh = b - y
    cx, cy = (x + r) / 2, (y + b) / 2
    if mag * dh > 0.42 * w * h or min(mag, dh) < 9 or max(mag, dh) < 42:
        return
    theta = float(p.get("rotation_deg") or 0)
    if abs(theta) < 42:
        local = estimate_lcd_tilt_deg(image, box)
        if abs(local - theta) < 14 or abs(theta) < 0.2:
            theta = local
    if abs(math.sin(math.radians(theta))) > abs(math.cos(math.radians(theta))):
        mag, dh = dh, mag
    phi = np.deg2rad(theta)
    c = abs(math.cos(phi))
    t = abs(math.sin(phi))
    aa = max(c, t)
    bb = min(c, t)
    d = aa * aa - bb * bb
    if d > 0.29:
        ww = max(0.63 * mag, (aa * mag - bb * dh) / d)
        hh = np.clip((aa * dh - bb * mag) / d, 0.22 * ww, 0.83 * ww)
    else:
        ww = 0.83 * mag
        hh = 0.45 * ww
    digits = len(re.sub(r"\D", "", str(p.get("text") or "")))
    if s is None:
        ww = ww * np.clip(4.8 / max(1, digits), 1.24, 1.65)
        hh = hh * 1.32
    if not 52 < ww < 1.32 * max(w, h):
        return
    down = np.array([-math.sin(phi), math.cos(phi)])
    bottom = np.array([cx, cy]) + down * (0.5 * hh)
    probable = bottom + down * 0.59 * ww
    if not (-0.15 * ww < probable[0] < w + 0.15 * ww and -0.15 * ww < probable[1] < h + 0.15 * ww):
        return
    return bottom, down, ww, theta


def tile(image, bottom, down, ww, theta, shift, width, offset, eq):
    center = bottom + down * (ww * shift)
    aff = cv2.getRotationMatrix2D(tuple(center), theta + offset, S / (width * ww))
    aff[:, 2] += np.array([S / 2, S / 2]) - center
    patch = cv2.warpAffine(
        image, aff, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(90, 90, 90)
    )
    z = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if eq:
        z = cv2.createCLAHE(2.5, (5, 5)).apply(z)
    return z, cv2.invertAffineTransform(aff)


def evaluate(model, imgs):
    import torch
    from torch.nn.functional import max_pool2d

    with torch.inference_mode():
        x = torch.from_numpy(np.stack([p[0] for p in imgs]))[:, None].float() / 255
        maps, fts = model(x)
        h = maps[:, :4].sigmoid()
        b, k, y, x = torch.where((max_pool2d(h, 3, 1, 1) == h) & (h > 0.205))
        res = [[] for z in imgs]
        if not len(x):
            return res
        px = (0.5 + x + maps[b, 4 + 2 * k, y, x]) * 4
        py = (0.5 + y + maps[b, 5 + 2 * k, y, x]) * 4
        z = model.unpack(fts[b, :, y, x])
        nums = z[:, :14].softmax(1)
        pref = z[:, 14:20].softmax(1)
        lab = z[:, 20:24].softmax(1)
        explicit = z[:, 24:26].softmax(1)[:, 1]
        points = torch.cat(
            [torch.stack([b, k, px, py, h[b, k, y, x], explicit], 1), nums, pref, lab], 1
        ).numpy()
    for row in points:
        j, k = int(row[0]), int(row[1])
        m = imgs[j][1]
        p = dict(kind=KINDS[k], xy=m @ np.r_[row[2:4], 1.0], heat=float(row[4]), tile=row[2:4])
        if k >= 2:
            p.update(number=row[6:20], prefix=row[20:26], symbol=row[26:30], explicit=float(row[5]))
        res[j].append(p)
    for rows in res:
        rows.sort(key=lambda p: -p["heat"])
    return res


def groups(obs, kind, span, threshold=0.24):
    groups = []
    for p in sorted(
        (p for p in obs if p["kind"] == kind and p["heat"] > threshold), key=lambda r: -r["heat"]
    ):
        for g in groups:
            if norm(g[0]["xy"] - p["xy"]) < span:
                if not any(r["view"] == p["view"] for r in g):
                    g.append(p)
                break
        else:
            groups.append([p])
    out = []
    for g in groups:
        w = np.array([e["heat"] for e in g])
        e = dict(
            kind=kind,
            xy=np.average([p["xy"] for p in g], axis=0, weights=w**2),
            heat=float(w.mean()),
            support=len(g),
            weight=float(w.sum()),
        )
        if kind in ("range", "label"):
            for field, labels in [("number", SIZE_CLASSES), ("prefix", PREFIXES), ("symbol", SYMBOLS)]:
                avg = np.average([p[field] for p in g], axis=0, weights=w)
                e[field] = avg
                e[field + "_text"] = labels[int(avg.argmax())]
                e[field + "_conf"] = float(avg.max())
            e["explicit"] = float(np.average([p["explicit"] for p in g], weights=w))
        out.append(e)
    return sorted(out, key=lambda t: -t["weight"])


def locate(model, image, p, expired=lambda: False, details=None):
    geo = pose(image, p)
    if geo is None:
        return
    bot, down, w, theta = geo
    obs = []

    def observe(tweaks, j):
        if expired():
            return
        chips = [tile(image, *geo, *t) for t in tweaks]
        for idx, rows in enumerate(evaluate(model, chips)):
            for r in rows:
                obs.append(dict(r, view=idx + j))
        if details is not None:
            details.extend(chips)

    observe(
        [
            (0.64, 1.64, 0.0, False),
            (0.87, 1.90, 2.0, True),
            (0.58, 1.39, -3, True),
            (0.85, 1.57, -2, False),
        ],
        0,
    )
    center = groups(obs, "hub", 0.115 * w, 0.35)
    if not center or center[0]["weight"] < 0.73 or expired():
        return
    offset = center[0]["xy"] - bot
    shift = offset @ down / w
    if not 0.20 < shift < 1.63 or abs(offset @ orient(down)) > 0.42 * w:
        return
    radii = [norm(t["xy"] - center[0]["xy"]) / w for t in obs if t["kind"] == "head" and t["heat"] > 0.4]
    rad = np.median(radii) if radii else 0.34
    if not 0.12 < rad < 0.87:
        return
    width = float(np.clip(4.15 * rad, 1.06, 2.3))
    observe(
        [
            (shift, width, 1.0, False),
            (shift, width * 0.88, -4.0, True),
            (shift, width * 0.96, 5.0, True),
            (shift, width * 1.15, 0.0, False),
        ],
        4,
    )
    center = groups(obs, "hub", 0.094 * w, 0.30)
    if not center or center[0]["weight"] < 1.8 or expired():
        return
    mid = center[0]["xy"]
    bars = groups(obs, "head", 0.074 * w, 0.28)
    tips = [r for r in bars if 0.112 * w < norm(r["xy"] - mid) < 0.83 * w and r["support"] >= 2]
    if len(tips) < 2:
        return
    options = []
    for i, a in enumerate(tips[:4]):
        for b in tips[i + 1 : 5]:
            v = a["xy"] - mid
            u = b["xy"] - mid
            if unitless(v) @ unitless(u) > -0.91 or not 0.6 < norm(v) / norm(u) < 1.65:
                continue
            options.append((a["weight"] + b["weight"], a, b))
    if not options:
        return
    wt, l, r = max(options, key=lambda t: t[0])
    radius = norm(l["xy"] - r["xy"]) / 2
    axis = unitless(l["xy"] - r["xy"])
    mid = 0.43 * mid + 0.57 * (l["xy"] + r["xy"]) * 0.5
    words = groups(obs, "range", radius * 0.17, 0.24)
    headings = groups(obs, "label", radius * 0.22, 0.27)
    for e in words + headings:
        e["angle"] = angle(e["xy"] - mid)
        e["radial"] = norm(e["xy"] - mid) / radius
    return dict(
        mid=mid,
        axis=axis,
        r=radius,
        weight=wt,
        center=center[0]["weight"],
        words=words,
        labels=headings,
        theta=theta,
        ww=w,
        shift=shift,
    )


# Decimal placements below apply only to the corresponding manual range.
# A rotary lacking a compatible visible ring is never used as a unit lookup.
def compatible(p, num, suffix, symbol):
    s = str(p.get("text") or "").strip()
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)", s) or not num.isdigit():
        return False
    if not suffix + symbol in ("V", "mV", "A", "µA", "mA", "Ω", "kΩ", "MΩ"):
        return False
    if s.startswith("-") and symbol == "Ω":
        return False
    v = float(s)
    limit = int(num)
    reported = p.get("value")
    if (
        not isinstance(reported, (int, float))
        or not math.isfinite(reported)
        or abs(v) > limit
        or abs(v - reported) > 1.0e-6
    ):
        return False
    places = len(s.partition(".")[2])
    if places == 0 and len(s.lstrip("+-")) >= 3 and s.lstrip("+-").startswith("0"):
        return False
    required = max(0, 4 - len(num))
    if limit in (500, 600, 750, 1000, 2000):
        required = 0
    return required == places and len(s.replace(".", "").lstrip("+-")) <= 4


def summarize_ring(s, *, limited=False):
    # Read only the ring of range imprints adjacent to the switch, not terminals or brand logos.
    labels = [e for e in s["words"] if 1.03 < e["radial"] < 1.96 and e["support"] >= 3 and e["heat"] > 0.31]
    if len(labels) < 7:
        return []
    distance0 = float(np.median([e["radial"] for e in labels]))
    words = [e for e in labels if abs(e["radial"] - distance0) < 0.26]
    good = [
        e
        for e in words
        if e["number_text"].isdigit() and e["number_conf"] > 0.51 and e["symbol_conf"] > 0.62
    ]
    if len(good) < 4 or len(set(e["number_text"] for e in good)) < (2 if limited else 3):
        return []
    return words


def candidate_units(s, p, words):
    a = angle(s["axis"])
    opts = []
    for m in words:
        diff = min(distance(a, m["angle"]), distance(a + 180.0, m["angle"]))
        if diff > 13 or m["support"] < 3:
            continue
        sym = m["symbol_text"]
        pref = m["prefix_text"].strip("-")
        num = m["number_text"]
        if sym == "other" or m["symbol_conf"] < 0.6 or m["prefix_conf"] < 0.63 or not num.isdigit():
            continue
        label = sym if not pref else pref + sym
        nearby = [
            e
            for e in words
            if e is not m
            and 6 < distance(e["angle"], m["angle"]) < 39
            and e["symbol_text"] == sym
            and e["symbol_conf"] > 0.62
            and e["number_text"].isdigit()
        ]
        sector = any(
            e["symbol_text"] == sym
            and e["symbol_conf"] > 0.75
            and e["support"] >= 3
            and 1.34 < e["radial"] < 2.4
            and distance(m["angle"], e["angle"]) < 43
            for e in s["labels"]
        )
        if m["symbol_conf"] < 0.67 and (
            m["support"] < 5 or diff > 4.5 or len(nearby) < 2 or m["number_conf"] < 0.6
        ):
            continue
        # A clear adjacent imprint between a candidate and the axis invalidates an
        # assignment even when the adjacent range cannot explain the decimal count.
        closer = [
            e
            for e in words
            if e is not m
            and e["support"] >= 5
            and e["number_conf"] > 0.68
            and e["number_text"].isdigit()
            and min(distance(a, e["angle"]), distance(a + 180, e["angle"])) < diff * 0.55
            and distance(m["angle"], e["angle"]) < 25
        ]
        if closer and diff > 8.0:
            continue
        if not nearby and not sector and (m["explicit"] < 0.68 or m["symbol_conf"] < 0.91):
            continue
        inferred = False
        if not compatible(p, num, pref, sym) or m["number_conf"] < 0.45:
            edge = []
            for sign in (-1, 1):
                q = [
                    e
                    for e in nearby
                    if 0 < ((e["angle"] - m["angle"] + 180) % 360 - 180) * sign < 31
                    and e["prefix_text"] == m["prefix_text"]
                    and e["number_conf"] > 0.58
                ]
                if not q:
                    break
                edge.append(min(q, key=lambda t: distance(t["angle"], m["angle"])))
            if len(edge) != 2 or not pref or m["symbol_conf"] < 0.69 or m["explicit"] > 0.8:
                continue
            # Permit a partly obscured middle numeral only between two legible, consecutive decade spans.
            lo, hi = sorted(int(e["number_text"]) for e in edge)
            cand = str(lo * 10)
            if hi != lo * 100 or not compatible(p, cand, pref, sym) or cand not in SIZE_CLASSES:
                continue
            if m["number"][SIZE_CLASSES.index(cand)] < 0.035:
                continue
            num = cand
            inferred = True
        proof = (
            min(1.0, m["support"] / 6)
            * math.sqrt(m["heat"])
            * (0.58 + 0.42 * m["number_conf"])
            * m["prefix_conf"]
            * m["symbol_conf"]
        )
        score = proof * math.exp(-0.5 * (diff / 9.0) ** 2)
        if inferred:
            score *= 0.79
        opts.append(
            dict(
                unit=label,
                imprint=m,
                range=num,
                sector=sector,
                neighbors=len(nearby),
                score=score,
                inferred=inferred,
                delta=diff,
                direction=m["angle"],
                proof=proof,
            )
        )
    return sorted(opts, key=lambda t: -t["score"])


def shared_sector(s, p, words, trace=None):
    """Read the prefix shared by two adjacent detents straddling the knob.

    An off-centre view can move the axis by almost one detent. Never infer
    the direction of a symmetric knob from the number displayed on the LCD.
    """
    bar = s.get("bar")
    if bar is None or s.get("index_direction") is not None:
        return
    direction, ratio, contrast = bar
    bearing = math.degrees(direction)
    if ratio < 1.72 or contrast < 6 or min(
        distance(bearing, angle(s["axis"]) + shift) for shift in (0, 180)
    ) > 5:
        return
    offsets = [((w["angle"] - bearing + 180) % 360 - 180, w) for w in words]
    left = max((t for t in offsets if t[0] <= 0), key=lambda t:t[0], default=None)
    right = min((t for t in offsets if t[0] > 0), key=lambda t:t[0], default=None)
    if left is None or right is None or not 8 <= right[0] - left[0] <= 22:
        return
    marks = [left[1], right[1]]
    if any(
        w["support"] < 5 or not w["number_text"].isdigit() or
        min(w["symbol_conf"], w["prefix_conf"], w["number_conf"]) < .80
        for w in marks
    ):
        return
    units = {w["prefix_text"].strip("-") + w["symbol_text"] for w in marks}
    if len(units) != 1 or abs(marks[0]["radial"] - marks[1]["radial"]) > .22:
        return
    lo, hi = sorted(int(w["number_text"]) for w in marks)
    if not lo or hi != lo * 10:
        return
    fits = [(abs(offset), word) for offset, word in [left, right]
        if compatible(p, word["number_text"], word["prefix_text"].strip("-"), word["symbol_text"])]
    if len(fits) != 1 or fits[0][0] > 15:
        return
    delta, match = fits[0]
    if trace is not None:
        trace.update(contrast=min(1., math.log(ratio) / .64), direction=bearing,
                     adjacent_ranges=[lo, hi])
    return dict(unit=units.pop(), delta=delta, imprint=match, neighbors=1,
                range=match["number_text"], inferred=False)


def choose(s, p, trace=None):
    if not s or s["weight"] < 2.8 or s["r"] < 15:
        return
    words = summarize_ring(s)
    if not words:
        # A partial ring may show only two range numbers. In that case
        # require a directional index and a directly legible adjacent decade.
        visible = summarize_ring(s, limited=True)
        if not visible or not s.get('bar') or s.get("index_direction") is not None:return
        direction,ratio,snr=s["bar"]
        direction=math.degrees(direction)
        if ratio<1.6 or snr<6 or min(distance(direction,angle(s['axis'])+x)for x in (0,180))>5:return
        verified=[]
        for q in candidate_units(s,p,visible):
            m=q["imprint"]
            if (q["delta"]>5 or distance(q["direction"],direction)>5 or q['inferred']
                or m["support"]<6 or q["proof"]<.72 or m["number_conf"]<.81):continue
            if not any(t['support']>=5 and 8<distance(t['angle'],m['angle'])<23 and
                t['symbol_text']==m['symbol_text'] and t['prefix_text']==m['prefix_text'] and
                min(t['number_conf'],t['symbol_conf'],t['prefix_conf'])>.82 and
                t['number_text'].isdigit() and int(t['number_text']) in
                (10*int(q['range']),int(q['range'])/10)for t in visible):continue
            verified.append(q)
        if len(verified)==1:
            if trace is not None:trace.update(contrast=min(1.,math.log(ratio)/.64),direction=direction)
            return verified[0]
        return
    opts = candidate_units(s, p, words)
    if not opts:
        return shared_sector(s, p, words, trace)
    angle_bar = None
    strength = 0.0
    if s.get("index_direction") is not None:
        angle_bar = s["index_direction"]
        strength = 1.0
        opts = [q for q in opts if distance(angle_bar, q["direction"]) < 9.0]
        if not opts:
            return
    elif s.get("bar"):
        angle_bar, tip_ratio, snr = s["bar"]
        angle_bar = math.degrees(angle_bar)
        if (
            min(distance(angle_bar, angle(s["axis"])), distance(angle_bar, angle(s["axis"]) + 180.0)) < 13
            and snr >= 3.0
        ):
            strength = min(1.0, max(0.0, math.log(max(1.0, tip_ratio)) / 0.64))
        elif snr >= 4.0:
            return
    if strength > 0.0:
        for q in opts:
            q["facing"] = distance(angle_bar, q["direction"]) < 27
            q["score"] *= 1.0 + (strength * 1.3 if q["facing"] else -strength * 0.73)
        opts.sort(key=lambda t: -t["score"])
    if trace is not None:
        trace.update(options=opts, contrast=strength, direction=angle_bar)
    out = opts[0]
    if out["proof"] < 0.215 or out["score"] < 0.148:
        return
    if out["delta"] > 9.5 and (not out.get("facing") or strength < 0.24):
        return
    if out["delta"] > 9.5 and angle_bar is not None and distance(angle_bar, out["direction"]) > 11:
        return
    if strength < 0.25:
        opposite = angle(s["axis"]) + (180.0 if distance(out["direction"], angle(s["axis"])) < 90 else 0.0)
        for m in s["words"]:
            if not 1.06 < m["radial"] < 1.83:
                continue
            if distance(opposite, m["angle"]) > 15.0 or m["support"] < 3:
                continue
            suffix = m["prefix_text"].strip("-")
            sym = m["symbol_text"]
            if (
                suffix + sym != out["unit"]
                and m["number_conf"] > 0.27
                and m["symbol_conf"] > 0.60
                and compatible(p, m["number_text"], suffix, sym)
            ):
                return
    others = [e for e in opts[1:] if e["unit"] != out["unit"]]
    if others:
        if out["delta"] > 9.0 and any(
            o["delta"] < out["delta"] * 0.52 and o["proof"] > 0.46 for o in others
        ):
            return
        if out["score"] < 1.65 * others[0]["score"]:
            return
        if distance(out["direction"], others[0]["direction"]) > 145 and (
            strength < 0.28 or not out.get("facing")
        ):
            return
    elif not out.get("facing") and strength > 0.74:
        # The molded tip points at a different legible range. Keep conflicting evidence unresolved.
        if any(
            t["number_conf"] > 0.70 and t["number_text"].isdigit() and distance(t["angle"], angle_bar) < 9
            for t in words
        ):
            return
    return out


def painted_notch(image, found):
    """Look for an isolated bright index stripe inside a dark knob.

    The selector centre and two opposite ends must already have been observed.
    Reject repeated marks on the outer legends or an illumination gradient.
    """
    if not found or found["r"] < 24 or not found.get("bar"):
        return
    pt = found["mid"]
    r = found["r"]
    theta = np.arange(0, 360.0, 0.5)
    rad = np.deg2rad(theta)
    ray = np.stack([np.cos(rad), np.sin(rad)], -1)
    t = np.linspace(0.60, 1.065, 54)
    pos = pt + r * t[:, None, None] * ray
    if np.any(pos < 1) or np.any(pos >= np.array(image.shape[1::-1]) - 2):
        return
    data = cv2.remap(image, np.float32(pos[..., 0]), np.float32(pos[..., 1]), cv2.INTER_LINEAR)
    gray = cv2.cvtColor(data, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if np.median(gray) > 107:
        return
    strength = np.zeros_like(gray)
    for j in (10, 17):
        contrast = gray - np.maximum(np.roll(gray, j, axis=1), np.roll(gray, -j, axis=1))
        strength = np.maximum(strength, contrast)
    profile = np.maximum(0.0, strength - 36.0) * (gray > 136.0)
    long = cv2.blur(profile, (3, 17))[9:-9].max(0)
    i = int(np.argmax(long))
    z = theta[i]
    power = long[i]
    if power < 41 or long[np.abs((theta - z + 180) % 360 - 180) > 10].max() > 0.66 * power:
        return
    marker = found["bar"]
    proposed = math.degrees(marker[0])
    if marker[2] < 3.5 or distance(proposed, z) > 10:
        return
    axis = angle(found["axis"])
    if min(distance(axis, z), distance(axis + 180.0, z)) > 24:
        return
    return float(z)


def direction_dot(image, found):
    """Find a dark circular index inside one end of the switch, away from the ring of labels."""
    if not found or found["r"] < 22:
        return
    r = found["r"]
    xy = found["mid"]
    k = r / 72.0
    m = np.column_stack([np.eye(2) * k, xy - 88 * k])
    tile = cv2.warpAffine(
        image, m, (176, 176), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )
    plane = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    contrast = cv2.morphologyEx(plane, cv2.MORPH_BLACKHAT, disk)
    relative = angle(found["axis"])
    dots = []
    for contour in cv2.findContours(
        (contrast > 52).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]:
        area = cv2.contourArea(contour)
        if not 7 <= area <= 119:
            continue
        per = cv2.arcLength(contour, True)
        compact = 4 * math.pi * area / (per * per)
        (cx, cy), rad = cv2.minEnclosingCircle(contour)
        if compact < 0.57 or area / (math.pi * rad * rad) < 0.51 or rad > 6.65:
            continue
        delta = np.array([cx - 88.0, cy - 88.0])
        if not 0.67 * 72 < norm(delta) < 1.065 * 72:
            continue
        deg = angle(delta)
        if min(distance(deg, relative), distance(deg, relative + 180.0)) > 16.0:
            continue
        y, x = np.mgrid[-12:13, -12:13]
        a, b = round(cx), round(cy)
        chip = plane[b - 12 : b + 13, a - 12 : a + 13]
        radius = np.sqrt(x * x + y * y)
        inside = float(np.mean(chip[radius < rad * 0.64]))
        ring = chip[(radius > rad * 1.31) & (radius < rad * 1.78)]
        delta = np.percentile(ring, 24) - inside
        if delta < 61.0 or inside > 103.0:
            continue
        dots.append((float(delta * compact), deg))
    dots.sort(reverse=True)
    if not dots or len(dots) > 1 and dots[1][0] > 0.67 * dots[0][0]:
        return
    return dots[0][1]
