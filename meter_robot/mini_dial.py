"""Cross-check a small analog window with the original sensor samples.

The dial and its glyph crops are measured separately. A stop is a position,
never a number. A missing label must not imply zero or a scale multiplier.
"""

import math
import re
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

from . import dial_landmarks as dl
from .measurement_units import UNIT_QUANTITY

DIAL = "bench_face.torchscript"
READ = "short_word.torchscript"
COMPARE = "panel_reader.torchscript"
NUMBER = re.compile(r"-?(?:0|[1-9]\d{0,4})(?:\.\d+)?\Z")
VARIANTS = (
    (1.0, 0.0, 0.0, False),
    (0.94, -6.0, 0.29, False),
    (0.88, 2.0, 0.74, True),
    (1.04, 4.0, 0.54, False),
    (0.87, 6.0, 0.0, False),
    (0.96, -3.0, 0.23, True),
)


def chips(gray, group):
    mid = dl.blend(group, "xy")
    axes = dl.blend(group, "axes")
    if not np.isfinite(axes).all():
        return
    for j, (mw, mh, shift) in enumerate(
        (
            (1.42, 1.51, 0.0),
            (1.62, 1.63, 0.0),
            (1.85, 1.8, 0.0),
            (2.12, 1.73, -0.043),
            (2.24, 1.61, 0.046),
            (1.83, 1.73, 0.0),
        )
    ):
        u, v = axes
        if j == 5:
            u, v = group[0]["axes"]
        w, h = np.linalg.norm(u), np.linalg.norm(v)
        if min(w, h) < 1.12 or not 0.22 < w / h < 5.3 or u[0] * v[1] - u[1] * v[0] < 0.67 * w * h:
            continue
        pos = mid + shift * u
        u = u * mw * max(1.0, 1.14 * h / w)
        v = v * mh
        mat = np.column_stack([u / 64, v / 32, pos - 0.5 * (u + v)])
        chip = cv2.warpAffine(
            gray,
            mat,
            (64, 32),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if np.ptp(chip) < 9:
            continue
        yield chip


def scan_text(net, gray, groups):
    import torch

    crops = []
    ids = []
    for i, g in enumerate(groups):
        for chip in chips(gray, g):
            crops.append(chip)
            ids.append(i)
    counts = [Counter() for g in groups]
    if not crops:
        return counts
    with torch.inference_mode():
        x = torch.from_numpy(np.stack(crops)).float()[:, None] / 255.0
        logits, digits = net(x)
        prob = logits.softmax(1).numpy()
        scores = digits.softmax(2).numpy()
    for pos, k, v in zip(ids, prob, scores):
        if k[1] > 0.29:
            ix = v.argmax(axis=1)
            text = "".join(dl.ALPHABET[i] for i in ix).rstrip("_")
            if NUMBER.fullmatch(text):
                counts[pos][text] += float(k[1] * v.max(axis=1).min()) / 6
        for j in np.where(k[2:] > 0.1)[0]:
            counts[pos][dl.WORDS[j]] += float(k[j + 2]) / 6
    return counts


def read_geometry(net, image, box, device, expired, extra=True):
    views = dl.predict(net, device, image, box, VARIANTS if extra else dl.TILES, expired)
    if not views or expired():
        return
    angle = dl.arc_rotation(views)
    if angle is not None and abs(angle) > 18:
        turns = (
            (0.93, angle, 0.0, False),
            (0.89, angle - 5.0, 0.3, True),
            (0.96, angle + 4.0, 0.12, False),
        )
        views.extend(dl.predict(net, device, image, box, turns, expired))
    if expired():
        return
    geom = dl.geometry(views)
    if not all(geom[k] for k in ("start", "end", "cross", "inner")):
        return
    if any(geom[k][0][2] < max(3, len(views) * 0.55) for k in ("start", "end", "cross")):
        return
    arc, mask = dl.field(views)
    dbg = {}
    axis = dl._shaft_axis(views[0]["patch"], mask, arc, geom, dbg)
    if not axis:
        return
    system = dl._arc_system(arc, geom, *axis, dbg)
    if not system:
        return
    origin, coord, target, sweep = system
    tip, ray, length = axis
    inv = views[0]["inv"]
    return dict(
        views=views,
        debug=dbg,
        inv=inv,
        origin=dl.transform(inv, origin),
        tip=dl.transform(inv, tip),
        start=dl.transform(inv, tip - 0.88 * length * ray),
        first=dl.transform(inv, geom["start"][0][0]),
        last=dl.transform(inv, geom["end"][0][0]),
        geom=geom,
        arc=arc,
        coord=coord,
        position=target,
        sweep=sweep,
    )


def labels(image, q, ocr, numeral):
    views = q["views"]
    inv = q["inv"]
    aff = cv2.invertAffineTransform(inv)
    dl.read_tokens(image, views, numeral)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    groups = []
    tags = []
    for kind in ("numeral", "unit"):
        for g in dl.group(views, kind, 0.038, 0.18)[:14]:
            if len(g) < max(3, 0.44 * len(views)):
                continue
            xy = dl.blend(g, "xy")
            axes = dl.blend(g, "axes")
            if not (np.isfinite(axes).all() and np.min(np.linalg.norm(axes, axis=1)) > 1.05):
                continue
            tick = dl.blend(g, "tick")
            pt = dl.transform(aff, tick)
            azimuth = float(q["coord"](pt))
            if kind == "numeral":
                if not -0.077 < azimuth < 1.077:
                    continue
                x, y = np.round(pt).astype(int)
                if not 1 <= min(x, y) or max(x, y) >= dl.DIM - 1:
                    continue
                if q["arc"][max(0, y - 5) : y + 6, max(0, x - 5) : x + 6].max() < 0.108:
                    continue
                delta = float(q["coord"](dl.transform(aff, xy))) - azimuth
                azimuth += 0.24 * delta * math.exp(-0.5 * (delta * q["sweep"] / 4.9) ** 2)
            net, direct, _, total = dl.summarize(g)
            pv = Counter({k: v / total for k, v in net.items() if k})
            pt = Counter({k: v / total for k, v in direct.items() if k})
            tags.append(
                dict(
                    xy=xy,
                    axes=axes,
                    kind=kind,
                    at=azimuth,
                    tick=tick,
                    net=pv,
                    direct=pt,
                    total=total / len(views),
                    votes=len(g),
                )
            )
            groups.append(g)
    for tag, words in zip(tags, scan_text(ocr, gray, groups)):
        tag["optical"] = words
    return sorted(tags, key=lambda z: z["at"])


def stroke(image, q):
    """Contrast of the candidate shaft against its flanks in sensor pixels."""
    head = q["tip"]
    tail = q["start"]
    length = dl._norm(head - tail)
    if length < 13:
        return
    run = dl.direction(head - tail)
    side = dl.ortho(run)
    loc = tail + (head - tail) * np.linspace(0.07, 0.84, 41)[:, None]
    half = np.clip(0.081 * length, 2.5, 5.3)
    profile = dl.sample(
        image, loc[:, None] + np.linspace(-half, half, 19)[None, :, None] * side
    ).astype("f")
    left = profile[:, :3].mean(1)
    right = profile[:, -3:].mean(1)
    bg = (left + right) * 0.5
    dist = np.linalg.norm(profile[:, 6:13] - bg[:, None], axis=2) / math.sqrt(3)
    best = dist.max(1)
    d0 = np.linalg.norm(left - right, axis=1) / math.sqrt(3)
    bit = (best > 4.8) & (best > 0.47 * d0)
    return dict(
        connected=round(float(bit.mean()), 3),
        bands=[round(float(s.mean()), 3) for s in np.array_split(bit, 3)],
        contrast=round(float(np.median(best)), 3),
        reach=round(float(length), 3),
    )


def collect(image, box, folder, device, numeral, expired):
    """Gather scale evidence without accepting a reading. Sensors are small,
    so the secondary network uses the host to keep the device cache bounded.
    """
    if expired() or len(box) != 4:
        return
    folder = Path(folder)
    from .instrument_scene import expanded, marker, valid_box

    if not valid_box(box):
        return
    wh = image.shape[1::-1]
    w, h = (np.asarray(box[2:]) - box[:2]) * wh
    if min(w, h) < 33 or max(w, h) > 187 or not 0.64 < w / h < 2.55:
        return
    if any(not (folder / f).is_file() for f in (DIAL, READ, COMPARE)):
        return
    main = expanded(box, max(0.0, 0.57 * (51 / min(w, h) - 1)))
    q = read_geometry(dl.load(folder / DIAL, "cpu"), image, main, "cpu", expired)
    if not q or expired():
        return
    d = q["debug"]
    if (
        not 46 < q["sweep"] < 132
        or d["shaft"] < 0.78
        or d["runner"] > 0.55
        or d["ring_score"] < 0.78
        or d["cross_support"] < 0.38
        or d["tip_votes"] < 4
        or d["contrast"] < 7
        or not -0.042 < q["position"] < 1.042
        or not all(marker(box, q[k] / wh, 0.093) for k in ("tip", "start", "first", "last"))
    ):
        return
    ink = stroke(image, q)
    if not ink or ink["connected"] < 0.52 or ink["contrast"] < 7:
        return
    tags = labels(image, q, dl.load(folder / READ, "cpu"), numeral)
    if expired() or len(tags) < 4:
        return
    second = expanded(main, 0.069)
    b = read_geometry(dl.load(folder / COMPARE, "cpu"), image, second, "cpu", expired, False)
    if not b or expired():
        return
    check = stroke(image, b)
    if not check:
        return

    # Separate per-window heads must agree on the physical intersection,
    # not just return similar percentages on unrelated scales.
    def brief(x):
        return {
            k: x[k] for k in ("position", "first", "last", "sweep", "start", "tip", "origin", "debug")
        }

    extra = labels(image, b, dl.load(folder / READ, "cpu"), numeral)
    return dict(
        box=list(box), main=brief(q), second=brief(b), ink=ink, other_ink=check, tags=tags, more=extra
    )


def verify_geometry(d):
    a, b = d["main"], d["second"]
    R = dl._norm(np.subtract(a["first"], a["last"]))
    if R < 33 or dl._norm(np.subtract(a["tip"], b["tip"])) > max(1.72, 0.027 * R):
        return False
    if any(dl._norm(np.subtract(a[k], b[k])) > max(2.54, 0.057 * R) for k in ("first", "last")):
        return False
    if abs(a["position"] - b["position"]) > 0.039 or not 45 <= b["sweep"] <= 140:
        return False
    if any(
        d[k]["connected"] < 0.70 or min(d[k]["bands"]) < 0.35 or d[k]["contrast"] < 8
        for k in ("ink", "other_ink")
    ):
        return False
    for side in a, b:
        dbg = side["debug"]
        if (
            dbg.get("runner", 1) > 0.54
            or dbg["ring_score"] < 0.76
            or dbg["shaft"] < 0.78
            or dbg["cross_support"] < 0.36
            or dbg["contrast"] < 7.5
        ):
            return False
    t = dl.direction(np.subtract(a["tip"], a["start"]))
    u = dl.direction(np.subtract(b["tip"], b["start"]))
    return float(t @ u) > 0.988


def written_unit(d, wh):
    """Require the original local word and the joint unit head to agree.
    Nearby secondary proposals on different captions cannot lend a prefix.
    """
    from .instrument_scene import marker

    options = []
    for entries in (d["tags"], d["more"]):
        for z in entries:
            if z["kind"] != "unit" or not z["net"] or z["total"] < 0.34:
                continue
            name = max(z["net"], key=z["net"].get)
            if UNIT_QUANTITY.get(name) not in ("voltage", "current"):
                continue
            x, y = np.asarray(z["xy"], float)
            axes = np.asarray(z["axes"], float)
            w, h = np.linalg.norm(axes, axis=1)
            if not 0.32 < w / h < 3.9 or min(w, h) < 2.38:
                continue
            if z["net"][name] < 0.74 or z["optical"].get(name, 0) < 0.68:
                continue
            span = np.abs(axes).sum(0) * 0.5
            rect = np.r_[np.array([x, y]) - span, np.array([x, y]) + span] / np.tile(wh, 2)
            if (
                min(rect) < 0
                or max(rect) > 1
                or not marker(d["box"], rect[:2], 0.0)
                or not marker(d["box"], rect[2:], 0.0)
            ):
                continue
            options.append((name, z, rect.tolist()))
    if not options:
        return
    i, z, rect = max(options, key=lambda v: v[1]["total"] * v[1]["optical"][v[0]])
    for alt, g, _ in options:
        if i == alt:
            continue
        offset = np.asarray(z["xy"]) - g["xy"]
        h = max(np.linalg.norm(z["axes"][1]), np.linalg.norm(g["axes"][1]))
        if dl._norm(offset) < 1.45 * h:
            return
    wider = []
    for group in (d["tags"], d["more"]):
        near = [
            p
            for p in group
            if p["kind"] == "unit"
            and dl._norm(np.subtract(p["xy"], z["xy"])) < 0.57 * np.linalg.norm(z["axes"][1])
        ]
        if not near:
            continue
        p = min(near, key=lambda t: dl._norm(np.subtract(t["xy"], z["xy"])))
        candidates = p.get("strip", {})
        if candidates:
            wider.append((p, candidates))
    # Two wide crops are a corroboration of the prefix, not two new
    # readers. A contradiction with the narrow crop still needs local ink.
    letters = i
    evidence = "local_glyph_and_dial"
    if len(wider) == 2:
        first, second = [max(q, key=q.get) for _, q in wider]
        if (
            first == second
            and first != i
            and UNIT_QUANTITY.get(first)
            and min(q[first] for _, q in wider) > 0.62
        ):
            if UNIT_QUANTITY.get(first) != UNIT_QUANTITY[i] or not any(
                p["net"].get(first, 0) > 0.32 and p["optical"].get(first, 0) > 0.32 for p, _ in wider
            ):
                return
            # Coordinates must come from the enlarged lettering, never
            # publish the base symbol box as if it included a visible prefix.
            p = max((q for q, _ in wider), key=lambda q: q["optical"].get(first, 0))
            extent = np.abs(np.asarray(p["axes"])).sum(0) * 0.5
            xy = np.asarray(p["xy"], float)
            widebox = np.r_[xy - extent, xy + extent] / np.tile(wh, 2)
            if min(widebox) < 0 or max(widebox) > 1:
                return
            if not all(marker(d["box"], pt, 0.0) for pt in (widebox[:2], widebox[2:])):
                return
            z = p
            letters = first
            rect = widebox.tolist()
            evidence = "printed_prefix_in_wide_crops"
    # A neighbouring prefix can disappear behind the pointer, leaving only
    # the base glyph. Check wider *overlapping* captions even when their full
    # width includes a mode label and was too long for a single unit.
    if letters in ("A", "V"):
        ux, uy = np.asarray(z["axes"])
        origin = np.asarray(z["xy"])
        # Mode labels (AC or DC) can look like prefixes in a wide crop.
        # If both heads read the isolated glyph and its left margin is
        # clear of the shaft, a weak wider crop alone must not veto it.
        axis = dl.direction(ux)
        v = dl.ortho(axis)
        tip = np.asarray(d["main"]["tip"])
        path = np.asarray(d["main"]["start"]) - tip
        h = dl._norm(uy)
        if abs(path @ v) > 0.27 * dl._norm(path):
            t = (origin - tip) @ v / (path @ v)
            offset = (origin - tip - t * path) @ axis / h
            shadow = -0.13 < t < 1.15 and 0.26 < offset < 1.73
        else:
            shadow = False
        for other in d["tags"] + d["more"] if shadow else ():
            if other["kind"] != "unit" or other is z or other["total"] < 0.25:
                continue
            u, v = np.asarray(other["axes"])
            if dl._norm(u) < 1.36 * dl._norm(ux) or dl._norm(v) < 0.61 * dl._norm(uy):
                continue
            diff = origin - other["xy"]
            if not (
                -0.2 < float(diff @ dl.direction(u)) / dl._norm(u) < 0.63
                and abs(float(diff @ dl.direction(v))) < 0.48 * dl._norm(v)
            ):
                continue
            if any(
                s > 0.38
                and name.endswith(letters)
                and len(name) > 1
                and UNIT_QUANTITY.get(name) == UNIT_QUANTITY.get(letters)
                for name, s in other["optical"].items()
            ):
                return
    return dict(
        unit=letters,
        rect=rect,
        score=float(z["net"].get(letters, 0)),
        direct=float(z["optical"].get(letters, 0)),
        evidence=evidence,
        views=int(z["votes"]),
        wide_scores=[float(q.get(letters, 0)) for _, q in wider],
        count=sum(1 for a, _, _ in options if a == letters),
    )


def verify_mode(image, data, fit, folder, expired):
    """Distinguish a mode label plus A or V from a true SI prefix.

    The decision must have both a complete mode transcription and
    independent evidence for the base glyph at the same location.
    A separated mode alone cannot change an observed prefix.
    """
    info = fit["unit"]
    word = info["unit"]
    if word not in ("mA", "µA", "mV", "kA", "kV") or expired():
        return fit
    wh = np.asarray(image.shape[1::-1])
    base = word[-1]
    box = np.asarray(info["rect"]) * np.tile(wh, 2)
    xy = (box[:2] + box[2:]) / 2
    short = []
    long = []
    for tag in data["tags"] + data["more"]:
        if tag["kind"] != "unit" or tag["total"] < 0.15:
            continue
        u, v = np.array(tag["axes"])
        h = dl._norm(v)
        if h < 3.5:
            continue
        offset = np.array(tag["xy"]) - xy
        if tag["net"].get(word, 0) > 0.54 and dl._norm(offset) < 0.5 * h and dl._norm(u) > 2.16 * h:
            long.append(tag)
        if not (
            0.25 < offset @ dl.direction(u) / h < 1.72 and abs(offset @ dl.direction(v)) < 0.39 * h
        ):
            continue
        if (
            dl._norm(u) < 1.29 * h
            and tag["net"].get(base, 0) > 0.63
            and tag["optical"].get(base, 0) > 0.82
            and tag.get("strip", {}).get(base, 0) > 0.42
        ):
            short.append(tag)
    if len(long) < 2 or not short:
        return fit
    if any(
        np.any(
            np.abs((np.asarray(x["xy"]) - np.asarray(long[0]["xy"])))
            > 0.53 * np.linalg.norm(long[0]["axes"][1])
        )
        for x in long[1:]
    ):
        return fit
    if any(z.get("strip", {}).get(word, 0) > 0.53 for z in long):
        return fit
    from . import mode_legend, face_units

    defs = {"A": ("ADC", "AAC"), "V": ("VDC", "VAC")}
    tags = [dict(xy=np.asarray(t["xy"]), axes=np.asarray(t["axes"])) for t in long + short]
    word_a = mode_legend.read(image, tags, folder, expired)
    word_b = face_units.words(image, tags, folder, expired)
    if expired() or len(word_a) != len(tags) or len(word_b) != len(tags):
        return
    modes = [
        t["word"] for t in word_a[: len(long)] if t and t["score"] > 0.76 and t["word"] in defs[base]
    ]
    if len(modes) < 2 or len(set(modes)) != 1:
        return fit
    if not all(t and t["word"] == modes[0] and t["score"] > 0.6 for t in word_b[: len(long)]):
        return
    for t, one, two in zip(tags[len(long) :], word_a[len(long) :], word_b[len(long) :]):
        if not (
            one
            and two
            and one["word"] == two["word"] == base
            and min(one["score"], two["score"]) > 0.85
        ):
            continue
        rect = face_units.bbox(wh, t)
        if not np.all(np.asarray(rect[2:]) > rect[:2]):
            continue
        return dict(
            fit,
            unit=dict(
                info,
                unit=base,
                rect=rect,
                evidence="separate_mode_and_unit",
                score=one["score"],
                direct=two["score"],
                wide_scores=[a["score"] for a in word_a[: len(long)]],
                views=one["views"],
                mode=modes[0],
                prior=word,
                count=len(modes),
            ),
        )


def marks(d, use_strip=False):
    # Fuse at most one prediction per model and position. Keep secondary
    # candidates, because similar small numerals collide after downsampling.
    span = dl._norm(np.subtract(d["main"]["first"], d["main"]["last"]))
    result = []
    for z in d["tags"]:
        if z["kind"] != "numeral" or z["total"] < 0.23:
            continue
        peers = [
            p
            for p in d["more"]
            if p["kind"] == "numeral"
            and abs(z["at"] - p["at"]) < 0.057
            and dl._norm(np.subtract(p["xy"], z["xy"])) < max(2.4, 0.057 * span)
        ]
        near = min(peers, key=lambda p: dl._norm(np.subtract(p["xy"], z["xy"])), default=None)
        a = [z] + ([near] if near else [])
        parts = [q[k] for q in a for k in ("net", "optical", "direct")]
        if use_strip:
            parts.extend(q.get("strip", {}) for q in a)
        words = {}
        for word in sorted(set().union(*(p.keys() for p in parts))):
            if not NUMBER.fullmatch(word):
                continue
            net, crop, ocr = ([p[k].get(word, 0.0) for p in a] for k in ("net", "optical", "direct"))
            # A crop and its second resampling are not independent checks.
            strength = (
                0.5 * (max(net) + max(crop))
                + 0.26 * max(ocr)
                + 0.14 * (min(net) + min(crop)) * bool(near)
            )
            margin = max(q.get("strip", {}).get(word, 0.0) for q in a) if use_strip else 0.0
            if use_strip and margin > 0.16:
                # The extra strip sees the entire baseline, including space
                # outside the localization. It may corroborate a numeral but
                # is never a substitute for the two geometry observations.
                strength += 0.41 * margin
            if strength < 0.068:
                continue
            count = sum(max(s) > 0.27 for s in (net, crop, ocr)) + int(margin > 0.35)
            words[word] = dict(
                score=float(strength),
                models=count,
                strip=margin,
                face=max(net),
                optical=max(crop),
                direct=max(ocr),
                both_heads=min(net) if near else 0.0,
            )
        if not words:
            continue
        item = dict(
            at=sum(p["at"] for p in a) / len(a),
            xy=np.mean([p["xy"] for p in a], axis=0),
            tick=np.mean([p["tick"] for p in a], axis=0),
            axes=z["axes"],
            views=z["votes"],
            words=words,
            weight=z["total"],
            independent=bool(near),
        )
        if result and abs(item["at"] - result[-1]["at"]) < 0.045:
            if result[-1]["weight"] > item["weight"]:
                continue
            result.pop()
        result.append(item)
    return result


def supported(points, word):
    q = points["words"].get(word)
    return bool(
        q
        and q["score"] >= 0.59
        and q["models"] >= 2
        and (
            max(q["face"], q["optical"]) > 0.42
            or (q.get("strip", 0) > 0.56 and max(q["face"], q["optical"]) > 0.28)
        )
    )


def nearest_number(points, number):
    return max(
        (w for w in points["words"] if abs(float(w) - number) < 1.0e-5),
        key=lambda w: points["words"][w]["score"],
        default=None,
    )


def calibrate(values, t):
    """A complete, regular row of physical tick contacts can join separated
    printed numbers. Use the two nearest contacts for interpolation.
    A clipped start, a skipped label or an irregular partition cannot be
    extrapolated by this routine.
    """
    from itertools import combinations

    selected = [m for m in values if m["weight"] > 0.376 and m["independent"]]
    if len(selected) < 4 or len(selected) > 10:
        return
    ts = np.array([m["at"] for m in selected])
    if not (ts[0] - 0.014 <= t <= ts[-1] + 0.014):
        return
    tick_gap = np.diff(ts)
    interval = np.median(tick_gap)
    regular = min(tick_gap) >= 0.76 * interval and max(tick_gap) <= 1.24 * interval
    # Varying pitch is usable only if all numbers can be read unambiguously.
    # Do not fill gaps across a compressed or omitted starting sector.
    if not regular and (
        min(tick_gap) < 0.062 or np.max(np.abs(np.diff(np.log(tick_gap)))) > math.log(2.2)
    ):
        return
    strong = [(j, float(w)) for j, m in enumerate(selected) for w in m["words"] if supported(m, w)]
    hypotheses = {}
    for (i, v), (j, u) in combinations(strong, 2):
        if i == j or u == v or j - i < 2:
            continue
        step = (u - v) / (j - i)
        seq = [v + step * (k - i) for k in range(len(selected))]
        texts = [nearest_number(m, n) for m, n in zip(selected, seq)]
        agreed = [k for k, (m, w) in enumerate(zip(selected, texts)) if w and supported(m, w)]
        if len(agreed) < max(3, 0.57 * len(seq)) or min(agreed) > 0 or max(agreed) < len(seq) - 1:
            continue
        if any(
            any(
                w != expected and evidence["score"] > 0.8 and evidence["models"] >= 2
                for w, evidence in m["words"].items()
            )
            for m, expected in zip(selected, texts)
        ):
            continue
        if max(np.diff(agreed)) > 3:
            continue
        if not regular:
            if len(agreed) != len(seq):
                continue
            if min(m["words"][w]["score"] for m, w in zip(selected, texts)) < 0.70:
                continue
        left = max(0, min(int(np.searchsorted(ts, t) - 1), len(ts) - 2))
        if not any(x in agreed for x in (left, left + 1)):
            continue
        if not all(any(abs(z - k) <= 1 for z in agreed) for k in (left, left + 1)):
            continue
        alpha = float(np.clip((t - ts[left]) / tick_gap[left], 0, 1))
        estimates = seq[left] + step * alpha
        hypotheses[tuple(round(x, 5) for x in seq)] = dict(
            value=float(estimates),
            units_per_interval=step,
            alpha=alpha,
            method="measured_label_intervals" if regular else "unequal_label_intervals",
            contacts=list(zip(selected, seq, texts)),
            support=agreed,
            near=(left, left + 1),
        )
    if len(hypotheses) == 1:
        return next(iter(hypotheses.values()))


def at_stop(values, a, b):
    """Read an observed terminal numeral only on direct physical contact."""
    if min(abs(a), abs(1 - a)) > 0.023 or min(abs(b), abs(1 - b)) > 0.026:
        return
    end = round(a)
    # A small positive displacement toward the first interval must not
    # disappear just because there is a stop. Permit a little overtravel
    # outside the arc but limit the displacement inside it much more.
    if end != round(b) or max((a - end) * (1 - 2 * end), (b - end) * (1 - 2 * end)) > 0.013:
        return
    plausible = [m for m in values if abs(m["at"] - end) < 0.035]
    if len(plausible) != 1:
        return
    mark = plausible[0]
    word = max(mark["words"], key=lambda w: mark["words"][w]["score"])
    test = mark["words"][word]
    if (
        not supported(mark, word)
        or test["score"] < 0.77
        or test["face"] < 0.66
        or test["optical"] < 0.48
        or test["both_heads"] < 0.43
        or mark["weight"] < 0.42
    ):
        return
    if abs(mark["at"] - a) > 0.029 or abs(mark["at"] - b) > 0.029:
        return
    if any(e["score"] > 0.46 and e["models"] >= 2 and w != word for w, e in mark["words"].items()):
        return
    others = [m for m in values if m is not mark and m["weight"] > 0.36 and m["independent"]]
    if len(others) < 2 or max(abs(m["at"] - end) for m in others) < 0.54:
        return
    # A cropped leading digit may masquerade as an extremely confident
    # terminal 0. A series such as 0, 15, 10, 5, 0 cannot calibrate it.
    series = [float(word)]
    for m in sorted(others, key=lambda x: abs(x["at"] - end)):
        strong = {float(w) for w in m["words"] if supported(m, w)}
        if len(strong) > 1:
            return
        if strong:
            series.append(next(iter(strong)))
    if len(series) > 1 and not (min(np.diff(series)) > 0 or max(np.diff(series)) < 0):
        return
    # The nearest visible neighbour must also be credible. At low
    # resolution a blurred 2, 6 or 8 can look like a closed zero even
    # though the rest of the face is illegible.
    ordered = [mark] + sorted(others, key=lambda m: abs(m["at"] - end))
    pitch = np.diff([m["at"] for m in ordered])
    if len(series) < 3:
        # An isolated 0 on a reversed arc is often a compressed 6.
        # Two marks alone cannot settle the direction when the far
        # end of the scale is missing or the second head missed it.
        if abs(ordered[-1]["at"] - (1 - end)) > 0.062:
            return
        # A plausible-looking terminal alone is weak evidence. Both
        # views must also agree on the next numeral. A disagreement
        # such as '10' vs '100' indicates merged or clipped digits.
        neighbor = ordered[1]["words"]
        leader = max(neighbor, key=lambda w: neighbor[w]["score"])
        detail = neighbor[leader]
        unambiguous = (
            float(leader) != float(word)
            and detail["score"] >= 0.47
            and detail["both_heads"] >= 0.42
            and all(
                float(w) == float(leader) or v["score"] <= 0.68 * detail["score"]
                for w, v in neighbor.items()
            )
        )
        if not unambiguous:
            # A thin '1' can disappear in the local crop. In that case
            # accept a reading at the stop only when a distant printed
            # number corroborates the same step and both face heads
            # support the neighbour. Never infer the stop label itself.
            if len(ordered) < 4 or np.min(abs(pitch)) < 0.72 * np.max(abs(pitch)):
                return
            candidate_steps = set()
            for s, q in neighbor.items():
                delta = float(s) - float(word)
                if (
                    not delta
                    or q["both_heads"] < 0.38
                    or q["score"] < 0.46
                    or q["score"] < 0.76 * detail["score"]
                    or q["models"] < 2
                ):
                    continue
                for j, entry in enumerate(ordered[3:], 3):
                    key = nearest_number(entry, float(word) + j * delta)
                    if key and supported(entry, key) and entry["words"][key]["score"] >= 0.67:
                        candidate_steps.add(delta)
            if len(candidate_steps) != 1:
                return
    if len(ordered) >= 4 and np.min(abs(pitch)) > 0.70 * np.max(abs(pitch)):
        # Uniformly spaced contacts whose readable interior is one
        # progression contradict a truncated terminal (e.g. losing the
        # first digit). Do not extrapolate the missing number.
        verified = []
        for j, item in enumerate(ordered[1:], 1):
            options = {float(w) for w in item["words"] if supported(item, w)}
            if len(options) == 1:
                verified.append((j, options.pop()))
        if len(verified) >= 3:
            ix, labels = np.transpose(verified)
            steps = np.diff(labels) / np.diff(ix)
            if np.allclose(steps, steps[0], rtol=0.006) and not np.isclose(
                float(word), labels[0] - ix[0] * steps[0], rtol=0.001, atol=1e-6
            ):
                return
    adjacent = min(others, key=lambda m: abs(m["at"] - end))
    if abs(adjacent["at"] - end) > 0.4 or not any(
        float(w) != float(word)
        and (s["both_heads"] >= 0.28 or (s["models"] >= 2 and s["score"] >= 0.46))
        for w, s in adjacent["words"].items()
    ):
        return
    neighbors = []
    for n in sorted(others, key=lambda m: abs(m["at"] - end)):
        label = max(n["words"], key=lambda w: n["words"][w]["score"])
        if abs(float(label) - float(word)) < 1.0e-6:
            continue
        e = n["words"][label]
        if e["score"] < 0.42 or max(e["face"], e["optical"]) < 0.38:
            continue
        neighbors.append((n, float(label), label))
    if not neighbors:
        return
    anchor = (mark, float(word), word)
    ref = [neighbors[0], anchor] if end else [anchor, neighbors[0]]
    return dict(
        value=float(word),
        method="printed_terminal_contact",
        alpha=float(end),
        contacts=ref,
        near=(0, 1),
        support=[int(end)],
        terminal=True,
    )


def opposing_contacts(rows):
    """Avoid borrowing an inscription from the other side of a tick.
    Require repeated positions so a lone secondary mark is harmless.
    """
    occupied = []
    conflicts = []
    for j, m in enumerate(rows):
        if m["kind"] != "numeral" or m["total"] < 0.15:
            continue
        v = np.subtract(m["xy"], m["tick"])
        for z in rows[:j]:
            if z["kind"] != "numeral" or z["total"] < 0.15 or abs(m["at"] - z["at"]) > 0.046:
                continue
            u = np.subtract(z["xy"], z["tick"])
            if min(dl._norm(v), dl._norm(u)) < 2:
                continue
            if float(dl.direction(v) @ dl.direction(u)) > -0.75:
                continue
            # Weak secondary lettering still matters when three different
            # graduations each have words on both sides of the same mark.
            gap = dl._norm(np.subtract(m["tick"], z["tick"]))
            if (
                gap < 0.55 * min(dl._norm(v), dl._norm(u))
                and max(m["total"], z["total"]) > 0.38
                and all(abs(x - m["at"]) > 0.105 for x in conflicts)
            ):
                conflicts.append(m["at"])
                if len(conflicts) >= 3:
                    return True
            if min(z["total"], m["total"]) < 0.30:
                continue
            if any(abs(x - m["at"]) > 0.12 for x in occupied):
                return True
            occupied.append(m["at"])
    return False


def solve(data, wh, *, extra=False):
    if not data or not verify_geometry(data):
        return
    if any(opposing_contacts(data[k]) for k in ("tags", "more")):
        return
    unit = written_unit(data, wh)
    if not unit:
        return
    values = marks(data, extra)
    a, b = data["main"]["position"], data["second"]["position"]
    t = 0.5 * (a + b)
    fit = calibrate(values, t)
    contact = at_stop(values, a, b)
    if fit:
        first, last = fit["contacts"][0], fit["contacts"][-1]
        if contact and abs(fit["value"] - contact["value"]) > 0.04 * abs(last[1] - first[1]):
            return
        if contact and fit["method"] == "measured_label_intervals" and min(abs(t), abs(t - 1)) < 0.006:
            # Only snap when the fitted terminal really is the printed stop.
            end = last if t > 0.5 else first
            if abs(end[1] - contact["value"]) < 1e-6 and abs(end[0]["at"] - t) < 0.011:
                fit = dict(fit, value=end[1], alpha=float(t > 0.5))
    else:
        fit = contact
    if not fit and extra:
        fit = local(values, t)
    if fit:
        return dict(fit, unit=unit, position=t)


def publish(d, fit, wh):
    """Keep transcribed numbers and inferred, intervening contacts separate."""
    from .auto_reader import INSTRUMENTS
    from .measurement_units import inspection_result

    def point(x):
        return (np.asarray(x) / wh).tolist()

    r = fit["unit"]
    q = d["main"]
    b = d["second"]
    unit = r["unit"]
    quantity = UNIT_QUANTITY[unit]
    labels = []
    between = []
    for i, (m, n, text) in enumerate(fit["contacts"]):
        if i in fit["support"]:
            item = m["words"][text]
            labels.append(
                dict(
                    label=text,
                    value=float(n),
                    tick=point(m["tick"]),
                    numeral=point(m["xy"]),
                    views=m["views"],
                    ocr_votes=int(item["models"]),
                    position=round(float(m["at"]), 6),
                )
            )
        elif not fit.get("terminal"):
            between.append(dict(tick=point(m["tick"]), value=float(n), basis="intervening_contact"))
    if not labels:
        return
    anchors = [m["value"] for m in labels]
    detail = dict(
        anchors=labels,
        interpolated_contacts=between,
        agreement=len(labels),
        independent_head_agrees=True,
        visible_shaft_start=point(q["start"]),
        shaft_support=min(g["debug"]["shaft"] for g in (q, b)),
        shaft_contrast=min(g["debug"]["contrast"] for g in (q, b)),
        shaft_ink=d["ink"],
        other_ink=d["other_ink"],
        sweep_deg=q["sweep"],
        tip_position=fit["position"],
        second_position=b["position"],
        second_contact=point(b["tip"]),
    )
    if fit.get("series_evidence"):
        detail["series_evidence"] = fit["series_evidence"]
        detail["joint_label_sequence"] = True
    ridge = fit.get("ridge") or {}
    if ridge:
        detail["shaft_ridge"] = dict(
            original_tip=point(q["tip"]),
            original_position=ridge["original_position"],
            shift_px=ridge["shift_px"],
            median_error_px=ridge["median_error_px"],
            samples=ridge["samples"],
        )
    if fit.get("terminal"):
        detail.update(observed_stop=dict(number=anchors[0], tick=labels[0]["tick"]))
    else:
        detail.update(
            near_values=[float(fit["contacts"][i][1]) for i in fit["near"]],
            units_per_interval=float(fit["units_per_interval"]),
        )
    amount = round(float(fit["value"]), 6)
    p = dict(
        kind="pointer",
        status="candidate",
        read_path="small_dial_contact",
        value=amount,
        printed_value=amount,
        unit=unit,
        multiplier=1.0,
        alarm=None,
        confidence=None,
        acceptance_passed=False,
        confidence_calibrated=False,
        estimate_only=True,
        experimental=True,
        reading_basis="with_unit",
        quantity=quantity,
        instrument_type=INSTRUMENTS[quantity],
        bbox=d["box"],
        proposal_bbox=d["box"],
        object_detection="individual_dial",
        unit_bbox=r["rect"],
        unit_evidence=r["evidence"],
        unit_checks=dict(
            face=r["score"],
            glyph=r["direct"],
            views=r["views"],
            verified_patches=r["count"],
            wide_scores=r["wide_scores"],
        ),
        pivot_xy_normalized=point(ridge.get("pivot", q["origin"])),
        tip_xy_normalized=point(ridge.get("corrected_tip", q["tip"])),
        geometry_method=fit["method"],
        graduation_evidence=detail,
        anchor_values=anchors,
    )
    if r.get("mode"):
        p["unit_checks"].update(mode_caption=r["mode"], prior_unit_candidate=r["prior"])
    if r.get("prefix_checks"):
        p["unit_checks"].update(prefix_checks=r["prefix_checks"], prior_unit_candidate=r["prior"])
    if not fit.get("terminal"):
        p.update(
            observed_scale_interval=sorted((anchors[0], anchors[-1])), angular_fraction=fit["alpha"]
        )
    return inspection_result(p)


def review(reader, image, box, *, unresolved=None):
    """Additional pass on unsuccessful, small, individually detected panels."""
    from . import field_review as fr, side_terminals
    from .measurement_units import live_reading

    expired = reader._over_budget
    if reader.optical_dial is None or expired():
        return
    folder = reader.root / "models"
    wh = image.shape[1::-1]
    data = collect(image, box, folder, reader.device, reader.optical_dial.numeral, expired)
    if not data or expired():
        return
    if not verify_geometry(data):
        return
    check = folder / STRIP
    if check.is_file():
        seq = data["tags"] + data["more"]
        readings = recheck_letters(dl.load(check, "cpu"), image, seq)
        for z, p in zip(seq, readings):
            z["strip"] = p
        if expired():
            return
    used_strip = False
    fit = solve(data, wh)
    if not fit and check.is_file():
        used_strip = True
        fit = solve(data, wh, extra=True)
    if not fit and check.is_file() and not expired():
        from . import obscured_label

        weight = folder / obscured_label.WEIGHT
        if weight.is_file() and obscured_label.paired_detections(data, wh):
            evidence = obscured_label.observe(dl.load(weight, "cpu"), image, seq, expired)
            if expired():
                return
            fit = obscured_label.resolve(data, wh, evidence)
            if (not fit and evidence and not expired()
                    and not any(opposing_contacts(data[key]) for key in ("tags", "more"))):
                from .partial_arc import verified_span

                row = obscured_label.observed_row(data, evidence)
                fit = verified_span(data, row, written_unit(data, wh))
    if fit and fit.get("terminal"):
        from .arc_contact import stop_proof

        if not stop_proof(data, fit, marks(data, used_strip)):
            fit = None
    if not fit:
        if unresolved is not None and not expired():
            from . import hidden_stop

            note = hidden_stop.observation(data, wh)
            if note:
                unresolved.append(note)
        return
    from . import mini_optics

    fit = verify_mode(image, data, fit, folder, expired)
    fit = mini_optics.check(image, data, fit, folder, expired)
    if fit and not expired():
        fit = mini_optics.recenter(image, data, fit)
    if not fit or expired():
        return
    p = publish(data, fit, wh)
    if not p or expired():
        return
    labels = p["graduation_evidence"]["anchors"]
    full = (
        len(labels) > 2
        and abs(labels[0]["position"]) < 0.042
        and abs(labels[-1]["position"] - 1) < 0.042
    )
    if full and (folder / fr.CONTACT).is_file() and (folder / fr.RANGES).is_file():
        p = fr.binding.apply_binding_posts(
            fr.landmarks.load(folder / fr.CONTACT, reader.device),
            fr.lettering.detector(folder / fr.RANGES, reader.device),
            reader.device,
            image,
            p,
            expired,
        )
        if expired() or not live_reading(p):
            return
        p = side_terminals.review(reader, image, p)
    elif p["value"] and any(
        side_terminals.wired(image, line) for line in side_terminals.banks(image, p)
    ):
        # With no trustworthy span a connected bank cannot be interpreted.
        return
    if live_reading(p) and not expired():
        return p


def strong_measurement(p):
    g = p.get("graduation_evidence") or {}
    return (
        p.get("read_path") == "small_dial_contact"
        and not g.get("joint_label_sequence")
        and g.get("independent_head_agrees")
        and len(g.get("anchors", ())) >= 4
        and g.get("agreement", 0) >= 4
        and g.get("shaft_support", 0) > 0.90
        and g.get("shaft_contrast", 0) >= 9.0
        and (g.get("shaft_ink") or {}).get("connected", 0) > 0.80
        and (g.get("other_ink") or {}).get("connected", 0) > 0.80
        and abs(g["tip_position"] - g["second_position"]) < 0.018
        and not any(p.get(k) for k in ("active_range", "terminal_range", "unit_conflict"))
    )


STRIP = "imprint_strip.torchscript"


def fixed_chips(gray, z):
    """Do not use the predicted horizontal extent as the width of the word.
    Inspect both sides even if only one digit has been localized.
    """
    uv = np.asarray(z["axes"], float)
    xy = np.asarray(z["xy"], float)
    width, height = np.linalg.norm(uv, axis=1)
    if min(width, height) < 1.20 or height < 2.20 or width > 3.9 * height:
        return
    normal = dl.direction(uv[0])
    if normal[0] * uv[1, 1] - normal[1] * uv[1, 0] < 0.58 * height:
        return
    n = dl.ortho(normal)
    for scale, turn, shift in (
        (1.0, 0.0, 0.0),
        (0.89, 0.0, 0.0),
        (1.17, 0.0, 0.0),
        (1.04, 0.14, -0.038),
        (1.04, -0.14, 0.038),
        (1.02, 0.0, -0.13),
        (1.02, 0.0, 0.13),
    ):
        axis = normal * math.cos(turn) + n * math.sin(turn)
        ux = axis * 4.50 * scale * height
        uy = dl.ortho(axis) * 1.67 * scale * height
        mid = xy + height * shift * axis
        mat = np.column_stack([ux / 88, uy / 32, mid - 0.5 * (ux + uy)])
        patch = cv2.warpAffine(
            gray,
            mat,
            (88, 32),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if np.ptp(patch) > 12:
            yield patch


def recheck_letters(net, image, seq):
    import torch

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    results = [Counter() for _ in seq]
    batches = []
    indices = []
    for i, t in enumerate(seq):
        for a in fixed_chips(gray, t):
            batches.append(a)
            indices.append(i)
    if not indices:
        return results
    with torch.inference_mode():
        for j in range(0, len(indices), 80):
            x = torch.from_numpy(np.stack(batches[j : j + 80])).float()[:, None] / 255.0
            k, s, n = net(x)
            k = k.softmax(1).numpy()
            s = s.softmax(2).numpy()
            n = n.softmax(1).numpy()
            for idx, lab, chars, size in zip(indices[j:], k, s, n):
                if lab[1] > 0.38:
                    text = "".join(dl.ALPHABET[i] for i in chars.argmax(1)).rstrip("_")
                    if NUMBER.fullmatch(text):
                        confidence = lab[1] * chars.max(1).min() * math.sqrt(float(size[len(text)]))
                        results[idx][text] += float(confidence) / 7
                for i in np.where(lab[2:] > 0.20)[0]:
                    results[idx][dl.WORDS[i]] += float(lab[i + 2]) / 7
    return results


def local(values, t):
    """Read between observed neighbours without extending the scale.
    Guard an unobserved or illegible starting sector with a third printed
    tick, including on scales whose division width changes along the arc.
    """
    row = [m for m in values if m["independent"] and m["weight"] > 0.39]
    if len(row) < 3:
        return
    ticks = np.array([m["at"] for m in row])
    pos = int(np.searchsorted(ticks, t))
    if not 1 <= pos < len(row):
        return
    gap = np.diff(ticks)
    if np.min(gap) < 0.06 or gap[pos - 1] > 0.41:
        return
    obs = []
    for i, m in enumerate(row):
        w = max(m["words"], key=lambda k: m["words"][k]["score"])
        q = m["words"][w]
        if not supported(m, w) or q["score"] < 0.83:
            continue
        if any(float(u) != float(w) and p["score"] >= 0.53 for u, p in m["words"].items()):
            return
        if q.get("strip", 0) < 0.33 and q["both_heads"] < 0.49:
            continue
        obs.append((i, m, float(w), w))
    if len(obs) < 3:
        return
    selected = [i for i, *_ in obs]
    if pos - 1 not in selected or pos not in selected:
        return
    vals = np.array([n for _, _, n, _ in obs])
    step = np.diff(vals) / np.diff(selected)
    if min(abs(step)) < 1e-5 or not np.allclose(step, step[0], rtol=0.005):
        return
    if not any(i in (pos - 2, pos + 1) for i in selected):
        return
    if max(np.diff(selected)) > 3:
        return
    for i, x in enumerate(row):
        # In a partially read run do not interpolate across the position
        # where a different, equally clear inscription is visible.
        if i in selected:
            continue
        n = vals[0] + (i - selected[0]) * step[0]
        if any(
            abs(float(u) - n) > 1e-5 and e["score"] > 0.90 and e["models"] >= 2
            for u, e in x["words"].items()
        ):
            return
    j = selected.index(pos)
    alpha = float((t - ticks[pos - 1]) / gap[pos - 1])
    result = float(vals[j - 1] + (vals[j] - vals[j - 1]) * alpha)
    return dict(
        value=result,
        method="observed_local_pair",
        alpha=alpha,
        near=(j - 1, j),
        contacts=[(m, n, w) for _, m, n, w in obs],
        support=list(range(len(obs))),
        units_per_interval=float(step[0]),
    )
