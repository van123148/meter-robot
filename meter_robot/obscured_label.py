"""Local crop evidence for small, faint or partially covered dial numerals.

The optical head gets neither a meter range nor the angular position.
A decoded digit is never sufficient on its own to set a reading.
"""

from collections import Counter
from itertools import combinations
import math

import cv2
import numpy as np

from . import dial_landmarks as dl

WEIGHT = "obscured_label.torchscript"


def chips(gray, tag):
    ux, uy = np.array(tag["axes"], float)
    pt = np.array(tag["xy"], float)
    u, v = np.linalg.norm([ux, uy], axis=1)
    if (
        not np.isfinite([ux, uy, pt]).all()
        or min(u, v) < 1.55
        or v < 2.55
        or not 0.25 < u / v < 3.6
        or ux[0] * uy[1] - ux[1] * uy[0] < 0.62 * u * v
    ):
        return
    for dx, dy, scale_x, scale_y, tilt in (
        (0.0, 0.0, 1.0, 1.0, 0.0),
        (0.0, 0.0, 1.12, 1.06, 0.0),
        (0.0, 0.0, 0.89, 0.94, 0.0),
        (0.043, 0.06, 1.0, 1.0, -0.085),
        (-0.043, -0.06, 1.0, 1.0, 0.085),
        (-0.038, 0.05, 1.06, 1.0, -0.04),
        (0.038, -0.05, 0.96, 1.0, 0.04),
        (0.0, 0.0, 1.02, 0.89, 0.0),
    ):
        a = (ux * math.cos(tilt) + uy * math.sin(tilt) * u / v) * scale_x
        b = (uy * math.cos(tilt) - ux * math.sin(tilt) * v / u) * scale_y
        aspect = u * scale_x / (v * scale_y)
        a *= max(1.95, 1.78 / aspect)
        b *= 1.91
        pos = pt + dx * ux + dy * uy
        mat = np.column_stack([a / 64.0, b / 36.0, pos - 0.5 * (a + b)])
        crop = cv2.warpAffine(
            gray,
            mat,
            (64, 36),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if np.ptp(crop) >= 8:
            yield crop, aspect


def observe(net, image, tags, expired):
    """Report full tokens and agreement for auxiliary sign and point heads."""
    import torch
    from .mini_dial import NUMBER

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    x = []
    r = []
    offsets = [0]
    for tag in tags:
        if expired():
            return []
        if tag["kind"] == "numeral":
            for chip, aspect in chips(gray, tag):
                x.append(chip)
                r.append(aspect)
        offsets.append(len(x))
    if not x:
        return [None] * len(tags)
    heads = []
    with torch.inference_mode():
        for j in range(0, len(x), 80):
            if expired():
                return []
            pix = torch.from_numpy(np.stack(x[j : j + 80])).float()[:, None] / 255.0
            ratio = torch.from_numpy(np.float32(r[j : j + 80]))[:, None]
            raw, length, attributes = net(pix, ratio)
            heads.append(
                [raw.softmax(-1).numpy(), length.softmax(-1).numpy(), attributes.sigmoid().numpy()]
            )
    prob, size, attr = (np.concatenate(batch) for batch in zip(*heads))
    ix = prob.argmax(-1)
    out = []
    for i, j in zip(offsets, offsets[1:]):
        if j - i < 5:
            out.append(None)
            continue
        counts = Counter()
        for idx, letters in enumerate(ix[i:j], i):
            text = "".join(dl.ALPHABET[v] for v in letters).rstrip("_")
            if not NUMBER.fullmatch(text):
                continue
            if len(text) != size[idx].argmax() or size[idx, len(text)] < 0.54:
                continue
            if max(abs(attr[idx, k] - float(c in text)) for k, c in enumerate((".", "-"))) > 0.52:
                continue
            counts[text] += 1
        if not counts:
            out.append(None)
            continue

        def rank(text):
            ids = [dl.ALPHABET.index(c) for c in text.ljust(5, "_")]
            mean = prob[i:j].mean(0)
            confidences = mean[np.arange(5), ids]
            support = float(size[i:j, len(text)].mean())
            return float(confidences.min() * math.sqrt(support))

        word = max(counts, key=lambda s: counts[s] + rank(s))
        out.append(
            dict(
                word=word,
                score=round(rank(word), 5),
                hits=counts[word],
                views=j - i,
                point=round(float(attr[i:j, 0].mean()), 4),
                minus=round(float(attr[i:j, 1].mean()), 4),
                obstruction=round(float(attr[i:j, 2].mean()), 4),
                length=round(float(size[i:j, len(word)].mean()), 4),
            )
        )
    return out


def paired_detections(data, wh):
    from . import mini_dial as md

    if not data or not md.verify_geometry(data):
        return
    if any(md.opposing_contacts(data[x]) for x in ("tags", "more")):
        return
    a, b = data["main"], data["second"]
    if abs(a["position"] - b["position"]) > 0.019:
        return
    if min(t["debug"]["shaft"] for t in (a, b)) < 0.88:
        return
    if any(data[key]["connected"] < 0.80 for key in ("ink", "other_ink")):
        return
    u = md.written_unit(data, wh)
    if not u or min(u["score"], u["direct"]) < 0.81:
        return
    if u["wide_scores"] and max(u["wide_scores"]) < 0.43:
        return
    return u


def observed_row(d, raw):
    """Associate readings by measured position, never by the transcribed number."""
    from . import mini_dial as md

    row = []
    tags = d["tags"] + d["more"]
    if len(raw) != len(tags):
        return []
    index = {id(z): r for z, r in zip(tags, raw)}
    for m in md.marks(d, True):
        if not m["independent"] or m["weight"] < 0.36:
            continue
        pair = []
        for view in (d["tags"], d["more"]):
            located = [
                (np.linalg.norm(m["xy"] - t["xy"]), i, t)
                for i, t in enumerate(view)
                if t["kind"] == "numeral" and t["total"] >= 0.26 and abs(t["at"] - m["at"]) < 0.04
            ]
            if not located:
                break
            dist, _, v = min(located)
            if dist > max(1.7, 0.35 * np.linalg.norm(v["axes"][1])):
                break
            pair.append(v)
        if len(pair) != 2:
            continue
        heads = [index[id(t)] for t in pair]
        items = []
        raw_words = set(m["words"])
        for t in pair:
            raw_words.update(t.get("strip", {}))
        for x in heads:
            if x:
                raw_words.add(x["word"])
        for word in sorted(raw_words):
            if not md.NUMBER.fullmatch(word):
                continue
            old = m["words"].get(word, {})
            face, optical, direct, strip = (
                [t.get(ch, {}).get(word, 0) for t in pair]
                for ch in ("net", "optical", "direct", "strip")
            )
            crop = [
                (
                    t["score"]
                    if t
                    and t["word"] == word
                    and t["hits"] >= 0.55 * t["views"]
                    and t["length"] >= 0.52
                    and t["obstruction"] < 0.32
                    and float("." in word) - 0.32 < t["point"] < float("." in word) + 0.32
                    and float("-" in word) - 0.32 < t["minus"] < float("-" in word) + 0.32
                    else 0.0
                )
                for t in heads
            ]
            votes = [max(v) for v in (face, optical, direct, strip, crop)]
            maximum = max(votes)
            if maximum < 0.18:
                continue
            hits = sum(v >= 0.19 for v in votes)
            both = max(min(v) for v in (face, optical, direct, strip, crop))
            repeated_strip = (
                min(strip) > 0.19
                and max(strip) > 0.21
                and max(strip) >= 0.75 * max(max(t.get("strip", {}).values(), default=0) for t in pair)
            )
            repeated_new = min(crop) > 0.245 and max(crop) > 0.30 and max(strip) > 0.09
            reliable = (hits >= 2 and maximum > 0.41 and sum(votes) > 0.69) or (
                max(face) > 0.72 and min(face) > 0.35
            )
            strong = hits >= 3 and maximum > 0.64 and sum(votes) > 1.60
            supported = (
                reliable
                or (hits >= 2 and maximum > 0.29)
                or repeated_strip
                or repeated_new
                or both > 0.45
            )
            if not supported:
                continue
            q = dict(
                old,
                models=hits,
                face=max(face),
                both_heads=min(face),
                strip=max(strip),
                optical=max(optical),
                direct=max(direct),
                extra=max(crop),
                score=sum(votes),
            )
            items.append((word, q, reliable, strong, repeated_strip or repeated_new or both > 0.29))
        m["options"] = items
        row.append(m)
    return row


def consistent_scale(row, t):
    """Solve only when the left and right numbers appear as image candidates.

    The lattice requires two different observed seeds and separate confirmation
    by a third legible mark. The rest of the row can corroborate weak text, but
    an absent terminal, missing neighbour or contradictory sign bars the fit.
    """
    if not 4 <= len(row) <= 9:
        return
    ts = np.array([m["at"] for m in row])
    dist = np.diff(ts)
    if min(dist) < 0.075 or min(dist) < 0.77 * max(dist):
        return
    if ts[0] > 0.043 or ts[-1] < 0.957 or not ts[0] < t < ts[-1]:
        return
    if abs(
        np.polyval(np.polyfit(np.arange(len(row)), ts, 1), np.arange(len(row))) - ts
    ).max() > 0.13 * np.median(dist):
        return
    pos = int(np.searchsorted(ts, t))
    pairs = [
        (i, float(w)) for i, m in enumerate(row) for w, q, rel, strong, repeated in m["options"] if rel
    ]
    candidates = {}
    for (i, u), (j, v) in combinations(pairs, 2):
        if i == j or u == v:
            continue
        delta = (v - u) / (j - i)
        seq = [u + delta * (k - i) for k in range(len(row))]
        verified = []
        contacts = []
        clear = []
        solid = []
        repeats = []
        support = []
        for k, (m, val) in enumerate(zip(row, seq)):
            matches = [x for x in m["options"] if abs(float(x[0]) - val) < 1e-6]
            if any(
                abs(float(w) - val) > 1e-6 and (s or e["score"] > 1.65 or (e["extra"] > 0.78 and r))
                for w, e, r, s, rp in m["options"]
            ):
                break
            if not matches:
                contacts.append((m, val, None))
                continue
            word, q, rel, strong, repeated = max(matches, key=lambda z: z[1]["score"])
            if any(
                abs(float(w) - val) > 1e-6
                and r
                and e["score"] > max(1.13, 1.44 * q["score"])
                and (
                    not repeated
                    or e["score"] > 1.50
                    or e["extra"] > 0.58
                    or e["both_heads"] > 0.36
                    or (e["models"] > 2 and max(e["face"], e["optical"]) > 0.54)
                    or ("." in w or "-" in w)
                    or len(w) != len(word)
                )
                for w, e, r, s, rp in m["options"]
            ):
                break
            if q["models"] < 2 and not repeated:
                break
            if strong:
                solid.append(k)
            if rel:
                clear.append(k)
            if repeated:
                repeats.append(k)
            contacts.append((dict(m, words={**m["words"], word: q}), val, word))
            verified.append(k)
            support.append(
                dict(
                    text=word,
                    position=k,
                    readers=q["models"],
                    new_crop=round(q["extra"], 4),
                    reliable=bool(rel),
                    repeated=bool(repeated),
                )
            )
        if len(contacts) != len(row):
            continue
        if len(verified) < max(4, len(row) - 1) or len(clear) < 3 or not solid:
            continue
        if max(verified) < len(row) - 1 or min(verified) > 0:
            continue
        if any(k not in verified for k in (pos - 1, pos)):
            continue
        if any(k not in clear and k not in repeats for k in (pos - 1, pos)):
            continue
        if not any(k in clear for k in (pos - 1, pos)):
            if (
                len(repeats) < 4
                or len(verified) < 5
                or len(clear) < 3
                or not any(
                    contacts[k][0]["words"][contacts[k][2]]["extra"] > 0.28 for k in (pos - 1, pos)
                )
                or not any(
                    contacts[k][0]["words"][contacts[k][2]]["strip"] > 0.20 for k in (pos - 1, pos)
                )
            ):
                continue
        if not any(e["new_crop"] > 0.26 for e in support):
            continue
        if len(clear) < 4 and len(repeats) < 3:
            continue
        alpha = float((t - ts[pos - 1]) / dist[pos - 1])
        result = seq[pos - 1] + delta * alpha
        key = tuple(round(x, 6) for x in seq)
        candidates[key] = dict(
            value=float(result),
            method="verified_regular_label_sequence",
            alpha=alpha,
            contacts=contacts,
            support=verified,
            near=(pos - 1, pos),
            units_per_interval=float(delta),
            series_evidence=support,
        )
    if len(candidates) == 1:
        return next(iter(candidates.values()))


def resolve(d, wh, raw):
    u = paired_detections(d, wh)
    if not u:
        return
    t = 0.5 * (d["main"]["position"] + d["second"]["position"])
    row = observed_row(d, raw)
    fit = consistent_scale(row, t)
    if fit:
        return dict(fit, unit=u, position=t)
