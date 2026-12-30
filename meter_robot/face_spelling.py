"""Attach a unit only to a localized face and only after reading the full printed legend."""

import math
from collections import Counter

import cv2
import numpy as np

from .measurement_units import UNIT_QUANTITY
from .unit_spelling import LABELS, card, clusters, detect, verify


def face(image, box, rotation=0.0):
    h, w = image.shape[:2]
    l, t, r, b = np.array(box) * [w, h, w, h]
    if min(r - l, b - t) < 38 or not (-360 < rotation < 360):
        return
    size = max(r - l, b - t)
    factor = min(1.0, 768.0 / (1.1 * size))
    dx = round((r - l + 0.09 * size) * factor)
    dy = round((b - t + 0.09 * size) * factor)
    if dx < 24 or dy < 24:
        return
    if abs(math.sin(math.radians(rotation))) > 0.72:
        dx, dy = dy, dx
    xy = ((l + r) / 2, (t + b) / 2)
    mat = cv2.getRotationMatrix2D(xy, rotation, factor)
    mat[:, 2] += [dx / 2 - xy[0], dy / 2 - xy[1]]
    dst = cv2.warpAffine(image, mat, (dx, dy), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY), cv2.invertAffineTransform(mat)


def face_candidates(
    net, check, image, box, expired=lambda: False, device="cpu", rotation=0.0, overlays=None
):
    out = face(image, box, rotation)
    if out is None:
        return []
    plane, inv = out
    height, width = plane.shape
    extent = max(width, height)
    eq = cv2.createCLAHE(clipLimit=3.2, tileGridSize=(6, 6)).apply(plane)
    obs = []
    cards = []
    rows = []
    for i, (inp, scales) in enumerate([(plane, [220, 294, 382, 512, 674]), (eq, [250, 330, 448, 590])]):
        if expired():
            return []
        for q in detect(net, inp, [s / extent for s in scales], expired, device):
            if UNIT_QUANTITY.get(q["label"]) not in (
                "current",
                "voltage",
                "pressure",
                "temperature",
                "frequency",
            ):
                continue
            if not 0.015 < q["h"] / extent < 0.335 or q["w"] > 0.67 * extent:
                continue
            if abs(q["cx"] / width - 0.5) > 0.46 or abs(q["cy"] / height - 0.5) > 0.46:
                continue
            obs.append(dict(q, view=i))
    if expired():
        return []
    for group in clusters(obs):
        if len(group) < 2 or len(rows) >= 24:
            continue
        votes = Counter(k["label"] for k in group)
        label, n = votes.most_common(1)[0]
        agree = [e for e in group if e["label"] == label]
        score = max(e["heat"] * e["prob"] for e in agree)
        if n < 2 or score < 0.36:
            continue
        support = len({(q["view"], q["level"]) for q in agree})
        x, y, w, h = np.median([[q[k] for k in ("cx", "cy", "w", "h")] for q in agree], 0)
        if h < 4.0:
            continue
        corners = np.array([[x + i * w, y + j * h] for i in (-0.5, 0.5) for j in (-0.5, 0.5)])
        clip = (corners @ inv[:, :2].T + inv[:, 2]) / image.shape[1::-1]
        bounds = np.clip(np.r_[clip.min(0), clip.max(0)], 0, 1).tolist()
        if min(bounds[2] - bounds[0], bounds[3] - bounds[1]) <= 0:
            continue
        rows.append(
            dict(
                label=label,
                box=bounds,
                votes=dict(votes),
                conf=score,
                support=support,
                cx=float(x / width),
                cy=float(y / height),
                rh=float(h / extent),
                aspect=float(w / h),
            )
        )
        for layer, pixels in ((plane, 23), (plane, 30), (eq, 24), (eq, 29)):
            cards.append(card(layer, x, y, h, pixels))
        if overlays is not None:
            overlays.append((rows[-1], cards[-3]))
    if not rows or expired():
        return []
    probs = verify(check, cards, device)
    for item, probs in zip(rows, np.split(probs, len(rows))):
        vals = probs.mean(0)
        i = int(vals.argmax())
        item.update(
            verify=(LABELS + ("-",))[i],
            vc=float(vals[i]),
            agree=int(np.sum(probs.argmax(1) == i)),
            spelling=float(vals[LABELS.index(item["label"])]),
        )
    return rows


def scene_words(views, image):
    from .dial_landmarks import blend, group, summarize

    out = []
    if not views:
        return out
    for g in group(views, "unit", 0.056, 0.19):
        if len(g) < 2:
            continue
        a, _, _, total = summarize(g)
        if not a:
            continue
        label, weight = a.most_common(1)[0]
        pos = blend(g, "xy") / image.shape[1::-1]
        out.append(dict(label=label, loc=pos.tolist(), score=weight / total, support=total / len(views)))
    return out


def same_word(row, token):
    l, t, r, b = row["box"]
    x, y = token["loc"]
    h = b - t
    w = r - l
    return (
        l - 0.35 * w < x < r + 0.35 * w
        and t - 0.55 * h < y < b + 0.55 * h
        and token["label"] == row["label"]
        and token["score"] > 0.72
        and token["support"] > 0.32
    )


def rank_words(rows, scene, prior, aligned=()):
    chosen = []
    for e in rows:
        label = e["label"]
        conf = e["conf"]
        count = e["support"]
        spell = e["spelling"]
        measured = UNIT_QUANTITY.get(label)
        if min(e["box"][:2]) < 0.005 or max(e["box"][2:]) > 0.995:
            continue
        if (
            prior.get("observed_unit") == label
            and prior.get("instrument_type_source") == "printed_legend"
            and e["verify"] == label
            and count >= 4
            and conf > 0.43
            and spell > 0.4
            and measured == "pressure"
        ):
            chosen.append(dict(e, rank=0.62, landmark=False))
        if e["verify"] != label or e["agree"] < 2 or e["rh"] < 0.019 or spell < 0.64:
            continue
        if any(
            u != label and UNIT_QUANTITY.get(u) == measured and v >= max(2, count * 0.37)
            for u, v in e["votes"].items()
        ):
            continue
        if count < 2 or conf < 0.58:
            continue
        detected = any(same_word(e, w) for w in scene)
        supported = prior.get("observed_unit") == label or detected
        if not supported and (count < 3 or conf < 0.72 or spell < 0.88 or e["rh"] < 0.027):
            continue
        if count == 2 and (spell < 0.89 or conf < 0.81):
            continue
        rank = conf * (0.35 + 0.65 * spell) * (0.58 + 0.42 * min(1.0, count / 6)) * (1.0 + 0.19 * detected)
        chosen.append(dict(e, rank=rank, landmark=detected))
    for item in aligned:
        word = item["verify"]
        if word == "-" or UNIT_QUANTITY.get(word) not in (
            "current",
            "voltage",
            "pressure",
            "temperature",
            "frequency",
        ):
            continue
        if item["agree"] < 3 or item["vc"] < 0.6:
            continue
        if item["label"] == word and item["det"] > 0.41 and item["score"] > 0.81 and item["support"] >= 3:
            rank = 0.59 + 0.26 * item["spelling"] + 0.13 * item["det"]
            chosen.append(dict(item, conf=item["det"], rank=rank, landmark=True))
        elif item["vc"] > 0.81 and item["aspect"] > 1.85 and item["support"] >= 3:
            # Long words such as VOLTS are outside the landmark head's alphabet.
            # Require a separate, spatially overlapping detection for this case.
            l, t, r, b = item["box"]
            for other in rows:
                x, y, a, h = other["box"]
                if not (l < (x + a) / 2 < r and t < (y + h) / 2 < b):
                    continue
                if other["label"] != word or other["support"] < 3 or other["conf"] < 0.50:
                    continue
                merged = dict(other, spelling=item["vc"], agree=item["agree"], rank=0.75, landmark=True)
                chosen.append(merged)
    chosen.sort(key=lambda e: -e["rank"])
    if chosen and all(
        e["label"] == chosen[0]["label"] or e["rank"] < chosen[0]["rank"] * 0.66 for e in chosen[1:]
    ):
        return chosen[0]


def aligned_words(check, views, image, device="cpu", expired=lambda: False, inspect=None):
    """Verify a tilted printed legend in its own affine frame with extra left margin."""
    from .dial_landmarks import blend, group, summarize

    if not views:
        return []
    records = []
    cards = []
    for g in group(views, "unit", 0.055, 0.18)[:4]:
        raw, _, _, total = summarize(g)
        if not raw or len(g) < 2 or total < 0.205 * len(views):
            continue
        pos, axes = blend(g, "xy"), blend(g, "axes")
        u, v = axes
        w, h = np.linalg.norm(u), np.linalg.norm(v)
        if min(w, h) < 4.0 or w / h > 8.0 or u[0] * v[1] - u[1] * v[0] < 0.54 * w * h:
            continue
        name, wt = raw.most_common(1)[0]
        corners = (
            pos + np.array([[dx, dy] for dx in (-0.5, 0.5) for dy in (-0.5, 0.5)]) @ axes
        ) / image.shape[1::-1]
        rect = np.clip(np.r_[corners.min(0), corners.max(0)], 0, 1)
        if min(rect[2] - rect[0], rect[3] - rect[1]) <= 0:
            continue
        records.append(
            dict(
                label=name,
                score=wt / total,
                det=total / len(views),
                support=len(g),
                box=rect.tolist(),
                aspect=float(w / h),
                slope=math.degrees(math.atan2(u[1], u[0])),
            )
        )
        for pixels in (22.0, 29.0, 18.0):
            if expired():
                return []
            unit = np.column_stack([u * (h / w), v]) / pixels
            matrix = np.column_stack([unit, pos - unit @ [81, 31.5]])
            tile = cv2.warpAffine(
                image,
                matrix,
                (144, 64),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            a = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
            lo, hi = np.percentile(a, (4, 96))
            eq = np.uint8(np.clip((np.float32(a) - lo) * 235 / max(26.0, hi - lo) + 10, 0, 255))
            cards.extend([a, eq])
            if inspect is not None and pixels == 22.0:
                inspect.append((records[-1], eq))
    if cards and not expired():
        groups = verify(check, cards, device)
        for r, values in zip(records, np.split(groups, len(records))):
            avg = values.mean(0)
            j = int(avg.argmax())
            r.update(
                verify=(LABELS + ("-",))[j],
                vc=float(avg.max()),
                spelling=float(avg[LABELS.index(r["label"])]),
                agree=int((values.argmax(1) == j).sum()),
            )
        return records
    return []


def spelled_units(ocr, views, image, rows, expired=lambda: False):
    """Look for complete written units. A bare V inside a manufacturer name is insufficient."""
    import re

    from .dial_landmarks import axes_read, blend, group

    aliases = {
        "VOLT": "V",
        "VOLTS": "V",
        "KILOVOLT": "kV",
        "KILOVOLTS": "kV",
        "MILLIVOLTS": "mV",
        "AMPS": "A",
        "AMPERE": "A",
        "AMPERES": "A",
        "MILLIAMPERES": "mA",
        "MILLIAMPS": "mA",
        "MICROAMPERES": "µA",
        "BAR": "bar",
        "MBAR": "mbar",
        "PSI": "psi",
    }
    if not views:
        return []
    out = []
    for g in group(views, "unit", 0.056, 0.18)[:3]:
        if expired():
            return []
        if len(g) < 2 or sum(x["heat"] for x in g) < 0.20 * len(views):
            continue
        pos = blend(g, "xy")
        axes = blend(g, "axes")
        u, v = axes
        if np.linalg.norm(u) < 1.38 * np.linalg.norm(v):
            continue
        a = pos / image.shape[1::-1]
        near = [
            e
            for e in rows
            if e["box"][0] < a[0] < e["box"][2]
            and e["box"][1] < a[1] < e["box"][3]
            and e["support"] >= 3
            and e["conf"] > 0.47
        ]
        if not near:
            continue
        labels = []
        for margin in ((1.12, 1.30), (1.34, 1.58)):
            if expired():
                return []
            patch = axes_read(image, dict(xy=pos, axes=axes), margin)
            if patch is None:
                continue
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            if np.median(gray) < 106:
                gray = 255 - gray
            lo, hi = np.percentile(gray, (2, 95))
            if hi - lo < 12.0:
                continue
            gray = np.uint8(np.clip((gray.astype("f") - lo) * 255 / max(16.0, hi - lo), 0, 255))
            vals = ocr.recognize(gray, detail=1, paragraph=False)
            if len(vals) != 1:
                continue
            text = re.sub(r"[^A-Z]", "", vals[0][1].upper())
            text = re.sub(r"^(?:AC|DC)", "", text)
            confidence = float(vals[0][2])
            labels.append((text, confidence))
        if len(labels) != 2:
            continue
        words = [aliases.get(k) for k, c in labels]
        conf = min(c for k, c in labels)
        if words[0] and words[0] == words[1] and conf > 0.36:
            name = words[0]
        elif (
            all(re.fullmatch(r"C?VOLT[A-Z]", t) for t, c in labels)
            and conf > 0.26
            and max(c for _, c in labels) > 0.47
        ):
            # A thin shaft sometimes intersects the final S of VOLTS.
            name = "V"
        else:
            continue
        for row in near:
            if row["label"] == name:
                out.append(dict(row, rank=0.73, landmark=True, transcription=[q[0] for q in labels]))
    return out
