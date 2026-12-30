"""Recognize separate binding posts, the selected contact and printed scale ranges from the frame."""

import math
from collections import Counter

import cv2
import numpy as np

from .measurement_units import UNIT_QUANTITY

SYMBOLS = "_0123456789."
UNITS = ("COM", "V", "A", "mV", "mA", "µA", "kV")


def views(image, bbox, angle=0.0):
    h, w = image.shape[:2]
    l, t, r, b = np.asarray(bbox) * [w, h, w, h]
    size = r - l
    if size < 90 or b - t < 43 or size > 1.12 * w or (b + size * 0.13 > h and t < size * 0.13):
        return
    axis = math.radians(angle)
    u = np.array([math.cos(axis), math.sin(axis)])
    v = np.array([-math.sin(axis), math.cos(axis)])
    center = np.array([l + r, t + b]) * 0.5
    for side in (1, -1):
        for bias in (0.27, 0.60, 0.93):
            xy = center + v * side * ((b - t) * 0.5 + size * bias)
            if not np.all((xy > 0) & (xy < [w, h])):
                continue
            for height in (1.06, 1.32, 0.88):
                mat = np.column_stack([u, v]) * size * height / 256
                m = np.column_stack([mat, xy - mat @ [127.5, 79.5]])
                patch = cv2.warpAffine(
                    image, m, (256, 160), flags=1 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
                )
                yield patch, m


def detect(net, device, items):
    import torch
    import torch.nn.functional as F

    if not items:
        return []
    with torch.inference_mode():
        inp = torch.from_numpy(np.stack([a for a, m in items])).permute(0, 3, 1, 2).to(device).float() / 255
        y, feat = net(inp)
        heat = y[:, 0].sigmoid()
        b, t, l = torch.where((F.max_pool2d(heat, 5, 1, 2) == heat) & (heat > 0.22))
        if not len(b):
            return []
        scores = heat[b, t, l]
        xy = (torch.stack([l, t], 1) + 0.5 + y[b, 1:, t, l]) * 4
        out = net.unpack(feat[b, :, t, l])
        wire = out[:, :2].softmax(1)[:, 1]
        uc, ui = out[:, 2:9].softmax(1).max(1)
        d, ix = out[:, 9:].reshape(-1, 4, 12).softmax(2).max(2)
        data = torch.cat([torch.stack([b, scores, wire, uc, ui], 1), xy, d, ix], 1).cpu().numpy()
    result = []
    for row in data:
        i = int(row[0])
        m = items[i][1]
        pos = m[:, :2] @ row[5:7] + m[:, 2]
        label = "".join(SYMBOLS[int(t)] for t in row[11:]).rstrip("_")
        result.append(
            dict(
                frame=i,
                heat=float(row[1]),
                wire=float(row[2]),
                label=label,
                uc=float(row[3]),
                unit=UNITS[int(row[4])],
                numeric=float(min(row[7:11])),
                xy=pos,
            )
        )
    return result


def locate(net, device, image, box, angle=0.0, expired=lambda: False):
    rows = list(views(image, box, angle))
    toks = []
    for j in range(0, len(rows), 6):
        if expired():
            return []
        for d in detect(net, device, rows[j : j + 6]):
            d["frame"] += j
            toks.append(d)
    width = image.shape[1] * (box[2] - box[0])
    answer = []
    for q in sorted(toks, key=lambda r: -r["heat"]):
        for g in answer:
            if np.linalg.norm(g[0]["xy"] - q["xy"]) < width * 0.070:
                if not any(v["frame"] == q["frame"] for v in g):
                    g.append(q)
                break
        else:
            answer.append([q])
    selected = []
    for g in answer:
        if len(g) < 2 or np.mean([z["heat"] for z in g]) < 0.37:
            continue
        loc = np.median([t["xy"] for t in g], 0)
        wire = np.median([t["wire"] for t in g])
        name, agree = Counter(t["unit"] for t in g).most_common(1)[0]
        support = np.mean([t["uc"] * (t["unit"] == name) for t in g])
        value, amount = Counter(t["label"] for t in g).most_common(1)[0]
        score = np.mean([t["numeric"] * (t["label"] == value) for t in g])
        selected.append(
            dict(
                xy=loc,
                wire=float(wire),
                views=len(g),
                unit=name,
                confidence=float(support),
                digits=value,
                score=float(score),
            )
        )
    return sorted(selected, key=lambda d: d["xy"][0])


def fit_row(postings, width, angle=0.0):
    from itertools import combinations

    theta = math.radians(angle)
    u = np.array([math.cos(theta), math.sin(theta)])
    common = [z for z in postings if z["unit"] == "COM" and z["confidence"] > 0.48]
    ordinary = [z for z in postings if z["unit"] != "COM" and z["confidence"] > 0.38]
    if len(ordinary) > 14 or len(common) > 7:
        return
    choices = []
    for c in common:
        for n in range(2, min(4, len(ordinary)) + 1):
            for terminals in combinations(ordinary, n):
                if len({UNIT_QUANTITY.get(z["unit"]) for z in terminals}) != 1:
                    continue
                pins = sorted([*terminals, c], key=lambda z: z["xy"] @ u)
                xy = np.stack([z["xy"] for z in pins])
                v = xy[-1] - xy[0]
                span = np.linalg.norm(v)
                pitch = span / n
                if not 0.112 * width < pitch < 0.38 * width or not 0.33 * width < span < 1.09 * width:
                    continue
                v = v / span
                if v @ u < 0.92:
                    continue
                offsets = np.linalg.norm(xy - np.linspace(xy[0], xy[-1], n + 1), axis=1) / pitch
                if max(offsets) > 0.25:
                    continue
                score = sum(z["confidence"] + 0.11 * min(5, z["views"]) for z in pins) - 1.6 * offsets.sum()
                choices.append(
                    (score, dict(pins=pins, pitch=float(pitch), axis=v, error=float(offsets.max())))
                )
    if not choices:
        return
    best = max(choices, key=lambda p: p[0])[1]
    return best


def read_marks(net, device, image, line, expired=lambda: False, tiles=None):
    pitch = line["pitch"]
    u = line["axis"]
    v = np.array([-u[1], u[0]])
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cards = []
    mapping = []
    for j, z in enumerate(line["pins"]):
        if expired():
            return []
        if z["unit"] == "COM":
            continue
        for side in (1, -1):
            for shift in (0.44, 0.56, 0.67, 0.76):
                for wide in (1.01, 1.23):
                    for bias in (-0.085, 0.055):
                        center = z["xy"] + pitch * (shift * side * v + bias * u)
                        if np.any(center < 0) or np.any(center >= gray.shape[1::-1]):
                            continue
                        m = np.column_stack([u, v]) * pitch * wide / 112
                        rect = np.column_stack([m, center - m @ [55.5, 23.5]])
                        card = cv2.warpAffine(
                            gray,
                            rect,
                            (112, 48),
                            flags=2 | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REPLICATE,
                        )
                        mapping.append((j, side, shift, wide, bias))
                        cards.append(card)
    if tiles is not None:
        tiles.extend(zip(mapping, cards))
    if expired() or not cards or net is None:
        return []
    import torch

    readings = []
    with torch.inference_mode():
        for k in range(0, len(cards), 64):
            if expired():
                return []
            x = torch.from_numpy(np.stack(cards[k : k + 64]))[:, None].to(device).float() / 255
            out = net(x)
            uc, ix = out[:, :7].softmax(1).max(1)
            dc, ds = out[:, 7:].reshape(-1, 4, 12).softmax(2).max(2)
            feats = torch.cat([ix[:, None], uc[:, None], ds, dc], 1).cpu().numpy()
            for row, params in zip(feats, mapping[k : k + 64]):
                j, side, shift, wide, bias = params
                if int(row[0]) == 0:
                    continue
                u = UNITS[int(row[0])]
                if u != line["pins"][j]["unit"]:
                    continue
                digits = "".join(SYMBOLS[int(i)] for i in row[2:6]).rstrip("_")
                if not digits or digits.endswith(".") or "_" in digits:
                    continue
                try:
                    val = float(digits)
                except ValueError:
                    continue
                if not 0 < val <= 9999:
                    continue
                score = float(min(row[1], *row[6:]))
                readings.append(dict(j=j, side=side, unit=u, score=score, value=val, at=shift))
    return readings


def confirm_wires(image, panel):
    # Search away from the row for a continuous insulated lead. Two neighbouring
    # terminals with different units must not be connected by the same sampled line.
    pitch = panel["pitch"]
    if pitch < 17:
        return
    phase = np.linspace(-np.pi, np.pi, 144, endpoint=False)
    u = np.stack([np.cos(phase), np.sin(phase)], 1)
    v = np.stack([-np.sin(phase), np.cos(phase)], 1)
    dist = np.linspace(0.34, 1.29, 29)
    offsets = np.linspace(-0.35, 0.35, 17)
    for i, pin in enumerate(panel["pins"]):
        xy = pin["xy"] + pitch * (
            u[:, None, None, :] * dist[None, :, None, None]
            + v[:, None, None, :] * offsets[None, None, :, None]
        )
        x, y = np.moveaxis(xy.reshape(-1, 17, 2).astype("f"), 2, 0)
        dat = (
            cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=1)
            .astype("f")
            .reshape(len(phase), len(dist), 17, 3)
        )
        b, g, r = np.moveaxis(dat, -1, 0)
        shade = (b + g + r) / 3.0
        light = np.min(dat, 3) - 0.19 * (np.max(dat, 3) - np.min(dat, 3))
        red = r - np.maximum(b, g)
        axis = panel["axis"]
        usable = np.ones(len(u), bool)
        if i > 0:
            usable &= u @ axis < 0.865
        if i + 1 < len(panel["pins"]):
            usable &= u @ axis > -0.865
        for z in panel["pins"]:
            if z is pin:
                continue
            usable &= np.linalg.norm(xy[:, :, 8] - z["xy"], axis=2).min(1) > 0.44 * pitch
        if not np.any(usable):
            continue

        def cover(signal, level, delta):
            middle = signal[:, :, 5:12].max(2)
            surround = 0.5 * (np.median(signal[:, :, :3], 2) + np.median(signal[:, :, -3:], 2))
            return ((middle > level) & (middle - surround > delta)).mean(1)

        rgb = cover(red, 40.0, 25.0)
        white = cover(light, 215.0, 18.0)
        dark = cover(-shade, -77.0, 33.0)
        strength = np.maximum(np.maximum(rgb, white), dark)
        best = float(strength[usable].max())
        pin["lead_continuity"] = round(best, 4)
        if (pin["wire"] > 0.46 and best > 0.52) or (pin["wire"] > 0.30 and best > 0.76):
            pin["combined_wire"] = max(0.78, pin["wire"])
        else:
            pin["combined_wire"] = pin["wire"]


def compatible_ranges(record, panel, readings):
    if not panel or not readings:
        return
    pins = panel["pins"]
    limits = record.get("observed_scale_interval") or []
    if len(limits) != 2 or limits[0] != 0 or not limits[1] > 0:
        return
    quantity = UNIT_QUANTITY.get(record.get("unit"))
    if quantity not in ("current", "voltage"):
        return
    wired = [i for i, z in enumerate(pins) if z.get("combined_wire", z["wire"]) > 0.74]
    if len(wired) != 2 or any(z["wire"] > 0.44 for j, z in enumerate(pins) if j not in wired):
        return
    active = [j for j in wired if pins[j]["unit"] != "COM"]
    if len(active) != 1 or pins[active[0]]["confidence"] < 0.63:
        return
    j = active[0]
    if any(UNIT_QUANTITY.get(z["unit"]) != quantity for z in pins if z["unit"] != "COM"):
        return
    options = []
    for side in (1, -1):
        observed = []
        for i, z in enumerate(pins):
            if z["unit"] == "COM":
                continue
            found = [a for a in readings if a["side"] == side and a["j"] == i and a["score"] > 0.50]
            if not found:
                continue
            votes = Counter(x["value"] for x in found)
            number, n = votes.most_common(1)[0]
            group = [x for x in found if x["value"] == number]
            if n < 3 or n < 0.65 * len(found) or max(x["score"] for x in group) < 0.73:
                continue
            observed.append(
                dict(
                    index=i,
                    unit=z["unit"],
                    maximum=number,
                    support=n,
                    mean_score=round(float(np.mean([x["score"] for x in group])), 3),
                )
            )
        if len(observed) < 2:
            continue
        labels = [(a["unit"], a["maximum"]) for a in observed]
        if len(set(labels)) != len(labels):
            continue
        if (record["unit"], limits[1]) not in labels:
            continue
        if len({a["unit"] for a in observed}) < 2 and len(observed) < 3:
            continue
        match = next((a for a in observed if a["index"] == j), None)
        if match and match["support"] >= 4:
            options.append((match, observed))
    if len(options) != 1:
        return
    chosen, observed = options[0]
    return dict(index=j, labels=observed, unit=chosen["unit"], factor=chosen["maximum"] / limits[1])


def apply_binding_posts(net, printing, device, image, result, expired=lambda: False):
    """A printed A on a common dial does not select a range. Read the labels on the terminals."""
    from .measurement_units import inspection_result

    if (
        result.get("kind") != "pointer"
        or result.get("quantity") not in ("voltage", "current")
        or result.get("status") != "candidate"
        or result.get("active_range")
        or not result.get("graduation_evidence")
        or result.get("multiplier") not in (None, 1)
        or not result.get("unit_bbox")
        or expired()
    ):
        return result
    box = result.get("bbox")
    limits = result.get("observed_scale_interval") or []
    if not box or len(limits) != 2 or limits[0] != 0 or limits[1] <= 0:
        return result
    a, b, c, d = box
    h, w = image.shape[:2]
    width = (c - a) * w
    if max(b, 1 - d) * h < width * 0.23 or width < 90:
        return result
    angle = (result.get("unit_checks") or {}).get("printed_angle", 0.0)
    if abs(angle) > 35:
        return result
    posts = locate(net, device, image, box, angle, expired)
    row = fit_row(posts, width, angle)
    if not row or expired():
        return result
    confirm_wires(image, row)
    labels = read_marks(printing, device, image, row, expired)
    if expired():
        return result
    match = compatible_ranges(result, row, labels)
    points = [
        dict(
            center=(t["xy"] / [w, h]).tolist(),
            wire=round(t["wire"], 4),
            lead_continuity=t.get("lead_continuity"),
            unit=t["unit"],
            unit_confidence=round(t["confidence"], 4),
            views=t["views"],
        )
        for t in row["pins"]
    ]
    if match is None:
        # Do not silently use the nominal face multiplier with confirmed switchable ranges.
        if (
            len(row["pins"]) >= 3
            and min(t["confidence"] for t in row["pins"]) > 0.56
            and sum(t.get("combined_wire", t["wire"]) > 0.5 for t in row["pins"]) >= 1
            and any(t["unit"] not in ("COM", result["unit"]) for t in row["pins"])
        ):
            return dict(
                kind="pointer",
                status="unreadable",
                reason="unverified_terminal_range",
                bbox=box,
                printed_value=result.get("printed_value"),
                value=None,
                unit=None,
                alarm=None,
                acceptance_passed=False,
                estimate_only=True,
                experimental=True,
                contact_evidence=points,
            )
        return result
    factor = match["factor"]
    printed = result["value"]
    selected = match["index"]
    xy = row["pins"][selected]["xy"]
    pitch = row["pitch"]
    bounds = np.clip(
        np.r_[(xy - [0.49 * pitch, 0.9 * pitch]) / [w, h], (xy + [0.49 * pitch, 0.9 * pitch]) / [w, h]],
        0,
        1,
    ).tolist()
    out = dict(
        result,
        printed_unit=result["unit"],
        dial_unit_bbox=result["unit_bbox"],
        unit_bbox=bounds,
        unit=match["unit"],
        printed_value=printed,
        value=printed * factor,
        multiplier=factor,
        unit_evidence="wired_terminal_range",
        contact_evidence=points,
        terminal_range=match,
        acceptance_passed=False,
        confidence=None,
        confidence_calibrated=False,
        alarm=None,
    )
    return inspection_result(out)
