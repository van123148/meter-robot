"""Read visible DMM leads and the nearby printed input legends as separate observations.

Only used for optical consistency checks. The input capacity is not a
scale factor. An empty, hidden or unknown bank supplies no new unit.
"""

import cv2
import numpy as np
from . import selector_readout as sl

WEIGHT = "input_ports.torchscript"
LETTER = "port_caption.torchscript"
KEYS = ("?", "A", "mA", "COM", "V", "V+mA", "mixed")
WIRES = ("open", "red", "black", "other")


def tiles(image, geometry):
    bottom, down, w, theta = geometry
    result = []
    if w < 120:
        return result
    h, b = image.shape[:2]
    for depth in (1.15, 1.49, 1.81, 2.14, 2.50):
        center = bottom + down * depth * w
        if np.any(center < -0.22 * w) or np.any(center > [b + 0.22 * w, h + 0.22 * w]):
            continue
        for span, tilt, shift, equal in (
            (1.48, 0.0, 0.0, False),
            (1.64, 4.0, 0.07, True),
            (1.31, -4.0, -0.08, False),
        ):
            pos = center + down * w * shift
            mat = cv2.getRotationMatrix2D(tuple(pos), theta + tilt, 256.0 / (span * w))
            mat[:, 2] += np.array([128.0, 80.0]) - pos
            a = cv2.warpAffine(image, mat, (256, 160), borderValue=(102, 102, 102))
            if equal:
                y = cv2.cvtColor(a, cv2.COLOR_BGR2YCrCb)
                y[:, :, 0] = cv2.createCLAHE(2.2, (6, 4)).apply(y[:, :, 0])
                a = cv2.cvtColor(y, cv2.COLOR_YCrCb2BGR)
            result.append((a, cv2.invertAffineTransform(mat)))
    return result


def observe(model, views):
    import torch
    from torch.nn.functional import max_pool2d

    if not views:
        return []
    with torch.inference_mode():
        x = torch.from_numpy(np.stack([a for a, _ in views])).permute(0, 3, 1, 2).float() / 255.0
        out, feat = model(x)
        heat = out[:, :2].sigmoid()
        i, k, y, x = torch.where((heat > 0.225) & (heat == max_pool2d(heat, 3, 1, 1)))
        if not len(i):
            return []
        pos = torch.stack(
            [
                (x + 0.5 + out[i, 2 + 2 * k, y, x]) * 4,
                (y + 0.5 + out[i, 3 + 2 * k, y, x]) * 4,
                heat[i, k, y, x],
            ],
            1,
        )
        rec = model.unpack(feat[i, :, y, x])
        pack = torch.cat(
            [
                pos,
                rec[:, :7].softmax(1),
                rec[:, 7:11].softmax(1),
                rec[:, 11:14] * 16,
                rec[:, 14:16] * 24,
                rec[:, 16:18].softmax(1)[:, 1:],
            ],
            1,
        )
    rows = []
    for view, kind, q in zip(i.tolist(), k.tolist(), pack.cpu().numpy()):
        a, m = views[view]
        scale = sl.norm(m[:, 0])
        xy = m @ np.array([q[0], q[1], 1.0])
        link = xy + m[:, :2] @ q[17:19]
        size = q[14:17] * scale
        rows.append(
            dict(
                xy=xy,
                link=link,
                size=size,
                label=bool(kind),
                view=view,
                heat=float(q[2]),
                symbols=q[3:10],
                plug=q[10:14],
                linked=float(q[19]),
                edge=bool(np.any(q[:2] < 4.0) or np.any(q[:2] > [252.0, 156.0])),
            )
        )
    return rows


def clusters(rows, span, label):
    groups = []
    for p in sorted(
        (v for v in rows if v["label"] == label and v["heat"] > 0.25 and not v["edge"]),
        key=lambda r: -r["heat"],
    ):
        g = next((b for b in groups if sl.norm(b[0]["xy"] - p["xy"]) < span), None)
        if g is None:
            groups.append([p])
        elif all(z["view"] != p["view"] for z in g):
            g.append(p)
    result = []
    for g in groups:
        h = np.array([p["heat"] for p in g])
        v = dict(
            heat=float(h.mean()), weight=float(h.sum()), support=len(g), views={p["view"] for p in g}
        )
        for k in ("xy", "link", "size", "symbols", "plug", "linked"):
            v[k] = np.average([p[k] for p in g], 0, weights=h**2)
        for k, tokens, tag in (("symbols", KEYS, "unit"), ("plug", WIRES, "wire")):
            i, j = np.argsort(-v[k])[:2]
            v[tag] = tokens[i]
            v[tag + "_score"] = float(v[k][i])
            v[tag + "_second"] = tokens[j]
            v[tag + "_support"] = sum(int(np.argmax(p[k]) == i) for p in g)
        result.append(v)
    return sorted(result, key=lambda v: -v["weight"])


def neighbors(ports, labels, width):
    """Match arrows in both directions before using any class label."""
    pairs = []
    for i, p in enumerate(ports):
        if (
            p["support"] < 3
            or p["heat"] < 0.40
            or not 0.024 < p["size"][0] / width < 0.18
            or p["wire_score"] < 0.70
            or p["wire_support"] < 0.67 * p["support"]
        ):
            continue
        best = []
        for j, z in enumerate(labels):
            if (
                z["support"] < 3
                or z["heat"] < 0.36
                or len(p["views"] & z["views"]) < 2
                or z["linked"] < 0.55
            ):
                continue
            r = p["size"][0]
            d = sl.norm(z["xy"] - p["xy"])
            if not 0.93 * r < d < 4.8 * r:
                continue
            nearest = sorted(
                sl.norm(z["link"] - q["xy"]) for q in ports if q["support"] >= 3 and q["heat"] >= 0.42
            )
            a = sl.norm(p["link"] - z["xy"]) / r
            b = sl.norm(z["link"] - p["xy"]) / r
            if (
                a > 1.44
                or b > 0.89
                or a + b > 1.86
                or (nearest and b * r > nearest[0] + 0.001)
                or (len(nearest) > 1 and nearest[1] - b * r < 0.87 * r)
            ):
                continue
            cost = 0.61 * a + b - 0.23 * z["heat"]
            best.append((cost, j))
        if not best:
            continue
        best.sort()
        if len(best) > 1 and best[1][0] - best[0][0] < 0.25:
            continue
        cost, j = best[0]
        pairs.append((cost, i, j))
    return [(ports[i], labels[j]) for _, i, j in pairs if sum(n == j for _, _, n in pairs) == 1]


def marks(tag, down):
    x, y = tag["size"][1:]
    u, v = -sl.orient(down) * x, down * y
    if min(x, y) < 4:
        return []
    ans = []
    for frac, sx, sy in ((0.0, 1.0, 1.0), (0.0, 0.83, 0.89), (0.0, 1.15, 0.875), (0.0, 0.86, 1.1)):
        ans.append(dict(xy=tag["xy"] + v * frac, axes=np.array([u * sx, v * sy]), tier="whole"))
    if 0.56 < x / y < 2.17:
        for frac in (0.21, 0.29):
            ans.append(dict(xy=tag["xy"] + v * frac, axes=np.array([u * 0.85, v * 0.45]), tier="lower"))
            ans.append(dict(xy=tag["xy"] + v * frac, axes=np.array([u * 1.07, v * 0.50]), tier="lower"))
    return ans


def read_local(model, image, tag, down):
    """Independent OCR of a close crop. No access to the wire or screen."""
    import torch

    w, h = tag["size"][1:]
    if min(w, h) < 4.0 or not 0.38 < w / h < 8.0:
        return
    u, v = -sl.orient(down), down
    chips = []
    for sx, sy, t in (
        (1.22, 1.32, 0.0),
        (1.46, 1.5, 0.0),
        (1.71, 1.72, 0.0),
        (1.4, 1.54, -6.0),
        (1.46, 1.42, 6.0),
        (1.53, 1.38, 10.0),
        (1.63, 1.61, -10.0),
    ):
        c, s = np.cos(np.deg2rad(t)), np.sin(np.deg2rad(t))
        mat = np.column_stack([(c * u + s * v) * sx * w / 80.0, (c * v - s * u) * sy * h / 48.0])
        m = np.column_stack([mat, tag["xy"] - mat @ [39.5, 23.5]])
        a = cv2.warpAffine(
            image,
            m,
            (80, 48),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        chips.append(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a)
    with torch.inference_mode():
        z = model(torch.from_numpy(np.stack(chips)).float()[:, None] / 255.0).softmax(1).cpu().numpy()
    means = z.mean(0)
    winner = int(means.argmax())
    return dict(
        family=KEYS[winner],
        score=float(means[winner]),
        hits=int((z.argmax(1) == winner).sum()),
        mixed=float(means[5:].sum()),
    )


def read_caption(image, down, pair, folder, expired):
    """Determine an A-family input with independent optical confirmation.
    Keep a label on two lines distinct from a number followed by a unit.
    """
    from . import range_caption as cap, mode_legend as mode

    port, z = pair
    if (
        z["support"] < 4
        or z["heat"] < 0.44
        or z["symbols"][1:3].sum() < 0.58
        or port["heat"] < 0.48
        or port["wire_score"] < 0.82
    ):
        return
    local = None
    if (folder / LETTER).is_file() and not expired():
        from . import dial_landmarks as dl

        local = read_local(dl.load(folder / LETTER, "cpu"), image, z, down)
        if local and local["mixed"] > 0.40:
            return
    confident = bool(
        local
        and local["family"] in ("A", "mA")
        and local["family"] == z["unit"]
        and z["unit_score"] > 0.68
        and z["unit_support"] >= 0.80 * z["support"]
        and local["hits"] >= 6
        and local["score"] > 0.87
        and local["mixed"] < 0.088
    )
    tags = marks(z, down)
    if not tags or expired():
        return
    results = cap.read(image, tags, folder, expired)
    if not results or expired():
        return
    candidates = []
    bare = []
    for i, (tag, q) in enumerate(zip(tags, results)):
        if not q or q["unit"] not in ("mA", "A", "µA") or q["score"] < 0.88 or q["hits"] < 6:
            continue
        if q["role"] == "plain" and q["unit_score"] > 0.94:
            bare.append(i)
        if (
            q["role"] in ("endpoint", "limit")
            and tag["tier"] == "whole"
            and q["unit_score"] > 0.81
            and q["text"]
            and q["complete"] >= 6
            and q["number_score"] > 0.61
        ):
            candidates.append((q["unit"], q["text"], q["unit_score"], q["number_score"]))
    if bare:
        words = mode.read(image, [tags[i] for i in bare], folder, expired)
        for i, k in zip(bare, words):
            if not k or k["unit"] != results[i]["unit"] or k["score"] < 0.89 or k["hits"] < 6:
                continue
            candidates.append((k["unit"], None, k["score"], 1.0))
    if confident and (not candidates or len(candidates) < 2):
        if any(("A" if s[0] == "A" else "mA") != local["family"] for s in candidates):
            return
        return dict(
            family=z["unit"],
            symbol=None,
            limit=None,
            printed_views=local["hits"],
            port_group=z["unit"],
            optical_score=round(local["score"], 4),
        )
    if not candidates or len({c[0] for c in candidates}) > 1:
        return
    unit = candidates[0][0]
    group = "A" if unit == "A" else "mA"
    if local and local["score"] > 0.83 and local["family"] != group:
        return
    n = KEYS.index(group)
    # When the bank detector is unsure, require agreement on the
    # complete alphanumeric label across multiple near-native crops.
    if z["symbols"][n] < 0.15 or z["symbols"][6] > 0.29:
        return
    detailed = [c for c in candidates if c[1] and c[2] > 0.92 and c[3] > 0.78]
    if len(candidates) < 2 or not any(c[2] > 0.96 for c in candidates):
        return
    if z["symbols"][n] < 0.80 and (len(detailed) < 2 or z["symbols"][n] < 0.27):
        return
    numeric = {c[1] for c in detailed}
    limit = next(iter(numeric)) if len(numeric) == 1 and len(detailed) >= 2 else None
    return dict(family=group, symbol=unit, limit=limit, printed_views=len(candidates))


def color_evidence(image, p):
    """Reject an empty red rim and a red wire merely passing the port."""
    x, y = np.rint(p["xy"]).astype(int)
    r = int(round(p["size"][0]))
    if r < 6 or x < r or y < r or x + r >= image.shape[1] or y + r >= image.shape[0]:
        return False
    a = image[y - r : y + r + 1, x - r : x + r + 1].astype("f")
    b, g, red = cv2.split(a)
    d = np.hypot(*np.ogrid[-r : r + 1, -r : r + 1])
    inner = d < 0.65 * r
    red_pixels = (red > np.maximum(g, b) + 21.0) & (red > 1.23 * np.maximum(g, b))
    if p["wire"] == "red":
        return bool(
            np.mean(red_pixels[inner]) > 0.63
            and np.mean(red[inner]) > 65
            and np.mean(red_pixels[d < r]) > 0.49
        )
    if p["wire"] == "open":
        return bool(
            np.mean(red_pixels[inner]) < 0.13
            and np.median(g[inner]) < 125.0
            and np.percentile(g[d < r], 90) - np.percentile(g[d < r], 10) > 15.0
        )
    return False


def candidates(image, observed, geometry):
    bottom, down, w, theta = geometry
    ports = clusters(observed, 0.052 * w, False)
    labels = clusters(observed, 0.039 * w, True)

    def local(p):
        step = (p["xy"] - bottom) / w
        return (
            0.83 < step @ down < 2.83
            and abs(step @ sl.orient(down)) < 0.71
            and 0.033 < p["size"][0] / w < 0.138
            and p["heat"] > 0.42
            and p["support"] >= 3
        )

    bank = [p for p in ports if local(p)]
    if len(bank) < 3:
        return
    links = neighbors(bank, labels, w)
    if len(links) < 3:
        return
    possible = [
        (p, z)
        for p, z in links
        if (
            p["wire"] in ("open", "red")
            and p["wire_score"] > 0.82
            and z["symbols"][1:3].sum() > 0.58
            and z["heat"] >= 0.44
            and color_evidence(image, p)
        )
    ]
    red = [pair for pair in possible if pair[0]["wire"] == "red"]
    free = [pair for pair in possible if pair[0]["wire"] == "open"]
    if len(red) != 1 or len(free) != 1:
        return
    # At least a third, different labelled terminal. The lead and the
    # empty socket must belong to the same physical input bank.
    other = [
        p
        for p, z in links
        if (
            z["unit"] in ("COM", "V")
            and z["unit_score"] > 0.82
            and z["support"] >= 4
            and (
                (z["unit"] == "COM" and p["wire"] in ("black", "other"))
                or (z["unit"] == "V" and p["wire"] == "open")
            )
        )
    ]
    if not other:
        return
    a, b = red[0][0], free[0][0]
    r = max(a["size"][0], b["size"][0])
    if not (
        1.95 * r < sl.norm(a["xy"] - b["xy"]) < 0.99 * w and min(a["size"][0], b["size"][0]) > 0.55 * r
    ):
        return
    near = [p for p in other if max(abs((q["xy"] - p["xy"]) @ down) for q in [a, b]) < 0.61 * w]
    if not near:
        return
    # A three-jack meter often prints V/Ω/mA above a single shared
    # terminal. If we cannot see a separate voltage socket, a cropped
    # mA suffix does not prove this is a dedicated current input.
    if not any(
        z["unit"] == "V"
        and any(p is q for q in near)
        and min(sl.norm(c["xy"] - p["xy"]) for c in (a, b)) > 1.9 * r
        for p, z in links
    ):
        return
    if not any(
        p["wire"] in ("black", "other")
        and p["wire_score"] > 0.64
        and p["support"] >= 4
        and abs((a["xy"] - p["xy"]) @ down) < 0.59 * w
        and sl.norm(a["xy"] - p["xy"]) > 2.0 * r
        for p in bank
    ):
        return
    return red[0], free[0]


def compare(image, p, observed, geometry, folder, expired):
    result = candidates(image, observed, geometry)
    if not result or expired():
        return
    bottom, down, w, theta = geometry
    busy, free = result
    labeled = [read_caption(image, down, q, folder, expired) for q in result]
    if not all(labeled) or expired():
        return
    plug, hole = labeled
    if plug["family"] == hole["family"]:
        return
    expected = "A" if p.get("unit") == "A" else "mA"
    if expected != hole["family"]:
        return
    wh = image.shape[1::-1]
    for obj, (port, tag) in zip(labeled, result):
        obj.update(
            port_center=(port["xy"] / wh).tolist(),
            label_center=(tag["xy"] / wh).tolist(),
            occupancy=port["wire"],
            occupancy_views=int(port["wire_support"]),
            label_views=int(tag["support"]),
        )
    return dict(occupied=plug, empty=hole)


def setting(image, p, geometry, folder, expired):
    """Seek an independent sign that the selected current range is distinct.
    A split A/mA jack on an autoranging meter cannot be diagnosed just by
    comparing a scaled screen unit to a printed maximum.
    """
    from . import rotary_index as rx, dial_landmarks as dl
    from .dmm_rotary_unit import _detect_bar_and_tip
    from math import degrees

    bottom, down, w, theta = geometry
    if not (folder / rx.WEIGHT).is_file():
        return
    g = rx.geometry(rx.observe(dl.load(folder / rx.WEIGHT, "cpu"), image, geometry, expired), w)
    if not g or expired() or g["support"] < 3 or not 0.12 < g["r"] / w < 0.60:
        return
    displacement = (g["mid"] - bottom) / w
    if not 0.24 < displacement @ down < 1.27 or abs(displacement @ sl.orient(down)) > 0.31:
        return
    if any(h["weight"] > 0.59 * g["weight"] for h in g["hubs"][1:]):
        return
    b = _detect_bar_and_tip(image, *g["mid"], g["r"] / 0.92)
    if not b or b[2] < 3.0 or b[1] < 1.10 or expired():
        return
    angle = degrees(b[0])
    if min(sl.distance(sl.angle(g["axis"]) * 1.0 + turn, angle) for turn in (0.0, 180.0)) > 7.0:
        return
    words = rx.legible_labels(g)
    if len(words) < 5:
        return
    picks = sorted(words, key=lambda q: sl.distance(q["angle"], angle))
    label = picks[0]
    if (
        sl.distance(label["angle"], angle) > 6.0
        or label["support"] < 5
        or label["units_confidence"] < 0.90
        or label["explicit"] < 0.78
        or label["units"] != p.get("unit")
        or not rx.visible_region(label["xy"], image.shape[:2], 0.19 * g["r"])
    ):
        return
    if any(
        sl.distance(v["angle"], angle) < 10.0
        or (
            sl.distance(v["angle"], angle + 180.0) < 10.0
            and v["units"] != "off"
            and v["units_confidence"] > 0.55
        )
        for v in picks[1:]
    ):
        return
    other = ("A",) if label["units"] != "A" else ("mA", "µA")
    if not any(
        v["units"] in other
        and v["support"] >= 4
        and v["explicit"] > 0.70
        and v["units_confidence"] > 0.68
        and 11.0 < sl.distance(v["angle"], angle) < 60.0
        for v in picks[1:]
    ):
        return
    wh = image.shape[1::-1]
    return dict(
        unit=label["units"],
        label_center=(label["xy"] / wh).tolist(),
        selector_center=(g["mid"] / wh).tolist(),
        views=int(label["support"]),
        angular_error_deg=round(float(sl.distance(label["angle"], angle)), 2),
    )


def flag_review(p, proof, mode):
    if not proof or not mode or p.get("unit") != mode.get("unit"):
        return p
    evidence = dict(proof, selector=mode, reason="different_current_inputs")
    return dict(
        p,
        wiring_conflict=evidence,
        review_required=True,
        optical_only=True,
        measurements=[],
        alarm=None,
        acceptance_passed=False,
    )


def attach(reader, image, p):
    from . import dial_landmarks as dl
    from .measurement_units import live_reading

    if (
        p.get("kind") != "digital"
        or p.get("status") != "candidate"
        or not live_reading(p)
        or p.get("unit") not in ("mA", "µA", "A")
        or p.get("wiring_conflict")
        or p.get("channels")
        or p.get("instruments")
        or p.get("alarm")
        or p.get("display_state")
        or not p.get("screen_bbox")
        or not p.get("unit_source")
        or image is None
        or image.ndim != 3
        or image.shape[2] != 3
        or reader._over_budget()
    ):
        return p
    folder = reader.root / "models"
    if not (folder / WEIGHT).is_file():
        return p
    pose = sl.pose(image, p)
    if not pose or pose[2] < 120:
        return p
    views = tiles(image, pose)
    if len(views) < 3 or reader._over_budget():
        return p
    observed = observe(dl.load(folder / WEIGHT, "cpu"), views)
    if reader._over_budget():
        return p
    proof = compare(image, p, observed, pose, folder, reader._over_budget)
    if not proof or reader._over_budget():
        return p
    mode = setting(image, p, pose, folder, reader._over_budget)
    if reader._over_budget():
        return p
    return flag_review(p, proof, mode)
