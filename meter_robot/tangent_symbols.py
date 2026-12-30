"""Local optical transcription of centre-zero scales. Keep signs, magnitude
and actual unit as independent observations; never infer a wiring polarity.
"""

from functools import lru_cache
from collections import Counter
import math, io
import cv2
import numpy as np
from . import arc_symbols as old, arc_text as arc, balance_landmarks as bl
from . import isolated_arc as ia

CAP = old.CAP + ["G", "±"]
WEIGHT = "tangent_glyph.torchscript"


@lru_cache(1)
def model(path):
    import torch

    return torch.jit.load(io.BytesIO(path.read_bytes()), map_location="cpu").eval()


def angles(g):
    o, t, l, r, z, le, ri = g["xy"][:7]
    u = (r - l) / g["w"]
    v = np.float64([-u[1], u[0]])

    def polar(p):
        return math.degrees(math.atan2(float((p - o) @ u), float((o - p) @ v)))

    deg = math.degrees(math.atan2(u[1], u[0]))
    return u, v, deg, polar


def local_points(g):
    o, t, l, r, z, le, ri, caption = g["xy"][:8]
    u, v, deg, polar = angles(g)
    span = np.linalg.norm([l - o, r - o], axis=1)
    depth = np.median([np.linalg.norm(le - o) - span[0], np.linalg.norm(ri - o) - span[1]])
    center = (z - o) * (1.0 + depth / np.linalg.norm(z - o)) + o
    return le, ri, center, caption


def inspect(a, folder, g, pts, expired, narrow=False):
    u, v, theta, polar = angles(g)
    w = g["w"]
    values = []
    net = model(folder / WEIGHT)
    labels = []
    for j, pt in enumerate(pts):
        if expired():
            return
        if min(pt) < 1.0 or min(a.shape[1::-1] - pt) < 1.0:
            labels.append([])
            continue
        phi = polar(pt)
        angles0 = (0.0, 0.39 * phi, 0.82 * phi) if j < 2 and abs(phi) > 17 else (-8.0, 0.0, 8.0)
        scales = (0.24, 0.32, 0.4, 0.5, 0.61) if not narrow else (0.215, 0.285, 0.36, 0.425)
        if j >= 3:
            scales = (0.22, 0.284, 0.35, 0.45, 0.575, 0.74, 0.98, 1.22)
        orientations = [
            (scale, theta + angle, dx)
            for angle in angles0
            for scale in scales
            for dx in (-0.013, 0.0, 0.013)
        ]
        labels.append(orientations)
        values.extend(arc.tile(a, pt + dx * w * u, w * scale, angle) for scale, angle, dx in orientations)
    records = []
    for j in range(0, len(values), 64):
        if expired():
            return
        records += arc.read(net, values[j : j + 64], CAP)
    ret = []
    for v0 in labels:
        ret.append([(*entry, *params) for entry, params in zip(records[: len(v0)], v0)])
        records = records[len(v0) :]
    return ret


def number(votes, minimum=11):
    credible = Counter(text for text, p, *_ in votes if p > 0.925 and arc.NUMBER.fullmatch(text))
    if not credible:
        return
    text, n = credible.most_common(1)[0]
    if n < minimum or any(c >= 2 for t, c in credible.items() if t != text):
        return
    views = [q for q in votes if q[0] == text and q[1] > 0.925]
    if len({q[2] for q in views}) < 2 or len({q[3] for q in views}) < 2:
        return
    return text, n


def read_plate(image, folder, g, end, expired):
    """A separate range plate must repeat end/zero/end before the SI symbol.
    Never borrow a free-floating unit or infer it from the binding posts.
    """
    if g["w"] < 166 or not (folder / old.WEIGHT).is_file():
        return
    from . import mode_legend

    z = g["xy"][4]
    u, v, theta, _ = angles(g)
    factor = 440.0 / g["w"]
    m = cv2.getRotationMatrix2D(tuple(z), theta, factor)
    dims = np.asarray(image.shape[1::-1])
    m[:, 2] += [338.0, 360.0] - z
    panel = cv2.warpAffine(image, m, (676, 575))
    gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    found = []
    for white in (True, False):
        for limit in (149, 176, 193):
            if expired():
                return
            ok = gray > limit if white else gray < 255 - limit
            stats = cv2.connectedComponentsWithStats(np.uint8(ok))[2][1:]
            x, y, w, h, n = stats.T
            where = (
                (x + w / 2 > 121)
                & (x + w / 2 < 555)
                & (y > 2)
                & (y + h < 233)
                & (h > 21)
                & (h < 76)
                & (w / h > 0.155)
                & (w / h < 1.23)
                & (n > 0.205 * w * h)
                & (n < 0.877 * w * h)
            )
            blocks = stats[where]
            if not 4 <= len(blocks) <= 28:
                continue
            # Four aligned full-height symbols, plus a possible lower-case prefix.
            for l, t, b, H, N in blocks:
                y_end = t + H
                same = blocks[
                    (abs(blocks[:, 1] + blocks[:, 3] - y_end) < 0.17 * H)
                    & (abs(blocks[:, 3] - H) < 0.21 * H)
                ]
                if len(same) != 4:
                    continue
                same = same[np.argsort(same[:, 0])]
                if same[0, 0] != l:
                    continue
                xy = same[:, :2] + 0.5 * same[:, 2:4]
                if abs(xy[1, 0] - 338.0) > 0.93 * H:
                    continue
                gaps = np.diff(xy[:, 0])
                if (
                    min(gaps) < 0.53 * H
                    or max(gaps) > 3.22 * H
                    or min(gaps[:2]) < 0.76 * max(gaps[:2])
                    or np.ptp(xy[:, 1]) > 0.2 * H
                ):
                    continue
                if same[3, 2] < 0.51 * H:
                    continue
                start = same[2, 0] + same[2, 2]
                stop = same[3, 0]
                prefix = stats[
                    (x >= start)
                    & (x + w <= stop + 2)
                    & (abs(y + h - y_end) < 0.16 * H)
                    & (h > 0.4 * H)
                    & (h < 1.04 * H)
                    & (n > 0.11 * w * h)
                ]
                if len(prefix) > 1:
                    continue
                if not len(prefix) and stop - start > 0.66 * H:
                    continue
                uf = int(prefix[0, 0]) if len(prefix) else int(stop)
                endx = int(same[3, 0] + same[3, 2])
                top = int(same[3, 1])
                bot = int(same[3, 1] + same[3, 3])
                found.append((xy, uf, top, endx, bot, len(prefix)))
    if len(found) < 2:
        return
    xy = np.median([row[0] for row in found], axis=0)
    if any(np.max(abs(row[0] - xy)) > 5 for row in found):
        return
    l, t, r, b = np.rint(np.median([row[1:5] for row in found], axis=0)).astype(int)
    h = b - t
    if any(q[-1] != found[0][-1] for q in found):
        return
    close = panel.copy()
    # Remove neighbouring glyphs only in the three numerical crops.
    tiles = []
    for j, x0 in enumerate(xy[:3]):
        y0 = int(round(x0[1]))
        narrow = round(min((0.56 if j == 1 else 0.43) * h, 0.45 * np.min(np.diff(xy[:, 0])[:2])))
        left = max(0, round(x0[0]) - narrow)
        right = round(x0[0]) + narrow
        if j == 2:
            right = min(right, l - 1)
        band = close[max(0, y0 - round(h * 0.61)) : y0 + round(h * 0.61), left:right]
        if min(band.shape[:2]) < 5:
            return
        tone = np.median(band[:3, :, :], axis=(0, 1))
        temp = np.zeros((h * 3, h * 3, 3), "u1")
        temp[:] = tone
        y = (len(temp) - len(band)) // 2
        x = len(temp) // 2 - (round(x0[0]) - left)
        temp[y : y + len(band), x : x + band.shape[1]] = band
        tiles.extend(
            arc.tile(temp, np.array([len(temp) / 2] * 2), h * k, angle)
            for k in (2.25, 2.6, 2.95, 3.36)
            for angle in (-4.0, 0.0, 4.0)
        )
    if expired():
        return
    reads = arc.read(model(folder / WEIGHT), tiles, CAP)
    for i, expected in enumerate((end, "0", end)):
        seq = reads[12 * i : 12 * (i + 1)]
        if sum(text == expected and prob > 0.83 for text, prob in seq) < 5:
            return
        if any(text != expected and prob > 0.94 and arc.NUMBER.fullmatch(text) for text, prob in seq):
            return
    mid = np.array([l + r, t + b]) * 0.5
    if expired():
        return
    tags = [dict(xy=mid, axes=np.diag([float(r - l), float(b - t)]) * s) for s in (0.81, 0.92, 1.0, 1.12)]
    votes = mode_legend.read(panel, tags, folder, expired)
    strong = [d for d in votes if d and d["score"] > 0.90 and d["hits"] >= 6 and d["word"] in ia.ELECTRIC]
    if len(strong) < 3 or len({v["word"] for v in strong}) > 1:
        return
    unit = strong[0]["word"]
    if len(unit) != 1 + found[0][-1]:
        return
    glyphs = [arc.tile(panel, mid, h * s, d) for s in (2.38, 2.68, 2.96, 3.42) for d in (-4.0, 0.0, 4.0)]
    if expired():
        return
    other = arc.read(arc.load_variant(folder / old.WEIGHT), glyphs, old.CAP)
    if sum(s == unit and q > 0.93 for s, q in other) < 7:
        return
    if any(s != unit and q > 0.935 and s in ia.ELECTRIC for s, q in other):
        return
    pts = (
        cv2.transform(np.float64([[[l, t], [r, t], [r, b], [l, b]]]), cv2.invertAffineTransform(m))[0]
        / dims
    )
    if np.min(pts) < 0 or np.max(pts) > 1:
        return
    rect = np.r_[pts.min(0), pts.max(0)].tolist()
    return (
        unit,
        rect,
        "printed_symmetric_range_plate",
        dict(models=2, ends=[end, "0", end], unit_votes=len(strong)),
    )


def line_check(g, d):
    if not d or g["hanging"] or g["w"] < 89 or g["stable"] < 6 or g["scatter"] > 0.042:
        return False
    if np.min(g["conf"][1:5]) < 0.41 or max(g["mad"][1:5]) > 0.035:
        return False
    if (
        d["support"] < 33
        or d["span"] < 0.47
        or d["near"] < 11
        or d["far"] < 8
        or d["median_error"] > 0.011
    ):
        return False
    if d["contrast"] < 44 or d["median_width"] > 0.092 or abs(d["adjustment"]) > 0.027:
        return False
    return 0.31 < min(g["angular"]) and max(g["angular"]) < 1.28 and abs(g["angle"]) < 0.62


def checked_ends(image, folder, rect, g, expired):
    left, right, mid, cap = local_points(g)
    u, side, angle, polar = angles(g)
    pos = np.array([left, right])
    if min(g["conf"][5:7]) < 0.35 or max(g["mad"][5:7]) > 0.069:
        return
    if abs((pos.mean(0) - g["xy"][4]) @ u) > 0.115 * g["w"]:
        return
    if abs((right - left) @ side) > 0.195 * g["w"]:
        return
    data = inspect(image, folder, g, [left, right, mid], expired)
    if not data:
        return
    a, b = map(number, data[:2])
    if not a or not b or a[0] != b[0] or float(a[0]) <= 0:
        return
    end = a[0]
    labels = ia.read_labels(folder, image, rect, expired)
    if expired():
        return
    matching = 0
    interior = []
    origin = []
    for text, n, pt in labels:
        v = abs(float(text))
        if not n >= 5:
            continue
        near = np.min(np.linalg.norm(pos - pt, axis=1)) / g["w"]
        if near < 0.071:
            if v == float(end):
                matching += 1
            continue
        if v == 0 and np.linalg.norm(mid - pt) < 0.06 * g["w"]:
            origin.append(pt)
        if v <= 0 or v >= float(end):
            continue
        ratio = v / float(end)
        j = int((pt - mid) @ u > 0)
        predicted = polar(pos[j]) * ratio + polar(mid) * (1 - ratio)
        if not 0.18 < ratio < 0.87 or abs(polar(pt) - predicted) > 5.1:
            continue
        if abs(np.linalg.norm(pt - g["xy"][0]) - np.linalg.norm(pos[j] - g["xy"][0])) > 0.13 * g["w"]:
            continue
        interior.append((j, text, pt, n))
    return dict(
        end=end,
        anchors=[(a[0], a[1], left), (b[0], b[1], right)],
        mid=number(data[2]),
        center=origin,
        interior=interior,
        matching=matching,
    )


def can_try(p, layout):
    from . import panel_roles

    if (
        not layout
        or not panel_roles.valid_input(p)
        or p.get("alarm") is not None
        or p.get("selected_instrument") is not None
        or p.get("selected_channel") is not None
        or p.get("multiplier", 1) != 1
        or p.get("polarity_verified")
        or "frozen_value" in p
        and p["frozen_value"] is not None
        or p.get("station_id")
        or p.get("instruments")
        or any(
            p.get(k)
            for k in (
                "value_bounds",
                "display_state",
                "state",
                "unit_bbox",
                "active_range",
                "unit_multiplier",
                "lead_evidence",
                "input_ports",
                "unit_conflict",
                "unit_evidence",
                "scale_selection_uncertain",
                "ambiguous_scale",
                "configured_range",
                "wiring_conflict",
                "unit_inferred",
                "selector_evidence",
                "active_terminal",
            )
        )
    ):
        return False
    if (
        p.get("status") == "unreadable"
        and p.get("value") is None
        and not p.get("unit")
        and not p.get("measurements")
    ):
        if p.get("kind") == "digital" and p.get("reason") == "display_not_found":
            return (
                not p.get("text")
                and not p.get("displays_found")
                and not any(c == 0 and s > 0.65 for c, s, b in layout.get("panes", ()))
            )
        return p.get("kind") == "pointer" and p.get("reason") in (
            "need at least three visible scale labels",
            "unverified_shaft_or_scale",
            "non-monotonic scale",
            "Need one isolated dial",
        )
    return (
        p.get("kind") == "pointer"
        and p.get("status") == "candidate"
        and p.get("value") is not None
        and p.get("unit") in (None, "%")
        and p.get("observed_unit") in (None, "%")
        and p.get("read_path")
        in ("shaft_and_unwrapped_printed_ticks", "shaft_between_verified_local_ticks")
        and p.get("pivot_kind") == "graduation_center"
        and len(p.get("scale_values") or []) >= 3
        and p.get("target_face")
        and not any(p["target_face"].get(q) for q in ("visible_rpm", "visible_multiplier"))
    )


def repeated_scale(image, layout, p, rect, g, d, info, folder, expired):
    if not info["center"] or not info["mid"] or info["mid"][0] != "0":
        return
    if len({j for j, s, pt, n in info["interior"]}) != 2:
        return
    if float(info["end"]) != max(p["scale_values"]) or min(p["scale_values"]) != 0:
        return
    if np.linalg.norm(np.array(p["tip_xy_normalized"]) * image.shape[1::-1] - d["tip"]) > 0.092 * g["w"]:
        return
    if not ia.within(p["bbox"], 0.08, d["tip"] / image.shape[1::-1]):
        return
    if p.get("unit") == "%":
        # An electrical instrument designator is not a percentage sign or
        # an SI prefix. Preserve the original value and expose the conflict.
        if info["matching"] != 2 or len(info["interior"]) < 4:
            return
        o, t, l, r, z = g["xy"][:5]
        seen = inspect(image, folder, g, [o + 0.56 * (z - o)], expired)
        if not seen:
            return
        if sum(label == "G" and q > 0.92 for label, q, *_ in seen[0]) < 8:
            return
        if any(label in ia.ELECTRIC and q > 0.91 for label, q, *_ in seen[0]):
            return
        prior = dict(
            p,
            unit=None,
            observed_unit=None,
            quantity=None,
            unit_conflict=True,
            review_required=True,
            optical_only=True,
            acceptance_passed=False,
            measurements=[],
            unit_checks=dict(previous=p.get("unit"), observed_glyph="G", symmetric_anchors=True),
            reading_basis="numeric_only",
            target_face=dict(p["target_face"], unit=None),
            alarm=None,
        )
        return prior
    from . import arc_lattice

    grid = arc_lattice.readings(image, g, d)
    if not grid or grid["lanes"] < 3:
        return
    if abs(grid["travel"] - p["value"] / float(info["end"])) > 0.06:
        return
    word = read_plate(image, folder, g, info["end"], expired)
    if not word or expired():
        return
    unit, box, method, checks = word
    # The top plate is outside the printed slot. Never cross another face.
    for field in ("face", "cab"):
        for item in layout.get(field, ()):
            if item["score"] < 0.45:
                continue
            if ia.rims.intersection(rect, item["bbox"]) < 0.10 and ia.within(
                item["bbox"], 0.05, np.mean(np.array(box).reshape(2, 2), 0)
            ):
                return
    ans = ia.fr.publish_unit(
        p, unit, method, box, dict(checks, grid_value=grid["travel"] * float(info["end"]))
    )
    return dict(
        ans,
        observed_unit=unit,
        target_face=dict(p["target_face"], unit=unit),
        review_required=True,
        optical_only=True,
        measurements=[],
        acceptance_passed=False,
        alarm=None,
    )


def recover(image, rect, g, d, labels, net, folder, expired):
    from . import arc_lattice

    grid = arc_lattice.readings(image, g, d)
    if not grid or grid["lanes"] < 3:
        return
    # A second model must support the needle, the two endpoints, centre
    # and minor scale pitch. It is not given the first model's geometry.
    other = ia.solved(image, rect, net)
    if not other:
        return
    shaft = bl.radial_profiles(image, other)
    if not line_check(other, shaft):
        return
    z = arc_lattice.readings(image, other, shaft)
    if not z or z["lanes"] < 3 or z["side"] != grid["side"] or abs(z["travel"] - grid["travel"]) > 0.032:
        return
    if np.linalg.norm(shaft["tip"] - d["tip"]) > 0.035 * g["w"]:
        return
    if np.max(np.linalg.norm(z["grid"] - grid["grid"], axis=1)) > 0.058 * g["w"]:
        return
    if np.max(abs(np.array([g["f"], other["f"]]) - grid["travel"])) > 0.055:
        return
    magnitude = float(labels["end"])
    if not labels["interior"]:
        return
    if labels["matching"] < 1 and len({r[0] for r in labels["interior"]}) < 2:
        return
    n = grid["side"]
    for j, s, pt, count in labels["interior"]:
        distance = n * float(s) / magnitude
        if abs(distance - round(distance)) > 0.12:
            return
        tick = grid["grid"][int(n + (1 if j else -1) * round(distance))]
        if np.linalg.norm(tick - pt) > 0.21 * g["w"]:
            return
    if not labels["center"]:
        # A partly hidden zero may be reconstructed only from a complete
        # regularly spaced scale, two matching ends, a second equal
        # interval on one side and a physical centre graduation.
        if (
            labels["matching"] < 1
            or min(r[1] for r in labels["anchors"]) < 23
            or min(g["qual"][4], other["qual"][4]) < 0.65
            or min(g["stable"], other["stable"]) < 6
            or n < 5
            or min(q[3] for q in labels["interior"]) < 6
            or min(d["support"], shaft["support"]) < 35
        ):
            return
        # Rule out an ordinary scale starting at the left. The only
        # admissible interior value on a mirrored face decreases towards
        # the centre. The endpoint labels themselves were read separately.
        if not any(
            abs(float(s) * 2 - magnitude) < 0.001 * magnitude for j, s, pt, num in labels["interior"]
        ):
            return
    elif not labels["mid"] or labels["mid"][0] != "0":
        return
    if g["qual"][7] > 0.30 or other["qual"][7] > 0.30 or g["stable"] < 6:
        return
    signed = bl.marks(image, g)
    cert = old.marks(image, g, folder, expired)
    if signed and cert and signed["right"] != cert["right"]:
        return
    fit = dict(
        g=g,
        d=d,
        box=rect,
        ends=labels["anchors"],
        signs=signed or cert,
        word=None,
        f=float((grid["travel"] + z["travel"]) * 0.5),
        zero=labels["center"][0] if labels["center"] else None,
    )
    ans = ia.present(image, {}, fit)
    if not ans or expired():
        return
    gap = grid["index"] - n
    a0, b0 = (gap - 1) * magnitude / n, gap * magnitude / n
    dims = np.asarray(image.shape[1::-1])
    if signed or cert:
        if (signed or cert)["right"] == "-":
            a0, b0 = -a0, -b0
    detail = dict(
        lines=int(2 * n + 1),
        views=grid["lanes"],
        second_views=z["lanes"],
        independent_travel=z["travel"],
        method="observed_uniform_ticks",
        local_values=[a0, b0],
        local_points=(np.asarray([grid["left"], grid["right"]]) / dims).tolist(),
        interior=[
            dict(side=j, text=t, point=(c / dims).tolist(), observations=count)
            for j, t, c, count in labels["interior"]
        ],
        central_mark_derived=not bool(labels["center"]),
    )
    ans["graduation_evidence"]["adjacent_ticks"] = detail
    return dict(ans, read_path="observed_centre_zero_ticks")


def review(image, p, layout, folder, expired):
    if not can_try(p, layout) or expired():
        return p
    from . import scene_route

    if not all((folder / m).is_file() for m in (ia.WEIGHT, bl.WEIGHT, WEIGHT, ia.fr.DIAL, ia.fr.NUMBER)):
        return p
    hits = scene_route.distinct(
        [
            (float(v["score"]), v["bbox"])
            for tag in ("face", "cab")
            for v in layout.get(tag, ())
            if v["score"] > 0.45
        ]
    )
    if len(hits) != 1 or hits[0][0] < 0.52:
        return p
    goal = hits[0][1]
    if p.get("kind") == "digital" and any(
        q["conf"] > 0.68 and not scene_route.common(goal, q["rect"])
        for key in ("raw", "micro")
        for q in layout.get(key, ())
    ):
        return p
    options = ia.rims.boxes(image, p, layout)
    primary, second = (bl.WEIGHT, ia.WEIGHT) if p.get("status") == "candidate" else (ia.WEIGHT, bl.WEIGHT)
    tried = 0
    for strength, box in options:
        if expired():
            break
        if strength < 0.37 or not scene_route.common(goal, box):
            continue
        if tried >= 3:
            break
        tried += 1
        g = ia.solved(image, box, bl.model(folder / primary))
        if not g or g["w"] < 89:
            continue
        d = bl.radial_profiles(image, g)
        if not line_check(g, d):
            continue
        labels = checked_ends(image, folder, box, g, expired)
        if not labels or expired():
            continue
        if p.get("status") == "candidate":
            ans = repeated_scale(image, layout, p, box, g, d, labels, folder, expired)
        else:
            ans = recover(image, box, g, d, labels, bl.model(folder / second), folder, expired)
        if ans and not expired():
            return ans
    return p
