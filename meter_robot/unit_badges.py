"""Unit evidence from two neighboring bench displays.

A V inside C.V. is a constant-voltage lamp, not a suffix. Keep the context to
the left of each symbol. Do not infer the order or prefix from the readings.
"""

import io
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2
from .instrument_scene import valid_box, same

WEIGHT = "unit_badge.torchscript"
SYM = ("?", "V", "A", "(V)", "(A)")


@lru_cache(maxsize=1)
def model(f):
    import torch

    return torch.jit.load(io.BytesIO(Path(f).read_bytes()), map_location="cpu").eval()


def patch(image, d):
    b = d.get("display_corners")
    size = np.asarray(image.shape[1::-1])
    if np.shape(b) != (4, 2):
        if not valid_box(d.get("bbox")):
            return
        x, t, r, b = d["bbox"]
        b = [[x, t], [r, t], [r, b], [x, b]]
    pts = np.float32(np.asarray(b) * size)
    if not np.isfinite(pts).all() or not cv2.isContourConvex(pts):
        return
    u = 0.5 * (pts[1] - pts[0] + pts[2] - pts[3])
    v = 0.5 * (pts[2] - pts[1] + pts[3] - pts[0])
    w, h = np.linalg.norm(u), np.linalg.norm(v)
    if not 0.6 * h < w < 6 * h or h < 10 or u[0] * v[1] - u[1] * v[0] < 0.78 * w * h:
        return
    row = round(w * 64 / h)
    # Affine averaging avoids perspective extrapolation from a tiny display.
    src = np.column_stack([u / row, v / 64])
    mat = np.column_stack([src, pts.mean(0) - src @ np.array([77 + row / 2, 152])])
    target = (row + 208, 308)
    a = cv2.warpAffine(image, mat, target, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=1)
    b, g, r = cv2.split(a)
    return (cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.min(cv2.min(b, g), r), mat, row, h)


def chips(view, box):
    x, y, l, t = box
    m = x + (l - 1) * 0.5
    n = y + (t - 1) * 0.5
    for sx, sy in ((1.0, 1.0), (0.89, 0.87), (1.12, 1.10), (1.0, 0.87), (1.07, 1.01)):
        h = (0.84 * t + 0.16 * l) * sy
        k = 85.0 * h / 46.0 / 36.0
        a = np.float32([[k * sx, 0.0, m - (98.0 * 64 / 169 - 0.5) * k * sx], [0.0, k, n - 17.5 * k]])
        yield cv2.warpAffine(
            view, a, (64, 36), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=1
        )


def possible(view, w, h, *, nearby=False):
    # Coordinates in the upright row plane. Blob centres are relative to digit height.
    sigma = 18
    bg = cv2.GaussianBlur(view, (0, 0), sigma)
    high = float(np.percentile(view[120:184, 77 : 77 + w], 92))
    for polarity in (1, -1):
        a = cv2.subtract(view, bg) if polarity > 0 else cv2.subtract(bg, view)
        levels = (12, 18, 25, 34, 53, 80, 107) if nearby else (13, 26, 45, 74, 116)
        for cut in levels:
            if cut > high + 24:
                continue
            _, _, st, _ = cv2.connectedComponentsWithStats(np.uint8(a >= cut))
            for x, y, l, t, n in st[1:]:
                if not (5 <= t <= 24 if nearby else 11 <= t <= 39):
                    continue
                if not 0.51 < l / t < 1.53 or n < 0.123 * l * t:
                    continue
                if min(t, l) * h / 64 < 3.6:
                    continue
                fo = (x + 0.5 * l - 77) / w
                diff = (x + 0.5 * l - 77 - w) / 64
                vo = (y + 0.5 * t - 120) / 64
                if nearby:
                    if not 0.116 < fo < 0.973:
                        continue
                    if 0.94 < vo < 1.374:
                        side = "below"
                    elif -0.42 < vo < 0.105:
                        side = "above"
                    else:
                        continue
                elif 0.205 < fo < 0.795 and 1.188 < vo < 2.176:
                    side = "below"
                elif 0.205 < fo < 0.795 and -1.169 < vo < -0.185:
                    side = "above"
                elif 0.032 < diff < 0.943 and 0.12 < vo < 1.084:
                    side = "right"
                else:
                    continue
                yield tuple(map(int, (x, y, l, t))), side, cut, polarity, float(n / (l * t))


def proposals(image, d, *, nearby=False):
    data = patch(image, d)
    if data is None:
        return
    gray, low, mat, w, h = data
    seen = set()
    for mode, v in enumerate((gray, low)):
        for rect, side, cut, pol, fill in possible(v, w, h, nearby=nearby):
            x, y, l, t = rect
            if (mode, rect) in seen:
                continue
            seen.add((mode, rect))
            q = np.float32([[x, y], [x + l, y], [x + l, y + t], [x, y + t]]) @ mat[:, :2].T + mat[:, 2]
            q = q / image.shape[1::-1]
            bbox = np.r_[q.min(0), q.max(0)].tolist()
            if not valid_box(bbox):
                continue
            offset = float((x + l * 0.5 - 77) / w - 0.5)
            gap = float((x + l * 0.5 - 77 - w) / 64 if side == "right" else (y + t * 0.5 - 152) / 64)
            yield (
                dict(
                    box=rect,
                    side=side,
                    mode=mode,
                    fill=round(fill, 4),
                    cut=cut,
                    polarity=pol,
                    bbox=bbox,
                    offset=round(offset, 4),
                    gap=round(gap, 4),
                    height=round(float(t * h / 64.0), 2),
                ),
                v,
            )


def scores(image, d, net, expired, *, nearby=False):
    import torch

    batch = []
    meta = []
    for info, v in proposals(image, d, nearby=nearby):
        if expired():
            return []
        batch.extend(chips(v, info["box"]))
        info["direction"] = stroke_direction(v, info["box"], not nearby and info["side"] != "right")
        meta.append(info)
        if len(meta) >= 96:
            break
    if not batch:
        return []
    p = []
    with torch.inference_mode():
        for j in range(0, len(batch), 96):
            if expired():
                return []
            x = torch.from_numpy(np.stack(batch[j : j + 96]))[:, None, :, :].float() / 255.0
            p.extend(net(x).softmax(-1).numpy())
    out = []
    for v, info in zip(np.asarray(p).reshape(-1, 5, len(SYM)), meta):
        k = int(v.mean(0).argmax())
        if k == 0:
            continue
        support = v[:, k]
        out.append(
            dict(
                info,
                token=SYM[k],
                mean=round(float(support.mean()), 5),
                floor=round(float(support.min()), 4),
                strong=int(np.sum(support > 0.96)),
            )
        )
    return sorted(out, key=lambda q: -q["mean"])


def clustered(items, side):
    result = []
    for z in items:
        if z["side"] != side or z["mean"] < 0.84 or z["floor"] < 0.62:
            continue
        circ = z["token"].startswith("(")
        if circ != (side != "right"):
            continue
        if circ:
            if abs(z["offset"]) > 0.142 or not 0.64 < abs(z["gap"]) < 1.23:
                continue
            if not 0.23 < z["fill"] < 0.84:
                continue
        elif not 0.05 < z["gap"] < 0.575:
            continue
        hits = [
            q
            for q in items
            if q["token"] == z["token"]
            and q["side"] == side
            and same(z["bbox"], q["bbox"])
            and q["mean"] > 0.79
            and q["floor"] > 0.47
        ]
        if len(hits) < 2 or len({q["mode"] for q in hits}) < 2:
            continue
        if any(
            q["mean"] > 0.68
            and q["token"].strip("()") != z["token"].strip("()")
            and same(z["bbox"], q["bbox"])
            for q in items
        ):
            continue
        if not any(same(y["bbox"], z["bbox"]) for y in result):
            result.append(dict(z, observations=len(hits)))
    if len(result) == 1:
        return result[0]


def pairable(a, b):
    ma, mb = a["mean"], b["mean"]
    if a["token"] == b["token"] or a["side"] != b["side"]:
        return False
    circ = a["side"] != "right"
    if min(ma, mb) < (0.884 if circ else 0.90) or max(ma, mb) < (0.95 if circ else 0.972):
        return False
    if abs(a["gap"] - b["gap"]) > 0.29 or min(a["height"], b["height"]) < 0.69 * max(
        a["height"], b["height"]
    ):
        return False
    if circ and abs(a["offset"] - b["offset"]) > 0.12:
        return False
    if a["polarity"] != b["polarity"]:
        return False
    for q in (a, b):
        sign = q.get("direction")
        if sign is None or sign * (1 if q["token"].strip("()") == "A" else -1) < 0.095:
            return False
    if not circ:
        if min(a["height"], b["height"]) < 4:
            return False
        if min(a["floor"], b["floor"]) < 0.72:
            return False
    return True


def reason(d, q):
    u = d.get("unit")
    if u is None:
        return "missing"
    if u == q["token"].strip("()"):
        return "known" if same(d.get("unit_bbox"), q["bbox"]) else None
    if u not in ("A", "V") or q["side"] != "below" or q["mean"] < 0.948 or q["observations"] < 3:
        return
    if d.get("unit_evidence") != "associated_led_caption" or not valid_box(d.get("unit_bbox")):
        return
    prev = d.get("unit_checks") or {}
    if prev.get("position") != "above" or q["height"] < 8:
        return
    if d["unit_bbox"][3] >= d["bbox"][1]:
        return
    # A matching symbol from the other display is still required by pair_checks.
    return "different"


def distinct(d):
    return (
        d.get("kind") == "digital"
        and d.get("read_path")
        in (
            "control_window",
            "small_luminous_digits",
            "perspective_led_row",
            "led_row_color_ctc",
            "led_panel_visible_window",
        )
        and valid_box(d.get("bbox"))
        and d.get("unit") in (None, "V", "A")
        and not any(
            d.get(k)
            for k in (
                "controller_legends",
                "role",
                "review_required",
                "unit_multiplier",
                "lead_evidence",
                "unit_conflict",
                "selector_evidence",
                "input_ports",
                "alarm",
                "channels",
                "optical_only",
                "acceptance_passed",
                "display_state",
            )
        )
    )


def geometry(d, e, size):
    x, y, a, b = np.array(d["bbox"]) * np.tile(size, 2)
    u, v, p, q = np.array(e["bbox"]) * np.tile(size, 2)
    h = b - y
    j = q - v
    w = a - x
    l = p - u
    if min(h, j) < 10 or min(h, j) < 0.59 * max(h, j) or min(w, l) < 0.46 * max(w, l):
        return
    if x < p and u < a and min(p, a) - max(x, u) > 0.62 * min(w, l):
        if 0.20 * min(h, j) < max(v - b, y - q) < 3.24 * max(h, j):
            return "stack"
    elif min(b, q) - max(y, v) > 0.5 * min(h, j) and 0.2 * min(h, j) < max(u - a, x - p) < 3.27 * max(
        h, j
    ):
        return "beside"


def labels(image, d, e, first, second):
    alignment = geometry(d, e, image.shape[1::-1])
    if not alignment:
        return
    options = []
    for side in ["below", "above"] if alignment == "stack" else ["right"]:
        a = clustered(first, side)
        b = clustered(second, side)
        if not a or not b or not pairable(a, b):
            continue
        if alignment == "beside":
            # The two suffixes must occupy the same baseline relative to their rows.
            def level(q, label):
                return (q["bbox"][1] + q["bbox"][3] - 2 * label["bbox"][1]) / (
                    2 * (label["bbox"][3] - label["bbox"][1])
                )

            if abs(level(a, d) - level(b, e)) > 0.25:
                continue
        elif same(a["bbox"], b["bbox"]):
            continue
        flags = [reason(d, a), reason(e, b)]
        if not all(flags) or flags == ["known", "known"]:
            continue
        if "different" in flags:
            if "known" not in flags:
                continue
            # At the second position an independent transcription must already
            # match the print. Require high confidence on the replacement itself.
            replace = (a, b)[flags.index("different")]
            if replace["floor"] < 0.915 or min(a["floor"], b["floor"]) < 0.70:
                continue
            if d.get("unit") != e.get("unit"):
                continue
        options.append((a, b, flags))
    if len(options) == 1:
        return options[0]


def amend(old, q, why):
    from .measurement_units import inspection_result, UNIT_QUANTITY

    if why == "known":
        return old
    unit = q["token"].strip("()")
    checks = {
        k: q[k]
        for k in ("token", "mean", "floor", "observations", "side", "height", "direction", "context")
    }
    if why == "different":
        checks["conflicting_indicator"] = dict(
            unit=old["unit"], bbox=old["unit_bbox"], source=old["unit_evidence"]
        )
    d = dict(
        old,
        unit=unit,
        unit_bbox=q["bbox"],
        unit_evidence="paired_display_caption",
        unit_checks=checks,
        reading_basis="with_unit",
        estimate_only=True,
        alarm=None,
        acceptance_passed=False,
        measurements=[],
        quantity=UNIT_QUANTITY[unit],
        instrument_type="voltmeter" if unit == "V" else "ammeter",
    )
    for k in ("unit_source", "instrument_type_source", "unit_confidence", "unit_multiplier"):
        d.pop(k, None)
    return inspection_result(d)


def review(image, prior, folder, expired):
    from . import verify_caption as complete
    from .panel_roles import valid_input, result_pack

    if expired() or not prior.get("instruments") or not valid_input(prior):
        return prior
    items = prior["instruments"]
    if not 2 <= len(items) <= 8:
        return prior
    keys = [i for i, d in enumerate(items) if distinct(d) and valid_input(d)]
    if len(keys) < 2:
        return prior
    f = Path(folder) / WEIGHT
    if not f.is_file():
        return prior
    potentials = []
    for a, i in enumerate(keys):
        for j in keys[a + 1 :]:
            if not geometry(items[i], items[j], image.shape[1::-1]):
                continue
            if items[i].get("unit") and items[j].get("unit") and items[i]["unit"] != items[j]["unit"]:
                continue
            potentials.append((i, j))
    if len(potentials) != 1:
        return prior
    i, j = potentials[0]
    net = model(f)
    first = scores(image, items[i], net, expired)
    if not first or expired():
        return prior
    second = scores(image, items[j], net, expired)
    if expired():
        return prior
    proof = labels(image, items[i], items[j], first, second)
    if not proof:
        return prior
    a, b, flags = proof
    result = list(items)
    for m, label in zip((i, j), (a, b)):
        extra = complete.corroborate(image, items[m], label, folder, expired)
        if not extra:
            return prior
        label["context"] = extra
    result[i] = amend(items[i], a, flags[0])
    result[j] = amend(items[j], b, flags[1])
    if expired():
        return prior
    return result_pack(prior, result, [])


def stroke_direction(view, rectangle, circled):
    """Verify the orientation of the apex in A vs V, independent of the classifier.
    A white background inside a badge should form a light wedge near the open
    end. Use the left and right lobes as background for a central strip.
    """
    x, y, l, t = rectangle
    roi = cv2.resize(view[y : y + t, x : x + l].astype("f"), (45, 45), interpolation=1)
    lo, hi = np.percentile(roi, [5, 94])
    if hi - lo < 16:
        return
    roi = np.clip((roi - lo) / (hi - lo), 0.0, 1.0)
    if circled:
        edge = np.mean(roi.ravel()[[0, 44, -1, -45]])
        if np.mean(roi[8:37, 8:37]) < edge + 0.12:
            return
        roi = 1.0 - roi

    def measure(tile):
        mid = tile[:, 18:27].mean()
        lobes = (tile[:, 8:15].mean() + tile[:, 30:37].mean()) * 0.5
        return mid - lobes

    u = measure(roi[8:17])
    v = measure(roi[28:37])
    return round(float(u - v), 4)
