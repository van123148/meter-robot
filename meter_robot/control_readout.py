"""Read process-variable and setpoint labels from the image; a red/green pair is not a label."""

from functools import lru_cache
from pathlib import Path
from itertools import combinations
import math
import cv2
import numpy as np

WEIGHT = "control_legend.torchscript"
VOCAB = ("?", "PV", "SV", "SP", "°C", "°F", "V", "A", "mV", "mA", "µA", "µV", "kV", "kA", "Hz")
ROLES = ("PV", "SV", "SP")
TEMPERATURE = ("°C", "°F")


@lru_cache(maxsize=1)
def model(file):
    from io import BytesIO
    import torch

    return torch.jit.load(BytesIO(Path(file).read_bytes()), map_location="cpu").eval()


def reference_basis(image, row):
    box = row.get("bbox")
    if box is None or len(box) != 4:
        return
    x, y, x2, y2 = np.asarray(box) * np.tile(image.shape[1::-1], 2)
    a, b = x2 - x, y2 - y
    if not (b >= 8 and a >= 5 and 0.25 * b <= a <= 8 * b):
        return
    q = row.get("display_corners")
    u = np.array([1.0, 0.0])
    if q is not None and np.shape(q) == (4, 2):
        z = np.array(q) * image.shape[1::-1]
        d = 0.5 * (z[2] + z[1] - z[0] - z[3])
        w = float(np.linalg.norm(d))
        h = float(np.linalg.norm(0.5 * (z[2] + z[3] - z[0] - z[1])))
        if 0.62 * a <= w <= 1.1 * a and 0.32 * b <= h <= 1.12 * b and d[0] > 0.76 * w and h > 6:
            u, a, b = d / w, w, h
    return np.array([0.5 * (x + x2), 0.5 * (y + y2)]), u, a, b


def around(image, ref, depth=2.65):
    """Use the baseline and height of the observed numeral run. Keep the source transform."""
    center, u, w, h = ref
    step = min(1.72, 78.0 / h)
    width = int(math.ceil((w + 7.4 * h) * step))
    height = int(math.ceil(depth * h * step))
    basis = np.array([[u[0], -u[1]], [u[1], u[0]]]) / step
    offset = center - basis @ np.array([width / 2, height / 2])
    m = np.column_stack((basis, offset))
    data = cv2.warpAffine(
        image,
        m,
        (width, height),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return data, m, step * h, w * step


def glyph_components(a, height):
    """Find letters at either polarity, including an isolated degree sign."""
    gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    k = max(3, int(height * 0.14)) * 2 + 1
    center = cv2.GaussianBlur(gray, (k, k), k / 3.0)
    eq = cv2.createCLAHE(2.0, (max(1, a.shape[1] // 45), 3)).apply(gray)
    edge = cv2.GaussianBlur(eq, (3, 3), 0.61)
    for p, b in enumerate(
        (
            cv2.subtract(gray, center),
            cv2.subtract(center, gray),
            cv2.subtract(edge, cv2.GaussianBlur(edge, (k, k), k / 3.0)),
        )
    ):
        for m in (8, 26, 53) if p == 0 else (14, 36):
            mask = (b >= m).astype("u1")
            labels, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
            out = []
            for x, y, w, h, area in stats[1:]:
                if (
                    area < max(6, height * height * 0.0018)
                    or h < max(3, 0.066 * height)
                    or h > 0.88 * height
                ):
                    continue
                if w < max(2, 0.04 * height) or w > min(3.3 * h, 1.51 * height) or area > 0.94 * w * h:
                    continue
                if x < 1 or x + w >= mask.shape[1] or y < 1 or y + h >= mask.shape[0]:
                    continue
                out.append([int(x), int(y), int(x + w), int(y + h), int(area)])
            yield sorted(out)


def boxes(view, height, width, depth=0.94):
    h, w = view.shape[:2]
    seen = []

    def push(x, y, r, t, parts):
        dx = r - x
        dy = t - y
        if not 0.64 * dy < dx < 2.65 * dy or not max(5.0, 0.118 * height) < dy < 0.91 * height:
            return
        xm = 0.5 * (r + x - w)
        ym = 0.5 * (t + y - h)
        if abs(ym) > depth * height or width * 0.5 - abs(xm) > 0.62 * height:
            return
        a = np.array([x, y, r, t])
        if any(np.max(abs(q - a)) < max(1.3, 0.10 * dy) for q in seen):
            return
        seen.append(a)
        return a, parts

    for components in glyph_components(view, height):
        if len(components) > 130:
            continue
        for j, (x, y, r, t, area) in enumerate(components):
            b = t - y
            for xx, yy, rr, tt, aa in components[j + 1 :]:
                if xx > r + 0.42 * height:
                    break
                dh = tt - yy
                if xx < r - 0.18 * dh or xx - r > 0.60 * max(b, dh):
                    continue
                if min(b, dh) < 0.24 * max(b, dh) or abs(y - yy) > 0.36 * max(b, dh):
                    continue
                if not 0.49 <= (rr - xx) / dh <= 1.4 or (r - x) / b < 0.26:
                    continue
                a = push(x, min(y, yy), rr, max(t, tt), 2)
                if a:
                    yield a
            if (r - x) > 1.08 * b:
                a = push(x, y, r, t, 1)
                if a:
                    yield a


def inspect(view, rectangles, net, expired):
    import torch

    tiles = []
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    for box, parts in rectangles:
        x, y, r, t = box
        for a, b in ((1.60, 1.76), (1.82, 2.0), (1.44, 1.53)):
            ww, hh = (r - x) * a, (t - y) * b
            m = np.array([[ww / 64.0, 0.0, 0.5 * (x + r - ww)], [0.0, hh / 40.0, 0.5 * (y + t - hh)]])
            tiles.append(
                cv2.warpAffine(
                    gray,
                    m,
                    (64, 40),
                    flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            )
    if expired() or not tiles:
        return
    with torch.inference_mode():
        for i in range(0, len(tiles), 72):
            if expired():
                return
            data = torch.from_numpy(np.stack(tiles[i : i + 72])[:, None]).float().div_(255.0)
            prob = net(data).softmax(-1).numpy()
            for j, v in enumerate(prob.reshape(-1, 3, len(VOCAB))):
                score = v.mean(0)
                best = int(score.argmax())
                box, parts = rectangles[i // 3 + j]
                yield VOCAB[best], float(score[best]), float(v[:, best].min()), box, parts


def read(image, row, net, expired, debug=False, extended=False, confirm=None, context=None):
    ref = reference_basis(image, row)
    if not ref or expired():
        return []
    view, m, h, w = around(image, ref, 4.1 if extended else 2.65)
    candidates = []
    for z in boxes(view, h, w, 1.79 if extended else 0.94):
        candidates.append(z)
        if len(candidates) >= 110:
            break
    found = []
    legend_boxes = []
    if confirm:
        from . import side_proof as second

        observations = second.check(view, candidates, confirm, expired)
    else:
        observations = inspect(view, candidates, net, expired)
    for key, avg, low, b, parts in observations:
        if key not in ROLES + TEMPERATURE or avg < (0.19 if debug else 0.8):
            continue
        x, y, r, t = b
        rect = np.array([[x, y], [x, t], [r, t], [r, y]]) @ m[:, :2].T + m[:, 2]
        if (rect < 0).any() or (rect >= image.shape[1::-1]).any():
            continue
        xrel = (0.5 * (x + r) - 0.5 * view.shape[1]) / h
        yrel = (0.5 * (y + t) - 0.5 * view.shape[0]) / h
        bbox = np.r_[rect.min(0), rect.max(0)] / np.tile(image.shape[1::-1], 2)
        legend_boxes.append((b, parts))
        found.append(
            dict(
                token=key,
                score=round(avg, 5),
                floor=round(low, 5),
                bbox=bbox.tolist(),
                side="left" if xrel < 0 else "right",
                dx=round(float(abs(xrel) - 0.5 * w / h), 3),
                dy=round(float(yrel), 3),
                parts=parts,
                aspect=round(float((r - x) / (t - y)), 3),
                scale=round(float((t - y) / h), 3),
            )
        )
    if context and found:
        from . import role_context as label

        roles = [i for i, q in enumerate(found) if q["token"] in ROLES]
        if roles:
            # Score the uncut neighbourhood of each selected crop, including
            # any suffix to the right (PV1, SV2, PV/ST etc).
            p = [legend_boxes[i] for i in roles]
            summary = label.read(view, p, context, expired)
            if len(summary) != len(roles):
                return []
            for i, s in zip(roles, summary):
                key = found[i]["token"]
                found[i]["context"] = s[key][0]
                found[i]["outside"] = s["?"][0]
                found[i]["context_peak"] = s[key][1]
    return sorted(found, key=lambda e: -e["score"])


def compatible_legend(z, token):
    if z["token"] != token or z["score"] < 0.94 or z["floor"] < 0.73:
        return False
    if not (0.121 <= z["scale"] <= 0.83 and -0.08 <= z["dx"] <= 3.32 and abs(z["dy"]) <= 0.93):
        return False
    if z["parts"] == 1 and (z["score"] < 0.974 or z["floor"] < 0.9):
        return False
    return 1.08 <= z["aspect"] <= 2.38


def pair_score(a, b, top, bot, wh):
    if a["token"] == "PV" and b["token"] in ("SV", "SP"):
        return oriented_score(a, b, top, bot, wh)
    if b["token"] == "PV" and a["token"] in ("SV", "SP"):
        return oriented_score(b, a, bot, top, wh)


def oriented_score(a, b, top, bot, wh):
    """Label columns follow the same physical side, cap height and line pitch."""
    if a["side"] != b["side"]:
        return
    if not (compatible_legend(a, "PV") and (compatible_legend(b, "SP") or compatible_legend(b, "SV"))):
        return
    if max(a["score"], b["score"]) < 0.976 or a["parts"] + b["parts"] < 3:
        return

    def props(box):
        x, y, r, t = np.tile(wh, 2) * box
        return np.array([(x + r) * 0.5, (y + t) * 0.5]), r - x, t - y

    p, x1, h1 = props(a["bbox"])
    s, x2, h2 = props(b["bbox"])
    c1, w1, t1 = props(top["bbox"])
    c2, w2, t2 = props(bot["bbox"])
    if min(h1, h2) < 0.57 * max(h1, h2) or min(x1, x2) < 0.56 * max(x1, x2):
        return
    if min(t1, t2) < 0.42 * max(t1, t2):
        return
    if abs(s[0] - p[0]) > max(0.82 * max(x1, x2), 0.46 * abs(s[1] - p[1])):
        return
    if not (0.54 * max(t1, t2) < abs(c2[1] - c1[1]) < 3.2 * max(t1, t2)):
        return
    if not 0.51 < (s[1] - p[1]) / (c2[1] - c1[1]) < 1.58:
        return
    if abs((s[1] - p[1]) - (c2[1] - c1[1])) > 0.89 * max(t1, t2):
        return
    if abs(c1[0] - c2[0]) > 0.76 * max(w1, w2) + 0.19 * max(t1, t2):
        return
    if min(c1[0] + w1 * 0.5, c2[0] + w2 * 0.5) < max(c1[0] - w1 * 0.5, c2[0] - w2 * 0.5) - 0.12 * min(
        w1, w2
    ):
        return
    return (
        min(a["score"], b["score"])
        + 0.4 * min(a["floor"], b["floor"])
        - 0.08 * abs(a["dy"] - b["dy"])
        - 0.1 * abs(s[0] - p[0]) / max(x1, x2)
    )


def paired_rows(image, rows, proof):
    options = []
    for i, j in combinations(range(len(rows)), 2):
        if not (proof[i] and proof[j]):
            continue
        if rows[i]["bbox"][1] > rows[j]["bbox"][1]:
            i, j = j, i
        valid = []
        for a in proof[i]:
            for b in proof[j]:
                strength = pair_score(a, b, rows[i], rows[j], image.shape[1::-1])
                if strength is not None:
                    valid.append((strength, a, b))
        if valid:
            _, a, b = max(valid, key=lambda z: z[0])
            options.append((i, j, a, b) if a["token"] == "PV" else (j, i, b, a))
    # Do not choose a setpoint in another nearby PID block when either is ambiguous.
    for i, j, a, b in options:
        if all((ii, jj) == (i, j) or {i, j}.isdisjoint((ii, jj)) for ii, jj, _, _ in options):
            yield i, j, a, b


def temp_symbol(z):
    return (
        z["token"] in TEMPERATURE
        and z["side"] == "right"
        and z["parts"] == 2
        and z["floor"] > 0.924
        and z["score"] > 0.976
        and 0.147 < z["scale"] < 0.746
        and -0.38 < z["dx"] < 1.41
        and -0.89 < z["dy"] < 0.112
        and 0.81 < z["aspect"] < 1.76
    )


def inspect_isolated(view, items, net, expired):
    """Check glyphs beside borders or other bright symbols without those neighbours."""
    import torch

    tiles = []
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    for box, parts in items:
        x, y, r, t = box
        for a, b in ((1.60, 1.76), (1.84, 2.0), (1.48, 1.59)):
            ww, hh = (r - x) * a, (t - y) * b
            m = np.array([[ww / 64.0, 0.0, 0.5 * (x + r - ww)], [0.0, hh / 40.0, 0.5 * (y + t - hh)]])
            tile = cv2.warpAffine(
                gray,
                m,
                (64, 40),
                flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            dx = int(32 * (1.0 - 1 / a) - 2)
            dy = int(20 * (1.0 - 1 / b) - 2)
            pad = np.ones_like(tile, "u1")
            pad[dy:-dy, dx:-dx] = 0
            edge = cv2.dilate(1 - pad, np.ones((5, 5), "u1")) & pad
            m = np.median(tile[edge != 0])
            tile[pad.astype(bool)] = m
            tiles.append(tile)
    if not tiles or expired():
        return
    with torch.inference_mode():
        for i in range(0, len(tiles), 72):
            if expired():
                return
            data = torch.from_numpy(np.stack(tiles[i : i + 72])[:, None]).float().div_(255.0)
            prob = net(data).softmax(-1).numpy()
            for j, v in enumerate(prob.reshape(-1, 3, len(VOCAB))):
                score = v.mean(0)
                best = int(score.argmax())
                box, parts = items[i // 3 + j]
                yield VOCAB[best], float(score[best]), float(v[:, best].min()), box, parts
