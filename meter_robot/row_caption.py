"""Detect an explicit unit and a status label around a single number.

Work in local digit heights. Caption inference sees only pixels, never the
decoded text, type or range. Repeat at perturbed alignments, fuse repeated
geometry and check the proposed words in full resolution source pixels.
"""

from collections import Counter
import numpy as np
import cv2
from . import row_letters as ink, imprint as ip, display_annunciators as ann
from .instrument_scene import valid_box

WEIGHT = "row_caption.torchscript"
UNITS = (
    "? V A mV mA µV µA kV kA °C °F % Ω kΩ MΩ F mF µF nF pF Hz kHz "
    "W mW µW kW Wh kWh bar mbar Pa kPa MPa psi VA rpm U"
).split()
MODES = (
    "? PV SV MAX MIN AVG HOLD SET OUT IN TEMP POWER CURRENT VOLTAGE AUX DC AC LIMIT AUTO DCV DCA".split()
)

from .optical_inference import load as load


def tiles(image, row):
    # First and last perspectives check the association independently of
    # the median quadrilateral. Limit the search to the nearest legends.
    for index, (s, x, y, tilt) in enumerate(
        (
            (1.0, 0.0, 0.0, 0.0),
            (0.899, -0.058, 0.05, 0.03),
            (1.135, 0.08, -0.018, -0.028),
            (1.067, -0.026, -0.062, 0.019),
            (0.982, 0.046, 0.06, -0.032),
        )
    ):
        source = row
        if index >= 3 and len(row["g"]) >= 2:
            d = row["g"][0 if index == 3 else min(len(row["g"]) - 1, 3)]
            r = ink.describe([d], row["wh"])
            if r and 0.86 < r["h"] / row["h"] < 1.20 and r["dir"] @ row["dir"] > 0.976:
                source = r
        basis = source["axes"] @ np.array([[s, -tilt], [tilt, s]])
        u = source["center"] + source["axes"] @ [x, y]
        m = np.column_stack([basis / 28.0, u - basis @ [4.0, 2.0]])
        view = cv2.warpAffine(
            image,
            m,
            (224, 112),
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        yield view, (index, m)


def decode(net, batch, transforms):
    import torch

    with torch.inference_mode():
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float().div_(255.0)
        raw, tok = net(x)
        p = raw[:, :2].sigmoid()
        n, c, y, x = torch.where((p >= 0.215) & (p == torch.nn.functional.max_pool2d(p, 3, 1, 1)))
        if not n.numel():
            return []
        loc = raw[n, :, y, x].numpy()
        v = tok[n, :, y, x]
        up = v[:, : len(UNITS)].softmax(1).numpy()
        mp = v[:, len(UNITS) :].softmax(1).numpy()
        heat = p[n, c, y, x].numpy()
    out = []
    for t, (j, k, iy, ix) in enumerate(zip(n.tolist(), c.tolist(), y.tolist(), x.tolist())):
        pc = (up, mp)[k][t]
        a = int(pc.argmax())
        token = (UNITS, MODES)[k][a]
        if token == "?" or pc[a] < 0.30:
            continue
        j0, (view, m) = transforms[j]
        xo, yo, logw, logh = loc[t, 2 + k * 4 : 6 + k * 4]
        if not (-3.9 < logw < 1.5 and -3.7 < logh < 0.3 and abs(xo) < 0.95 and abs(yo) < 0.95):
            continue
        xy = m @ [4 * (ix + 0.5 + xo), 4 * (iy + 0.5 + yo), 1]
        dx = m[:, 0] * (28 * np.exp(logw))
        dy = m[:, 1] * (28 * np.exp(logh))
        if min(np.linalg.norm(dx), np.linalg.norm(dy)) < 2.35:
            continue
        out.append(
            (
                j0,
                dict(
                    view=view,
                    kind=k,
                    token=token,
                    heat=float(heat[t]),
                    p=float(pc[a]),
                    region=np.array([xy, dx, dy]),
                ),
            )
        )
    return out


def group(row, obs):
    clusters = []
    for v in sorted(obs, key=lambda q: -q["heat"] * q["p"]):
        x, dx, dy = v["region"]
        uv = ink.inside(row, x)
        if abs(uv[1]) > 1.85 or abs(uv[0]) > row["aspect"] * 0.50 + 2.2:
            continue
        if abs(uv[0]) < row["aspect"] * 0.50 - 0.43 and abs(uv[1]) < 0.44:
            continue

        def same(lead):
            if v["kind"] != lead["kind"]:
                return False
            p, u, t = lead["region"]
            return np.linalg.norm(p - x) < max(0.119 * row["h"], 0.365 * np.linalg.norm(dy + t))

        cluster = next((cl for cl in clusters if same(cl[0])), None)
        if cluster is None:
            clusters.append([v])
        elif not any(w["view"] == v["view"] for w in cluster):
            cluster.append(v)
    result = []
    for cl in clusters:
        score = Counter()
        for v in cl:
            score[v["token"]] += v["heat"] * v["p"]
        key, power = score.most_common(1)[0]
        sel = [v for v in cl if v["token"] == key]
        n = len(sel)
        high = sum(t["heat"] > 0.60 and t["p"] > 0.88 for t in sel)
        if not high and n < 2 or power < 0.64:
            continue
        region = np.median([z["region"] for z in sel], axis=0)
        xy, dx, dy = region
        pos = ink.inside(row, xy)
        size = (np.abs(dx) + np.abs(dy)) * 0.5
        box = np.clip(np.r_[xy - size, xy + size] / np.tile(row["wh"], 2), 0.0, 1.0).tolist()
        if not valid_box(box):
            continue
        obj = dict(
            code=key,
            rect=box,
            n=n,
            high=high,
            share=round(power / sum(score.values()), 4),
            heat=round(float(np.mean([v["heat"] for v in sel])), 4),
            prob=round(float(np.mean([v["p"] for v in sel])), 4),
            dx=round(float(pos[0]), 4),
            dy=round(float(pos[1]), 4),
            width=round(float(np.linalg.norm(dx) / row["h"]), 4),
            height=round(float(np.linalg.norm(dy) / row["h"]), 4),
            kind="unit" if not sel[0]["kind"] else "state",
        )
        result.append((obj, region))
    return sorted(result, key=lambda t: -(t[0]["n"] + t[0]["high"] + t[0]["heat"]))[:5]


def observe(image, groups, observations, filtered, folder, expired):
    from . import display_words as dw

    wanted = set(filtered)
    for e in observations:
        a = e.get("read") or {}
        b = e.get("verified") or {}
        if max(a.get("votes", 0), b.get("votes", 0)) >= 3:
            wanted.add(e["index"])
    wh = np.array(image.shape[:2][::-1])
    samples = []
    meta = []
    rows = {}
    for j in sorted(wanted)[:14]:
        if expired():
            return {}
        g = groups[j]
        d = g[0]
        if d["conf"] < 0.592 or len(g) < 2 or d["height"] < 8.0:
            continue
        info = ink.describe(g, wh)
        if not info:
            continue
        rows[j] = dict(info, g=g, outputs=[])
        for view, u in tiles(image, rows[j]):
            samples.append(view)
            meta.append((j, u))
    if not samples:
        return {}
    net = load(folder / WEIGHT)
    for start in range(0, len(samples), 12):
        if expired():
            return {}
        out = decode(net, samples[start : start + 12], meta[start : start + 12])
        for j, v in out:
            rows[j]["outputs"].append(v)
    boxes = []
    items = []
    results = {}
    for j, row in rows.items():
        for o, (xy, dx, dy) in group(row, row["outputs"]):
            poly = xy + np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ np.stack([dx, dy]) * 0.5
            if not ip.variants(ip.from_box(poly), False):
                continue
            boxes.append([dict(unit=dict(poly=poly))])
            items.append((j, o))
    if not items or expired():
        return {}
    glyphs = dw.printed(ip.load(folder / ip.WEIGHT), ann.load(folder / ann.WEIGHT), image, boxes, expired)
    if expired():
        return {}
    for (j, o), checks in zip(items, glyphs):
        if checks:
            v = checks[0]
            o.update(
                {k: v[k] for k in ("local", "count", "verified", "word", "prob", "strong") if k != "prob"},
                glyph_prob=v["prob"],
            )
        results.setdefault(j, []).append(o)
    return results
