"""Optical evidence on single-scale instruments, without using a station or an expected value.

All boxes are normalized to the input frame. Point estimates, including the
optical centre and individual tick associations, are in the native pixel grid.
"""

import numpy as np
from . import moving_hand as hand, round_face as dial, graduations as symbols
from .instrument_scene import valid_box
from .measurement_units import UNIT_QUANTITY

from .optical_inference import load as model


def allowed(p, layout):
    if not layout or p.get("status") not in ("candidate", "unreadable", "multi_display"):
        return False
    if p.get("kind") in ("pointer", "mixed"):
        return True
    if p.get("value") is not None or p.get("status") != "unreadable":
        return False
    if p.get("kind") not in ("unknown", "digital") or p.get("channels") or p.get("instruments"):
        return False
    return any(z["score"] >= 0.59 for typ in ("face", "cab") for z in layout.get(typ, []))


def boxes(image, p, layout):
    wh = np.array(image.shape[1::-1])
    proposals = []

    def add(b, source, prob):
        if isinstance(b, dict):
            b = b.get("bbox")
        if not valid_box(b):
            return
        width, height = (np.asarray(b[2:]) - b[:2]) * wh
        if not (min(width, height) >= 29 and max(width, height) >= 58 and 0.41 < width / height < 4.7):
            return
        center = (np.array(b[2:]) + b[:2]) * 0.5
        diag = max(width, height)
        if any(
            np.linalg.norm((c - center) * wh) < 0.076 * diag and 0.865 < diag / s < 1.15
            for _, _, c, s, _ in proposals
        ):
            return
        proposals.append((list(b), source, center, diag, prob))

    obs = [
        (f, z["score"], z["bbox"]) for f in ("face", "cab") for z in layout.get(f, []) if z["score"] > 0.375
    ]
    for f, prob, b in sorted(obs, key=lambda x: -x[1])[:14]:
        add(b, f, prob)
    ps = p.get("instruments") or [p]
    for v in ps[:8]:
        if v.get("kind") == "pointer":
            for tag in ("target_face", "proposal_bbox", "bbox"):
                add(v.get(tag), "reader", 0.55)
    for d in (p.get("channels") or [])[:6]:
        if d.get("role") == "instrument":
            add(d.get("bbox"), "region", 0.48)
    family = (layout.get("family") or {}).get("family")
    evidence = p["kind"] == "pointer" and (
        p.get("status") == "unreadable"
        or any(
            v.get("read_path") == "local_angular_bracket" or UNIT_QUANTITY.get(v.get("unit")) == "pressure"
            for v in ps
        )
    )
    if not proposals or (evidence or family == "pointer") and len(proposals) < 8:
        for b in dial.circles(image):
            add(b, "circle", 0.38)
    if (
        not proposals
        or family == "pointer"
        and all(t[3] < 0.47 * min(wh) for t in proposals)
        and len(proposals) <= 2
    ):
        add([0.0, 0.0, 1.0, 1.0], "frame", 0.34)
    return proposals[:20]


def admit(g, isround):
    if not g:
        return
    z = g["points"]
    s = g["side"]
    h = g["support"]
    p = g["probs"]
    scatter = g["spread"]
    q = g["signals"]
    v = np.linalg.norm(z[1] - z[0]) / s
    u = np.linalg.norm(z[1] - z[3]) / s
    if not 0.132 < v < 1.13 or h[1] < 2 or p[1] < 0.229 or scatter[1] > 0.068:
        return
    if isround:
        if (
            not 0.159 < v < 0.618
            or scatter[0] > 0.044
            or h[0] < 3
            or p[0] < 0.36
            or np.linalg.norm(z[0] - g["center"]) > 0.233 * s
        ):
            return
        witnesses = [0, 1, 3]
        prior = 0.74 + 0.12 * q[0] + 0.14 * q[15]
        shape = 1.0 - min(0.44, abs(v - 0.357) * 1.21)
    else:
        if not 0.085 < u < 0.63 or h[3] < 2 or p[3] < 0.275 or scatter[3] > 0.125:
            return
        witnesses = [1, 3, 4, 5]
        prior = 0.55 + 0.45 * q[0]
        shape = 1.0
    # Scoring chooses among repeated proposals only. A score never supplies a value.
    evidence = np.mean(p[witnesses] * np.minimum(1, h[witnesses] / 3.4) / (1 + scatter[witnesses] * 18))
    return float(evidence * prior * shape)


def point_candidates(image, p, layout, folder, expired):
    if not allowed(p, layout):
        return []
    views = boxes(image, p, layout)
    if not views or expired():
        return []
    odd = []
    for isround, fn, npoints in [(False, hand.WEIGHT, 14), (True, dial.WEIGHT, 24)]:
        path = folder / fn
        if not path.is_file() or expired():
            return []
        net = model(path)
        for b, source, center, span, confidence in views:
            if expired():
                return []
            w, h = np.subtract(b[2:], b[:2]) * np.array(image.shape[1::-1])
            if isround and (not 0.52 < w / h < 1.94 or min(w, h) < 43):
                continue
            g = hand.geometry(net, image, b, expired, count=npoints)
            a = admit(g, isround)
            if not a or a < 0.102:
                continue
            del g["samples"], g["confidence"]
            g.update(round=isround, strength=a, proposed=source, proposal_score=confidence)
            odd.append(g)
    return odd


def distinct(proposals):
    # Keep the two geometries when both see the same axis. Share label extraction per box.
    ret = []
    picked = []
    for g in sorted(proposals, key=lambda x: -x["strength"]):
        s = g["side"]
        a = g["points"]
        idx = g["round"]

        def same(t):
            if idx != t["round"]:
                return False
            z = t["points"]
            return (
                np.linalg.norm(z[1] - a[1]) < 0.089 * s
                and np.linalg.norm(z[3] - a[3]) < 0.094 * s
                and np.linalg.norm(t["center"] - g["center"]) < 0.168 * s
                and 0.69 < t["side"] / s < 1.46
            )

        if any(same(h) for h in ret):
            continue
        box = list(g["box"])
        if box not in picked:
            if len(picked) >= 10:
                continue
            picked.append(box)
        ret.append(g)
    return ret


def descriptors(image, p, layout, folder, expired):
    candidates = distinct(point_candidates(image, p, layout, folder, expired))
    if (
        not candidates
        or expired()
        or not all((folder / t).is_file() for t in (symbols.WEIGHT, symbols.LOCAL))
    ):
        return []
    net = model(folder / symbols.WEIGHT)
    ink = model(folder / symbols.LOCAL)
    out = []
    jobs = {}
    for g in candidates:
        if expired():
            return []
        box = tuple(g["box"])
        if box not in jobs:
            d = symbols.decode(net, image, g, expired, True)
            if d and len(d["rows"]) >= 2:
                d = symbols.recheck(ink, image, d, expired, True)
            jobs[box] = d
        d = jobs[box]
        if not d or not any("optical" in r for r in d["rows"]):
            continue
        out.append(dict(g=g, d=d))
    return out
