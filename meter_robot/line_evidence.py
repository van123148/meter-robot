"""Independent row readings with optical support for decimal point and sign."""

from . import electrode_strip as es, decimal_readout as dr

from .optical_inference import load as load


def suitable(g):
    t = g[0]
    if t["conf"] < 0.392 or min(t["width"], t["height"]) < 7.6 or t["size"] < 5.85:
        return False
    if len(g) < 2 and t["conf"] < 0.664:
        return False
    if t["width"] < 0.30 * t["height"] or t["width"] > 7.35 * t["height"]:
        return False
    return True


def initial(image, groups, folder, expired):
    """Keep the row map as geometry only. Cross-read actual source pixels."""
    cases = [(j, g) for j, g in enumerate(groups) if suitable(g)][:40]
    if not cases or expired():
        return []
    net = load(folder / dr.WEIGHT)
    rows = dr.scan(net, image, [g[:2] for _, g in cases], expired)
    if not rows or expired():
        return []
    net = load(folder / es.WEIGHT)
    records = []
    for (j, g), r in zip(cases, rows):
        if expired():
            return []
        a = dr.summarize(r)
        b = es.summary(g[:2], es.scan(net, image, g[:2], expired, rich=False), False)
        if a or b:
            records.append(dict(index=j, decimal=a, strip=b))
    return records if not expired() else []


def eligible(e):
    a = e["decimal"]
    b = e["strip"]
    return bool(
        a
        and (a["votes"] >= 2 or a["strong"])
        or b
        and (b["votes"] >= 2 or b["strong"])
        or a
        and b
        and a["text"] == b["text"]
    )


def capture(image, groups, folder, expired):
    quick = initial(image, groups, folder, expired)
    if not quick or expired():
        return []
    reliable = sorted((e for e in quick if eligible(e)), key=lambda q: q["index"])[:14]
    if not reliable:
        return quick
    sr = dr.scan(load(folder / dr.WEIGHT), image, [groups[e["index"]] for e in reliable], expired, True)
    if not sr or expired():
        return []
    net = load(folder / es.WEIGHT)
    for e, r in zip(reliable, sr):
        if expired():
            return []
        g = groups[e["index"]]
        b = es.scan(net, image, g, expired)
        e.update(read=dr.summarize(r), verified=es.summary(g, b, False), stable=bool(es.summary(g, b)))
    return quick if not expired() else []
