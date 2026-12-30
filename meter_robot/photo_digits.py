"""Cross-check uncertain electrodes against a real-photo adaptation of line OCR."""

from . import decimal_readout as dr, line_evidence as le

WEIGHT = "decimal_photo.torchscript"


def worthy(e, g):
    if len(g) < 2 or g[0]["conf"] < 0.585 or g[0]["height"] < 8.0:
        return False
    a = e.get("read") or {}
    b = e.get("verified") or {}
    if not (a or b):
        return False
    if not any(len(v.get("text", "").strip("-").replace(".", "")) >= 2 for v in (a, b)):
        return False
    if max(a.get("votes", 0), b.get("votes", 0)) < 3:
        return False
    return True


def read(image, groups, records, folder, expired):
    chosen = [e["index"] for e in records if worthy(e, groups[e["index"]])]
    if not chosen or expired():
        return {}
    answers = dr.scan(le.load(folder / WEIGHT), image, [groups[j] for j in chosen], expired, True)
    return {} if expired() else {j: dr.summarize(x) for j, x in zip(chosen, answers)}
