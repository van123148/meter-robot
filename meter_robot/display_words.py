"""Second pass on original pixels. A legend must belong to this line.

Retain both the symbol-box model and the separate local glyph classifiers.
Reading the unit and selecting a live channel are independent operations.
"""

import cv2
import numpy as np
from . import imprint as ip, display_annunciators as ann, screen_context as ctx


def printed(net, nn, a, rows, expired):
    """Classify each proposed word locally at its native orientation."""
    import torch

    polys = []
    index = []
    for j, g in enumerate(rows):
        for i, d in enumerate(g[:6]):
            for name in ("unit", "role"):
                v = d.get(name)
                if not v:
                    continue
                p = ip.from_box(v["poly"])
                if not ip.variants(p, False):
                    continue
                polys.append(p)
                index.append((j, i, name))
    if expired():
        return []
    labels = ip.recognize(net, a, polys, expired, True)
    if expired():
        return []
    patches = []
    aux = []
    for p in polys:
        xy, dx, dy = p
        for width, height, style in [
            (2.21, 1.84, 0),
            (2.49, 2.15, 0),
            (1.87, 1.69, 0),
            (2.59, 1.91, 1),
            (2.12, 2.0, 4),
        ]:
            M = np.column_stack([dx * (width / 108.0), dy * (height / 48.0)])
            mat = np.column_stack([M, xy - M @ [54.0, 24.0]])
            tile = cv2.warpAffine(
                a,
                mat,
                (108, 48),
                flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            v = np.max(tile, axis=2) if style == 1 else cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
            if style == 4:
                v = cv2.addWeighted(v, 1.59, cv2.GaussianBlur(v, (7, 7), 1.39), -0.59, 0.0)
            patches.append(v)
    with torch.inference_mode():
        for start in range(0, len(patches), 64):
            if expired():
                return []
            batch = torch.from_numpy(np.stack(patches[start : start + 64])[:, None]).float().div_(255.0)
            aux.extend(nn(batch).softmax(-1).numpy())
    out = [[] for g in rows]
    for k, ((j, i, name), info) in enumerate(zip(index, labels)):
        v = np.array(aux[k * 5 : k * 5 + 5])
        w = v.mean(0)
        t = int(w.argmax())
        item = dict(
            i=i,
            slot=name,
            word=ann.WORDS[t],
            prob=round(float(w[t]), 5),
            strong=int((v[:, t] > 0.9).sum()),
            local=info.get("unit"),
            share=info.get("unit_share", 0.0),
            count=info.get("unit_count", 0),
            verified=info.get("unit_strong", 0),
        )
        out[j].append(item)
    return out


def observe(a, groups, records, folder, expired):
    cases = [(e["index"], groups[e["index"]]) for e in records if e.get("read") or e.get("verified")]
    if not cases or expired():
        return []
    net = ctx.load(folder / ctx.WEIGHT)
    rows = [g for _, g in cases]
    support = ctx.evaluate(net, a, rows, expired)
    if expired():
        return []
    local = printed(ip.load(folder / ip.WEIGHT), ann.load(folder / ann.WEIGHT), a, rows, expired)
    if expired():
        return []
    return [dict(index=index, context=c, words=z) for (index, _), c, z in zip(cases, support, local)]
