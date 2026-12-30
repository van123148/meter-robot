"""Evidence from lit segments. Keep unfiltered and separated observations."""

from . import display_words as dw, nearby_ink as ni, screen_context as ctx
import numpy as np


def usable(result):
    maps = result.get("maps") or []
    if len(maps) < 4:
        return False
    b = result.get("verified") or {}
    if not b or b["support"] < 2 or b["strong"] < 4 or b["votes"] < 6 or b["share"] < 0.56:
        return False
    texts = [
        q
        for q in (result.get("original"), result.get("photo"))
        if q and q["text"] == b["text"] and q["share"] > 0.646 and q["strong"] >= 3 and q["support"] >= 2
    ]
    if not texts:
        return False
    if max(q["votes"] for q in texts) < 7:
        return False
    if not result["stable"] and (
        b["support"] < 3 or b["strong"] < 6 or max(t["strong"] for t in texts) < 6
    ):
        return False
    active = maps[0]["active"]
    if not active and not result["stable"] and (len(texts) < 2 or b["share"] < 0.84):
        return False
    if not all(v["active"] == active for v in maps):
        return False
    s = b["text"]
    if s.startswith("-") and b.get("labels", {}).get("sign", {}).get("stable", 0) < 5:
        return False
    if "." in s and not result["stable"]:
        dot = b.get("labels", {}).get("dot", {})
        if dot.get("stable", 0) < 0.5 * b["votes"] or dot.get("score", 0) < 0.91:
            return False
    return True


def details(filtered):
    b = filtered["verified"]
    text = b["text"]
    a = max(
        (q for q in (filtered["original"], filtered["photo"]) if q and q["text"] == text),
        key=lambda u: (u["strong"], u["votes"]),
    )
    maps = filtered["maps"]
    gap = float(np.median([q["left_gap"] for q in maps]))
    return dict(
        read=a,
        verified=b,
        stable=filtered["stable"],
        ink_type="emission" if maps[0]["active"] else "backlight",
        digit_inset=round(gap, 3),
        evidence_count=len(maps),
    )


def additional(
    image, groups, observations, filtered, folder, expired, context_path=None, reality_path=None
):
    """OCR can see grey inactive outlines even when no digit proposal survives."""
    seen = {x["index"] for x in observations if x.get("read") or x.get("verified")}
    wanted = [dict(index=j, **details(t)) for j, t in filtered.items() if j not in seen and usable(t)]
    if not wanted or expired():
        return []
    rows = [groups[e["index"]] for e in wanted]
    if context_path:
        support = ctx.evaluate(ctx.load(context_path), image, rows, expired)
        if expired():
            return []
        local = dw.printed(
            dw.ip.load(folder / dw.ip.WEIGHT), dw.ann.load(folder / dw.ann.WEIGHT), image, rows, expired
        )
        labels = [dict(index=q["index"], context=c, words=z) for q, c, z in zip(wanted, support, local)]
    else:
        labels = dw.observe(image, groups, wanted, folder, expired)
    if expired():
        return []
    more = ctx.evaluate(
        ctx.load(reality_path or (folder / "screen_reality.torchscript")), image, rows, expired
    )
    if expired():
        return []
    hints = ni.capture(image, groups, wanted, labels, folder, expired)
    if expired():
        return []
    extra = {x["index"]: x for x in hints}
    return [dict(x, reality=y, aux=extra.get(x["index"], {}), e=e) for x, y, e in zip(labels, more, wanted)]


def recover(rows, groups, filtered, extra):
    rows = list(rows) + [dict(x, g=groups[x["index"]], photo=None) for x in extra]
    for v in rows:
        j = v["index"]
        if j not in filtered:
            continue
        f = filtered[j]
        v["filtered"] = f
        if not usable(f):
            continue
        n = details(f)
        a = v["e"].get("read") or {}
        b = v["e"].get("verified") or {}
        if (
            n["ink_type"] == "backlight"
            and b
            and not (b.get("text") == n["verified"]["text"] or b.get("strong", 0) <= 1 and n["stable"])
        ):
            continue
        if (
            n["ink_type"] == "emission"
            and v["e"].get("stable")
            and b
            and b["text"] != n["verified"]["text"]
        ):
            v["disagreement"] = b["text"]
        v["isolated"] = n
    rows.sort(key=lambda t: t["index"])
    return rows
