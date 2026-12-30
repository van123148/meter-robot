"""Independent optical checks for a competing row, sign or decimal location.

The candidate must be a complete transcription from the photographed row.
Character count, sign and decimal location are checked separately. Nothing
is filled in from a reference value, scale label or expected range.
"""

from . import decimal_check as dc, line_consensus as lc


def sufficient(d, checks, text):
    n = len(lc.body(text))
    a, b, l = (checks[key] for key in ("raw", "second_raw", "luminous"))
    vote = sum(c >= 2 for c in (a, b, l))
    separate = checks["ink"] + checks["segments"] + checks["light"]
    level = checks["median"]
    if (
        checks["view_count"] < 2
        or checks["high"] < 2
        or level < 0.886
        or checks["raw_poses"] < 2
        or a + b + l < 9
    ):
        return False
    if vote < 2 and separate < 10:
        return False
    if checks["agreement_poses"] < 2 and separate < 8:
        return False
    if "." not in text and (
        level < 0.928 or min(vote, checks["agreement_poses"]) < 2 or a + b + l < 20
    ):
        return False
    if n < 3 and (separate < 9 or checks["high"] < 3 or d["height"] <= 10):
        return False
    return True


def edge_change(old, new):
    """A recovered end digit or punctuation must leave the inner digits intact."""
    a, b = lc.body(old), lc.body(new)
    if a == b:
        return old != new
    if len(a) < 2 or len(b) != len(a) + 1:
        return False
    return b[1:] == a or b[:-1] == a


def eligible(group, rank, prior):
    if not rank:
        return False
    score, text, i, c = rank[0]
    if score < 0.74 or not sufficient(group[i], c, text):
        return False
    if len(rank) > 1 and rank[1][0] > 0.44 * score:
        return False
    if prior and (not edge_change(prior, text) or c["independent_scales"] < 2 or score < 0.89):
        return False
    return True


def structure_ok(text, checks, proof):
    if not proof or not proof["majority"] or proof["joint"] < max(2, 0.6 * proof["views"]):
        return False
    if min(proof["count"], proof["sign"]) < 0.86:
        return False
    cutoff = 0.84 if "." in text else 0.94
    if checks["view_count"] < 3 or len(lc.body(text)) < 3:
        cutoff = max(cutoff, 0.95)
    return proof["point"] >= cutoff


def choose(group, rank, prior, proof):
    if not eligible(group, rank, prior):
        return
    score, t, i, c = rank[0]
    q = proof.get(t)
    if not structure_ok(t, c, q):
        return
    if prior and (not proof.get(prior) or proof[prior]["majority"]):
        return
    checks = dict(c, structure=q, consensus_score=round(score, 5), independent_character_check=True)
    if prior:
        checks["superseded_text"] = prior
    return t, i, checks


def verify(reader, image, group, raw, pixel, prior, device, expired):
    from . import miniature_rows

    if expired() or min(len(group), len(raw), len(pixel)) < 2 or not any(pixel) or not any(raw):
        return prior
    old = prior[0] if prior else None
    # A separate view must see another transcription. Keep the original
    # inter-head agreement requirements when the pixel reader proposes it.
    pixel_change = not old or any(edge_change(old, s) for row in pixel for s, p, *_ in row if p > 0.80)
    from .end_observation import probes

    if (not pixel_change and not probes(group,prior)
            and not any(edge_change(old, s) for row in raw for s, p, *_ in row if p > 0.80)):
        return prior
    models = getattr(reader, "line_structure", None)
    if not models or expired():
        return prior
    net = getattr(reader, "luminous_screen", None)
    if net is None or expired():
        return prior
    extra = miniature_rows.read_again(net, device, image, group, expired)
    if not extra or expired():
        return prior
    rank = lc.scores(lc.features(group, raw, pixel, extra), models[0])
    signals = None
    if pixel_change and eligible(group, rank, old):
        signals = dc.infer(models[1], image, group, expired)
        if signals is None or expired():
            return prior
        proof = {t: dc.support(signals, t) for t in (old, rank[0][1]) if t}
        choice = choose(group, rank, old, proof)
        if choice:
            word, i, checks = choice
            prior = word, group[i], checks
    from .expanded_lcd import reconsider

    answer = reconsider(reader, image, group, rank, prior, models, expired, signals=signals)
    if answer is not None or prior is not None or expired():
        return answer
    from .contrast_readback import check
    return check(reader, image, group, rank, signals, models, expired)
