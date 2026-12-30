"""Resolve a disputed optical row with heterogeneous evidence, without consulting the nominal range or reference."""

import numpy as np
from pathlib import Path
from functools import lru_cache
from collections import Counter
from . import hot_strokes as hot, lit_slots as slots
from . import led_rows as led, field_rows as field


@lru_cache(maxsize=1)
def recognizers(folder):
    import torch

    result = []
    for k in ("luminous_ctc", "pixel_ctc", "control_text", "pin_emitter"):
        f = Path(folder) / (k + ".pt")
        if not f.is_file():
            continue
        net = led.LedTranscriber()
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        result.append(net.eval())
    return result


def lines(image, d, folder, expired):
    import torch

    if expired():
        return []
    chips = field.chips(image, d)
    data = led.tensor_images(chips, "cpu")
    out = []
    with torch.inference_mode():
        for net in recognizers(folder):
            if expired():
                break
            out.append(led.decode_runs(net(data)))
    return out


def decoder(seq, old, mech, debug=False):
    new = hot.summary(seq, 0.79)
    rank = new.most_common(2)
    first = rank[0][0] if rank else None
    scores = Counter()
    voters = Counter()
    runners = Counter()
    for views in old:
        q = hot.summary(views, 0.736)
        scores.update(q)
        if q:
            k, n = q.most_common(1)[0]
            if n >= 2:
                voters[k] += 1
            for key, v in q.items():
                if v >= 3:
                    runners[key] += 1
    if not old:
        return
    evidence = mech["text"] if mech else None
    top = scores.most_common(1)
    if not first and not mech:
        return
    if (
        top
        and mech
        and top[0][0] == evidence
        and scores[evidence] >= 24
        and voters[evidence] >= 3
        and mech["count"] >= 7
    ):
        word = evidence
    elif (
        first
        and top
        and top[0][0] == first
        and voters[first] >= 2
        and scores[first] >= 11
        and new[first] >= 7
    ):
        word = first
    else:
        return
    if not 2 <= sum(c.isdigit() for c in word) <= 6:
        return
    support = sorted([s for t, s in seq if t == word])
    if new[word] < 8 and not (new[word] >= 4 and mech and evidence == word):
        return
    if new[word] < 7 and min(scores[word], 36) < 27:
        return
    if np.median(support) < 0.922:
        return
    if not mech or evidence != word:
        if mech and (len(mech["planes"]) > 1 or mech["count"] >= 6):
            return
        if new[word] < 8 or scores[word] < 12:
            return
        if max([n for t, n in new.items() if t != word] or [0]) > new[word] * 0.29:
            return
        if max([n for t, n in scores.items() if t != word] or [0]) > scores[word] * 0.70:
            return
    if any(
        w != word and n >= 4 and v and len(w) > len(word) and w.endswith(word)
        for w, n in new.items()
        for v in [scores[w] > 7]
    ):
        return
    return dict(
        text=word,
        stable_views=new[word],
        other_views=scores[word],
        other_models=voters[word],
        support=round(float(np.median(support)), 4),
        segments=mech if evidence == word else None,
    )


def read(image, d, sequence_net, folder, expired, debug=False):
    if expired():
        return
    seq = hot.predict(image, d, sequence_net, expired)
    if not hot.summary(seq, 0.79):
        return
    legacy = lines(image, d, folder, expired)
    if expired():
        return
    mech = slots.group(slots.optical(image, d))
    return decoder(seq, legacy, mech, debug)
