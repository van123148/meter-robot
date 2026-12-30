"""Independent component search for small prefixes and instrument state."""

from . import display_annunciators as ann


def capture(image, groups, observations, words, folder, expired):
    result = []
    labels = {x["index"]: x for x in words}
    for e in observations:
        n = e["index"]
        g = groups[n]
        a = e.get("read") or {}
        b = e.get("verified") or {}
        y = labels.get(n)
        if not y or len(g) < 2 or y["context"].get("median", 0.0) < 0.287:
            continue
        if max(a.get("strong", 0), b.get("strong", 0)) < 1:
            continue
        if g[0]["height"] < 9.0 or g[0]["conf"] < 0.639:
            continue
        if expired():
            return []
        labels0, state = ann.inspect(image, g[:4], folder, expired)
        if expired():
            return []
        result.append(dict(index=n, marks=labels0, state=state))
    return result
