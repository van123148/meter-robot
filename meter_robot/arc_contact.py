"""Geometry and local scale verification on small single-scale electrical dials."""

from itertools import combinations
import numpy as np


def stop_proof(data, fit, marks):
    """Check tiny printed range ends against other numerals and parallax."""
    if not fit.get("terminal"):
        return True
    end = fit["alpha"]
    mark, value, word = fit["contacts"][fit["support"][0]]
    a, b = data["main"], data["second"]
    span = np.linalg.norm(np.subtract(a["first"], a["last"]))
    rest = sorted(
        (m for m in marks if m["independent"] and m["weight"] > 0.36 and abs(m["at"] - end) > 0.046),
        key=lambda m: abs(m["at"] - end),
    )
    retained = []
    for j, m in enumerate(rest, 1):
        if not m.get("words"):
            continue
        top = max(m["words"], key=lambda s: m["words"][s]["score"])
        r = m["words"][top]
        if r["score"] > 0.62 and r["models"] >= 2:
            retained.append((j, float(top)))
    if span < 54 or (value and len(word) > 1):
        # A 2-3 pixel patch can turn "16" into "0" or "2.5" into
        # "25". Require a step consistent with two more printed numerals.
        increments = [(v - value) / j for j, v in retained]
        if not any(
            abs(x) > 1e-8 and np.isclose(x, y, rtol=0.002) for x, y in combinations(increments, 2)
        ):
            return False
    # A hidden hub can compress the first interval. A disagreement with
    # the next mark no longer permits snapping to the stop in that case.
    if (
        any(q["debug"]["method"] == "circle" for q in (a, b))
        and min((q["position"] - end) * (1.0 - 2 * end) for q in (a, b)) > 0.001
        and len(rest) > 1
    ):
        widths = np.abs(np.diff([mark["at"]] + [q["at"] for q in rest]))
        if widths[0] < 0.80 * np.median(widths[1:]):
            return False
    return True
