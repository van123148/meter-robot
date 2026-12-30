"""Corroborate a visible mode selector. Keep the display's optical digits on conflicts."""

import math, io
from pathlib import Path
from functools import lru_cache
import cv2, numpy as np
from .index_halves import pair

WEIGHT = "selector_visibility.torchscript"


@lru_cache(maxsize=1)
def load(filename):
    import torch

    return torch.jit.load(io.BytesIO(Path(filename).read_bytes()), map_location="cpu").eval()


def uncertain_prefix(word, proof):
    """Do not commit to a multiplier if both readings propose a different unit
    as the same runner-up and the wider inscription has weak boundary evidence."""
    ctx = proof.get("word_context") or {}
    check = proof.get("local_word") or {}
    rival = word.get("units_alternative")
    if not rival or rival in ("other", "?") or rival != check.get("alternative"):
        return False
    return (
        ctx.get("edge", 0.0) > 0.90
        and not ctx.get("dc_symbol")
        and word.get("units_confidence", 1.0) < 0.97
        and check.get("score", 1.0) < 0.97
    )


def visibility(frame, g, direction, model):
    import torch

    r = g["r"]
    if r < 25:
        return
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    phi = math.radians(direction)
    end = np.asarray(g["axis"]) * r
    if float(end @ np.array([math.cos(phi), math.sin(phi)])) < 0:
        end = -end
    mid = np.asarray(g["mid"])
    up = np.array([-end[1], end[0]])
    tests = []
    for zoom, yaw, jitter in (
        (1.0, 0.0, 0.0),
        (0.966, 0.03, 0.015),
        (1.045, -0.035, -0.01),
        (0.982, -0.019, 0.03),
        (1.021, 0.018, -0.027),
    ):
        axis = zoom * end + yaw * up
        tests.append(pair(gray, mid, axis, jitter))
    raw = np.stack(tests)
    with torch.inference_mode():
        p = model(torch.from_numpy(raw).float().div_(255.0)).softmax(1).numpy()
    mean = p.mean(0)
    opposite = mid - end
    margin = float(np.min(np.minimum(opposite, np.asarray(gray.shape[::-1]) - opposite))) / r
    return dict(
        inactive=round(float(mean[0]), 5),
        forward=round(float(mean[1]), 5),
        reversed=round(float(mean[2]), 5),
        margin=round(margin, 3),
        support=int((p.argmax(1) == 1).sum()),
    )


def reciprocal(found, side):
    """Does the original marker detector see the opposite tip in several views?"""
    if (
        side.get("method") not in ("mark_and_handle", "contrasting_mark", "paired_end_mark")
        or side.get("paired_score") is None
        or not side.get("index_strength")
        or side.get("opposite", 0.0) < 0.165 * side["index_strength"]
    ):
        return
    v = np.array([math.cos(math.radians(side["angle"])), math.sin(math.radians(side["angle"]))])
    g = found
    radial = np.linalg.norm(np.asarray(side["point"]) - g["mid"]) / g["r"]
    marks = [
        q
        for q in g.get("marks", [])
        if q["support"] >= 5
        and q["error"] <= 6.5
        and abs(q["radial"] - radial) < 0.162
        and np.dot(q["xy"] - g["mid"], v) < 0
    ]
    if not marks:
        return
    q = max(marks, key=lambda t: t["weight"])
    return dict(
        replicas=q["support"],
        signal=round(float(q["weight"] / side["index_strength"]), 4),
        offset=round(float(abs(q["radial"] - radial)), 3),
    )


def risk(f, current, opposite):
    if not f or not opposite:
        return False
    # There is a competing index close to the same radius. The second
    # head must concur on a unique end when the first head is uncertain.
    if f["margin"] < 0.14:
        return True
    if f["inactive"] > 0.25 or f["reversed"] > 0.2:
        return True
    if f["support"] != 5:
        return True
    return bool(
        f["forward"] < 0.987
        and current["paired_score"] < 0.997
        and opposite["signal"] >= 0.165
        and opposite["replicas"] >= 5
    )
