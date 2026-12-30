"""Physical cross-checks for partially visible symbols. Coordinates are in the input frame."""

import cv2
import numpy as np


def border_symbol(image, row, unit):
    """A glass rim can create a phantom SI prefix near the frame boundary."""
    if not unit or unit["recognized_unit"] not in ("mA", "µA", "mV", "µV") or unit["prob"] > 0.90:
        return unit
    l, t, r, b = unit["box"]
    if min(l, t, 1 - r, 1 - b) > 0.08 * (b - t) or unit["matches"] > 0.42 * row["count"]:
        return unit
    base = unit["recognized_unit"][1:]
    alts = [
        u
        for u in row["units"]
        if u["recognized_unit"] == base
        and u["matches"] >= 2
        and u["matches"] == u["n"]
        and min(u["verify"], u["prob"]) > 0.96
        and u["peak"] > 0.6
        and abs(u["box"][2] - r) < 0.16 * (r - l)
        and abs(u["box"][3] - b) < 0.16 * (b - t)
        and 0.30 < (u["box"][0] - l) / (r - l) < 0.67
    ]
    if len(alts) != 1 or row["count"] < 12 or row["dominance"] < 0.85:
        return None
    other = alts[0]
    wh = np.array(image.shape[1::-1])
    x, y, x1, y1 = np.rint(np.r_[l, t, r, b] * np.tile(wh, 2)).astype(int)
    cut = round(other["box"][0] * wh[0]) - x
    if min(cut, x1 - x - cut, y1 - y) < 10 or min(x, y) < 0 or x1 > wh[0] or y1 > wh[1]:
        return None
    patch = cv2.cvtColor(image[y:y1, x:x1], cv2.COLOR_BGR2GRAY).astype("f")

    # Across-row contrast cancels horizontal glass reflections. Demand visible ink
    # under the letter, and no comparably dark strokes anywhere in the prefix.
    def texture(a):
        depth = np.percentile(a, 65, axis=1) - np.percentile(a, 5, axis=1)
        return np.median(depth), np.percentile(depth, 90)

    left, p90 = texture(patch[:, :cut])
    right, strong = texture(patch[:, cut:])
    if right > 18 and strong > 34 and left < 0.53 * right and p90 < 0.62 * strong:
        return dict(other, prefix_rechecked=True)


def signed_suffix(image, views, z, prior, unit, verify_sign, contrast):
    """Some decodes see the minus, others see the neighbouring narrow digit."""
    txt = z["text"]
    prev = prior.get("text") or ""
    if not (
        unit
        and unit["matches"] >= 8
        and unit["prob"] > 0.9
        and unit["recognized_unit"] == prior.get("unit")
        and txt == "1" + prev
        and "." in prev
        and len(prev) >= 4
        and z["dominance"] > 0.79
        and z["count"] >= 12
        and z["quality"] > 0.70
        and z["marks"] >= 0.75 * z["count"]
        and z["height"] >= 28
        and abs(z["angle"]) < 12
        and prior.get("screen_bbox")
    ):
        return
    obs = []
    strength = []
    width, height = image.shape[1::-1]
    h = z["height"]
    l, t, r, b = z["box"]
    for v in views:
        if not verify_sign(v) or not v["text"].endswith(prev) or v["sign"]["likelihood"] < 0.82:
            continue
        x, y = v["sign"]["xy"]
        w, d = v["sign"]["size"]
        delta, span = contrast(image, v)
        if (
            abs(v["bbox"][2] - r) * width < 0.12 * h
            and abs(v["angle"] - z["angle"]) < 6
            and -0.16 * h < x - l * width < 0.29 * h
            and abs(y - (t + b) * height * 0.5) < 0.16 * h
            and 0.13 * h < w < 0.43 * h
            and 1.9 * d < w < 6 * d
            and delta > 0.59
            and span > 44
        ):
            obs.append((x, y))
            strength.append(delta)
    if len(obs) < 3 or np.max(np.ptp(obs, axis=0)) > 0.1 * h:
        return
    x, y = np.median(obs, axis=0)
    angle = np.deg2rad(z["angle"])
    u = np.array([np.cos(angle), np.sin(angle)])
    # Verify an independent vertical stroke with a glass gap to the right of the minus.
    xy = np.array([x, y]) + h * (
        np.linspace(0.14, 0.54, 45)[None, :, None] * u
        + np.linspace(-0.33, 0.33, 26)[:, None, None] * np.array([-u[1], u[0]])
    )
    strip = cv2.remap(image, xy.astype("f"), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).mean(
        2
    )
    ink = np.median(strip, axis=0)
    j = int(np.argmin(ink))
    if 4 <= j < len(ink) - 5 and min(max(ink[:j]), max(ink[j + 1 :])) - ink[j] > 50:
        return dict(z, text="-" + txt, split_sign_views=len(obs)), float(np.median(strength))


def tail_votes(views, z, prior, unit):
    """Preserve a voted last digit even when mode glyphs split off some sign votes."""
    text = z["text"]
    old = prior.get("text") or ""
    if not (
        unit
        and unit["prob"] > 0.90
        and unit["matches"] >= 9
        and unit["verify"] > 0.91
        and prior.get("screen_bbox")
        and prior.get("primary_row_bbox")
        and prior.get("kind") == "digital"
        and text.startswith(old)
        and len(text) == len(old) + 1
        and "." in old
        and len(old) >= 4
        and z["count"] >= 11
        and z["marks"] >= 0.8 * z["count"]
        and z["bottom"] > 0.54
        and z["quality"] > 0.72
        and z["dominance"] > 0.50
        and not text.startswith(("+", "-"))
    ):
        return False
    l, t, r, b = prior["primary_row_bbox"]
    x, y, a, c = z["box"]
    screen = prior["screen_bbox"]
    if not (
        abs(l - x) < 0.10 * (r - l)
        and abs(t - y) < 0.2 * (b - t)
        and abs(b - c) < 0.24 * (b - t)
        and r < a < screen[2]
        and screen[1] < y < c < screen[3]
    ):
        return False
    support = 0
    for v in views:
        txt = v.get("checked_text")
        if not txt or v["minimum"] < 0.5 or v["mean"] < 0.66:
            continue
        if txt == text and v["marks"] == 1 and v["point"] > 0.47:
            support += 1
        if txt.lstrip("-") == text:
            continue
        if (
            not old.replace(".", "").startswith(txt.lstrip("-").replace(".", ""))
            or ("." in txt and not old.startswith(txt.lstrip("-")))
            or v["bbox"][2] > a - 0.09 * (a - x)
        ):
            return False
    return support >= 8 and support >= 0.60 * z["count"]


def zero_consensus(views, z):
    """Signed and unsigned zero agree numerically. Never convert a nonzero signed number."""
    if not z or z["valid"] < 14 or z["dominance"] > 0.75 or z["quality"] < 0.74:
        return z
    text = z["text"].lstrip("-")
    if len(text) < 4 or set(text) != {"0", "."} or text.count(".") != 1:
        return z
    votes = [v for v in views if v.get("checked_text")]
    if not votes or any(v["checked_text"].lstrip("-") != text for v in votes):
        return z
    marks = sum(v["marks"] == 1 and v["point"] > 0.38 for v in votes)
    if marks < 0.85 * len(votes):
        return z
    return dict(z, text=text, count=len(votes), marks=marks, dominance=1.0, zero_sign_ambiguous=True)


def luminous_row(image, prior, expired, decode):
    """Find a small green/yellow luminous row missed by a reflective-LCD locator."""
    if (
        prior.get("kind") != "digital"
        or prior.get("value") is not None
        or prior.get("unit")
        or prior.get("observed_unit")
        or prior.get("screen_bbox")
        or prior.get("primary_row_bbox")
        or prior.get("read_path") != "display_search"
        or prior.get("displays_found", 1) != 1
        or expired()
    ):
        return
    scale = min(1.0, 1280.0 / max(image.shape[:2]))
    a = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image
    h, w = a.shape[:2]
    b, g, r = cv2.split(a)
    ch = cv2.subtract(g, b)
    bg = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    mask = np.uint8((ch > 62) & (g > 90) & (g.astype("i") > r.astype("i") - 34))
    if not 0.001 < mask.mean() < 0.14:
        return
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    glyphs = [
        (x, y, u, d)
        for x, y, u, d, n in stats.astype(float)
        if 0.018 * min(w, h) < d < 0.28 * h
        and d >= 14
        and 0.18 * d < u < 0.78 * d
        and 0.23 * u * d < n < 0.88 * u * d
    ]
    if not 3 <= len(glyphs) <= 42:
        return
    lines = set()
    for x, y, u, d in glyphs:
        row = sorted(
            (i, j, l, k) for i, j, l, k in glyphs if abs(j - y) < 0.17 * d and abs(k - d) < 0.14 * d
        )
        if not 3 <= len(row) <= 7:
            continue
        xx = np.array([i + 0.5 * l for i, j, l, k in row])
        ds = np.diff(xx)
        if min(ds) < 0.30 * d or max(ds) > 0.80 * d or max(ds) > 1.55 * min(ds):
            continue
        lines.add(tuple(row))
    if len(lines) != 1:
        return
    row = next(iter(lines))
    d = float(np.median([k for i, j, l, k in row]))
    t = min(j for i, j, l, k in row)
    bottom = max(j + k for i, j, l, k in row)
    l = row[0][0]
    r = row[-1][0] + row[-1][2]
    if min(l - 1.3 * d, t - 0.42 * d, w - r - 1.0 * d, h - bottom - 0.32 * d) < 0:
        return
    region = bg[int(t - 0.32 * d) : int(bottom + 0.29 * d), int(l - 0.82 * d) : int(r + 0.91 * d)]
    if np.median(region) > 100 or expired():
        return
    # Extend both sides; a decimal or an occlusion can interrupt the sequence.
    boxes = [(np.array([l - offset * d, t, r, bottom]), 0.83, False) for offset in (0.68, 0.0, 1.12)]
    boxes.append((np.array([l - 1.25 * d, t - 0.4 * d, r + 0.98 * d, bottom + 0.30 * d]), 0.79, True))
    enhanced = 255 - np.uint8(np.clip((ch.astype("f") - 27) * 2.7, 0, 255))
    out = decode(a, cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR), boxes)
    if not out or expired():
        return
    raw, high = out
    box = high["box"]
    pos = np.array(box) * np.tile([w, h], 2)
    if (
        raw["text"] != high["text"]
        or "." not in raw["text"]
        or min(raw["count"], high["count"]) < 8
        or min(raw["dominance"], high["dominance"]) < 0.77
        or high["marks"] < 0.45 * high["count"]
        or raw["marks"] < 0.30 * raw["count"]
        or abs(pos[2] - r) > 0.3 * d
        or abs(pos[1] - t) > 0.3 * d
        or abs(pos[3] - bottom) > 0.3 * d
        or pos[0] > l + 0.18 * d
        or pos[0] < l - 1.35 * d
        or abs(high["angle"]) > 12
    ):
        return
    return high
