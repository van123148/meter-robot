"""Evidence for active color, 7-segment glyphs, single digits and adjacent annunciators."""

import numpy as np
import cv2
from collections import Counter


def plane(view):
    """Look for non-neutral light reaching into *bright* segments.
    Consider an alternate hue or white-hot core separately. A brown LCD
    ghost and a red active segment can have similar red-channel intensities.
    """
    b, g, r = cv2.split(view.astype("f"))
    peak = np.maximum(np.maximum(r, g), b)
    gray = np.minimum(np.minimum(r, g), b)
    tint = peak - gray
    heat = 0.52 * peak + 0.48 * gray
    diff = np.maximum(r, g) - b
    return (peak, gray, tint, heat, diff)


def core(view, box):
    left, top, right, bottom = map(int, box)
    center = view[top:bottom, left:right]
    if not center.size:
        return
    ch = plane(view)
    for label, a in zip(("value", "gray", "tint", "heat", "warm"), ch):
        q = a[top:bottom, left:right]
        background, signal = np.percentile(q, [28, 98])
        if signal - background < 41:
            continue
        yield label, np.clip((a - background) / (signal - background), 0.0, 1.0)


def connected(mask):
    return cv2.connectedComponentsWithStats(mask.astype("u1"))[2][1:]


def tokens(tile, threshold):
    m = (tile > threshold).astype("u1")
    n, blocks, stats, _ = cv2.connectedComponentsWithStats(m)
    return n, blocks, stats


def observed_digit(signal, observed=None):
    """Return an exact seven-bar decoder decision and physical confidences.
    A trim is never inferred from the CTC text alone.
    """
    from .led_rows import SEGMENT_PATTERNS

    yy, xx = np.where(signal > 0.56)
    if len(xx) < 11:
        return
    l, t, r, b = xx.min(), yy.min(), xx.max() + 1, yy.max() + 1
    ratio = (r - l) / (b - t)
    if not 0.19 < ratio < 0.93 or b - t < 14:
        return
    center = cv2.resize(signal[t:b, l:r].astype("f"), (48, 76), interpolation=1)
    if ratio < 0.26:
        if min(center[u : u + 20].max(1).mean() for u in (8, 42)) < 0.81:
            return
        return "1", 0.85
    levels = []
    for x, y, vertical in (
        (24, 5, 0),
        (5, 19, 1),
        (42, 19, 1),
        (24, 38, 0),
        (5, 57, 1),
        (42, 57, 1),
        (24, 70, 0),
    ):
        if vertical:
            part = center[y - 8 : y + 8, max(0, x - 6) : min(48, x + 7)].mean(0)
        else:
            part = center[max(0, y - 7) : min(76, y + 8), 14:34].mean(1)
        levels.append(float(np.mean(np.sort(part)[-3:])))
    strength = np.max(levels)
    active = np.array(levels) / max(strength, 0.01)
    signature = "".join(str(int(x > 0.5)) for x in active)
    # Some seven-segment modules display 9 with the lower horizontal off,
    # and 6 without the top. The remaining bars are still unambiguous.
    numeral = {"1111010": "9", "0101111": "6"}.get(signature)
    if signature in SEGMENT_PATTERNS:
        numeral = str(SEGMENT_PATTERNS.index(signature))
    if not numeral or numeral == "1":
        return
    yes = active[active > 0.5]
    no = active[active <= 0.5]
    if min(yes) < 0.60 or max(no, default=0.0) > 0.36 or np.mean(yes) < 0.78 or strength < 0.72:
        return
    return numeral, float(min(yes) - max(no, default=0.0))


def active_digit(tile, rect, number_of_cells):
    """Distinguish a lone lit numerical cell from leading inactive 8s."""
    x, y, r, b = rect
    if not 2 <= number_of_cells <= 6:
        return
    length = (r - x) / number_of_cells
    if not 0.39 * (b - y) < length < 1.25 * (b - y):
        return
    out = []
    for k, value in core(tile, rect):
        for limit in (0.44, 0.59, 0.72):
            crop = value[y:b, x:r]
            binary = np.uint8(crop > limit)
            n, blocks, stats, _ = cv2.connectedComponentsWithStats(binary)
            keep = np.zeros(n, "u1")
            for i, z in enumerate(stats[1:], 1):
                xx, yy, w, h, area = z
                if area > max(4, 0.008 * length * (b - y)) and h > 0.055 * (b - y):
                    keep[i] = 1
            foreground = keep[blocks]
            yy, xx = np.where(foreground)
            if len(xx) < 0.065 * length * (b - y):
                continue
            if (
                np.ptp(xx) > 1.17 * length
                or np.ptp(xx) < 0.33 * length
                or np.ptp(yy) < 0.56 * (b - y)
                or np.ptp(yy) > 0.97 * (b - y)
                or np.min(xx) < (number_of_cells - 1.24) * length
            ):
                continue
            l, t, rr, bb = int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)
            if rr - l > 0.88 * (bb - t) or rr - l < 0.26 * (bb - t):
                continue
            # Require the competing inactive cells to be much fainter than
            # the lit glyph even in the original exposure.
            if np.percentile(crop[:, : int(l - 0.1 * length)], 99) > 0.47:
                continue
            patch = crop[t:bb, l:rr]
            for d in (-0.035, 0.02, 0.07, 0.12, 0.17, 0.22):
                mat = np.float32([[1, d, 12.0 - d * 0.5 * (bb - t)], [0, 1.0, 0.0]])
                v = cv2.warpAffine(patch, mat, (rr - l + 24, bb - t))
                result = observed_digit(np.where(v > 0.34, v, 0.0))
                if not result:
                    continue
                word, confidence = result
                out.append((word, confidence, k, [l + x, t + y, rr + x, bb + y]))
    # Red halo around a clipped white core can completely fill the dark bars.
    # In this case trust white-light structure confirmed by the luminance image.
    white = [v for v in out if v[2] in ("gray", "heat")]
    if len(white) >= 15 and len({v[2] for v in white}) == 2 and len({v[0] for v in white}) == 1:
        if not any(v[2] == "value" and v[0] != white[0][0] for v in out):
            out = white
    if not out:
        return
    (word, count) = Counter(v[0] for v in out).most_common(1)[0]
    kept = [v for v in out if v[0] == word]
    if count < 9 or count < 0.9 * len(out) or len({v[2] for v in kept}) < 2:
        return
    if max(v[1] for v in kept) < 0.58:
        return
    if not {"gray", "heat"} & {v[2] for v in kept}:
        return
    return dict(
        text=word,
        bin_votes=count,
        active_rect=np.median([v[3] for v in kept], 0).tolist(),
        planes=sorted({v[2] for v in kept}),
        min_bar_separation=round(min(v[1] for v in kept), 3),
    )


def test_row(image, row):
    from .control_readout import reference_basis, around

    text = row.get("text") or ""
    if len(text) < 2 or not text.isdigit() or set(text[:-1]) != {"8"}:
        return
    if "unit_conflict" in row and row["unit_conflict"]:
        return
    ref = reference_basis(image, row)
    if not ref:
        return
    tile, m, h, w = around(image, ref)
    x, y = np.asarray(tile.shape[1::-1]) * 0.5
    box = np.rint([x - w * 0.5, y - h * 0.5, x + w * 0.5, y + h * 0.5]).astype(int)
    z = None
    for inset in (0.0, 0.083, 0.121):
        pad = int(round(inset * h))
        z = active_digit(tile, box + [pad, pad, -pad, -pad], len(text))
        if z:
            break
    if not z or z["text"] != text[-1]:
        return
    x, y, r, b = z.pop("active_rect")
    corners = np.array([[x, y], [x, b], [r, y], [r, b]]) @ m[:, :2].T + m[:, 2]
    return dict(
        z, active_bbox=(np.r_[corners.min(0), corners.max(0)] / np.tile(image.shape[1::-1], 2)).tolist()
    )
