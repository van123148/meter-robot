"""Read printed numerals on both sides of an electrical graduation arc."""

import bisect
import cv2
import numpy as np
import re


def scan(ocr, crop, fan):
    c = np.array(fan["center"])
    radius = fan["radius"]
    pts = np.array(fan["ticks"]) - c
    a = np.arctan2(pts[:, 0], -pts[:, 1])
    lo, hi = np.quantile(a, [0.01, 0.99]) + [-0.27, 0.27]
    size = np.array(fan["size"])
    theta = np.arange(max(330, round((hi - lo) * 335)))

    def mapping(p):
        angle = lo + (hi - lo) * p[..., 0] / (len(theta) - 1)
        rad = radius * (1.55 - 0.90 * p[..., 1] / 210)
        return (
            c + np.stack((np.sin(angle) * rad, -np.cos(angle) * rad), axis=-1)
        ) / size

    yy, xx = np.meshgrid(np.arange(211, dtype="f"), theta, indexing="ij")
    grid = (mapping(np.stack((xx, yy), axis=-1)) * crop.shape[1::-1]).astype("f")
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    strip = cv2.remap(
        gray,
        grid[:, :, 0],
        grid[:, :, 1],
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=240,
    )
    strip = cv2.createCLAHE(2.0, (8, 3)).apply(strip)
    tokens = []

    def collect(img, back, allow=None):
        for box, s, score in ocr.readtext(
            img,
            allowlist=allow,
            detail=1,
            text_threshold=0.32,
            low_text=0.17,
            min_size=4,
            width_ths=0.14,
            mag_ratio=1.25,
        ):
            if score > 0.20:
                tokens.append([s, float(score), back(np.array(box)).tolist()])

    # Remove tick clutter from the detector; the two ribbons straddle the engraved arc.
    for top, bot in [(0, 105), (115, 211)]:
        collect(strip[top:bot], lambda p: mapping(p + [0, top]), "0123456789.-")
    g = cv2.resize(
        gray,
        (
            max(1, round(gray.shape[1] * 720 / max(gray.shape))),
            max(1, round(gray.shape[0] * 720 / max(gray.shape))),
        ),
    )
    collect(cv2.createCLAHE(2.0, (6, 6)).apply(g), lambda p: p / g.shape[::-1])
    return tokens


def text_groups(gray):
    # Locally threshold the dial; exclude frame edges, long ticks and screw heads by glyph geometry.
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 8
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    glyphs = []
    for x, y, w, h, a in stats[1:]:
        if (
            5 <= h <= 47
            and 2 <= w <= 1.45 * h
            and 0.10 * w * h < a < 0.97 * w * h
            and a >= 6
        ):
            glyphs.append((x, y, w, h))
    if not glyphs:
        return []
    indexed = sorted((gy + 0.5 * gh, idx, (gx, gy, gw, gh)) for idx, (gx, gy, gw, gh) in enumerate(glyphs))
    ycs = [item[0] for item in indexed]
    groups = []
    for x, y, w, h in glyphs:
        # Group by a common baseline and similar height before joining neighboring digits.
        yc = y + 0.5 * h
        band = 0.41 * 1.8 * h + 1e-6
        lo = bisect.bisect_left(ycs, yc - band)
        hi = bisect.bisect_right(ycs, yc + band)
        lo_h = 0.55 * h
        hi_h = 1.8 * h
        pool = []
        for idx in range(lo, hi):
            gyc, _, g = indexed[idx]
            gh = g[3]
            if lo_h <= gh <= hi_h and abs(gyc - yc) < 0.41 * (gh if gh > h else h):
                pool.append(g)
        pool.sort()
        cluster = []
        for glyph in pool:
            gx, gy, gw, gh = glyph
            if cluster and gx - max(g[0] + g[2] for g in cluster) > 0.39 * (h if h > gh else gh):
                if (x, y, w, h) in cluster:
                    break
                cluster = []
            cluster.append(glyph)
        if not cluster or len(cluster) > 6:
            continue
        l = min(g[0] for g in cluster)
        t = min(g[1] for g in cluster)
        r = max(g[0] + g[2] for g in cluster)
        b = max(g[1] + g[3] for g in cluster)
        if 0.24 < (r - l) / (b - t) < 4.7:
            groups.append((l, t, r, b))
    return list(dict.fromkeys(groups))


def recognize_labels(ocr, image, fan):
    x, y, r, b = fan["box"]
    crop = image[y:b, x:r]
    c = np.array(fan["center"])
    R = fan["radius"]
    sz = np.array(fan["size"])
    pts = np.array(fan["ticks"]) - c
    a = np.arctan2(pts[:, 0], -pts[:, 1])
    lo, hi = np.quantile(a, [0.01, 0.99]) + [-0.23, 0.23]
    # Keep similar text heights across views while preserving source pixels before interpolation.
    factor = min(2.4, 285 / R)
    size = np.maximum(2, np.rint(sz * factor).astype(int))
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    raw = cv2.resize(g, tuple(size), interpolation=cv2.INTER_CUBIC)
    width = max(200, round((hi - lo) * 285))

    def polar(p):
        ang = lo + (hi - lo) * p[..., 0] / (width - 1)
        rad = R * (1.48 - 0.87 * p[..., 1] / 240)
        return (c + np.stack((np.sin(ang) * rad, -np.cos(ang) * rad), axis=-1)) / sz

    Y, X = np.indices((241, width), dtype="float32")
    grid = (polar(np.stack([X, Y], axis=-1)) * crop.shape[1::-1]).astype("f")
    strip = cv2.remap(
        g,
        grid[:, :, 0],
        grid[:, :, 1],
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    result = []
    for gray, back in [(raw, lambda p: p / size), (strip, polar)]:
        rectangles = []
        for left, top, right, bot in text_groups(gray):
            middle = back(np.array([0.5 * (left + right), 0.5 * (top + bot)])) * sz - c
            ang = np.arctan2(middle[0], -middle[1])
            rel = np.linalg.norm(middle) / R
            if not lo < ang < hi or not (0.62 < rel < 0.91 or 1.065 < rel < 1.49):
                continue
            pad = max(2, round(0.14 * (bot - top)))
            rectangles.append(
                [
                    int(max(0, left - pad)),
                    int(min(gray.shape[1], right + pad)),
                    int(max(0, top - pad)),
                    int(min(gray.shape[0], bot + pad)),
                ]
            )
        if not rectangles:
            continue
        for poly, word, cf in ocr.recognize(
            gray,
            horizontal_list=rectangles,
            free_list=[],
            allowlist="0123456789.",
            batch_size=12,
            detail=1,
            reformat=False,
        ):
            if cf < 0.62 or not re.fullmatch(r"(?:0|[1-9]\d{0,3})(?:\.\d{1,2})?", word):
                continue
            result.append([word, float(cf), back(np.array(poly)).tolist()])
    return result


def recover_multiplier(ocr, crop, tokens):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    for word, conf, poly in tokens:
        if conf < 0.20 or not re.fullmatch(r"[×x][0-9iIlhoO]{1,4}[VA]", word, re.I):
            continue
        if re.fullmatch(r"[×x][0-9]+[VA]", word, re.I):
            continue
        p = np.asarray(poly) * gray.shape[::-1]
        lo = np.floor(p.min(0)).astype(int)
        hi = np.ceil(p.max(0)).astype(int)
        height = hi[1] - lo[1]
        width = hi[0] - lo[0]
        if height < 6 or width < 1.1 * height:
            continue
        l, t = np.maximum(0, lo - [0.02 * width, 0.48 * height]).astype(int)
        r, b = np.minimum(gray.shape[::-1], hi + [0.02 * width, 0.48 * height]).astype(
            int
        )
        tile = gray[t:b, l:r]
        if tile.size == 0:
            continue
        scale = 80 / height
        tile = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        y1, y2 = np.rint((np.array([lo[1], hi[1]]) - t) * scale).astype(int)
        if y1 < 6 or tile.shape[0] - y2 < 6:
            continue
        # A needle passes through both blank margins. The printed numerals stop inside the text box.
        gx = np.arange(tile.shape[1])
        traces = []
        for yy in [
            y1 // 3,
            2 * y1 // 3,
            y2 + (tile.shape[0] - y2) // 3,
            y2 + 2 * (tile.shape[0] - y2) // 3,
        ]:
            band = np.median(tile[max(0, yy - 2) : yy + 3], axis=0)
            bg = np.percentile(band, 70)
            mask = (
                (band < bg - max(14, 0.22 * (bg - band.min())))
                & (gx > 0.16 * len(gx))
                & (gx < 0.66 * len(gx))
            )
            runs = np.split(
                np.where(mask)[0], np.where(np.diff(np.where(mask)[0]) > 1)[0] + 1
            )
            valid = [a for a in runs if 2 <= len(a) < 0.20 * len(gx)]
            if not valid:
                break
            pos = min(valid, key=lambda a: band[a].mean())
            traces.append([yy, np.mean(pos), len(pos)])
        if len(traces) != 4:
            continue
        y, x, w = np.array(traces).T
        k, offset = np.polyfit(y, x, 1)
        if max(abs(k * y + offset - x)) > max(3.0, 0.3 * np.mean(w)):
            continue
        median_width = np.median(w)
        votes = {}
        for dilation in (0.85, 1.1):
            mask = np.zeros_like(tile)
            cv2.line(
                mask,
                (round(offset), 0),
                (round(k * (len(mask) - 1) + offset), len(mask) - 1),
                255,
                max(2, round(median_width * dilation)),
            )
            cleaned = cv2.inpaint(tile, mask, 3, cv2.INPAINT_TELEA)
            # Retain partially visible ink of the leading digit in alternate crops.
            for left in (0.25, 0.30):
                patch = cleaned[
                    max(0, y1 - 3) : min(len(cleaned), y2 + 3),
                    round(left * cleaned.shape[1]) :,
                ]
                for _, s, score in ocr.recognize(
                    patch, allowlist="0123456789AV", detail=1
                ):
                    if (
                        score >= 0.67
                        and re.fullmatch(r"(10|100|1000)[AV]", s)
                        and s[-1] == word[-1].upper()
                    ):
                        votes[s] = votes.get(s, 0) + 1
        if votes:
            winner = max(votes, key=votes.get)
            if votes[winner] >= 2:
                return ("x" + winner, 0.95, poly)
