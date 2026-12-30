"""Independent optical check for decimals. No assumptions about value or units."""

from collections import defaultdict

import cv2
import numpy as np


def _chip(gray, q):
    q = np.asarray(q, np.float32).reshape(4, 2)
    if not np.isfinite(q).all() or not cv2.isContourConvex(q):
        return
    w, h = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1).reshape(2, 2).mean(0)
    if h < 8 or w < 8 or not 0.35 < w / h < 16:
        return
    width = round(64 * float(w / h))
    corners = np.float32([[4, 12], [4 + width, 12], [4 + width, 76], [4, 76]])
    # Allow small vertical errors in a detector box without sampling other rows.
    return cv2.warpPerspective(
        gray,
        cv2.getPerspectiveTransform(q, corners),
        (width + 8, 88),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _intervals(signal):
    return np.flatnonzero(np.diff(np.r_[0, signal, 0])).reshape(-1, 2)


def _groups(mask, n, sign, height):
    # Project away the baseline. This also separates dots touching a glyph.
    proj = mask[: round(0.756 * height)].sum(0)
    signal = np.uint8(proj >= 0.069 * height)[None, :]
    seen = set()
    for gap in (1, 3, 5, 7):
        merged = cv2.morphologyEx(signal, cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8))
        runs = [
            (int(x), int(y))
            for x, y in _intervals(merged[0])
            if y - x >= 0.037 * height
        ]
        key = tuple(runs)
        if key in seen or not n - 1 <= len(runs) <= n + 3:
            continue
        seen.add(key)
        # A touching lowercase suffix can share one projected run with
        # the last digit. Split only at a long, empty upper-right corner.
        x, y = runs[-1]
        if y - x > 1.02 * height:
            cap = np.flatnonzero(mask[: round(0.30 * height), x:y].sum(0))
            if cap.size:
                edge = x + int(cap[-1]) + 1
                if (
                    0.28 * height < edge - x < 0.96 * height
                    and y - edge > 0.36 * height
                ):
                    cut = edge + round(0.095 * height)
                    runs[-1:] = [(x, cut), (cut, y)]
        spans = []
        for x, y in runs:
            yy = np.flatnonzero(mask[:, x:y].sum(1) >= max(1, 0.035 * height))
            if len(yy) >= 0.14 * height:
                spans.append((x, y, int(yy[0]), int(yy[-1] + 1)))
        if not spans:
            continue
        if (
            spans[0][2] > 0.18 * height
            and spans[0][3] < 0.84 * height
            and (sign or len(spans) > n)
        ):
            spans.pop(0)
        # Accept a shorter transcription only for positive evidence of a
        # trailing lowercase glyph, never for a clipped or absent last digit.
        suffix = []
        while (
            spans and spans[-1][2] >= 0.225 * height and spans[-1][3] >= 0.77 * height
        ):
            suffix.append(spans.pop())
        k = len(spans)
        if k < 2 or (k != n and not (k == n - 1 and suffix)):
            continue
        if any(
            t > 0.19 * height or b < 0.78 * height or y - x > 1.03 * height
            for x, y, t, b in spans
        ):
            continue
        if k < n:
            x, y, t, b = suffix[-1]
            if not (
                0.27 * height <= t
                and 0.32 * height < b - t < 0.74 * height
                and 0.12 * height < y - x < 0.96 * height
                and x - spans[-1][1] < 0.55 * height
            ):
                continue
        yield spans


def _marks(mask, spans, height):
    # In the separated case require compact connected ink. For touching
    # marks look for a short horizontal extension confined to the foot.
    lo = int(0.70 * height)
    for i, (left, right) in enumerate(zip(spans, spans[1:]), 1):
        a, b = left[1], right[0]
        if not 0.05 * height <= b - a <= 1.18 * height:
            continue
        gap = mask[lo:, a:b]
        if gap.sum() < 0.003 * height * height:
            continue
        _, _, stats, _ = cv2.connectedComponentsWithStats(gap)
        for x, y, w, h, area in stats[1:]:
            x, y, w, h, area = map(int, (x, y, w, h, area))
            if not (
                0.054 * height <= w <= 0.34 * height
                and 0.055 * height <= h <= 0.31 * height
                and 0.46 <= w / h <= 2.05
                and 0.0032 * height**2 <= area <= 0.075 * height**2
                and area >= 0.46 * w * h
                and 0.855 * height <= lo + y + h <= 1.13 * height
                and y
            ):
                continue
            x += a
            y += lo
            if mask[:lo, x : x + w].mean() > 0.021:
                continue
            joins_left = x == a and mask[y : y + h, a - 1].any()
            joins_right = x + w == b and mask[y : y + h, b].any()
            if joins_left or joins_right:
                # An ordinary foot or serif, especially on a '1', must not
                # become a decimal. Only use a left-side attachment on a
                # regularly spaced row with a substantial predecessor.
                widths = [s[1] - s[0] for s in spans]
                pitch = np.diff([s[1] for s in spans])
                if (
                    joins_right
                    or len(spans) < 3
                    or widths[i - 1] < 0.29 * height
                    or pitch.min() < 0.71 * pitch.max()
                    or w < 0.073 * height
                    or x + w + 1 >= b
                    or h > 0.23 * height
                ):
                    continue
                yield i, 0.76
            else:
                # In dot-matrix fonts the end of a narrow digit's serif
                # is itself a disconnected dot, on the same pitch.
                if (
                    left[1] - left[0] < 0.36 * height
                    and x - a <= 0.7 * w
                    and b - x - w > 1.1 * w
                ):
                    continue
                yield (
                    i,
                    0.95 if 0.68 <= w / h <= 1.55 and y + h >= 0.91 * height else 0.84,
                )


def _measure(mask, n, sign):
    rows = mask.sum(1)
    active = np.flatnonzero(rows >= max(2, 0.08 * rows.max()))
    if not active.size:
        return
    top, bottom = int(active[0]), int(active[-1]) + 1
    height = bottom - top
    if not (26 <= height <= 85 and top <= 34 and bottom >= 51):
        return
    evidence = {}
    for spans in _groups(mask[top:bottom], n, sign, height):
        for pos, strength in _marks(mask[top:bottom], spans, height):
            key = (pos, len(spans))
            evidence[key] = max(evidence.get(key, 0), strength)
    if len(evidence) == 1:
        return next(iter(evidence.items()))


def decimal_evidence(gray, quad, text):
    """Return pos (preceding digits), count (digit count), confidence or None.

    Confidence is an optical consistency score, not a calibrated probability.
    A negative result carries no evidence for deleting existing punctuation.
    No global changes are made to the calling application's thread settings.
    """
    n = sum(c.isdecimal() for c in text)
    if not 2 <= n <= 18:
        return
    chip = _chip(gray, quad)
    if chip is None:
        return
    low, high = np.percentile(chip[12:76, 4:-4], (3, 97))
    contrast = float(high - low)
    if contrast < 17:
        return
    if np.median(chip[np.r_[5:12, 76:83]]) > (low + high) * 0.5:
        chip = 255 - chip
    chip = cv2.GaussianBlur(chip, (3, 3), 0.72)
    cut, _ = cv2.threshold(chip, 0, 255, cv2.THRESH_OTSU)
    votes = defaultdict(list)
    sign = text.strip().startswith(("+", "-", "−"))
    for offset in (-0.11, 0.0, 0.12, 0.235):
        mask = np.uint8(chip > cut + offset * contrast)
        if not 0.018 <= mask.mean() <= 0.53:
            continue
        vote = _measure(mask, n, sign)
        if vote:
            key, score = vote
            votes[key].append(score)
    if len(votes) != 1:
        return
    (pos, count), scores = next(iter(votes.items()))
    if len(scores) < 2 or (max(scores) < 0.8 and len(scores) < 3):
        return
    confidence = np.mean(scores) - 0.035 * (4 - len(scores)) - 0.04 * (count < n)
    return dict(pos=pos, count=count, confidence=round(float(confidence), 3))
