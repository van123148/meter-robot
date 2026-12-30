"""Measure small baseline punctuation independently of text decoding."""

from collections import Counter

import cv2
import numpy as np


def line_view(gray, quad):
    q = np.float32(quad)
    w, h = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
    if min(w, h) < 7 or w / h > 14:
        return
    wide = int(round(56 * w / h))
    goal = np.float32([[0, 0], [wide, 0], [wide, 56], [0, 56]])
    mat = cv2.getPerspectiveTransform(q, goal)
    return cv2.warpPerspective(
        gray, mat, (wide, 56), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def ink_masks(chip):
    if chip is None:
        return
    low, hi = np.percentile(chip, [5, 95])
    if hi - low < 20:
        return
    rim = np.hstack((chip[:5].ravel(), chip[-5:].ravel()))
    if np.median(rim) >= (low + hi) / 2:
        chip = 255 - chip
    chip = cv2.GaussianBlur(chip, (3, 3), 0.7)
    thresh, _ = cv2.threshold(chip, 0, 255, cv2.THRESH_OTSU)
    for off in (-0.11, 0.03, 0.14):
        mask = np.uint8(chip > thresh + off * (hi - low))
        if 0.032 < mask.mean() < 0.63:
            yield cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))


def mark(mask, digits):
    h, w = mask.shape
    if digits < 2 or w < 16:
        return
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
    # Several pieces of one glyph may touch after magnification. Measure
    # the baseline from its body, then count columns above the dot band.
    body = [
        (x, y, b, t)
        for x, y, b, t, a in stats[1:]
        if 0.38 * h < t < 0.98 * h and a > 0.019 * h * h and b < 1.3 * h
    ]
    if len(body) < max(2, digits - 2):
        return
    ht = np.median([t for x, y, b, t in body])
    foot = np.median([y + t for x, y, b, t in body])
    bodies = [
        (x, y, b, t)
        for x, y, b, t in body
        if abs(y + t - foot) < 0.28 * ht and t > 0.65 * ht
    ]
    if len(bodies) < digits - 1:
        return
    options = []
    for x, y, b, t, a in stats[1:]:
        if not (
            0.07 * ht < t < 0.38 * ht
            and 0.053 * ht < b < 0.415 * ht
            and 0.004 * ht**2 <= a <= 0.11 * ht**2
            and 0.35 < t / b < 2.7
        ):
            continue
        if not (-0.14 * ht < y + t - foot < 0.23 * ht) or a < 0.34 * b * t:
            continue
        cx = x + 0.5 * b
        left = sorted([q for q in bodies if q[0] + q[2] <= cx], key=lambda q: q[0])
        right = sorted([q for q in bodies if q[0] >= cx], key=lambda q: q[0])
        if not left or not right:
            continue
        if len(left) + len(right) != digits:
            continue
        span = right[0][0] - left[-1][0] - left[-1][2]
        if not 0.045 * ht < span < 1.22 * ht:
            continue
        if (
            np.mean(
                mask[max(0, int(foot - 0.75 * ht)) : int(foot - 0.38 * ht), x : x + b]
            )
            > 0.12
        ):
            continue
        options.append(len(left))
    if len(options) == 1:
        return options[0]


def point(gray, quad, digits):
    if digits < 2:
        return
    chip = line_view(gray, quad)
    votes = Counter(mark(m, digits) for m in ink_masks(chip))
    votes.pop(None, None)
    if len(votes) == 1:
        pos, count = votes.most_common(1)[0]
        if count >= 2:
            return pos


def joined_dot(chip, n):
    """Locate a dot touching an LED segment below the body of a monospace digit."""
    if chip is None or n < 3:
        return
    ballots = []
    for mask in ink_masks(chip):
        y, x = np.where(mask)
        top, base = np.percentile(y, [2, 98])
        ht = base - top
        if ht < 24:
            continue
        upper = mask[int(top) : int(base - 0.22 * ht)]
        edges = np.flatnonzero(np.diff(np.r_[0, upper.sum(0) > 0.10 * ht, 0]))
        spans = [
            (a, b) for a, b in edges.reshape(-1, 2) if 0.05 * ht < b - a < 0.90 * ht
        ]
        if len(spans) != n:
            continue
        spacing = np.diff([b for a, b in spans])
        if spacing.min() < 0.56 * ht or spacing.min() < 0.76 * spacing.max():
            continue
        hits = []
        for idx, ((_, right), (left, _)) in enumerate(zip(spans, spans[1:]), 1):
            band = mask[
                int(base - 0.19 * ht) : int(base + 0.12 * ht) + 1, right + 1 : left - 1
            ]
            if (
                band.size
                and 0.007 * ht**2 < band.sum() < 0.052 * ht**2
                and (band.sum(0) > 1).sum() >= 0.06 * ht
            ):
                hits.append(idx)
        if len(hits) == 1:
            ballots.extend(hits)
    if len(ballots) >= 2 and len(set(ballots)) == 1:
        return ballots[0]
