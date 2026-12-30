"""Resolve a missing decimal using colour evidence visible at the window edge."""

import cv2
import numpy as np


def _stripes(image, boxes):
    """Sample the drum axis and its rim independent of camera orientation."""
    size = np.asarray([image.shape[1], image.shape[0]] * 2)
    rects = np.asarray(boxes, dtype=float) * size
    centers = (rects[:, :2] + rects[:, 2:]) / 2.0
    axis = centers[-1] - centers[0]
    axis /= max(1.0, np.linalg.norm(axis))
    normal = np.array([-axis[1], axis[0]])
    steps = np.diff(centers @ axis)
    pitch = np.median(steps)
    if pitch < 6 or min(steps) < 0.60 * pitch or max(steps) > 1.7 * pitch:
        return
    shape = rects[:, 2:] - rects[:, :2]
    depth = np.median(shape @ np.abs(normal))
    thickness = np.clip(depth, 0.65 * pitch, 1.50 * pitch)
    width = axis * 0.78 * pitch
    height = normal * 1.75 * thickness
    result = []
    for center in centers:
        transform = np.column_stack(
            [width / 24.0, height / 48.0, center - (width + height) / 2]
        )
        result.append(
            cv2.warpAffine(
                image,
                transform,
                (24, 48),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
        )
    return np.stack(result)


def _relative_colour(views):
    """Red ink decreases green relative to red, also under coloured lighting."""
    b, g, r = np.moveaxis(views.astype(np.float32), -1, 0)
    # Normalize per channel to the measured integer glass, not a fixed hue.
    ref = slice(0, max(1, len(views) // 3))
    rg = np.log((r + 15) / (g + 15))
    rb = np.log((r + 15) / (b + 15))
    rg -= np.median(rg[ref, 8:40, :])
    rb -= np.median(rb[ref, 8:40, :])
    return np.minimum(rg, 0.5 * (rg + rb))


def _suffix(chroma):
    # Require contrast above both glass noise and the neutral side.
    ref = chroma[: max(1, len(chroma) // 3), 9:39, :]
    cut = max(0.15, 3 * np.median(np.abs(ref - np.median(ref))))
    active = chroma > cut
    body = active[:, 9:39, 3:-3].mean(axis=(1, 2))
    whole = active[:, 2:-2, 1:-1].mean(axis=(1, 2))
    # A red rectangular surround may have no colour inside the digit mask.
    rows = active[:, :, 3:-3].mean(axis=2)
    rim = np.minimum(rows[:, :16].max(1), rows[:, -16:].max(1))
    splits = []
    for scores, min_fraction in ((body, 0.07), (whole, 0.08), (rim, 0.56)):
        pos = int(np.argmax(np.diff(scores))) + 1
        left, right = scores[:pos], scores[pos:]
        if min(right) >= min_fraction and min(right) > max(
            0.75 * min_fraction + max(left), 2 * np.mean(left)
        ):
            splits.append(pos)
    if len(splits) < 2 or len(set(splits)) != 1:
        return
    return splits[0]


def recover_layout(image, prior):
    """Only a geometrically registered, stable row can yield an additional reading."""
    if (
        prior.get("status") != "unreadable"
        or prior.get("reason") != "decimal_position_ambiguous"
        or prior.get("kind") != "rolling_digits"
        or prior.get("alarm") is not None
        or prior.get("acceptance_passed")
        or prior.get("transition_indices")
        or prior.get("read_path") != "full_row"
    ):
        return prior
    evidence = prior.get("layout_evidence") or {}
    boxes = prior.get("digit_boxes") or []
    digits = prior.get("digits") or []
    confidences = prior.get("slot_confidences") or []
    if (
        evidence.get("fraction_source") == "configured"
        or len(digits) < 2
        or not len(digits) == len(boxes) == len(confidences)
        or not "".join(digits).isdigit()
    ):
        return prior
    tiles = _stripes(image, boxes)
    if tiles is None:
        return prior
    rel = _relative_colour(tiles)
    n = len(boxes)
    point = _suffix(rel)
    trim = 0
    if point is None:
        # Do not count a unit sign beyond the red frame as a wheel. Only
        # consider slots extrapolated beyond *all* direct wheel detections.
        inferred = set(evidence.get("inferred_centers") or [])
        while n - trim - 1 in inferred:
            trim += 1
        if not trim or trim >= n - 1 or evidence.get("count_source") == "configured":
            return prior
        point = _suffix(rel[:-trim])
        if point is None or np.mean(rel[-1] > 0.15) > 0.04:
            return prior
        n -= trim
    if point < n / 2 or not 0 < point < n:
        return prior
    digits = digits[:n]
    integer, fraction = "".join(digits[:point]), "".join(digits[point:])
    text = integer + "." + fraction
    boxes = boxes[:n]
    bbox = [
        min(p[0] for p in boxes),
        min(p[1] for p in boxes),
        max(p[2] for p in boxes),
        max(p[3] for p in boxes),
    ]
    info = dict(evidence, fraction_source="window_colour", removed_extrapolated=trim)
    if trim:
        info.update(
            inferred_centers=[j for j in inferred if j < n],
            phase_views=(evidence.get("phase_views") or [])[:n],
        )
    return dict(
        prior,
        text=text,
        status="candidate",
        display_state="ok",
        reason=None,
        num_wheels=n,
        digits=digits,
        int_wheels=point,
        frac_wheels=n - point,
        integer_text=integer,
        value=float(text),
        digit_boxes=boxes,
        bbox=bbox,
        slot_confidences=confidences[:n],
        layout_evidence=info,
        confidence=min(confidences[:n]),
        alarm=None,
        acceptance_passed=False,
        review_required=True,
        estimate_only=True,
    )
