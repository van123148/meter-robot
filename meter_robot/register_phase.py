"""Separate stable glyphs from ambiguous carries without completing unknown digits."""

import numpy as np


def gap_side(tile):
    """Index of the digit closer to the centre, from the inter-glyph gap."""
    strip = tile[:, 7:25, 1].astype(float)
    low, high = np.percentile(strip, [8, 92])
    if high - low < 28:
        return None
    ink = (strip - low) / (high - low)
    if np.median(strip[:, [0, -1]]) > (low + high) / 2:
        ink = 1 - ink
    profile = np.convolve(ink.mean(1), np.ones(5) / 5, "same")
    gap = 16 + int(np.argmin(profile[16:32]))
    # Reject a flat minimum, a border or a notch inside a single stroke.
    if gap in (16, 31) or profile[23] == profile[24] == profile[gap]:
        return None
    if min(profile[6:gap].max(), profile[gap + 1 : -6].max()) - profile[gap] < 0.1:
        return None
    return int(gap < 24)


def adjacent_digit(views):
    """Compare the two physical glyphs crossing the last aperture.

    Views are ordered from the centre towards each edge. A strong pair
    should be consecutive *before* imposing any mechanical constraint.
    The nearest digit must be consistently supported from both heights.
    """
    if views.shape != (2, 3, 2, 11) or not np.isfinite(views).all():
        return None
    side = views.mean((1, 2))
    top, bottom = map(int, side[:, :10].argmax(1))
    # At 9 to 0 the adjacent drum itself may be carrying.
    if top + 1 != bottom:
        return None
    a, b = float(side[0, top]), float(side[1, bottom])
    if min(a, b) < 0.3 or max(a, b) < 0.55 or abs(a - b) < 0.15:
        return None
    if (
        min(views[0, :, :, top].mean(1).max(), views[1, :, :, bottom].mean(1).max())
        < 0.45
    ):
        return None
    which = int(b > a)
    digit = (top, bottom)[which]
    # Require corroboration in the crops closest to the window centre.
    near = views[:, 0].mean(1)
    if near[which, digit] < 0.25 or near[0, top] == near[1, bottom]:
        return None
    if (near[0, top] > near[1, bottom]) != (which == 0):
        return None
    if (views[which, :, :, digit].mean(0) < 0.4).any():
        return None
    return (
        digit,
        max(a, b),
        {
            "upper": top,
            "lower": bottom,
            "upper_support": round(a, 3),
            "lower_support": round(b, 3),
        },
    )


def stationary_digit(votes, core, detector, digit):
    """Require agreement between the two heights and three local vertical shifts.

    A conflicting digit with appreciable independent support, or any crop
    dominated by the transition class, is a reason to keep the uncertainty.
    """
    if digit < 0 or digit > 9:
        return False
    if not all(np.isfinite(a).all() for a in (votes, core, detector)):
        return False
    if (votes.argmax(1) != digit).any() or (core.argmax(1) != digit).any():
        return False
    if detector.max() >= 0.30 and int(detector.argmax()) != digit:
        return False
    return bool(
        core[:, digit].min() >= 0.80
        and core[:, digit].mean() >= 0.90
        and votes[:, digit].mean() >= 0.50
    )


def preserve_integer(event):
    """Expose the stable, localized integer field separately from an unresolved fraction.

    The full display remains unreadable. Do not round or impute a fractional value.
    """
    if event.get("reason") != "rolling_digit_in_transition":
        return event
    n = event.get("int_wheels", 0)
    digits = event.get("digits") or []
    conf = event.get("slot_confidences") or []
    text = event.get("integer_text")
    layout = event.get("layout_evidence") or {}
    if not (
        isinstance(text, str)
        and text.isdigit()
        and len(text) == n
        and 0 < n < len(digits) == len(conf)
        and text == "".join(digits[:n])
        and event.get("transition_indices")
        and all(n <= i < len(digits) for i in event["transition_indices"])
        and layout.get("fraction_source")
        in ("red_suffix", "relative_red_suffix", "ink_red_suffix", "configured")
        and not any(i < n for i in layout.get("inferred_centers", []))
        and min(conf[:n]) >= 0.55
        and np.mean(conf[:n]) >= 0.75
    ):
        return event
    partial = {
        "scope": "integer_only",
        "text": text,
        "unit": event.get("unit"),
        "digit_boxes": (event.get("digit_boxes") or [])[:n],
        "review_required": True,
        "alarm": None,
        "acceptance_passed": False,
    }
    return dict(event, partial_reading=partial, review_required=True)
