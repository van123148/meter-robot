"""Inspect the original frame after an unrestricted automatic scene reading."""

import numpy as np

from . import arc_review, axis_evidence, balance_axis, display_channels
from . import range_ring, range_strip, rod_field, rod_read, strip_review, symbol_margin
from .measurement_units import needs_review
from .observation_deadline import remaining
from .optical_inference import inference_device
from .panel_roles import result_pack

# Decoders load lazily. An older device bundle may lack an entire model group.
_SCREEN = (
    "screen_channels.torchscript",
    "screen_context.torchscript",
    "screen_reality.torchscript",
    "active_electrodes.torchscript",
    "decimal_readout.torchscript",
    "decimal_photo.torchscript",
    "row_caption.torchscript",
    "plate_imprint.torchscript",
    "annunciator_word.torchscript",
)


def _need_shaft(p, layout, evidence):
    if not rod_read.possible(p):
        return False
    if p.get("status") == "unreadable":
        return True
    rows = p.get("instruments") or [p]
    if any(row.get("kind") != "pointer" for row in rows):
        return False
    if any(
        not row.get("unit") or row.get("read_path") in ("local_angular_bracket", "verified_isolated_dial")
        for row in rows
    ):
        return True
    return (
        len(layout.get("cab", ())) >= 2
        or len(layout.get("face", ())) >= 2
        or (not evidence and any(row.get("graduation_evidence") for row in rows))
    )


def _ranges(image, p, evidence, folder, expired):
    """Use each dial's own strip or decimal positions, preserving its siblings."""
    if p.get("kind") != "pointer" or not arc_review.eligible(p) or p.get("channels"):
        return p
    rows = p.get("instruments") or [p]
    wh = np.array(image.shape[1::-1])
    revised = []
    for row in rows:
        if expired():
            return p
        out = row
        if (
            row.get("kind") == "pointer"
            and row.get("value") is not None
            and row.get("bbox")
            and arc_review.eligible(row)
            and not needs_review(row)
        ):
            if range_strip.bare(row):
                tags = range_strip.guesses(image, row["bbox"], folder, expired)
                out = range_strip.apply(row, tags, wh)
            elif row.get("graduation_evidence") and evidence:
                votes = range_strip.decimal_votes(image, row, evidence, folder, expired)
                out = range_strip.correct_decimal(row, votes)
        revised.append(out)
    if expired() or all(a is b for a, b in zip(rows, revised)):
        return p
    return result_pack(p, revised, [])


def _dials(image, p, layout, folder, expired):
    if not axis_evidence.allowed(p, layout) or not (arc_review.eligible(p) or rod_read.possible(p)):
        return p
    evidence = axis_evidence.descriptors(image, p, layout, folder, expired)
    current = p
    if evidence and arc_review.eligible(p) and not expired():
        current = arc_review.merge(image, p, arc_review.arc.read(image, evidence))
    if not expired() and _need_shaft(current, layout, evidence):
        # Localize on the original regions. Compare with any improved arc
        # only after the independent shaft model has returned its observations.
        objects = rod_field.measure(image, p, layout, folder, expired, evidence=evidence)
        if objects and not expired():
            current = rod_read.merge(image, current, objects, folder, expired)
            if rod_read.possible(current) and not expired():
                records = balance_axis.observe(image, current, objects, folder, expired)
                if records and not expired():
                    current = balance_axis.merge(image, current, objects, records, folder, expired)
    return p if expired() else _ranges(image, current, evidence, folder, expired)


def _native(value):
    """Keep new evidence usable with the standard JSON encoder on the device."""
    if isinstance(value, dict):
        return {k: _native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_native(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value


def _provisional(row):
    out = dict(
        row,
        optical_only=True,
        review_required=True,
        estimate_only=True,
        acceptance_passed=False,
        alarm=None,
        measurements=[],
    )
    for key in (
        "threshold_check",
        "confirmed_value",
        "confirmed",
        "confirmed_text",
        "accepted",
        "alarm_status",
        "acceptance_report",
        "decision",
    ):
        out.pop(key, None)
    for key in ("instruments", "channels", "displays", "readings"):
        if not isinstance(row.get(key), (list, tuple)):
            continue
        out[key] = [item if not isinstance(item, dict) else _provisional(item) for item in row[key]]
    return out


def _counterweight_conflict(image, row):
    """Check a local scale interpolation against both sides of the pivot.

    A short broad counterweight can point to perfectly legible numbers.
    Require a long thin dark ridge on the other side, a broad near-hub
    patch and a break on the reported side. Do not guess a replacement
    value, direction of increase, zero or sign.
    """
    if (
        row.get("read_path") != "local_angular_bracket"
        or row.get("kind") != "pointer"
        or row.get("status") != "candidate"
        or not arc_review.eligible(row)
        or row.get("multiplier", 1) != 1
        or row.get("channels")
        or row.get("instruments")
        or row.get("active_range") is not None
        or row.get("alarm") is not None
    ):
        return row
    import cv2

    pair = [row.get(k) for k in ("pivot_xy_normalized", "tip_xy_normalized")]
    if any(np.shape(v) != (2,) for v in pair):
        return row
    wh = np.array(image.shape[1::-1])
    pivot, tip = np.asarray(pair, float) * wh
    ray = tip - pivot
    radius = np.linalg.norm(ray)
    if not np.isfinite(radius) or radius < 58:
        return row
    # Unroll two arcs in native pixel coordinates. Use the two local flanks
    # as a background estimate to reject bezels and one-sided shadows.
    angles = np.radians(np.arange(-30, 30.1, 0.5)) + np.arctan2(ray[1], ray[0])
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    offset = radius * np.linspace(0.25, 0.86, 64)[:, None, None] * directions[None]
    points = np.vstack((pivot + offset, pivot - offset))
    if (points < 1).any() or (points >= wh - 1).any():
        return row
    pixels = cv2.remap(image, np.float32(points), None, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY).astype(np.float32)
    forward, reverse = np.split(gray, 2)
    if np.mean(forward[:12, 18:103] < 80) < 0.35:
        return row

    def continuous(band):
        center = band[17:, 16:-16]
        flanks = np.minimum(band[17:, :-32], band[17:, 32:])
        dark = (center < 90) & (flanks - center > 44)
        return np.max(np.stack([dark[:, i : i + 85] for i in range(5)]), axis=0).mean(axis=0)

    a, b = continuous(forward), continuous(reverse)
    if max(a) > 0.44 or max(b) < 0.86:
        return row
    evidence = dict(
        previous_value=row.get("value"),
        previous_unit=row.get("unit"),
        forward_support=round(float(max(a)), 3),
        opposite_support=round(float(max(b)), 3),
        pivot_xy_normalized=pair[0],
        previous_tip_xy_normalized=pair[1],
    )
    return dict(
        kind="pointer",
        status="unreadable",
        reason="counterweight_conflict",
        read_path="opposite_shaft_check",
        value=None,
        unit=None,
        text=None,
        quantity=None,
        bbox=row.get("bbox"),
        shaft_evidence=evidence,
        reacquire_recommended=True,
        review_required=True,
        optical_only=True,
        estimate_only=True,
        alarm=None,
        measurements=[],
        acceptance_passed=False,
    )


def review(reader, image, result, layout):
    expired = reader._over_budget
    if (
        not layout
        or expired()
        or remaining() is not None
        or reader.target_quantity is not None
        or reader.pointer_reader is not None
        or getattr(reader, "camera_preview", False)
        or not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 48
        or not isinstance(result, dict)
        or result.get("status") not in ("candidate", "multi_display", "unreadable")
        or result.get("kind") not in ("pointer", "digital", "mixed", "unknown")
        or result.get("alarm") is not None
        or result.get("selected_instrument") is not None
        or result.get("selected_channel") is not None
        or result.get("active_range") is not None
        or result.get("active_terminal") is not None
        or result.get("configured_range") is not None
        or result.get("terminal_range") is not None
        or any(
            result.get(k)
            for k in (
                "requested_quantity",
                "requested_quantities",
                "display_state",
                "station_id",
                "target_roi",
                "input_ports",
                "selector_evidence",
                "range_override",
                "multirange_evidence",
                "lead_evidence",
                "accepted",
                "ambiguous_target",
                "wiring_conflict",
                "unit_conflict",
                "acceptance_passed",
                "confirmed",
                "frozen_value",
            )
        )
    ):
        return result
    folder = reader.root / "models"
    if not (folder / "plate_imprint.torchscript").is_file():
        return result
    with inference_device(getattr(reader, "gpu", False)):
        p = symbol_margin.review(reader, image, result)
        if p is result and not expired():
            p = strip_review.review(reader, image, p, layout, folder)
        if p is result and not expired():
            p = range_ring.review(reader, image, p)
        if not expired():
            p = _dials(image, p, layout, folder, expired)
        if p is not result and p.get("read_path") == "shaft_and_numbered_ticks" and not expired():
            from . import printed_multiplier

            p = printed_multiplier.review_arc(reader, image, p, folder, expired)
        if (
            not expired()
            and display_channels.possible(p, layout)
            and all((folder / name).is_file() for name in _SCREEN)
        ):
            p = display_channels.review(reader, image, p, layout, folder)
        if not expired():
            p = _counterweight_conflict(image, p)
    if p is result or expired():
        return result
    return _native(_provisional(p))
