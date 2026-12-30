"""Separate signed needle travel on centre-zero meters from electrical polarity."""

import math

CONVENTION = "left_negative_inferred_from_symmetric_electrical_scale"


def centered_indication(p):
    """A signed displacement is a screen reading. Do not send it to plant alarms.

    Support existing centre-zero solvers plus the mirrored numeral detector.
    A printed sign, active connection or station configuration has priority.
    """
    if not isinstance(p, dict) or p.get("kind") != "pointer" or p.get("status") != "candidate":
        return p
    if p.get("quantity") not in ("current", "voltage") or not p.get("unit"):
        return p
    if (
        p.get("alarm") is not None
        or p.get("acceptance_passed")
        or any(
            p.get(k)
            for k in (
                "wiring_conflict",
                "channels",
                "station_id",
                "configured_range",
                "active_range",
                "input_ports",
                "lead_evidence",
                "polarity_verified",
                "polarity_confirmed",
                "active_terminal",
                "target_face",
                "unit_conflict",
                "scale_selection_uncertain",
                "selector_evidence",
                "configured_polarity",
                "requested_quantity",
                "requested_quantities",
                "wiring_verified",
                "ambiguous_target",
                "review_required",
                "optical_only",
                "unit_inferred",
            )
        )
    ):
        return p
    if p.get("polarity") not in (None, CONVENTION):
        return p
    if p.get("reading_semantics") == "signed_pointer_deflection":
        return p
    magnitude = p.get("value")
    if (
        not isinstance(magnitude, (float, int))
        or isinstance(magnitude, bool)
        or not math.isfinite(magnitude)
    ):
        return p
    d = p.get("deflection") or {}
    if p.get("polarity") == CONVENTION:
        # A second solver has already applied the left-negative convention.
        indication = magnitude
        direction = "left" if indication < 0 else "right" if indication > 0 else "center"
        d = dict(
            d,
            zero_location="center",
            deflection_side=direction,
            polarity_confirmed=False,
            magnitude=abs(indication),
        )
    else:
        if p.get("reading_semantics") != "unsigned_magnitude" or p.get("polarity_confirmed") is not False:
            return p
        if d.get("zero_location") != "center" or d.get("polarity_confirmed") is not False:
            return p
        if d.get("corroborating_views", 0) < 2 or d.get("deflection_side") not in ("left", "right"):
            return p
        if magnitude < 0 or d.get("magnitude") != magnitude or p.get("multiplier", 1) != 1:
            return p
        if p.get("unit_evidence") != "centre_zero_written_units":
            return p
        direction = d["deflection_side"]
        indication = -magnitude if direction == "left" else magnitude
    d = dict(d, signed_displacement=indication, convention=CONVENTION)
    fields = dict(p)
    if p.get("polarity") is None and direction == "left":
        # Preserve the literal print separately. An interval marked 75,25,0
        # must describe the same branch and orientation as the displacement.
        for key in ("anchor_values", "scale_values", "local_anchor_values", "observed_scale_interval"):
            if not fields.get(key):
                continue
            seq = fields[key]
            if not all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0.0 for x in seq):
                return p
            fields["unsigned_" + key] = list(seq)
            fields[key] = [-float(x) if x else 0.0 for x in seq]
            if key == "observed_scale_interval":
                fields[key].sort()
    return dict(
        fields,
        deflection=d,
        value=indication,
        reading_semantics="signed_pointer_deflection",
        polarity=CONVENTION,
        polarity_verified=False,
        polarity_confirmed=False,
        estimated_polarity_only=True,
        review_required=True,
        measurements=[],
        alarm=None,
        estimate_only=True,
        acceptance_passed=False,
        confidence_calibrated=False,
        printed_magnitude=abs(magnitude),
        optical_only=True,
    )
