"""Check a station's reading before confirmation, without correcting the observed value."""
import math

from .alarm import convert_unit
from .measurement_units import UNIT_QUANTITY, needs_review, quantity_matches
from .physical_invariants import is_unit_physically_valid
from .reading import parse_number

_STATE_KINDS = ("indicator", "switch", "knife_switch")


def validate_guard_config(cfg):
    """Validate optional display constraints. Physical bounds are in the station unit."""
    cfg = dict(cfg)
    unit = cfg.get("unit")
    if unit is not None:
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError("unit must be a nonempty string or null")
        cfg["unit"] = unit.strip()
    for flag in ("require_exact_unit", "assume_configured_unit"):
        if cfg.get(flag) is not None and not isinstance(cfg[flag], bool):
            raise ValueError(f"{flag} must be a boolean")
    limits = cfg.get("physical_range")
    if (limits is not None or cfg.get("require_exact_unit") or cfg.get("assume_configured_unit")) and not unit:
        raise ValueError("physical_range, require_exact_unit and assume_configured_unit need a station unit")
    if limits is not None:
        if (not isinstance(limits, (list, tuple)) or len(limits) != 2
                or not all(type(v) in (int, float) and math.isfinite(v) for v in limits)
                or limits[0] >= limits[1]):
            raise ValueError("physical_range must be two finite numbers in ascending order")
        cfg["physical_range"] = list(map(float, limits))
    places = cfg.get("decimal_places")
    if places is not None:
        if type(places) is not int or places < 0:
            raise ValueError("decimal_places must be a nonnegative integer")
        if cfg.get("kind") not in (None, "auto", "digital", "rolling_digits"):
            raise ValueError("decimal_places requires a digital display")
        if cfg.get("frac_wheels") not in (None, places):
            raise ValueError("decimal_places and frac_wheels disagree")
    states = cfg.get("allowed_states")
    if states is not None:
        if (not isinstance(states, list) or not states
                or not all(isinstance(s, str) and s.strip() for s in states)):
            raise ValueError("allowed_states must be a nonempty list of state names")
        cfg["allowed_states"] = list(dict.fromkeys(s.strip() for s in states))
    return cfg


def _check_units(result, cfg, reasons):
    value = result.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        reasons.append("invalid_value")
        return
    expected = cfg.get("unit")
    unit = result.get("unit")
    # Match the explicit opt-in used by StreamConsensus. Never overwrite contrary evidence.
    if not unit and cfg.get("assume_configured_unit") and result.get("kind") in (
            "digital", "rolling_digits", "double_pointer"):
        unit = expected
    if not isinstance(unit, str) or not unit.strip():
        reasons.append("missing_unit")
        return
    if not is_unit_physically_valid(value, unit):
        reasons.append("invalid_physical_value")
    if not quantity_matches(UNIT_QUANTITY.get(unit), cfg.get("target_quantity")):
        reasons.append("quantity_mismatch")
    if not expected:
        return
    converted = convert_unit(value, unit, expected)
    if converted is None or not math.isfinite(converted):
        reasons.append("unit_mismatch")
        return
    if cfg.get("require_exact_unit") and unit.replace("μ", "µ") != expected.replace("μ", "µ"):
        reasons.append("display_unit_mismatch")
    limits = cfg.get("physical_range")
    if limits is not None and not limits[0] <= converted <= limits[1]:
        reasons.append("outside_physical_range")


def _check_display(result, cfg, reasons):
    raw = result.get("text")
    try:
        text, value = parse_number(raw if isinstance(raw, str) else "")
    except ValueError:
        reasons.append("invalid_numeric_text")
        return
    if value != result.get("value"):
        reasons.append("text_value_mismatch")
    places = cfg.get("decimal_places")
    if result.get("kind") == "rolling_digits":
        width = cfg.get("num_wheels")
        if places is None:
            places = cfg.get("frac_wheels")
        if result.get("transition_indices"):
            if cfg.get("strict_transition", True):
                reasons.append("rolling_transition")
            else:
                # A fractional drum in motion can yield only the integer part by request.
                places, width = 0, result.get("int_wheels")
        if width is not None and len(text.lstrip("+-").replace(".", "")) != width:
            reasons.append("wheel_count_mismatch")
    if places is not None and len(text.partition(".")[2]) != places:
        reasons.append("decimal_places_mismatch")


def apply_station_guard(result, cfg):
    """Keep suspect candidates visible but exclude them from consensus and alarms."""
    if result.get("status") != "candidate" or not (
            cfg.get("station_id") or cfg.get("physical_range") is not None
            or cfg.get("decimal_places") is not None or cfg.get("require_exact_unit")
            or cfg.get("allowed_states") is not None):
        return result
    kind = result.get("kind")
    reasons = list(result.get("station_review_reasons") or [])
    expected = cfg.get("kind")
    if expected == "switch" and cfg.get("switch_subtype") in ("knife", "knife_switch"):
        expected = "knife_switch"
    if expected not in (None, "auto", kind):
        reasons.append("kind_mismatch")
    for flag in ("unit_inferred", "unit_conflict", "unit_rejected_reason", "wiring_conflict",
                 "optical_only", "scale_selection_uncertain", "fractional_conflict", "scene_incomplete"):
        if result.get(flag):
            reasons.append(flag)
    if kind in _STATE_KINDS:
        allowed = cfg.get("allowed_states")
        if allowed is not None and result.get("state") not in allowed:
            reasons.append("unexpected_state")
    else:
        _check_units(result, cfg, reasons)
        if kind in ("digital", "rolling_digits") or cfg.get("decimal_places") is not None:
            _check_display(result, cfg, reasons)
    if not reasons and needs_review(result):
        reasons.append("reader_review_required")
    if not reasons:
        return result
    return dict(result, review_required=True, station_review_reasons=list(dict.fromkeys(reasons)),
                measurements=[], alarm=None, acceptance_passed=False)
