"""Local threshold & state alarm evaluation with SI unit scaling for robot inspection stations."""
import math
from .measurement_units import needs_review

# Map compatible units to a canonical base unit and scale factor.
_UNIT_SCALES = {
    # Voltage -> V
    "nV": ("V", 1e-9), "µV": ("V", 1e-6), "μV": ("V", 1e-6), "mV": ("V", 1e-3),
    "V": ("V", 1.0), "kV": ("V", 1e3), "MV": ("V", 1e6),
    # Current -> A
    "nA": ("A", 1e-9), "µA": ("A", 1e-6), "μA": ("A", 1e-6), "mA": ("A", 1e-3),
    "A": ("A", 1.0), "kA": ("A", 1e3), "MA": ("A", 1e6),
    # Pressure -> Pa
    "Pa": ("Pa", 1.0), "hPa": ("Pa", 100.0), "kPa": ("Pa", 1e3), "MPa": ("Pa", 1e6),
    "mbar": ("Pa", 100.0), "bar": ("Pa", 1e5), "psi": ("Pa", 6894.757293168),
    "kg/cm²": ("Pa", 98066.5), "kgf/cm²": ("Pa", 98066.5), "atm": ("Pa", 101325.0),
    "mmHg": ("Pa", 133.322387415), "inHg": ("Pa", 3386.389),
    # Resistance -> Ω
    "Ω": ("Ω", 1.0), "kΩ": ("Ω", 1e3), "MΩ": ("Ω", 1e6),
    # Frequency -> Hz
    "mHz": ("Hz", 1e-3), "Hz": ("Hz", 1.0), "kHz": ("Hz", 1e3), "MHz": ("Hz", 1e6),
    # Capacitance -> F
    "pF": ("F", 1e-12), "nF": ("F", 1e-9), "µF": ("F", 1e-6), "μF": ("F", 1e-6),
    "mF": ("F", 1e-3), "F": ("F", 1.0),
    # Length -> cm
    "cm": ("cm", 1.0),
    # Temperature -> °C (linear handled separately for °F if needed)
    "°C": ("°C", 1.0), "°F": ("°F", 1.0),
    # Rotation / speed / mass / energy / pct
    "rpm": ("rpm", 1.0), "r/min": ("rpm", 1.0),
    "km/h": ("m/s", 1.0 / 3.6), "m/s": ("m/s", 1.0), "mph": ("m/s", 0.44704),
    "g": ("kg", 1e-3), "kg": ("kg", 1.0), "lb": ("kg", 0.45359237), "oz": ("kg", 0.028349523),
    "Wh": ("Wh", 1.0), "kWh": ("Wh", 1e3),
    "µW": ("W", 1e-6), "μW": ("W", 1e-6), "mW": ("W", 1e-3), "W": ("W", 1.0), "kW": ("W", 1e3),
    "%": ("%", 1.0), "dBm": ("dBm", 1.0),
}


def convert_unit(value, src_unit, dst_unit):
    """Convert numeric value from src_unit to dst_unit if physically compatible, else None."""
    if src_unit == dst_unit:
        return float(value)
    if not src_unit or not dst_unit:
        return None
    if src_unit == "°C" and dst_unit == "°F":
        return float(value) * 9.0 / 5.0 + 32.0
    if src_unit == "°F" and dst_unit == "°C":
        return (float(value) - 32.0) * 5.0 / 9.0
    a = _UNIT_SCALES.get(src_unit)
    b = _UNIT_SCALES.get(dst_unit)
    if a is None or b is None or a[0] != b[0]:
        return None
    return float(value) * (a[1] / b[1])


def evaluate_threshold(result, cfg, *, confirmed=False):
    """Evaluate configured numeric/state alarm limits on a reading.

    When cfg['enable_alarm'] is falsy (default), returns alarm=None so unvalidated stations
    never emit production alarms and legacy behaviour remains intact.
    """
    enabled = bool(cfg.get("enable_alarm", False))
    low = cfg.get("low")
    high = cfg.get("high")
    expected_unit = cfg.get("unit")
    alarm_states = list(cfg.get("alarm_states") or [])

    check = {
        "enabled": enabled,
        "confirmed": bool(confirmed),
        "status": "unreadable",
        "candidate_alarm": None,
        "alarm": None,
        "reason": None,
        "low": low,
        "high": high,
        "expected_unit": expected_unit,
    }

    if result.get("status") in ("error", "stale"):
        check["status"] = result["status"]
        check["reason"] = result.get("reason") or result["status"]
        return check

    if result.get("wiring_conflict") or result.get("optical_only"):
        check.update(status="review_required", confirmed=False,
                     reason="wiring_conflict" if result.get("wiring_conflict") else "optical_only")
        return check
    if needs_review(result) or result.get("scene_incomplete"):
        check.update(status="review_required", confirmed=False,
                     reason="unit_inferred" if result.get("unit_inferred") else "review_required")
        return check

    state = result.get("state") or result.get("display_state")
    if state is not None and state in alarm_states:
        check["status"] = "state_alarm"
        check["candidate_alarm"] = True
        check["reason"] = f"alarm_state:{state}"
        if enabled and confirmed:
            check["alarm"] = True
        return check

    value = result.get("value")
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        if state is not None and result.get("status") != "unreadable":
            check["status"] = "normal"
            check["candidate_alarm"] = False
            if enabled and confirmed:
                check["alarm"] = False
        return check

    obs_unit = result.get("unit")
    compared_value = float(value)
    compared_unit = obs_unit

    if expected_unit:
        if not obs_unit:
            if cfg.get("assume_configured_unit"):
                compared_unit = expected_unit
                check["unit_assumed"] = True
                check["unit_source"] = "configured_station"
            else:
                check["status"] = "missing_unit"
                check["reason"] = f"expected_unit:{expected_unit}"
                return check
        else:
            converted = convert_unit(value, obs_unit, expected_unit)
            if converted is None:
                check["status"] = "unit_mismatch"
                check["reason"] = f"observed:{obs_unit}!=expected:{expected_unit}"
                return check
            compared_value = converted
            compared_unit = expected_unit

    check["compared_value"] = round(compared_value, 6)
    check["compared_unit"] = compared_unit

    is_low = low is not None and compared_value < float(low)
    is_high = high is not None and compared_value > float(high)
    if is_low:
        check["status"] = "low_alarm"
        check["candidate_alarm"] = True
        check["reason"] = f"{compared_value:.4g}<{low}"
    elif is_high:
        check["status"] = "high_alarm"
        check["candidate_alarm"] = True
        check["reason"] = f"{compared_value:.4g}>{high}"
    else:
        check["status"] = "normal"
        check["candidate_alarm"] = False

    if enabled and confirmed:
        check["alarm"] = bool(check["candidate_alarm"])
    return check
