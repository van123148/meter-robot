"""Global physical-quantity invariants applied across all meter reading paths.

These checks enforce indisputable SI / physical constraints without any
model-specific or sample-specific hardcoding.
"""
from copy import deepcopy
import math

# Physical units whose measured magnitude is strictly non-negative on standard
# industrial/electrical meters (passive resistance, capacitance, frequency,
# absolute thermodynamic temperature).
NONNEGATIVE_ONLY_UNITS = frozenset({
    "Ω", "mΩ", "kΩ", "MΩ", "GΩ", "ohm", "Ohm", "OHM",
    "F", "mF", "µF", "μF", "uF", "nF", "pF",
    "Hz", "kHz", "MHz", "GHz",
    "K",
})

_NONNEGATIVE_QUANTITIES = frozenset({
    "resistance", "capacitance", "frequency",
})

_NEGATIVE_EPS = -1e-9
_CHILD_LIST_KEYS = ("instruments", "channels", "measurements")


def is_unit_physically_valid(value, unit):
    """Return False when (value, unit) violates a strict physical non-negativity law."""
    if not unit or not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return True
    if float(value) < _NEGATIVE_EPS and str(unit).strip() in NONNEGATIVE_ONLY_UNITS:
        return False
    return True


def _sanitize_entry(entry):
    """Sanitize a single reading dict in-place; return True if modified."""
    changed = False
    value = entry.get("value")
    unit = entry.get("unit")
    if not is_unit_physically_valid(value, unit):
        rejected = {
            "unit": unit,
            "reason": "negative_value_for_nonnegative_unit",
        }
        if entry.get("unit_bbox") is not None:
            rejected["unit_bbox"] = entry.pop("unit_bbox")
        if entry.get("unit_evidence") is not None:
            rejected["unit_evidence"] = entry.pop("unit_evidence")
        if entry.get("unit_checks") is not None:
            rejected["unit_checks"] = entry.pop("unit_checks")
        entry["unit"] = None
        if entry.get("quantity") in _NONNEGATIVE_QUANTITIES or (
            str(unit).strip() == "K" and entry.get("quantity") == "temperature"
        ):
            entry["quantity"] = None
        entry["rejected_unit"] = unit
        entry["unit_rejected_reason"] = "negative_value_for_nonnegative_unit"
        entry["rejected_unit_evidence"] = rejected
        changed = True

    for key in _CHILD_LIST_KEYS:
        children = entry.get(key)
        if not isinstance(children, list):
            continue
        if key == "measurements":
            kept = []
            for item in children:
                if isinstance(item, dict) and not is_unit_physically_valid(item.get("value"), item.get("unit")):
                    changed = True
                    continue
                kept.append(item)
            if len(kept) != len(children):
                entry[key] = kept
        else:
            for item in children:
                if isinstance(item, dict) and _sanitize_entry(item):
                    changed = True
    return changed


def enforce_physical_invariants(result):
    """Return a sanitized copy of result if any physical invariant is violated."""
    if not isinstance(result, dict):
        return result
    # Fast-path scan to avoid deepcopy on valid results.
    needs_fix = False
    stack = [result]
    while stack:
        cur = stack.pop()
        if not is_unit_physically_valid(cur.get("value"), cur.get("unit")):
            needs_fix = True
            break
        for key in _CHILD_LIST_KEYS:
            for child in (cur.get(key) or ()):
                if isinstance(child, dict):
                    stack.append(child)
    if not needs_fix:
        return result
    out = deepcopy(result)
    _sanitize_entry(out)
    return out
