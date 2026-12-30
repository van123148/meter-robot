"""Read aligned LCD rows from independent whole-frame and close-up OCR views."""

import cv2

from meter_robot.instrument_scene import location, prior_readings, same, valid_box
from meter_robot.measurement_units import live_reading
from meter_robot.scene_validation import protected

from .screen import SAFE, enlarged, full


def merge(base, extra):
    if (
        not extra
        or protected(base)
        or any(base.get(k) for k in ("stale", "rejection_evidence", "held", "non_live"))
    ):
        return base
    old = [dict(row) for row in prior_readings(base)]
    if live_reading(base) and not old:
        return base
    if any(
        not valid_box(location(row)) or not live_reading(row) or protected(row)
        for row in old
    ):
        return base
    found = old[:]
    updated = False
    for q in extra:
        overlaps = [r for r in found if same(location(r), q["bbox"])]
        if overlaps:
            # Fill a missing unit only for an unambiguous same reading.
            if len(overlaps) == 1:
                r = overlaps[0]
                if (
                    r.get("kind") == "digital"
                    and not r.get("unit")
                    and q["unit"]
                    and r["value"] == q["value"]
                    and sum(same(location(r), z["bbox"]) for z in extra) == 1
                ):
                    r.update(
                        unit=q["unit"],
                        unit_bbox=q["unit_bbox"],
                        quantity=q["quantity"],
                        unit_evidence="matching_lcd_row",
                        **SAFE,
                    )
                    updated = True
            continue
        found.append(q)
        updated = True
    if not updated:
        return base
    if len(found) == 1 and not old:
        return found[0]
    result = dict(
        kind="digital" if all(r.get("kind") == "digital" for r in found) else "mixed",
        value=None,
        text=None,
        unit=None,
        status="multi_display",
        reason="multiple_instruments",
        read_path="multirow_lcd",
        **SAFE,
    )
    if live_reading(base):
        result = dict(base, **SAFE)
        if (
            old
            and old[0].get("unit_evidence") == "matching_lcd_row"
            and old[0]["value"] == base["value"]
        ):
            result.update(
                {
                    k: old[0][k]
                    for k in ("unit", "unit_bbox", "unit_evidence", "quantity")
                }
            )
    return dict(result, instruments=found, instrument_count=len(found))


def scan(ocr, small, native):
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    original = cv2.cvtColor(native, cv2.COLOR_BGR2GRAY) if native is not small else gray
    plain = full(ocr, gray)
    zooms = list(enlarged(ocr, gray, original, plain))
    return gray, original, plain, zooms
