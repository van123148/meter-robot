"""Reconcile dense-screen hypotheses without using reference values."""

import re

import numpy as np

from meter_robot.instrument_scene import location, prior_readings, valid_box
from meter_robot.measurement_units import live_reading
from meter_robot.physical_invariants import enforce_physical_invariants

from .fusion import available, live_area, plain, same, supplement
from .screen import SAFE, parse


def _primary_rows(result):
    if result.get("read_path") == "same_screen_fields":
        return result["channels"]
    return prior_readings(result)


def _corroborated_decimal(mark, segments, views, shape):
    """Accept a complete optical decimal only with spatial agreement from another reader."""
    text = mark["text"]
    if (
        mark["votes"] < 2
        or mark["prob"] < 0.85
        or not re.fullmatch(r"-?\d+\.\d+", text)
    ):
        return False
    for other in segments:
        if other["text"] == text and other["prob"] >= 0.75 and same(mark, other):
            return True
    height, width = shape
    for view in views:
        for polygon, value, confidence in view:
            candidate = value.strip().replace(",", ".").replace("−", "-")
            if confidence < 0.18 or candidate != text:
                continue
            pts = np.asarray(polygon) / [width, height]
            bounds = np.concatenate([pts.min(axis=0), pts.max(axis=0)]).tolist()
            if valid_box(bounds) and same(mark, dict(bbox=bounds)):
                return True
    return False


def _measured(row, shape):
    # A plain integer added by an independent pass needs its own local
    # measurement sign. Clocks and dates can be stacked next to a reading.
    if not row.get("unit") and "." not in (row.get("text") or ""):
        return False
    # Match the minimum relative glyph width in the OCR parser. Never
    # exclude a value because its digits repeat.
    h, w = shape
    left, top, right, bottom = location(row)
    return (right - left) * w >= 0.18 * len(plain(row)) * (bottom - top) * h


def combine(primary, panel, optical, segments, views, shape):
    """Preserve every existing public reading and add spatially distinct measurements."""
    if not available(primary) or not available(panel):
        return primary
    old = _primary_rows(primary)
    if live_reading(primary) and not old:
        return primary
    if any(
        not available(x) or not live_reading(x) or not valid_box(location(x))
        for x in old
    ):
        return primary
    readings = [dict(x) for x in old]
    observations = [
        x
        for x in _primary_rows(panel)
        if available(x) and live_reading(x) and valid_box(location(x))
    ]
    # Printed numerals around an analog dial can resemble a numeric LCD. A
    # unitless sequence alongside a pointer is insufficient on its own.
    pointer = any(x.get("kind") == "pointer" for x in old)
    _, markers = parse(views)
    if not pointer:
        for z in optical:
            if (
                not valid_box(z.get("bbox"))
                or any(same(a, z) for a in observations)
                or not _corroborated_decimal(z, segments, views, shape)
            ):
                continue
            observations.append(dict(supplement(z), read_path="corroborated_decimal"))
    changed = False
    for row in observations:
        if row.get("kind") != "digital" or not _measured(row, shape):
            continue
        if not live_area(dict(bbox=location(row)), markers, shape):
            continue
        hits = [i for i, a in enumerate(readings) if same(a, row)]
        if hits:
            # Two aligned optical passes may fill only an unlabelled value
            # with an identical numeric transcription. Never drop a prior row.
            if len(hits) == 1:
                prev = readings[hits[0]]
                if (
                    not prev.get("unit")
                    and row.get("unit")
                    and prev["value"] == row["value"]
                    and prev.get("kind") == "digital"
                    and valid_box(row.get("unit_bbox"))
                ):
                    prev.update(
                        unit=row["unit"],
                        quantity=row.get("quantity"),
                        unit_bbox=row["unit_bbox"],
                        unit_evidence="matching_panel_row",
                        **SAFE,
                    )
                    changed = True
            continue
        if pointer and not row.get("unit"):
            continue
        if (
            not row.get("unit")
            and row.get("read_path") == "multirow_lcd"
            and not any(
                a.get("unit") and a.get("kind") == "digital" for a in observations
            )
        ):
            continue
        readings.append(dict(row, **SAFE))
        changed = True
    if not changed:
        return primary
    if len(readings) == 1:
        return enforce_physical_invariants(readings[0])
    out = dict(
        kind="digital" if all(q["kind"] == "digital" for q in readings) else "mixed",
        status="multi_display",
        read_path="dense_panel",
        value=None,
        text=None,
        unit=None,
        reason="multiple_measurement_rows",
        field_count=len(readings),
        **SAFE,
    )
    # A stack of labelled rows need not imply multiple physical devices.
    # Preserve already established device inventories and pointer scenes.
    if primary.get("instruments") or pointer:
        out.update(instruments=readings)
    else:
        out.update(
            channels=readings,
            read_path="same_screen_fields",
            field_source="dense_panel",
        )
    return enforce_physical_invariants(out)
