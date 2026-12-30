"""Adjudicate ambiguous optical measurements at the end of a complete, automatic scene."""

import numpy as np
from . import panel_roles, unit_badges, dial_ends, printed_multiplier, engraved_arc


def review(reader, image, result, layout=None):
    expired = reader._over_budget
    if (
        not isinstance(result, dict)
        or expired()
        or reader.target_quantity is not None
        or reader.pointer_reader is not None
        or not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 36
        or result.get("station_id")
        or result.get("alarm") is not None
        or result.get("selected_instrument") is not None
        or result.get("selected_channel") is not None
    ):
        return result
    if layout and result.get("kind") in ("digital", "unknown"):
        from . import glass_context

        checked = glass_context.review(reader, image, result, layout)
        if checked is not result or expired():
            return checked
    if layout and result.get("kind") in ("pointer", "digital"):
        from . import tangent_symbols

        checked = tangent_symbols.review(image, result, layout, reader.root / "models", expired)
        if checked is not result or expired():
            return checked
    if result.get("kind") == "mixed" and layout:
        from . import panel_agreement

        checked = panel_agreement.printed_word(reader, image, result, layout)
        if checked is not result or expired():
            return checked
    if (
        result.get("kind") == "digital"
        and not result.get("instruments")
        and panel_roles.valid_input(result)
    ):
        from . import paired_screen, lcd_margin

        checked = lcd_margin.review(reader, image, result)
        if checked is not result or expired():
            return checked
        checked = paired_screen.review(image, result, reader.root / "models", expired)
        if expired():
            return result
        if checked is not result:
            from . import split_fraction

            return split_fraction.append(image, checked, layout, reader.root / "models", expired)
    if layout and result.get("kind") == "pointer":
        from . import panel_agreement

        checked = panel_agreement.electrical(reader, image, layout, result)
        if checked is not result or expired():
            return checked
        from .selector_conflict import screen_in_place_of_knob

        screen = screen_in_place_of_knob(reader, image, result, layout)
        if screen is not result:
            return screen
    if result.get("kind") == "pointer" or any(
        z.get("kind") == "pointer" for z in result.get("instruments") or []
    ):
        from . import face_review

        # The signed branch with explicit signs has priority on single,
        # unambiguous faces. Multi-face recovery must never use outside units.
        if (
            not panel_roles.valid_input(result)
            or result.get("instruments")
            or result.get("read_path") == "local_angular_bracket"
            or result.get("target_face")
        ):
            checked = face_review.review(image, result, layout, reader.root / "models", expired)
            if checked is not result or expired():
                return checked
    if result.get("status") == "multi_display" and result.get("kind") == "digital":
        from .stacked_readouts import frequency_channel

        out = frequency_channel(reader, image, result)
        if out is not result:
            return out
    if not panel_roles.valid_input(result):
        return result
    if layout and result.get("read_path") == "perspective_lcd_electrodes" and not result.get("unit"):
        from .stacked_readouts import rectified_unit

        out = rectified_unit(reader, image, result, layout)
        if out is not result:
            return out
    if layout and result.get("kind") == "digital" and result.get("unit") == "Hz":
        from .selector_conflict import unit_position

        changed = unit_position(reader, image, result, layout)
        if changed is not result:
            return changed
    folder = reader.root / "models"
    # Do not replace a measured quantity on a screen labelled as a setpoint.
    out = panel_roles.controller_context(image, result, folder, expired)
    if expired():
        return result
    out = unit_badges.review(image, out, folder, expired)
    if expired():
        return result
    if out is result and out.get("kind") == "digital" and out.get("status") == "multi_display":
        from .stacked_readouts import grouped

        return grouped(reader, image, out)
    if out is not result or out.get("kind") != "pointer":
        return out
    previous = out
    indexed = "instruments" in previous
    items = previous.get("instruments") or []
    if len(items) > 1:
        return previous
    if items:
        if not panel_roles.valid_input(items[0]) or items[0].get("kind") != "pointer":
            return previous
        out = items[0]
        if out.get("value") != previous.get("value") or out.get("unit") != previous.get("unit"):
            return previous
    from . import balanced_scale

    current = balanced_scale.review(image, out, folder, expired)
    if expired():
        return previous
    if current is not out:
        if not current.get("unit"):
            from .face_review import signed_name

            current = signed_name(image, current, folder, expired)
        if indexed:
            return panel_roles.result_pack(previous, [current], [])
        return current
    if (
        not indexed
        and not result.get("target_face")
        and result.get("read_path") != "local_angular_bracket"
    ):
        from . import face_review

        checked = face_review.review(image, result, layout, folder, expired)
        if checked is not result or expired():
            return checked
    if out.get("status") == "unreadable" and len(out.get("electrical_face_proposals") or []) == 1:
        numeral = getattr(reader.optical_dial, "numeral", None)
        current = (
            engraved_arc.review(image, out, folder, expired, numeral) if numeral is not None else out
        )
    elif dial_ends.eligible(out):
        numeral = getattr(reader.optical_dial, "numeral", None)
        current = dial_ends.review(image, out, folder, expired, numeral)
        if not expired():
            current = printed_multiplier.review(image, current, folder, expired, numeral)
    else:
        return previous
    if current is out or expired():
        return previous
    if indexed:
        row = {
            k: v
            for k, v in current.items()
            if k not in ("instruments", "instrument_count", "scene_route")
        }
        return panel_roles.result_pack(previous, [row], [])
    return current
