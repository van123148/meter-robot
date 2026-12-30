"""Optional whole-image reading with local glyph and full-row verification.

Use python -m meter_robot.optical_readings --image PHOTO [--gpu].
The underlying reader and its alarm decisions are left intact.
"""
import argparse
import json

import cv2

from .dial_symbol import recover_unit
from .inclined_led import recover_led
from .lcd_symbols import lcd_temperature
from .measurement_units import UNIT_QUANTITY, live_reading, format_digital_row
from .multi_readings import MultiReadingReader, _eligible
from .physical_invariants import enforce_physical_invariants


def _single(prior):
    if (prior.get('kind') not in ('pointer', 'digital') or not live_reading(prior)
            or prior.get('instrument_count', 1) != 1 or prior.get('channels')
            or prior.get('instruments') or prior.get('observed_unit')
            or len(prior.get('measurements') or []) > 1
            or prior.get('scene_route') not in ('single', None)):
        return False
    # Apply the same restrictions to the two families, including a lock
    # on user-selected readings, states, safety decisions and confirmations.
    return _eligible(dict(prior, kind='digital'))


def refine(image, prior):
    """Check a single, unconfirmed result. Keep it unchanged on ambiguity."""
    if not _single(prior):
        return prior
    if prior['kind'] == 'pointer':
        update = recover_unit(image, prior)
        source = 'printed_dial_symbol'
    else:
        update = None
        if not prior.get('unit'):
            update = lcd_temperature(image, prior)
        source = 'temperature_glyphs'
        if not update:
            update = recover_led(image, prior)
            source = 'full_emissive_row'
    if not update:
        return prior
    out = dict(prior, **update)
    if update.get('unit'):
        out.update(quantity=UNIT_QUANTITY[update['unit']], unit_source=source)
    if update.get('text') and update['text'] != prior.get('text'):
        word = update['text']
        out.update(value=float(word), digit_string=''.join(c for c in word if c.isdigit()))
        out = format_digital_row(out)
        if 'bbox' in update:
            out.update(primary_row_bbox=update['bbox'], decimal_method='segment_geometry')
            for k in ('primary_row_confidence', 'dot_confidence'):
                out.pop(k, None)
    out.update(review_required=True, estimate_only=True, acceptance_passed=False,
               alarm=None, read_path=source, measurements=[])
    return enforce_physical_invariants(out)


class OpticalReader(MultiReadingReader):
    """One frame in, one event out. Extra checks add no learned parameters."""

    def read_frame(self, image):
        if max(image.shape[:2]) > 1280:
            scale = 1280 / max(image.shape[:2])
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return refine(image, super().read_frame(image))


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    reader = OpticalReader(gpu=args.gpu)
    with torch.inference_mode():
        result = reader.read(args.image)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, default=lambda x: x.tolist()))


if __name__ == '__main__':
    main()
