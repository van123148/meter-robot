"""CPU-only registered electrical dial reader for memory-constrained patrol points."""
from pathlib import Path

import cv2
import numpy as np

from .electrical_registration import ElectricalRegistration


class ElectricalLiteReader:
    def __init__(self, root=None):
        root = Path(root or Path(__file__).resolve().parents[1])
        self.registration = ElectricalRegistration(root/'models/electrical_print_registration.npz')

    def read_frame(self, image, kind=None):
        hit = self.registration.read_verified(image)
        result = dict(kind='pointer', status='unreadable', value=None, unit=None,
                      acceptance_passed=False, alarm=None, confidence_calibrated=False,
                      read_path='registered_electrical_face')
        if hit is None:
            return dict(result, reason='registered_print_and_needle_not_verified')
        return dict(result, status='candidate', value=hit['value'], unit=hit['unit'],
                    anchor_values=hit['values'], observed_scale_interval=[min(hit['values']),max(hit['values'])],
                    tip_xy_normalized=hit['tip'], pivot_xy_normalized=hit['pivot'],
                    pivot_kind='visible_needle_base', evidence_count=hit['support'],
                    supporting_calibrations=hit['supporting_calibrations'],
                    line_signal=hit['line_signal'], numeral_agreement=hit['ink_score'],
                    unit_correlation=hit['unit_score'])

    def read(self, path, kind=None):
        image = cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Cannot decode image')
        return self.read_frame(image)
