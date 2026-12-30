"""Opt-in native-resolution reader for multiple, concurrently visible measurements."""

from pathlib import Path

import cv2
import torch

from meter_robot.multi_readings import MultiReadingReader, augment
from meter_robot.optical_readings import refine

from .assets import model_directory
from .combine import combine
from .fusion import available
from .fusion import refine as refine_glyphs
from .screen import rows
from .segments import upgrade
from .stack import merge, scan


def read_views(native, small, base, primary, plain, zooms):
    """Decode detected text, segmented glyphs and seven-segment rows on the same photo."""
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    original = cv2.cvtColor(native, cv2.COLOR_BGR2GRAY) if native is not small else gray
    views = plain + zooms
    stacked = merge(base, rows(gray, views, original))
    checked, optical = refine_glyphs(native, small.shape[:2], views, stacked)
    panel, segments = upgrade(native, checked, optical)
    return combine(primary, panel, optical, segments, views, small.shape[:2])


class DensePanelReader(MultiReadingReader):
    """Use ordinary whole-image inference followed by native-scale optical corroboration.

    The parent reader loads the local base meter models. Additional shape and
    segment models are tiny CPU modules shared across photos of the same meter set.
    """

    def __init__(self, *, gpu=False, root=None):
        super().__init__(gpu=gpu, root=root)
        self.model_dir = Path(self.base.root) / "models"
        for filename in ("panel_shapes.pt", "panel_centers.pt"):
            if not (self.model_dir / filename).is_file():
                raise FileNotFoundError(self.model_dir / filename)

    @torch.inference_mode()
    def read_frame(self, image):
        small = image
        if max(image.shape[:2]) > 1280:
            scale = 1280 / max(image.shape[:2])
            small = cv2.resize(
                image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        base = self.base.read_frame(small.copy())
        primary = refine(small, augment(small, base, self.base.digital.display_ink))
        if not available(primary) or not available(base):
            return primary
        token = model_directory.set(self.model_dir)
        try:
            _, _, plain, zooms = scan(self.base.pointer.ocr, small, image)
            return read_views(image, small, base, primary, plain, zooms)
        finally:
            model_directory.reset(token)
