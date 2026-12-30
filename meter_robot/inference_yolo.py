"""Keep the host's CPU thread and CUDA visibility settings during inference.

Passing the string 'cpu' through Ultralytics' training device setup resets
torch's global thread count and modifies CUDA_VISIBLE_DEVICES. A resolved
device object selects the same backend without those side effects.
"""

from . import offline_detection
offline_detection()

import torch
from ultralytics import YOLO as _YOLO


class YOLO(_YOLO):
    """Local inference adapter. Never change the global Ultralytics class."""

    @torch.inference_mode()
    def predict(self, *args, **kwargs):
        device = kwargs.get("device", self.overrides.get("device"))
        if isinstance(device, str) and device.strip().lower() == "cpu":
            kwargs["device"] = torch.device("cpu")
        return super().predict(*args, **kwargs)
