"""Keep camera processes free of backend imports."""

import os

os.environ.setdefault("YOLO_VERBOSE", "False")


def offline_detection():
    """Load detector settings only in the inference process."""
    try:
        from ultralytics.utils import SETTINGS

        if SETTINGS.get("sync", True):
            SETTINGS["sync"] = False
    except Exception:
        pass
