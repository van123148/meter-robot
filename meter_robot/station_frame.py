"""Apply the same alignment, quality, deadline and reading checks to a photo or a video frame."""
from .capture_quality import inspect_capture
from .measurement_units import needs_review
from .observation_deadline import enter_deadline, exit_deadline, over_deadline
from .roi import StationAnchor, crop_roi, remap_result_boxes
from .station_guard import apply_station_guard


def decision(row):
    if row.get("status") in ("error", "stale"):
        return row["status"]
    if row.get("reason") in ("scene_time_budget_exceeded", "reader_hard_timeout", "reader_busy"):
        return "timeout"
    if row.get("retake_required"):
        return "retake"
    if needs_review(row) or row.get("scene_incomplete"):
        return "review"
    if row.get("repeatable_reading") is not None:
        return "confirmed"
    return "pending" if row.get("status") == "candidate" else "unreadable"


def _skip(reason, **evidence):
    return dict(status="unreadable", kind="unknown", reason=reason, value=None, unit=None,
                text=None, alarm=None, acceptance_passed=False, **evidence)


class StationFrame:
    """One reusable view per station visit. No image or reading cache across frames."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.anchor = StationAnchor(cfg) if cfg.get("reference_image") else None

    def read(self, reader, frame, kind=None, *, budget=None):
        roi = self.cfg.get("roi_bbox")
        evidence = {}
        token = enter_deadline(budget)
        try:
            if self.anchor:
                roi, match = self.anchor.locate(frame)
                evidence["alignment"] = match
                if roi is None:
                    return _skip(match["reason"], retake_required=True, **evidence)
            crop, effective = crop_roi(frame, roi)
            quality = inspect_capture(crop, self.cfg)
            if quality["enabled"]:
                evidence["capture_quality"] = quality
            if not quality["ok"]:
                result = _skip(quality["reasons"][0], retake_required=True)
            elif over_deadline():
                result = _skip("scene_time_budget_exceeded", scene_incomplete=True)
            else:
                result = reader.read_frame(crop, kind) if kind else reader.read_frame(crop)
                if over_deadline() and result.get("status") not in ("unreadable", "error"):
                    result = _skip("scene_time_budget_exceeded", scene_incomplete=True)
        finally:
            exit_deadline(token)
        result = remap_result_boxes(result, effective)
        return apply_station_guard(dict(result, **evidence), self.cfg)
