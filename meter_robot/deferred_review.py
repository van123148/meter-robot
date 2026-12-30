"""Optional local spool for a second look at unconfirmed bursts, off the capture path."""
import argparse
import json
from pathlib import Path
import time
from uuid import uuid4

import cv2
import numpy as np

from .patrol import PatrolEnginePool, validate_station
from .roi import crop_roi
from .station_guard import apply_station_guard


def _publish(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def enqueue(out, cfg, frame, event):
    """Store only the effective crop. Publish the request after the image is complete."""
    folder = Path(out) / "review_queue" / uuid4().hex
    folder.mkdir(parents=True)
    roi = event.get("station_roi_bbox")
    crop, _ = crop_roi(frame, roi)
    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        raise ValueError("Cannot encode review frame")
    (folder / "crop.png").write_bytes(buf.tobytes())
    settings = {k:v for k,v in cfg.items() if k not in (
        "reference_image", "anchor_bbox", "alignment_min_score", "roi_bbox", "endpoint", "model",
        "capture_quality", "api_key", "token")}
    _publish(folder / "request.json", dict(
        station=settings, captured_at=event["captured_at"], frame=event["frame"],
        decision=event["decision"], reason=event.get("reason"), roi=roi,
    ))
    return str(folder)


def review_one(folder, pool):
    """No feedback to video consensus, live readings or alarms, even on success."""
    job = json.loads((folder / "request.json").read_bytes())
    cfg = validate_station(job["station"])
    cfg.update(time_budget_s=None, enable_alarm=False, defer_review=False)
    if cfg["engine"] == "auto" and cfg["kind"] == "auto" and not cfg.get("all_instruments"):
        cfg["auto_scene"] = True
    reader = pool.get(cfg)
    path = folder / "crop.png"
    if hasattr(reader, "read_frame"):
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid review image")
        args = (cfg["kind"],) if cfg["engine"] in ("auto", "components", "switch") else ()
        result = reader.read_frame(image, *args)
    else:
        result = reader.read(path, cfg["kind"])
    result = apply_station_guard(result, cfg)
    return dict(result, station_id=cfg["station_id"], asset_id=cfg["asset_id"],
                captured_at=job["captured_at"], reviewed_at=time.time(), frame=job["frame"],
                source_roi=job["roi"], coordinates="crop", decision="review", review_required=True,
                measurements=[], repeatable_reading=None, alarm=None, acceptance_passed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path, help="A station's review_queue directory")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--watch", action="store_true", help="Poll for new jobs until interrupted")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
    pool = PatrolEnginePool(gpu=args.gpu)
    while True:
        for request in sorted(args.queue.glob("*/request.json")):
            dest = request.with_name("review.json")
            if dest.exists():
                continue
            try:
                result = review_one(request.parent, pool)
            except Exception as exc:
                result = dict(status="error", error=str(exc), review_required=True,
                              alarm=None, acceptance_passed=False)
            _publish(dest, result)
            print(dest, result["status"], flush=True)
        if not args.watch:
            break
        time.sleep(1)


if __name__ == "__main__":
    main()
