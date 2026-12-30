"""Offline whole-photo reader for a single, linearly graduated pointer gauge."""

import argparse
import json
from collections import Counter
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import torch

from .arc_geometry import find_faces, needle
from .arc_labels import observe, unwrap
from .arc_scale import read_angle, scales, wrap
from .arc_ticks import recover
from .dial_symbol import recover_unit
from .scale_numeral import ScaleNumeral


def _map(matrix, coords, size):
    pts = cv2.perspectiveTransform(np.array(coords, dtype=np.float64)[None], matrix)[0]
    return np.clip(pts / size, 0, 1)


def _unit(face, ballots, scale):
    # A degree ring / pair of percent loops is independent of reading text.
    shape = recover_unit(
        face,
        {"kind": "pointer", "status": "candidate", "value": 0.0, "bbox": [0, 0, 1, 1]},
    )
    tally = Counter()
    for view in ballots:
        for key, value in view.items():
            tally[key] += min(1.0, value)
    if shape:
        tally[shape["unit"]] += 1.25
    if scale["values"][0] < 0 or scale["values"][-1] > 100:
        tally.pop("%", None)
    if not tally:
        return None
    winner, score = tally.most_common(1)[0]
    return winner if score > 0.12 else None


def _result(view, image_shape, ray, path, ticks, ballots):
    h, w = image_shape[:2]
    matrix = view["to_image"]
    xy = _map(matrix, [ray["pivot"], ray["tip"]], [w, h])
    a = np.linspace(0.0, 2 * np.pi, 72, endpoint=False)
    ring = _map(matrix, 320 + 300 * np.stack((np.cos(a), np.sin(a)), 1), [w, h])
    value, extra = read_angle(path, ray["angle"])
    limits = [path["values"][0], path["values"][-1]]
    # A dense tick fit can refine the interpolation locally. Do not silently
    # change the order of magnitude or jump by a major division.
    if ticks:
        mean = np.mean(limits)
        rate = ticks["pitch"] / ticks["minor_step"]
        center = ticks["start_angle"] + (mean - limits[0]) * rate
        interpolated = mean + wrap(ray["angle"] - center) / rate
        if abs(value - interpolated) < 0.25 * path["step"]:
            value = 0.5 * (value + interpolated)
    unit = _unit(view["face"], ballots, path)
    return {
        "kind": "pointer",
        "instrument_type": "pointer",
        "status": "candidate",
        "read_path": "arc_consensus",
        "value": float(value),
        "unit": unit,
        "bbox": np.round(np.r_[ring.min(0), ring.max(0)], 7).tolist(),
        "pivot_xy_normalized": xy[0].tolist(),
        "tip_xy_normalized": xy[1].tolist(),
        "anchor_values": path["values"],
        "angle_degrees": round(float(ray["angle"]), 3),
        "observed_scale_interval": limits,
        "scale_interval": ticks["limits"] if ticks else limits,
        # Label extent can be a strict subset of the instrument's range.
        "range_basis": "tick_extent" if ticks else "label_extent",
        "scale_evidence": {
            "angles": np.round(path["angles"], 3).tolist(),
            "label_view": path["mode"],
            "recovered_signs": path["recovered_signs"],
            "sign_direction_assumed": bool(
                path["recovered_signs"]
                and len(path["recovered_signs"]) == sum(v < 0 for v in path["values"])
            ),
            "mean_error_degrees": round(path["residual"], 3),
            "degrees_per_unit": round(path["degrees_per_unit"], 6),
            "major_step": path["step"],
            "ticks": ticks,
            "extrapolated_intervals": round(extra, 3),
        },
        "confidence": None,
        "alarm": None,
        "acceptance_passed": False,
        "estimate_only": True,
        "review_required": True,
    }


class ArcReader:
    """Use angular consensus when present and preserve the whole-scene path otherwise."""

    def __init__(self, *, gpu=False, root=None):
        self.root = (
            Path(root) if root is not None else Path(__file__).resolve().parents[1]
        )
        self.gpu = gpu

    @cached_property
    def scene(self):
        from .panel_fields import DensePanelReader

        return DensePanelReader(root=self.root, gpu=self.gpu)

    @cached_property
    def numeral(self):
        return ScaleNumeral(
            self.root / "models/scale_numeral.torchscript",
            "cuda" if self.gpu else "cpu",
        )

    def _propose(self, im):
        views = find_faces(im)
        candidates = []
        for view in views[:2]:
            face = view["face"]
            rays = needle(face)
            if not rays:
                continue
            gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            votes = []
            modes = [0, "arc", 1, 3, 2]
            fits = []
            # Try both letter layouts with the compact sequence recognizer.
            # A complete grid plus an independent unit symbol needs no scene OCR.
            for mode, patch in ((0, gray), ("arc", unwrap(gray))):
                labels, _ = observe(patch, mode, None, self.numeral, detect_text=False)
                fits.extend(scales(labels))
            if fits:
                path = max(fits, key=lambda q: q["score"])
                if (
                    len(path["values"]) >= 5
                    and path["score"] >= 5
                    and read_angle(path, rays[0]["angle"])[1] <= 0.5
                    and _unit(face, [], path)
                ):
                    ticks = recover(gray, path)
                    if ticks and ticks["coverage"] > 0.82:
                        return _result(view, im.shape, rays[0], path, ticks, []), True
            for mode in modes:
                patch = (
                    unwrap(gray)
                    if mode == "arc"
                    else np.ascontiguousarray(np.rot90(gray, mode))
                )
                labels, units = observe(
                    patch, mode, self.scene.base.pointer.ocr, self.numeral
                )
                votes.append(units)
                fits.extend(scales(labels))
                if len(votes) >= 2 and any(
                    x["score"] >= 5 and len(x["values"]) >= 4 for x in fits
                ):
                    break
            for path in sorted(fits, key=lambda item: -item["score"])[:3]:
                if path["score"] < 2.45:
                    continue
                ray = rays[0]
                value, extra = read_angle(path, ray["angle"])
                if extra > 1.6:
                    continue
                ticks = recover(gray, path)
                if extra > 1 and (
                    not ticks or not ticks["limits"][0] <= value <= ticks["limits"][1]
                ):
                    continue
                merit = (
                    path["score"] + 0.6 * view["quality"] + ray["score"] - 1.15 * extra
                )
                if ticks:
                    merit += ticks["coverage"]
                strong = (
                    len(path["values"]) >= 4
                    and path["score"] >= 3.5
                    or len(path["values"]) >= 3
                    and ticks
                    and ticks["coverage"] >= 0.83
                    and ticks["subdivisions"] > 1
                )
                candidates.append((merit, bool(strong), view, ray, path, ticks, votes))
            if any(c[1] and c[0] > 6 for c in candidates):
                break
        if not candidates:
            return None, False
        _, strong, view, ray, path, ticks, votes = max(
            candidates, key=lambda x: (x[1], x[0])
        )
        return _result(view, im.shape, ray, path, ticks, votes), strong

    @torch.inference_mode()
    def read_frame(self, image):
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
            or min(image.shape[:2]) < 16
        ):
            raise ValueError("Expected a BGR photograph")
        candidate, strong = self._propose(image)
        if strong:
            return candidate
        prior = self.scene.read_frame(image)
        # A weak geometric proposal must never displace an actual reading.
        if (
            candidate is not None
            and prior.get("value") is None
            and not any(
                prior.get(key)
                for key in (
                    "channels",
                    "instruments",
                    "selected_instrument",
                    "alarm",
                    "acceptance_passed",
                )
            )
        ):
            candidate["scale_evidence"]["weak_support"] = True
            return candidate
        return prior

    def read(self, path):
        im = cv2.imdecode(
            np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR
        )
        if im is None:
            raise ValueError("Cannot decode input photo")
        return self.read_frame(im)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--gpu", action="store_true")
    opts = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = ArcReader(gpu=opts.gpu).read(opts.image)
    print(
        json.dumps(
            result, ensure_ascii=False, allow_nan=False, default=lambda a: a.tolist()
        )
    )


if __name__ == "__main__":
    main()
