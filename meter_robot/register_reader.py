"""Mechanical counter with full-row matching. Only one locator and one classifier are loaded."""

from pathlib import Path

import cv2
import numpy as np

from . import register_grid as pitch
from .register_grid import views
from .register_layout import recover_layout
from .register_phase import adjacent_digit, gap_side, preserve_integer, stationary_digit
from .rolling_counter import (
    RollingCounterReader,
    _separate_dials,
    _slot_redness,
    _slot_to_drum_patch,
    _split_ink,
    _uniform_ink,
)


def two_fragments(tile):
    """Verify two substantial pieces above and below an empty centre.
    The foreground may be either white on a dark drum or ink on paper."""
    inner = tile[2:-2, 6:-6].astype("f")
    green = inner[:, :, 1]
    low, high = np.percentile(green, [12, 90])
    if high - low < 28:
        return False
    bg = float(np.median(np.hstack([green[:, :3], green[:, -3:]])))
    mask = (
        green > (0.45 * low + 0.55 * high)
        if bg < (high + low) / 2
        else green < (0.55 * low + 0.45 * high)
    )
    mask = cv2.morphologyEx(
        mask.astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 2), np.uint8)
    )
    p = mask.mean(1)
    # Require diameter and lateral alignment, not just a pair of horizontal rails.
    for mid in range(15, 30):
        if np.max(p[mid - 2 : mid + 2]) > 0.06:
            continue
        a, b = mask[:mid], mask[mid:]
        if min(a.sum(), b.sum()) < 0.063 * mask.size:
            continue
        if (
            np.count_nonzero(a.mean(1) > 0.15) < 6
            or np.count_nonzero(b.mean(1) > 0.15) < 6
        ):
            continue
        if min(a.sum(), b.sum()) < 0.43 * max(a.sum(), b.sum()):
            continue
        if max(a.mean(), b.mean()) > 0.64:
            continue
        if abs(np.where(a)[1].mean() - np.where(b)[1].mean()) < 4:
            return True
    return False


class RegisterReader(RollingCounterReader):
    """Whole counter reader. Both files are required, with no silent weight fallback."""

    def __init__(self, *, weights=None, root=None, **kwargs):
        root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
        folder = Path(weights) if weights is not None else root / "models" / "register"
        drum = folder / "rolling_digit_drum.torchscript"
        locator = folder / "rolling_strip_locator.pt"
        if not (drum.is_file() and locator.is_file()):
            raise FileNotFoundError(f"Missing register weights in {folder}")
        super().__init__(model_path=drum, locator_path=locator, root=root, **kwargs)

    def _load_locator(self):
        model = super()._load_locator()
        if not self._joint_locator:
            raise ValueError("RegisterReader needs the joint strip and digit locator")
        return model

    def read_frame(self, image, kind="rolling_digits", **kwargs):
        prediction = super().read_frame(image, kind, **kwargs)
        # A supplied region or wheel count is part of the caller's contract.
        # Only a fully automatic, whole-frame reading can reconsider its layout.
        if (
            self.default_num_wheels is None
            and self.default_frac_wheels is None
            and all(
                kwargs.get(k) is None for k in ("roi_bbox", "num_wheels", "frac_wheels")
            )
        ):
            prediction = recover_layout(image, prediction)
        # This specialised single-frame reader returns candidates for review.
        # No claim of physical stability can be made from a still photograph.
        if prediction.get("status") == "candidate":
            prediction.update(review_required=True, alarm=None, acceptance_passed=False)
        return preserve_integer(prediction)

    def _last_pair(self, tiles, detector):
        sides = [gap_side(tile) for tile in tiles]
        if sides[0] is None or sides[0] != sides[1]:
            return None
        patches = []
        for direction in (-1, 1):
            for offset in (6, 10, 14):
                delta = direction * offset
                for tile in tiles:
                    visible = tile[: 48 + delta] if delta < 0 else tile[delta:]
                    part = cv2.copyMakeBorder(
                        visible,
                        max(0, -delta),
                        max(0, delta),
                        0,
                        0,
                        cv2.BORDER_REPLICATE,
                    )
                    patches.append(_slot_to_drum_patch(part))
        pair = adjacent_digit(self._infer_patches(patches).reshape(2, 3, 2, 11))
        if pair is None:
            return None
        digit, _, info = pair
        if digit != info[("upper", "lower")[sides[0]]]:
            return None
        if detector.max() >= 0.30 and detector.argmax() != digit:
            return None
        return pair

    def choose(self, image, rows):
        # One classifier pass handles competing pitches. A well supported transition
        # counts as visual evidence for a wheel even though its value cannot be asserted.
        pool = []
        patches = []
        for b, s, m in rows[:3]:
            if m["fit"] < rows[0][2]["fit"] - 1.10:
                continue
            tiles = views(image, b)
            pool.append((b, s, m, tiles, len(patches)))
            patches.extend(_slot_to_drum_patch(t) for t in tiles)
        post = self._infer_patches(patches)
        ranked = []
        for b, s, m, tiles, start in pool:
            a = post[start : start + len(tiles)].reshape(len(b), 2, 11)
            p = a.mean(1)
            support = np.log(np.maximum(0.08, p.max(1))).mean()
            coherent = np.mean(np.abs(a[:, 0] - a[:, 1]).sum(1))
            # At an aperture boundary an extrapolated slot can simply be a
            # reflection in the bezel. Interior holes have two neighbours;
            # edge slots need either optical detail or direct detector support.
            edge_cost = 0.0
            if m["inferred_centers"]:
                detail = []
                for im in tiles[::2]:
                    dy = np.abs(cv2.Sobel(im[3:-3, 5:-5], cv2.CV_32F, 0, 1)).max(2)
                    detail.append(float(np.mean(np.minimum(dy, 180))))
                body = np.median(detail) + 1e-6
                for j in (0, len(b) - 1):
                    if j in m["inferred_centers"]:
                        edge_cost += 0.16 + 0.26 * max(0.0, 1.0 - detail[j] / body)
                if {0, len(b) - 1}.issubset(m["inferred_centers"]):
                    edge_cost += 0.15
            score = m["fit"] + 0.52 * support - 0.12 * coherent - edge_cost
            ranked.append((float(score), b, s, m, tiles, a))
        ranked.sort(key=lambda x: -x[0])
        _, b, s, m, tiles, a = ranked[0]
        m["candidates"] = [[len(q[1]), round(q[0], 3)] for q in ranked]
        return b, s, m, tiles, a

    def _read_strip(
        self, strip, rx1, ry1, img_w, img_h, num_wheels, frac_wheels, strict
    ):
        z = super()._read_strip(
            strip, rx1, ry1, img_w, img_h, num_wheels, frac_wheels, strict
        )
        if z.get("status") != "candidate" or not strict or not z.get("digit_boxes"):
            return z
        l, t, r, b = z["digit_boxes"][-1]
        l, r = round(l * img_w) - rx1, round(r * img_w) - rx1
        t, b = round(t * img_h) - ry1, round(b * img_h) - ry1
        pad = round((b - t) * 0.19)
        tile = strip[max(t - pad, 0) : b + pad, max(0, l) : r]
        if min(tile.shape[:2]) < 6:
            return z
        tile = cv2.resize(tile, (32, 48))
        # Check the same physical aperture before a local shift can hide a carry.
        if two_fragments(tile):
            prob = self._infer_patches([_slot_to_drum_patch(tile)])[0]
            if prob[10] >= self.transition_prob:
                index = z["num_wheels"] - 1
                z["digits"][index] = "?"
                z["slot_confidences"][index] = round(float(prob[10]), 3)
                z["layout_evidence"]["split_ink_slot"] = index
                z.update(
                    status="unreadable",
                    value=None,
                    display_state="rolling_transition",
                    reason="rolling_digit_in_transition",
                    transition_indices=[index],
                    text=z["text"][:-1] + "?",
                    integer_text=z.get("integer_text") if z["frac_wheels"] else None,
                )
        return z

    def _read_detected_row(self, image, window, wheels, fraction, strict):
        row = self._grid_row(image, window, wheels, fraction, strict)
        if (
            not row
            or row.get("status") == "candidate"
            or not strict
            or wheels is not None
            or fraction is not None
            or self._locator is None
            or not row.get("digits")
        ):
            return row
        # The unrectified measured centres are independent of the pitch fit.
        # They also follow variable spacing near the end of a perspective row.
        # Only use them if two views agree, including the decimal point.
        original = super()._read_detected_row(image, window, None, None, True)
        if not self._compatible(row, original):
            return row
        # Local luminance equalization retains red ink, the scale and positions.
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
            lab[:, :, 0]
        )
        adjusted = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        alternate = super()._read_detected_row(adjusted, window, None, None, True)
        if (
            not self._compatible(row, alternate)
            or original["text"] != alternate["text"]
        ):
            return row
        original["read_path"] = "measured_centres"
        original["layout_evidence"]["verified_contrast"] = True
        original.update(
            estimate_only=True,
            review_required=True,
            acceptance_passed=False,
            alarm=None,
        )
        return original

    @staticmethod
    def _compatible(row, candidate):
        if (
            not candidate
            or candidate.get("status") != "candidate"
            or candidate.get("transition_indices")
            or not candidate.get("digit_boxes")
            or row.get("integer_text")
            and candidate.get("integer_text") != row["integer_text"]
        ):
            return False
        if len(row["digits"]) != len(candidate["digits"]):
            return False
        # Every assertable character must retain its original location and value.
        for a, b, box, other in zip(
            row["digits"],
            candidate["digits"],
            row["digit_boxes"],
            candidate["digit_boxes"],
            strict=True,
        ):
            if a != "?" and a != b:
                return False
            x1, y1, x2, y2 = box
            u, v, r, t = other
            if not x1 < (u + r) / 2 < x2 or not y1 < (v + t) / 2 < y2:
                return False
        return True

    def _grid_row(self, image, window, wheels, fraction, strict):
        rows = pitch.detect(self._locator, image, window, 0 if self.gpu else "cpu")
        if wheels is not None:
            rows = [z for z in rows if len(z[0]) == int(wheels)]
        if not rows:
            return None
        boxes, scores, meta, tiles, votes = self.choose(image, rows)
        n = len(boxes)
        probs = votes.mean(1)
        merged = (probs[:, :10] + scores) / (1 + scores.sum(1, keepdims=True))
        # When the measured centre lies on a rib, move within this slot
        # only. Fuse the alternative crop if both heights agree. The phase
        # channel remains tied to the measured centre.
        retry = np.flatnonzero(
            (merged.max(1) < 0.70) & (probs[:, 10] < self.transition_prob)
        )
        if len(retry):
            step = (boxes[-1, :2] - boxes[0, :2]) / (n - 1)
            extra = []
            for shift in (-0.105, 0.105):
                displaced = boxes + shift * np.tile(step, 2)
                crops = views(image, displaced)
                extra.extend(
                    _slot_to_drum_patch(crops[2 * j + v]) for j in retry for v in (0, 1)
                )
            post = self._infer_patches(extra).reshape(2, len(retry), 2, 11)
            for index, k in enumerate(retry):
                v = post[:, index]
                support = v.mean(1)
                j = support[:, :10].max(1).argmax()
                if (
                    np.argmax(v[j, 0]) == np.argmax(v[j, 1]) < 10
                    and support[j].max() > probs[k].max()
                ):
                    merged[k] = (
                        0.35 * probs[k, :10] + 0.65 * support[j, :10] + scores[k]
                    ) / (1 + scores[k].sum())
        cls = merged.argmax(1)
        phase = probs[:, 10]
        # A frame or a separator can also split foreground into two lobes.
        # Re-read only the disputed cells, with the same weights.
        split = _split_ink(tiles[-1]) or two_fragments(tiles[-1])
        moving = phase >= self.transition_prob
        moving[-1] |= split
        verified = []
        check = np.flatnonzero(moving & (votes.argmax(2) == cls[:, None]).all(1))
        if strict and len(check):
            patches = []
            for j in check:
                for shift in (-2, 0, 2):
                    core = tiles[2 * j][4 + shift : 44 + shift, 2:-2]
                    patches.append(_slot_to_drum_patch(cv2.resize(core, (32, 48))))
            alternate = self._infer_patches(patches).reshape(len(check), 3, 11)
            for j, extra in zip(check, alternate):
                if stationary_digit(votes[j], extra, scores[j], cls[j]):
                    moving[j] = False
                    verified.append(int(j))
        ids = np.flatnonzero(moving).tolist()
        chars = ["?" if m else str(k) for m, k in zip(moving, cls)]
        conf = np.where(moving, phase, merged.max(1)).tolist()
        band = np.hstack(tiles[::2])
        spans = [(32 * i, 0, 32 * i + 32, 48) for i in range(n)]
        reds = [_slot_redness(t) for t in tiles[::2]] if fraction is None else []
        h, w = image.shape[:2]
        scale = np.array([w, h, w, h])
        rect = np.r_[boxes[:, :2].min(0), boxes[:, 2:].max(0)]
        z = self._format_row(
            chars,
            conf,
            ids,
            [],
            split,
            band,
            spans,
            reds,
            {},
            n,
            fraction,
            strict,
            (rect / scale).clip(0, 1).round(5).tolist(),
            (boxes / scale).clip(0, 1).round(5).tolist(),
        )
        # A single disputed fractional drum can give a nearest-digit estimate.
        # Keep the observed motion in metadata. The integer-only fallback is
        # unchanged on a tie, an unknown boundary or an extrapolated aperture.
        if (
            strict
            and ids == [n - 1]
            and phase[-1] >= 0.5
            and z.get("integer_text")
            and z["frac_wheels"]
            and n - 1 not in meta.get("inferred_centers", [])
            and min(conf[:-1]) >= self.min_slot_conf
        ):
            pair = self._last_pair(tiles[-2:], scores[-1])
            if pair is not None:
                # Nearest is not necessarily the correct mechanical phase.
                # Expose this as diagnostic evidence only.
                digit, _, info = pair
                z["layout_evidence"]["last_pair"] = {**info, "nearest": digit}
                z["review_required"] = True
        e = z["layout_evidence"]
        e.update(
            **meta,
            count_source="full_row" if wheels is None else "configured",
            phase_views=votes[:, :, 10].round(3).tolist(),
        )
        z["read_path"] = "full_row"
        if (
            z.get("reason") == "decimal_position_ambiguous"
            and fraction is None
            and not z["frac_wheels"]
            and _uniform_ink(band, n)
        ):
            dials = _separate_dials(image, window)
            if dials >= 3:
                e.update(fraction_source="separate_subdials", subdial_count=dials)
                z.update(
                    status="candidate",
                    value=float(z["text"]),
                    integer_text=z["text"],
                    display_state="ok",
                    reason=None,
                    reading_scope="integer_register",
                )
                z.pop("review_required", None)
        if verified:
            e["verified_stationary_slots"] = verified
            z.update(
                review_required=True,
                estimate_only=True,
                alarm=None,
                acceptance_passed=False,
            )
        if z["status"] == "candidate":
            z["confidence"] = min(z["slot_confidences"])
        return z


def main():
    import argparse
    import json

    import torch

    parser = argparse.ArgumentParser(
        description="Read one mechanical meter from its full photograph."
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--weights", type=Path, help="Directory with the paired strip and drum weights"
    )
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        event = RegisterReader(weights=args.weights, gpu=args.gpu).read(args.image)
    print(
        json.dumps(
            event, ensure_ascii=False, allow_nan=False, default=lambda a: a.tolist()
        )
    )


if __name__ == "__main__":
    main()
