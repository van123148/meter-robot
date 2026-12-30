"""Check the narrow vertical digit immediately outside a numeric LCD crop."""

import re
import cv2
import numpy as np
from . import paired_screen as line, panel_roles, field_rows as fr
from .instrument_scene import valid_box, same
from .measurement_units import inspection_result, UNIT_QUANTITY


def left_rail(gray, roi, window):
    x, y, r, b = roi
    w, t, right, end = window
    h = b - y
    if (
        not 12 <= h <= 166
        or not 1.24 * h <= r - x <= 5.35 * h
        or min(x - w, right - r) < 0.25 * h
        or min(y - t, end - b) < 0.07 * h
        or w < 0
        or t < 0
        or right > gray.shape[1]
        or end > gray.shape[0]
    ):
        return
    # Estimate visible pigment and background on the recognized digits.
    lo, hi = np.percentile(gray[y:b, x:r], [11, 72])
    if hi - lo < 39:
        return
    cut = hi - (hi - lo) * 0.53
    margin = min(x - w - 1, round(0.85 * h))
    if margin < 4:
        return
    start = x - margin
    mask = gray[y:b, start:x] < cut
    vertical = mask.mean(0)
    # The first "1" may comprise two disconnected oblique vertical bars.
    sig = vertical > 0.137
    bands = [(a, l) for a, l in line.runs(sig) if np.max(vertical[a:l]) > 0.36]
    if len(bands) != 1:
        return
    a, l = bands[0]
    if not 0.051 * h <= l - a <= 0.29 * h or not 0.045 * h <= margin - l <= 0.51 * h:
        return
    first = start + a
    if first - w < 0.102 * h:
        return
    ys, cols = np.where(mask[:, a:l])
    if len(ys) < 0.035 * h * h or np.ptp(ys) < 0.59 * h or np.ptp(ys) > 0.984 * h:
        return
    vis = mask[:, a:l].any(1)
    if min(vis[: h // 2].mean(), vis[h // 2 :].mean()) < 0.53:
        return
    if abs(np.median(cols[ys < h * 0.5]) - np.median(cols[ys >= h * 0.5])) > 0.175 * h:
        return
    top = gray[max(t, y - round(0.27 * h)) : y, first : start + l]
    tail = gray[b : min(end, b + round(0.27 * h)), first : start + l]
    if min(len(top), len(tail)) < 1 or max((top < cut).mean(), (tail < cut).mean()) > 0.39:
        return
    return first, int(start + l), float(lo), float(hi)


def strong_views(text, readings):
    raw = [q for row in readings for q in row if q[2] == "raw" and q[1] > 0.94]
    return (
        sum(q[0] == text for q in raw) >= 3
        and sum(any(q[0] == text and q[1] > 0.94 and q[2] == "raw" for q in row) for row in readings) >= 2
    )


def confirm(reader, image, roi, box, rail, p, expired):
    from . import miniature_rows as mi, lcd_topology as lt

    target = "1" + p["text"]
    folder = reader.root / "models"
    seen = []
    field = reader.control_screen
    if not field or expired():
        return
    raw = reader.pixel_screen
    if not raw or expired():
        return
    detector, field, pin, device = field
    native = list(fr.keypoints(detector, image, device, expired))
    if expired():
        return
    probes = list(mi.proposals(raw[0], image, device, expired, native))
    if expired():
        return
    probes += list(mi.focused(image, (detector, raw[0]), device, expired, native + probes))
    h, w = image.shape[:2]
    l, t, r, b = roi
    for group in fr.er.clusters(native + probes)[:16]:
        if expired():
            return
        if len(group) < 2 or group[0]["conf"] < 0.55:
            continue
        br = fr.er.bounds(group[0]["poly"], (w, h))
        if not same(br, p["bbox"]):
            continue
        if max(abs(np.array(br) * [w, h, w, h] - roi)) > 0.44 * (b - t):
            continue
        old = fr.read_votes(image, group, (field, pin, device), expired)
        extra = mi.read_again(raw[1], device, image, group[: len(old)], expired)
        if not extra or len(extra) != len(old) or expired():
            continue
        if not (strong_views(target, old) and strong_views(target, extra)):
            continue
        if any(
            q[0] not in (target, p["text"]) and q[1] > 0.93 and q[2] == "raw"
            for row in old + extra
            for q in row
        ):
            continue
        supports = {
            method: sum(q[2] == method and q[0] == target and q[1] > 0.94 for row in old for q in row)
            for method in ("ink", "segments")
        }
        if min(supports.values()) < 4:
            continue
        info, _ = lt.control_letter(image, group[: len(old)], folder, expired)
        if not info or not valid_box(info.get("unit_bbox")) or info.get("unit") not in UNIT_QUANTITY:
            continue
        if p.get("unit") not in (None, info["unit"]):
            continue
        checks = info.get("unit_checks") or {}
        if checks.get("models", 0) < 2 or checks.get("views", 0) < 2 or checks.get("position") != "right":
            continue
        x, y, x1, y1 = np.array(info["unit_bbox"]) * [w, h, w, h]
        if not -0.07 * (b - t) < x - r < 0.56 * (b - t) or x1 > box[2] or not t <= 0.5 * (y + y1) <= b:
            continue
        # Include the unit in a new read from the original pixels.
        first, end, lo, hi = rail
        seq = image[t:b, first - 1 : round(x1) + 2]
        gray = cv2.cvtColor(seq, cv2.COLOR_BGR2GRAY)
        ink = np.uint8(np.clip(234.0 * (hi - gray.astype("f")) / (hi - lo), 0, 255))
        if expired():
            return
        votes = line.scan(
            line.model(folder / line.WEIGHT), list(line.crops(ink, (0, 0, ink.shape[1], ink.shape[0])))
        )
        hyp = (target, info["unit"])
        if any(z and z[:2] != hyp and z[2] > 0.87 and z[3] > 0.95 for z in votes):
            continue
        ok = [z for z in votes if z and z[:2] == hyp and z[2] > 0.67 and z[3] > 0.97]
        if len(ok) < 4 or max(q[2] for q in ok) < 0.92:
            continue
        seen.append(
            (info, dict(supports, whole_row=len(ok), left_rail=[first / w, t / h, end / w, b / h]))
        )
    if len(seen) == 1:
        return seen[0]


def review(reader, image, p):
    if (
        p.get("kind") != "digital"
        or p.get("status") != "candidate"
        or p.get("read_path") != "lcd_electrode_register"
        or p.get("decimal_method") != "visible_baseline_contact"
        or not valid_box(p.get("screen_bbox"))
        or not valid_box(p.get("bbox"))
        or not panel_roles.valid_input(p)
        or not re.fullmatch(r"\d{1,4}\.\d{1,4}", p.get("text") or "")
        or p.get("instruments")
        or p.get("station_id")
        or p.get("selected_channel") is not None
        or p.get("selected_instrument") is not None
        or p.get("alarm") is not None
        or p.get("frozen_value")
        or p.get("alternate_text")
        or p.get("value") != float(p["text"])
        or reader._over_budget()
    ):
        return p
    h, w = image.shape[:2]
    box = np.rint(np.array(p["screen_bbox"]) * [w, h, w, h]).astype(int)
    roi = np.rint(np.array(p["bbox"]) * [w, h, w, h]).astype(int)
    rail = left_rail(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), roi, box)
    if not rail or rail[0] < 1 or not (reader.root / "models" / line.WEIGHT).is_file():
        return p
    found = confirm(reader, image, roi, box, rail, p, reader._over_budget)
    if not found or reader._over_budget():
        return p
    unit, proof = found
    s = "1" + p["text"]
    q = dict(p, **unit)
    q.update(
        text=s,
        normalized_text=s,
        digit_string=s.replace(".", ""),
        value=float(s),
        quantity=UNIT_QUANTITY[unit["unit"]],
        read_path="lcd_edge_and_complete_row",
        reading_basis="with_unit",
        bbox=[rail[0] / w, *p["bbox"][1:]],
        edge_checks=proof,
        prior_numeric_box=p["bbox"],
        previous_text=p["text"],
        estimate_only=True,
        review_required=True,
        optical_only=True,
        measurements=[],
        alarm=None,
        confidence=None,
        experimental=True,
        confidence_calibrated=False,
        acceptance_passed=False,
    )
    if valid_box(p.get("primary_row_bbox")):
        q["primary_row_bbox"] = [rail[0] / w, *p["primary_row_bbox"][1:]]
    return inspection_result(q)
