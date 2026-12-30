"""Check printed numbers on a newly aligned face, using native grayscale strokes."""

import cv2
import numpy as np


def number_regions(img, nums):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = gray.astype("f")
    rows = []
    for x, y in nums[np.isfinite(nums[:, 0])] * 2:
        wi, hi = round(x), round(y)
        j = max(0, wi - 58)
        k = max(0, hi - 51)
        tile = g[k : hi + 52, j : wi + 59]
        binary = np.uint8(
            (tile < cv2.GaussianBlur(tile, (0, 0), 13) - 19) & (tile < np.percentile(tile, 83) - 30)
        )
        _, _, stats, _ = cv2.connectedComponentsWithStats(binary)
        cs = []
        for a, b, w, h, sz in stats[1:]:
            cx = j + a + w * 0.5
            cy = k + b + h * 0.5
            if sz < 23 or not 10 <= h <= 60 or w < 3 or not 0.095 < w / h < 1.18:
                continue
            if abs(cy - y) > 33 or abs(cx - x) > 58:
                continue
            cs.append((j + a, k + b, w, h, sz))
        boxes = []
        for cx, cy, u, v, n in cs:
            aligned = [
                (r, t, a, b)
                for r, t, a, b, s in cs
                if abs(cy + 0.5 * v - t - 0.5 * b) < 0.27 * v and 0.72 < b / v < 1.38
            ]
            l = min(r for r, t, a, b in aligned)
            r = max(r + a for r, t, a, b in aligned)
            t = min(t for r, t, a, b in aligned)
            b = max(t + b for r, t, a, b in aligned)
            if abs((l + r) / 2 - x) > 27 or abs((t + b) / 2 - y) > 32 or (l, t, r, b) in boxes:
                continue
            boxes.append((l, t, r, b))
        rows.append(boxes)
    return rows


def read_numbers(img, net, rows):
    from . import numeral_check as nc
    from collections import defaultdict

    chips = []
    index = []
    for j, boxes in enumerate(rows):
        for l, t, r, b in boxes:
            xy = np.array([(l + r) * 0.5, (t + b) * 0.5])
            axes = np.diag([r - l, b - t])
            for h, w in ((27.0, 74.0), (23.0, 66.0), (31.0, 84.0), (24.0, 78.0)):
                chip = nc.chip(img, xy, axes, h, w)
                if chip is not None:
                    chips.append(chip)
                    index.append(j)
    if not chips:
        return {}
    import torch

    with torch.inference_mode():
        scores, ids = net(torch.from_numpy(np.stack(chips))[:, None].float() / 255.0).softmax(2).max(2)
    groups = defaultdict(list)
    for j, ix, st in zip(index, ids.numpy(), scores.numpy()):
        text = "".join(nc.SYMS[c] for c in ix).rstrip("_")
        if nc.LAYOUT.fullmatch(text):
            groups[j].append((text, round(float(st.min()), 2)))
    return groups


def validated_values(folder, photo, atlas, i, limits):
    from . import dial_landmarks as dl
    from .registered_legends import verified_scale

    weight = folder / "number.torchscript"
    expected = atlas["values"][i]
    mask = np.isfinite(expected)
    expected = expected[mask]
    coords = atlas["numerals"][i][mask]
    if (
        not weight.is_file()
        or len(coords) < 3
        or not np.isfinite(coords).all()
        or not np.allclose(expected[[0, -1]], sorted(limits))
    ):
        return
    rows = number_regions(photo, coords)
    groups = read_numbers(photo, dl.load(weight, "cpu"), rows)
    located = []
    for j, options in groups.items():
        labels = [s for s, c in options if c >= 0.84]
        if len(set(labels)) > 1:
            return
        if len(labels) >= 3:
            located.append((float(expected[j]), float(labels[0])))
    fit = verified_scale(expected, located)
    if not fit or fit[0] != 1.0 or len(fit[1]) != len(located) or len(located) < 3:
        return
    values = sorted(b for a, b in located)
    if not np.allclose(values[:: len(values) - 1], sorted(limits)):
        return
    return values


def evidence(reader, image, p, atlas, agree):
    from . import registered_legends as rl

    m = agree[0][1]
    i = agree[0][0]["i"]
    levels = []
    values = []
    points = []
    for match, measured, v in sorted(agree, key=lambda q: -q[0]["quality"])[:3]:
        if reader._over_budget():
            return
        H = np.array(match["H"]) @ np.diag([0.5, 0.5, 1.0])
        crop = cv2.warpPerspective(image, H, (800, 800), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        if not rl.printed_crop(reader, crop, atlas["unit_box"][i], p["unit"]):
            continue
        confirmed = validated_values(reader.root / "models", crop, atlas, i, p["anchor_values"])
        if not confirmed:
            continue
        levels.append(set(confirmed))
        values.append(v)
        points.append(next(a["xy"] for a in measured["out"] if a["method"] == 0))
    if len(levels) < 2:
        return
    marks = sorted(set.intersection(*levels))
    if len(marks) < 3 or not marks[0] <= min(values) <= max(values) <= marks[-1]:
        return
    base, tip = np.median(np.array(points), axis=0).tolist()
    return dict(
        kind="pointer",
        status="candidate",
        read_path="registered_visible_numerals",
        value=float(np.median(values)),
        unit=m["unit"],
        anchor_values=marks,
        observed_scale_interval=[marks[0], marks[-1]],
        calibration_ratio=1.0,
        pivot_xy_normalized=base,
        tip_xy_normalized=tip,
        pivot_kind="visible_needle_base",
        exact_labels=len(marks),
        experimental=True,
        estimate_only=True,
        confidence=None,
        acceptance_passed=False,
        alarm=None,
        printed_label_views=len(levels),
    )
