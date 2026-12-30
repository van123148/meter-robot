"""Recognize an explicit multiplicative legend separately from the dial values.
Use the whole line classifier and re-read sign, factor and suffix independently."""

from pathlib import Path
import cv2, numpy as np
from . import dial_gap as rg
from . import dial_landmarks as dl, face_units as fu, inscriptions as ii
from . import measurement_units as mu
from . import dial_ends

WEIGHT = "scale_factor.torchscript"
NUMBERS = ["?", "1", "10", "100", "1000", "0.1", "0.01", "0.001"]
UNITS = "? Pa kPa MPa psi bar mbar A V mA mV µA µV kA kV Hz rpm W kW".split()


def letter_lines(mask):
    st = cv2.connectedComponentsWithStats(mask)[2][1:]
    glyphs = []
    for x, y, w, h, n in st:
        if not 11 <= h <= 66 or not 3 <= w <= 4.6 * h or n < 0.11 * w * h or n > 0.94 * w * h:
            continue
        if np.linalg.norm([x + 0.5 * w - 448, y + 0.5 * h - 448]) > 242:
            continue
        glyphs.append((int(x), int(y), int(x + w), int(y + h)))
    if len(glyphs) > 90:
        return
    lines = []
    for rect in sorted(glyphs):
        x, y, r, b = rect
        h = b - y
        for group in lines:
            l, t, u, v = group[-1]
            height = v - t
            if not -0.19 * height < x - u < 0.65 * height:
                continue
            if min(h, height) < 0.49 * max(h, height):
                continue
            if min(abs(v - b), abs(t + v - y - b) * 0.5) > 0.34 * max(h, height):
                continue
            group.append(rect)
            break
        else:
            lines.append([rect])
    for g in lines:
        if not 3 <= len(g) <= 14:
            continue
        l, t, _, _ = np.min(g, axis=0)
        _, _, x, y = np.max(g, axis=0)
        h = int(y - t)
        if not 2.1 < (x - l) / h < 9.9 or h < 13 or h > 68 or x - l > 368:
            continue
        if (
            abs((x + l) * 0.5 - 448) > 201
            or not 49 < np.linalg.norm([0.5 * (l + x) - 448, 0.5 * (t + y) - 448]) < 239
        ):
            continue
        if g[0][3] - g[0][1] < 0.39 * h or max(b - t for a, t, r, b in g) < 0.78 * h:
            continue
        yield np.int32([l, t, x, y]), g


def cross_score(ink):
    """Corners, centre crossing and the four open side gaps distinguish x from 卜, + or 0."""
    h, w = ink.shape
    if min(h, w) < 7 or not 0.48 < w / h < 1.63:
        return 0.0
    grid = cv2.resize(ink.astype("f"), (11, 11), interpolation=3)
    corners = [float(t[:3, :3].mean()) for t in (grid, grid[::-1, :], grid[:, ::-1], grid[::-1, ::-1])]
    mid = float(grid[4:7, 4:7].mean())
    side = [float(t[4:7, :2].mean()) for t in (grid, grid[:, ::-1], grid.T, grid.T[:, ::-1])]
    return min(mid, min(corners)) - 0.5 * (max(side) + np.mean(side))


def proposals(view, expired):
    out = []
    for i, m in enumerate(rg.make_masks(view)):
        if expired():
            return []
        for rect, parts in letter_lines(m):
            x, y, r, b = parts[0]
            score = cross_score(m[y:b, x:r])
            if score < 0.155:
                continue
            p = next((g for g in out if np.abs(g["box"] - rect).max() < 0.24 * (rect[3] - rect[1])), None)
            if p is None:
                p = dict(box=rect, options=[], best=0.0)
                out.append(p)
            if score > p["best"]:
                p.update(best=float(score), parts=parts, mask=i, box=rect)
            p["options"].append((i, score, parts, rect))
    return [q for q in out if len(q["options"]) >= 2 and q["best"] > 0.27]


def patches(view, q, mask):
    x, y, r, b = q["box"]
    h = b - y
    w = r - x
    for mw, mh in [(1.28, 1.64), (1.22, 1.48), (1.38, 1.73), (1.26, 1.54)]:
        dw = max(1, round(w * (mw - 1) * 0.5))
        dh = max(1, round(h * (mh - 1) * 0.5))
        crop = view[y - dh : b + dh, x - dw : r + dw]
        m = mask[y - dh : b + dh, x - dw : r + dw] * 255
        for a in (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), crop.max(2), m):
            yield cv2.resize(a, (112, 32), interpolation=3)


def inference(view, items, folder, expired):
    import torch

    model = dl.load(folder / WEIGHT, "cpu")
    masks = list(rg.make_masks(view))
    for q in items:
        if expired():
            return
        mask = masks[q["mask"]]
        tiles = list(patches(view, q, mask))
        data = torch.from_numpy(np.asarray(tiles))[:, None].float() / 255
        with torch.inference_mode():
            a, b = model(data)
            p = a.softmax(-1).numpy()
            u = b.softmax(-1).numpy()

        def best(s, tok):
            w = s.mean(0)
            k = np.argmax(w)
            return tok[k], float(w[k]), int(np.sum(s.argmax(1) == k)), float(np.max(s[:, k]))

        q.update(factor=best(p, NUMBERS), unit=best(u, UNITS))


def confirm(view, q, folder, expired, net):
    """Rebuild the three parts independently. No multiplication solely from a value-unit pair."""
    code, score, hit, peak = q["factor"]
    unit, us, uh, up = q["unit"]
    if (
        unit == "?"
        or code in ("?", "1")
        or mu.UNIT_QUANTITY.get(unit) not in ("current", "voltage", "pressure")
    ):
        return
    if min(score, us) < 0.90 or min(hit, uh) < 11 or min(peak, up) < 0.98:
        return
    votes = []
    keys = []
    masks = list(rg.make_masks(view))
    for i, level, parts, box in q["options"]:
        if expired():
            return
        # A connected block of letters may be split in different ways by the threshold.
        if level < 0.25 or len(parts) < 3:
            continue
        left, top, right, bottom = box
        h = bottom - top
        m = masks[i]
        variants = []
        for j in range(max(2, len(parts) - len(unit) - 1), len(parts)):
            prior = parts[j - 1]
            after = parts[j]
            if after[0] < prior[2]:
                continue
            l = parts[1][0]
            r = prior[2]
            t = min(w[1] for w in parts[1:j])
            b = max(w[3] for w in parts[1:j])
            if not 0.25 * len(code) < (r - l) / h < 1.17 * len(code) or b - t < h * 0.73:
                continue
            if not 0.29 * len(unit) < (right - after[0]) / h < 1.28 * len(unit):
                continue
            width = right - after[0]
            tags = dict(
                xy=np.array([after[0] + width * 0.5, top + h * 0.5]),
                axes=np.diag([float(width), float(h)]),
            )
            crops = []
            for margin in (0.04, 0.087, 0.13):
                dx = max(1, int(round(h * margin)))
                dy = max(1, int(round(h * margin * 1.42)))
                z = view[t - dy : b + dy, l - dx : r + dx]
                crops.extend(
                    [
                        255 - cv2.cvtColor(z, cv2.COLOR_BGR2GRAY),
                        255 - 255 * m[t - dy : b + dy, l - dx : r + dx],
                    ]
                )
            variants.append((tags, crops, [int(l), int(t), int(r), int(b)]))
        for tag, tiles, num_box in variants:
            if expired():
                return
            evidence = net.read(tiles)
            n = sum(bool(v and v[0] == code and v[1] > 0.88) for v in evidence)
            if n < 4 or any(v and v[0] != code and v[1] > 0.96 for v in evidence):
                continue
            tags = [tag]
            known = ii.read(view, tags, folder, expired)
            if not known or not known[0]:
                continue
            lab = known[0]
            if lab.get("unit") != unit or lab["score"] < 0.94 or lab["hits"] < 7:
                continue
            keys.append(i)
            votes.append(
                dict(
                    cross=round(float(level), 4),
                    numeric_hits=n,
                    numeric_box=num_box,
                    sign_box=list(parts[0]),
                    suffix=lab,
                    unit_box=fu.bbox([896, 896], tag),
                )
            )
            break
        if len(set(keys)) >= 2:
            break
    if len(set(keys)) < 2:
        return
    return dict(
        factor=float(code),
        unit=unit,
        views=12,
        mean_score=round(score, 5),
        factor_hits=hit,
        suffix_score=round(us, 5),
        unit_hits=uh,
        verified_masks=len(keys),
        box=q["box"].tolist(),
        detail=votes[0],
    )


def verified_print(v, inv, weights, folder, expired, numeral):
    solutions = []
    for angle in (0.0, -7.0, 7.0):
        if expired():
            return
        plane, local = rg.deskewed(v, inv, angle)
        props = proposals(plane, expired)
        if len(props) > 4 or expired():
            return
        if not props:
            continue
        inference(plane, props, weights, expired)
        if expired():
            return
        candidates = []
        for q in props:
            if expired():
                return
            result = confirm(plane, q, folder, expired, numeral)
            if result:
                result["deskew_degrees"] = angle
                candidates.append((result, local))
        if len(candidates) > 1:
            return
        if candidates:
            solutions.extend(candidates)
            if not angle:
                break
    if not solutions or expired():
        return
    if len(solutions) > 1:
        ref, ax = solutions[0]
        for item, bx in solutions[1:]:
            if item["factor"] != ref["factor"] or item["unit"] != ref["unit"]:
                return
            a = np.asarray(dial_ends.normalized_box(ax, ref["box"], (896, 896)))
            b = np.asarray(dial_ends.normalized_box(bx, item["box"], (896, 896)))
            if np.max(abs(a - b)) > 0.071:
                return
    return max(solutions, key=lambda x: x[0]["mean_score"] + x[0]["suffix_score"])


def review(image, p, folder, expired, numeral, model_folder=None):
    if not dial_ends.eligible(p) or expired() or numeral is None:
        return p
    if p.get("unit") or p.get("observed_unit") or p.get("station_id") or p.get("target_face"):
        return p
    if (
        p.get("reason") == "multiple_dials"
        or p.get("confidence_calibrated")
        or min(image.shape[:2]) < 140
    ):
        return p
    if len((p.get("localization") or {}).get("face_boxes") or []) > 1:
        return p
    anchors = p.get("anchor_values") or []
    if len(anchors) < 2 or not all(np.isfinite(anchors)) or np.ptp(anchors) <= 0:
        return p
    if p.get("read_path") not in (
        "optical_dial_review",
        "joint_shaft_scale",
        "measured_minor_graduations",
        "local_angular_bracket",
        "observed_scale_stop",
        "offset_end_captions",
    ):
        return p
    if not min(anchors) - np.ptp(anchors) * 0.02 <= p["value"] <= max(anchors) + np.ptp(anchors) * 0.02:
        return p
    if p.get("printed_value") is not None and not np.isclose(p["value"], p["printed_value"]):
        return p
    return _apply_print(image, p, folder, expired, numeral, model_folder)


def review_arc(reader, image, p, folder, expired):
    """An arc discovered after the first multiplier pass may have a legend of its own.

    This path only refines a provisional, unitless interpolation. Keep its review
    flags throughout and never use a neighbouring dial's multiplication line.
    """
    arc = p.get("arc_evidence") or {}
    if (
        p.get("read_path") != "shaft_and_numbered_ticks"
        or p.get("kind") != "pointer"
        or not p.get("optical_only")
        or not p.get("review_required")
        or not p.get("estimate_only")
        or not mu.live_reading(p)
        or p.get("multiplier") != 1
        or p.get("printed_value") != p["value"]
        or p.get("alarm") is not None
        or any(p.get(k) for k in (
            "unit", "quantity", "unit_checks", "observed_unit", "unit_conflict", "wiring_conflict",
            "instruments", "channels", "configured_range", "active_range", "terminal_range",
            "input_ports", "station_id", "target_face", "scale_selection_uncertain", "lead_evidence",
            "scene_incomplete", "ambiguous_target", "acceptance_passed",
        ))
        or not arc.get("verified")
        or not arc.get("two_heads")
        or arc.get("previous_unit")
        or arc.get("hidden_endpoint")
        or arc.get("label")
        or len(arc.get("local_values") or []) != 2
        or len(p.get("anchor_values") or []) < 3
        or min(image.shape[:2]) < 140
        or expired()
    ):
        return p
    from .instrument_scene import valid_box

    box = p.get("bbox")
    pair = arc["local_values"]
    if not valid_box(box) or not min(pair) <= p["value"] <= max(pair):
        return p
    numeral = getattr(getattr(reader, "optical_dial", None), "numeral", None)
    if numeral is None:
        return p
    out = _apply_print(image, p, folder, expired, numeral)
    if out is p or expired():
        return p
    legend = (out.get("unit_checks") or {}).get("box")
    if not valid_box(legend) or not (
        box[0] <= legend[0] and box[1] <= legend[1] and legend[2] <= box[2] and legend[3] <= box[3]
    ):
        return p
    return out


def _apply_print(image, p, folder, expired, numeral, model_folder=None):
    weights = Path(model_folder or folder)
    if not (weights / WEIGHT).is_file():
        return p
    aligned = rg.aligned(image, p)
    if aligned is None or not rg.dark(aligned[0]):
        return p
    v, inv, _ = aligned
    if expired():
        return p
    answer = verified_print(v, inv, weights, folder, expired, numeral)
    if not answer or expired():
        return p
    found, inv = answer
    unit = found["unit"]
    factor = found["factor"]
    if p.get("quantity") not in (None, mu.UNIT_QUANTITY.get(unit)):
        return p
    if p.get("scale_selection_uncertain") or p.get("unit_checks"):
        return p
    box = dial_ends.normalized_box(inv, found["box"], image.shape)
    found["box"] = box
    d = found["detail"]
    for key in ("numeric_box", "sign_box"):
        d[key] = dial_ends.normalized_box(inv, d[key], image.shape)
    d["unit_box"] = dial_ends.normalized_box(inv, np.asarray(d["unit_box"]) * 896, image.shape)
    val = float(p["value"] * factor)
    if not np.isfinite(val):
        return p
    prior = dict(
        p,
        printed_value=p["value"],
        value=val,
        multiplier=factor,
        prior_read_path=p["read_path"],
        read_path="verified_scale_factor",
        alarm=None,
        measurements=[],
    )
    return dial_ends.fr.publish_unit(
        prior, unit, "verified_multiplication_sign_factor_and_unit", d["unit_box"], found
    )
