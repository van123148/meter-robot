"""Short consistency checks shared by the camera preview only."""

from functools import lru_cache
import numpy as np
from .observation_deadline import remaining


def slack(seconds):
    left = remaining()
    return left is None or left > seconds


@lru_cache(1)
def markings(p):
    from .round_print import PrintedRoundScale

    return PrintedRoundScale(p)


@lru_cache(1)
def segmenter(folder, device):
    from .pointer_mask import NeedleMask

    return NeedleMask(device=device, model_dir=folder)


def round_face(reader, image):
    """Registered pressure scales need agreement of printed numbers, the unit,
    and the current physical ray. Prefer the observed ellipse when available.
    """
    from .sector_ray import sweep_round
    from .pointer_mask import dial_geometry, SIZE
    from .pointer_scale import geometry_points, scale_fit

    root = reader.root / "models"
    path = root / "round_print.npz"
    if not path.is_file() or not slack(0.24):
        return
    options = []
    for d in markings(path).calibrations(image):
        if not slack(0.15):
            return
        if d["support"] < 13 or d["numeral_correlation"] < 0.65 or d["unit_correlation"] < 0.45:
            continue
        s = sweep_round(image, d["anchors"], d["center"])
        if not s:
            continue
        vals = d["anchors"][:, 0]
        if np.ptp(vals) <= 0 or not np.all(np.diff(vals) > 0):
            continue
        options.append((d["quality"], d, s))
    if not options:
        return
    options.sort(key=lambda k: -k[0])
    strength, d, s = options[0]
    vals = d["anchors"][:, 0]
    span = float(np.ptp(vals))
    for q, a, b in options[1:]:
        if q < 0.63 * strength:
            break
        if (
            not np.array_equal(a["anchors"][:, 0], vals)
            or a["unit"] != d["unit"]
            or abs(s["value"] - b["value"]) > 0.023 * span
        ):
            return
    val = s["value"]
    center = d["center"]
    tip = s["tip"]
    geometry = None
    if (root / "pointer_mask_real.pt").is_file() and slack(0.104):
        mask = segmenter(root, reader.device)
        geometry = dial_geometry(*mask.probabilities(image))
    check = None
    if geometry is not None:
        hub, plane, pt, f = geometry
        if np.linalg.norm(hub / SIZE - center) > 0.09:
            return
        theta, rs = geometry_points(d["anchors"][:, 1:] * SIZE, hub, plane)
        matches = scale_fit(
            [(angle, v, 1.0) for angle, v, r in zip(theta, vals, rs) if 0.47 < r < 1.38], f
        )
        if matches:
            measure, used = matches
            if abs(measure - val) > 0.038 * span:
                return
            if len(used) >= len(vals) - 1:
                check = float(measure)
                val = check
                center = hub / SIZE
                tip = pt / SIZE
    if check is None and (
        d["numeral_correlation"] < 0.81 or d["unit_correlation"] < 0.63 or s["line_signal"] < 22
    ):
        return
    return dict(
        kind="pointer",
        status="candidate",
        unit=d["unit"],
        value=float(val),
        read_path="preview_round_scale",
        unit_evidence="current_print_and_unit_alignment",
        print_registration=True,
        print_matches=d["support"],
        unit_match=round(d["unit_correlation"], 5),
        numeral_agreement=round(d["numeral_correlation"], 5),
        anchor_values=vals.tolist(),
        observed_scale_interval=[float(np.min(vals)), float(np.max(vals))],
        projection_check=dict(
            ellipse_value=check, shaft_angle_value=s["value"], shaft_score=round(s["line_signal"], 3)
        ),
        pivot_xy_normalized=np.asarray(center).tolist(),
        tip_xy_normalized=np.asarray(tip).tolist(),
    )


def suspect_range(anchors, near):
    """A merged first label such as '0.2' followed by 10, 12, ... may be
    two adjacent labels. Do not invent a missing zero or divide by a prior."""
    if len(anchors) < 4 or len(near) != 2:
        return False
    vals = np.asarray(anchors, float)
    gaps = np.diff(vals)
    if not np.all(gaps > 0.0):
        return True
    typical = float(np.median(gaps))
    smallest = float(vals[0])
    if near[0] != smallest or gaps[0] < 1.91 * typical:
        return False
    return bool(
        smallest != 0.0
        and abs(smallest) < 0.46 * typical
        and all(abs(round(q) - q) < 1.0e-5 for q in vals[1:])
        and abs(round(smallest) - smallest) > 0.001
    )


def decimal_review(reader, image, p):
    from . import fractional_face as ff

    e = p.get("graduation_evidence") or {}
    if suspect_range(p.get("anchor_values") or [], e.get("near_values") or []):
        return
    if e.get("leading_point_votes") or e.get("mirrored_half") or e.get("endpoint_alignment"):
        return p
    marks = e.get("anchors") or []
    mixed = ff.paired_digits(marks)
    short = (
        3 <= len(marks) <= 9
        and marks[0].get("value") == 0
        and all(len(m.get("label", "")) == 1 and m["label"].isdigit() for m in marks)
    )
    if not (mixed or short):
        return p
    if not slack(0.21):
        return
    result = ff.review(reader, image, p)
    if result is p and mixed:
        return
    return result


def led_fits(p, layout):
    """A broad red housing around a small passive window is not a row."""
    from . import scene_route as sr

    b = p.get("bbox")
    if not b or sr.size(b) <= 0:
        return False
    d = b[2] - b[0]
    h = b[3] - b[1]
    for t, c, r in layout.get("panes", ()):
        if c < 0.59:
            continue
        area = sr.size(r)
        if area <= 0:
            continue
        if t == 1 and sr.inside(r, b) > 0.71 and (d > 2.6 * (r[2] - r[0]) or h > 3 * (r[3] - r[1])):
            return False
        if t == 0 and c >= 0.70 and area < 0.29 * sr.size(b) and sr.inside(r, b) > 0.66:
            return False
    return True
