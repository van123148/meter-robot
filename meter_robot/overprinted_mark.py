"""Check the numeral physically crossed by a pointer, using the rest of the arc."""

import numpy as np
from .dial_landmarks import transform


def _fit(pts, hub, tip):
    """A projected circle has an elliptical sequence of equal phase steps.
    Estimate pitch using all tick locations, independent of their OCR values.
    """
    n = len(pts)
    if not 5 <= n <= 16:
        return
    step = np.linspace(np.deg2rad(124), np.deg2rad(326), 308) / (n - 1)
    phase = step[:, None] * np.arange(n)
    design = np.stack((np.cos(phase), np.sin(phase), np.ones_like(phase)), axis=2)
    coefs = np.linalg.pinv(design) @ pts
    error = np.linalg.norm(design @ coefs - pts, axis=2)
    idx = int(np.argmin(np.mean(error, axis=1)))
    geom = coefs[idx]
    axes = np.linalg.svd(geom[:2], compute_uv=False)
    if axes.min() < 23 or axes.min() / axes.max() < 0.4:
        return
    expected = geom[2]
    if (
        np.mean(error[idx]) > 0.032 * axes.mean()
        or error[idx].max() > 0.055 * axes.mean()
        or np.linalg.norm(hub - expected) > 0.36 * axes.min()
    ):
        return
    unit = np.linalg.solve(geom[:2].T, (pts - expected).T).T
    angles = np.unwrap(np.arctan2(unit[:, 1], unit[:, 0]))
    increments = np.diff(angles)
    if np.max(abs(increments / step[idx] - 1)) > 0.15:
        return
    # Unlike the hub, the intersection lies in the plane of the ticks.
    contact = np.linalg.solve(geom[:2].T, tip - expected)
    displacement = np.arctan2(contact[1], contact[0]) - angles[0]
    if not 0.89 < np.linalg.norm(contact) < 1.11 or abs(displacement) > 0.074 * step[idx]:
        return
    return dict(
        center=expected.tolist(),
        pitch_deg=round(float(np.rad2deg(step[idx])), 3),
        max_step_deviation=round(float(np.max(abs(increments / step[idx] - 1))), 4),
        relative_residual=round(float(np.mean(error[idx]) / axes.mean()), 4),
        contact_error_in_steps=round(float(displacement / step[idx]), 4),
    )


def side_evidence(q, reverse):
    seq = q.get("anchors") or []
    if (
        not 5 <= len(seq) <= 16
        or q.get("projected")
        or q.get("packed")
        or q.get("centre_zero")
        or q.get("facing", 0) < 0.92
        or q["ink"].get("connected", 0) < 0.8
        or q["ink"].get("dark", 0) < 0.57
        or q["diagnostics"].get("runner", 0) > 0.86
    ):
        return
    seq = seq[::-1] if reverse else seq
    first = seq[0]
    if first.get("score", 1) > 0.83 or first.get("direct", 0) < 2:
        return
    rest = seq[1:]
    if any(m.get("direct", 0) < 2 or m.get("score", 0) < 0.47 for m in rest):
        return
    values = np.array([a["value"] for a in rest], float)
    if not np.isfinite(values).all():
        return
    step = values[1] - values[0]
    if abs(step) < 1e-7 or not np.allclose(np.diff(values), step, rtol=1.0e-4):
        return
    inferred = values[0] - step
    if (
        np.isclose(first["value"], inferred)
        or (inferred < 0 and min(values) >= 0)
        or abs(first["value"] - inferred) > 0.81 * abs(step)
    ):
        return
    marks = transform(q["inv"], np.array([a["tick"] for a in seq]))
    text = transform(q["inv"], np.array([a["xy"] for a in seq]))
    hub, tip = np.asarray(q["origin"]), np.asarray(q["tip"])
    v = tip - hub
    n = np.linalg.norm(v)
    if n < 35:
        return
    perp = np.abs((text - hub) @ np.array([-v[1], v[0]])) / n
    if (
        perp[0] > 0.064 * n
        or np.min(perp[1:3]) < perp[0] + 0.12 * n
        or not 0.46 < (text[0] - hub) @ v / (n * n) < 0.94
        or np.linalg.norm(tip - marks[0]) > 0.052 * n
    ):
        return
    fit = _fit(marks, hub, tip)
    if not fit:
        return
    # Text centres, fitted independently, must share the same pitch.
    d = text[0] - hub
    second = _fit(text, np.asarray(fit["center"]), text[0])
    if second is None or abs(second["pitch_deg"] / fit["pitch_deg"] - 1) > 0.08:
        return
    fit.pop("center")
    return dict(
        estimate=float(inferred),
        fit=fit,
        numeral_pitch_deg=second["pitch_deg"],
        step=float(step),
        observations=values.tolist(),
        obscured=float(first["value"]),
        position=marks[0],
        ink_distance=float(perp[0] / np.linalg.norm(d)),
    )


def resolve(opts):
    """Require a disagreement on the covered imprint alone. Never fill a
    missing or unprinted boundary from an assumed minimum.
    """
    if len(opts) < 2:
        return
    choices = []
    for reverse in (False, True):
        proposals = [(q, side_evidence(q, reverse)) for q in opts]
        ok = [(q, s) for q, s in proposals if s is not None]
        if len(ok) < 2 or len({q["aligned"] for q, s in ok}) < 2:
            continue
        q, s = max(ok, key=lambda o: o[0]["rating"])
        if len({z["obscured"] for _, z in ok}) < 2:
            continue
        if any(
            u["observations"] != s["observations"]
            or np.linalg.norm(u["position"] - s["position"]) > 0.052 * q["ink"]["reach"]
            for _, u in ok
        ):
            continue
        if any(
            np.linalg.norm(o["tip"] - q["tip"]) > 0.07 * q["ink"]["reach"]
            or np.linalg.norm(o["origin"] - q["origin"]) > 0.08 * q["ink"]["reach"]
            or abs(o["value"] - s["estimate"]) > 0.86 * abs(s["step"])
            for o in opts
        ):
            continue
        keep = q["anchors"][:-1] if reverse else q["anchors"][1:]
        proof = dict(
            side="end" if reverse else "start",
            step=abs(s["step"]),
            observed_marks=len(keep),
            projected_value=s["estimate"],
            nearest_printed=s["observations"][0],
            estimate_kind="covered_visible_mark",
            occluded_ocr=sorted({z["obscured"] for _, z in ok}),
            pitch_deg=s["fit"]["pitch_deg"],
            fit=s["fit"],
            text_pitch_deg=s["numeral_pitch_deg"],
            view_count=len(ok),
        )
        out = {
            k: v
            for k, v in q.items()
            if k not in ("endpoint_alignment", "terminal", "graduations", "angular_value")
        }
        out.update(
            value=s["estimate"],
            projected=proof,
            method="confirmed_mark_under_shaft",
            anchors=keep,
            near=tuple(keep[-2:] if reverse else keep[:2]),
            alpha=None,
            corroboration=len(ok) - 1,
            direct=sum(m["direct"] >= 2 for m in keep),
        )
        choices.append(out)
    if len(choices) == 1:
        return choices[0]
