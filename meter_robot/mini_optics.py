"""Additional physical checks on very small analog windows."""

import numpy as np

from . import dial_landmarks as dl


def through_line(image, head):
    """Check whether a saturated trace continues well beyond the reading arc.

    A painted pointer may have any colour. A crossing lead instead has a
    coherent colour *relative to its two flanks*, both on the shaft and in
    the empty annulus beyond the tick. Never extend a clipped patch.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        return False
    tip = np.asarray(head["tip"])
    ray = tip - head["start"]
    if dl._norm(ray) < 18:
        return False
    side = dl.ortho(dl.direction(ray))
    locations = np.r_[np.linspace(-0.72, -0.13, 27), np.linspace(0.11, 0.32, 13)]
    points = tip + locations[:, None] * ray
    sample_at = points[:, None] + np.arange(-4, 5)[None, :, None] * side
    valid = np.all((sample_at >= 0) & (sample_at < np.asarray(image.shape[1::-1]) - 1), axis=(1, 2))
    outer = (locations > 0) & valid
    inner = (locations < 0) & valid
    if outer.sum() < 9 or inner.sum() < 20:
        return False
    profile = dl.sample(image, sample_at).astype("f")
    center = profile[:, 3:6].mean(1)
    background = (profile[:, :2] + profile[:, -2:]).mean(1) * 0.5
    delta = center - background
    chroma = delta - delta.mean(1, keepdims=True)
    inner_tone = np.median(chroma[inner], axis=0)
    outer_tone = np.median(chroma[outer], axis=0)
    strength = dl._norm(inner_tone)
    if strength < 25 or dl._norm(outer_tone) < max(21.0, 0.55 * strength):
        return False
    direction = dl.direction(inner_tone)
    if direction @ dl.direction(outer_tone) < 0.92:
        return False
    match = chroma @ direction > max(18.0, 0.43 * strength)
    return bool(match[inner].mean() >= 0.72 and match[outer].mean() >= 0.76)


def check(image, data, fit, folder, expired):
    """Check for a wire and for a clipped prefix before publishing a reading."""
    if not fit or expired():
        return
    crossing = sum(through_line(image, data[side]) for side in ("main", "second"))
    if crossing == 2:
        return
    if crossing == 1:
        # In one view a lead can continue past the scale. Do not keep
        # a shaft whose tangent also disagrees with the radial direction.
        main = data["main"]
        ray = dl.direction(np.subtract(main["tip"], main["start"]))
        axis = dl.direction(np.subtract(main["tip"], main["origin"]))
        if abs(ray @ axis) < 0.985:
            return
    info = fit["unit"]
    unit = info["unit"]
    if unit not in ("V", "A") or info.get("mode"):
        return fit
    wh = image.shape[1::-1]
    bounds = np.asarray(info["rect"]) * np.tile(wh, 2)
    center = (bounds[:2] + bounds[2:]) * 0.5
    # Reopen the left side only when a second independent head also
    # saw some evidence of the prefix. An adjacent "DC" is not a prefix.
    candidates = {}
    nearby = []
    for t in data["tags"] + data["more"]:
        if t["kind"] != "unit" or t["total"] < 0.29:
            continue
        u, v = np.asarray(t["axes"])
        w, h = dl._norm(u), dl._norm(v)
        if min(w, h) < 3.5 or not 0.41 < w / h < 1.95 or dl._norm(center - t["xy"]) > 0.42 * h:
            continue
        nearby.append(t)
        for key, score in t["net"].items():
            if key in ("k" + unit, "m" + unit, "µ" + unit) and score >= 0.15:
                candidates[key] = max(score, candidates.get(key, 0.0))
    if not candidates or len(nearby) < 2:
        return fit
    selected = min(nearby, key=lambda tag: dl._norm(center - tag["xy"]))
    u, v = np.array(selected["axes"])
    # The right edge of the base letter stays fixed. Move the left edge
    # by several fractions of a character, preserving the native baseline.
    tags = [
        dict(xy=center + dx * u, axes=np.array([u * s, v * hh]))
        for s, dx, hh in (
            (1.0, 0.0, 1.0),
            (1.28, -0.14, 0.97),
            (1.54, -0.26, 1.0),
            (1.4, -0.2, 0.86),
            (1.25, 0.0, 0.91),
            (0.9, 0.0, 0.95),
        )
    ]
    from . import margin_legend, whole_legend, face_units, mode_legend

    if not all((folder / f).is_file() for f in (margin_legend.WEIGHT, whole_legend.WEIGHT)):
        return fit
    with_margin = margin_legend.read(image, tags, folder, expired)
    if expired():
        return
    for word in candidates:
        supporting = [x for x in with_margin if x and x["unit"] == word and x["score"] > 0.56]
        if len(supporting) < 2:
            continue
        full = whole_legend.read(image, tags, folder, expired)
        if expired():
            return
        # Require several left-expanded views, not just vertical ink over a V.
        seen = [
            i
            for i in (1, 2, 3)
            if i < len(full) and full[i] and full[i]["unit"] == word and full[i]["score"] > 0.62
        ]
        if not seen:
            continue
        mode = mode_legend.read(image, tags, folder, expired)
        glyph = face_units.words(image, tags, folder, expired)
        if expired():
            return

        def reads(seq):
            return [
                i
                for i in (1, 2, 3)
                if i < len(seq) and seq[i] and seq[i].get("unit") == word and seq[i]["score"] > 0.66
            ]

        mode_hits, glyph_hits = reads(mode), reads(glyph)
        if (
            len(mode_hits) >= 2
            and len(glyph_hits) >= 2
            and len(supporting) >= 3
            and len(set(mode_hits) & set(glyph_hits)) >= 2
        ):
            index = next(i for i in (1, 3, 2) if i in mode_hits and i in glyph_hits)
            chosen = tags[index]
            extent = np.abs(chosen["axes"]).sum(0) * 0.5
            xy = chosen["xy"]
            rect = np.r_[xy - extent, xy + extent] / np.tile(wh, 2)
            from .instrument_scene import marker

            if (
                min(rect) < 0
                or max(rect) > 1
                or not all(marker(data["box"], pt, 0.0) for pt in (rect[:2], rect[2:]))
            ):
                return
            return dict(
                fit,
                unit=dict(
                    info,
                    unit=word,
                    rect=rect.tolist(),
                    prior=unit,
                    evidence="verified_left_prefix",
                    score=float(mode[index]["score"]),
                    direct=float(glyph[index]["score"]),
                    views=mode[index]["views"],
                    wide_scores=[t["score"] for t in supporting],
                    count=len(supporting),
                    prefix_checks=dict(
                        mode_hits=mode_hits,
                        glyph_hits=glyph_hits,
                        full_hits=seen,
                        initial_prefix_score=float(candidates[word]),
                    ),
                ),
            )
        # If the painted lead covers the prefix, the base glyph alone is
        # insufficient. The scale numbers do not distinguish V from kV.
        if len(seen) > 1 or (mode_hits and glyph_hits):
            return
    return fit


def recenter(image, data, fit):
    """Re-estimate the shaft under a one-sided reflection.

    Limit the fit to a line through two independently measured pivot
    locations. Reject ordinary specular edges that lack a local ridge or
    where the new intersection crosses a labelled scale division.
    """
    if (
        not fit
        or fit.get("terminal")
        or fit.get("method")
        not in (
            "measured_label_intervals",
            "unequal_label_intervals",
            "verified_regular_label_sequence",
        )
    ):
        return fit
    a, b = data["main"], data["second"]
    if any(h["debug"].get("method") != "hub" for h in (a, b)):
        return fit
    if abs(a["position"] - b["position"]) < 0.009:
        return fit
    ctr = (np.asarray(a["origin"]) + b["origin"]) * 0.5
    end = (np.asarray(a["tip"]) + b["tip"]) * 0.5
    r = dl._norm(end - ctr)
    if r < 32 or dl._norm(np.subtract(a["origin"], b["origin"])) > 1.8:
        return fit
    t = dl.direction(end - ctr)
    v = dl.ortho(t)
    fractions = np.linspace(0.22, 0.76, 32)
    grid = np.arange(-7.0, 7.01, 0.25)
    samples = ctr + np.outer(fractions * r, t)
    coords = samples[:, None] + grid[None, :, None] * v
    if min(coords.ravel()) < 0 or np.any(coords >= np.array(image.shape[1::-1]) - 1):
        return fit
    profile = dl.sample(image, coords).astype("f").mean(2)
    left = np.median(profile[:, :8], axis=1)
    right = np.median(profile[:, -8:], axis=1)
    # A broad, one-sided change in luminance will yield a strong gradient
    # even where there is no hand. Require a separate interior extremum.
    diff = left - right
    if abs(np.median(diff)) < 36 or np.mean(diff * np.sign(np.median(diff)) > 30) < 0.78:
        return fit
    results = []
    for sign in (1.0, -1.0):
        bright = profile * sign
        high = np.maximum(sign * left, sign * right)
        distance = bright - high[:, None]
        at = distance[:, 10:-10].argmax(1) + 10
        height = distance[np.arange(len(profile)), at]
        hits = (height > 6.0) & (height < 90) & (np.abs(grid[at]) < 3.8)
        if hits.sum() < 17 or np.ptp(fractions[hits]) < 0.31:
            continue
        centers = grid[at]
        # Fit a ray through the observed pivot. A stable ridge next to a
        # reflection drifts linearly away from a slightly displaced ray.
        z = fractions[hits]
        d = centers[hits]
        shift = float((z @ d) / (z @ z))
        if not 0.65 < abs(shift) < min(4.0, 0.072 * r):
            continue
        residual = abs(d - z * shift)
        if np.median(residual) > 0.27 or np.quantile(residual, 0.84) > 0.56:
            continue
        results.append((shift, int(hits.sum()), float(np.median(residual))))
    if len(results) != 1:
        return fit
    shift, n, err = results[0]
    # A thick bright shaft need not have its peak at the center.
    # Retain some weight on the original pair of line predictions.
    shift *= 0.75
    delta = float(np.degrees(np.arctan(shift / r)) / (0.5 * (a["sweep"] + b["sweep"])))
    if abs(delta) > 0.039:
        return fit
    if abs(delta) > 2 * abs(a["position"] - b["position"]):
        return fit
    pos = fit["position"] + delta
    i, j = fit["near"]
    lo, hi = fit["contacts"][i], fit["contacts"][j]
    if not lo[0]["at"] < pos < hi[0]["at"]:
        return fit
    alpha = float((pos - lo[0]["at"]) / (hi[0]["at"] - lo[0]["at"]))
    return dict(
        fit,
        value=float(lo[1] + (hi[1] - lo[1]) * alpha),
        position=pos,
        alpha=alpha,
        ridge=dict(
            corrected_tip=(end + shift * v).tolist(),
            pivot=ctr.tolist(),
            samples=n,
            median_error_px=err,
            shift_px=shift,
            original_position=fit["position"],
        ),
    )
