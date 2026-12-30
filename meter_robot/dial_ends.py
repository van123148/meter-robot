"""A posterior check of high-confidence candidates on dark, backlit gauges."""

import cv2, numpy as np
from . import dial_gap as rg
from . import face_units as fu, inscriptions as words, measurement_units as mu
from . import field_review as fr


def normalized_box(inv, box, shape):
    l, t, r, b = map(float, box)
    xy = np.float64([[l, t], [r, t], [r, b], [l, b]])
    u = (xy @ inv[:, :2].T + inv[:, 2]) / np.asarray(shape[1::-1])
    return np.clip(np.r_[u.min(0), u.max(0)], 0.0, 1.0).tolist()


def reflected_texture(image, q):
    """Recognizers can agree on random stipple. Require consistent coarse stroke contrast
    when many letters were squeezed into a short box. Protect legible small labels."""
    if q.get("unit_evidence") != "independent_dial_inscription":
        return False
    word = (q.get("unit_checks") or {}).get("word") or ""
    box = q.get("unit_bbox")
    if len(word) < 6 or np.shape(box) != (4,):
        return False
    rect = np.clip(np.array(box, float), 0, 1)
    if not np.isfinite(rect).all():
        return False
    x, y, r, b = np.rint(rect * np.tile(image.shape[1::-1], 2)).astype(int)
    if min(r - x, b - y) < 11 or (r - x) / (b - y) > 0.46 * len(word):
        return False
    tile = cv2.cvtColor(image[y:b, x:r], cv2.COLOR_BGR2GRAY)
    s = min(2.1, max(0.85, (b - y) * 0.053))
    smooth = cv2.GaussianBlur(tile, (0, 0), s)
    texture = float((tile.astype("f") - smooth).std())
    structured = float(smooth.std())
    span = np.ptp(np.percentile(smooth, (5, 95)))
    tiny_letters = (
        q.get("read_path") == "joint_shaft_scale"
        and len(word) >= 8
        and (r - x) / (b - y) < 0.34 * len(word)
    )
    # A tightly packed inscription would still have coherent strokes spread
    # over most of the label. A low-contrast patch on a pivot cap has none.
    if tiny_letters and span < 32:
        center = np.asarray(q.get("pivot_xy_normalized"))
        tip = np.asarray(q.get("tip_xy_normalized"))
        if center.shape == (2,) and tip.shape == (2,):
            wh = np.asarray(image.shape[1::-1])
            radius = np.linalg.norm((center - tip) * wh)
            gap = np.linalg.norm(np.array([0.5 * (x + r), 0.5 * (y + b)]) - center * wh)
            if gap < 0.45 * radius and structured < 9.8:
                return True
    return (
        texture > 13 and structured < 0.46 * texture and span < 0.4 * np.ptp(np.percentile(tile, (5, 95)))
    )


def strip_texture(image, q):
    if not reflected_texture(image, q):
        return q
    d = {
        k: v
        for k, v in q.items()
        if k
        not in (
            "unit_bbox",
            "unit_evidence",
            "unit_checks",
            "unit_source",
            "instrument_type_source",
            "quantity",
            "unit",
            "measurements",
            "printed_unit",
        )
    }
    d.update(
        unit=None,
        quantity=None,
        instrument_type="pointer_unspecified",
        reading_basis="printed_scale",
        unit_review="texture_without_coherent_text",
        alarm=None,
        acceptance_passed=False,
        confidence=None,
        confidence_calibrated=False,
    )
    return mu.inspection_result(d)


def short_arc(view, theta):
    """Single-sector matched graduations. The two types of stroke alternate in width."""
    for j, mask in enumerate(rg.make_masks(view)):
        marks = rg.marks(mask)
        if not 7 <= len(marks) <= 29 or len(marks) % 2 != 1:
            continue
        gap, marks = rg.largest_hole(marks)
        if not np.radians(175) < gap < np.radians(305):
            continue
        t = np.unwrap([z["angle"] for z in marks])
        tt = theta + 2 * np.pi * round((t.mean() - theta) / (2 * np.pi))
        d = np.diff(t)
        pitch = np.median(d)
        if pitch < 0.041 or pitch > 0.4 or min(d) < 0.83 * pitch or max(d) > 1.2 * pitch:
            continue
        if not t[0] <= tt <= t[-1] or min(tt - t[0], t[-1] - tt) > 2.4 * pitch:
            continue
        h = np.array([z["d"] for z in marks])
        r = np.array([z["r"] for z in marks])
        if min(h) < 0.79 * max(h) or np.ptp(r) > 0.24 * r.mean():
            continue
        if np.max(np.abs(np.diff(r, 2))) > 0.037 * r.mean():
            continue
        w = np.array([z["t"] for z in marks])
        if min(w[::2]) < 1.29 * max(w[1::2]):
            continue
        if np.median(h) < 18 or np.median(w[::2]) < 8:
            continue
        yield dict(t=t, pitch=float(pitch), tt=float(tt), marks=marks, mask=j)


def displaced(view, theta, original, runs, title):
    values = original.get("anchor_values") or []
    ev = original.get("graduation_evidence") or {}
    if len(values) != 3 or len(ev.get("anchors", [])) != 3 or not all(np.isfinite(values)):
        return
    if not all(c.get("ocr_votes", 0) >= 2 and c.get("views", 0) >= 2 for c in ev["anchors"]):
        return
    if (
        min(values) < 0
        or np.ptp(values) < 1e-6
        or not np.isclose(values[2] - values[1], values[1] - values[0])
    ):
        return
    if min(ev.get("shaft_support", 0), (ev.get("shaft_ink") or {}).get("connected", 0)) < 0.80:
        return
    if ev.get("agreement", 0) < 2 or ev.get("separate_red_marker"):
        return
    if len(runs) < 2:
        return
    a = runs[0]
    t = a["t"]
    pt = a["pitch"]
    if any(len(r["t"]) != len(t) or np.max(np.abs(t - r["t"])) > 0.12 * pt for r in runs):
        return
    # The central printed value must sit on a physical major graduation. Both end
    # legends must be offset outwards by a similar amount, not two interior numbers.
    if (len(t) - 1) % 4 != 0:
        return
    contact = []
    lengths = []
    for idx, u in zip([0, len(t) // 2, len(t) - 1], values):
        pos = []
        for lab in title:
            if not np.isclose(lab["value"], u) or lab["votes"] < 7 or lab["purity"] < 0.71:
                continue
            offset = rg.diff(lab["angle"], t[idx]) / pt
            if idx == 0 and not -1.6 < offset < -0.54:
                continue
            if idx == len(t) - 1 and not 0.54 < offset < 1.6:
                continue
            if idx == len(t) // 2 and abs(offset) > 0.21:
                continue
            px, py, r, b = lab["box"]
            label_radius = np.linalg.norm([0.5 * (px + r) - 448, 0.5 * (py + b) - 448])
            mark = a["marks"][idx]
            if label_radius > mark["inner"] + 8 or label_radius < 0.55 * mark["r"]:
                continue
            pos.append(
                dict(
                    value=float(u),
                    offset_ticks=round(float(offset), 4),
                    word=lab["text"],
                    box=lab["box"],
                    index=idx,
                    votes=lab["votes"],
                )
            )
        if len(pos) != 1:
            return
        contact.extend(pos)
        lengths.append(pos[0]["box"][3] - pos[0]["box"][1])
    if (
        min(lengths) < 0.72 * max(lengths)
        or abs(contact[0]["offset_ticks"] + contact[2]["offset_ticks"]) > 0.37
    ):
        return
    estimates = []
    for row in runs:
        grid = np.linspace(values[0], values[-1], len(t))
        z = np.interp(row["tt"], row["t"], grid)
        estimates.append(float(z))
    if np.ptp(estimates) > 0.018 * np.ptp(values):
        return
    result = float(np.median(estimates))
    k = int(np.clip(np.searchsorted(t, a["tt"]) - 1, 0, len(t) - 2))
    return dict(
        value=result,
        base=float(values[0]),
        terminal=float(values[-1]),
        contacts=contact,
        anchor_values=values,
        tick_count=len(t),
        neighbours=[float(grid[k]), float(grid[k + 1])],
        angles=[round(float(z), 3) for z in np.degrees(t[k : k + 2])],
        local_fraction=round(float((a["tt"] - t[k]) / (t[k + 1] - t[k])), 5),
        observations=len(runs),
        angle_deg=round(float(np.degrees(a["tt"])), 3),
        stroke_width_alternates=True,
        extrapolated=False,
    )


def red_shaft(view, theta):
    """A same-hue shaft runs from the hub past the printed numeral radius."""
    y = np.arange(92, 291)
    v = np.float64([np.cos(theta), np.sin(theta)])
    x = np.float64([-v[1], v[0]])
    d = np.r_[-52:-27:3, -4:5, 28:53:3]
    xy = np.rint(448.0 + y[:, None, None] * v + d[None, :, None] * x).astype(int)
    b, g, r = view[xy[:, :, 1], xy[:, :, 0]].astype("i2").transpose((2, 0, 1))
    val = r - np.maximum(b, g)
    middle = np.max(val[:, np.abs(d) <= 4], axis=1)
    contrast = middle - np.median(val[:, np.abs(d) >= 27], axis=1)
    lit = (middle > 50) & (contrast > 31)
    return float(np.mean(lit)), float(min(np.mean(z) for z in np.array_split(lit, 3)))


def reverse_gap(view, theta, prior, runs, title):
    strong, weak = red_shaft(view, theta)
    if len(runs) < 2 or strong < 0.78 or weak < 0.50:
        return
    fits = []
    for f in runs:
        t = rg.regular_fit(f, title, prior)
        if t is None:
            continue
        fits.append(t)
    if len(fits) < 2:
        return
    a = fits[0]
    span = abs(a["base"] - a["terminal"])
    for q in fits[1:]:
        if any(
            q[x] != a[x]
            for x in ("base", "terminal", "major_step", "subdivision", "edge", "anchor_values")
        ):
            return
        if abs(a["value"] - q["value"]) > 0.012 * span:
            return
    if abs(a["value"] - prior["value"]) < 0.14 * span:
        return
    a["value"] = float(np.median([it["value"] for it in fits]))
    a.update(observations=len(fits), colored_shaft=round(strong, 4), weakest_band=round(weak, 4))
    return a


def unit_from_ink(view, folder, expired):
    tags = []
    for i, m in enumerate(rg.make_masks(view)):
        if expired():
            return
        if i > 1:
            break
        for rect in rg.regions(m):
            x, y, r, b = rect
            if r - x < 1.06 * (b - y):
                continue
            center = (rect[2:] + rect[:2]) * 0.5
            if not 102 < np.linalg.norm(center - 448) < 251:
                continue
            tags.append(dict(xy=center, axes=np.diag(np.float64(rect[2:] - rect[:2])), mask=i, rect=rect))
    if len(tags) < 2 or len(tags) > 36 or expired():
        return
    primary = fu.words(view, tags, folder, expired)
    labels = words.read(view, tags, folder, expired)
    seen = []
    for tag, a, b in zip(tags, primary, labels):
        if not a or not b or not a.get("unit") or a["unit"] != b["unit"]:
            continue
        if mu.UNIT_QUANTITY.get(a["unit"]) != "pressure" or min(a["hits"], b["hits"]) < 7:
            continue
        if min(a["score"], b["score"]) < 0.95:
            continue
        seen.append((tag, a, b))
    if len({a["unit"] for t, a, b in seen}) != 1:
        return
    for t, a, b in seen:
        if any(
            k["mask"] != t["mask"] and np.linalg.norm(t["xy"] - k["xy"]) < 0.14 * t["axes"][1, 1]
            for k, _, _ in seen
        ):
            return a["unit"], t["rect"], dict(word=a["word"], recognition=a, verification=b, masks=2)


def format_reading(image, p, estimate, method, inv, unit=None):
    val = estimate["value"]
    if not np.isfinite(val):
        return p
    updated = {
        k: v
        for k, v in p.items()
        if k
        not in (
            "measurements",
            "angular_fraction",
            "anchor_text",
            "anchor_ocr_confidence",
            "graduation_evidence",
            "observed_scale_interval",
            "selected_channel",
            "target_face",
        )
    }
    for c in estimate["contacts"]:
        c["box"] = normalized_box(inv, c["box"], image.shape)
    updated.update(
        read_path=method,
        value=val,
        printed_value=val,
        anchor_values=estimate["anchor_values"],
        observed_scale_interval=sorted([estimate["base"], estimate["terminal"]]),
        physical_scale=estimate,
        acceptance_passed=False,
        confidence=None,
        confidence_calibrated=False,
        estimate_only=True,
        experimental=True,
        alarm=None,
    )
    if unit:
        u, rect, checks = unit
        updated = fr.publish_unit(
            updated, u, "backlit_face_print", normalized_box(inv, rect, image.shape), checks
        )
    return mu.inspection_result(updated)


def only_central_mask(image, q):
    """Ignore an automatic hub-sized face proposal only if it has
    neither other readable graduation labels nor a visible mode or unit.
    """
    face = q.get("target_face")
    if not face:
        return True
    if not isinstance(face, dict) or face.get("detector_class") != "tachometer":
        return False
    if (
        face.get("visible_rpm") is not False
        or face.get("visible_multiplier") is not None
        or face.get("neighboring_scale_labels") != 0
        or not face.get("detector_confidence")
        or face.get("unit")
        or face.get("scale_labels")
        or q.get("unit")
    ):
        return False
    z = face.get("bbox")
    pivot = q.get("pivot_xy_normalized")
    tip = q.get("tip_xy_normalized")
    if np.shape(z) != (4,) or np.shape(pivot) != (2,) or np.shape(tip) != (2,):
        return False
    size = np.asarray(image.shape[1::-1])
    l, t, r, b = np.array(z) * np.tile(size, 2)
    length = np.linalg.norm(np.subtract(pivot, tip) * size)
    diameter = max(r - l, b - t)
    if not 0.15 * length < diameter < 0.76 * length or min(r - l, b - t) < 0.68 * diameter:
        return False
    return np.linalg.norm(np.array([(l + r) * 0.5, (t + b) * 0.5]) - size * pivot) < 0.144 * diameter


def eligible(q):
    if (
        not isinstance(q, dict)
        or q.get("kind") != "pointer"
        or q.get("status") != "candidate"
        or q.get("acceptance_passed")
        or q.get("channels")
        or q.get("instruments")
        or q.get("alarm") is not None
        or q.get("requested_quantities")
        or q.get("requested_quantity")
        or q.get("station_id")
        or q.get("confidence_calibrated")
        or q.get("unit_conflict")
        or q.get("ambiguous_target")
        or q.get("selected_instrument") is not None
        or q.get("scene_incomplete")
        or q.get("lead_evidence")
        or q.get("input_ports")
        or q.get("frozen_value")
        or mu.needs_review(q)
        or q.get("scale_selection_uncertain")
        or q.get("multiplier", 1) != 1
        or not mu.live_reading(q)
        or not q.get("estimate_only")
    ):
        return False
    return True


def review(image, p, folder, expired, numeral, model_folder=None):
    from . import polar_support as polar

    if expired() or not eligible(p) or not only_central_mask(image, p):
        return p
    q = strip_texture(image, p)
    prior = q.get("anchor_values") or []
    if q.get("quantity") not in (None, "pressure") or q.get("unit") not in (
        None,
        "psi",
        "bar",
        "Pa",
        "MPa",
        "kPa",
        "mbar",
    ):
        return q
    gap = (
        q.get("read_path") == "local_angular_bracket"
        and len(prior) == 2
        and len(q.get("anchor_ocr_confidence") or []) == 2
        and min(q["anchor_ocr_confidence"]) > 0.86
    )
    arc = q.get("read_path") == "joint_shaft_scale" and len(prior) == 3 and q.get("graduation_evidence")
    if not (arc or gap):
        return q
    aligned = rg.aligned(image, q)
    if aligned is None or not rg.dark(aligned[0]):
        return q
    view, inv, theta = aligned
    runs = rg.rank_mask(view, theta) if gap else list(short_arc(view, theta))
    if expired() or numeral is None:
        return q
    if arc:
        if len(runs) < 2:
            return q
        title = rg.transcribe(view, numeral, expired)
        if not title or expired():
            return q
        evidence = displaced(view, theta, q, runs, title)
        if evidence:
            return format_reading(image, q, evidence, "offset_end_captions", inv)
        return q
    if not gap:
        return q
    strong, weak = red_shaft(view, theta)
    if strong < 0.78 or weak < 0.50:
        return q
    if len(runs) < 2:
        runs = polar.runs(view, theta, expired)
        if len(runs) < 2 or expired():
            return q
    # A physical sequence of marked stops and a second pass over full
    # numerals are both necessary before reversing an original reading.
    return stop_review(image, q, view, theta, runs, inv, folder, expired, model_folder or folder)


def stop_review(image, q, view, theta, runs, inv, folder, expired, weights):
    """Use rotated copies for print recognition only. Never change the measured
    locations of the marks or hand. Map every supporting label back to pixels."""
    from . import broad_probe as broad
    from .dial_gap import deskewed

    proofs = []
    units = []
    for deg in (0.0, -6.0, 6.0):
        if expired():
            return q
        v, back = deskewed(view, inv, deg)
        title = broad.checked(v, weights, expired, q)
        if title:
            for label in title:
                label["angle"] = (label["angle"] + np.radians(deg)) % (2.0 * np.pi)
            evidence = reverse_gap(view, theta, q, runs, title)
            if evidence:
                evidence["caption_rotation_deg"] = deg
                proofs.append((evidence, back))
        if not q.get("unit"):
            verified = unit_from_ink(v, folder, expired)
            if verified:
                units.append((verified, back))
        if not deg and proofs and (units or q.get("unit")):
            break
    if not proofs or expired():
        return q
    evidence, back = proofs[0]
    if any(
        any(a[z] != evidence[z] for z in ("base", "terminal", "major_step", "edge")) for a, b in proofs
    ):
        return q
    if runs[0].get("arc_measurement"):
        evidence.update(
            arc_measurement=runs[0]["arc_measurement"],
            minor_support=runs[0]["minor_support"],
            minor_contrast=runs[0]["minor_contrast"],
        )
    if not q.get("unit"):
        if len({u[0] for u, b in units}) != 1:
            return q
        (label, rect, checks), pos = units[0]
    out = format_reading(image, q, evidence, "observed_scale_stop", back)
    if not q.get("unit") and out is not q:
        out = fr.publish_unit(
            out, label, "backlit_face_print", normalized_box(pos, rect, image.shape), checks
        )
    return out
