"""Fast, official-precedence early path for template-free single-face electrical meters."""
import cv2
import numpy as np

from .dial_scene import DialScene
from .electrical_bracket import UNITS
from .electrical_fan import shaft_contrast
from .electrical_legends import recognize_labels, recover_multiplier, scan
from .electrical_refinement import grid_candidate, reading as make_reading
from .electrical_scale import _electrical_unit, _tokens
from .electrical_sequence import panel_proposals
from .fast_match import over_deadline
from .measurement_units import UNIT_QUANTITY, inspection_result, quantity_matches
from . import pale_pointer
from .pointer_mask import SIZE
from .pointer_scale import PointerScaleReader
from .red_sector import isolated_red_shaft
from .sector_print import gradients, graduation_ring, needle_lines, radial_needle, read_graduations, visible_unit


def strict_needle_mask_score(mask_prob, base_norm_crop, tip_norm_crop, min_mean=0.28, min_frac=0.50):
    """Verify UNet electrical_needle probability along a candidate shaft with NO low-peak bypass."""
    if mask_prob is None or mask_prob.size == 0:
        return False, 0.0
    peak = float(mask_prob.max())
    if peak < 0.35:
        return False, 0.0
    mh, mw = mask_prob.shape
    p0 = np.asarray(base_norm_crop, float) * [mw, mh]
    p1 = np.asarray(tip_norm_crop, float) * [mw, mh]
    if np.linalg.norm(p1 - p0) < 6.0:
        return False, 0.0
    ts = np.linspace(0.18, 0.95, 24)
    pts = p0[None] + ts[:, None] * (p1 - p0)[None]
    vals = []
    for x, y in pts:
        ix, iy = int(round(x)), int(round(y))
        x0, x1 = max(0, ix - 3), min(mw, ix + 4)
        y0, y1 = max(0, iy - 3), min(mh, iy + 4)
        if x1 > x0 and y1 > y0:
            vals.append(float(mask_prob[y0:y1, x0:x1].max()))
    if not vals:
        return False, 0.0
    mean_v = float(np.mean(vals))
    frac_hit = float(np.mean([v > 0.25 for v in vals]))
    return (mean_v >= min_mean and frac_hit >= min_frac), mean_v


def make_single_box_fan(image, box):
    """Build one electrical graduation fan directly on a detected face box."""
    x, y, r, b = [int(v) for v in box]
    crop = image[y:b, x:r]
    if min(crop.shape[:2]) < 32:
        return None
    features = gradients(crop)
    if features is None:
        return None
    ring = graduation_ring(features, [], 0)
    if ring is None:
        return None
    center, radius, points, lengths = ring
    v = points - center
    angles = np.arctan2(v[:, 0], -v[:, 1])
    order = np.argsort(angles)
    ai = angles[order]
    ii = abs(ai) < 2.65
    if ii.sum() < 9:
        return None
    ai = ai[ii]
    ix = order[ii]
    ps = points[ix]
    ls = lengths[ix]
    if np.ptp(ai) < 0.49:
        return None
    gray = features[0]
    size = np.array(gray.shape[::-1])
    rays = needle_lines(*[features[k] for k in (0, 1, 3, 2, 4)], center, radius)
    radial = radial_needle(gray, center, radius, np.arctan2(v[:, 1], v[:, 0]))
    if radial is not None:
        rays = rays + [radial]
    rays = [
        t for t in rays
        if ai.min() - 0.1 < np.arctan2(t[2][0] - center[0], center[1] - t[2][1]) < ai.max() + 0.1
    ]
    optical_method = "dark_shaft"
    if not rays:
        shaft = shaft_contrast(crop, features, ring)
        optical_method = "red_shaft"
        if shaft is None:
            shaft = shaft_contrast(crop, features, ring, gray_mode=True)
            optical_method = "low_contrast_shaft"
        if shaft is None:
            return None
        strength, tip, base = shaft
        rays = [(strength, None, tip, base)]
    rays.sort(key=lambda t: -t[0])
    return dict(
        center=center.tolist(),
        radius=float(radius),
        ticks=ps.tolist(),
        lengths=ls.tolist(),
        size=size.tolist(),
        box=[x, y, r, b],
        rays=[[float(t[0]), np.asarray(t[2]).tolist(), np.asarray(t[3]).tolist()] for t in rays[:5]],
        optical_method=optical_method,
    )


def _painted_blade_only_results(image, prior, ocr):
    """Official pale_pointer logic restricted strictly to painted_blade (never pale_line)."""
    out = []
    scene = np.array(image.shape[1::-1])
    for box in pale_pointer.bright_windows(image, prior):
        if over_deadline():
            break
        x, y, r, b = box
        crop = image[y:b, x:r]
        f = gradients(crop)
        if f is None:
            continue
        ring = graduation_ring(f, [], 0)
        if ring is None:
            continue
        c, R, pts, lengths = ring
        tile = cv2.resize(crop, f[0].shape[::-1])
        ray = pale_pointer.painted_blade(tile, ring)
        if ray is None:
            continue
        strength, ratio, base, tip = ray
        size = np.array(f[0].shape[::-1])
        fan = dict(
            center=c.tolist(),
            radius=R,
            ticks=pts.tolist(),
            lengths=lengths.tolist(),
            size=size.tolist(),
            box=box.tolist(),
            rays=[[strength, tip.tolist(), base.tolist()]],
            optical_method="local_paper_colour",
        )
        tokens = scan(ocr, crop, fan) + recognize_labels(ocr, image, fan)
        q = grid_candidate(image, fan, tokens)
        if not q or q["exact"] < 3 or q["mult"] != 1 or q.get("unit") not in ("V", "mV", "A", "mA", "kV", "µA"):
            continue
        if prior.get("unit") not in (None, q["unit"]):
            continue
        marks = sorted([(float(v), float(angle)) for v, angle, exact, raw in q["matches"] if exact], key=lambda t: t[1])
        if len(marks) < 3:
            continue
        theta = float(np.arctan2(tip[0] - c[0], c[1] - tip[1]))
        angles = np.array([t[1] for t in marks])
        vals = np.array([t[0] for t in marks])
        if theta < angles[0] - 0.033 or theta > angles[-1] + 0.033:
            continue
        ix = int(np.clip(np.searchsorted(angles, theta) - 1, 0, len(marks) - 2))
        value = float(np.interp(theta, angles, vals))
        to_frame = lambda xy: ((np.array(xy) / size * (box[2:] - box[:2]) + box[:2]) / scene).tolist()
        out.append(
            dict(
                value=value,
                unit=q["unit"],
                anchor_values=vals[ix : ix + 2].tolist(),
                scale_values=vals.tolist(),
                observed_scale_interval=[float(vals.min()), float(vals.max())],
                bbox=(box / np.tile(scene, 2)).tolist(),
                pivot_xy_normalized=to_frame(base),
                tip_xy_normalized=to_frame(tip),
                color_strength=strength,
                color_peak_ratio=ratio,
                shaft_evidence="painted_blade",
                exact_labels=len(marks),
                rank=len(marks) + min(2.0, ratio / 2.0),
            )
        )
    return out


def _detect_single_electrical_face(reader, psr, image):
    """Return padded single electrical face box, or None for non-electrical / multi-dial scenes."""
    h, w = image.shape[:2]
    pred = reader.electrical_reviewer.face.predict(
        image, device=reader.device, imgsz=416, conf=0.35, verbose=False
    )[0].boxes
    if len(pred) == 0:
        return None
    confs = pred.conf.cpu().tolist()
    boxes = pred.xyxy.cpu().numpy()
    order = np.argsort(confs)[::-1]
    if confs[order[0]] < 0.45:
        return None
    if len(order) >= 2 and confs[order[1]] >= 0.42:
        b0, b1 = boxes[order[0]], boxes[order[1]]
        inter = max(0.0, min(b0[2], b1[2]) - max(b0[0], b1[0])) * max(0.0, min(b0[3], b1[3]) - max(b0[1], b1[1]))
        a0 = (b0[2] - b0[0]) * (b0[3] - b0[1])
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        if inter / max(1.0, a0 + a1 - inter) < 0.35:
            return None
    if psr.scene is None:
        psr.scene = DialScene(reader.root / "models", psr.device)
    dial_faces = psr.scene.faces(image)
    if len(dial_faces) > 1:
        return None
    b0 = boxes[order[0]]
    pw = (b0[2] - b0[0]) * 0.06
    ph = (b0[3] - b0[1]) * 0.06
    l = max(0, int(np.floor(b0[0] - pw)))
    t = max(0, int(np.floor(b0[1] - ph)))
    r = min(w, int(np.ceil(b0[2] + pw)))
    b = min(h, int(np.ceil(b0[3] + ph)))
    if min(r - l, b - t) < 40:
        return None
    return np.array([l, t, r, b], dtype=int), float(confs[order[0]]), dial_faces


def _finalize(reader, psr, image, res, decision):
    from .auto_reader import describe

    res = reader.electrical_reviewer.terminal_check(image, res)
    res = describe(res, decision)
    if res.get("instrument_type") != "pointer_unspecified":
        res["instrument_type_source"] = "printed_legend"
    if reader.graduations is not None:
        rev = reader.graduations.review(image, res, psr)
        if rev is not res:
            res = rev
    res = reader.review_scale_layout(image, res)
    res = reader.review_pointer_evidence(image, res)
    res = reader.review_voltage_graduations(image, res)
    res = inspection_result(res, reader.target_quantity)
    if res.get("value") is None or res.get("unit") not in UNITS:
        return None
    if not quantity_matches(UNIT_QUANTITY.get(res.get("unit")), reader.target_quantity):
        return None
    res["_fast_electrical_finalized"] = True
    return res


def try_read(reader, image, decision):
    """Attempt a strictly verified, official-precedence fast read for a single electrical dial."""
    if reader.pointer_reader is not None or reader.electrical_reviewer is None:
        return None
    if decision.get("family") != "pointer" or reader._over_budget():
        return None
    pointer = reader.pointer
    if not pointer.pointer_enhanced:
        return None
    if pointer.scale_reader is None:
        pointer.scale_reader = PointerScaleReader(pointer.ocr, reader.root, pointer.mask_device)
    psr = pointer.scale_reader
    det = _detect_single_electrical_face(reader, psr, image)
    if det is None or reader._over_budget():
        return None
    box, _, dial_faces = det
    # Hand off registered templates to the exact official registered pipeline (already <0.5s).
    if psr.registered_scale(image) is not None:
        return None

    if reader.target_quantity is None and not reader._over_budget():
        from .instrument_scene import dominant_face
        chosen = dominant_face(reader, image, decision, dial_faces)
        if chosen is not None:
            return chosen

    h, w = image.shape[:2]
    image_size = np.array([w, h], float)
    l, t, r, b = box
    crop = image[t:b, l:r]
    norm_box = (box / np.tile(image_size, 2)).tolist()
    ocr = pointer.ocr
    budgeted = reader._deadline is not None

    # Step 1 (~2ms reject on non-red): Isolated bright red needle -> upright-0-deg colored_electrical_face.
    photo_small = cv2.resize(
        image, (480, 400), interpolation=cv2.INTER_AREA if w >= 480 and h >= 400 else cv2.INTER_LINEAR
    )
    if isolated_red_shaft(photo_small) is not None and not reader._over_budget():
        from .red_sector import read_red_sector, red_shafts
        shafts = red_shafts(photo_small)
        if shafts and shafts[0][0] >= 130:
            tok_r = _tokens(ocr, photo_small, 660, 0)
            hit_r = read_red_sector(photo_small, tok_r, ocr, shafts)
            if hit_r is not None and hit_r.get("unit") in UNITS:
                hit_r["rectified"] = False
                colored = psr.result(
                    hit_r["value"], hit_r["unit"], hit_r["values"],
                    np.array(hit_r["pivot"]) * SIZE, np.array(hit_r["tip"]) * SIZE,
                    "colored_needle_counted_graduations", hit_r["tick_count"],
                )
                colored.update(
                    pivot_kind="visible_needle_base", tip_kind="graduation_arc_intersection",
                    minor_ticks_verified=hit_r.get("minor_ticks_verified", True),
                    minor_step=hit_r["minor_step"], rectified=False,
                )
                out = _finalize(reader, psr, image, colored, decision)
                if out is not None:
                    return out

    # Step 2 (~0.30s, cached in FrameOCR for fallback): Upright 0-deg printed_sector_graduations.
    step2_img = None
    step2_toks = None
    if not reader._over_budget():
        if len(dial_faces) == 1:
            dx, dy, dr, db = dial_faces[0]
            dcrop = image[dy:db, dx:dr]
            tok_d = _tokens(ocr, dcrop, 680, 0)
            step2_img, step2_toks = dcrop, tok_d
            phys = read_graduations(dcrop, tok_d)
            if phys is not None and phys.get("unit") in UNITS:
                res = psr.in_scene(psr.graduation_result(phys), dial_faces[0], image.shape, "detected_dial")
                out = _finalize(reader, psr, image, res, decision)
                if out is not None:
                    return out
        else:
            tok0 = _tokens(ocr, image, 680, 0)
            step2_img, step2_toks = image, tok0
            phys = read_graduations(image, tok0)
            if phys is not None and phys.get("unit") in UNITS:
                out = _finalize(reader, psr, image, psr.graduation_result(phys), decision)
                if out is not None:
                    return out

    # Step 3 (~0.55s): Single-box numbered_tick_grid with PRE-OCR strict UNet shaft corroboration.
    needle_prob = None
    dark_shaft_confirmed = False
    if not reader._over_budget():
        _, needle_prob = reader.electrical_reviewer.needle.probabilities(crop)
        fan_boxes = [box]
        # If the outer YOLO face box has no fan (e.g. thick plastic housing), try overlapping bright panel boxes.
        if make_single_box_fan(image, box) is None:
            b_area = max(1, (r - l) * (b - t))
            for pb in panel_proposals(image):
                ix0, iy0 = max(l, int(pb[0])), max(t, int(pb[1]))
                ix1, iy1 = min(r, int(pb[2])), min(b, int(pb[3]))
                if ix1 > ix0 and iy1 > iy0:
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    p_area = max(1, int(pb[2] - pb[0]) * int(pb[3] - pb[1]))
                    if inter / max(1, b_area + p_area - inter) >= 0.25 or inter / p_area >= 0.70:
                        fan_boxes.append(np.asarray(pb, dtype=int))
                        if len(fan_boxes) >= 3:
                            break
        if (r - l) * (b - t) < 0.70 * w * h:
            fan_boxes.append(np.array([0, 0, w, h], dtype=int))
        for fbox_arr in fan_boxes:
            if reader._over_budget():
                break
            fan = make_single_box_fan(image, fbox_arr)
            if fan is None or not fan.get("rays"):
                continue
            fbox = np.array(fan["box"])
            fsize = np.array(fan["size"])
            _, tip_f0, base_f0 = fan["rays"][0]
            to_frame = lambda xy: ((np.array(xy) / fsize * (fbox[2:] - fbox[:2]) + fbox[:2]) / image_size).tolist()
            bf0 = to_frame(base_f0)
            tf0 = to_frame(tip_f0)
            bc0 = [(bf0[0] * w - l) / max(1, r - l), (bf0[1] * h - t) / max(1, b - t)]
            tc0 = [(tf0[0] * w - l) / max(1, r - l), (tf0[1] * h - t) / max(1, b - t)]
            ok_pre, m_pre = strict_needle_mask_score(needle_prob, bc0, tc0)
            if not ok_pre:
                continue
            if m_pre >= 0.40:
                dark_shaft_confirmed = True
            fx, fy, fr, fb = fan["box"]
            fcrop = image[fy:fb, fx:fr]
            tokens = scan(ocr, fcrop, fan) + recognize_labels(ocr, image, fan)
            mult = recover_multiplier(ocr, fcrop, tokens)
            if mult is not None:
                tokens.append(mult)
            q = grid_candidate(image, fan, tokens)
            if not q or q["mult"] != 1:
                continue
            unit = q.get("unit")
            if unit is None and step2_toks is not None and step2_img is not None:
                u_info = _electrical_unit(step2_toks)
                if u_info is not None and u_info[1] == 1 and u_info[0] in UNITS and visible_unit(step2_img, step2_toks, u_info[0]):
                    unit = u_info[0]
            if unit not in UNITS:
                continue
            actual = sorted({float(z[0]) for z in q["matches"] if z[2]})
            if len(actual) < 4 or 0.0 not in actual:
                continue
            val = float(q["value"] * q["mult"])
            if not (actual[0] <= val <= actual[-1]):
                continue
            base_f = to_frame(q["base"])
            tip_f = to_frame(q["tip"])
            bc = [(base_f[0] * w - l) / max(1, r - l), (base_f[1] * h - t) / max(1, b - t)]
            tc = [(tip_f[0] * w - l) / max(1, r - l), (tip_f[1] * h - t) / max(1, b - t)]
            ok_post, _ = strict_needle_mask_score(needle_prob, bc, tc)
            if not ok_post:
                continue
            res = make_reading(
                val,
                unit,
                [float(v * q["mult"]) for v in q["anchors"]],
                base_f,
                tip_f,
                "numbered_tick_grid",
                multiplier=q["mult"],
                exact_labels=q["exact"],
                printed_matches=q["matches"],
                bbox=(fbox / np.tile(image_size, 2)).tolist(),
                **(
                    dict(
                        angular_center_xy_normalized=to_frame(q["angular_center"]),
                        angular_up_xy_normalized=to_frame(np.asarray(q["angular_center"]) - [0, q["angular_radius"]]),
                    )
                    if "angular_center" in q and "angular_radius" in q
                    else {}
                ),
            )
            out = _finalize(reader, psr, image, res, decision)
            if out is not None:
                return out

    # Step 4 (~15ms reject / ~0.35s hit): Painted-blade pale_pointer ONLY (runs AFTER red & grid).
    if not reader._over_budget():
        prior_stub = {"bbox": norm_box, "kind": "pointer", "value": None, "unit": None}
        pale_opts = _painted_blade_only_results(image, prior_stub, ocr)
        pale_res = pale_pointer.select(prior_stub, pale_opts)
        if pale_res is not prior_stub and pale_res.get("value") is not None and pale_res.get("unit") in UNITS:
            ratio = float(pale_res.get("colour_peak_ratio") or 0.0)
            # Do not let a marginal chroma peak override an already UNet-confirmed dark needle.
            if not dark_shaft_confirmed or ratio >= 2.2:
                out = _finalize(reader, psr, image, pale_res, decision)
                if out is not None:
                    return out

    # Step 5 (live time-budget mode only): Fast GPU template registration rescue (~150ms, zero-wrong).
    if budgeted and not reader._over_budget():
        reg = psr.registered_electrical_face(image)
        if reg is not None and reg.get("unit") in UNITS:
            out = _finalize(reader, psr, image, reg, decision)
            if out is not None:
                return out

    return None
