"""Short routes for single, well-supported panels. No station calibration."""

from . import scene_route as route
from . import isolated_arc as ia, instrument_scene as scene, verified_dial as vd
from . import paired_screen as screens, panel_roles
import numpy as np


def in_one_group(info, box):
    if not info or not scene.valid_box(box):
        return False
    if any(
        q["score"] > 0.52 and not route.common(q["bbox"], box)
        for key in ("face", "cab")
        for q in info.get(key, ())
    ):
        return False
    if any(
        q["conf"] > 0.466 and not route.common(q["rect"], box)
        for key in ("raw", "micro")
        for q in info.get(key, ())
    ):
        return False
    if any(p > 0.362 and not route.common(b, box) for _, p, b in info.get("panes", ())):
        return False
    return True


def panel_seed(info):
    if not info or (info.get("family") or {}).get("family") != "pointer":
        return
    faces, panes, rows = route.features(info)
    if len(faces) != 1 or rows:
        return
    score, box = faces[0]
    if (
        not 0.014 < route.size(box) < 0.366
        or score < 0.708
        or min(box[:2]) <= 0.002
        or max(box[2:]) >= 0.998
    ):
        return
    if any(not route.common(b, box) for _, b in panes):
        return
    if any(
        q["score"] > 0.595 and not route.common(q["bbox"], box)
        for key in ("face", "cab")
        for q in info.get(key, ())
    ):
        return
    if any(p > 0.39 and not route.common(b, box) for _, p, b in info.get("panes", ())):
        return
    pairs = []
    for q in info.get("face", ()):
        b = q["bbox"]
        if q["score"] < 0.68 or not route.common(b, box):
            continue
        for z in info.get("cab", ()):
            c = z["bbox"]
            if z["score"] < 0.65 or min(route.inside(b, c), route.inside(c, b)) < 0.485:
                continue
            pairs.append((q["score"] + z["score"], b, c))
    if pairs:
        return max(pairs, key=lambda t: t[0])[1:]


def hidden_hub_agrees(a, b, box):
    """Use the overlapping *visible* portion, if only the inferred hub moves."""
    if not vd.supported(a, box) or not vd.supported(b, b.get("proposal_bbox"), True):
        return False
    if a.get("unit") != b.get("unit") or a.get("quantity") not in ("current", "voltage"):
        return False
    if not a.get("anchor_values") or a.get("anchor_values") != b.get("anchor_values"):
        return False
    span = np.ptp(a["anchor_values"])
    if len(a["anchor_values"]) < 5 or span <= 0 or abs(a["value"] - b["value"]) > 0.01 * span:
        return False

    def coords(q):
        if not panel_roles.valid_input(q) or q.get("multiplier", 1) != 1.0 or q.get("variable_range"):
            return
        if (
            q.get("unit_evidence") != "isolated_microprint"
            or (q.get("unit_checks") or {}).get("matches", 0) < 11
        ):
            return
        e = q["graduation_evidence"]
        if (
            e.get("agreement", 0) < 4
            or e.get("confirming_views", 0) < 2
            or e.get("shaft_support", 0) < 0.93
        ):
            return
        if (
            e.get("separate_red_marker")
            or min((e.get("shaft_ink") or {}).get(k, 0) for k in ("visible", "connected")) < 0.89
        ):
            return
        if not 20 < e.get("sweep_deg", 0) < 143 or len(e.get("near_values") or []) != 2:
            return
        if not min(e["near_values"]) < q["value"] < max(e["near_values"]):
            return
        if e["near_values"] != a["graduation_evidence"].get("near_values"):
            return
        if (
            q.get("active_range")
            or q.get("active_terminal")
            or q.get("terminal_range")
            or q.get("multiplier_evidence")
        ):
            return
        if not scene.marker(box, e.get("visible_shaft_start"), 0.08):
            return
        return np.array(
            [q["tip_xy_normalized"], e["visible_shaft_start"], *[k["tick"] for k in e["anchors"]]]
        )

    x, y = coords(a), coords(b)
    if x is None or y is None or x.shape != y.shape:
        return False
    wh = np.subtract(box[2:], box[:2])
    return (
        np.linalg.norm((x[0] - x[1]) / wh) > 0.172
        and np.max(np.linalg.norm((x[:2] - y[:2]) / wh, axis=1)) < 0.035
        and np.median(np.linalg.norm((x[2:] - y[2:]) / wh, axis=1)) < 0.042
    )


def electrical(reader, image, info, p):
    if not (
        ia.compatible(p)
        and p.get("status") == "unreadable"
        and p.get("reason") == "Need one isolated dial"
        and not p.get("instruments")
        and not p.get("channels")
        and not p.get("unit")
        and not p.get("observed_unit")
    ):
        return p
    pair = panel_seed(info)
    if not pair:
        return p
    b, c = pair
    target = p.get("target_face") or {}
    if target and (
        target.get("source")
        or target.get("neighboring_scale_labels", 0) > 0
        or target.get("visible_rpm")
        or target.get("visible_multiplier")
        or not scene.same(target.get("bbox"), b)
    ):
        return p
    q = scene.localized(reader, image, b)
    if (
        reader._over_budget()
        or not q
        or q.get("quantity") not in ("current", "voltage")
        or not vd.supported(q, b)
    ):
        return p
    if np.max(np.abs(np.subtract(b, c))) < 0.012:
        c = scene.expanded(b, 0.11)
    r = scene.localized(reader, image, c)
    if reader._over_budget() or not r or not hidden_hub_agrees(q, r, b):
        return p
    return dict(
        q,
        previous_reason=p.get("reason"),
        focus_reason="repeated_visible_shaft",
        target_evidence=dict(
            accepted_box=b, other_box=c, second_value=r["value"], earlier_detector=target
        ),
        optical_only=True,
        review_required=True,
        measurements=[],
        acceptance_passed=False,
        alarm=None,
    )


def isolated_signed(reader, image, layout):
    boxes = panel_seed(layout)
    if not boxes or reader._over_budget():
        return
    b, c = boxes
    if not in_one_group(layout, b) or route.size(b) < 0.058:
        return
    folder = reader.root / "models"
    if not all((folder / f).is_file() for f in (ia.WEIGHT, ia.fr.DIAL, ia.fr.NUMBER, ia.arc.WEIGHT)):
        return
    if layout["family"]["score"] < 0.873:
        return
    net = ia.bl.model(folder / ia.WEIGHT)
    # This shortcut is specifically for a dark, closed zero-centre face.
    crop = np.rint(np.asarray(b) * np.tile(image.shape[1::-1], 2)).astype(int)
    x, y, r, t = crop
    chip = image[y:t, x:r]
    if min(chip.shape[:2]) < 93 or np.median(chip[::3, ::3]) > 143.0:
        return
    records = []
    for rect in (b, c):
        if reader._over_budget():
            return
        fit = list(ia.evidence_rows(image, rect, folder, reader._over_budget, net))
        if len(fit) != 1:
            return
        m = fit[0]
        if (
            not m["word"]
            or m["zero"] is None
            or m["g"]["stable"] < 7
            or m["g"]["qual"][7] > 0.32
            or min(v[1] for v in m["ends"]) < 5
            or m["d"]["support"] < 48
            or m["g"]["scatter"] > 0.034
        ):
            return
        records.append(m)
    u, v = records
    if (
        u["word"][0] != v["word"][0]
        or u["ends"][1][0] != v["ends"][1][0]
        or abs(u["f"] - v["f"]) > 0.034
        or (u["signs"] or {}).get("right") != (v["signs"] or {}).get("right")
    ):
        return
    if np.linalg.norm(u["d"]["tip"] - v["d"]["tip"]) > 0.04 * u["g"]["w"]:
        return
    q = ia.present(image, {}, u)
    return dict(q, focus_reason="two_complete_signed_windows", other_box=c)


def direct(reader, image, info):
    if (
        reader._over_budget()
        or not info
        or reader.pointer_reader is not None
        or reader.target_quantity is not None
        or getattr(reader, "use_vlm_unit", False)
        or getattr(reader, "all_instruments", False)
    ):
        return
    if info["family"]["family"] == "pointer":
        return isolated_signed(reader, image, info)

    if info["family"]["family"] != "digital" or info["family"]["score"] < 0.545:
        return
    if any(q["score"] > 0.58 for key in ("face", "cab") for q in info.get(key, ())):
        return
    return paired(reader, image, info)


def paired(reader, image, info):
    """A pair of distinct compatible suffixes must account for all promising windows."""
    from . import split_fraction

    base = dict(kind="digital", status="unreadable", reason="display_not_found", value=None)
    out = screens.review(image, base, reader.root / "models", reader._over_budget)
    if out is base or reader._over_budget():
        return
    out = split_fraction.append(image, out, info, reader.root / "models", reader._over_budget)
    rows = out.get("instruments") or []
    if len(rows) < 2 or reader._over_budget():
        return
    regions = [q["bbox"] for q in rows]

    def known(b):
        return any(route.common(b, v) for v in regions)

    if any(
        not known(b) and (q > 0.37 or (c == 1 and q > 0.19 and route.size(b) > 0.002))
        for c, q, b in info.get("panes", ())
    ):
        return
    if any(
        not known(q["rect"])
        and (q["conf"] > 0.616 or q["conf"] > 0.47 and route.size(q["rect"]) > 0.00061)
        for tag in ("raw", "micro")
        for q in info.get(tag, ())
    ):
        return
    if any(
        q["score"] > 0.48 and not known(q["bbox"]) for tag in ("face", "cab") for q in info.get(tag, ())
    ):
        return
    return dict(out, focus_reason="separate_rows_and_suffixes")


def printed_word(reader, image, p, layout):
    """Distinguish an illuminated integer from letters on a mixed panel."""
    from collections import Counter
    import cv2

    if (
        not layout
        or p.get("kind") != "mixed"
        or p.get("status") != "multi_display"
        or len(p.get("instruments") or []) != 2
        or not panel_roles.valid_input(p)
    ):
        return p
    items = p["instruments"]
    lamps = [
        r for r in items if r.get("read_path") == "independent_led_window" and r.get("kind") == "digital"
    ]
    if len(lamps) != 1:
        return p
    item = lamps[0]
    other = items[1 - items.index(item)]
    if not panel_roles.valid_input(other) or not panel_roles.valid_input(item):
        return p
    if not (
        other.get("kind") == "pointer"
        and other.get("unit")
        and scene.valid_box(other.get("bbox"))
        and len(other.get("anchor_values") or []) >= 4
        and not item.get("unit")
        and not item.get("unit_bbox")
        and not item.get("screen_bbox")
        and not item.get("unit_checks")
        and not item.get("channels")
    ):
        return p
    box = item.get("bbox")
    word = item.get("text") or ""
    if not scene.valid_box(box) or not word.isdigit() or len(word) < 3:
        return p
    if route.common(box, other["bbox"]) or any(
        route.common(v, box) for (_, _, v) in layout.get("panes", ())
    ):
        return p
    if any(route.common(q["rect"], box) for tag in ("raw", "micro") for q in layout.get(tag, ())):
        return p
    x, y, r, b = np.rint(np.array(box) * np.tile(image.shape[1::-1], 2)).astype(int)
    h = b - y
    w = r - x
    if (
        h < 13
        or (other["bbox"][3] - other["bbox"][1]) * image.shape[0] < 3 * h
        or not 1.4 * h < w < 6 * h
    ):
        return p
    a = image[y:b, x:r]
    if not a.size or np.mean(a.max(2) - a.min(2) > 86) < 0.135:
        return p
    ocr = getattr(getattr(reader, "pointer", None), "ocr", None)
    if not callable(getattr(ocr, "recognize", None)):
        return p

    def votes(dx):
        v = []
        for padding in (0.0, 0.12, 0.26):
            margin = round(h * padding)
            chip = image[max(0, y - margin) : b + margin, max(0, x - margin - round(dx * h)) : r + margin]
            scale = 70.0 / len(chip)
            chip = cv2.resize(chip, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            gray = cv2.cvtColor(chip, cv2.COLOR_BGR2GRAY)
            for z in (gray, 255 - gray, 255 - cv2.normalize(chip.max(2), None, 0, 255, cv2.NORM_MINMAX)):
                if reader._over_budget():
                    return []
                findings = ocr.recognize(
                    z,
                    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.-",
                    detail=1,
                )
                if len(findings) != 1:
                    continue
                _, s, prob = findings[0]
                if prob > 0.4 and any(t.isdigit() for t in s):
                    return []
                if s.isalpha() and len(s) >= 3 and prob > 0.54:
                    v.append((s.casefold(), prob))
        return v

    inner = votes(0.0)
    if len(inner) < 7 or sum(t > 0.81 for _, t in inner) < 5:
        return p
    full = votes(1.17)
    if len(full) < 7 or sum(t > 0.81 for _, t in full) < 5:
        return p
    stem, n = Counter(w for w, _ in inner).most_common(1)[0]
    text, count = Counter(w for w, _ in full).most_common(1)[0]
    if min(count, n) < 6 or len(text) <= len(stem) or not text.endswith(stem):
        return p
    proof = dict(
        role="printed_lettering",
        bbox=box,
        evidence="repeated_extended_alphabetic_crop",
        matching_views=int(n + count),
        previous_text=word,
    )
    return panel_roles.result_pack(p, [other], [proof])
