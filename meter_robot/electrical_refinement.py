"""Combine a physical tick grid, printed legends and current-image shaft measurements."""

import numpy as np

from .dial_labels import printed_unit
from .electrical_fan import fit_numbered_ticks, make_fans
from .electrical_feature_matching import measure_shaft
from .electrical_legends import recognize_labels, recover_multiplier, scan
from .local_bracket import printed_dimensions

ELECTRICAL_UNITS = {"A", "mA", "µA", "kA", "V", "mV", "kV"}
WEAK_PATHS = {
    "local_angular_bracket",
    "electrical_scale_sequence",
    "registered_electrical_estimate",
}


def eligible(prior):
    if (
        prior.get("unit") not in ELECTRICAL_UNITS | {None}
        or prior.get("multiplier", 1.0) != 1.0
    ):
        return False
    if len((prior.get("localization") or {}).get("face_boxes", [])) > 1:
        return False
    return (
        prior.get("value") is None
        or prior.get("read_path") in WEAK_PATHS
        or prior.get("read_path")
        in ("printed_sector_graduations", "traced_sector_print_and_stroke")
    )


def dimensions(tokens):
    boxes = [(p, word, score) for word, score, p in tokens]
    unit, multiplier, conflict = printed_dimensions(boxes)
    if not conflict:
        return unit, multiplier, False
    # Small frequency specifications sometimes accompany a large V or A legend on an AC face.
    labels = [
        (printed_unit(word), np.ptp(np.asarray(p)[:, 1]), score)
        for word, score, p in tokens
        if printed_unit(word) and score >= 0.38
    ]
    main = [(u, h) for u, h, score in labels if u in ELECTRICAL_UNITS and score >= 0.65]
    if main and len({u for u, _ in main}) == 1:
        unit, height = max(main, key=lambda item: item[1])
        if all(
            u == unit or (u == "Hz" and h < 0.72 * height and score < 0.65)
            for u, h, score in labels
        ):
            return printed_dimensions(
                [(p, s, c) for p, s, c in boxes if printed_unit(s) != "Hz"]
            )
    return None, multiplier, True


def grid_candidate(image, fan, tokens):
    unit, multiplier, conflict = dimensions(tokens)
    if conflict or unit not in ELECTRICAL_UNITS | {None}:
        return None
    choices = fit_numbered_ticks(image, fan, tokens)
    if not choices:
        return None
    _, best = max(choices, key=lambda option: option[0])
    return dict(
        best,
        optical_method=fan.get("optical_method", "dark_shaft"),
        unit=unit,
        mult=multiplier,
        box=fan["box"],
        size=fan["size"],
        angular_center=fan["center"],
        angular_radius=fan["radius"],
    )


def same_span(proposal, limits):
    if not limits or len(limits) < 2:
        return False
    return np.allclose(
        proposal["span"], [min(limits), max(limits)], rtol=0.001, atol=1e-7
    )


def reading(value, unit, limits, base, tip, method, **extra):
    return dict(
        kind="pointer",
        status="candidate",
        read_path=method,
        value=float(value),
        unit=unit,
        anchor_values=list(limits),
        observed_scale_interval=[min(limits), max(limits)],
        pivot_xy_normalized=list(base),
        tip_xy_normalized=list(tip),
        pivot_kind="visible_needle_base",
        estimate_only=True,
        experimental=True,
        acceptance_passed=False,
        confidence=None,
        alarm=None,
        reading_basis="with_unit" if unit else "printed_scale",
        **extra,
    )


def milliampere_consensus(prior, proposals):
    best = proposals[0]
    if (
        best["unit"] != "mA"
        or prior.get("unit") not in (None, "mA")
        or best["n"] < 18
        or best["ink"] < 0.55
    ):
        return None
    span = float(np.ptp(best["span"]))
    measurements = []
    for match in proposals:
        if (
            match["unit"] != "mA"
            or match["quality"] < 0.40 * best["quality"]
            or match["ink"] < 0.53
            or match["n"] < 14
            or match["span"][-1] != best["span"][-1]
        ):
            continue
        edge = next((o for o in match["out"] if o["method"] == 0), None)
        for obs in match["out"]:
            weight = (match["quality"] / best["quality"]) ** 0.5
            if obs["method"] == 0:
                weight *= 0.7 + min(1.0, obs["signal"] / 5)
            else:
                weight *= 0.6 + min(0.8, obs["signal"] / 22)
                if (
                    edge
                    and abs(obs["v"] - edge["v"]) > 0.09 * span
                    and edge["signal"] > 3
                ):
                    weight *= 0.35
            measurements.append((match["i"], obs, weight))
    if not measurements:
        return None
    clusters = []
    for _, anchor, _ in measurements:
        group = [
            m for m in measurements if abs(m[1]["v"] - anchor["v"]) <= 0.040 * span
        ]
        # Edge and ray measurements from one warped photo share its calibration uncertainty.
        per_template = {}
        for idx, obs, weight in group:
            per_template.setdefault(idx, []).append(weight)
        support = sum(
            max(ws) + 0.28 * (sum(ws) - max(ws)) for ws in per_template.values()
        )
        if (
            prior.get("value") is not None
            and abs(prior["value"] - anchor["v"]) < 0.035 * span
        ):
            support += 0.55
        clusters.append((support, group))
    support, group = max(clusters, key=lambda c: c[0])
    n_templates = len({idx for idx, _, _ in group})
    if best["us"] < 0.50 and n_templates < 2:
        return None
    if best["quality"] < 1 and (n_templates < 2 or len(group) < 3 or support < 2):
        return None
    value = float(
        np.average([o["v"] for _, o, _ in group], weights=[w for _, _, w in group])
    )
    if prior.get("value") is not None and abs(value - prior["value"]) < 0.045 * span:
        value = 0.5 * (value + prior["value"])
    if prior.get("read_path") in (
        "printed_sector_graduations",
        "traced_sector_print_and_stroke",
    ):
        if n_templates < 2 or abs(value - prior["value"]) > 0.035 * span:
            return None
    nearest = min(group, key=lambda m: abs(m[1]["v"] - value))[1]
    unit = "mA" if best["us"] >= 0.50 or prior.get("unit") == "mA" else None
    return reading(
        value,
        unit,
        best["span"],
        *nearest["xy"],
        "matched_print_shaft_consensus",
        print_matches=best["n"],
        supporting_prints=n_templates,
        numeral_agreement=best["ink"],
    )


def select(prior, proposals, grids, image_size):
    if not eligible(prior):
        return prior
    grid = max(grids, key=lambda g: g["quality"], default=None)
    known = prior.get("unit")
    if proposals:
        best = proposals[0]
        measured = milliampere_consensus(prior, proposals)
        if measured is not None:
            return measured
        # Other ranges can share a housing. Require independent numeric range evidence before
        # using the scale from an apparently matching A or V template.
        limits = (
            grid["anchors"]
            if grid and grid["exact"] >= 3
            else prior.get("observed_scale_interval")
        )
        if (
            best["unit"] in {"A", "V"}
            and known == best["unit"]
            and best["quality"] >= 1.6
            and best["n"] >= 30
            and same_span(best, limits)
            and prior.get("read_path") in WEAK_PATHS
        ):
            physical = [o for o in best["out"] if o["method"] in (0, 2)]
            if len(physical) >= 2 and np.ptp(
                [o["v"] for o in physical]
            ) <= 0.02 * np.ptp(best["span"]):
                value = np.mean([o["v"] for o in physical])
                return reading(
                    value,
                    known,
                    best["span"],
                    *physical[0]["xy"],
                    "matched_print_shaft_consensus",
                    print_matches=best["n"],
                    numeral_agreement=best["ink"],
                )
    if prior.get("read_path") == "traced_sector_print_and_stroke" or grid is None:
        return prior
    unit = grid["unit"] or known
    if known and grid["unit"] and known != grid["unit"]:
        return prior
    if unit is None:
        # If the grid confirms both bracketing labels and the earlier reading to within
        # tolerance, retain the original estimate and its two directly observed anchors.
        old_value = prior.get("value")
        old_marks = prior.get("anchor_values", [])
        if (
            prior.get("read_path") == "local_angular_bracket"
            and old_value is not None
            and len(old_marks) == 2
            and set(old_marks).issubset(grid["anchors"])
            and min(old_marks) <= old_value <= max(old_marks)
            and abs(grid["value"] - old_value) <= 0.02 * np.ptp(grid["anchors"])
        ):
            return prior
        verified_print = any(same_span(p, grid["anchors"]) for p in proposals)
        strong_number_sequence = (
            grid["exact"] >= 4
            and grid["ray"] >= 10
            and 0 <= grid["amount"] <= 1
            and prior.get("read_path") == "local_angular_bracket"
        )
        if grid["exact"] < 3 or not (verified_print or strong_number_sequence):
            return prior
    exact = grid["exact"]
    if prior.get("read_path") == "printed_sector_graduations":
        if exact < 4 or exact <= len(set(prior.get("anchor_values", []))):
            return prior
    if exact == 2 and (unit is None or grid["ray"] < 12 or max(grid["anchors"]) < 5):
        return prior
    if prior.get("value") is not None and exact == 2 and len(grid["anchors"]) < 3:
        return prior
    box = np.array(grid["box"])
    size = np.array(grid["size"])
    scene = lambda p: (
        (np.array(p) / size * (box[2:] - box[:2]) + box[:2]) / image_size
    ).tolist()
    multiplier = grid["mult"]
    value = grid["value"] * multiplier
    old = prior.get("value")
    if (
        old is not None
        and multiplier == 1
        and len(set(grid["anchors"]) & set(prior.get("anchor_values", []))) >= 2
    ):
        limits = grid["anchors"]
        if not min(limits) <= value <= max(limits):
            return prior
        if abs(value - old) < 0.045 * np.ptp(limits):
            value = 0.5 * (value + old)
    return reading(
        value,
        unit,
        [float(v * multiplier) for v in grid["anchors"]],
        scene(grid["base"]),
        scene(grid["tip"]),
        "numbered_tick_grid",
        multiplier=multiplier,
        exact_labels=exact,
        printed_matches=grid["matches"],
        bbox=(box / np.tile(image_size, 2)).tolist(),
        **(dict(angular_center_xy_normalized=scene(grid["angular_center"]),
                angular_up_xy_normalized=scene(np.asarray(grid["angular_center"])-[0,grid["angular_radius"]]))
           if "angular_center" in grid and "angular_radius" in grid else {}),
    )


def refine(reader, image, prior):
    extra_sector=prior.get("unit")=="mA" and prior.get("read_path") in ("registered_sector_mask","registered_sector_ray")
    if not eligible(prior) and not extra_sector:
        return prior
    matcher = reader.electrical_feature_matcher
    proposals = []
    if matcher is not None:
        matches = matcher.match(image, prior)
        if matches:
            candidates = [m for m in matches[:5] if m["quality"] > 0.45 * matches[0]["quality"]]
            proposals = [
                measure_shaft(image, matcher.data, m)
                for m in candidates
            ]
            early = select(prior, proposals, [], image.shape[1::-1])
            if proposals[0]["unit"]=="mA" and reader.needle_crossing is not None and prior.get("unit") in (None,"mA"):
                detector=reader.needle_crossing
                crossing=detector.consensus(detector.observations(image,matcher.data,matches))
                if crossing is not None:
                    merged=combine_crossing(early,crossing)
                    if merged is not early:
                        from . import sector_fine
                        return sector_fine.correct(image,merged,matches,matcher.data)
            if proposals[0]["unit"] in ("A","V"):
                from .registered_legends import recover
                verified=recover(reader,image,prior,candidates,proposals)
                if verified is not None:return verified
            if (
                early is not prior
                and early.get("read_path") == "matched_print_shaft_consensus"
                and matches
                and proposals[0]["unit"] == "mA"
            ):
                return early
    if extra_sector:return prior
    from .fast_match import over_deadline
    grids = []
    for fan in make_fans(image, prior):
        if over_deadline():
            break
        x, y, r, b = fan["box"]
        crop = image[y:b, x:r]
        tokens = scan(reader.ocr, crop, fan) + recognize_labels(reader.ocr, image, fan)
        multiplier = recover_multiplier(reader.ocr, crop, tokens)
        if multiplier is not None:
            tokens.append(multiplier)
        candidate = grid_candidate(image, fan, tokens)
        if candidate:
            grids.append(candidate)
    return select(prior, proposals, grids, image.shape[1::-1])


def combine_crossing(old,new):
    value=old.get("value")
    if value is None:return new
    if old.get("unit") not in (None,new["unit"]):return old
    lo,hi=new["observed_scale_interval"]
    span=hi-lo
    delta=abs(new["value"]-value)/span
    if old.get("read_path")=="registered_sector_mask" and new["agreeing_prints"]<2:return old
    if delta>.16 and old.get("unit") and old.get("read_path")!="local_angular_bracket":return old
    if delta>.055 and new["agreeing_prints"]<2 and new["crossing_support"]<.74:return old
    if new["value"]<lo+.015*span or new["value"]>hi-.015*span:
        if delta>.016 and new["agreeing_prints"]<2:return old
    if delta<=.055:
        new=dict(new,value=.5*(new["value"]+value))
    return new
