"""Read dim, tight, reflective LCDs without fitting a decimal prior.
The detector, spatial and sequence heads are independent in training. Only
consider transcripts observed by a line reader on the full frame.
"""

import numpy as np
from . import decimal_check as dc
from . import electrode_map as marks
from . import reflective_lcd as seq
from . import competing_cells as rival
from . import sign_window as prefix
from .edge_sign import horizontal_bar
from . import declined_lcd as fallback
from . import end_observation as cell
from . import edge_glyphs as lens


def eligible(group, word, checks, previous):
    if (
        not seq.numeric(word)
        or len(seq.digits(word)) < 3
        or "." not in word
        or word.lstrip("-").startswith(".")
        or any(
            k not in checks
            for k in (
                "raw_poses",
                "view_count",
                "high",
                "raw",
                "median",
                "light",
                "second_raw",
                "luminous",
                "ink",
                "segments",
            )
        )
    ):
        return False
    n = len(seq.digits(word))
    if n > 5 and len(group) < 5:
        return False
    if min(checks["raw_poses"], checks["view_count"], checks["high"]) < 2 or checks["raw"] < 3:
        return False
    if checks["median"] < 0.81 or checks["light"] >= max(4, checks["ink"] + checks["segments"]):
        return False
    if checks["raw"] + checks["second_raw"] + checks["luminous"] < 8:
        return False
    if previous:
        if previous.startswith("-") != word.startswith("-"):
            return False
        if "." in previous:
            if word[1:] != previous and word[:-1] != previous:
                return False
        elif previous != word.replace(".", ""):
            return False
    return True


def rank_choices(group, rank, prior):
    if len(group) < 3 or not rank:
        return []
    d = group[0]
    if d.get("category") != 1 or d["conf"] < 0.689 or d["height"] < 13 or d["width"] < 31:
        return []
    if not 1.16 < d["width"] / d["height"] < 5.12:
        return []
    previous = prior[0] if prior else ""
    if previous and not seq.numeric(previous):
        return []
    return [(s, w, j, c) for s, w, j, c in rank[:6] if w != previous and eligible(group, w, c, previous)]


def frame_geometry(group, mapping, word):
    pts = mapping["xy"]
    if not np.isfinite(pts).all():
        return
    h = float(np.median([d["height"] for d in group[:7]]))
    if np.max(mapping["stability"]) > max(1.22, 0.055 * h):
        return
    if mapping["minimum"] < 0.52 or mapping["median"][word.index(".")] < 0.535:
        return
    return h


def examine(image, group, choices, prev, structure, readings, points):
    """Only a measured gap may change a decimal position. A shorter row
    may be expanded when its missing end stroke also has its own centre.
    """
    if not choices or not readings or not points or structure is None:
        return
    contrast, mass = marks.tone(image, group)
    if contrast < 18 or mass < 0.55:
        return
    n = min(len(group), 7)
    verified = []
    for score, word, index, checks in choices:
        proof = dc.support(structure, word)
        if not proof or proof["sign"] < 0.88:
            continue
        votes = [(i, c) for i, w, c, t in readings if word == w and c > 0.80]
        incorrect_sign = []
        if not word.startswith("-"):
            incorrect_sign = [(i, c) for i, w, c, t in readings if w == "-" + word and c > 0.80]
        m = marks.consensus(points, word)
        if not m or m["detections"] < max(6, 0.354 * len(points)) or m["poses"] < max(2, 0.55 * n):
            continue
        if m["detections"] < 0.52 * len(points) and not incorrect_sign:
            continue
        h = frame_geometry(group, m, word)
        if not h:
            continue
        dot = marks.visible_dot(image, word, m, h)
        if not dot or dot["depth"] < max(8.5, 0.117 * contrast):
            continue
        posed = len({i for i, c in votes})
        secondary = checks["second_raw"] + checks["luminous"]
        wide_support = (
            proof["majority"] and min(proof["count"], proof["point"]) > 0.728 and proof["joint"] >= 2
        )
        role = "independent_agreement"
        if prev or not wide_support:
            if prev and "." not in prev or proof["count"] > 0.844:
                # Existing integer and a competing small point. Both heads
                # must see the same gap on almost all projective crops.
                if (
                    n < 4
                    or checks["raw_poses"] < 4
                    or checks["raw"] < 7
                    or checks["median"] < 0.904
                    or proof["count"] < 0.88
                    or len(votes) < 0.854 * len(readings)
                    or m["detections"] < 0.81 * len(points)
                    or dot["sectors"] < 10
                    or dot["depth"] < max(12.5, 0.148 * contrast)
                ):
                    continue
                role = "dark_point_on_baseline"
            elif not prev:
                # A very short box can truncate the final character in every
                # crop. Require a second independent location, the shorter
                # prefix plus a complete word, and direct point verification.
                reduced = word[:-1]
                if not seq.numeric(reduced) or checks["agreement_poses"] < 2 or secondary < 5:
                    continue
                if tuple(proof["best"]) != dc.structure(reduced):
                    continue
                if len(word) < 5 or n < 3 or h < 21 or checks["median"] < 0.89 or score < 0.045:
                    continue
                if dot["sectors"] < 10 or dot["depth"] < 0.23 * contrast:
                    continue
                role = "edge_recovery"
            else:
                continue
        elif score < 0.36 or checks["agreement_poses"] < 2 or secondary < 9 or checks["raw"] < 5:
            continue
        # A faint AC or DC symbol can look like a minus to the strip
        # recognizer. A strong printed dash must never be removed.
        disagree = False
        bar = None
        if len(incorrect_sign) > len(votes):
            if role != "edge_recovery" or proof["sign"] < 0.944:
                continue
            bar = horizontal_bar(image, m, word, points, contrast)
            if not bar or len(incorrect_sign) < 0.70 * len(readings):
                continue
            votes = incorrect_sign
            disagree = True
            posed = len({i for i, c in votes})
        if len(votes) < 0.59 * len(readings) or posed < max(2, 0.56 * n):
            continue
        if word.startswith("-") and (m["median"][0] < 0.71 or posed < 3 or proof["sign"] < 0.95):
            continue
        if np.median([c for i, c in votes]) < 0.89:
            continue
        if score < 0.3 and role == "independent_agreement":
            continue
        dimensions = np.asarray(image.shape[1::-1])
        xy = m["xy"] / dimensions
        if xy.max() >= 1.0 or xy.min() < 0.0:
            continue
        dot["xy_normalized"] = (np.asarray(dot.pop("xy")) / dimensions).round(7).tolist()
        recv = dict(
            checks,
            structure=proof,
            observed_point=dot,
            observed_centers=xy.round(7).tolist(),
            corroboration=role,
            landmark_votes=m["detections"],
            landmark_poses=m["poses"],
            pose_checks=len(points),
            sequence_votes=len(votes),
            sequence_poses=posed,
            conflicting_sign=disagree,
            consensus_score=round(float(score), 5),
        )
        if prev:
            recv["superseded_text"] = prev
        if role == "edge_recovery":
            recv["edge_consensus_only"] = True
        if bar:
            recv["detected_sign"] = bar
            recv["observed_centers"] = [bar["xy_normalized"]] + recv["observed_centers"]
            word = "-" + word
        verified.append((word, group[index], recv))
    if len(verified) == 1:
        return verified[0]


def reconsider(reader, image, group, rank, prior, models, expired, signals=None):
    choices = rank_choices(group, rank, prior)
    corrected = rival.hypotheses(group, rank, prior)
    alternatives = fallback.options(group, rank, prior)
    check = cell.probes(group, prior)
    if not (choices or corrected or alternatives or check) or expired():
        return prior
    root = reader.root / "models"
    if not all((root / name).is_file() for name in (seq.WEIGHT, marks.LANDMARKS, prefix.WEIGHT)):
        return prior
    if signals is None:
        signals = dc.infer(models[1], image, group, expired)
    if signals is None or expired():
        return prior
    seqs = seq.votes(seq.load(root / seq.WEIGHT), image, group, expired)
    if not seqs or expired():
        return prior
    texts = {k.lstrip("-") for _, k, *_ in choices + corrected + alternatives}
    edge = check and cell.candidates(prior, seqs) and (root / lens.WEIGHT).is_file()
    if not edge and not any(w.lstrip("-") in texts for _, w, _, _ in seqs):
        return prior
    locator = seq.load(root / marks.LANDMARKS)
    xy = marks.locate(locator, image, group, expired)
    if expired():
        return prior
    sign = prefix.load(root / prefix.WEIGHT)
    extended = rival.recover(image, group, corrected, prior, signals, seqs, xy, sign)
    if expired():
        return prior
    trial = examine(image, group, choices, prior and prior[0], signals, seqs, xy)
    if extended:
        if trial and trial[0] != extended[0]:
            return prior
        # Preserve the stronger visible-point evidence if the two solvers agree.
        if not trial or trial[2].get("corroboration") != "dark_point_on_baseline":
            return extended
    if expired():
        return prior
    if not trial:
        if edge:
            wide = marks.locate(locator, image, group, expired, cell.EXTRA_WINDOWS)
            if expired():
                return prior
            local = lens.load(root / lens.WEIGHT)
            restored = cell.agree(image, group, rank, prior, signals, seqs, xy, wide, sign, local)
        else:
            restored = fallback.recover(image, group, alternatives, signals, seqs, xy, sign)
            if restored and cell.unresolved_edge(restored[0], seqs, xy):
                return prior
        return restored if restored and not expired() else prior
    word, _, evidence = trial
    h = float(np.median([d["height"] for d in group[:7]]))
    if evidence.get("detected_sign"):
        # Keep a weak measured dash as a review-only alternative. Never
        # resolve it automatically using a polarity prior or a unit.
        points = np.asarray(evidence["observed_centers"]) * image.shape[1::-1]
        score = prefix.inspect(sign, image, {"xy": points}, word, h)
        if score and score["plus"] > 0.97:
            return prior
        evidence["sign_verification"] = score
        evidence["alternative_unsigned_text"] = word[1:]
    else:
        m = marks.consensus(xy, word)
        if not m:
            return prior
        verdict = rival.orient(sign, image, m, word, h)
        if not verdict:
            return prior
        evidence["sign_verification"] = verdict
    return prior if expired() else trial
