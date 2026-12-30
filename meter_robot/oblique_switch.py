"""Verify a selector on a foreshortened housing using its physical tip and inscription.

The two measurable axes are the LCD baseline and the segment between the LCD
centre and the selector pivot. The aspect ratio of the device is unknown.
Project evidence back to the original photograph and require agreement between
rectifications. A colour stripe is not enough on its own to select a unit.
"""

import numpy as np
import cv2
from . import selector_plane as plane
from . import index_stripe as paint
from . import rotary_index as rx, selector_readout as sl
from . import dial_landmarks as dl


def marked_tip(view, g, phi):
    bright = [
        m
        for m in paint.bright_line(view, g, phi)
        if m["bright"]
        and m["delta"] >= 79
        and m["depth"] >= 69
        and 0.75 < m["radius"] < 1.24
        and 1.58 < m["length"] / m["width"] < 5.0
        and m["width"] >= 4.0
    ]
    if len(bright) != 1:
        return
    tip = bright[0]
    if any(
        t["bright"] and t["delta"] > 0.52 * tip["delta"] for t in paint.bright_line(view, g, phi + 180)
    ):
        return
    # Highlights may be specular or run along a cable. The mark detector
    # must independently localise the paint, not just the end of the grip.
    if not any(m["support"] >= 4 and sl.norm(m["xy"] - tip["xy"]) < 0.088 * g["r"] for m in g["marks"]):
        return
    return tip


def caption_pair(g, phi, indicated):
    signed = lambda angle, origin: (angle - origin + 180.0) % 360.0 - 180.0
    among = [
        w
        for w in g["words"]
        if w["support"] >= 4 and w["units_confidence"] >= 0.51 and 1.0 < w["radial"] < 1.93
    ]
    if len(among) < 3:
        return
    ordered = sorted(among, key=lambda z: sl.distance(z["angle"], indicated))
    close = ordered[0]
    unit = close["units"]
    if (
        unit not in ("V", "A", "mV", "mA", "µA", "Ω", "kΩ", "MΩ")
        or sl.distance(close["angle"], indicated) > 9.5
        or close["number"].isdigit()
        or close["support"] < 7
        or close["units_confidence"] < 0.795
        or close["explicit"] < 0.88
    ):
        return
    if any(
        w["units"] != unit
        and (sl.distance(w["angle"], phi) < 19 or sl.distance(w["angle"], indicated) < 18.0)
        for w in ordered[1:]
    ):
        return
    if not 1.13 < close["radial"] < 1.8:
        return
    # A normal to the grip can be inaccurate when strongly tilted.
    # Require the face at the other side of that normal to agree too.
    diff = signed(close["angle"], phi)
    adjacent = [
        w
        for w in ordered[1:]
        if w["units"] == unit
        and w["support"] >= 6
        and w["units_confidence"] > 0.77
        and w["explicit"] > 0.9
        and not w["number"].isdigit()
        and signed(w["angle"], phi) * diff < 0
        and sl.distance(w["angle"], phi) < 31
        and 13 < sl.distance(w["angle"], close["angle"]) < 43
    ]
    if len(adjacent) != 1:
        return
    return close, adjacent[0]


def evidence(frame, aff, seed, net, duo, glyph, ctx, folder, expired):
    screen = frame.shape[0] * 0.5
    w = round(frame.shape[0] * 0.736)
    pose = (np.array([screen, screen - 0.66 * w]), np.array([0.0, 1.0]), w, 0.0)
    found = rx.geometry(rx.observe(net, frame, pose, expired), w)
    if (
        not found
        or expired()
        or found["support"] < 5
        or found["weight"] < 3.5
        or not 0.16 < found["r"] / w < 0.515
        or sl.norm(found["mid"] - screen) > 0.165 * w
        or any(v["weight"] > 0.68 * found["weight"] for v in found["hubs"][1:])
    ):
        return
    pivot = plane.project(aff, found["mid"])
    if sl.norm(pivot - seed["mid"]) > 0.45 * seed["r"]:
        return
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    pair = rx.compare(duo, gray, found)
    if not pair or expired():
        return
    side = int(np.argmax(pair["votes"]))
    score = float(pair["votes"][side])
    if not side or score < 0.68 or pair["support"][side] < 4:
        return
    phi = sl.angle(found["axis"]) + (180 if side == 2 else 0)
    tip = marked_tip(frame, found, phi)
    if not tip:
        return
    matched = caption_pair(found, phi, tip["angle"])
    if not matched or expired():
        return
    close, adjacent = matched
    radius = found["r"]
    for v in matched:
        if rx.clipped_word(gray, v["xy"], radius):
            return
        local = rx.read_glyph(glyph, gray, v["xy"], radius, 0.0)
        if not local or local["word"] != v["units"] or local["score"] < 0.94 or local["support"] < 6:
            return
        surroundings = rx.shared_mark(ctx, gray, v, radius, 0.0)
        if not surroundings or surroundings["compound"] or surroundings["wide"] > 0.43:
            return
        if v is close:
            verified = rx.secondary_letter(frame, v["xy"], radius, 0.0, folder, expired, v["units"])
            if not verified or verified < 0.93:
                return
            quality = local["score"]
        if expired():
            return
    return dict(
        unit=close["units"],
        xy=plane.project(aff, close["xy"]),
        mid=pivot,
        marker=plane.project(aff, tip["xy"]),
        neighbour=plane.project(aff, adjacent["xy"]),
        pair=round(score, 4),
        contrast=tip["delta"],
        local=quality,
        letter=verified,
        error=round(sl.distance(tip["angle"], close["angle"]), 2),
    )


def fuse(votes, w, shape):
    if len(votes) < 2 or len({v["unit"] for v in votes}) > 1:
        return
    if max(z["pair"] for z in votes) < 0.81:
        return
    if np.median([z["pair"] for z in votes]) < 0.79:
        return
    wh = np.array(shape[1::-1])
    consensus = {}
    for key in ("mid", "marker", "xy", "neighbour"):
        points = np.array([v[key] for v in votes])
        if not np.isfinite(points).all() or np.any(np.minimum(wh - points, points) < 0.05 * w):
            return
        if np.max(np.linalg.norm(points[:, None] - points, axis=-1)) > 0.085 * w:
            return
        consensus[key] = np.median(points, 0)
    pos = consensus["xy"]
    details = dict(
        method="rectified_painted_index",
        views=len(votes),
        visible_marker=(consensus["marker"] / wh).tolist(),
        hub=(consensus["mid"] / wh).tolist(),
        label_center=(pos / wh).tolist(),
        adjacent_same_unit=(consensus["neighbour"] / wh).tolist(),
        opposite_endpoint_checked=True,
        evidence=[
            {k: v[k] for k in ("aspect", "pair", "contrast", "local", "letter", "error")} for v in votes
        ],
    )
    corners = np.r_[pos - 0.075 * w, pos + 0.075 * w]
    return votes[0]["unit"], np.clip(corners / np.tile(wh, 2), 0.0, 1.0).tolist(), details


def review(reader, image, p, pose, g, net):
    from . import field_review as fr

    _, down, w, theta = pose
    expired = reader._over_budget
    if w < 137 or not 0.18 < g["r"] / w < 0.475 or g["r"] < 42 or expired():
        return p
    if g["hubs"][0]["support"] < 2 or g["weight"] < 0.85:
        return p
    origin = plane.baseline(p, image)
    if origin is None:
        return p
    direction = (g["mid"] - origin) / w
    axial = direction @ down
    shear = abs(direction @ sl.orient(down))
    if (
        not 0.55 < axial < 1.52
        or not 0.36 < shear < min(0.96, axial * 0.91)
        or any(h["weight"] > 0.61 * g["weight"] for h in g["hubs"][1:])
    ):
        return p
    folder = reader.root / "models"
    files = [folder / file for file in (rx.PAIRED, rx.GLYPH, rx.CONTEXT)]
    if not all(path.is_file() for path in files):
        return p
    duo, glyph, ctx = (dl.load(file, "cpu") for file in files)
    votes = []
    for scale in (1.0, 1.2, 0.8):
        if expired():
            return p
        img, aff = plane.view(image, g["mid"], w, theta, origin, scale)
        info = evidence(img, aff, g, net, duo, glyph, ctx, folder, expired)
        if info:
            votes.append(dict(info, aspect=scale))
    verdict = fuse(votes, w, image.shape)
    if not verdict or expired():
        return p
    unit, box, proof = verdict
    return fr.publish_unit(p, unit, "rectified_selector_label", box, proof)
