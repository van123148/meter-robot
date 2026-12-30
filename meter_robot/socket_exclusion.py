"""A red lead is not a two-digit red LED. Check the physical terminal bank."""

from . import input_ports as ports, dial_landmarks as dl
from .measurement_units import inspection_result
from .instrument_scene import valid_box, same, location
from .panel_roles import result_pack, valid_input
import numpy as np


def eligible(p):
    if p.get("status") != "multi_display" or not valid_input(p):
        return
    group = p.get("instruments") or []
    if len(group) < 2 or not all(
        q.get("kind") == "digital"
        and valid_input(q)
        and q.get("status") == "candidate"
        and valid_box(q.get("bbox"))
        for q in group
    ):
        return
    large = [q for q in group if valid_box(q.get("screen_bbox")) and valid_box(q.get("primary_row_bbox"))]
    if len(large) != 1:
        return
    lamps = [
        q
        for q in group
        if not q.get("unit")
        and not q.get("screen_bbox")
        and q.get("read_path") == "independent_led_window"
        and q.get("text", "").isdigit()
        and len(q["text"]) <= 3
    ]
    if not lamps:
        return
    return large[0], lamps


def sockets(image, pose, folder, expired):
    bottom, down, w, tilt = pose
    filename = folder / ports.WEIGHT
    if w < 120 or not filename.is_file() or expired():
        return []
    tiles = ports.tiles(image, pose)
    if len(tiles) < 4 or expired():
        return []
    obs = ports.observe(dl.load(filename, "cpu"), tiles)
    if expired():
        return []
    points = ports.clusters(obs, 0.052 * w, False)
    return [
        q
        for q in points
        if q["support"] >= 4
        and q["wire_score"] > 0.81
        and q["heat"] > 0.58
        and 0.029 * w < q["size"][0] < 0.172 * w
        and 0.849 * w < (q["xy"] - bottom) @ down < 2.74 * w
        and abs((q["xy"] - bottom) @ ports.sl.orient(down)) < 0.757 * w
    ]


def verified(image, pose, points, b):
    bottom, down, w, tilt = pose
    wh = np.float64(image.shape[1::-1])
    rect = np.asarray(b) * np.tile(wh, 2)
    center = (rect[:2] + rect[2:]) * 0.5
    size = rect[2:] - rect[:2]
    if min(size) < 0.058 * w or max(size) > 0.46 * w:
        return
    candidates = []
    for p in points:
        pos = p["xy"]
        r = p["size"][0]
        if (
            p["wire"] != "red"
            or p["support"] < 5
            or p["wire_score"] < 0.93
            or np.linalg.norm(center - pos) > 1.34 * r
            or max(size) > 4.1 * r
        ):
            continue
        near = [
            u
            for u in points
            if p is not u
            and abs((u["xy"] - pos) @ down) < 0.217 * w
            and 0.13 * w < np.linalg.norm(u["xy"] - pos) < 1.06 * w
        ]
        if {"open", "black"}.issubset({u["wire"] for u in near}) and ports.color_evidence(image, p):
            candidates.append(dict(connector=(pos / wh).tolist(), views=p["support"], neighbours=len(near)))
    if len(candidates) == 1:
        return candidates[0]


def review(image, p, pool, folder, expired):
    check = eligible(p)
    if not check or expired():
        return p
    main, lamps = check
    if not any(
        same(location(main), v["box"])
        and v["text"] == main["text"]
        and v["agree"]
        and v["present"] > 0.86
        and v["g"][0]["lit"] < 0.31
        and v["support"] >= 12
        for v in pool
    ):
        return p
    pose = ports.sl.pose(image, main)
    if not pose:
        return p
    points = sockets(image, pose, folder, expired)
    if len(points) < 3 or expired():
        return p
    aux = []
    drop = set()
    for q in lamps:
        if any(same(v["box"], q["bbox"]) for v in pool):
            continue
        proof = verified(image, pose, points, q["bbox"])
        if proof:
            drop.add(id(q))
            aux.append(dict(reason="red_input_plug", bbox=q["bbox"], text=q["text"], socket_proof=proof))
    if not drop or expired():
        return p
    chosen = [
        inspection_result(
            dict(
                q,
                review_required=True,
                estimate_only=True,
                optical_only=True,
                measurements=[],
                alarm=None,
                acceptance_passed=False,
            )
        )
        for q in p["instruments"]
        if id(q) not in drop
    ]
    return result_pack(p, chosen, aux)
