"""Read a complete printed SI unit in a small neighbourhood of a measurement row."""

import math
from functools import lru_cache

import cv2
import numpy as np

from .measurement_units import UNIT_QUANTITY

LABELS = (
    "V",
    "mV",
    "µV",
    "kV",
    "A",
    "mA",
    "µA",
    "kA",
    "Ω",
    "kΩ",
    "MΩ",
    "Hz",
    "kHz",
    "MHz",
    "°C",
    "°F",
    "bar",
    "psi",
    "Pa",
    "MPa",
    "kPa",
    "mbar",
    "mF",
    "µF",
    "nF",
    "pF",
    "%",
    "dBm",
    "hPa",
    "kg/cm²",
)
from collections import Counter


@lru_cache(6)
def detector(path, device="cpu"):
    import torch

    with open(path, "rb") as f:
        return torch.jit.freeze(torch.jit.load(f, map_location=device).eval())


def detect(model, frame, scales, expired=lambda: False, device="cpu"):
    import torch
    import torch.nn.functional as F

    h, w = frame.shape[:2]
    with torch.inference_mode():
        for j, s in enumerate(scales):
            if expired():
                return
            sw, sh = np.rint(np.array([w, h]) * s).astype(int)
            if sh > 900 or sw > 1320 or min(sh, sw) < 20:
                continue
            view = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            x = torch.from_numpy(view)[None, None].float().div_(255)
            out = model(x.to(device))[0].cpu()
            heat = out[0].sigmoid()
            points = ((F.max_pool2d(heat[None, None], 5, 1, 2)[0, 0] == heat) & (heat > 0.15)).nonzero()
            if not len(points):
                continue
            yy, xx = points.T
            probs = out[5:, yy, xx].T.softmax(1)
            best, labels = probs.max(1)
            vals = out[:5, yy, xx].T
            for index in torch.argsort(heat[yy, xx] * best, descending=True)[:55].tolist():
                iy = yy[index].item()
                ix = xx[index].item()
                c = heat[iy, ix].item()
                score = best[index].item()
                if score < 0.29 or c * score < 0.12:
                    continue
                u = LABELS[labels[index].item()]
                _, rx, ry, lw, lh = vals[index].numpy()
                cx = (ix + 0.5 + rx) * 4 * w / sw
                cy = (iy + 0.5 + ry) * 4 * h / sh
                rw, rh = np.exp(np.clip([lw, lh], -3, 2)) * 24 * [w / sw, h / sh]
                if cx - rw * 0.41 <= 0 or cy - rh * 0.41 <= 0 or cx + rw * 0.41 >= w or cy + rh * 0.41 >= h:
                    continue
                yield dict(
                    label=u,
                    heat=c,
                    prob=score,
                    cx=float(cx),
                    cy=float(cy),
                    w=float(rw),
                    h=float(rh),
                    level=j,
                )


def window(a, prior, expand=False):
    h, w = a.shape[:2]
    b = prior.get("primary_row_bbox") or prior.get("bbox")
    if b is None or len(b) != 4:
        return
    x, y, e, f = np.array(b) * [w, h, w, h]
    angle = float(prior.get("rotation_deg") or 0.0)
    if expand and abs(angle) < 39:
        from .dmm_rotary_unit import estimate_lcd_tilt_deg

        proposed = estimate_lcd_tilt_deg(a, prior.get("screen_bbox") or b)
        if abs(proposed - angle) < 17 and abs(proposed) > 2.0:
            angle = proposed
    if abs(math.sin(math.radians(angle))) > abs(math.cos(math.radians(angle))):
        dh = e - x
        row = f - y
    else:
        dh = f - y
        row = e - x
    if dh < 10 or row < 0.69 * dh or row / dh > 8 or not math.isfinite(angle):
        return
    if expand:
        ca, sa = sorted(
            [abs(math.cos(math.radians(angle))), abs(math.sin(math.radians(angle)))], reverse=True
        )
        if ca > 0.83:
            newh = (ca * dh - sa * row) / (ca * ca - sa * sa)
            neww = (ca * row - sa * dh) / (ca * ca - sa * sa)
            if newh > 0.26 * dh and neww > 0.58 * row and 1.0 < neww / newh < 7.9:
                dh = max(newh, 0.50 * dh)
                row = neww
    cy = (y + f) / 2
    cx = (x + e) / 2
    iw, ih = map(int, np.ceil([row + (4.1 if expand else 2.5) * dh, (3.9 if expand else 3.45) * dh]))
    mag = min(1.0, 1000 / iw, 500 / ih)
    inv = cv2.getRotationMatrix2D((cx, cy), angle, mag)
    iw, ih = round(iw * mag), round(ih * mag)
    inv[:, 2] += [iw / 2 - cx, ih / 2 - cy]
    im = cv2.warpAffine(a, inv, (iw, ih), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return im, cv2.invertAffineTransform(inv), dh * mag, row * mag


def observations(model, image, p, expired=lambda: False, device="cpu", expand=False):
    win = window(image, p, expand)
    if win is None:
        return []
    im, to_image, ht, ww = win
    h, w = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    eq = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(6, 4)).apply(gray)
    out = []
    for channel, img, scales in [(0, gray, (57, 86, 126, 174)), (1, eq, (64, 97, 142, 191))]:
        if expired():
            return []
        for obs in detect(model, img, [s / ht for s in scales], expired, device):
            x, y, r, b = [obs[k] for k in ("cx", "cy", "w", "h")]
            xx = (x - w / 2) / ht
            yy = (y - h / 2) / ht
            rw, rh = r / ht, b / ht
            edge = (x - (w + ww) / 2) / ht
            left = (x - (w - ww) / 2) / ht
            if not 0.035 < rh < 0.82 or y < 2 or y > h - 2:
                continue
            if abs(yy) < 0.32 and edge < -0.15 and left > 0.13:
                continue
            box = np.array([[x + dx * 0.5 * r, y + dy * 0.5 * b] for dx in (-1, 1) for dy in (-1, 1)])
            points = (box @ to_image[:, :2].T + to_image[:, 2]) / image.shape[1::-1]
            bound = np.clip(np.r_[points.min(0), points.max(0)], 0, 1)
            obs.update(
                channel=channel, offset=xx, dy=yy, edge=edge, left=left, rw=rw, rh=rh, box=bound.tolist()
            )
            out.append(obs)
    return out


def clusters(obs):
    groups = []
    for t in sorted(obs, key=lambda v: -v["prob"] * v["heat"]):
        for g in groups:
            a = g[0]
            if abs(t["cx"] - a["cx"]) < 0.46 * max(t["w"], a["w"]) and abs(t["cy"] - a["cy"]) < 0.44 * max(
                t["h"], a["h"]
            ):
                g.append(t)
                break
        else:
            groups.append([t])
    return groups


def card(plane, x, y, height, pixels=24):
    scale = max(height, 3.0) / pixels
    mat = np.array([[scale, 0, x - 81 * scale], [0, scale, y - 31.5 * scale]])
    return cv2.warpAffine(
        plane,
        mat,
        (144, 64),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


def verify(check, cards, device="cpu"):
    import torch

    if not cards:
        return []
    probs = []
    with torch.inference_mode():
        for j in range(0, len(cards), 48):
            data = torch.from_numpy(np.stack(cards[j : j + 48], 0))[:, None].float().div_(255)
            probs.append(check(data.to(device)).softmax(1).cpu().numpy())
    return np.concatenate(probs, 0)


def proposals(check, image, p, obs, inspect=None, device="cpu", expand=False):
    win = window(image, p, expand)
    if win is None or not obs:
        return []
    im, to_image, ht, ww = win
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    eq = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 4)).apply(g)
    out = []
    cards = []
    for group in clusters(obs):
        if len(out) >= 20:
            break
        best = group[0]
        votes = Counter(q["label"] for q in group)
        score = best["prob"] * best["heat"]
        if score < 0.26 or len(group) < 2:
            continue
        if best["left"] < -0.42 or best["dy"] < -1.18 or abs(best["dy"]) > 1.56:
            continue
        if best["edge"] < -0.22 and abs(best["dy"]) < 0.39:
            continue
        word = votes.most_common(1)[0][0]
        agree = [v for v in group if v["label"] == word]
        x, y, w, h = np.median([[q[k] for k in ("cx", "cy", "w", "h")] for q in agree], 0)
        if h < 4.5:
            continue
        levels = len(({(v["channel"], v["level"]) for v in agree}))
        quality = max(v["prob"] * v["heat"] for v in agree)
        X, Y, R, B = np.asarray(best["box"]) * np.tile(image.shape[1::-1], 2)
        screen = p.get("screen_bbox")
        inpane = None
        if screen is not None:
            l, t, r, b = np.array(screen) * np.tile(image.shape[1::-1], 2)
            inpane = bool(
                l - 0.1 * (R - X) < (X + R) / 2 < r + 0.1 * (R - X)
                and t - 0.15 * (B - Y) < (Y + B) / 2 < b + 0.15 * (B - Y)
            )
        out.append(
            dict(
                label=word,
                votes=dict(votes),
                conf=float(quality),
                support=levels,
                edge=best["edge"],
                left=best["left"],
                dy=best["dy"],
                rh=best["rh"],
                rw=best["rw"],
                box=best["box"],
                in_glass=inpane,
            )
        )
        for layer, pixels in [(g, 23), (g, 29), (eq, 24), (eq, 31)]:
            cards.append(card(layer, x, y, h, pixels))
        if inspect is not None:
            inspect.append((out[-1], cards[-3]))
    if not cards:
        return []
    probs = verify(check, cards, device)
    for ent, ps in zip(out, np.split(probs, len(out))):
        avg = ps.mean(0)
        k = int(np.argmax(avg))
        ent["verify"] = (LABELS + ("-",))[k]
        ent["vc"] = float(avg[k])
        ent["agree"] = int((ps.argmax(1) == k).sum())
        ent["prior_like"] = float(avg[LABELS.index(ent["label"])])
    return out


def credible(q, p):
    """Filter physical associations. Support, complete prefix verification and local proximity are separate."""
    name = q["label"]
    symbol = q["verify"]
    count = q["support"]
    h = q["conf"]
    v = q["vc"]
    dy = q["dy"]
    edge = q["edge"]
    t = UNIT_QUANTITY.get(name)
    if q["in_glass"] is False or t is None or count < 2:
        return False
    if h < 0.42 or q["rh"] < 0.055 or q["rw"] < 0.031:
        return False
    if symbol != name or v < 0.73 or q["agree"] < 2:
        if not (t == "temperature" and count >= 5 and h > 0.89 and q["prior_like"] > 0.10):
            return False
    # A detached prefix can generate two detector peaks at one scale.
    # Only a unanimous verification of the whole printed word can resolve the overlap.
    strong = q["agree"] == 4 and v > 0.95 and h > 0.50 and count >= 4 and symbol == name
    if sum(q["votes"].values()) > (2.3 if strong else 1.72) * count:
        return False
    if not (t == "frequency" and v > 0.98 and count >= 4 and q["agree"] == 4) and any(
        votes >= max(2, 0.34 * count) and other != name and UNIT_QUANTITY.get(other) == t
        for other, votes in q["votes"].items()
    ):
        return False
    if count == 2 and (v < 0.79 or h < 0.62):
        return False
    if t == "pressure" and (v < 0.91 or h < 0.75 or count < 4):
        return False
    pane = q["in_glass"]
    if pane is True:
        # Symbols outside the LCD and port legends cannot describe a number shown in the glass.
        if abs(dy) > 0.84 or dy > 0.695 and q["rh"] < 0.19:
            return False
        if edge > 1.65:
            return False
        if edge < -0.19 and abs(dy) < 0.51:
            return False
        if t in ("current", "voltage"):
            # A cut-off up/down key or AUTO annunciator is not an ampere legend.
            if min(q["box"][:2]) < 0.003 or max(q["box"][2:]) > 0.995:
                return False
            if dy > 0.70 and edge < -0.18:
                return False
            if edge < -0.65 and count < 5:
                return False
            if name in ("A", "V") and q["rw"] > 1.82 * q["rh"]:
                return False
        if dy > 0.3 and q["rh"] < 0.11 and count < 4:
            return False
    else:
        close = abs(dy) < 0.71 and -0.40 < edge < 0.87
        below = (
            0.72 <= dy < 1.55
            and q["rh"] > 0.22
            and h > 0.82
            and v > 0.82
            and count >= 4
            and -0.22 < q["left"]
            and edge < 0.65
        )
        above = (
            -1.02 < dy <= -0.40
            and -0.73 < edge < 0.68
            and h > 0.75
            and (v > 0.77 or t == "temperature" and q["prior_like"] > 0.38)
            and count >= 3
        )
        if not (close or below or above):
            return False
        if t != "temperature" and (count < 3 or h < 0.64 or v < 0.8):
            return False
    return True


def choose(candidates, p):
    good = [q for q in candidates if credible(q, p)]

    def rate(q):
        spatial = math.exp(-abs(q["edge"]) * 0.29 - abs(q["dy"]) * 0.13)
        visual = q["conf"] * (0.50 + 0.50 * q["prior_like"]) * min(1.0, 0.58 + q["support"] * 0.098)
        return spatial * visual

    good.sort(key=lambda q: -rate(q))
    if not good:
        return
    primary = good[0]
    for q in good[1:]:
        if q["label"] != primary["label"] and (
            rate(q) > 0.62 * rate(primary) or UNIT_QUANTITY[q["label"]] == UNIT_QUANTITY[primary["label"]]
        ):
            return
    return primary


def permitted(p):
    return (
        p.get("kind") == "digital"
        and p.get("status") == "candidate"
        and not p.get("unit")
        and not p.get("channels")
        and not p.get("display_state")
        and p.get("value") is not None
        and not p.get("acceptance_passed")
        and not p.get("alarm")
        and not p.get("state")
        and not p.get("quantity")
        and not p.get("observed_unit")
        and (p.get("primary_row_bbox") is not None or p.get("bbox") is not None)
    )


def screen_candidates(model, check, image, p, device="cpu", expired=lambda: False, expand=False):
    obs = observations(model, image, p, expired, device, expand)
    if expired():
        return []
    return proposals(check, image, p, obs, device=device, expand=expand)
