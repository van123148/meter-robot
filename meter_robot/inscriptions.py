"""Read engineering legends directly on the dial face.

Search for a line of printed characters at native resolution. A printed
rating, alarm threshold or manufacturer name is not a range selector.
"""

from pathlib import Path
import cv2
import numpy as np
from . import face_units as fu
from .measurement_units import live_reading, UNIT_QUANTITY

WEIGHT = "inscription.torchscript"
WORDS = (
    "? # kg/cm² kgf/cm² psi mbar bar kPa MPa Pa atm mmHg inHg inH2O mmH2O "
    "lb/in² PRESSURE PER_INCH AMMETER VOLTMETER AMPS VOLTS MILLIAMPERES MILLIVOLTS "
    "MICROAMPERES CURRENT VOLTAGE DC AC A V mA mV kA kV µA µV rpm W Hz °C °F "
    "OIL EXHAUST TIRE TEMP VACUUM mA_LIMIT kA_LIMIT mV_LIMIT V_LIMIT A_LIMIT"
).split()
MEANING = {k: k for k in WORDS if k in UNIT_QUANTITY}
MEANING.update(
    {
        "lb/in²": "psi",
        "PER_INCH": "psi",
        "AMMETER": "A",
        "VOLTMETER": "V",
        "AMPS": "A",
        "VOLTS": "V",
        "MILLIAMPERES": "mA",
        "MILLIVOLTS": "mV",
        "MICROAMPERES": "µA",
    }
)


def allowed(p):
    if not isinstance(p, dict) or p.get("kind") != "pointer" or not live_reading(p):
        return False
    if (
        p.get("status") != "candidate"
        or p.get("multiplier") not in (1, None)
        or not p.get("pivot_xy_normalized")
        or not p.get("tip_xy_normalized")
        or p.get("unit") not in (None, "kg/cm²", "kgf/cm²")
    ):
        return False
    if any(
        p.get(k)
        for k in (
            "channels",
            "instruments",
            "observed_unit",
            "active_terminal",
            "configured_range",
            "active_range",
            "alarm",
            "station_id",
            "scale_selection_uncertain",
            "ambiguous_target",
            "unit_conflict",
            "requested_quantity",
            "requested_quantities",
            "acceptance_passed",
        )
    ):
        return False
    if p.get("unit_evidence") and not (
        p.get("unit_evidence") == "printed_face_and_unit_crops"
        and p.get("unit") in ("kg/cm²", "kgf/cm²")
        and p.get("unit_bbox")
    ):
        return False
    return True


def box(image, p):
    wh = np.array(image.shape[1::-1])
    b = np.asarray(p.get("bbox") or [0.0, 0.0, 1.0, 1.0], float)
    if b.shape != (4,) or not np.isfinite(b).all():
        return
    l, t, r, d = np.rint(np.clip(b, 0.0, 1.0) * np.tile(wh, 2)).astype(int)
    if min(r - l, d - t) < 68:
        return
    size = max(r - l, d - t)
    z = min(1.0, 800.0 / size)
    crop = image[t:d, l:r]
    if z < 1:
        crop = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return grey, np.array([l, t]), z


def joined(gray, expired):
    """Flat-field normalization rejects glare and slow shading without
    distinguishing an illuminated unit from dark ink in advance.
    """
    h, w = gray.shape
    side = min(w, h)
    for a in (0.012, 0.024, 0.048):
        if expired():
            return
        r = max(2, round(side * a * 0.55))
        dot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1, r * 2 + 1))
        for op in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):
            z = cv2.morphologyEx(gray, op, dot)
            scale = np.percentile(z, 99.4)
            if scale < 9:
                continue
            for f in (0.23, 0.50):
                heat = np.uint8(z >= max(7.0, scale * f))
                link = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * r + 1, max(3, (r // 2) * 2 + 1))
                )
                joint = cv2.dilate(heat, link)
                contours = cv2.findContours(joint, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                for cnt in contours:
                    x, y, b, c = cv2.boundingRect(cnt)
                    if (
                        b < max(10, side * 0.021)
                        or c < 5
                        or c > 0.23 * side
                        or b > 0.83 * w
                        or b < c * 0.77
                    ):
                        continue
                    yy, xx = np.nonzero(heat[y : y + c, x : x + b])
                    if len(xx) < 16:
                        continue
                    xy = np.float32(np.c_[xx + x, yy + y])
                    center, dims, deg = cv2.minAreaRect(xy)
                    length, height = dims
                    if deg > 45:
                        deg -= 90
                        length, height = height, length
                    length += 1.0
                    height += 1.0
                    if (
                        abs(deg) > 36
                        or not 1.0 < length / height < 10.8
                        or not max(4, side * 0.009) <= height < 0.121 * side
                        or not 1.5 * r <= height <= 6.8 * r
                    ):
                        continue
                    center = np.array(center)
                    if np.max(abs(center / [w, h] - 0.5)) > 0.475:
                        continue
                    fill = len(xx) / (length * height)
                    if not 0.104 <= fill <= 0.62:
                        continue
                    angle = np.deg2rad(deg)
                    direction = np.array([np.cos(angle), np.sin(angle)])
                    u = length * direction
                    v = height * np.array([-direction[1], direction[0]])
                    hist = np.histogram(
                        (xy - center) @ direction, bins=10, range=(-length * 0.5, length * 0.5)
                    )[0]
                    if np.count_nonzero(hist >= max(1, 0.06 * height)) < 7:
                        continue
                    score = 1.0 / (
                        1.0 + abs(fill - 0.284) * 3.0 + abs(deg) * 0.007 + abs(height / r - 3.0) * 0.048
                    )
                    yield center, np.array([u, v]), score


def proposals(image, p, expired=lambda: False, cap=72):
    zone = box(image, p)
    if not zone:
        return []
    gray, offset, z = zone
    wh = np.array(gray.shape[::-1])
    base = np.asarray(p["pivot_xy_normalized"]) * image.shape[1::-1]
    pivot = (base - offset) * z
    options = [*joined(gray, expired), *letter_lines(gray, expired)]
    out = []
    for xy, axes, score in sorted(options, key=lambda item: -item[2]):
        if expired():
            return []
        lens = np.linalg.norm(axes, axis=1)
        if np.max(abs(xy - pivot) / wh) > 0.64:
            continue
        radius = lens[1]
        old = next(
            (
                v
                for v in out
                if np.linalg.norm(xy - v["pos"]) < 0.31 * radius
                and np.max(abs(v["lens"] / lens - 1)) < 0.39
                and np.linalg.norm(axes[0] / lens[0] - v["direction"]) < 0.19
            ),
            None,
        )
        if old is not None:
            old["occurrences"] += 1
        else:
            aspect = lens[0] / lens[1]
            out.append(
                dict(
                    pos=xy,
                    lens=lens,
                    xy=xy / z + offset,
                    axes=axes / z,
                    occurrences=1,
                    direction=axes[0] / lens[0],
                    score=score + min(2.9, aspect) * 0.07 - 0.35 * np.linalg.norm((xy - pivot) / wh),
                )
            )
    out.sort(key=lambda v: -(v["score"] + 0.098 * min(v["occurrences"], 5)))
    return [dict(xy=q["xy"], axes=q["axes"], occurrences=q["occurrences"]) for q in out[:cap]]


def read(image, tags, folder, expired):
    return fu.words(image, tags, folder, expired, WORDS, WEIGHT, MEANING)


def letter_lines(gray, expired):
    """Link variable-width characters along a baseline, tolerating a gap
    before a suffix. Preserve the prefix in a cased symbol like mA.
    """
    h, w = gray.shape
    side = min(w, h)
    for z in (max(5, side * 0.014), max(8, side * 0.035)):
        if expired():
            return
        low = cv2.GaussianBlur(gray, (0, 0), z * 0.66)
        for sign in (-1, 1):
            dep = (gray.astype(np.int16) - low) * sign
            threshold = max(6, 0.32 * np.percentile(dep, 99.65))
            for t in (threshold, max(4, threshold * 0.48)):
                mask = np.uint8(dep > t)
                _, ids, stats, ctr = cv2.connectedComponentsWithStats(mask)
                x, y, b, v, a = stats.T
                chosen = np.flatnonzero(
                    (v >= max(4, side * 0.008))
                    & (v <= side * 0.09)
                    & (b >= 1)
                    & (b < v * 2.9)
                    & (a > 0.07 * b * v)
                    & (a > 3)
                    & (x > 0)
                    & (x + b < w)
                    & (y > 0)
                    & (y + v < h)
                )
                if len(chosen) < 2:
                    continue
                if len(chosen) > 320:
                    chosen = chosen[np.argsort(a[chosen])[-320:]]
                chosen = chosen[np.argsort(x[chosen])]
                cx = x[chosen] + 0.5 * b[chosen]
                cy = y[chosen] + 0.5 * v[chosen]
                ht = v[chosen]
                wd = b[chosen]
                xx = cx[None, :] - cx[:, None]
                sep = xx - 0.5 * (wd[None, :] + wd[:, None])
                hh = 0.5 * (ht[None, :] + ht[:, None])
                dy = cy[None, :] - cy[:, None]
                ok = (
                    (xx > 0)
                    & (sep >= -0.3 * hh)
                    & (sep < 0.78 * hh)
                    & (abs(dy) < 0.50 * xx + 0.28 * hh)
                    & (ht[:, None] > 0.51 * ht[None, :])
                    & (ht[None, :] > 0.51 * ht[:, None])
                )
                link = np.argmin(np.where(ok, sep / hh + 0.84 * abs(dy) / hh, 20.0), axis=1)
                link[~ok.any(1)] = -1
                starts = set(range(len(link))) - set(link)
                for j in starts:
                    if link[j] < 0:
                        continue
                    seq = [j]
                    while link[seq[-1]] >= 0 and len(seq) < 17:
                        new = int(link[seq[-1]])
                        if len(seq) > 1:
                            slope = (cy[seq[-1]] - cy[j]) / (cx[seq[-1]] - cx[j])
                            if abs(cy[new] - cy[j] - (cx[new] - cx[j]) * slope) > 0.68 * ht[j]:
                                break
                        seq.append(new)
                    count = len(seq)
                    if count < 2:
                        continue
                    parts = [seq]
                    for j1 in range(1, count):
                        left, right = seq[j1 - 1 : j1 + 1]
                        if sep[left, right] > 0.285 * hh[left, right] and count > 4:
                            if j1 >= 3:
                                parts.append(seq[:j1])
                            if count - j1 >= 3:
                                parts.append(seq[j1:])
                    for row in parts:
                        sz = len(row)
                        if sz < 2:
                            continue
                        x0 = cx[row].mean()
                        y0 = cy[row].mean()
                        coeff = (cx[row] - x0) @ (cy[row] - y0) / max(1, np.sum((cx[row] - x0) ** 2))
                        angle = np.arctan(coeff)
                        if abs(angle) > 0.56:
                            continue
                        line = np.array([np.cos(angle), np.sin(angle)])
                        down = np.array([-line[1], line[0]])
                        spread = np.column_stack((cx[row] - x0, cy[row] - y0))
                        offset = spread @ down
                        depth = ht[row] * line[0]
                        if np.ptp(offset) > 0.7 * np.mean(depth):
                            continue
                        length_axis = spread @ line
                        widths = wd[row] * line[0]
                        l = min(length_axis - 0.5 * widths)
                        r = max(length_axis + 0.5 * widths)
                        lo = np.percentile(offset - 0.5 * depth, 10)
                        hi = np.percentile(offset + 0.5 * depth, 90)
                        length = r - l
                        height = hi - lo
                        if not (1.15 < length / height < 10.9 and length <= 0.78 * w and length >= 10):
                            continue
                        xy = np.array([x0, y0]) + 0.5 * (l + r) * line + 0.5 * (lo + hi) * down
                        if np.max(abs(xy / [w, h] - 0.5)) > 0.46:
                            continue
                        score = 0.61 + min(8, sz) * 0.042 - 0.21 * np.std(offset) / height
                        yield xy, np.array([length * line, height * down]), float(score)


def local_words(image, p, folder, expired):
    """Independent word spotters should agree near the observed pointer."""
    tags = proposals(image, p, expired)
    if not tags or expired():
        return []
    wh = np.asarray(image.shape[1::-1])
    bbox = np.asarray(p.get("bbox") or [0.0, 0.0, 1.0, 1.0])
    size = (bbox[2:] - bbox[:2]) * wh
    base = np.asarray(p["pivot_xy_normalized"]) * wh
    point = np.asarray(p["tip_xy_normalized"]) * wh
    if np.linalg.norm(base - point) < 12:
        return []
    labels = read(image, tags, folder, expired)
    visible = []
    for tag, x in zip(tags, labels):
        if not x or x["hits"] < 5 or x["score"] < 0.44 or x["word"] in ("?", "#"):
            continue
        offset = np.abs(tag["xy"] - base) / size
        if np.max(offset) > 0.56:
            continue
        a, b = np.linalg.norm(tag["axes"], axis=1)
        visible.append((tag, x, a / b, offset))
    return visible


def same_print(prior, now):
    """A proposed spelling correction must refer to the same printed line."""
    try:
        a, b = np.asarray(prior, float), np.asarray(now, float)
    except (TypeError, ValueError):
        return False
    if a.shape != (4,) or b.shape != (4,) or not np.isfinite([a, b]).all():
        return False
    if np.any(a < 0) or np.any(a > 1):
        return False
    size = np.stack((a[2:] - a[:2], b[2:] - b[:2]))
    if np.any(size <= 0):
        return False
    overlap = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    return bool(np.all(overlap >= 0.62 * size.min(0)) and np.all(size.max(0) < 2.25 * size.min(0)))


def pounds_caption(image, p, folder, expired, visible):
    """Verify a PRESSURE title and lb/in² directly below it.

    The older face recognizer can confirm the title but has no lb/in²
    class. Neither PRESSURE alone nor 'per square inch' identifies psi.
    """
    if p.get("unit") or p.get("quantity") not in (None, "pressure"):
        return
    lines = [
        (a, x)
        for a, x, ratio, offset in visible
        if x["hits"] >= 7 and x["score"] >= 0.975 and max(offset) < 0.33 and 1.45 < ratio < 8.3
    ]
    if any(
        x.get("unit") not in (None, "psi") and UNIT_QUANTITY.get(x.get("unit")) == "pressure"
        for _, x in lines
    ):
        return
    contexts = []
    for a, x in lines:
        if x["word"] != "PRESSURE" or a["occurrences"] < 2:
            continue
        width, height = np.linalg.norm(a["axes"], axis=1)
        along, down = a["axes"] / np.array([width, height])[:, None]
        for b, y in lines:
            if y["word"] != "lb/in²":
                continue
            w, h = np.linalg.norm(b["axes"], axis=1)
            gap = b["xy"] - a["xy"]
            if not (
                0.47 < w / width < 1.42
                and 0.57 < h / height < 2.2
                and b["axes"][0] @ along > 0.97 * w
                and abs(gap @ along) < 0.2 * width
                and 0.78 < gap @ down / (0.5 * (height + h)) < 2.25
            ):
                continue
            contexts.append((a, x, b, y))
    if not contexts or expired():
        return
    checks = fu.words(image, [a for a, *_ in contexts], folder, expired)
    for (a, x, b, y), z in zip(contexts, checks):
        if not z or z["word"] != "PRESSURE" or z["hits"] < 7 or z["score"] < 0.94:
            continue
        return (
            "psi",
            b,
            dict(
                word=y["word"],
                recognition=y,
                title=x,
                title_verification=z,
                title_bbox=fu.bbox(image.shape[1::-1], a),
            ),
        )


def dominant(image, p, folder, expired, visible):
    big = {"kg/cm²", "kgf/cm²"}
    words = {"AMMETER", "VOLTMETER", "MILLIVOLTS", "MILLIAMPERES", "MICROAMPERES", "AMPS", "VOLTS"}
    tests = []
    for tag, x, ratio, offset in visible:
        text = x["word"]
        if x["hits"] < 7 or tag["occurrences"] < 2 or x["runner"] > 0.135:
            continue
        if text in words:
            if x["score"] < 0.78 or not 2.35 < ratio < 10.6 or max(offset) > 0.39:
                continue
        elif text in big:
            if x["score"] < 0.94 or not 2.3 < ratio < 7.9 or max(offset) > 0.33:
                continue
        elif UNIT_QUANTITY.get(x.get("unit")) == "pressure":
            if x["score"] < 0.966 or max(offset) > 0.33 or x["word"] in ("Pa", "PER_INCH"):
                continue
            if not 1.21 < ratio < 5.85:
                continue
        else:
            continue
        if p.get("unit") and text not in big:
            continue
        tests.append((tag, x))
    if not tests or expired():
        return
    checks = fu.words(image, [t for t, x in tests], folder, expired)
    results = []
    for (tag, x), z in zip(tests, checks):
        if not z or z["unit"] != x["unit"] or z["score"] < 0.90 or z["hits"] < 7:
            continue
        text = x["word"]
        # A transfer to A/V requires the full word and no competing metric
        # prefix. An isolated 'A' on an identification plate is insufficient.
        if text in words:
            if z["word"] != text or tag["occurrences"] < 3:
                continue
            if any(
                c["word"] in ("mA_LIMIT", "mV_LIMIT", "kA_LIMIT", "µA", "µV", "mA", "mV", "kA", "kV")
                and c["score"] > 0.84
                for g, c, ratio, ofs in visible
            ):
                continue
        u = x["unit"]
        if p.get("quantity") not in (None, UNIT_QUANTITY[u]):
            continue
        if p.get("unit") in big:
            if p.get("unit") == u:
                return
            if x["score"] < 0.98 or z["score"] < 0.953 or tag["occurrences"] < 3:
                continue
            if p.get("unit_bbox") is not None and not same_print(
                p["unit_bbox"], fu.bbox(image.shape[1::-1], tag)
            ):
                continue
        results.append(
            (
                u,
                tag,
                dict(
                    word=text, models=2, occurrences=tag["occurrences"], recognition=x, verification=z
                ),
            )
        )
    if not results or len({r[0] for r in results}) > 1:
        return
    return max(results, key=lambda rec: rec[2]["recognition"]["score"])


def associate(image, p, folder, expired):
    from . import field_review as fr

    if not allowed(p) or expired() or not (Path(folder) / WEIGHT).is_file():
        return p
    visible = local_words(image, p, folder, expired)
    if not visible or expired():
        return p
    selected = dominant(image, p, folder, expired, visible) or pounds_caption(
        image, p, folder, expired, visible
    )
    if not selected or expired():
        return p
    u, tag, checks = selected
    if p.get("unit") == u:
        return p
    prior = p
    if p.get("unit"):
        checks.update(previous_unit=p["unit"], previous_evidence=p.get("unit_evidence"))
        prior = {
            k: v
            for k, v in p.items()
            if k
            not in (
                "unit",
                "unit_source",
                "quantity",
                "measurements",
                "printed_unit",
                "unit_evidence",
                "unit_bbox",
                "unit_checks",
            )
        }
    return fr.publish_unit(
        prior, u, "independent_dial_inscription", fu.bbox(image.shape[1::-1], tag), checks
    )


def review(reader, image, p):
    if not allowed(p) or reader._over_budget() or getattr(reader, "target_quantity", None) is not None:
        return p
    return associate(image, p, reader.root / "models", reader._over_budget)
