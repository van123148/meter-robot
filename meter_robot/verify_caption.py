"""Read two-sided context from the same physical label. Require a complete symbol."""

from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
import io

WEIGHT = "whole_stamp.torchscript"
TAGS = ("?", "V", "A", "(V)", "(A)")


@lru_cache(maxsize=1)
def load(path):
    import torch

    return torch.jit.load(io.BytesIO(path.read_bytes()), map_location="cpu").eval()


def contexts(view, box):
    x, y, l, t = box
    cx = x + 0.5 * (l - 1)
    cy = y + 0.5 * (t - 1)
    for sx, sy in ((1.0, 1.0), (0.87, 0.91), (1.1, 1.13), (1.0, 0.9), (1.12, 1.01)):
        k = (0.84 * t + 0.16 * l) * sy * 85.0 / 46.0 / 36.0
        m = np.float32([[k * sx, 0.0, cx - (98.0 * 84 / 215 - 0.5) * k * sx], [0.0, k, cy - 17.5 * k]])
        yield cv2.warpAffine(
            view, m, (84, 36), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=1
        )


def check(image, d, label, folder, expired, *, verifier=None):
    import torch
    from .unit_badges import patch

    f = Path(folder) / (verifier or WEIGHT)
    if expired() or not f.is_file():
        return
    net = load(f)
    v = patch(image, d)
    if v is None:
        return
    batch = [a for view in v[:2] for a in contexts(view, label["box"])]
    with torch.inference_mode():
        scores = net(torch.from_numpy(np.stack(batch)).float()[:, None, :, :] / 255.0).softmax(-1).numpy()
    tag = TAGS.index(label["token"])
    ok = scores[:, tag]
    agree = np.argmax(scores, 1) == tag
    return dict(
        complete_views=int(agree.sum()),
        whole_score=round(float(np.mean(ok)), 5),
        whole_floor=round(float(np.min(ok)), 5),
        whole_middle=round(float(np.median(ok)), 5),
    )


def locally_visible(view, label):
    # Test adjacent area for parts of other letters such as h in Ah or P in PV.
    # Work at the measured threshold instead of binarizing the entire screen.
    x, y, l, h = label["box"]
    bg = cv2.GaussianBlur(view, (0, 0), 18)
    ink = cv2.subtract(view, bg) if label["polarity"] > 0 else cv2.subtract(bg, view)
    first = float(np.percentile(ink[y : y + h, x : x + l], 92))
    if first < 10:
        return False
    if label["token"].startswith("("):
        return True
    for sign in (1, -1):
        sl = round(0.064 * h)
        if sign < 0:
            x0 = x - round(1.036 * h)
            x1 = x - sl
        else:
            x0 = x + l + sl
            x1 = x + l + round(1.04 * h)
        y0 = max(0, y - round(0.255 * h))
        y1 = y + h + round(0.27 * h)
        v = ink[y0:y1, max(0, x0) : x1]
        if not v.size or v.shape[1] < 0.73 * h:
            return False
        for factor in [0.295, 0.57]:
            mask = np.uint8(v > max(8, first * factor))
            st = cv2.connectedComponentsWithStats(mask)[2]
            for u, t, w, b, n in st[1:]:
                if b < 0.335 * h or n < 0.049 * h * h or w < 0.073 * h:
                    continue
                if b > 1.39 * h and t == 0:
                    continue
                if sign < 0 and u == 0 and w < 0.40 * h:
                    continue
                if sign > 0 and u + w >= v.shape[1] and w < 0.32 * h:
                    continue
                if min(t + b, y + h - y0) - max(t, y - y0) > 0.32 * h:
                    return False
    return True


def bridge(gray, rect):
    """Check for the light counter and dark crossbar in a dark-on-white A.
    When the lower opening is filled, a triangular warning icon is more likely.
    """
    x, y, l, h = rect
    roi = cv2.resize(gray[y : y + h, x : x + l].astype("f"), (42, 42))
    lo, hi = np.percentile(roi, [5.0, 97.0])
    if hi - lo < 21:
        return 0.0
    view = (roi - lo) / (hi - lo)
    middle = np.mean(view[:, 18:24], 1)
    open_bottom = float(np.mean(middle[29:35]))
    cross = float(np.mean(middle[20:25]))
    inner = float(np.max(cv2.blur(middle[:, None], (1, 3))[12:20]))
    peak = float(np.min(middle[7:16]))
    if open_bottom < 0.62:
        return 0.0
    return min(open_bottom - cross, inner - cross, inner - peak)


def letter_shape(gray, label):
    """Measure inner text symmetry and the gap above a bright crossbar.
    Only the inner disc is evaluated in an encircled legend so the rim cannot
    supply a missing stroke. Letter polarity follows the original proposal.
    """
    x, y, w, h = label["box"]
    z = cv2.resize(gray[y : y + h, x : x + w].astype("f"), (56, 56))
    lo, hi = np.percentile(z, [4, 96])
    if hi - lo < 10:
        return
    z = np.clip((z - lo) / (hi - lo), 0, 1)
    if label["polarity"] < 0:
        z = 1.0 - z
    if label["token"].startswith("("):
        # The text is printed with opposite polarity to its circular field.
        z = 1.0 - z
        y, x = np.mgrid[:56, :56]
        win = ((x - 27.5) / 23.0) ** 2 + ((y - 27.5) / 22.5) ** 2 < 1
        weight = np.where(win, z**1.25, 0.0)
    else:
        weight = z**1.25
    mirror = float(abs(weight[:, 5:28] - weight[:, 28:51][:, ::-1]).sum() / max(weight.sum(), 1.0e-6))
    mid = np.convolve(z[:, 23:33].mean(1), np.ones(5) / 5.0, mode="same")
    cross = float(max(mid[23:40]) - min(mid[14:27]))
    return mirror, cross


def corroborate(image, d, label, folder, expired):
    from .unit_badges import patch

    data = patch(image, d)
    if not data or expired():
        return
    flags = [locally_visible(v, label) for v in data[:2]]
    if not all(flags):
        return
    q = check(image, d, label, folder, expired)
    if not q:
        return
    shape = [letter_shape(v, label) for v in data[:2]]
    if not all(shape):
        return
    asymmetry, bar = np.mean(shape, axis=0)
    q.update(asymmetry=round(float(asymmetry), 4), inner_stroke=round(float(bar), 4))
    # A weak classifier vote on a V with an extra lobe may be hiding the prefix
    # of a compound unit. A weak A also needs evidence of its transverse bar.
    if label["token"] == "(V)" and asymmetry > 0.46 and q["whole_score"] < 0.975:
        return
    if label["token"] == "A" and bar < 0.135 and min(q["whole_score"], label["mean"]) < 0.976:
        return
    if label["token"] == "(A)":
        # Arrowheads and triangular caution symbols confuse local classifiers.
        # Require all context views and either a clear counter or very strong OCR.
        a = max(bridge(v, label["box"]) for v in data[:2])
        q["crossbar"] = round(float(a), 4)
        if q["complete_views"] != 10 or q["whole_score"] < 0.94:
            return
        if a < 0.025 and q["whole_score"] < 0.976:
            return
    elif label["token"] == "(V)":
        if q["complete_views"] < 6 or q["whole_score"] < 0.60 or q["whole_floor"] < 0.28:
            return
        if q["whole_score"] < 0.84 and (label["mean"] < 0.9 or label["direction"] > -0.285):
            return
    elif q["complete_views"] < 9 or q["whole_floor"] < 0.60 or q["whole_score"] < 0.84:
        return
    compound = check(image, d, label, folder, expired, verifier="paired_letters.torchscript")
    if not compound or expired():
        return
    # An independent classifier trained with compound units and warning icons
    # as hard negatives. It never chooses an alternative unit.
    if label["token"].startswith("("):
        if (
            compound["complete_views"] < 8
            or compound["whole_floor"] < 0.25
            or compound["whole_score"] < 0.80
        ):
            return
    elif (
        compound["complete_views"] != 10
        or compound["whole_floor"] < 0.65
        or compound["whole_score"] < 0.965
    ):
        return
    if label["token"] == "(A)" and q["crossbar"] < 0.025:
        # Only tolerate an unresolved crossbar if *both* context classifiers
        # independently resolve it. With small symbols a lambda and an A merge.
        if compound["whole_score"] < 0.99 or q["whole_score"] < 0.99:
            return
    q["symbol_check"] = compound
    return q
