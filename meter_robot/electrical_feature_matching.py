"""Register calibrated dial printing and measure the needle on the current photograph."""

import numpy as np
import cv2
import torch
from .electrical_sequence import views
from .electrical_registration import normalized, patch_score, band_shaft
from .sector_ticks import graduated_arc
from .sector_stroke import find_stroke
from .sector_ray import sweep_sector


class LearnedDialRegistration:
    def __init__(self, model_path, data, device, encoder=None):
        self.device = device
        self.net=encoder
        if self.net is None:
            with model_path.open("rb") as weights:
                self.net = torch.jit.load(weights, map_location=device).eval()
        self.data = data
        self.refs = self.data["print"]
        self.bank = []
        self.points = []
        for ref in self.refs:
            pts, desc = self.features(ref)
            self.points.append(pts)
            self.bank.append(torch.nn.functional.pad(desc, (0, 0, 0, 512 - len(pts))))
        self.bank = torch.stack(self.bank)

    @torch.inference_mode()
    def features(self, g):
        image = (
            torch.from_numpy(cv2.resize(g, (448, 448)))
            .to(self.device)
            .float()[None, None]
        )
        points, descriptors = self.net(image)
        return points.cpu().numpy(), descriptors

    def match(self, image, prior, *, regions=None, allow_missing_unit=False):
        data = self.data
        outputs = {}
        for x, y, r, b in (views(image, prior) if regions is None else regions):
            pix = image[y:b, x:r]
            gray = normalized(pix, (400, 400))
            pts, desc = self.features(gray)
            if len(pts) < 8:
                continue
            # Bound the intermediate match matrix on both CPU and embedded GPUs.
            value_batches, index_batches, agreements = [], [], []
            for bank in self.bank.split(6):
                dots = bank @ desc.T
                v, ix = dots.max(2)
                reverse = dots.argmax(1)
                agreements.append(
                    (reverse.gather(1, ix) == torch.arange(512, device=ix.device))
                    & (v > 0.67)
                )
                value_batches.append(v)
                index_batches.append(ix)
            vals = torch.cat(value_batches)
            idx = torch.cat(index_batches)
            agree = torch.cat(agreements)
            rank = (agree * (vals - 0.56)).sum(1).argsort(descending=True)[:10].tolist()
            for i in rank:
                sel = torch.where(agree[i])[0]
                j = idx[i, sel].cpu().numpy()
                if len(j) < 9:
                    continue
                src = self.points[i][sel.cpu().numpy()]
                dst = pts[j]
                H, ins = cv2.findHomography(
                    src, dst, cv2.USAC_MAGSAC, 3.8, maxIters=1500
                )
                if H is None or ins.sum() < 8:
                    continue
                hull = cv2.contourArea(cv2.convexHull(src[ins.ravel() > 0]))
                if hull < 1300:
                    continue
                corners = np.float32([[[0, 0], [399, 0], [399, 399], [0, 399]]])
                quad = cv2.perspectiveTransform(corners, H)[0]
                if (
                    not cv2.isContourConvex(quad)
                    or cv2.contourArea(quad, oriented=True) < 800
                ):
                    continue
                warped = cv2.warpPerspective(
                    gray, H, (400, 400), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
                )
                mask = np.isfinite(data["values"][i])
                marks = data["marks"][i][mask]
                nums = data["numerals"][i][mask]
                ub = data["unit_box"][i]
                unit = patch_score(self.refs[i], warped, ub)
                nv = []
                for a, t in zip(nums, marks):
                    c = a if np.isfinite(a).all() else t
                    hal = (
                        np.array([13, 11])
                        if np.isfinite(a).all()
                        else np.array([19, 18])
                    )
                    nv.append(
                        patch_score(self.refs[i], warped, [*(c - hal), *(c + hal)])
                    )
                median = float(np.median(nv))
                scale_only=(allow_missing_unit and ins.sum()>=16 and median>.64
                            and sum(v>.60 for v in nv)>=3 and max(nv[-2:])>.66)
                if (unit < 0.36 and not scale_only) or median < 0.45 or sum(v > 0.43 for v in nv) < 2:
                    continue
                score = float(
                    (1 + np.log(ins.sum()))
                    * median**2
                    * max(unit,.52 if scale_only else 0.)
                    * min(1.0, hull / 13000) ** 0.25
                )
                item = dict(
                    i=i,
                    quality=score,
                    H=(
                        np.array(
                            [[(r - x) / 400, 0, x], [0, (b - y) / 400, y], [0, 0, 1]]
                        )
                        @ H
                    ).tolist(),
                    n=int(ins.sum()),
                    ink=median,
                    unit=unit,
                )
                if score > outputs.get(i, {}).get("quality", 0):
                    outputs[i] = item
        return sorted(outputs.values(), key=lambda v: -v["quality"])


def measure_shaft(im, d, match):
    H = np.array(match["H"])
    i = match["i"]
    photo = cv2.warpPerspective(
        im, H, (400, 400), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    mask = np.isfinite(d["values"][i])
    vals = d["values"][i][mask]
    marks = d["marks"][i][mask]
    ub = d["unit_box"][i]
    unit = d["units"][i]
    pivot = d["pivot"][i]
    det = d["detailed"][i]
    det = det[np.isfinite(det[:, 0])]
    anchors = np.column_stack((vals, marks / 400))
    l, t, r, b = ub / 400
    poly = np.array([[l, t], [r, t], [r, b], [l, b]])
    if unit == "mA":
        line = find_stroke(photo, anchors, (poly,))
        sweep = sweep_sector(photo, anchors, unit_polygon=poly, allow_estimate=True)
        obs = [line, sweep]
    else:
        obs = [
            band_shaft(photo, marks, vals, pivot),
            find_stroke(photo, anchors, (poly,)),
            sweep_sector(photo, anchors, unit_polygon=poly, allow_estimate=True),
        ]
    out = []
    for j, o in enumerate(obs):
        if not o:
            continue
        tip = np.array(o["tip"]) * 400
        base = np.array(o["base"]) * 400
        u = tip - base
        # Recompute value at crossing of the local, optionally non-linear engraved scale.
        curve = graduated_arc(det[:, 1:], 32)
        vv = np.interp(np.arange(len(curve)) / 32, np.arange(len(det)), det[:, 0])
        side = (curve[:, 0] - base[0]) * u[1] - (curve[:, 1] - base[1]) * u[0]
        hits = np.where(side[1:] * side[:-1] <= 0)[0]
        if len(hits):
            k = min(hits, key=lambda k: np.linalg.norm(curve[k] - tip))
            f = abs(side[k]) / (abs(side[k]) + abs(side[k + 1]) + 1e-7)
            val = vv[k] + f * (vv[k + 1] - vv[k])
        else:
            val = o["value"]
        xy = cv2.perspectiveTransform(np.float32([[base, tip]]), H)[0] / im.shape[1::-1]
        out.append(
            dict(method=j, v=float(val), xy=xy.tolist(), signal=float(o["line_signal"]))
        )
    return dict(
        i=i,
        quality=match["quality"],
        n=match["n"],
        ink=match["ink"],
        us=match["unit"],
        unit=str(unit),
        span=vals[[0, -1]].tolist(),
        out=out,
    )
