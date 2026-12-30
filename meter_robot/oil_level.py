"""Zero-shot industrial oil-level sight-glass & level-gauge reader.

Uses multi-channel 1D piecewise-constant step-change detection (CIE L*, a*, b*,
HSV S, reflex horizontal texture) combined with:
1. Step-vs-linear-ramp discrimination (rejects smooth illumination gradients on dry/empty tubes),
2. Local meniscus sharpness verification (local step within ±6% height vs global step & median slope),
3. Chroma-channel dominance when colored/amber/red oil is present (resists background wall edges).
"""
from pathlib import Path
import cv2
import numpy as np


def _find_vertical_tube_xbounds(image):
    """Locate the interior horizontal span [x1, x2] of a vertical sight-glass column."""
    h, w = image.shape[:2]
    if w <= 0.65 * h:
        return int(round(0.20 * w)), max(int(round(0.20 * w)) + 4, int(round(0.80 * w)))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    col_edge = gx[int(0.12 * h):int(0.88 * h), :].mean(axis=0)
    col_edge = cv2.GaussianBlur(col_edge.reshape(1, -1), (1, 5), 1.0).ravel()
    best = None
    for frac_w in (0.16, 0.24, 0.34, 0.44):
        half = max(3, int(round(0.5 * frac_w * w)))
        for cx in range(max(half + 2, int(0.24 * w)), min(w - half - 2, int(0.76 * w)), max(1, w // 60)):
            left_e = float(col_edge[max(0, cx - half - 2):cx - half + 3].max())
            right_e = float(col_edge[cx + half - 2:min(w, cx + half + 3)].max())
            inner_e = float(col_edge[cx - half // 2:cx + half // 2 + 1].mean())
            center_bonus = 1.0 - 0.35 * abs(cx - 0.5 * w) / (0.5 * w)
            score = (min(left_e, right_e) - 0.4 * inner_e) * center_bonus
            if best is None or score > best[0]:
                best = (score, cx - int(0.72 * half), cx + int(0.72 * half))
    if best is not None and best[2] - best[1] >= 6:
        return max(0, best[1]), min(w, best[2])
    return int(round(0.30 * w)), max(int(round(0.30 * w)) + 4, int(round(0.70 * w)))


def _channel_step_scores(sig, y_min, y_max):
    """Evaluate 1D piecewise-constant 2-step R^2 and step-vs-linear-ramp advantage."""
    H = len(sig)
    x = np.asarray(sig, dtype=np.float64)
    p1 = np.zeros(H + 1, dtype=np.float64)
    p2 = np.zeros(H + 1, dtype=np.float64)
    p1[1:] = np.cumsum(x)
    p2[1:] = np.cumsum(x * x)
    tot_var = max(1e-9, p2[H] - (p1[H] * p1[H]) / H)

    # Linear ramp baseline SSE (smooth shading has high 2-step R^2 ~ 0.75, but linear fit beats step!)
    idx = np.arange(H, dtype=np.float64)
    slope, intercept = np.polyfit(idx, x, 1)
    sse_lin = float(np.sum((x - (slope * idx + intercept)) ** 2))

    r2_curve = np.zeros(H, dtype=np.float64)
    win = max(3, int(round(0.06 * H)))
    for y in range(y_min, y_max + 1):
        nt, nb = y, H - y
        if nt < 4 or nb < 4:
            continue
        t1, t2 = p1[y], p2[y]
        b1, b2 = p1[H] - t1, p2[H] - t2
        sse = max(0.0, t2 - (t1 * t1) / nt) + max(0.0, b2 - (b1 * b1) / nb)
        r2 = max(0.0, 1.0 - sse / tot_var)
        # Local step sharpness bonus: genuine liquid meniscus changes sharply right at y
        top_loc = float(np.mean(x[max(0, y - win):y]))
        bot_loc = float(np.mean(x[y:min(H, y + win)]))
        glob_jump = abs((b1 / nb) - (t1 / nt))
        loc_jump = abs(bot_loc - top_loc)
        sharp = min(1.0, loc_jump / max(glob_jump, 1e-6))
        # Penalize if local jump reverses global direction
        if ((b1 / nb) - (t1 / nt)) * (bot_loc - top_loc) <= 0:
            sharp = 0.0
        r2_curve[y] = r2 * (0.45 + 0.55 * sharp)

    best_y = int(y_min + np.argmax(r2_curve[y_min:y_max + 1]))
    nt, nb = best_y, H - best_y
    t1, t2 = p1[best_y], p2[best_y]
    b1, b2 = p1[H] - t1, p2[H] - t2
    sse_best = max(0.0, t2 - (t1 * t1) / nt) + max(0.0, b2 - (b1 * b1) / nb)
    r2_raw = max(0.0, 1.0 - sse_best / tot_var)
    top_loc = float(np.mean(x[max(0, best_y - win):best_y]))
    bot_loc = float(np.mean(x[best_y:min(H, best_y + win)]))
    glob_jump = abs((b1 / nb) - (t1 / nt))
    loc_jump = abs(bot_loc - top_loc)
    sharpness = loc_jump / max(glob_jump, 1e-6)
    lin_ratio = sse_best / max(sse_lin, 1e-9)  # < 1.0 means step fits BETTER than a smooth linear ramp
    return r2_curve, best_y, r2_raw, sharpness, lin_ratio, (b1 / nb) - (t1 / nt)


def analyze_oil_sight_glass(image, *, low_pct=20.0, high_pct=85.0):
    """Detect meniscus level (0..100%) and low/normal/high state in an industrial sight glass."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 24:
        return {
            "kind": "oil_level",
            "instrument_type": "oil_level_gauge",
            "subtype": "sight_glass",
            "status": "unreadable",
            "value": None,
            "unit": None,
            "state": None,
            "confidence": 0.0,
            "reason": "invalid_image",
            "read_path": "oil_sight_glass_step",
            "alarm": None,
            "acceptance_passed": False,
        }

    h, w = image.shape[:2]
    x1, x2 = _find_vertical_tube_xbounds(image)
    y_top = max(2, int(round(0.06 * h)))
    y_bot = min(h - 2, int(round(0.94 * h)))
    if y_bot - y_top < 20 or x2 - x1 < 4:
        return {
            "kind": "oil_level",
            "instrument_type": "oil_level_gauge",
            "subtype": "sight_glass",
            "status": "unreadable",
            "value": None,
            "unit": None,
            "state": None,
            "confidence": 0.0,
            "reason": "tube_region_too_small",
            "read_path": "oil_sight_glass_step",
            "alarm": None,
            "acceptance_passed": False,
        }

    strip = image[y_top:y_bot, x1:x2]
    sh = strip.shape[0]
    lab = cv2.cvtColor(strip, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tex = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))

    # For colored oil/dye inside a narrow tube within a wider housing, p80 of chroma/S across width
    # tracks the liquid even when the tube is slightly tilted inside the strip!
    raw_ch = np.stack([
        np.median(lab[:, :, 0], axis=1),              # 0: L* luminance
        np.percentile(lab[:, :, 1], 75, axis=1),      # 1: a* red chroma
        np.percentile(lab[:, :, 2], 75, axis=1),      # 2: b* amber/yellow chroma
        np.percentile(hsv[:, :, 1], 75, axis=1),      # 3: HSV saturation (tracks colored oil/blue/red fluid)
        np.median(tex, axis=1),                       # 4: horizontal reflex texture
    ], axis=0)

    k = max(3, int(round(sh * 0.02)) | 1)
    smooth = np.stack([
        cv2.GaussianBlur(raw_ch[c].reshape(-1, 1), (1, k), 0).ravel()
        for c in range(raw_ch.shape[0])
    ], axis=0)

    y_min = max(4, int(round(0.05 * sh)))
    y_max = min(sh - 5, int(round(0.95 * sh)))
    min_jumps = np.array([11.0, 6.5, 6.5, 18.0, 5.5], dtype=np.float64)
    # Physical polarity expectation: liquid at bottom generally has HIGHER saturation (S_bot > S_top),
    # DARKER luminance (L_bot < L_top, unless pale/clear fluid against dark background), or distinct chroma.

    curves = []
    meta = []
    for c in range(5):
        curve, by, r2_raw, sharp, lin_r, delta = _channel_step_scores(smooth[c], y_min, y_max)
        curves.append(curve)
        meta.append((by, r2_raw, sharp, lin_r, delta))

    # Check if strong colored fluid signal exists in chroma/saturation channels (1=a*, 2=b*, 3=S)
    chroma_valid = []
    for c in (1, 2, 3):
        by, r2_raw, sharp, lin_r, delta = meta[c]
        if c == 3 and delta < min_jumps[3]:
            continue
        if abs(delta) >= min_jumps[c] and r2_raw >= 0.50 and sharp >= 0.48 and (lin_r <= 1.15 or (r2_raw >= 0.55 and abs(delta) >= 40.0)):
            chroma_valid.append((c, by, r2_raw, sharp, lin_r, delta))

    if chroma_valid:
        combined = np.zeros(sh, dtype=np.float64)
        wsum = 0.0
        for c, _, r2_raw, sharp, _, _ in chroma_valid:
            w_c = r2_raw * (0.5 + 0.5 * sharp)
            combined += w_c * curves[c]
            wsum += w_c
        combined /= max(wsum, 1e-9)
        best_y = int(y_min + np.argmax(combined[y_min:y_max + 1]))
        primary_c = max(chroma_valid, key=lambda t: t[2] * t[3])[0]
        _, best_r2, best_sharp, best_lin, _ = meta[primary_c]
        mode = "colored_fluid_chroma"
    else:
        c0_by, c0_r2, c0_sharp, c0_lin, c0_delta = meta[0]
        c4_by, c4_r2, c4_sharp, c4_lin, c4_delta = meta[4]
        # Reject periodic empty reflex-glass stripes where BOTH top and bottom have high vertical ripple
        def _is_periodic_dry_reflex(sig_l, split_y):
            t_osc = float(np.mean(np.abs(np.diff(sig_l[:split_y]))))
            b_osc = float(np.mean(np.abs(np.diff(sig_l[split_y:]))))
            return min(t_osc, b_osc) >= 2.2 and abs(c0_delta) < 60.0

        valid_lum = (
            (
                (abs(c0_delta) >= min_jumps[0] and c0_r2 >= 0.48 and c0_sharp >= 0.52
                 and (c0_lin <= 0.96 or (c0_r2 >= 0.65 and abs(c0_delta) >= 45.0)))
                or (abs(c0_delta) >= 6.5 and c0_r2 >= 0.58 and c0_sharp >= 0.65 and c0_lin <= 0.80)
            )
            and not _is_periodic_dry_reflex(raw_ch[0], c0_by)
        )
        valid_tex = (
            abs(c4_delta) >= min_jumps[4]
            and c4_r2 >= 0.56
            and c4_sharp >= 0.55
            and c4_lin <= 0.92
            and not _is_periodic_dry_reflex(raw_ch[0], c4_by)
        )
        # Dedicated reflex-glass boiler sight-glass meniscus detector:
        # On striped reflex glasses (periodic high-ripple chevrons where 1D luminance R^2 fails),
        # a genuine liquid meniscus forms an isolated, razor-sharp horizontal edge ring (|Gy| >> |Gx|)
        # spanning >= 60% of the tube bore with peak/p75 >= 4.5 (dry/uniform reflex glasses stay <= 3.1).
        reflex_hit = None
        if not valid_lum and not valid_tex and _is_periodic_dry_reflex(raw_ch[0], c0_by):
            bore = gray[:, int(0.32 * strip.shape[1]):max(int(0.32 * strip.shape[1]) + 4, int(0.68 * strip.shape[1]))]
            if bore.shape[1] >= 4 and bore.shape[0] >= 32:
                b_gx = np.abs(cv2.Sobel(bore, cv2.CV_32F, 1, 0, ksize=3))
                b_gy = np.abs(cv2.Sobel(bore, cv2.CV_32F, 0, 1, ksize=3))
                r_gy = np.median(b_gy, axis=1)
                r_gx = np.median(b_gx, axis=1)
                r_horiz = np.maximum(0.0, r_gy - 0.65 * r_gx)
                lo_rf, hi_rf = int(0.10 * sh), int(0.90 * sh)
                if hi_rf > lo_rf + 8:
                    pk_y = lo_rf + int(np.argmax(r_horiz[lo_rf:hi_rf]))
                    pk_v = float(r_horiz[pk_y])
                    med_v = max(1.0, float(np.median(r_horiz[lo_rf:hi_rf])))
                    gy_p75_r = float(r_gy[pk_y]) / max(1.0, float(np.percentile(r_gy[lo_rf:hi_rf], 75)))
                    band_gy = b_gy[max(0, pk_y - 2):min(sh, pk_y + 3), :].max(axis=0)
                    span_frac = float((band_gy > max(35.0, 2.2 * float(np.median(b_gy)))).mean())
                    if pk_v >= 45.0 and (pk_v / med_v) >= 25.0 and gy_p75_r >= 4.5 and span_frac >= 0.60:
                        reflex_hit = (pk_y, gy_p75_r, span_frac)

        if not valid_lum and not valid_tex and reflex_hit is None:
            return {
                "kind": "oil_level",
                "instrument_type": "oil_level_gauge",
                "subtype": "sight_glass",
                "status": "unreadable",
                "value": None,
                "unit": None,
                "state": None,
                "confidence": round(float(max(c0_r2, c4_r2)) * 0.4, 4),
                "reason": "no_sharp_meniscus_step",
                "oil_evidence": {
                    "L_r2": round(float(c0_r2), 3), "L_sharp": round(float(c0_sharp), 3), "L_lin_ratio": round(float(c0_lin), 3), "L_delta": round(float(c0_delta), 1),
                    "S_r2": round(float(meta[3][1]), 3), "S_sharp": round(float(meta[3][2]), 3), "S_delta": round(float(meta[3][4]), 1),
                },
                "bbox": [round(x1 / w, 4), round(y_top / h, 4), round(x2 / w, 4), round(y_bot / h, 4)],
                "read_path": "oil_sight_glass_step",
                "alarm": None,
                "acceptance_passed": False,
            }
        if reflex_hit is not None:
            best_y, gy_p75_r, span_frac = reflex_hit
            best_r2 = min(0.95, 0.45 + 0.08 * min(6.0, gy_p75_r))
            best_sharp = min(1.0, span_frac)
            best_lin = 0.0
            mode = "reflex_stripe_meniscus_ring"
        elif valid_lum and valid_tex and abs(c0_by - c4_by) <= 0.12 * sh:
            combined = 0.65 * curves[0] + 0.35 * curves[4]
            best_y = int(y_min + np.argmax(combined[y_min:y_max + 1]))
            best_r2, best_sharp, best_lin = max(c0_r2, c4_r2), max(c0_sharp, c4_sharp), min(c0_lin, c4_lin)
            mode = "luminance_and_reflex"
        elif valid_lum:
            best_y, best_r2, best_sharp, best_lin = c0_by, c0_r2, c0_sharp, c0_lin
            mode = "luminance_step"
        else:
            best_y, best_r2, best_sharp, best_lin = c4_by, c4_r2, c4_sharp, c4_lin
            mode = "reflex_texture_step"

    # Sub-row refinement around best_y using 1D gradient peak of active channels
    if mode == "reflex_stripe_meniscus_ring":
        meniscus_y_strip = float(best_y)
    else:
        win = max(2, int(round(0.035 * sh)))
        lo_r, hi_r = max(1, best_y - win), min(sh - 2, best_y + win)
        active_ids = [t[0] for t in chroma_valid] if chroma_valid else [0]
        grad_1d = np.zeros(sh, dtype=np.float64)
        for c in active_ids:
            sig = smooth[c].astype(np.float64)
            grad_1d += np.abs(np.gradient(sig)) / max(float(np.std(sig)), 1e-6)
        refined_y = lo_r + int(np.argmax(grad_1d[lo_r:hi_r + 1]))
        meniscus_y_strip = 0.6 * float(best_y) + 0.4 * float(refined_y)
    fill_pct = float(np.clip(100.0 * (sh - meniscus_y_strip) / max(1.0, float(sh)), 0.0, 100.0))

    if fill_pct < float(low_pct):
        state = "low"
    elif fill_pct > float(high_pct):
        state = "high"
    else:
        state = "normal"

    meniscus_y_norm = (y_top + meniscus_y_strip) / float(h)
    conf = min(0.96, 0.50 + 0.30 * float(best_r2) + 0.20 * min(1.0, float(best_sharp)))
    return {
        "kind": "oil_level",
        "instrument_type": "oil_level_gauge",
        "subtype": "sight_glass",
        "status": "candidate",
        "value": round(fill_pct, 1),
        "unit": "%",
        "state": state,
        "confidence": round(conf, 4),
        "meniscus_y_normalized": round(meniscus_y_norm, 4),
        "bbox": [round(x1 / w, 4), round(y_top / h, 4), round(x2 / w, 4), round(y_bot / h, 4)],
        "read_path": "oil_sight_glass_step",
        "oil_evidence": {
            "mode": mode,
            "step_r2": round(float(best_r2), 4),
            "sharpness": round(float(best_sharp), 3),
            "linear_ratio": round(float(best_lin), 3),
            "low_threshold_pct": float(low_pct),
            "high_threshold_pct": float(high_pct),
        },
        "alarm": None,
        "acceptance_passed": False,
    }


class OilLevelReader:
    """Industrial oil-level sight glass and dial oil-level gauge reader."""

    def __init__(self, root=None, gpu=False, subtype="sight_glass", low_pct=20.0, high_pct=85.0):
        self.root = Path(root or Path(__file__).resolve().parents[1])
        self.gpu = bool(gpu)
        self.subtype = subtype
        self.low_pct = float(low_pct)
        self.high_pct = float(high_pct)

    def read_frame(self, image, kind="oil_level"):
        if self.subtype == "dial":
            from .offline import OfflineReader
            res = OfflineReader(self.root, gpu=self.gpu).read_frame(image, "pointer")
            res["kind"] = "oil_level"
            res["instrument_type"] = "oil_level_dial"
            res["subtype"] = "dial"
            return res
        return analyze_oil_sight_glass(image, low_pct=self.low_pct, high_pct=self.high_pct)

    def read(self, path, kind="oil_level"):
        img = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Cannot decode oil level image")
        return self.read_frame(img, kind)
