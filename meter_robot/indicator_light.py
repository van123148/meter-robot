"""Zero-shot photometric & color-halo industrial indicator light state reader.

Distinguishes genuinely illuminated indicator lamps (on_red / on_green / on_yellow /
on_blue / on_white) from unlit colored plastic lenses (off) using:
- border-connected background exclusion (prevents white studio backgrounds from mimicking glow),
- max-channel luminance excess (HSV V alongside CIE L*, so pure blue/red LEDs are not suppressed),
- centered luminous core-to-surround contrast,
- saturated luminous halo hue (avoiding white-clipped LED centers).
"""
from pathlib import Path
import cv2
import numpy as np


def _circular_hue_mean(h_deg, weights):
    rad = np.deg2rad(h_deg * 2.0)  # OpenCV H in [0, 180) -> [0, 360)
    w = np.asarray(weights, dtype=np.float64)
    wsum = float(w.sum())
    if wsum <= 1e-9:
        return None
    sin_m = float(np.sum(w * np.sin(rad))) / wsum
    cos_m = float(np.sum(w * np.cos(rad))) / wsum
    return float((np.rad2deg(np.arctan2(sin_m, cos_m)) % 360.0) * 0.5)


def _classify_halo_color(h_cv, r_mean, g_mean, b_mean, sat_p85, core_v95):
    """Map saturated luminous halo hue + RGB balance to standard industrial lamp colors."""
    if sat_p85 < 42.0 and core_v95 >= 232.0:
        return "white"
    if h_cv is None:
        return "white" if core_v95 >= 232.0 else None
    if 92.0 <= h_cv <= 148.0 and b_mean >= r_mean + 15.0:
        return "blue"
    if 38.0 <= h_cv < 92.0 and g_mean >= r_mean + 8.0:
        return "green"
    if 15.0 <= h_cv < 38.0 and g_mean >= 0.45 * r_mean and b_mean < min(r_mean, g_mean) - 10.0:
        return "yellow"
    if h_cv < 15.0 or h_cv >= 158.0:
        if 10.5 <= h_cv < 15.0 and g_mean >= 0.48 * r_mean and b_mean < g_mean - 30.0:
            return "yellow"
        return "red"
    if g_mean > r_mean + 15.0 and g_mean >= b_mean:
        return "green"
    if b_mean > r_mean + 15.0 and b_mean > g_mean:
        return "blue"
    if r_mean > b_mean + 25.0 and g_mean > 0.60 * r_mean:
        return "yellow"
    return "red"


def _border_connected_white_bg(V, S):
    """Identify bright low-saturation background pixels connected to the image border."""
    h, w = V.shape
    bright_neutral = ((V >= 225.0) & (S <= 35.0)).astype(np.uint8)
    if np.count_nonzero(bright_neutral) == 0:
        return np.zeros((h, w), dtype=bool)
    num, labels = cv2.connectedComponents(bright_neutral, connectivity=4)
    border_labels = set()
    border_labels.update(labels[0, :].tolist())
    border_labels.update(labels[-1, :].tolist())
    border_labels.update(labels[:, 0].tolist())
    border_labels.update(labels[:, -1].tolist())
    border_labels.discard(0)
    if not border_labels:
        return np.zeros((h, w), dtype=bool)
    return np.isin(labels, list(border_labels))


def _localize_lamp_region(image):
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    H = hsv[:, :, 0].astype(np.float32)
    S = hsv[:, :, 1].astype(np.float32)
    V = hsv[:, :, 2].astype(np.float32)
    L = lab[:, :, 0].astype(np.float32)

    bh = max(2, int(round(0.12 * h)))
    bw = max(2, int(round(0.12 * w)))
    border = np.zeros((h, w), dtype=bool)
    border[:bh, :] = True
    border[h - bh:, :] = True
    border[:, :bw] = True
    border[:, w - bw:] = True

    white_bg_mask = _border_connected_white_bg(V, S)
    white_bg_frac = float(np.count_nonzero(white_bg_mask)) / float(h * w)
    bright_bg = white_bg_frac >= 0.14

    # Focus peak search inside the central 56% region (excluding border silkscreen/labels & white bg)
    cy1, cy2 = max(1, int(round(0.22 * h))), min(h - 1, int(round(0.78 * h)))
    cx1, cx2 = max(1, int(round(0.22 * w))), min(w - 1, int(round(0.78 * w)))
    central = np.zeros((h, w), dtype=bool)
    central[cy1:cy2, cx1:cx2] = True
    valid = (~white_bg_mask) & (~border)

    v_blur = cv2.GaussianBlur(V, (0, 0), max(1.5, min(h, w) * 0.025))
    search_mask = central & (~white_bg_mask)
    if not np.any(search_mask):
        search_mask = valid if np.any(valid) else central

    if bright_bg:
        colored = valid & (S >= 60.0) & (V >= 55.0)
        score_map = np.where(colored, v_blur + 0.35 * S, 0.0)
        if float(score_map.max()) <= 0:
            score_map = np.where(search_mask, v_blur, 0.0)
    else:
        score_map = np.where(search_mask, v_blur + 0.28 * S, 0.0)

    max_sc = float(score_map.max())
    if max_sc > 0.0:
        # Use weighted centroid of top-92% peak pixels so circular halo rings & saturated plateaus
        # lock onto the exact lamp center stably across consecutive video frames!
        hot = score_map >= (0.92 * max_sc)
        ys_h, xs_h = np.where(hot)
        w_h = score_map[ys_h, xs_h]
        py = int(round(float(np.average(ys_h, weights=w_h))))
        px = int(round(float(np.average(xs_h, weights=w_h))))
    else:
        py, px = h // 2, w // 2
    rad_core = max(4.0, min(h, w) * 0.14)
    rad_halo_out = max(10.0, min(h, w) * 0.36)
    yy, xx = np.ogrid[:h, :w]
    dist2 = (yy - py) ** 2 + (xx - px) ** 2
    core_mask = (dist2 <= rad_core ** 2) & (~white_bg_mask)
    if np.count_nonzero(core_mask) < 8:
        core_mask = dist2 <= rad_core ** 2
    halo_mask = (dist2 <= rad_halo_out ** 2) & valid
    if np.count_nonzero(halo_mask) < 16:
        halo_mask = dist2 <= rad_halo_out ** 2
    ring_mask = (dist2 > (rad_halo_out * 1.05) ** 2) & (dist2 <= (rad_halo_out * 1.75) ** 2) & (~white_bg_mask)
    if np.count_nonzero(ring_mask) < 20:
        ring_mask = border & (~white_bg_mask)
    if np.count_nonzero(ring_mask) < 12:
        ring_mask = border

    bbox = [
        max(0.0, (px - rad_halo_out) / w),
        max(0.0, (py - rad_halo_out) / h),
        min(1.0, (px + rad_halo_out) / w),
        min(1.0, (py + rad_halo_out) / h),
    ]
    return core_mask, halo_mask, ring_mask, border, white_bg_mask, bright_bg, (H, S, V, L), bbox


def analyze_indicator(image):
    """Classify a single indicator lamp image/crop into off or on_<color>."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 16:
        return {
            "kind": "indicator",
            "instrument_type": "indicator_light",
            "status": "unreadable",
            "value": None,
            "unit": None,
            "state": None,
            "lamp_on": None,
            "color": None,
            "confidence": 0.0,
            "reason": "invalid_image",
            "read_path": "indicator_photometric_halo",
            "alarm": None,
            "acceptance_passed": False,
        }

    # Guarded digital auto-exposure for globally underexposed night/cabinet frames:
    # restores linear gain only when scene p99.5 is genuinely dim with real dynamic range,
    # avoiding noise amplification on pitch-black or uniform flat frames.
    v_raw = image.max(axis=2)
    p995 = float(np.percentile(v_raw, 99.5))
    ae_gain = 1.0
    if 55.0 <= p995 < 195.0:
        p10 = float(np.percentile(v_raw, 10))
        if (p995 - p10) >= 25.0:
            ae_gain = min(2.8, 245.0 / p995)
            image = np.clip(image.astype(np.float32) * ae_gain, 0, 255).astype(np.uint8)

    h, w = image.shape[:2]
    core_mask, halo_mask, ring_mask, border_mask, white_bg_mask, bright_bg, (H, S, V, L), bbox = _localize_lamp_region(image)
    B = image[:, :, 0].astype(np.float32)
    G = image[:, :, 1].astype(np.float32)
    R = image[:, :, 2].astype(np.float32)

    core_v95 = float(np.percentile(V[core_mask], 95))
    core_v75 = float(np.percentile(V[core_mask], 75))
    core_l90 = float(np.percentile(L[core_mask], 90))
    ring_l50 = float(np.median(L[ring_mask]))
    ring_v50 = float(np.median(V[ring_mask]))
    delta_l_ring = core_l90 - ring_l50
    delta_v_ring = core_v95 - ring_v50

    halo_n = max(1, int(np.count_nonzero(halo_mask)))
    white_hot = halo_mask & (V >= 235.0) & (L >= 218.0) & (S <= 55.0)
    white_hot_frac = float(np.count_nonzero(white_hot)) / halo_n
    sat_glow = halo_mask & (V >= 155.0) & (S >= 90.0)
    sat_glow_frac = float(np.count_nonzero(sat_glow)) / halo_n
    sat_p85 = float(np.percentile(S[halo_mask], 85))

    lamp_on = False
    on_reason = "insufficient_luminance_excess"
    confidence = 0.0

    if bright_bg:
        # Product/white-backdrop guard: only treat as ON if an isolated colored lens
        # exhibits an internal white/saturated glowing core (NOT matte plastic reflection).
        colored_lens = (~white_bg_mask) & (~border_mask) & (S >= 70.0) & (V >= 65.0)
        if np.count_nonzero(colored_lens) >= 25:
            # Find largest connected colored lens component
            num, labels, stats, centroids = cv2.connectedComponentsWithStats(colored_lens.astype(np.uint8))
            if num > 1:
                best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                comp = labels == best
                cx, cy = float(centroids[best][0]), float(centroids[best][1])
                area = float(stats[best, cv2.CC_STAT_AREA])
                lr = max(4.0, 0.55 * np.sqrt(area / np.pi))
                yy, xx = np.ogrid[:h, :w]
                lens_zone = (((yy - cy) ** 2 + (xx - cx) ** 2) <= lr ** 2) & (~white_bg_mask)
                lens_v95 = float(np.percentile(V[comp], 95))
                lens_l95 = float(np.percentile(L[comp], 95))
                lens_v50 = float(np.percentile(V[comp], 50))
                lens_s90 = float(np.percentile(S[comp], 90))
                # A genuinely lit LED on a bright white backdrop exhibits an internal high-luminance
                # (L* >= 212, V >= 245) emission core, whereas matte/glossy unlit red/amber caps stay L* <= 200.
                hot_emit = comp & (V >= 242.0) & (L >= 212.0)
                hot_emit_frac = float(np.count_nonzero(hot_emit)) / max(1, int(area))
                if lens_v95 >= 246.0 and lens_l95 >= 218.0 and hot_emit_frac >= 0.04 and (lens_v95 - lens_v50) >= 32.0 and lens_s90 >= 140.0:
                    halo_mask = comp | lens_zone
                    core_v95 = lens_v95
                    sat_p85 = float(np.percentile(S[halo_mask], 85))
                    lamp_on = True
                    on_reason = "internal_emission_hotspot"
                    confidence = min(0.90, 0.64 + 0.25 * min(1.0, (lens_v95 - lens_v50) / 80.0))
                else:
                    lamp_on = False
                    on_reason = "unlit_lens_on_bright_background"
                    confidence = 0.88
        else:
            lamp_on = False
            on_reason = "no_colored_emission_on_bright_background"
            confidence = 0.86
    else:
        # Normal industrial panel background:
        # Use BOTH CIE L* excess AND max-channel HSV V excess (critical for pure blue & deep red LEDs!).
        eff_excess = max(delta_l_ring, 0.72 * delta_v_ring)
        if core_v95 >= 225.0 and eff_excess >= 28.0 and (white_hot_frac >= 0.03 or sat_glow_frac >= 0.14):
            lamp_on = True
            on_reason = "bright_core_with_contrast"
            confidence = min(0.98, 0.72 + 0.25 * min(1.0, eff_excess / 100.0))
        elif core_v95 >= 200.0 and core_v75 >= 160.0 and eff_excess >= 32.0 and sat_glow_frac >= 0.22 and sat_p85 >= 145.0:
            lamp_on = True
            on_reason = "saturated_luminous_glow"
            confidence = min(0.94, 0.68 + 0.25 * min(1.0, eff_excess / 90.0))
        elif ring_v50 >= 205.0 and core_v95 >= 245.0 and sat_glow_frac >= 0.55 and sat_p85 >= 185.0:
            # On bright light-gray/white panels (ring_v50 >= 205), even a blazing 255-intensity
            # red/amber LED cannot exceed the white bezel by +28 V; rely on full-scale vivid emission.
            lamp_on = True
            on_reason = "saturated_emission_on_light_panel"
            confidence = min(0.92, 0.72 + 0.20 * min(1.0, (sat_glow_frac - 0.50) / 0.40))
        else:
            lamp_on = False
            on_reason = "low_emission_contrast"
            confidence = min(0.94, 0.70 + 0.22 * max(0.0, 1.0 - max(0.0, eff_excess) / 45.0))

    color = None
    if lamp_on:
        bright_zone = halo_mask & (V >= 175.0)
        white_share = float(np.count_nonzero(white_hot)) / max(1, int(np.count_nonzero(bright_zone)))
        if white_hot_frac >= 0.35 and white_share >= 0.62 and sat_glow_frac < 0.18:
            color = "white"
        else:
            color_mask = halo_mask & (V >= 95.0) & (S >= 65.0)
            if np.count_nonzero(color_mask) < 12:
                color_mask = halo_mask & (V >= 80.0) & (S >= 40.0)
            if np.count_nonzero(color_mask) >= 12:
                weights = (S[color_mask] / 255.0) * (V[color_mask] / 255.0)
                h_mean = _circular_hue_mean(H[color_mask], weights)
                r_m = float(np.average(R[color_mask], weights=weights))
                g_m = float(np.average(G[color_mask], weights=weights))
                b_m = float(np.average(B[color_mask], weights=weights))
                color = _classify_halo_color(h_mean, r_m, g_m, b_m, sat_p85, core_v95)
            else:
                color = "white"
        state = f"on_{color}" if color else "on"
    else:
        state = "off"

    return {
        "kind": "indicator",
        "instrument_type": "indicator_light",
        "status": "candidate",
        "value": None,
        "unit": None,
        "state": state,
        "lamp_on": bool(lamp_on),
        "color": color,
        "bbox": [round(x, 4) for x in bbox],
        "confidence": round(float(confidence), 4),
        "read_path": "indicator_photometric_halo",
        "photometric_evidence": {
            "core_v95": round(core_v95, 1),
            "core_l90": round(core_l90, 1),
            "ring_v50": round(ring_v50, 1),
            "delta_l_ring": round(delta_l_ring, 1),
            "delta_v_ring": round(delta_v_ring, 1),
            "white_hot_frac": round(white_hot_frac, 4),
            "sat_glow_frac": round(sat_glow_frac, 4),
            "bright_bg": bool(bright_bg),
            "ae_gain": round(ae_gain, 3),
            "decision": on_reason,
        },
        "alarm": None,
        "acceptance_passed": False,
    }


class IndicatorLightReader:
    """Zero-shot industrial indicator lamp state & color reader."""

    def __init__(self, root=None):
        self.root = Path(root or Path(__file__).resolve().parents[1])

    def read_frame(self, image, kind="indicator"):
        return analyze_indicator(image)

    def read(self, path, kind="indicator"):
        img = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Cannot decode indicator image")
        return self.read_frame(img, kind)
