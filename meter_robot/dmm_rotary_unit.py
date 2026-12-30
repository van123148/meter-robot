"""Zero-shot physical rotary selector switch unit recovery for manual-range digital multimeters.

Uses three universal physical invariants instead of model-specific templates:
1. Upright multimeter geometry: after rectifying LCD bezel tilt via LSD line segments, the circular
   rotary selector switch sits directly below the LCD screen with radius ~0.30..0.56 * lcd_width.
2. 3D molded pointer bar & tapered/protruding tip: two parallel flank edges with outer-disk background
   illumination gradient subtracted, spine-albedo check against crossing test-lead cables, and end
   taper + longitudinal tip pit + outer-rim protrusion to orient the primary pointer tip (never reading
   the 180-degree opposite blunt tail).
3. Universal 3.5-digit multimeter decimal-point & sign metrology:
   - '2' / '2k' / '2M' / '2m'     -> 3 decimals (X.XXX)
   - '10' / '20' / '20k' / '20m'  -> 2 decimals (XX.XX)
   - '200' / '200m' / '200k'      -> 1 decimal  (XXX.X)
   - '500' / '600' / '750' / '1000' / '2000' -> 0 decimals (suppressing leading zeros; fixed 3-digit
     '001'/'000' strings indicate continuity/diode mode and are refused)
   - Negative values veto resistance ('Ω', 'kΩ', 'MΩ').
"""
import math
import re

import cv2
import numpy as np

from .fast_match import over_deadline
from .measurement_units import UNIT_QUANTITY


RANGE_PAT = re.compile(
    r"^~?(2000|1000|750|600|500|200|20|10|[12567])(?![0-9])\s*([mMuµkK]?)\s*([vVaA0QoOΩ}]?)[~=-]*$"
)

_DEC_MAP = {
    "2": frozenset({3}),
    "10": frozenset({2}),
    "20": frozenset({2}),
    "200": frozenset({1}),
    "500": frozenset({0}),
    "600": frozenset({0}),
    "750": frozenset({0}),
    "1000": frozenset({0}),
    "2000": frozenset({0}),
}


def count_decimals_and_padded_int(text_str):
    """Return (decimal_places, is_leading_zero_padded_integer)."""
    if not text_str:
        return None, False
    s = str(text_str).strip().lstrip("+-")
    if not s or not any(ch.isdigit() for ch in s):
        return None, False
    if "." in s:
        frac = s.split(".", 1)[1]
        return (len(frac) if frac.isdigit() else None), False
    is_padded_int = len(s) >= 3 and s.startswith("0")
    return 0, is_padded_int


def parse_dial_token(raw):
    """Parse a printed rotary-dial token into (kind, allowed_decimals, unit_hint, sector, is_explicit)."""
    if not raw:
        return None
    s = raw.strip().strip(".,:;'\"`[]{}()|_~=-")
    if not s:
        return None
    su = s.upper()
    if su in ("OFF", "0FF", "OFE"):
        return ("off", None, None, "off", True)
    if su in ("HFE", "NPN", "PNP", "ECBE"):
        return ("aux", None, None, "aux", True)
    if su in ("DCV", "ACV", "V~", "V=", "V-", "V"):
        return ("sector", None, "V", "voltage", True)
    if su in ("DCA", "ACA", "A~", "A=", "A-"):
        return ("sector", None, "A", "current", True)
    if su in ("OHM", "Ω"):
        return ("sector", None, "Ω", "resistance", True)
    if su in ("10A", "20A"):
        return ("range", _DEC_MAP["10"], "A", "current", True)

    s_clean = re.sub(r"^[zZ]", "2", s)
    s_clean = re.sub(r"(?<=\d)[oO]", "0", s_clean)
    if re.fullmatch(r"[eEcC6]00[vV]?", s_clean):
        s_clean = "600" + ("V" if s_clean[-1].lower() == "v" else "")
    m = RANGE_PAT.fullmatch(s_clean)
    if not m:
        return None
    num_s, pref, suf = m.group(1), m.group(2), m.group(3)
    if num_s not in _DEC_MAP:
        return None
    decs = _DEC_MAP[num_s]
    p_low = pref.lower()
    suf_up = suf.upper()

    if p_low == "k":
        return (
            "range",
            _DEC_MAP["2000"] if num_s == "2000" else decs,
            "MΩ" if num_s == "2000" else "kΩ",
            "resistance",
            True,
        )
    if pref == "M" or (p_low == "m" and suf_up in ("0", "Q", "O", "Ω", "}") and num_s in ("2", "20", "200")):
        return ("range", decs, "MΩ", "resistance", True)
    if p_low in ("u", "µ"):
        return ("range", decs, "µA", "current", True)
    if suf_up == "V":
        return ("range", decs, "mV" if p_low == "m" else "V", "voltage", True)
    if suf_up == "A":
        return ("range", decs, "mA" if p_low == "m" else ("µA" if p_low in ("u", "µ") else "A"), "current", True)
    if suf_up in ("0", "Q", "O", "Ω", "}") and num_s == "200" and not pref:
        return ("range", decs, "Ω", "resistance", True)
    if p_low == "m":
        if num_s in ("2", "20"):
            return ("range", decs, "mA", "current", True)
        return ("range", decs, "mV_or_mA", None, True)
    if num_s in ("500", "600", "750", "1000"):
        return ("range", decs, "V", "voltage", False)
    if num_s in ("2", "20"):
        return ("range", decs, "V_bare", "voltage", False)
    if num_s == "200":
        return ("range", decs, "V_or_Ω", None, False)
    if num_s == "2000":
        return ("range", decs, "Ω_or_m", None, False)
    return None


def estimate_lcd_tilt_deg(image, bbox):
    """Estimate in-plane LCD bezel tilt angle in degrees (within [-42, 42])."""
    h, w = image.shape[:2]
    if bbox is None:
        return 0.0
    bx1, by1, bx2, by2 = np.asarray(bbox, float) * [w, h, w, h]
    bw, bh = bx2 - bx1, by2 - by1
    if bh < 10 or bw < 18:
        return 0.0
    px, py = 0.30 * bw, 0.40 * bh
    lx1, ly1 = max(0, int(bx1 - px)), max(0, int(by1 - py))
    lx2, ly2 = min(w, int(bx2 + px)), min(h, int(by2 + py))
    lcrop = image[ly1:ly2, lx1:lx2]
    if min(lcrop.shape[:2]) < 24:
        return 0.0
    lg = cv2.cvtColor(lcrop, cv2.COLOR_BGR2GRAY)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(lg)[0]
    if lsd is None:
        return 0.0
    angs, wts = [], []
    for seg in lsd[:, 0]:
        dx, dy = seg[2] - seg[0], seg[3] - seg[1]
        ln = math.hypot(dx, dy)
        if ln < 0.22 * bw:
            continue
        if dx < 0:
            dx, dy = -dx, -dy
        ang = math.atan2(dy, dx)
        if abs(ang) <= math.radians(42):
            angs.append(ang)
            wts.append(ln)
    if not wts:
        return 0.0
    order = np.argsort(angs)
    angs_s = np.asarray(angs)[order]
    wts_s = np.asarray(wts)[order]
    cum = np.cumsum(wts_s)
    return math.degrees(float(angs_s[np.searchsorted(cum, 0.5 * cum[-1])]))


def _estimate_lcd_pose_and_rectify(image, screen_bbox, digit_bbox):
    h, w = image.shape[:2]
    bb = screen_bbox if screen_bbox is not None else digit_bbox
    if bb is None:
        return None
    bx1, by1, bx2, by2 = np.asarray(bb, float) * [w, h, w, h]
    bw, bh = bx2 - bx1, by2 - by1
    # Close-up shots where the LCD already fills >30% of the frame cannot contain the rotary switch below.
    if bw * bh > 0.30 * w * h or bh < 10 or bw < 18:
        return None

    tilt_deg = estimate_lcd_tilt_deg(image, bb)
    cx0, cy0 = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    if abs(tilt_deg) >= 3.0:
        tilt_rad = math.radians(tilt_deg)
        rot_m = cv2.getRotationMatrix2D((cx0, cy0), tilt_deg, 1.0)
        rect = cv2.warpAffine(
            image, rot_m, (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
        )
    else:
        rect = image
        tilt_deg = 0.0
        tilt_rad = 0.0
        rot_m = None

    ca, sa = abs(math.cos(tilt_rad)), abs(math.sin(tilt_rad))
    denom = ca * ca - sa * sa
    if denom > 0.28:
        w_est = max(bh * 1.1, (bw * ca - bh * sa) / denom)
        h_est = max(12.0, (bh * ca - bw * sa) / denom)
    else:
        w_est, h_est = bw * 0.82, bh * 0.52

    if screen_bbox is None:
        lcd_w = min(w_est * 1.45, max(w_est * 1.25, h_est * 1.85))
        lcd_bot = cy0 + 0.5 * h_est + 0.14 * h_est
    else:
        lcd_w = max(w_est, h_est * 1.45)
        lcd_bot = cy0 + 0.5 * h_est
    return rect, cx0, lcd_bot, lcd_w, tilt_deg, rot_m


def _locate_upright_knob(rect, lcd_cx, lcd_bot, lcd_w):
    h, w = rect.shape[:2]
    rx1 = max(0, int(round(lcd_cx - 0.88 * lcd_w)))
    rx2 = min(w, int(round(lcd_cx + 0.88 * lcd_w)))
    ry1 = max(0, int(round(lcd_bot + 0.04 * lcd_w)))
    ry2 = min(h, int(round(lcd_bot + 1.98 * lcd_w)))
    if rx2 - rx1 < 44 or ry2 - ry1 < 44:
        return None

    roi = rect[ry1:ry2, rx1:rx2]
    rh, rw = roi.shape[:2]
    sc = min(1.0, 400.0 / max(rh, rw))
    small = (
        cv2.resize(roi, (max(1, round(rw * sc)), max(1, round(rh * sc))), interpolation=cv2.INTER_AREA)
        if sc < 1.0 else roi
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    med_g = float(np.median(np.hypot(gx, gy))) + 1e-3

    min_r = max(13, int(round(0.29 * lcd_w * sc)))
    max_r = min(int(min(small.shape[:2]) * 0.54), int(round(0.56 * lcd_w * sc)))
    if max_r <= min_r + 2:
        return None

    sh, sw = small.shape[:2]
    yy, xx = np.ogrid[:sh, :sw]
    ang = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    cs, sn = np.cos(ang), np.sin(ang)

    candidates = []
    for p2 in (28, 20, 14):
        circles = cv2.HoughCircles(
            blur, cv2.HOUGH_GRADIENT, 1.2, max(10, min_r * 0.36),
            param1=85, param2=p2, minRadius=min_r, maxRadius=max_r,
        )
        if circles is not None:
            candidates.extend(circles[0][:28])
        if len(candidates) >= 24:
            break
    if not candidates:
        return None

    best = None
    for cx, cy, r in candidates:
        orig_cx = rx1 + cx / sc
        orig_cy = ry1 + cy / sc
        orig_r = r / sc
        dist_below = orig_cy - lcd_bot
        horiz_off = abs(orig_cx - lcd_cx)
        if not (0.50 * lcd_w <= dist_below <= 1.65 * lcd_w) or horiz_off > 0.36 * lcd_w:
            continue
        # Reject cropped-off knobs whose center/pointer bar lies outside the bottom border (e.g. D172).
        if orig_cy + 0.12 * orig_r > h or orig_cx - 0.65 * orig_r < 0 or orig_cx + 0.65 * orig_r > w:
            continue
        disk_vals = gray[(xx - cx) ** 2 + (yy - cy) ** 2 <= (0.78 * r) ** 2]
        if disk_vals.size < 40 or float(np.mean(disk_vals == 0)) > 0.18:
            continue

        px = cx + r * cs
        py = cy + r * sn
        valid = (px >= 1) & (px < sw - 1) & (py >= 1) & (py < sh - 1)
        if valid.mean() < 0.65:
            continue
        pxi, pyi = np.rint(px[valid]).astype(int), np.rint(py[valid]).astype(int)
        rad_g = np.abs(gx[pyi, pxi] * cs[valid] + gy[pyi, pxi] * sn[valid])
        ring_hit = float(np.mean(rad_g > max(9.0, 1.30 * med_g)))
        if ring_hit < 0.30:
            continue

        iqr = float(np.percentile(disk_vals, 85) - np.percentile(disk_vals, 15))
        uniform_w = 1.0 / (1.0 + max(0.0, iqr - 40.0) / 35.0)
        pos_w = (
            math.exp(-0.5 * ((dist_below / lcd_w - 1.05) / 0.32) ** 2)
            * math.exp(-0.5 * ((horiz_off / lcd_w) / 0.16) ** 2)
        )
        rad_w = math.exp(-0.5 * ((orig_r / lcd_w - 0.40) / 0.11) ** 2)
        score = ring_hit * uniform_w * (0.35 + 0.65 * pos_w) * (0.6 + 0.4 * rad_w)
        if best is None or score > best[0]:
            best = (score, orig_cx, orig_cy, orig_r)
    return None if best is None else best[1:]


def _detect_bar_and_tip(image, kx, ky, radius):
    h, w = image.shape[:2]
    pad = int(math.ceil(radius * 1.06))
    x1, y1 = max(0, int(round(kx - pad))), max(0, int(round(ky - pad)))
    x2, y2 = min(w, int(round(kx + pad))), min(h, int(round(ky + pad)))
    crop = image[y1:y2, x1:x2]
    if min(crop.shape[:2]) < 32:
        return None
    r_norm = 96.0
    sc = r_norm / radius
    tile = cv2.resize(
        crop,
        (max(1, round(crop.shape[1] * sc)), max(1, round(crop.shape[0] * sc))),
        interpolation=cv2.INTER_CUBIC if sc > 1.0 else cv2.INTER_AREA,
    )
    cx, cy = (kx - x1) * sc, (ky - y1) * sc
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)

    th_h, th_w = blur.shape
    yy, xx = np.ogrid[:th_h, :th_w]
    disk_med = float(np.median(blur[(xx - cx) ** 2 + (yy - cy) ** 2 <= (0.78 * r_norm) ** 2]))

    u_along = np.linspace(-0.74 * r_norm, 0.74 * r_norm, 49)
    v_perp = np.linspace(-0.34 * r_norm, 0.34 * r_norm, 29)
    uu, vv = np.meshgrid(u_along, v_perp)
    bg_rows = [0, 1, 2, 3, 25, 26, 27, 28]

    best_ang = 0.0
    best_e = -1.0
    energies = []
    for deg in range(180):
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        map_x = (cx + uu * c - vv * s).astype(np.float32)
        map_y = (cy + uu * s + vv * c).astype(np.float32)
        g_px = cv2.remap(gx, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        g_py = cv2.remap(gy, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        g_norm = -g_px * s + g_py * c
        g_clean = g_norm - np.median(g_norm[bg_rows, :], axis=0, keepdims=True)

        p_left = np.abs(np.mean(g_clean[:, :21], axis=1))
        p_right = np.abs(np.mean(g_clean[:, 28:], axis=1))
        p_full = np.abs(np.mean(g_clean, axis=1))

        two_edge_full = math.sqrt(float(np.max(p_full[5:13])) * float(np.max(p_full[16:24])))
        two_edge_l = math.sqrt(float(np.max(p_left[5:13])) * float(np.max(p_left[16:24])))
        two_edge_r = math.sqrt(float(np.max(p_right[5:13])) * float(np.max(p_right[16:24])))
        e = 0.55 * two_edge_full + 0.45 * min(two_edge_l, two_edge_r)

        lum = cv2.remap(blur, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        spine_dark_frac = float(np.mean((disk_med - lum[13:16, :]) > 42.0))
        if spine_dark_frac > 0.30:
            e *= 1.0 - 0.78 * min(1.0, spine_dark_frac)

        energies.append(e)
        if e > best_e:
            best_e = e
            best_ang = th

    snr = best_e / (float(np.median(energies)) + 1e-3)
    if snr < 1.18:
        return None

    c, s = math.cos(best_ang), math.sin(best_ang)
    u_end = np.linspace(0.45 * r_norm, 0.84 * r_norm, 20)
    u_rim = np.linspace(0.75 * r_norm, 0.96 * r_norm, 12)
    v_scan = np.linspace(-0.30 * r_norm, 0.30 * r_norm, 49)

    def _end_features(sign_d):
        uu_e, vv_e = np.meshgrid(sign_d * u_end, v_scan)
        mx = (cx + uu_e * c - vv_e * s).astype(np.float32)
        my = (cy + uu_e * s + vv_e * c).astype(np.float32)
        g_px = cv2.remap(gx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        g_py = cv2.remap(gy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        g_norm = -g_px * s + g_py * c
        g_norm -= np.median(g_norm[[0, 1, 2, 46, 47, 48], :], axis=0, keepdims=True)
        prof = np.mean(np.abs(g_norm), axis=1)
        idx_neg = 3 + int(np.argmax(prof[3:22]))
        idx_pos = 27 + int(np.argmax(prof[27:46]))
        width = float(abs(v_scan[idx_pos]) + abs(v_scan[idx_neg]))
        g_long = np.abs(g_px * c + g_py * s)
        spine_pit = float(np.mean(g_long[20:29, 6:18]))

        uu_r, vv_r = np.meshgrid(sign_d * u_rim, np.linspace(-0.14 * r_norm, 0.14 * r_norm, 15))
        xr = (cx + uu_r * c - vv_r * s).astype(np.float32)
        yr = (cy + uu_r * s + vv_r * c).astype(np.float32)
        gr_x = cv2.remap(gx, xr, yr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gr_y = cv2.remap(gy, xr, yr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rim_act = float(np.mean(np.abs(-gr_x * s + gr_y * c)))
        return width, spine_pit, rim_act

    w_pos, pit_pos, rim_pos = _end_features(+1.0)
    w_neg, pit_neg, rim_neg = _end_features(-1.0)
    taper_ratio = (w_neg + 4.0) / (w_pos + 4.0)
    pit_ratio = (pit_pos + 3.0) / (pit_neg + 3.0)
    rim_ratio = (rim_pos + 4.0) / (rim_neg + 4.0)
    tip_score = (taper_ratio ** 1.15) * (pit_ratio ** 0.40) * (rim_ratio ** 0.55)
    if tip_score >= 1.0:
        return best_ang, tip_score, snr
    ang_flip = best_ang + math.pi if best_ang <= 0 else best_ang - math.pi
    return ang_flip, 1.0 / max(1e-3, tip_score), snr


def _wide_and_single_boxes(gray_view):
    """Emit grouped horizontal word boxes ('2k', '20k', '20m') and tight single/sub-group boxes."""
    mask = cv2.adaptiveThreshold(
        gray_view, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 8
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    glyphs = []
    for x, y, w, h, a in stats[1:]:
        if 8 <= h <= 64 and 2 <= w <= 2.2 * h and 0.10 * w * h < a < 0.96 * w * h and a >= 10:
            glyphs.append((int(x), int(y), int(w), int(h)))
    glyphs.sort()
    lines = []
    for g in glyphs:
        x, y, w, h = g
        yc = y + 0.5 * h
        placed = False
        for grp in lines:
            lx, ly, lw, lh = grp[-1]
            lyc = ly + 0.5 * lh
            mh = max(h, lh)
            if abs(yc - lyc) < 0.48 * mh and 0.50 * mh <= min(h, lh) and -0.2 * mh <= x - (lx + lw) <= 1.15 * mh:
                grp.append(g)
                placed = True
                break
        if not placed:
            lines.append([g])

    rects = []
    seen = set()

    def _add_rect(l, t, r, b):
        if 0.22 <= (r - l) / max(1, b - t) <= 5.2:
            pad = max(4, round(0.22 * (b - t)))
            bx = (
                max(0, l - pad),
                min(gray_view.shape[1], r + pad),
                max(0, t - pad),
                min(gray_view.shape[0], b + pad),
            )
            if bx not in seen:
                seen.add(bx)
                rects.append(list(bx))

    for grp in lines:
        if len(grp) <= 6:
            _add_rect(
                min(g[0] for g in grp), min(g[1] for g in grp),
                max(g[0] + g[2] for g in grp), max(g[1] + g[3] for g in grp),
            )
        if len(grp) >= 2:
            sub = [grp[0]]
            for g in grp[1:]:
                lx, ly, lw, lh = sub[-1]
                if g[0] - (lx + lw) <= 0.42 * max(lh, g[3]):
                    sub.append(g)
                else:
                    _add_rect(
                        min(s[0] for s in sub), min(s[1] for s in sub),
                        max(s[0] + s[2] for s in sub), max(s[1] + s[3] for s in sub),
                    )
                    sub = [g]
            _add_rect(
                min(s[0] for s in sub), min(s[1] for s in sub),
                max(s[0] + s[2] for s in sub), max(s[1] + s[3] for s in sub),
            )
    return rects


def _unrotate_knob_bbox(kx, ky, radius, rot_m, w, h):
    if rot_m is not None:
        inv_m = cv2.invertAffineTransform(rot_m)
        ox = inv_m[0, 0] * kx + inv_m[0, 1] * ky + inv_m[0, 2]
        oy = inv_m[1, 0] * kx + inv_m[1, 1] * ky + inv_m[1, 2]
    else:
        ox, oy = kx, ky
    return [
        float(np.clip((ox - radius) / w, 0.0, 1.0)),
        float(np.clip((oy - radius) / h, 0.0, 1.0)),
        float(np.clip((ox + radius) / w, 0.0, 1.0)),
        float(np.clip((oy + radius) / h, 0.0, 1.0)),
    ]


def recover_rotary_selector_unit(image, result, ocr_provider):
    """Recover the selected rotary-dial unit when the LCD shows only bare digits."""
    if over_deadline():
        return None

    decs_obs, is_padded_int = count_decimals_and_padded_int(result.get("text"))
    if decs_obs is None or is_padded_int:
        return None

    pose = _estimate_lcd_pose_and_rectify(image, result.get("screen_bbox"), result.get("bbox"))
    if pose is None or over_deadline():
        return None
    rect, lcd_cx, lcd_bot, lcd_w, _tilt_deg, rot_m = pose

    knob = _locate_upright_knob(rect, lcd_cx, lcd_bot, lcd_w)
    if knob is None or over_deadline():
        return None
    kx, ky, radius = knob

    bar = _detect_bar_and_tip(rect, kx, ky, radius)
    if bar is None or over_deadline():
        return None
    tip_ang, _tip_score, _snr = bar

    ocr = ocr_provider() if callable(ocr_provider) else ocr_provider
    if ocr is None:
        return None

    h, w = rect.shape[:2]
    pad_x = int(round(1.95 * radius))
    pad_yt = int(round(1.80 * radius))
    pad_yb = int(round(1.85 * radius))
    x1, y1 = max(0, int(round(kx - pad_x))), max(0, int(round(ky - pad_yt)))
    x2, y2 = min(w, int(round(kx + pad_x))), min(h, int(round(ky + pad_yb)))
    gray = cv2.cvtColor(rect[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    ph, pw_p = gray.shape
    yy, xx = np.ogrid[:ph, :pw_p]
    rr2 = (xx - (kx - x1)) ** 2 + (yy - (ky - y1)) ** 2
    ring_mask = (rr2 >= (1.05 * radius) ** 2) & (rr2 <= (1.55 * radius) ** 2)
    ring_bg = float(np.median(gray[ring_mask])) if np.any(ring_mask) else 100.0
    cv2.circle(gray, (int(round(kx - x1)), int(round(ky - y1))), int(round(0.76 * radius)), int(ring_bg), -1)

    clahe = cv2.createCLAHE(2.5, (8, 8))

    def _get_views(up_img, dual=False):
        if dual:
            return [clahe.apply(255 - up_img), clahe.apply(up_img)]
        if ring_bg < 120:
            return [clahe.apply(255 - up_img)]
        if ring_bg > 165:
            return [clahe.apply(up_img)]
        return [clahe.apply(255 - up_img), clahe.apply(up_img)]

    items = []

    def _collect_ocr(gray_crop, ox, oy, target_px=480.0, dual_polarity=False, use_wide_cc=False):
        if over_deadline():
            return
        # Constant zoom on already large knob crops can exceed the memory of a
        # mobile GPU. Keep the same scale for normal inputs and bound larger ROIs.
        side = max(1, max(gray_crop.shape[:2]))
        sc_o = min(4.2, 896.0 / side, max(2.2, target_px / side))
        up = cv2.resize(
            gray_crop,
            (max(1, round(gray_crop.shape[1] * sc_o)), max(1, round(gray_crop.shape[0] * sc_o))),
            interpolation=cv2.INTER_CUBIC,
        )
        for vw in _get_views(up, dual=dual_polarity):
            if over_deadline():
                return
            toks = ocr.readtext(
                vw, detail=1, paragraph=False, min_size=4,
                text_threshold=0.22, low_text=0.12, width_ths=0.08,
            )
            for poly, txt, cf in toks:
                if float(cf) < 0.11:
                    continue
                parsed = parse_dial_token(txt)
                if parsed is None:
                    continue
                p = np.asarray(poly, float) / sc_o
                tx, ty = p.mean(0) + [ox, oy]
                dx, dy = tx - kx, ty - ky
                dist = math.hypot(dx, dy)
                max_d = 1.68 * radius if parsed[0] == "range" else 2.05 * radius
                if 0.80 * radius <= dist <= max_d:
                    items.append({
                        "raw": txt, "conf": float(cf), "kind": parsed[0], "decs": parsed[1],
                        "unit": parsed[2], "sector": parsed[3], "explicit": parsed[4],
                        "phi": math.atan2(dy, dx), "dist": dist / radius,
                    })
            if use_wide_cc and not over_deadline():
                rects = _wide_and_single_boxes(vw)
                if rects:
                    rec_toks = ocr.recognize(
                        vw, horizontal_list=rects, free_list=[],
                        allowlist="0123456789kmMVAOQva~=", batch_size=24, detail=1, reformat=False,
                    )
                    for poly, txt, cf in rec_toks:
                        if float(cf) < 0.42:
                            continue
                        parsed = parse_dial_token(txt)
                        if parsed is None or parsed[0] != "range":
                            continue
                        p = np.asarray(poly, float) / sc_o
                        tx, ty = p.mean(0) + [ox, oy]
                        dx, dy = tx - kx, ty - ky
                        dist = math.hypot(dx, dy)
                        if 0.82 * radius <= dist <= 1.62 * radius:
                            items.append({
                                "raw": txt, "conf": float(cf), "kind": parsed[0], "decs": parsed[1],
                                "unit": parsed[2], "sector": parsed[3], "explicit": parsed[4],
                                "phi": math.atan2(dy, dx), "dist": dist / radius,
                            })

    _collect_ocr(gray, x1, y1, target_px=500.0, dual_polarity=False, use_wide_cc=False)
    if over_deadline():
        return None

    def _ang_diff(a, b):
        return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)

    has_near_explicit = any(
        it["kind"] == "range" and it["explicit"] and decs_obs in (it["decs"] or ())
        and _ang_diff(it["phi"], tip_ang) <= 0.20
        for it in items
    )
    tcx = kx + 1.22 * radius * math.cos(tip_ang)
    tcy = ky + 1.22 * radius * math.sin(tip_ang)
    hw = int(round(0.62 * radius))
    px1, py1 = max(0, int(round(tcx - hw)) - x1), max(0, int(round(tcy - hw)) - y1)
    px2, py2 = min(gray.shape[1], int(round(tcx + hw)) - x1), min(gray.shape[0], int(round(tcy + hw)) - y1)
    if px2 - px1 >= 14 and py2 - py1 >= 14:
        _collect_ocr(
            gray[py1:py2, px1:px2], x1 + px1, y1 + py1,
            target_px=240.0, dual_polarity=True, use_wide_cc=not has_near_explicit,
        )

    if not items:
        return None

    for it in items:
        if it["unit"] in ("V_or_Ω", "mV_or_mA", "Ω_or_m", "V_bare"):
            near = sorted([
                (_ang_diff(it["phi"], o["phi"]), o["sector"])
                for o in items
                if o["sector"] in ("voltage", "resistance", "current") and o is not it
                and (o["explicit"] or o["kind"] == "sector")
            ])
            votes = {}
            for d_ang, sec in near[:6]:
                if d_ang < 0.90:
                    votes[sec] = votes.get(sec, 0.0) + 1.0 / (0.10 + d_ang)
            best_sec = max(votes, key=votes.get) if votes else None
            if it["unit"] == "V_bare":
                v_vote = votes.get("voltage", 0.0)
                non_v = max(votes.get("resistance", 0.0), votes.get("current", 0.0))
                if any(
                    o["explicit"] and o["unit"] not in ("V", "mV") and _ang_diff(it["phi"], o["phi"]) < 0.16
                    for o in items
                ):
                    it["unit"] = None
                elif non_v > 2.5 * max(0.4, v_vote):
                    it["unit"] = None
                else:
                    it["unit"] = "V"
            elif it["unit"] == "V_or_Ω":
                it["unit"] = "V" if best_sec == "voltage" else ("Ω" if best_sec == "resistance" else None)
            elif it["unit"] == "mV_or_mA":
                it["unit"] = "mV" if best_sec == "voltage" else ("mA" if best_sec == "current" else None)
            elif it["unit"] == "Ω_or_m":
                it["unit"] = "Ω" if best_sec == "resistance" else ("mV" if best_sec == "voltage" else None)

    val = result.get("value")
    is_neg = str(result.get("text") or "").strip().startswith("-") or (isinstance(val, (int, float)) and val < 0)

    valid_hits = []
    for c in items:
        if c["kind"] != "range" or c["unit"] not in UNIT_QUANTITY:
            continue
        d_ang = _ang_diff(c["phi"], tip_ang)
        if d_ang > 0.295:
            continue
        if is_neg and c["unit"] in ("Ω", "kΩ", "MΩ"):
            continue
        if c["decs"] is None or decs_obs not in c["decs"]:
            continue
        exp_bonus = 1.18 if c["explicit"] else 1.0
        sc_val = exp_bonus * (1.0 - d_ang / 0.38) * (0.6 + 0.4 * c["conf"]) * (1.25 if c["dist"] < 1.50 else 1.0)
        valid_hits.append((sc_val, c["unit"]))

    if not valid_hits:
        return None
    valid_hits.sort(key=lambda x: -x[0])
    best_sc, best_unit = valid_hits[0]
    for alt_sc, alt_unit in valid_hits[1:]:
        if alt_unit != best_unit and alt_sc >= 0.80 * best_sc:
            return None

    knob_bbox = _unrotate_knob_bbox(kx, ky, radius, rot_m, image.shape[1], image.shape[0])
    return best_unit, knob_bbox, "rotary_selector_scale"
