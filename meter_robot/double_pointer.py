"""Zero-shot dual-pointer / compound analog gauge detector and reader.

Detects two coaxial pointers on industrial duplex pressure gauges, compound
gauges, and dual-needle barometers/thermometers using:
1. Multi-scale circular dial face localization (supports partially cropped rims),
2. Coarse-to-fine radial-sharpness pivot refinement (snaps onto the true physical
   needle hub even under off-axis camera tilt where hub != bezel center),
3. High-resolution polar (r, theta) unwrapping with per-radius median background
   subtraction (cancels concentric scale rings, tick marks, and open brass hubs),
4. Three complementary contrast maps:
   - dark-on-light (`L_bg - L`) for black needles on light/silver dials,
   - light-on-dark (`L - L_bg`) for white/bright needles on dark dials,
   - CIE Lab warm-chromatic excess (`|(a,b) - (a_bg,b_bg)|`) for red, gold, and
     brass secondary/drag needles whose luminance matches light/silver dials,
5. Open-center-aware continuous radial-shaft scoring + 180-degree counterweight
   suppression (prevents single-pointer gauges from hallucinating a 2nd needle),
6. Color/length primary-vs-secondary disambiguation with explicit refusal
   (`value=None, reason="dual_pointer_ambiguous"`) when two identical needles
   cannot be disambiguated without station configuration.
"""
import math
from pathlib import Path
import cv2
import numpy as np


def _angular_diff(a, b):
    """Smallest unsigned angle difference in degrees [0, 180]."""
    d = abs(float(a) - float(b)) % 360.0
    return min(d, 360.0 - d)


def _locate_dial_circle(image):
    """Locate circular dial face (cx, cy, R) in pixel coordinates."""
    h, w = image.shape[:2]
    max_side = max(h, w)
    scale = 420.0 / max_side if max_side > 420 else 1.0
    work = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else image
    wh, ww = work.shape[:2]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
    gx = cv2.Sobel(blur.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)

    min_dim = min(wh, ww)
    max_dim = max(wh, ww)
    min_r = max(24, int(round(0.18 * min_dim)))
    max_r = max(min_r + 10, int(round(0.56 * max_dim)))

    cands = []
    # Centered priors for tight crops (both square and wide cropped dials like pg_13)
    for frac in (0.40, 0.44, 0.48):
        cands.append((ww * 0.5, wh * 0.5, min_dim * frac))
    if ww > 1.20 * wh:
        # Wide cropped dial where bottom or top edge of circular dial is clipped
        for cy_f in (0.50, 0.58, 0.65):
            for r_f in (0.36, 0.42, 0.48):
                cands.append((ww * 0.5, wh * cy_f, ww * r_f))

    for p2 in (30, 44, 60):
        circles = cv2.HoughCircles(
            blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(20, min_dim // 5),
            param1=100, param2=p2, minRadius=min_r, maxRadius=min(max_r, int(0.55 * max_dim))
        )
        if circles is not None:
            for c in circles[0][:14]:
                cands.append((float(c[0]), float(c[1]), float(c[2])))

    angles = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False, dtype=np.float32)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    best = None
    for (cx, cy, r) in cands:
        if r < min_r or r > max_r * 1.04:
            continue
        xs = np.round(cx + r * cos_a).astype(np.int32)
        ys = np.round(cy + r * sin_a).astype(np.int32)
        valid = (xs >= 1) & (xs < ww - 1) & (ys >= 1) & (ys < wh - 1)
        # Allow down to 58% rim visibility for partially cropped gauges (e.g. clipped bottom bezel)
        if valid.mean() < 0.58:
            continue
        vx, vy = xs[valid], ys[valid]
        rad_g = np.abs(gx[vy, vx] * cos_a[valid] + gy[vy, vx] * sin_a[valid])
        rim_score = float(np.percentile(rad_g, 60))

        xs_i = np.round(cx + 0.86 * r * cos_a).astype(np.int32)
        ys_i = np.round(cy + 0.86 * r * sin_a).astype(np.int32)
        vi = (xs_i >= 1) & (xs_i < ww - 1) & (ys_i >= 1) & (ys_i < wh - 1)
        if vi.mean() >= 0.58:
            rad_gi = np.abs(gx[ys_i[vi], xs_i[vi]] * cos_a[vi] + gy[ys_i[vi], xs_i[vi]] * sin_a[vi])
            rim_score = max(rim_score, 0.92 * float(np.percentile(rad_gi, 60)))

        dist_c = math.hypot((cx - ww * 0.5) / max(1.0, ww * 0.5), (cy - wh * 0.5) / max(1.0, wh * 0.5))
        if dist_c > 0.50:
            continue
        center_w = 1.0 - 0.38 * dist_c
        # Favor larger full-dial rings over small inner gear cutouts
        size_w = min(1.15, (r / (0.36 * min_dim)) ** 0.65)
        vis_w = 0.82 + 0.18 * float(valid.mean())
        score = rim_score * center_w * size_w * vis_w
        if best is None or score > best[0]:
            best = (score, cx, cy, r)

    if best is None:
        cx, cy, r = ww * 0.5, wh * 0.5, 0.44 * min_dim
    else:
        _, cx, cy, r = best

    return cx / scale, cy / scale, (r * 0.94) / scale


def _polar_unwrap(image, cx, cy, R, *, n_r=84, n_t=720):
    """Unwrap dial circle into (n_r, n_t, 3) BGR polar image at 0.5-deg resolution (0 deg = 12h CW)."""
    rs = np.linspace(0.10 * R, 0.88 * R, n_r, dtype=np.float32)[:, None]
    thetas = np.deg2rad(np.linspace(0.0, 360.0, n_t, endpoint=False, dtype=np.float32) - 90.0)[None, :]
    map_x = (cx + rs * np.cos(thetas)).astype(np.float32)
    map_y = (cy + rs * np.sin(thetas)).astype(np.float32)
    polar = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    r_frac = np.linspace(0.10, 0.88, n_r, dtype=np.float32)
    return polar, r_frac


def _maxpool_theta_360(arr_720):
    """Max-pool a (n_r, 720) 0.5-deg polar map down to (n_r, 360) so 1-pixel needles never dilute."""
    n_r = arr_720.shape[0]
    return arr_720.reshape(n_r, 360, 2).max(axis=2)


def _circular_local_median_360(arr_360, half_deg=24, step_deg=4):
    """Fast circular local azimuthal median along theta on (n_r, 360) to cancel uneven dial lighting gradients."""
    pad = np.concatenate([arr_360[:, -half_deg:], arr_360, arr_360[:, :half_deg]], axis=1)
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * half_deg + 1, axis=1)
    return np.median(win[:, :, ::step_deg], axis=2)


def _refine_pivot(image, cx, cy, R):
    """Gently refine pivot (px, py) within +-7% R using 2-peak radial sharpness.

    Maximizing the sum of the top-2 well-separated radial peaks locks onto the unique
    intersection of two non-collinear needles (preventing 1D drift along a single needle!).
    """
    h, w = image.shape[:2]
    s = min(1.0, 260.0 / max(1.0, 2.2 * R))
    small = cv2.resize(image, (max(32, int(round(w * s))), max(32, int(round(h * s)))), interpolation=cv2.INTER_AREA) if s < 1.0 else image
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    scx, scy, sR = cx * s, cy * s, R * s

    rs_q = np.linspace(0.38 * sR, 0.78 * sR, 32, dtype=np.float32)[:, None]
    th_q = np.deg2rad(np.arange(0, 360, 2, dtype=np.float32) - 90.0)[None, :]
    cos_t, sin_t = np.cos(th_q), np.sin(th_q)

    def eval_pivot(px, py):
        mx = (px + rs_q * cos_t).astype(np.float32)
        my = (py + rs_q * sin_t).astype(np.float32)
        pol = cv2.remap(gray, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        bg = np.median(pol, axis=1, keepdims=True)
        dial_dark = float(np.median(bg)) < 105.0
        diff = np.maximum(0.0, pol - bg) if dial_dark else np.maximum(0.0, bg - pol)
        col = np.minimum(diff, 65.0).mean(axis=0)  # (180,) at 2-deg step
        med = float(np.median(col))
        p1_idx = int(np.argmax(col))
        p1 = float(col[p1_idx]) - med
        # Mask out +-12 deg around p1 AND its 180-deg counterweight tail when scoring p2!
        mask = np.ones(len(col), dtype=bool)
        for center in (p1_idx, (p1_idx + 90) % 180):
            for d in range(-6, 7):
                mask[(center + d) % 180] = False
        p2 = float(col[mask].max()) - med if mask.any() else 0.0
        dist = math.hypot(px - scx, py - scy) / max(1.0, sR)
        return (p1 + 0.85 * p2) * (1.0 - 0.55 * dist)

    best_score = eval_pivot(scx, scy)
    best_xy = (scx, scy)
    # Only move away from geometric dial circle center when a dramatic 2-peak alignment gain (>=18%) exists
    for dy_f in (-0.06, -0.03, 0.0, 0.03, 0.06):
        for dx_f in (-0.06, -0.03, 0.0, 0.03, 0.06):
            if dx_f == 0.0 and dy_f == 0.0:
                continue
            cand = eval_pivot(scx + dx_f * sR, scy + dy_f * sR)
            if cand > best_score * 1.18:
                best_score = cand
                best_xy = (scx + dx_f * sR, scy + dy_f * sR)

    return best_xy[0] / s, best_xy[1] / s


def _score_polar_map(resp, r_frac, valid_ring_mask, *, min_cov=0.34, min_tip_r=0.52, max_fwhm=18.0):
    """Extract sharp continuous radial pointer rays from a (n_r, 360) contrast map."""
    n_r, n_t = resp.shape
    # Preserve razor-sharp 1-deg angular width: smooth ONLY along r (vertical), minimal 3-tap along theta
    sm_r = cv2.GaussianBlur(resp.astype(np.float32), (1, 5), 1.0)
    # 3-tap circular angular smoothing [0.2, 0.6, 0.2]
    sm = 0.20 * np.roll(sm_r, 1, axis=1) + 0.60 * sm_r + 0.20 * np.roll(sm_r, -1, axis=1)

    # Per-radius robust z-score (use 75th-25th IQR fallback when MAD is near 0 on clean white dials!)
    med = np.median(sm, axis=1, keepdims=True)
    mad = np.median(np.abs(sm - med), axis=1, keepdims=True)
    sigma = np.maximum(mad * 1.4826, 2.2)
    z = np.maximum(0.0, (sm - med) / sigma)

    # Mask out rings that cannot show contrast (e.g., dark inner mechanical cutout on open barometers!)
    v_mask = valid_ring_mask.astype(np.float32)[:, None]
    active = ((z >= 2.0) & (sm >= 7.5)).astype(np.float32) * v_mask

    # Clipped radial shaft score (weights mid-dial [0.22..0.75] highest, scale text ring [0.75..0.88] lower)
    z_clip = np.minimum(z, 10.0) * v_mask
    r_w = np.where((r_frac >= 0.20) & (r_frac <= 0.74), 1.25, 0.75).astype(np.float32)[:, None]
    denom_w = max(1.0, float((r_w * v_mask).sum()))
    shaft_score = (z_clip * r_w).sum(axis=0) / denom_w

    # Light circular smoothing on 1D score curve
    sc_sm = 0.20 * np.roll(shaft_score, 1) + 0.60 * shaft_score + 0.20 * np.roll(shaft_score, -1)

    prev_v = np.roll(sc_sm, 1)
    next_v = np.roll(sc_sm, -1)
    peaks = np.where((sc_sm >= prev_v) & (sc_sm > next_v) & (sc_sm >= 0.75))[0]
    peaks = sorted(peaks.tolist(), key=lambda a: float(sc_sm[a]), reverse=True)

    valid_idx = np.where(valid_ring_mask)[0]
    if len(valid_idx) < 16:
        return []
    # Find inner edge of the outer contiguous visible scale annulus (ignores shiny center rivet inside dark open cutouts!)
    anchor_i = int(np.argmin(np.abs(r_frac - 0.64)))
    annulus_start_i = anchor_i
    while annulus_start_i > 0 and valid_ring_mask[annulus_start_i - 1]:
        annulus_start_i -= 1
    first_valid_r = float(r_frac[annulus_start_i])

    sc_med = float(np.median(sc_sm))
    sc_mad = max(0.12, float(np.median(np.abs(sc_sm - sc_med))) * 1.4826)

    rays = []
    for ang in peaks:
        # Allow closer angular separation (down to 8 deg, e.g. baro_02 342 vs 352 deg!)
        if any(_angular_diff(ang, r["angle_deg"]) < 8.0 for r in rays):
            continue

        # Allow +-1 deg tolerance per radius when tracing a thin slightly-off-pivot shaft
        cols3 = [(ang - 1) % 360, ang, (ang + 1) % 360]
        col_z = z[:, cols3].max(axis=1)
        col_sm = sm[:, cols3].max(axis=1)
        col_act = ((col_z >= 1.8) & (col_sm >= 6.5) & valid_ring_mask)

        # Find longest contiguous active radial run (tolerating tiny 3-bin gap from glare/crossing)
        best_run = 0
        run_start = run_end = 0
        cur_start = -1
        gap = 0
        for i in range(n_r):
            if col_act[i]:
                if cur_start < 0:
                    cur_start = i
                gap = 0
                if i - cur_start + 1 > best_run:
                    best_run = i - cur_start + 1
                    run_start, run_end = cur_start, i
            else:
                if cur_start >= 0:
                    gap += 1
                    if gap > 4:
                        cur_start = -1
                        gap = 0

        if best_run < 8:
            continue
        run_r_span = float(r_frac[run_end] - r_frac[run_start])
        tip_r = float(r_frac[run_end])
        start_r = float(r_frac[run_start])

        # Measure run span relative to the actual visible dial annulus (open-center barometers have smaller visible annulus!)
        visible_span = max(0.30, 0.88 - first_valid_r)
        rel_cov = run_r_span / visible_span
        max_allowed_start = max(0.38, first_valid_r + 0.14)
        if rel_cov < min_cov or tip_r < min_tip_r or start_r > max_allowed_start:
            continue

        # Reject broad shadows / open regions (true needles have FWHM <= max_fwhm at outer half of shaft)
        outer_r0 = max(run_start, int(round(run_start + 0.35 * (run_end - run_start))))
        outer_r1 = max(outer_r0 + 2, run_end)
        prof = np.median(sm[outer_r0:outer_r1, :], axis=0)
        pk_val = float(prof[ang])
        bg_val = float(np.median(prof))
        half_v = bg_val + 0.5 * max(0.0, pk_val - bg_val)
        wl = 0
        while wl < 25 and prof[(ang - wl) % 360] >= half_v:
            wl += 1
        wr = 0
        while wr < 25 and prof[(ang + wr) % 360] >= half_v:
            wr += 1
        fwhm = float(wl + wr - 1)
        if fwhm > max_fwhm:
            continue

        # Sub-degree parabolic refinement
        ym, y0, yp = float(sc_sm[(ang - 1) % 360]), float(sc_sm[ang]), float(sc_sm[(ang + 1) % 360])
        denom = ym - 2.0 * y0 + yp
        delta = max(-0.5, min(0.5, 0.5 * (ym - yp) / denom)) if abs(denom) > 1e-6 else 0.0
        ang_ref = (ang + delta) % 360.0
        peak_snr = (y0 - sc_med) / sc_mad

        # Measure actual radial signal density along the run
        run_cov = float(col_act[run_start:run_end + 1].mean())
        rays.append({
            "angle_deg": round(ang_ref, 2),
            "score": round(float(y0), 3),
            "snr": round(float(peak_snr), 2),
            "coverage": round(float(min(1.0, rel_cov)), 3),
            "run_density": round(run_cov, 3),
            "tip_r": round(float(tip_r), 3),
            "start_r": round(float(start_r), 3),
            "width_deg": round(float(fwhm), 1),
            "r_indices": (int(run_start), int(run_end)),
        })
        if len(rays) >= 8:
            break
    return rays


def _classify_ray_color(polar_bgr, polar_hsv, polar_lab, L_bg, a_bg, b_bg, ang_deg, r_start, r_end, dial_dark):
    """Classify pointer color ('black', 'white', 'red', 'gold', 'silver') from high-contrast shaft pixels."""
    a0 = int(round(ang_deg)) % 360
    cols = [(a0 + d) % 360 for d in (-1, 0, 1)]
    r0 = max(0, r_start + 1)
    r1 = max(r0 + 2, r_end)
    # Pick the single highest-contrast pixel among [-1, 0, +1] deg at each radius so dial bg doesn't dilute thin needles!
    sl_bgr = polar_bgr[r0:r1, cols, :].astype(np.float32)
    sl_hsv = polar_hsv[r0:r1, cols, :].astype(np.float32)
    sl_lab = polar_lab[r0:r1, cols, :].astype(np.float32)
    dL = np.abs(sl_lab[:, :, 0] - L_bg[r0:r1, :])
    dC = np.hypot(sl_lab[:, :, 1] - a_bg[r0:r1, :], sl_lab[:, :, 2] - b_bg[r0:r1, :])
    pick = np.argmax(dL + 1.5 * dC, axis=1)
    idx_r = np.arange(len(pick))
    bgr = sl_bgr[idx_r, pick]
    hsv = sl_hsv[idx_r, pick]
    lab = sl_lab[idx_r, pick]
    da = lab[:, 1] - a_bg[r0:r1, 0]
    db = lab[:, 2] - b_bg[r0:r1, 0]

    sat = hsv[:, 1]
    val = hsv[:, 2]
    b_ch, g_ch, r_ch = bgr[:, 0], bgr[:, 1], bgr[:, 2]
    top_k = max(3, len(sat) // 3)
    top_idx = np.argsort(sat)[-top_k:]
    sat_hi = float(np.median(sat[top_idx]))
    val_hi = float(np.median(val[top_idx]))
    da_hi = float(np.median(da[top_idx]))
    db_hi = float(np.median(db[top_idx]))
    r_ex = float(np.median((r_ch - np.maximum(g_ch, b_ch))[top_idx]))

    if sat_hi >= 50.0 and val_hi >= 55.0:
        if da_hi >= 16.0 and r_ex >= 26.0 and da_hi >= 0.85 * max(0.0, db_hi):
            return "red"
        if db_hi >= 10.0 or (sat_hi >= 55.0 and da_hi < 18.0):
            return "gold"

    if dial_dark:
        return "white" if float(np.percentile(val, 70)) >= 120.0 else "silver"
    return "black" if float(np.percentile(val, 30)) <= 105.0 else "silver"


def _suppress_counterweights(rays):
    """Suppress 180-degree opposite counterweight tails belonging to the same pointer."""
    kept = []
    # True needle tip reaches significantly further out toward the scale ring than its counterweight
    ordered = sorted(rays, key=lambda r: (r["tip_r"] * 2.2 + min(r["score"], 6.0) * 0.25 - r["width_deg"] * 0.03), reverse=True)
    for cand in ordered:
        is_tail = False
        for prev in kept:
            opp_err = abs(_angular_diff(cand["angle_deg"], prev["angle_deg"]) - 180.0)
            if opp_err <= 13.0:
                same_family = (cand["color_class"] == prev["color_class"]) or (
                    cand["color_class"] in ("black", "silver") and prev["color_class"] in ("black", "silver")
                )
                # Suppress 180-deg opposite tails: same color and not longer, OR substantially shorter,
                # OR much weaker signal-to-noise counterweight (e.g., dark tail opposite bright brass needle!)
                if (
                    (same_family and cand["tip_r"] <= prev["tip_r"] + 0.05)
                    or (cand["tip_r"] <= prev["tip_r"] - 0.08)
                    or (cand["snr"] <= 0.48 * prev["snr"] and cand["score"] <= 0.90 * prev["score"])
                ):
                    is_tail = True
                    break
        if not is_tail:
            kept.append(cand)
    return kept


def _paired_shafts(image, px, py, radius):
    """Find a fine dark hand and a warm marker even when the hub estimate is off.

    Sample parallel lines at each angle. The shaft must be darker than *both*
    flanks along its inner and outer halves. Require two differently coloured
    ridges whose axes intersect near the centre, not a shaft and its tail.
    """
    theta = np.deg2rad(np.arange(360, dtype=np.float32))[:, None, None]
    u, v = np.sin(theta), -np.cos(theta)
    along = np.linspace(.20, .84, 48, dtype=np.float32)[None, None, :]
    offsets = np.arange(-44, 45, dtype=np.float32)[None, :, None] * .005
    x = px + radius * (along * u - offsets * v)
    y = py + radius * (along * v + offsets * u)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    samples = cv2.remap(gray, x.reshape(360, -1), y.reshape(360, -1),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Flanks are 3.5% of a radius from the centreline.
    profiles = samples.reshape(x.shape).astype(np.float32)
    contrast = np.minimum(profiles[:, :-14], profiles[:, 14:]) - profiles[:, 7:-7]
    strength = np.clip(contrast / 26., 0, 1)
    support = np.minimum(strength[:, :, :24].mean(2), strength[:, :, 24:].mean(2))
    scores = .6 * strength.mean(2) + .4 * support
    axes = []
    for _ in range(4):
        i, j = np.unravel_index(scores.argmax(), scores.shape)
        score = float(scores[i, j])
        if score < .38:
            break
        scores[np.arange(i-5, i+6) % 360] = 0
        active = np.flatnonzero(strength[i, j] > .5)
        if len(active) < len(along[0, 0]) / 3:
            continue
        xx, yy = x[i, j+7, active], y[i, j+7, active]
        if np.any((xx < 0) | (yy < 0) | (xx >= image.shape[1]) | (yy >= image.shape[0])):
            continue
        colors = cv2.remap(image, xx, yy, cv2.INTER_LINEAR).reshape(-1, 3).astype(np.float32)
        b, g, r = np.median(colors, axis=0)
        # Only a consistent chromatic trace may bridge a gap across labels.
        # A coloured tip alone doesn't establish the identity of the shaft.
        if np.quantile(colors[:, 2] - colors[:, 0], .25) > 16 and r > g:
            color = "red" if r - max(g, b) > .3 * r else "gold"
        else:
            runs = np.split(active, np.flatnonzero(np.diff(active) > 3) + 1)
            active = max(runs, key=len)
            if len(active) < along.shape[2] / 3:
                continue
            color = "black"
        direction = np.array([u[i, 0, 0], v[i, 0, 0]])
        normal = np.array([-direction[1], direction[0]])
        offset = offsets[0, j+7, 0]
        noise = np.median(np.abs(contrast[:, j])) + 1.
        ray = dict(angle_deg=float(i), color_class=color, coverage=round(score, 3),
                   score=round(float(strength[i, j].mean()), 3),
                   snr=round(float(np.median(contrast[i, j, active]) / noise), 2))
        for prev, axis, dist, end in axes:
            if (prev["color_class"] == "black") == (color == "black"):
                continue
            if not 6 <= _angular_diff(prev["angle_deg"], i) <= 150:
                continue
            # A weak shadow parallel to the hand cannot supply the second tip.
            if prev["coverage"] + score < .95:
                continue
            lines = np.stack([axis, normal])
            delta = np.linalg.solve(lines, [dist, offset])
            if np.linalg.norm(delta) > 1/3:
                continue
            center = np.array([px, py]) + radius * delta
            lengths = [end - delta @ [axis[1], -axis[0]], along[0, 0, active[-1]] - delta @ direction]
            if not all(.50 <= length <= 1.2 for length in lengths):
                continue
            for item, length in zip((prev, ray), lengths):
                item["tip_r"] = round(float(length), 3)
            return float(center[0]), float(center[1]), [prev, ray]
        axes.append((ray, normal, offset, along[0, 0, active[-1]]))
    return None


def _angle_to_value(angle_deg, min_deg, max_deg, min_val, max_val, clockwise=True):
    if clockwise:
        span = (max_deg - min_deg) % 360.0
        span = 360.0 if span < 1e-3 else span
        rel = (angle_deg - min_deg) % 360.0
    else:
        span = (min_deg - max_deg) % 360.0
        span = 360.0 if span < 1e-3 else span
        rel = (min_deg - angle_deg) % 360.0
    if rel > span + 10.0 and (360.0 - rel) <= 10.0:
        rel = 0.0
    frac = rel / span
    if frac < -0.05 or frac > 1.05:
        return None
    frac = max(0.0, min(1.0, frac))
    return float(min_val + frac * (max_val - min_val))


def analyze_double_pointer(
    image,
    *,
    primary_color=None,
    scale_min_deg=None,
    scale_max_deg=None,
    scale_min_val=None,
    scale_max_val=None,
    clockwise=True,
    unit=None,
):
    """Detect two coaxial pointers and return angles, colors, roles, and optional calibrated values."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 48:
        return {
            "kind": "double_pointer",
            "instrument_type": "double_pointer_gauge",
            "status": "unreadable",
            "value": None,
            "unit": unit,
            "pointers": [],
            "num_pointers": 0,
            "confidence": 0.0,
            "reason": "invalid_image",
            "read_path": "double_pointer_polar",
            "alarm": None,
            "acceptance_passed": False,
        }

    h, w = image.shape[:2]
    cx, cy, R = _locate_dial_circle(image)
    px, py = _refine_pivot(image, cx, cy, R)
    polar_720, r_frac = _polar_unwrap(image, px, py, R, n_r=84, n_t=720)
    lab_720 = cv2.cvtColor(polar_720, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv_720 = cv2.cvtColor(polar_720, cv2.COLOR_BGR2HSV).astype(np.float32)

    L7, a7, b7 = lab_720[:, :, 0], lab_720[:, :, 1], lab_720[:, :, 2]
    sat7, hue7 = hsv_720[:, :, 1], hsv_720[:, :, 0]

    L_bg = np.median(L7, axis=1, keepdims=True)
    a_bg = np.median(a7, axis=1, keepdims=True)
    b_bg = np.median(b7, axis=1, keepdims=True)
    sat_bg = np.median(sat7, axis=1, keepdims=True)

    # Blend 85% circular local azimuthal median + 15% global ring median: cancels side-to-side lighting
    # gradients & textured metallic shading while suppressing achromatic shadow false positives.
    L_loc = np.repeat(_circular_local_median_360(L7[:, ::2]), 2, axis=1)
    a_loc = np.repeat(_circular_local_median_360(a7[:, ::2]), 2, axis=1)
    b_loc = np.repeat(_circular_local_median_360(b7[:, ::2]), 2, axis=1)
    sat_loc = np.repeat(_circular_local_median_360(sat7[:, ::2]), 2, axis=1)
    L_ref = 0.85 * L_loc + 0.15 * L_bg
    a_ref = 0.85 * a_loc + 0.15 * a_bg
    b_ref = 0.85 * b_loc + 0.15 * b_bg
    sat_ref = 0.85 * sat_loc + 0.15 * sat_bg

    # Evaluate outer clean scale annulus [0.45..0.82] to detect truly dark dials (e.g. black duplex_04, L~40)
    # vs dim metallic/silver dials (e.g. pg_13, L~95)
    outer_L = float(np.median(L_bg[(r_frac >= 0.45) & (r_frac <= 0.82)]))
    dial_dark = outer_L < 78.0

    # Valid contrast rings: on light/silver dials, mask out dark open mechanical cutouts (L_bg < 0.72 * outer_L)
    if dial_dark:
        valid_lum_rings = (L_bg[:, 0] < max(130.0, outer_L + 55.0))
    else:
        cutout_thr = min(115.0, max(72.0, outer_L * 0.72))
        valid_lum_rings = (L_bg[:, 0] >= cutout_thr) | (r_frac >= 0.54)
    valid_chr_rings = (r_frac >= 0.14) & ((L_bg[:, 0] >= 75.0) | (r_frac >= 0.44))

    # Compute 0.5-deg contrast maps first, then 2-bin MAX-POOL to 360 deg so 1-px yellow/gold/black needles stay razor sharp!
    dark_map = _maxpool_theta_360(np.maximum(0.0, L_ref - L7))
    light_map = _maxpool_theta_360(np.maximum(0.0, L7 - L_ref))

    d_ab7 = np.hypot(a7 - a_ref, b7 - b_ref)
    d_sat7 = np.maximum(0.0, sat7 - sat_ref)
    warm_shift7 = np.maximum(np.maximum(0.0, a7 - a_ref), np.maximum(0.0, b7 - b_ref))
    warm_hue7 = np.where((hue7 <= 46.0) | (hue7 >= 156.0), 1.0, 0.30).astype(np.float32)
    chroma_map = _maxpool_theta_360((0.60 * d_ab7 + 0.40 * warm_shift7 + 0.18 * d_sat7) * warm_hue7 * (sat7 >= 18.0).astype(np.float32))

    # Downsample polar color arrays to 360 by picking the higher-contrast sample of each 0.5-deg pair
    comb_720 = (np.abs(L7 - L_ref) + 1.6 * d_ab7).reshape(len(r_frac), 360, 2)
    pick2 = np.argmax(comb_720, axis=2)  # (n_r, 360) in {0, 1}
    rr_idx = np.arange(len(r_frac))[:, None]
    tt_idx = np.arange(360)[None, :] * 2 + pick2
    polar_bgr = polar_720[rr_idx, tt_idx]
    polar_lab = lab_720[rr_idx, tt_idx]
    polar_hsv = hsv_720[rr_idx, tt_idx]
    a_ch, b_ch = polar_lab[:, :, 1], polar_lab[:, :, 2]

    lum_rays = _score_polar_map(light_map if dial_dark else dark_map, r_frac, valid_lum_rings, min_cov=0.34, min_tip_r=0.52, max_fwhm=18.0)
    for r in lum_rays:
        r["channel"] = "light" if dial_dark else "dark"
        r["color_class"] = _classify_ray_color(polar_bgr, polar_hsv, polar_lab, L_bg, a_bg, b_bg, r["angle_deg"], r["r_indices"][0], r["r_indices"][1], dial_dark)

    chr_rays = _score_polar_map(chroma_map, r_frac, valid_chr_rings, min_cov=0.30, min_tip_r=0.50, max_fwhm=17.0)
    for r in chr_rays:
        r["channel"] = "chroma"
        c_cls = _classify_ray_color(polar_bgr, polar_hsv, polar_lab, L_bg, a_bg, b_bg, r["angle_deg"], r["r_indices"][0], r["r_indices"][1], dial_dark)
        if c_cls not in ("red", "gold"):
            a0 = int(round(r["angle_deg"])) % 360
            r0, r1 = r["r_indices"]
            da = float(np.median((a_ch - a_bg)[r0:max(r0 + 2, r1), a0]))
            db = float(np.median((b_ch - b_bg)[r0:max(r0 + 2, r1), a0]))
            c_cls = "red" if da > max(8.0, 0.85 * db) else "gold"
        r["color_class"] = c_cls

    lum_rays = _suppress_counterweights(lum_rays)
    chr_rays = _suppress_counterweights(chr_rays)

    # Merge luminance and chromatic rays
    merged = [dict(r) for r in lum_rays]
    for cr in chr_rays:
        matched = None
        for mr in merged:
            if _angular_diff(cr["angle_deg"], mr["angle_deg"]) <= 6.5:
                matched = mr
                break
        if matched is not None:
            # Always propagate stronger chromatic score/SNR when luminance & chromatic detect the same needle
            if cr["color_class"] == "red" and matched["color_class"] in ("black", "silver"):
                a0 = int(round(cr["angle_deg"])) % 360
                r0, r1 = matched["r_indices"]
                inner_dark = float(np.percentile(polar_hsv[r0:max(r0 + 2, int(r0 + 0.7 * (r1 - r0))), a0, 2], 25))
                if inner_dark < 65.0 and cr["tip_r"] > matched["tip_r"] + 0.015 and cr["snr"] >= 4.0:
                    merged.append(dict(cr))
                else:
                    matched["color_class"] = "red"
                    matched["score"] = max(matched["score"], cr["score"])
                    matched["snr"] = max(matched["snr"], cr["snr"])
            else:
                if cr["color_class"] in ("red", "gold") and matched["color_class"] == "silver":
                    matched["color_class"] = cr["color_class"]
                if matched["color_class"] == cr["color_class"]:
                    matched["score"] = max(matched["score"], cr["score"])
                    matched["snr"] = max(matched["snr"], cr["snr"])
        else:
            if cr["snr"] >= 3.6 and cr["score"] >= 2.05:
                merged.append(dict(cr))

    merged = _suppress_counterweights(merged)

    valid_rays = [r for r in merged if (r["snr"] >= 3.0 and r["score"] >= 0.90 and r["tip_r"] >= 0.50) or (r["snr"] >= 2.6 and r["score"] >= 6.0 and r["coverage"] >= 0.78 and r["tip_r"] >= 0.75)]
    valid_rays.sort(key=lambda r: (
        min(r["score"], 8.0) * 0.45 + r["tip_r"] * 1.5 + min(r["snr"], 18.0) * 0.08
        + (0.45 if r["color_class"] == "red" else 0.0)
        - max(0.0, r["width_deg"] - 8.0) * 0.12
    ), reverse=True)

    selected = []
    for r in valid_rays:
        if not selected:
            selected.append(r)
        elif len(selected) == 1:
            p0 = selected[0]
            # Suppress slightly off-pivot near-opposite counterweight tails (>= 150 deg apart, same dark/silver family)
            if (
                p0["color_class"] in ("black", "silver") and r["color_class"] in ("black", "silver")
                and _angular_diff(r["angle_deg"], p0["angle_deg"]) >= 150.0
                and r["tip_r"] <= p0["tip_r"] + 0.02
                and r["snr"] < 0.95 * p0["snr"]
            ):
                continue
            if r["channel"] == p0["channel"] and r["color_class"] == p0["color_class"]:
                # Same-color second pointer (e.g., two white duplex needles or two red contact needles)
                if r["score"] >= 0.40 * p0["score"] and r["coverage"] >= 0.36 and r["tip_r"] >= 0.56 and (
                    r["snr"] >= 4.0 or (r["color_class"] == "red" and r["snr"] >= 3.1 and r["score"] >= 4.0)
                ):
                    selected.append(r)
            else:
                # Full-diameter black live shaft paired with a vivid chromatic red/gold drag needle
                strong_black_with_chroma = (
                    p0["color_class"] in ("red", "gold") and p0["snr"] >= 6.0
                    and r["color_class"] == "black" and r["score"] >= 6.0 and r["coverage"] >= 0.78 and r["snr"] >= 2.6
                )
                if strong_black_with_chroma or (r["snr"] >= 3.5 and r["score"] >= 0.92 and r["coverage"] >= 0.32):
                    if r["color_class"] == "silver" and r["snr"] < 6.5:
                        continue
                    selected.append(r)
        if len(selected) >= 2:
            break

    recovered = None
    if len(selected) < 2 and not dial_dark:
        recovered = _paired_shafts(image, px, py, R)
        if recovered is not None:
            px, py, selected = recovered
    has_cal = all(v is not None for v in (scale_min_deg, scale_max_deg, scale_min_val, scale_max_val))
    pointers = []
    for r in selected:
        rad = math.radians(r["angle_deg"] - 90.0)
        tip_x = (px + r["tip_r"] * R * math.cos(rad)) / float(w)
        tip_y = (py + r["tip_r"] * R * math.sin(rad)) / float(h)
        val = (
            _angle_to_value(r["angle_deg"], float(scale_min_deg), float(scale_max_deg),
                            float(scale_min_val), float(scale_max_val), clockwise=clockwise)
            if has_cal else None
        )
        pointers.append({
            "angle_deg": r["angle_deg"],
            "color_class": r["color_class"],
            "length_ratio": r["tip_r"],
            "coverage": r["coverage"],
            "snr": r["snr"],
            "score": r["score"],
            "pivot_xy_normalized": [round(px / float(w), 4), round(py / float(h), 4)],
            "tip_xy_normalized": [round(max(0.0, min(1.0, tip_x)), 4), round(max(0.0, min(1.0, tip_y)), 4)],
            "value": round(val, 4) if val is not None else None,
        })

    bbox = [
        round(max(0.0, (cx - R) / float(w)), 4),
        round(max(0.0, (cy - R) / float(h)), 4),
        round(min(1.0, (cx + R) / float(w)), 4),
        round(min(1.0, (cy + R) / float(h)), 4),
    ]

    if len(pointers) < 2:
        return {
            "kind": "double_pointer",
            "instrument_type": "double_pointer_gauge",
            "status": "unreadable",
            "value": None,
            "unit": unit,
            "pointers": pointers,
            "num_pointers": len(pointers),
            "primary_index": 0 if len(pointers) == 1 else None,
            "confidence": round(min(0.95, pointers[0]["snr"] / 14.0), 3) if pointers else 0.0,
            "reason": "single_pointer_only" if len(pointers) == 1 else "no_pointers_detected",
            "read_path": "double_pointer_polar",
            "bbox": bbox,
            "dial_circle": [round(cx, 1), round(cy, 1), round(R, 1)],
            "pivot_xy": [round(px, 1), round(py, 1)],
            "alarm": None,
            "acceptance_passed": False,
        }

    # Disambiguate primary vs secondary pointer
    primary_idx = None
    p0, p1 = pointers[0], pointers[1]
    if primary_color is not None:
        want = str(primary_color).strip().lower()
        m0 = p0["color_class"] == want
        m1 = p1["color_class"] == want
        if m0 and not m1:
            primary_idx = 0
        elif m1 and not m0:
            primary_idx = 1
    else:
        c0, c1 = p0["color_class"], p1["color_class"]
        if c0 != c1:
            if c0 in ("black", "white") and c1 in ("gold", "red", "silver"):
                primary_idx = 0
            elif c1 in ("black", "white") and c0 in ("gold", "red", "silver"):
                primary_idx = 1
            elif c0 == "red" and c1 == "gold":
                primary_idx = 0
            elif c1 == "red" and c0 == "gold":
                primary_idx = 1
        elif abs(p0["length_ratio"] - p1["length_ratio"]) >= 0.16:
            primary_idx = 0 if p0["length_ratio"] > p1["length_ratio"] else 1

    if primary_idx == 1:
        pointers = [pointers[1], pointers[0]]
        primary_idx = 0

    for i, ptr in enumerate(pointers):
        ptr["role"] = f"pointer_{i + 1}" if primary_idx is None else ("primary" if i == primary_idx else "secondary")

    conf = round(min(0.98, 0.45 + 0.04 * min(pointers[0]["snr"], pointers[1]["snr"])), 3)

    if primary_idx is None:
        return {
            "kind": "double_pointer",
            "instrument_type": "double_pointer_gauge",
            "status": "unreadable",
            "value": None,
            "unit": unit,
            "pointers": pointers,
            "num_pointers": 2,
            "primary_index": None,
            "confidence": conf,
            "reason": "dual_pointer_ambiguous",
            "read_path": "double_pointer_polar",
            "bbox": bbox,
            "dial_circle": [round(cx, 1), round(cy, 1), round(R, 1)],
            "pivot_xy": [round(px, 1), round(py, 1)],
            "alarm": None,
            "acceptance_passed": False,
        }

    return {
        "kind": "double_pointer",
        "instrument_type": "double_pointer_gauge",
        "status": "candidate",
        "value": pointers[0]["value"],
        "secondary_value": pointers[1]["value"],
        **({"review_required": True, "angle_evidence": "intersecting_shafts"} if recovered else {}),
        "unit": unit,
        "pointers": pointers,
        "num_pointers": 2,
        "primary_index": 0,
        "confidence": conf,
        "reason": None,
        "read_path": "double_pointer_polar",
        "bbox": bbox,
        "dial_circle": [round(cx, 1), round(cy, 1), round(R, 1)],
        "pivot_xy": [round(px, 1), round(py, 1)],
        "alarm": None,
        "acceptance_passed": False,
    }


class DoublePointerReader:
    """Zero-shot reader for dual-pointer / compound analog gauges."""

    def __init__(self, *, primary_color=None, scale_min_deg=None, scale_max_deg=None,
                 scale_min_val=None, scale_max_val=None, clockwise=True, unit=None):
        self.primary_color = primary_color
        self.scale_min_deg = scale_min_deg
        self.scale_max_deg = scale_max_deg
        self.scale_min_val = scale_min_val
        self.scale_max_val = scale_max_val
        self.clockwise = bool(clockwise)
        self.unit = unit

    def read_frame(self, image, kind="double_pointer", **overrides):
        kw = {
            "primary_color": self.primary_color,
            "scale_min_deg": self.scale_min_deg,
            "scale_max_deg": self.scale_max_deg,
            "scale_min_val": self.scale_min_val,
            "scale_max_val": self.scale_max_val,
            "clockwise": self.clockwise,
            "unit": self.unit,
        }
        kw.update(overrides)
        return analyze_double_pointer(image, **kw)

    def read(self, source, kind="double_pointer", **overrides):
        if isinstance(source, np.ndarray):
            return self.read_frame(source, kind=kind, **overrides)
        img = cv2.imdecode(np.frombuffer(Path(source).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Cannot decode double pointer image")
        return self.read_frame(img, kind=kind, **overrides)
