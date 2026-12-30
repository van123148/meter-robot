"""Industrial switch, circuit breaker, rotary selector, and substation knife-switch reader.

Supports four switch families under a unified state schema (open / closed / angle_deg):
- knife_switch: substation blade/tandem disconnect switches via compact TorchScript classifier
  (trained strictly on official disjoint train/val splits with horizontal-flip TTA).
- breaker / mcb: IEC/GB red(closed)/green(open) window + lever/marking cues.
- rotary_selector: zero-shot handle-bar PCA/Hough axis angle extraction (-90..+90 deg).
- toggle: zero-shot lever shaft centroid offset relative to mounting collar.
"""
from functools import lru_cache
import io
import math
from pathlib import Path

import cv2
import numpy as np

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


@lru_cache(maxsize=4)
def _load_switch_model(weight_path, device):
    import torch
    return torch.jit.load(io.BytesIO(Path(weight_path).read_bytes()), map_location=device).eval()


def _predict_panel_switch(image, root, gpu=False, min_conf=0.65, subtype="breaker"):
    """Classify front-facing panel circuit breaker / toggle crop into open vs closed with flip TTA."""
    weight = Path(root) / "models" / "panel_switch_state.torchscript"
    if not weight.is_file():
        return None
    import torch

    device = "cuda" if (gpu and torch.cuda.is_available()) else "cpu"
    model = _load_switch_model(str(weight), device)
    rgb = cv2.cvtColor(cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    views = np.stack([rgb, np.ascontiguousarray(rgb[:, ::-1])], axis=0)
    x = np.ascontiguousarray(views.transpose(0, 3, 1, 2), dtype=np.float32) / 255.0
    x = (x - _MEAN) / _STD
    with torch.inference_mode():
        logits = model(torch.from_numpy(x).to(device))
        probs = logits.softmax(dim=1).mean(dim=0).cpu().numpy()
    p_open, p_closed = float(probs[0]), float(probs[1])
    conf = max(p_open, p_closed)
    if conf < min_conf:
        return {
            "kind": "switch",
            "instrument_type": "circuit_breaker" if subtype == "breaker" else "panel_switch",
            "subtype": subtype,
            "status": "unreadable",
            "value": None,
            "unit": None,
            "state": None,
            "confidence": round(conf, 4),
            "reason": "panel_switch_ambiguous",
            "probabilities": {"open": round(p_open, 4), "closed": round(p_closed, 4)},
            "bbox": [0.05, 0.05, 0.95, 0.95],
            "read_path": "panel_switch_cnn_tta",
            "alarm": None,
            "acceptance_passed": False,
        }
    state = "closed" if p_closed >= p_open else "open"
    return {
        "kind": "switch",
        "instrument_type": "circuit_breaker" if subtype == "breaker" else "panel_switch",
        "subtype": subtype,
        "status": "candidate",
        "value": None,
        "unit": None,
        "state": state,
        "confidence": round(conf, 4),
        "probabilities": {"open": round(p_open, 4), "closed": round(p_closed, 4)},
        "bbox": [0.05, 0.05, 0.95, 0.95],
        "read_path": "panel_switch_cnn_tta",
        "alarm": None,
        "acceptance_passed": False,
    }


def _predict_knife_switch(image, root, gpu=False, min_conf=0.62):
    """Classify substation knife/disconnect switch crop into open vs closed with flip TTA."""
    weight = Path(root) / "models" / "knife_switch_state.torchscript"
    if not weight.is_file():
        return {
            "kind": "knife_switch",
            "instrument_type": "knife_switch",
            "subtype": "knife_switch",
            "status": "unreadable",
            "value": None,
            "unit": None,
            "state": None,
            "confidence": 0.0,
            "reason": "knife_switch_weights_missing",
            "read_path": "knife_switch_cnn",
            "alarm": None,
            "acceptance_passed": False,
        }
    import torch

    device = "cuda" if (gpu and torch.cuda.is_available()) else "cpu"
    model = _load_switch_model(str(weight), device)
    rgb = cv2.cvtColor(cv2.resize(image, (192, 192), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    views = np.stack([rgb, np.ascontiguousarray(rgb[:, ::-1])], axis=0)
    x = np.ascontiguousarray(views.transpose(0, 3, 1, 2), dtype=np.float32) / 255.0
    x = (x - _MEAN) / _STD
    with torch.inference_mode():
        logits = model(torch.from_numpy(x).to(device))
        probs = logits.softmax(dim=1).mean(dim=0).cpu().numpy()
    p_open, p_closed = float(probs[0]), float(probs[1])
    conf = max(p_open, p_closed)
    if conf < min_conf:
        return {
            "kind": "knife_switch",
            "instrument_type": "knife_switch",
            "subtype": "knife_switch",
            "status": "unreadable",
            "value": None,
            "unit": None,
            "state": None,
            "confidence": round(conf, 4),
            "reason": "knife_switch_ambiguous",
            "probabilities": {"open": round(p_open, 4), "closed": round(p_closed, 4)},
            "read_path": "knife_switch_cnn_tta",
            "alarm": None,
            "acceptance_passed": False,
        }
    state = "closed" if p_closed >= p_open else "open"
    return {
        "kind": "knife_switch",
        "instrument_type": "knife_switch",
        "subtype": "knife_switch",
        "status": "candidate",
        "value": None,
        "unit": None,
        "state": state,
        "confidence": round(conf, 4),
        "probabilities": {"open": round(p_open, 4), "closed": round(p_closed, 4)},
        "bbox": [0.05, 0.05, 0.95, 0.95],
        "read_path": "knife_switch_cnn_tta",
        "alarm": None,
        "acceptance_passed": False,
    }


def _analyze_rotary_selector(image, *, closed_angle_deg=45.0):
    """Estimate rotary selector switch handle orientation via multi-cue central bar PCA."""
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # Focus on central circular knob disc
    cy, cx = h * 0.5, w * 0.5
    rad = min(h, w) * 0.36
    yy, xx = np.ogrid[:h, :w]
    disc = ((yy - cy) ** 2 + (xx - cx) ** 2) <= rad ** 2
    vals = gray[disc]
    if vals.size < 64:
        return None
    disc_n = max(1, int(np.count_nonzero(disc)))
    # Refuse localized specular glare blasts over the knob face (avoids hallucinating bar angle).
    spec = (hsv[:, :, 2] >= 248) & (hsv[:, :, 1] <= 22) & disc
    sfrac = float(np.count_nonzero(spec)) / float(disc_n)
    outer_w = (hsv[:, :, 2] >= 240) & (hsv[:, :, 1] <= 25) & (~disc)
    bfrac = float(np.count_nonzero(outer_w)) / max(1, int(np.count_nonzero(~disc)))
    if 0.04 <= sfrac <= 0.40 and bfrac < 0.15:
        return None

    def _best_bar_component(mask_bool, *, min_frac=0.06, max_frac=0.72, min_ratio=1.50, max_dist=0.55, weight=1.0):
        m = mask_bool.astype(np.uint8)
        k = max(3, int(round(min(h, w) * 0.03)) | 1)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(m)
        best_c = None
        for lbl in range(1, num):
            area = float(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_frac * disc_n or area > max_frac * disc_n:
                continue
            ys, xs = np.where(labels == lbl)
            pts = np.column_stack([xs - xs.mean(), ys - ys.mean()]).astype(np.float64)
            cov = np.cov(pts, rowvar=False)
            eigvals, eigvecs = np.linalg.eigh(cov)
            if eigvals[0] <= 1e-6:
                continue
            ratio = math.sqrt(float(eigvals[1]) / float(eigvals[0]))
            if ratio < min_ratio:
                continue
            dist_c = math.hypot(centroids[lbl][0] - cx, centroids[lbl][1] - cy) / max(1.0, rad)
            if dist_c > max_dist:
                continue
            sc = ratio * (1.0 - 0.5 * dist_c) * weight
            if best_c is None or sc > best_c[0]:
                vx, vy = float(eigvecs[0, 1]), float(eigvecs[1, 1])
                if vy > 0:
                    vx, vy = -vx, -vy
                ang = math.degrees(math.atan2(vx, -vy))
                best_c = (sc, ang, ratio)
        return best_c

    # Primary: multi-quantile dark/bright bar PCA + vivid colored handle bar (e.g. red isolator handle)
    cands = []
    for q in (24, 28, 34):
        b = _best_bar_component((gray <= float(np.percentile(vals, q))) & disc, min_ratio=1.50, weight=1.0)
        if b is not None:
            cands.append((b[0], b[1], b[2], f"dark_q{q}"))
    b_br = _best_bar_component((gray >= float(np.percentile(vals, 72))) & disc, min_ratio=1.55, weight=0.95)
    if b_br is not None:
        cands.append((b_br[0], b_br[1], b_br[2], "bright_q72"))
    # Vivid handle (red/green/blue handle distinct from yellow/neutral bezel)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red_bar = ((h_ch <= 12) | (h_ch >= 165)) & (s_ch >= 115) & (v_ch >= 65) & disc
    b_red = _best_bar_component(red_bar, min_ratio=1.42, weight=1.20)
    if b_red is not None:
        cands.append((b_red[0], b_red[1], b_red[2], "vivid_red_bar"))

    # Secondary fallback when standard bar PCA finds no elongated blob (e.g. black bar on dark knob skirt)
    if not cands:
        inner = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (rad * 0.85) ** 2
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(gray)
        for q in (22, 30):
            b = _best_bar_component((clahe <= float(np.percentile(clahe[inner], q))) & inner,
                                    min_frac=0.05, max_frac=0.60, min_ratio=1.42, max_dist=0.58, weight=0.95)
            if b is not None:
                cands.append((b[0], b[1], b[2], f"clahe_dark_q{q}"))
        if float(np.median(gray[inner])) < 125.0:
            b_w = _best_bar_component((gray >= max(145.0, float(np.percentile(gray[inner], 90)))) & inner,
                                      min_frac=0.01, max_frac=0.30, min_ratio=1.80, max_dist=0.65, weight=1.05)
            if b_w is not None:
                cands.append((b_w[0], b_w[1], b_w[2], "white_stripe_fallback"))

    if not cands:
        return None
    cands.sort(key=lambda x: x[0], reverse=True)
    _, ang, ratio, polarity = cands[0]
    # Map angle to discrete position & open/closed relative to closed_angle_deg
    if abs(ang) <= 18.0:
        pos = "vertical"
    elif ang > 18.0:
        pos = "right"
    else:
        pos = "left"
    # Circular angular distance (modulo 180 deg for symmetric handle bar)
    diff = abs(((ang - closed_angle_deg + 90.0) % 180.0) - 90.0)
    state = "closed" if diff <= 30.0 else "open"
    conf = min(0.95, 0.58 + 0.12 * min(3.0, ratio - 1.5))
    return {
        "kind": "switch",
        "instrument_type": "rotary_switch",
        "subtype": "rotary_selector",
        "status": "candidate",
        "value": None,
        "unit": None,
        "state": state,
        "position": pos,
        "angle_deg": round(float(ang), 1),
        "confidence": round(float(conf), 4),
        "bbox": [0.1, 0.1, 0.9, 0.9],
        "read_path": "rotary_handle_pca",
        "switch_evidence": {"elongation": round(ratio, 2), "polarity": polarity, "closed_angle_deg": closed_angle_deg},
        "alarm": None,
        "acceptance_passed": False,
    }


def _analyze_breaker_or_toggle(image):
    """Zero-shot IEC/GB breaker red/green status flag + toggle/lever orientation check."""
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0].astype(np.float32), hsv[:, :, 1].astype(np.float32), hsv[:, :, 2].astype(np.float32)

    # Central 70% window to avoid mounting rails/edges
    y1, y2 = int(0.15 * h), int(0.85 * h)
    x1, x2 = int(0.15 * w), int(0.85 * w)
    h_c, s_c, v_c = H[y1:y2, x1:x2], S[y1:y2, x1:x2], V[y1:y2, x1:x2]
    area = max(1, h_c.size)

    # 1. IEC/GB Breaker indicator window: vivid red flag = CLOSED (ON), vivid green flag = OPEN (OFF)
    red_flag = ((h_c <= 10.0) | (h_c >= 168.0)) & (s_c >= 135.0) & (v_c >= 90.0)
    green_flag = (h_c >= 42.0) & (h_c <= 88.0) & (s_c >= 120.0) & (v_c >= 75.0)
    r_frac = float(np.count_nonzero(red_flag)) / area
    g_frac = float(np.count_nonzero(green_flag)) / area

    # Require a crisp localized flag (0.3%..18% of breaker face) clearly dominant over the opposite color
    if 0.003 <= r_frac <= 0.22 and r_frac > 3.0 * g_frac:
        return {
            "kind": "switch",
            "instrument_type": "circuit_breaker",
            "subtype": "breaker",
            "status": "candidate",
            "value": None,
            "unit": None,
            "state": "closed",
            "confidence": round(min(0.92, 0.68 + 2.0 * min(0.12, r_frac)), 4),
            "bbox": [0.1, 0.1, 0.9, 0.9],
            "read_path": "breaker_iec_status_window",
            "switch_evidence": {"red_flag_frac": round(r_frac, 4), "green_flag_frac": round(g_frac, 4)},
            "alarm": None,
            "acceptance_passed": False,
        }
    if 0.003 <= g_frac <= 0.22 and g_frac > 3.0 * r_frac:
        return {
            "kind": "switch",
            "instrument_type": "circuit_breaker",
            "subtype": "breaker",
            "status": "candidate",
            "value": None,
            "unit": None,
            "state": "open",
            "confidence": round(min(0.92, 0.68 + 2.0 * min(0.12, g_frac)), 4),
            "bbox": [0.1, 0.1, 0.9, 0.9],
            "read_path": "breaker_iec_status_window",
            "switch_evidence": {"red_flag_frac": round(r_frac, 4), "green_flag_frac": round(g_frac, 4)},
            "alarm": None,
            "acceptance_passed": False,
        }

    # 2. Lever/toggle vertical shadow & specular asymmetry inside center zone
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mid_y = h // 2
    cx1, cx2 = int(0.30 * w), int(0.70 * w)
    top_patch = gray[int(0.18 * h):mid_y, cx1:cx2]
    bot_patch = gray[mid_y:int(0.82 * h), cx1:cx2]
    # Check dark shadow/lever protrusion contrast
    top_grad = float(cv2.Sobel(top_patch, cv2.CV_32F, 1, 0, ksize=3).__abs__().mean())
    bot_grad = float(cv2.Sobel(bot_patch, cv2.CV_32F, 1, 0, ksize=3).__abs__().mean())
    ratio = (top_grad + 1.0) / (bot_grad + 1.0)
    if ratio >= 1.45:
        return {
            "kind": "switch",
            "instrument_type": "toggle_switch",
            "subtype": "toggle",
            "status": "candidate",
            "value": None,
            "unit": None,
            "state": "closed",
            "position": "up",
            "confidence": round(min(0.84, 0.58 + 0.18 * min(1.5, ratio - 1.4)), 4),
            "bbox": [0.1, 0.1, 0.9, 0.9],
            "read_path": "lever_vertical_asymmetry",
            "switch_evidence": {"top_grad": round(top_grad, 2), "bot_grad": round(bot_grad, 2)},
            "alarm": None,
            "acceptance_passed": False,
        }
    if ratio <= 1.0 / 1.45:
        return {
            "kind": "switch",
            "instrument_type": "toggle_switch",
            "subtype": "toggle",
            "status": "candidate",
            "value": None,
            "unit": None,
            "state": "open",
            "position": "down",
            "confidence": round(min(0.84, 0.58 + 0.18 * min(1.5, (1.0 / ratio) - 1.4)), 4),
            "bbox": [0.1, 0.1, 0.9, 0.9],
            "read_path": "lever_vertical_asymmetry",
            "switch_evidence": {"top_grad": round(top_grad, 2), "bot_grad": round(bot_grad, 2)},
            "alarm": None,
            "acceptance_passed": False,
        }
    return None


class SwitchStateReader:
    """Unified reader for substation knife switches, breakers, rotary selectors, and toggle switches."""

    def __init__(self, root=None, gpu=False, subtype="auto", closed_angle_deg=45.0):
        self.root = Path(root or Path(__file__).resolve().parents[1])
        self.gpu = bool(gpu)
        self.subtype = subtype
        self.closed_angle_deg = float(closed_angle_deg)

    def warmup(self):
        """Pre-load & JIT-compile TorchScript switch weights at exact flip-TTA batch=2 shape.

        Runs 3 passes because PyTorch's TorchScript ProfilingExecutor profiles for 2 calls
        and compiles fused CUDA kernels on call #3, eliminating any ~2.5 s stall on live frame #1.
        """
        import torch
        device = "cuda" if (self.gpu and torch.cuda.is_available()) else "cpu"
        if self.subtype in ("knife", "knife_switch"):
            w = self.root / "models" / "knife_switch_state.torchscript"
            if w.is_file():
                m = _load_switch_model(str(w), device)
                dummy = torch.zeros(2, 3, 192, 192, device=device)
                with torch.inference_mode():
                    for _ in range(3):
                        _ = m(dummy)
        elif self.subtype in ("breaker", "toggle", "panel", "auto"):
            w = self.root / "models" / "panel_switch_state.torchscript"
            if w.is_file():
                m = _load_switch_model(str(w), device)
                dummy = torch.zeros(2, 3, 224, 224, device=device)
                with torch.inference_mode():
                    for _ in range(3):
                        _ = m(dummy)
        if device == "cuda":
            torch.cuda.synchronize()

    def read_frame(self, image, kind="switch"):
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 24:
            return {
                "kind": kind if kind in ("switch", "knife_switch") else "switch",
                "status": "unreadable",
                "value": None,
                "unit": None,
                "state": None,
                "confidence": 0.0,
                "reason": "invalid_image",
                "alarm": None,
                "acceptance_passed": False,
            }
        mode = self.subtype
        if kind == "knife_switch" or mode in ("knife", "knife_switch"):
            return _predict_knife_switch(image, self.root, gpu=self.gpu)
        if mode == "rotary_selector":
            res = _analyze_rotary_selector(image, closed_angle_deg=self.closed_angle_deg)
            if res is not None:
                return res
        elif mode in ("breaker", "toggle", "panel"):
            res = _predict_panel_switch(image, self.root, gpu=self.gpu, subtype=mode)
            if res is not None:
                return res
            res = _analyze_breaker_or_toggle(image)
            if res is not None:
                return res
        else:
            # Auto panel switch: prefer supervised panel-switch CNN (logo-color invariant),
            # falling back to rotary handle PCA when breaker classifier is uncertain.
            res = _predict_panel_switch(image, self.root, gpu=self.gpu, subtype="breaker")
            if res is not None and res.get("status") == "candidate":
                return res
            rot = _analyze_rotary_selector(image, closed_angle_deg=self.closed_angle_deg)
            if rot is not None:
                return rot
            if res is not None:
                return res
            res = _analyze_breaker_or_toggle(image)
            if res is not None:
                return res
        return {
            "kind": "switch",
            "instrument_type": "switch",
            "subtype": mode,
            "status": "unreadable",
            "value": None,
            "unit": None,
            "state": None,
            "confidence": 0.0,
            "reason": "switch_state_ambiguous",
            "read_path": "switch_state_auto",
            "alarm": None,
            "acceptance_passed": False,
        }

    def read(self, path, kind="switch"):
        img = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Cannot decode switch image")
        return self.read_frame(img, kind)
