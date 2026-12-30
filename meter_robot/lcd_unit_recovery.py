"""Recover visibly displayed LCD/VFD unit annunciators or zero-shot rotary-switch units for DMMs.

Strictly avoids guessing units on blank LCD crops without visible controls and never runs on
unitless industrial 7-segment LED panels.
"""
import re

import cv2
import numpy as np

from .dmm_rotary_unit import estimate_lcd_tilt_deg, recover_rotary_selector_unit
from .lcd_annunciator import classify_unit as classify_annunciator_glyph
from .lcd_register_evidence import extend_pane, pane_for, read_legend
from .measurement_units import UNIT_QUANTITY, inspection_result
from .unit_print import check_prefix, letter as classify_unit_letter


_LED_PREFIXES = ("led_", "industrial_led")
_VFD_UNIT_RE = re.compile(
    r"^(?:(m|k|M|u|µ|μ)?([VA])(?:DC|AC)?|(k|M)?(?:Hz|Ω|Ohm)|(n|u|µ|μ|m|p)F)$"
)


def _normalize_vfd_token(raw):
    s = raw.strip().strip("'\"`.,:;").replace(" ", "")
    # Common VFD dot-matrix OCR confusions for "VDC" / "VAC" (e.g. "VbC", "vBC", "VHC", "VOC", "VIC").
    if re.fullmatch(r"[vV][bBD0OHh1iIl][cC]", s):
        return "V"
    if re.fullmatch(r"[mM][vV][bBD0OHh1iIl][cC]", s):
        return "mV"
    if re.fullmatch(r"[vV][A4][cC]", s):
        return "V"
    if re.fullmatch(r"[mM][vV][A4][cC]", s):
        return "mV"
    if re.fullmatch(r"[aA][bBD0OHh1iIl][cC]", s):
        return "A"
    if re.fullmatch(r"[mM][aA][bBD0OHh1iIl][cC]", s):
        return "mA"
    m = _VFD_UNIT_RE.fullmatch(s)
    if not m:
        return None
    if m.group(2):
        pref = (m.group(1) or "").replace("u", "µ").replace("μ", "µ")
        return pref + m.group(2)
    if s.endswith(("Hz",)):
        return (m.group(3) or "") + "Hz"
    if s.endswith(("Ω", "Ohm")):
        return (m.group(3) or "") + "Ω"
    if m.group(4):
        return m.group(4).replace("u", "µ").replace("μ", "µ") + "F"
    return None


def _glass_and_row_px(image, result):
    h, w = image.shape[:2]
    bb = result.get("primary_row_bbox") or result.get("reading_bbox") or result.get("bbox")
    if bb is None:
        return None
    bx = np.clip(np.asarray(bb, dtype=float), 0.0, 1.0) * [w, h, w, h]
    bw, bh = bx[2] - bx[0], bx[3] - bx[1]
    if bh < 10 or bw < 14:
        return None
    sb = result.get("screen_bbox")
    if sb is not None:
        gx = np.clip(np.asarray(sb, dtype=float), 0.0, 1.0) * [w, h, w, h]
    else:
        # Without an explicit screen_bbox, only treat the full image as the screen
        # when the main digit row already occupies a large share of the frame.
        if bw < 0.25 * w or bh < 0.18 * h:
            return None
        gx = np.array([0.0, 0.0, float(w), float(h)])
    gl, gt, gr, gb = np.rint(gx).astype(int)
    gl, gt = max(0, gl), max(0, gt)
    gr, gb = min(w, gr), min(h, gb)
    if gr - gl < 20 or gb - gt < 16:
        return None
    return np.array([gl, gt, gr, gb], dtype=int), bx


def _recover_tight_row_display_ink(image, glass, result, digital_reader):
    """Run display_ink legend check against tight primary_row_bbox when result['bbox'] was oversized."""
    prow = result.get("primary_row_bbox")
    if prow is None or getattr(digital_reader, "display_ink", None) is None:
        return None
    pane = pane_for(image, None, result)
    if pane is None:
        return None
    rloc = pane.local(prow)
    leg = read_legend(digital_reader, pane, rloc, None)
    ubox = None
    if leg is not None:
        u, lbox, prob, _ = leg
        ubox = pane.global_box(lbox)
    else:
        wider = extend_pane(image, None, result)
        if wider is None:
            return None
        leg = read_legend(digital_reader, wider, wider.local(prow), None)
        if leg is None:
            return None
        u, lbox, prob, _ = leg
        ubox = wider.global_box(lbox)

    if u not in UNIT_QUANTITY:
        return None
    # Single-letter 'V', 'A', 'F' can match tilted dark bezel corners inside an axis-aligned glass box;
    # require upright screen (< 6 deg tilt), very high probability, and VoltageLegend support for 'V'.
    if u in ("V", "A", "F"):
        if prob < 0.96:
            return None
        tilt_deg = estimate_lcd_tilt_deg(image, result.get("screen_bbox") or prow)
        if abs(tilt_deg) >= 6.0:
            return None
        if u == "V":
            vleg = getattr(digital_reader, "voltage_legend", None)
            if vleg is None or vleg.model is None:
                return None
            gl, gt, gr, gb = glass
            hits = vleg.read(image[gt:gb, gl:gr])
            if not any(nm == "V" and cf >= 0.32 for nm, cf, _ in hits):
                return None
        else:
            return None
    return u, ubox, "complete_lcd_unit_glyph"


def _recover_emissive_right_unit(image, glass, bx, digital_reader, ocr_provider):
    """Recover bright-on-dark units (VFD 'VDC' or inverted blue OLED/LCD 'V') to the right of digits."""
    gl, gt, gr, gb = glass
    bl, bt, br, bb = np.rint(bx).astype(int)
    dh = max(8, bb - bt)

    # Verify bright-on-dark polarity inside the glass.
    screen = image[gt:gb, gl:gr]
    gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
    d_roi = gray[max(0, bt - gt):min(gb - gt, bb - gt), max(0, bl - gl):min(gr - gl, br - gl)]
    if d_roi.size < 16:
        return None
    bg_med = float(np.median(gray))
    fg_hi = float(np.percentile(d_roi, 95))
    if bg_med > 115 or fg_hi - bg_med < 45:
        return None

    # Crop right of the main digit row, still inside the glass; if digit bbox enclosed an OLED border box
    # up to gr, inspect the rightmost 24% interior strip of the glass.
    rl = max(gl, br - int(0.03 * dh))
    rr = min(gr, br + int(3.2 * dh))
    if rr - rl < max(8, int(0.18 * dh)) and (gr - gl) > 2.2 * dh:
        rl = max(gl, gr - int(0.24 * (gr - gl)))
        rr = gr
    rt = max(gt, bt - int(0.18 * dh))
    rb = min(gb, bb + int(0.15 * dh))
    if rr - rl < max(8, int(0.18 * dh)) or rb - rt < 10:
        return None
    zone = image[rt:rb, rl:rr]
    zgray = cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY)
    zmax = float(np.percentile(zgray, 99.2))
    if zmax < bg_med + 0.35 * (fg_hi - bg_med):
        return None

    h, w = image.shape[:2]
    # 1. Check isolated bright glyph right of digits via annunciator / display_ink classifier.
    thresh = bg_med + 0.40 * (fg_hi - bg_med)
    mask = (zgray > thresh).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    glyphs = []
    for idx, (x, y, sw, sh, area) in enumerate(stats[1:], 1):
        if sw > 0.80 * mask.shape[1] or sh > 0.85 * mask.shape[0]:
            continue
        if (0.14 * dh <= sh <= 0.72 * dh and 0.08 * dh <= sw <= 0.72 * dh and
                sh >= 5 and sw >= 4 and area >= 0.14 * sw * sh and x + sw < mask.shape[1]):
            glyphs.append((x, y, sw, sh, idx))
    if len(glyphs) == 1:
        x, y, sw, sh, idx = glyphs[0]
        gmask = (labels[y:y + sh, x:x + sw] == idx)
        ch = classify_annunciator_glyph(gmask)
        if ch not in ("V", "A") and hasattr(digital_reader, "display_ink") and digital_reader.display_ink is not None:
            tok, prob, _ = digital_reader.display_ink.classify([(gmask * 255).astype(np.uint8)])[0]
            if tok in ("V", "A", "Ω") and prob >= 0.88:
                ch = tok
        if ch in ("V", "A", "Ω"):
            ubox = [(rl + x) / w, (rt + y) / h, (rl + x + sw) / w, (rt + y + sh) / h]
            return ch, ubox, "emissive_right_annunciator"

    # 2. OCR on inverted clean bright-on-dark zone (raw + dot-matrix-bridged, including split 'V'+'DC').
    ocr = ocr_provider() if callable(ocr_provider) else ocr_provider
    if ocr is not None:
        norm = np.clip(
            255.0 - np.maximum(0.0, zgray.astype(np.float32) - bg_med) * (255.0 / max(1.0, fg_hi - bg_med)),
            0, 255,
        ).astype(np.uint8)
        scale = min(4.0, max(2.0, 96.0 / max(1, zone.shape[0])))
        big = cv2.resize(
            norm,
            (max(1, round(zone.shape[1] * scale)), max(1, round(zone.shape[0] * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
        big = cv2.copyMakeBorder(big, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        bridged = cv2.erode(big, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        best = None
        for view in (big, bridged):
            toks = ocr.readtext(view, detail=1, paragraph=False, min_size=5, text_threshold=0.28, low_text=0.16)
            candidates = list(toks)
            if len(toks) >= 2:
                ordered = sorted(toks, key=lambda t: np.asarray(t[0], dtype=float)[:, 0].min())
                all_pts = np.vstack([np.asarray(t[0], dtype=float) for t in ordered])
                joined_poly = [
                    [all_pts[:, 0].min(), all_pts[:, 1].min()],
                    [all_pts[:, 0].max(), all_pts[:, 1].min()],
                    [all_pts[:, 0].max(), all_pts[:, 1].max()],
                    [all_pts[:, 0].min(), all_pts[:, 1].max()],
                ]
                joined_txt = "".join(t[1].strip() for t in ordered)
                joined_cf = min(float(t[2]) for t in ordered)
                candidates.append((joined_poly, joined_txt, joined_cf))
            for poly, txt, conf in candidates:
                u = _normalize_vfd_token(txt)
                if u in UNIT_QUANTITY and float(conf) >= 0.16:
                    if best is None or float(conf) > best[0]:
                        pts = (np.asarray(poly, dtype=float) - 12.0) / scale
                        ubox = [
                            float(np.clip((rl + pts[:, 0].min()) / w, 0, 1)),
                            float(np.clip((rt + pts[:, 1].min()) / h, 0, 1)),
                            float(np.clip((rl + pts[:, 0].max()) / w, 0, 1)),
                            float(np.clip((rt + pts[:, 1].max()) / h, 0, 1)),
                        ]
                        best = (float(conf), u, ubox)
        if best is not None:
            return best[1], best[2], "emissive_vfd_ocr"
    return None


def _recover_reflective_verified_unit(image, glass, bx, digital_reader):
    """Cross-verify high-confidence VoltageLegend + physical annunciator glyph / display_ink."""
    gl, gt, gr, gb = glass
    gw, gh = gr - gl, gb - gt
    il = int(min(bx[0], gl + 0.025 * gw))
    it = int(min(bx[1], gt + 0.025 * gh))
    ir = int(max(bx[2], gr - 0.025 * gw))
    ib = int(max(bx[3], gb - 0.025 * gh))
    if ir - il < 20 or ib - it < 16:
        return None
    crop = image[it:ib, il:ir]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if float(np.median(gray)) < 45:
        return None

    vleg = getattr(digital_reader, "voltage_legend", None)
    if vleg is None or vleg.model is None:
        return None
    hits = vleg.read(crop)
    if not hits:
        return None

    h, w = image.shape[:2]
    rel_row = np.array([bx[0] - il, bx[1] - it, bx[2] - il, bx[3] - it], dtype=float)
    dh = max(8.0, rel_row[3] - rel_row[1])
    for name, conf, box in hits:
        if conf < 0.52:
            continue
        x1, y1, x2, y2 = np.rint(box).astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(crop.shape[1], x2), min(crop.shape[0], y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 4 or bh < 5 or bh > 0.55 * dh:
            continue
        inter_x = max(0.0, min(x2, rel_row[2]) - max(x1, rel_row[0]))
        inter_y = max(0.0, min(y2, rel_row[3]) - max(y1, rel_row[1]))
        if inter_x * inter_y > 0.15 * bw * bh:
            continue

        pad = max(4, int(0.45 * max(bw, bh)))
        px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
        px2, py2 = min(crop.shape[1], x2 + pad), min(crop.shape[0], y2 + pad)
        patch = gray[py1:py2, px1:px2]
        bg = float(np.percentile(patch, 88))
        fg = float(np.percentile(patch, 6))
        if bg - fg < 15:
            continue
        local_bin = (patch < bg - 0.40 * (bg - fg)).astype(np.uint8)
        sub = local_bin[y1 - py1:y2 - py1, x1 - px1:x2 - px1]
        if sub.size == 0 or sub.mean() < 0.05:
            continue

        ys, xs = np.nonzero(sub)
        tight_bin = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        verified = conf >= 0.92 and sub.mean() >= 0.08
        if not verified and name == "V":
            if classify_annunciator_glyph(tight_bin > 0) == "V":
                verified = True
            else:
                ch, sc, mg = classify_unit_letter(tight_bin)
                if ch == "V" and sc >= 0.70 and mg >= 0.025:
                    verified = True
        if not verified and hasattr(digital_reader, "display_ink") and digital_reader.display_ink is not None:
            tok, prob, _ = digital_reader.display_ink.classify([(tight_bin * 255).astype(np.uint8)])[0]
            if tok == name and prob >= 0.85:
                verified = True

        if not verified:
            continue

        class _RowProxy:
            pass
        rp = _RowProxy()
        rp.box = rel_row
        rp.height = dh
        rp.polarity = "dark"
        final_u, final_box = (check_prefix(crop, rp, name, box) if name == "V" else (name, box))
        if final_u not in ("V", "mV"):
            continue
        ubox = [
            float(np.clip((il + final_box[0]) / w, 0, 1)),
            float(np.clip((it + final_box[1]) / h, 0, 1)),
            float(np.clip((il + final_box[2]) / w, 0, 1)),
            float(np.clip((it + final_box[3]) / h, 0, 1)),
        ]
        return final_u, ubox, "verified_lcd_voltage_annunciator"
    return None


class _LocalVLMUnitVerifier:
    """Lazy-loaded 4-bit Qwen3-VL-2B unit verifier strictly restricted to cropped LCD/VFD display glass."""

    _PROMPT = (
        "Look at this cropped digital meter LCD/VFD display glass. What measurement unit symbol is visibly shown "
        "on the display (such as V, mV, VDC, A, mA, µA, Ω, kΩ, MΩ, Hz, kHz, MHz, nF, µF, °C, °F)? "
        "Do NOT guess if no unit symbol is shown on the screen; return null when only digits appear. "
        'Return ONLY JSON: {"unit": string_or_null}'
    )

    _MAP = {
        "v": "V", "vdc": "V", "vac": "V", "mv": "mV", "mvdc": "mV", "mvac": "mV",
        "kv": "kV", "uv": "µV", "µv": "µV", "μv": "µV",
        "a": "A", "adc": "A", "aac": "A", "ma": "mA", "madc": "mA", "maac": "mA",
        "ua": "µA", "µa": "µA", "μa": "µA",
        "ohm": "Ω", "ω": "Ω", "Ω": "Ω", "kohm": "kΩ", "kω": "kΩ", "kΩ": "kΩ",
        "mohm": "MΩ", "mω": "MΩ", "MΩ": "MΩ",
        "hz": "Hz", "khz": "kHz", "mhz": "MHz",
        "nf": "nF", "uf": "µF", "µf": "µF", "μf": "µF", "mf": "mF", "pf": "pF", "f": "F",
        "°c": "°C", "degc": "°C", "°f": "°F", "degf": "°F",
    }

    def __init__(self, model_path):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        self.torch = torch
        path = str(model_path)
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, device_map={"": "cuda:0"},
            attn_implementation="sdpa", local_files_only=True, trust_remote_code=False,
            quantization_config=qcfg,
        ).eval()

    def read_unit(self, crop_bgr):
        import json
        from PIL import Image

        pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        pil.thumbnail((512, 512))
        msgs = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": self._PROMPT}]}]
        inp = self.processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inp, max_new_tokens=32, do_sample=False, temperature=None, top_p=None, top_k=None)
        raw = self.processor.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        try:
            cleaned = raw.split("\n", 1)[1].rsplit("```", 1)[0] if raw.startswith("```") else raw
            data = json.loads(cleaned)
            u = data.get("unit")
        except Exception:
            m = re.search(r'"unit"\s*:\s*"([^"]+)"', raw)
            u = m.group(1) if m else None
        if not isinstance(u, str):
            return None
        s = u.strip()
        if s in UNIT_QUANTITY:
            return s
        return self._MAP.get(s.lower().replace(" ", ""))


def eligible(result):
    if (result.get("kind") != "digital" or result.get("value") is None or result.get("unit")
            or result.get("display_state") or result.get("status") not in (None, "candidate")):
        return False
    rp = result.get("read_path") or ""
    if rp.startswith(_LED_PREFIXES) or rp == "verified_emitting_register":
        return False
    return True


def recover_lcd_unit(image, result, digital_reader, ocr=None, target_quantity=None, vlm_verifier=None):
    """Attach a physically verified on-screen unit or rotary-switch unit to a unitless digital reading."""
    if not eligible(result):
        return result

    found = None
    geom = _glass_and_row_px(image, result)
    if geom is not None:
        glass, bx = geom
        found = _recover_tight_row_display_ink(image, glass, result, digital_reader)
        if found is None:
            found = _recover_emissive_right_unit(image, glass, bx, digital_reader, ocr)
        if found is None:
            found = _recover_reflective_verified_unit(image, glass, bx, digital_reader)
        if found is None and vlm_verifier is not None:
            gl, gt, gr, gb = glass
            gw, gh = gr - gl, gb - gt
            il = int(min(bx[0], gl + 0.03 * gw))
            it = int(min(bx[1], gt + 0.03 * gh))
            ir = int(max(bx[2], gr - 0.03 * gw))
            ib = int(max(bx[3], gb - 0.03 * gh))
            if ir - il >= 20 and ib - it >= 16:
                u = vlm_verifier.read_unit(image[it:ib, il:ir])
                if u in UNIT_QUANTITY:
                    found = (u, None, "local_vlm_lcd_unit")

    rotary_bbox = None
    if found is None:
        rot = recover_rotary_selector_unit(image, result, ocr)
        if rot is not None:
            r_unit, rotary_bbox, r_source = rot
            found = (r_unit, None, r_source)

    if found is None:
        return result
    unit, ubox, source = found
    updated = dict(result, unit=unit, unit_source=source, quantity=UNIT_QUANTITY.get(unit))
    if ubox is not None:
        updated["unit_bbox"] = ubox
    if rotary_bbox is not None:
        updated["rotary_knob_bbox"] = rotary_bbox
    return inspection_result(updated, target_quantity)
