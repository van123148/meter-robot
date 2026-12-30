"""Unified visualization renderer for single-image and video meter inspection results."""
import cv2
import numpy as np
from .measurement_units import needs_review

# OpenCV Hershey font is ASCII-only; event JSON retains exact UTF-8 units.
PREVIEW_UNITS = str.maketrans({"µ": "u", "μ": "u", "°": "deg", "Ω": "Ohm", "²": "2"})


def _ascii(text):
    return str(text).translate(PREVIEW_UNITS)


def _norm_box_to_px(box, w, h):
    arr = np.asarray(box, dtype=float)
    if arr.shape != (4,) or not np.isfinite(arr).all():
        return None
    l, t, r, b = np.rint(np.clip(arr, 0.0, 1.0) * [w, h, w, h]).astype(int)
    if r <= l or b <= t:
        return None
    return l, t, r, b


def _norm_pt_to_px(pt, w, h):
    arr = np.asarray(pt, dtype=float)
    if arr.shape != (2,) or not np.isfinite(arr).all():
        return None
    return int(round(float(np.clip(arr[0], 0.0, 1.0)) * w)), int(round(float(np.clip(arr[1], 0.0, 1.0)) * h))


def render_annotated(frame, result, *, cfg=None, max_width=960):
    """Render localization boxes, pointer geometry, reading/status, and alarm banner."""
    if frame is None or frame.size == 0:
        return np.zeros((280, 720, 3), dtype=np.uint8)
    fh, fw = frame.shape[:2]
    width = min(max_width, fw)
    scale = width / max(1, fw)
    preview = cv2.resize(frame, (width, max(1, round(fh * scale))), interpolation=cv2.INTER_AREA)
    ph, pw = preview.shape[:2]

    alarm = result.get("alarm")
    tc = result.get("threshold_check") or {}
    cand_alarm = tc.get("candidate_alarm") if isinstance(tc, dict) else None
    is_alarm = alarm is True
    is_cand_alarm = (alarm is None and cand_alarm is True)

    # 0. Station ROI pre-crop boundary (if configured)
    if result.get("station_roi_bbox") is not None:
        rpx = _norm_box_to_px(result["station_roi_bbox"], pw, ph)
        if rpx is not None:
            rl, rt, rr, rb = rpx
            cv2.rectangle(preview, (rl, rt), (rr, rb), (255, 220, 60), 1)
            cv2.putText(preview, "ROI", (rl + 2, min(ph - 4, rt + 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 60), 1, cv2.LINE_AA)

    # 1. Primary target box (target_face.bbox or bbox)
    main_box = (result.get("target_face") or {}).get("bbox") if isinstance(result.get("target_face"), dict) else None
    if main_box is None:
        main_box = result.get("bbox")
    if main_box is not None:
        px = _norm_box_to_px(main_box, pw, ph)
        if px is not None:
            l, t, r, b = px
            matched = any(np.array_equal(m.get("bbox"), main_box) for m in (result.get("measurements") or []))
            if is_alarm:
                color = (0, 0, 255)
                thick = 3
            elif is_cand_alarm:
                color = (0, 110, 255)
                thick = 3
            elif (matched or alarm is False) and not needs_review(result):
                color = (0, 220, 120)
                thick = 2
            else:
                color = (0, 195, 250)
                thick = 2
            cv2.rectangle(preview, (l, t), (r, b), color, thick)

    # 2. LCD glass, main digit row, and unit boxes
    row_field = "reading_bbox" if result.get("reading_bbox") is not None else "primary_row_bbox"
    for field, tag, color in (
        ("screen_bbox", "LCD", (220, 200, 0)),
        (row_field, "MAIN", (0, 148, 255)),
        ("unit_bbox", "UNIT", (220, 80, 220)),
    ):
        if result.get(field) is None:
            continue
        px = _norm_box_to_px(result[field], pw, ph)
        if px is None:
            continue
        l, t, r, b = px
        cv2.rectangle(preview, (l, t), (r, b), color, 2)
        cv2.putText(preview, tag, (l, max(14, t - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    # 3. Pointer geometry overlay (pivot -> tip arrow + local scale anchors)
    if result.get("kind") == "pointer":
        piv = _norm_pt_to_px(result["pivot_xy_normalized"], pw, ph) if result.get("pivot_xy_normalized") is not None else None
        tip = _norm_pt_to_px(result["tip_xy_normalized"], pw, ph) if result.get("tip_xy_normalized") is not None else None
        visible_start = _norm_pt_to_px(result.get("shaft_start_xy_normalized"), pw, ph)
        if piv is None and visible_start is not None and tip is not None:
            cv2.arrowedLine(preview, visible_start, tip, (0, 255, 255), 2, tipLength=0.12)
            cv2.circle(preview, tip, 4, (0, 0, 255), -1)
        if piv is not None and tip is not None:
            cv2.arrowedLine(preview, piv, tip, (0, 255, 255), 2, tipLength=0.12)
            cv2.circle(preview, piv, 4, (255, 180, 0), -1)
            cv2.circle(preview, tip, 4, (0, 0, 255), -1)
        anchors_xy = result.get("local_anchor_xy_normalized") or (result.get("local_scale_interpolation") or {}).get("anchor_xy_normalized")
        anchors_val = result.get("local_anchor_values") or (result.get("local_scale_interpolation") or {}).get("anchor_values")
        if anchors_xy and anchors_val and len(anchors_xy) == len(anchors_val):
            for xy, val in zip(anchors_xy, anchors_val):
                pt = _norm_pt_to_px(xy, pw, ph)
                if pt is not None:
                    cv2.circle(preview, pt, 4, (0, 255, 120), -1)
                    cv2.putText(preview, f"{val:g}", (pt[0] + 5, pt[1] - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 120), 1, cv2.LINE_AA)

    # Additional instrument overlays: indicator light, switch, oil sight-glass, rolling-digit wheels, dual-pointer
    res_kind = result.get("kind")
    if res_kind == "oil_level" and isinstance(result.get("meniscus_y_normalized"), (int, float)):
        my = int(round(float(np.clip(result["meniscus_y_normalized"], 0.0, 1.0)) * ph))
        obx = _norm_box_to_px(result.get("bbox"), pw, ph) if result.get("bbox") is not None else (0, 0, pw - 1, ph - 1)
        if obx is not None:
            cv2.line(preview, (obx[0], my), (obx[2], my), (0, 255, 255), 2, cv2.LINE_AA)
            tag_oil = _ascii(f"{result.get('value', '?')}% [{str(result.get('state') or '').upper()}]")
            cv2.putText(preview, tag_oil, (min(pw - 110, obx[2] + 4), max(18, my + 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 2, cv2.LINE_AA)

    elif res_kind == "rolling_digits" and isinstance(result.get("digit_boxes"), list):
        tr_set = set(result.get("transition_indices") or [])
        digs = result.get("digits") or []
        for idx, dbox in enumerate(result["digit_boxes"]):
            px = _norm_box_to_px(dbox, pw, ph)
            if px is None:
                continue
            dl, dt, dr, db = px
            is_tr = idx in tr_set
            dcol = (0, 90, 255) if is_tr else (60, 235, 110)
            cv2.rectangle(preview, (dl, dt), (dr, db), dcol, 2)
            if idx < len(digs):
                cv2.putText(preview, _ascii(digs[idx]), (dl + 2, max(14, dt - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, dcol, 2, cv2.LINE_AA)

    elif res_kind == "double_pointer" and isinstance(result.get("pointers"), list):
        ptr_colors = [(255, 190, 0), (0, 140, 255)]
        for idx, ptr in enumerate(result["pointers"][:2]):
            piv = _norm_pt_to_px(ptr.get("pivot_xy_normalized"), pw, ph)
            tip = _norm_pt_to_px(ptr.get("tip_xy_normalized"), pw, ph)
            if piv is not None and tip is not None:
                pcol = ptr_colors[idx % len(ptr_colors)]
                cv2.arrowedLine(preview, piv, tip, pcol, 2, tipLength=0.14)
                cv2.circle(preview, piv, 4, (255, 255, 255), -1)
                cv2.circle(preview, tip, 4, pcol, -1)
                plbl = _ascii(f"P{idx+1}:{ptr.get('angle_deg', 0):.0f}deg")
                cv2.putText(preview, plbl, (min(pw - 78, tip[0] + 4), max(16, tip[1] - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, pcol, 1, cv2.LINE_AA)

    elif res_kind == "indicator" and result.get("state"):
        ind_colors = {
            "on_red": (40, 40, 255),
            "on_green": (60, 235, 90),
            "on_yellow": (0, 220, 255),
            "on_blue": (255, 140, 40),
            "on_white": (245, 245, 245),
            "off": (150, 150, 150),
        }
        icol = ind_colors.get(str(result.get("state")), (0, 220, 255))
        ibx = _norm_box_to_px(result.get("bbox"), pw, ph) if result.get("bbox") is not None else None
        if ibx is not None:
            cv2.rectangle(preview, (ibx[0], ibx[1]), (ibx[2], ibx[3]), icol, 3)

    elif res_kind in ("switch", "knife_switch") and result.get("state"):
        scol = (60, 230, 100) if result.get("state") == "closed" else (0, 185, 255)
        sbx = _norm_box_to_px(result.get("bbox"), pw, ph) if result.get("bbox") is not None else None
        if sbx is not None:
            cv2.rectangle(preview, (sbx[0], sbx[1]), (sbx[2], sbx[3]), scol, 3)
        if isinstance(result.get("angle_deg"), (int, float)):
            cx_s, cy_s = pw // 2, ph // 2
            rad_s = min(pw, ph) * 0.28
            import math as _m
            th = _m.radians(float(result["angle_deg"]))
            dx_s, dy_s = int(round(rad_s * _m.cos(th))), int(round(rad_s * _m.sin(th)))
            cv2.line(preview, (cx_s - dx_s, cy_s - dy_s), (cx_s + dx_s, cy_s + dy_s), scol, 3, cv2.LINE_AA)

    # 4. Multi-channel boxes
    selected = {m["channel_index"] for m in (result.get("measurements") or []) if "channel_index" in m}
    for i, ch in enumerate(result.get("channels") or []):
        if ch.get("bbox") is None:
            continue
        px = _norm_box_to_px(ch["bbox"], pw, ph)
        if px is None:
            continue
        l, t, r, b = px
        color = (0, 220, 120) if i in selected else ((170, 170, 170) if "measurements" in result else (0, 190, 250))
        caption = " ".join(filter(None, (ch.get("normalized_text") or ch.get("text") or "?", ch.get("unit"))))
        cv2.rectangle(preview, (l, t), (r, b), color, 2)
        cv2.putText(preview, _ascii(caption), (l, max(15, t - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 2)

    instruments = result.get("instruments") or []
    if len(instruments) > 1:
        for i, item in enumerate(instruments):
            rect = item.get("primary_row_bbox") or item.get("bbox") or item.get("screen_bbox")
            box = _norm_box_to_px(rect, pw, ph)
            if box is None:
                continue
            l, t, r, b = box
            color = (65, 235, 150) if result.get("selected_instrument") in (None, i) else (180, 180, 180)
            check = needs_review(item)
            if check:
                color = (0, 172, 255)
            cv2.rectangle(preview, (l, t), (r, b), color, 2)
            pivot = _norm_pt_to_px(item.get("pivot_xy_normalized"), pw, ph)
            if pivot is None:
                pivot = _norm_pt_to_px(item.get("shaft_start_xy_normalized"), pw, ph)
            tip = _norm_pt_to_px(item.get("tip_xy_normalized"), pw, ph)
            if pivot is not None and tip is not None:
                cv2.arrowedLine(preview, pivot, tip, (40, 180, 255), 2, tipLength=0.10)
            val = item.get("normalized_text") or item.get("text")
            if not val and isinstance(item.get("value"), (float, int)):
                val = format(item["value"], ".5g")
            label = _ascii(f"{i+1}  {val or '?'} {item.get('unit') or ''}".strip())
            if check:
                label += "  CHECK"
            (tw, th), base = cv2.getTextSize(label, 0, 0.49, 1)
            x = max(0, min(l, pw-tw-10))
            y = max(th + 3, t - base - 5 if t > th + 48 else min(ph - base - 4, b + th + 5))
            cv2.rectangle(preview, (x,y-th-3), (x+tw+9,y+base+2), (25,35,35), -1)
            cv2.putText(preview, label, (x+4,y), 0, 0.49, color, 1, cv2.LINE_AA)

    # Keep an unresolved window spatially distinct from measured neighbours.
    # A printed scale label is evidence, never the value shown here.
    for note in result.get("unresolved_windows") or []:
        rect = _norm_box_to_px(note.get("bbox"), pw, ph)
        if rect is None:
            continue
        l, t, r, b = rect
        color = (0, 172, 255)
        cv2.rectangle(preview, (l, t), (r, b), color, 2)
        pivot = _norm_pt_to_px(note.get("pivot_xy_normalized"), pw, ph)
        tip = _norm_pt_to_px(note.get("tip_xy_normalized"), pw, ph)
        if pivot is not None and tip is not None:
            cv2.line(preview, pivot, tip, color, 1, cv2.LINE_AA)
            cv2.circle(preview, tip, 4, color, 1, cv2.LINE_AA)
        label = _ascii(f"CHECK {note.get('observed_unit') or ''}").strip()
        (tw, th), base = cv2.getTextSize(label, 0, .47, 1)
        x = max(0, min(l, pw - tw - 8))
        y = max(th + 3, min(ph - base - 4, b + th + 6) if t < th + 48 else t - base - 5)
        cv2.rectangle(preview, (x,y-th-3), (x+tw+7,y+base+2), (25,35,35), -1)
        cv2.putText(preview, label, (x+3,y), 0, .47, color, 1, cv2.LINE_AA)

    # 5. Top HUD banner: class/type + value/state + alarm badge
    kind_tag = result.get("instrument_type") or result.get("kind") or "unknown"
    reading = result.get("repeatable_reading")
    stable = result.get("stable_text")
    shown = result.get("normalized_text") or result.get("text")
    val = result.get("value")
    unit = result.get("unit") or ""
    state = result.get("state") or result.get("display_state")

    if reading and not stable:
        if reading.get("value") is not None:
            read_str = f"REPEAT {reading['value']:.4g} {reading.get('unit') or ''}".strip()
        elif reading.get("state"):
            read_str = f"REPEAT STATE={reading['state']}"
        else:
            read_str = "REPEAT"
    elif stable:
        read_str = f"STABLE {shown or stable} {unit}".strip()
    elif shown:
        read_str = f"{shown} {unit}".strip()
    elif isinstance(val, (int, float)):
        read_str = f"{val:.4g} {unit}".strip()
        if state:
            read_str += f" [{state}]"
    elif res_kind == "double_pointer" and result.get("pointers"):
        p_txt = ", ".join(f"{p.get('angle_deg', 0):.1f}deg({p.get('color_class', '?')})" for p in result["pointers"][:2])
        read_str = p_txt
    elif len(instruments) > 1 and result.get("reason") == "multiple_instruments":
        read_str = f"{len(instruments)} instruments"
    elif state:
        read_str = f"STATE={state}"
    else:
        reason = result.get("reason") or result.get("status") or "unreadable"
        read_str = f"{str(result.get('status', 'unreadable')).upper()} ({reason})"

    lat = result.get("inference_ms")
    lat_str = f" | {lat:.0f}ms" if isinstance(lat, (int, float)) else ""
    line1 = _ascii(f"[{kind_tag}] {read_str}{lat_str}")

    line2 = None
    badge_color = (0, 230, 120)
    if result.get("wiring_conflict"):
        line2 = "CHECK INPUT JACKS | DISPLAY ONLY"
        badge_color = (0, 172, 255)
        for key, caption in (("occupied", "LEAD"), ("empty", "OPEN")):
            evidence = result["wiring_conflict"].get(key, {})
            pt = _norm_pt_to_px(evidence.get("port_center"), pw, ph)
            tag = _norm_pt_to_px(evidence.get("label_center"), pw, ph)
            if pt is None or tag is None:
                continue
            cv2.circle(preview, pt, max(5, round(pw*.016)), badge_color, 2, cv2.LINE_AA)
            cv2.line(preview, pt, tag, badge_color, 1, cv2.LINE_AA)
            txt = _ascii(f"{caption} {evidence.get('symbol') or ''}").strip()
            pos = (min(max(0, pt[0]-27), max(0, pw-85)), max(20, pt[1]-22))
            cv2.putText(preview, txt, pos, 0, .50, (24, 24, 24), 3, cv2.LINE_AA)
            cv2.putText(preview, txt, pos, 0, .50, badge_color, 1, cv2.LINE_AA)
    elif result.get("retake_required"):
        line2 = _ascii("RETAKE | " + str(result.get("reason", "")).upper())
        badge_color = (0, 172, 255)
    elif result.get("station_review_reasons"):
        line2 = _ascii("REVIEW | " + result["station_review_reasons"][0].upper())
        badge_color = (0, 172, 255)
    elif result.get("display_state") == "layout_ambiguous":
        line2 = "REVIEW | CHECK WHEEL COUNT AND DECIMAL"
        badge_color = (0, 172, 255)
    elif result.get("unit_inferred"):
        line2 = "VERIFY UNIT | SYMBOL ONLY"
        badge_color = (0, 172, 255)
    elif result.get("review_required") or result.get("optical_only"):
        line2 = "REVIEW REQUIRED | DISPLAY ONLY"
        badge_color = (0, 172, 255)
    elif is_alarm:
        reason = tc.get("reason") or tc.get("status") or "OUT_OF_RANGE"
        line2 = _ascii(f"ALARM: {str(tc.get('status', 'alarm')).upper()} ({reason})")
        badge_color = (40, 40, 255)
    elif is_cand_alarm:
        reason = tc.get("reason") or tc.get("status") or "OUT_OF_RANGE"
        line2 = _ascii(f"WARN (PENDING): {str(tc.get('status', 'alarm')).upper()} ({reason})")
        badge_color = (0, 140, 255)
    elif result.get("display_state") == "rolling_transition":
        line2 = "ROLLING TRANSITION | READING REFUSED"
        badge_color = (0, 140, 255)
    elif result.get("reason") == "dual_pointer_ambiguous":
        line2 = "DUAL POINTER AMBIGUOUS | CONFIG PRIMARY COLOR"
        badge_color = (0, 172, 255)
    elif result.get("unresolved_windows"):
        line2 = "CHECK MARKED DIALS | RETAKE CLOSER"
        badge_color = (0, 172, 255)
    elif alarm is False:
        lim = ""
        if tc.get("low") is not None or tc.get("high") is not None:
            lim = f" [{tc.get('low', '-inf')}..{tc.get('high', '+inf')} {tc.get('expected_unit') or unit}]"
        line2 = _ascii(f"NORMAL{lim}")
        badge_color = (60, 235, 110)
    elif tc.get("status") in ("unit_mismatch", "missing_unit") and tc.get("enabled"):
        line2 = _ascii(f"CHECK: {tc['status'].upper()} ({tc.get('reason') or ''})")
        badge_color = (0, 200, 255)

    def _fit_scale(text, max_w, base_scale, thick=2):
        s = base_scale
        while s > 0.34:
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, s, thick)
            if tw <= max_w:
                return s
            s -= 0.04
        return 0.34

    s1 = _fit_scale(line1, max(60, pw - 20), 0.66, 2)
    s2 = _fit_scale(line2, max(60, pw - 20), 0.62, 2) if line2 else 0.0
    t1 = 2 if s1 >= 0.46 else 1
    t2 = 2 if s2 >= 0.46 else 1
    bar_h = (round(34 * (s1 / 0.66)) + round(28 * (s2 / 0.62)) + 10) if line2 else (round(34 * (s1 / 0.66)) + 8)
    bar_h = max(32, min(bar_h, ph // 2))
    overlay = preview.copy()
    cv2.rectangle(overlay, (0, 0), (pw, min(ph, bar_h)), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.72, preview, 0.28, 0, preview)
    if is_alarm:
        cv2.rectangle(preview, (0, 0), (pw - 1, ph - 1), (0, 0, 255), 5)

    y1 = max(16, round(24 * (s1 / 0.66)))
    cv2.putText(preview, line1, (10, y1), cv2.FONT_HERSHEY_SIMPLEX, s1, (245, 245, 245), t1, cv2.LINE_AA)
    if line2:
        y2 = min(bar_h - 6, y1 + max(18, round(26 * (s2 / 0.62))))
        cv2.putText(preview, line2, (10, y2), cv2.FONT_HERSHEY_SIMPLEX, s2, badge_color, t2, cv2.LINE_AA)
    return preview
