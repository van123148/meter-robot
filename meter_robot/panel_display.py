"""Backlit multi-row digital LCD/TFT panel reader.

Targets real industrial distribution-cabinet & bench power meters showing 2+ live numeric
readings with explicit engineering units (e.g., V, A, W, kW, Wh, kWh, Ah, Hz, °C, %)
on a colored or high-contrast backlit screen (blue/cyan/green/amber/white-on-blue TFT).

Safety invariants (matching matrix_fields.py):
- OCR fallback runs only on eligible unreadable frames. Register completion
  requires repeated matches with at least two existing readings on the glass.
- Rejects any line containing non-live/control keywords (SET, HOLD, MAX, MIN, SAVE, TEST,
  CAL, MEM, ERR, OL, DEMO, SELF) or self-test patterns (8888, 0000 with multiple dots).
- A number needs an adjacent engineering unit. An isolated digit additionally
  needs an aligned register and independently verified label.
- Backlit OCR requires two verified fields. An isolated passive LCD needs
  agreeing register projections plus two independent unit readings.
- Every emitted reading is strictly flagged optical_only=True, estimate_only=True,
  review_required=True, alarm=None, acceptance_passed=False.
"""
import re
import cv2
import numpy as np

from .instrument_scene import publish
from .matrix_fields import eligible as _matrix_eligible, landscape_corners
from .measurement_units import UNIT_QUANTITY

_NONLIVE_LINE = re.compile(
    r"(?<![A-Za-z])(SET|HOLD|MAX|MIN|SAVE|TEST|CAL|MEM|ERR|DEMO|SELF|ALARM|CONF|MENU|OPT)(?![A-Za-z])|8888|OL\b",
    re.IGNORECASE,
)

# Strict canonical SI unit normalization (order longest first!)
_UNIT_MAP = [
    ("kWh", "kWh"),
    ("kwh", "kWh"),
    ("KWH", "kWh"),
    ("kwn", "kWh"),
    ("mAh", "mAh"),
    ("mah", "mAh"),
    ("kVA", "kVA"),
    ("Wh", "Wh"),
    ("wh", "Wh"),
    ("WH", "Wh"),
    ("Ah", "Ah"),
    ("ah", "Ah"),
    ("AH", "Ah"),
    ("kHz", "kHz"),
    ("khz", "kHz"),
    ("Hz", "Hz"),
    ("hz", "Hz"),
    ("HZ", "Hz"),
    ("kW", "kW"),
    ("kw", "kW"),
    ("KW", "kW"),
    ("mA", "mA"),
    ("ma", "mA"),
    ("mV", "mV"),
    ("mv", "mV"),
    ("kV", "kV"),
    ("kv", "kV"),
    ("mW", "mW"),
    ("V", "V"),
    ("A", "A"),
    ("W", "W"),
]
# Retain case-sensitive prefixes. A suffix read as "MV" is not millivolts.
_UNIT_MAP.extend((u,u) for u in UNIT_QUANTITY.keys()-dict(_UNIT_MAP).keys() if len(u)>1)
_UNIT_MAP.sort(key=lambda pair: (-len(pair[0]),pair[0]))
# Lowercase single-letter units ONLY accepted when directly glued to a decimal number (no space)
# to avoid matching prose tokens like "2015 a".
_GLUED_LOWER_UNITS = {"v": "V", "a": "A", "w": "W"}

_UNIT_ALT = "|".join(re.escape(k) for k, _ in _UNIT_MAP)
_UNIT_LOOKUP = dict(_UNIT_MAP)
# Match a signed/unsigned decimal number or integer >= 1 paired with a printed engineering unit.
_FIELD_RE = re.compile(
    r"(?<![A-Za-z0-9.])([-+]?\d{1,5}(?:\.\d{1,4})?)[\s:]{0,2}(" + _UNIT_ALT + r")(?![A-Za-z0-9])"
)
_GLUED_LOWER_RE = re.compile(
    r"(?<![A-Za-z0-9.])([-+]?\d{1,5}\.\d{1,4})([vaw])(?![A-Za-z0-9])"
)
# Exclude input-supply label prefixes like "U-IN: 19.87V" or "IN: 12.0V"
_PREFIX_EXCLUDE = re.compile(r"(U-?IN|V-?IN|SET|OUT\s*SET|BAT\s*MIN|OVP|OCP|OPP)\s*[:=]?\s*$", re.IGNORECASE)


def _find_backlit_panels(image, max_panels=4, *, reflective=False):
    """Find backlit panels, or separately seek pale reflective LCD glass."""
    h, w = image.shape[:2]
    scale = min(1.0, (1440.0 if reflective else 1000.0) / max(h, w))
    thumb = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else image
    hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Blue/cyan backlit LCD/TFT + yellow-green backlit LCD + dark emissive LED/OLED power meters
    masks = [
        ("blue", (hue >= 82) & (hue <= 135) & (sat >= 75) & (val >= 95), 0.005, 0.72, 5),
        ("green", (hue >= 22) & (hue <= 80) & (sat >= 65) & (val >= 78), 0.008, 0.72, 7),
        # Dark LED/OLED screen: glossy black panel enclosing bright emissive digits (avoid bridging shadows)
        ("dark_led", (val <= 60), 0.012, 0.38, 5),
    ]
    if reflective:
        # A passive LCD polarizer often has a faint green cast, far below
        # the saturation of a backlit panel. Close small holes from the bars.
        b, g, r = cv2.split(thumb.astype(np.int16))
        tint = (g > 80) & (g-r > 2) & (g-b > 4) & (np.minimum(r,b) > .6*g)
        masks = [("reflective", tint, .002, .40, max(3, round(.008*max(thumb.shape[:2])) | 1))]
    found = []
    used_boxes = []
    for color_name, bool_m, min_af, max_af, k_close in masks:
        m = np.uint8(bool_m)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:10]:
            area = cv2.contourArea(c)
            if area < min_af * m.size or area > max_af * m.size:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            rect = (bx / scale, by / scale, (bx + bw) / scale, (by + bh) / scale)
            if any(
                max(0.0, min(rect[2], u[2]) - max(rect[0], u[0])) * max(0.0, min(rect[3], u[3]) - max(rect[1], u[1]))
                > 0.45 * min((rect[2] - rect[0]) * (rect[3] - rect[1]), (u[2] - u[0]) * (u[3] - u[1]))
                for u in used_boxes
            ):
                continue
            # Prefer tight 4-gon approximation; fall back to minAreaRect if corners slightly rounded
            if reflective:
                c = cv2.convexHull(c)
            peri = cv2.arcLength(c, True)
            q = cv2.approxPolyDP(c, 0.025 * peri, True)
            if len(q) == 4 and cv2.isContourConvex(q):
                pts = q[:, 0].astype(np.float32) / scale
            elif reflective:
                continue
            else:
                rr = cv2.minAreaRect(c)
                pts = cv2.boxPoints(rr).astype(np.float32) / scale
            # Reject highly non-rectangular dark regions (e.g. shadows, cables, irregular housings)
            if color_name == "dark_led":
                rect_fill = area / max(1.0, float(bw * bh))
                if rect_fill < 0.62:
                    continue
            if reflective:
                pts = landscape_corners(pts)
            else:
                top, bottom = np.split(pts[np.argsort(pts[:, 1])], 2)
                pts = np.vstack((top[np.argsort(top[:, 0])], bottom[np.argsort(-bottom[:, 0])]))
            lengths = np.linalg.norm(np.roll(pts, 1, axis=0) - pts, axis=1)
            if min(lengths) < 38:
                continue
            aspect = float(sum(lengths[1::2]) / max(1e-6, sum(lengths[::2])))
            if not ((1.6 if reflective else .72) <= aspect <= 5.8):
                continue
            if np.max(lengths / np.maximum(1e-6, np.roll(lengths, 2))) > 1.48:
                continue
            out_w = int(np.clip(np.mean(lengths[1::2]), 340, 880))
            out_h = max(140, int(round(out_w / max(0.5, aspect))))
            dst = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])
            mat = cv2.getPerspectiveTransform(pts, dst)
            view = cv2.warpPerspective(image, mat, (out_w, out_h))
            # Extra filter for dark_led: must actually contain glowing colored/bright digits inside!
            if color_name == "dark_led":
                vhsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
                glow = (vhsv[:, :, 2] >= 150) & (vhsv[:, :, 1] >= 45)
                dark_bg = (vhsv[:, :, 2] <= 75)
                if float(dark_bg.mean()) < 0.45 or float(glow.mean()) < 0.015:
                    continue
            used_boxes.append(rect)
            found.append((view, np.linalg.inv(mat), color_name, out_w, out_h))
            if len(found) >= max_panels:
                return found
    return found


def _separate_fields(pts, text):
    """Split fully parsed adjacent displays on one OCR line before geometric matching."""
    clean = text.replace(",", ".")
    fields = list(_FIELD_RE.finditer(clean))
    spans = []
    if (len(fields) >= 2 and all("." in m[1] for m in fields)
            and not _FIELD_RE.sub("", clean).strip()):
        spans = [m.span() for m in fields]
    elif hit := re.fullmatch(r"(" + _UNIT_ALT + r")\s+([-+]?\d{1,4}\.\d{1,4})", clean):
        # The OCR token joins a suffix of the preceding field to the next number.
        spans = [hit.span(1), hit.span(2)]
    if not spans:
        yield pts, text
        return
    edge = pts[[1, 2]] - pts[[0, 3]]
    for lo, hi in spans:
        left = pts[[0, 3]] + edge * (lo / len(clean))
        right = pts[[0, 3]] + edge * (hi / len(clean))
        yield np.float32([left[0], right[0], right[1], left[1]]), clean[lo:hi]


def _parse_ocr_boxes(ocr_items, inv_mat, img_shape, panel_w, panel_h, *, require_decimal=False):
    """Extract strictly verified (text, value, unit, bbox_norm, conf) items from EasyOCR boxes."""
    img_h, img_w = img_shape[:2]
    results = []
    parsed_tokens = []
    for box, raw_txt, conf in ocr_items:
        txt = (raw_txt or "").strip()
        if not txt or float(conf) < 0.35:
            continue
        pts = np.asarray(box, dtype=np.float32)
        if pts.shape != (4, 2):
            continue
        for part, value in _separate_fields(pts, txt):
            cx, cy = float(part[:, 0].mean()), float(part[:, 1].mean())
            bh = float(max(6.0, np.linalg.norm(part[3] - part[0])))
            parsed_tokens.append((part, value, float(conf), cx, cy, bh))

    matched_idx = set()
    for i, (pts, txt, conf, cx, cy, bh) in enumerate(parsed_tokens):
        if _NONLIVE_LINE.search(txt):
            continue
        if txt.count(".") >= 2:
            continue
        # Fix common tiny-font OCR confusions strictly for decimal-bearing tokens
        clean = re.sub(r"(\d)\.\s+(\d)", r"\1.\2", txt)
        clean = clean.replace(",", ".").replace("O", "0").replace("o", "0") if re.search(r"\d[.,]\d", clean) else clean
        hit_any = False
        matches = list(_FIELD_RE.finditer(clean))
        if not matches:
            for gm in _GLUED_LOWER_RE.finditer(clean):
                matches.append(gm)
        for m in matches:
            prefix = clean[:m.start()]
            if _PREFIX_EXCLUDE.search(prefix):
                continue
            num_s = m.group(1)
            unit_raw = m.group(2)
            unit = _UNIT_LOOKUP.get(unit_raw) or _GLUED_LOWER_UNITS.get(unit_raw)
            if not unit or unit not in UNIT_QUANTITY:
                continue
            if require_decimal and "." not in num_s:
                continue
            if "." not in num_s and (conf < 0.55 or len(num_s) > 4):
                continue
            try:
                val = float(num_s)
            except ValueError:
                continue
            if not np.isfinite(val):
                continue
            if re.fullmatch(r"0{3,}", num_s):
                continue
            xy = cv2.perspectiveTransform(pts[None, :], inv_mat)[0]
            norm = xy / np.asarray([img_w, img_h], dtype=np.float32)
            if not np.isfinite(norm).all():
                continue
            norm = np.clip(norm, 0.0, 1.0)
            bbox = [float(norm[:, 0].min()), float(norm[:, 1].min()), float(norm[:, 0].max()), float(norm[:, 1].max())]
            if bbox[2] - bbox[0] <= 0.005 or bbox[3] - bbox[1] <= 0.005:
                continue
            results.append((num_s, val, unit, bbox, conf))
            matched_idx.add(i)
            hit_any = True
        if hit_any:
            continue

    # Allocate a printed suffix once. Vertical alignment matters more than
    # horizontal distance on closely stacked lines with variable digit counts.
    pairs = []
    for i, (pts, txt, conf, cx, cy, bh) in enumerate(parsed_tokens):
        if i in matched_idx or conf < 0.45:
            continue
        if _NONLIVE_LINE.search(txt) or txt.count(".") >= 2:
            continue
        clean_t = txt.strip().replace(",", ".")
        m_num = re.fullmatch(r"[-+]?\d{1,4}\.\d{1,4}", clean_t)
        if not m_num:
            continue
        left_tags = [
            t for j, (_, t, _, ox, oy, _) in enumerate(parsed_tokens)
            if j != i and abs(oy - cy) < 0.65 * bh and ox < cx and (pts[0, 0] - ox) < 3.5 * bh
        ]
        if any(_PREFIX_EXCLUDE.search(t) or _NONLIVE_LINE.search(t) for t in left_tags):
            continue
        rx_end = float(pts[:, 0].max())
        for j, (upts, utxt, uconf, ucx, ucy, _) in enumerate(parsed_tokens):
            if j == i or j in matched_idx or uconf < 0.35:
                continue
            ut_clean = utxt.strip()
            # Accept standalone unit OR leading unit token inside merged "W 0.17 H"
            unit_key = ut_clean if ut_clean in _UNIT_LOOKUP else ut_clean.split()[0] if ut_clean.split() else ""
            if unit_key not in _UNIT_LOOKUP:
                continue
            gap_x = float(upts[:, 0].min()) - rx_end
            if not (-0.25 * bh <= gap_x <= 2.4 * bh and abs(ucy - cy) <= 0.72 * bh):
                continue
            if any(rx_end < x < ucx and abs(y - cy) < .45 * bh
                   for _, _, _, x, y, _ in parsed_tokens):
                continue
            cost = (abs(gap_x) + 4 * abs(ucy - cy)) / bh
            pairs.append((cost, i, j, clean_t, _UNIT_LOOKUP[unit_key]))
    for _, i, j, num_s, unit in sorted(pairs):
        if i in matched_idx or j in matched_idx or unit not in UNIT_QUANTITY:
            continue
        matched_idx.update((i, j))
        pts, _, conf, *_ = parsed_tokens[i]
        upts, _, uconf, *_ = parsed_tokens[j]
        val = float(num_s)
        comb = np.vstack([pts, upts])
        xy = cv2.perspectiveTransform(comb[None, :], inv_mat)[0]
        norm = np.clip(xy / np.asarray([img_w, img_h], dtype=np.float32), 0.0, 1.0)
        bbox = [float(norm[:, 0].min()), float(norm[:, 1].min()), float(norm[:, 0].max()), float(norm[:, 1].max())]
        results.append((num_s, val, unit, bbox, min(conf, uconf)))
    return results


def _dedup_fields(fields):
    """Deduplicate identical fields recovered from overlapping raw + contrast OCR passes."""
    kept = []
    for f in sorted(fields, key=lambda x: x["ocr_conf"], reverse=True):
        if not any(_overlap(f["bbox"], prev["bbox"]) > .35 for prev in kept):
            kept.append(f)
    return kept


def read_glass_rows(image, panes, ocr, expired):
    """Read previously unrecognized neutral LCDs, independently of the bezel colour.

    Each field needs a visible decimal value and suffix in the same place in
    both optical views. No quantity, number of lines or column order is assumed.
    """
    if ocr is None or expired():
        return []
    h,w=image.shape[:2]
    rows=[]
    for confidence,b in panes[:4]:
        if expired():
            return []
        if confidence<.60:
            continue
        x,y,r,t=np.rint(np.clip(b,0,1)*[w,h,w,h]).astype(int)
        if r-x<60 or t-y<28 or (r-x)>9*(t-y):
            continue
        gray=cv2.cvtColor(image[y:t,x:r],cv2.COLOR_BGR2GRAY)
        scale=min(3.,720./max(gray.shape))
        chip=cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        sh,sw=chip.shape
        inv=np.float32([[(r-x)/sw,0,x],[0,(t-y)/sh,y],[0,0,1]])
        normalized=cv2.createCLAHE(clipLimit=2.,tileGridSize=(6,4)).apply(chip)
        if np.array_equal(normalized,chip):
            continue
        pairs=[]
        for view in (chip,normalized):
            if expired():
                return []
            words=ocr.readtext(view,detail=1,paragraph=False)
            if any(_NONLIVE_LINE.search(s) or _PREFIX_EXCLUDE.search(s) for _,s,_ in words):
                break
            fields=_parse_ocr_boxes(words,inv,image.shape,sw,sh,require_decimal=True)
            if not fields:
                break
            pairs.append(fields)
        if len(pairs)!=2:
            continue
        for text,value,unit,box,score in pairs[0]:
            matches=[q for q in pairs[1] if _overlap(box,q[3])>.60]
            if len(matches)!=1 or matches[0][:3]!=(text,value,unit):
                continue
            if min(score,matches[0][-1])<.55 or any(_overlap(box,q["bbox"])>.25 for q in rows):
                continue
            if sum(_overlap(matches[0][3],q[3])>.60 for q in pairs[0])!=1:
                continue
            rows.append(dict(kind="digital",status="candidate",text=text,value=value,
                             unit=unit,quantity=UNIT_QUANTITY[unit],bbox=box,primary_row_bbox=box,
                             screen_bbox=list(map(float,b)),unit_evidence="aligned_suffix",
                             read_path="dual_view_glass_row",optical_only=True,review_required=True,
                             estimate_only=True,alarm=None,measurements=[],acceptance_passed=False))
    return rows


def _panel_eligible(p):
    if _matrix_eligible(p):
        return True
    if (p.get("value") is not None or p.get("status") != "unreadable"
            or p.get("instruments") or p.get("channels") or p.get("auxiliary_regions")
            or p.get("measurements") or p.get("active_range") is not None
            or p.get("unit") or p.get("target_quantity") or p.get("display_state")
            or p.get("incomplete") or p.get("adjacent_display_clipped")):
        return False
    return (p.get("kind") in ("digital", "unknown")
            and p.get("reason") in ("multiple_displays", "no_readable_digits", "display_not_found", "digital_unreadable",
                                    "unsupported_or_uncertain_meter_family", "no_display_found"))


def _row_unit(view, box, folder):
    """Read only an adjacent printed unit. Never infer a unit from another field."""
    from . import row_caption as cap
    from .row_letters import describe

    left, top, right, bottom = box
    row = describe([dict(poly=[[left,top],[right,top],[right,bottom],[left,bottom]])],
                   np.asarray(view.shape[1::-1]))
    if not row or not (folder / cap.WEIGHT).is_file():
        return None
    row["g"] = []
    chips, transforms = zip(*cap.tiles(view, row))
    tokens = cap.decode(cap.load(folder / cap.WEIGHT), chips, [(0, t) for t in transforms])
    labels = cap.group(row, [v for _,v in tokens])
    units = set()
    for obs, _ in labels:
        if abs(obs["dy"]) > .55 or obs["n"] < 3:
            continue
        if obs["kind"] == "state" and _NONLIVE_LINE.search(obs["code"]):
            return None
        gap = obs["dx"] - .5 * row["aspect"]
        if (obs["kind"] == "unit" and -.05 < gap < 1.1 and obs["high"] >= 2
                and obs["share"] >= .9 and obs["code"] in UNIT_QUANTITY):
            units.add(obs["code"])
    return next(iter(units)) if len(units) == 1 else None


def _overlap(a, b):
    a, b = np.asarray(a), np.asarray(b)
    intersection = np.prod(np.maximum(0, np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    return intersection / max(1e-9, min(np.prod(a[2:]-a[:2]), np.prod(b[2:]-b[:2])))


def _lit_rows(view):
    """Group emissive digits by colour before joining registers on one baseline.

    Classify the colour of each whole glyph, not individual pixels. The
    decimal point can have a white core even between two coloured digits.
    """
    from .measurement_rows import _rows, _punctuation
    lum = view.max(axis=2)
    lo, hi = np.percentile(lum, (20, 99))
    if hi-lo < 60:
        return
    size = max(3, round(len(view)*.022) | 1)
    for step, level in enumerate((.40, .50, .56, .62, .68, .74)):
        mask = (lum > lo + level * (hi-lo)).astype(np.uint8)
        _, _, parts, _ = cv2.connectedComponentsWithStats(mask)
        joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, 3), np.uint8))
        _, _, blobs, _ = cv2.connectedComponentsWithStats(joined)
        groups = {}
        for x, y, w, h, area in blobs[1:]:
            if h < .08*len(view):
                continue
            pixels = view[y:y+h, x:x+w][mask[y:y+h, x:x+w] > 0]
            if not len(pixels):
                continue
            colour = np.median(pixels, axis=0)
            key = tuple(colour > .72*colour.max())
            groups.setdefault(key, []).append((x, y, w, h, area))
        for group in groups.values():
            for row in _rows(mask, group):
                text = _punctuation(parts[1:], row)
                if not text or not re.fullmatch(r"[-+]?\d+\.\d+", text):
                    continue
                boxes = np.asarray([item[:4] for item in row])
                yield step, text, np.r_[boxes[:,:2].min(0), (boxes[:,:2]+boxes[:,2:]).max(0)]


def _suffix(view, box, folder, expired, *, dark):
    """Read the short legend immediately to the right of this baseline."""
    from . import imprint
    if not (folder / imprint.WEIGHT).is_file() or expired():
        return None
    _, top, right, base = np.rint(box).astype(int)
    height = base-top
    tile = view[top:base+round(height*.10), right:right+round(height*1.5)]
    if height < 12 or tile.shape[1] < 5:
        return None
    gray = tile.max(2) if dark else 255-tile[:,:,1]
    if np.ptp(gray) < 40:
        return None
    mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    span = max(3, round(.13*height) | 1)
    # Keep a gap before the unit, even if the digit mask missed its last column.
    mask[:, :max(1, round(.035*height))] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, span), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
    _, _, parts, _ = cv2.connectedComponentsWithStats(mask)
    items = [(x,y,w,h) for x,y,w,h,area in parts[1:]
             if .25*height < h < .8*height and .10*height < w < 1.3*height
             and .73*height < y+h and x < .8*height and area > .025*height**2]
    if not items:
        return None
    x,y,w,h = min(items)
    x, y = right+x, top+y
    region = imprint.word([x+w/2,y+h/2], [w,0], [0,h])
    votes = imprint.recognize(imprint.load(folder/imprint.WEIGHT), view, [region], expired, full=True)
    if not votes:
        return None
    v = votes[0]
    if (v.get("unit") in UNIT_QUANTITY and v.get("unit_count", 0) >= 5
            and v.get("unit_share", 0) >= .8 and v.get("unit_strong", 0) >= 1):
        return v["unit"], (x, y, x+w, y+h)
    return None


def _single_cells(view, aligned):
    """Look for isolated integer registers beside an already decoded row."""
    from .lcd_geometry import read_glyph
    plane = view[:,:,1]
    low, high = np.percentile(plane, (5, 90))
    if high - low < 45:
        return
    for step, offset in enumerate((.35, .50, .65)):
        ink = (plane < low + offset * (high-low)).astype(np.uint8)
        joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                                 np.ones((max(3, round(.024*len(view)) | 1), 3), np.uint8))
        _, _, blobs, _ = cv2.connectedComponentsWithStats(joined)
        for x,y,w,h,_ in blobs[1:]:
            if not any(.76*(b-t) < h < 1.2*(b-t) and abs(y+h-b) < .24*h
                       and (x > r+h or x+w < l-h) for l,t,r,b in aligned):
                continue
            if not .06*h < w < .85*h or x < h or y < 1 or y+h >= len(view):
                continue
            # A sign, point or neighbouring digit rules out an isolated cell.
            if ink[y:y+h, x-h:x].any() or ink[y:y+h, x+w:x+w+round(.16*h)].any():
                continue
            digit,score,margin = read_glyph(ink[y:y+h,x:x+w])
            if score >= .75 and margin >= .04:
                yield step, digit, np.array([x,y,x+w,y+h])


def _verified_fields(view, aligned, dark, folder, expired):
    """Require repeated physical digits and a legible label on the same row."""
    observations = list(_lit_rows(view) if dark else _single_cells(view, aligned))
    while observations and not expired():
        _, _, first = observations[0]
        cluster = [q for q in observations if _overlap(q[2], first) > .65]
        observations = [q for q in observations if _overlap(q[2], first) <= .65]
        votes = {text: len({i for i, t, _ in cluster if t == text}) for _, text, _ in cluster}
        text = max(votes, key=votes.get)
        if votes[text] < 3 or any(n >= 2 for t, n in votes.items() if t != text):
            continue
        box = np.median([b for _, t, b in cluster if t == text], axis=0)
        suffix = _suffix(view, box, folder, expired, dark=dark)
        if suffix is not None:
            yield text, box, suffix[0], suffix[1]


def _misplaced_unit(row):
    """Do not replace a label on this line, or a confirmed measurement."""
    label = row.get("unit_bbox")
    if (not label or not row.get("estimate_only") or row.get("confirmed")
            or row.get("acceptance_passed") or row.get("alarm") is not None):
        return False
    _, top, _, base = row["bbox"]
    return label[3] < top or label[1] > base


def _locate_cells(rows, inv, dims, w, h):
    """Assign a panel, row and column in the rectified glass coordinate system.

    Preserve the optical boxes. When consecutive lines have aligned gutters,
    their midlines partition the glass into separate physical display cells.
    """
    from .paired_screen import map_quad
    screen, corners = map_quad((0,0,w,h), inv, dims)
    to_panel = np.linalg.inv(inv) @ np.diag([*dims,1])
    entries = []
    for index, item in enumerate(rows):
        box = item.get("digit_bbox") or item.get("primary_row_bbox") or item["bbox"]
        if _overlap(screen, box) < .90:
            continue
        rect, _ = map_quad(box, to_panel, np.array([w,h]))
        rect = np.asarray(rect) * [w,h,w,h]
        if item.get("unit_bbox") and _overlap(screen, item["unit_bbox"]) > .9:
            suffix, _ = map_quad(item["unit_bbox"], to_panel, np.array([w,h]))
            if rect[1] <= h*(suffix[1]+suffix[3])/2 <= rect[3]:
                rect[2] = max(rect[2], suffix[2]*w)
        if rect[3] - rect[1] < 2:
            continue
        entries.append((index, rect))
    lines = []
    for i, rect in sorted(entries, key=lambda it: it[1][1] + it[1][3]):
        if not lines or rect[1] > np.median([b[3] for _,b in lines[-1]]):
            lines.append([])
        lines[-1].append((i, rect))
    if len(lines) < 2 or all(len(line)==1 for line in lines):
        return
    gaps = []
    for line in lines:
        line.sort(key=lambda it: it[1][0])
        gaps.append([(a[2]+b[0])/2 for (_,a),(_,b) in zip(line,line[1:])])
    edges = [0.] + [(max(r[3] for _,r in a) + min(r[1] for _,r in b))/2
                    for a,b in zip(lines,lines[1:])] + [float(h)]
    for n, line in enumerate(lines):
        for col,(idx,rect) in enumerate(line):
            rows[idx] = dict(rows[idx], panel_bbox=screen, panel_corners=corners,
                             panel_row=n+1, panel_column=col+1)
        if not gaps[n]:
            continue
        peers = [g for j,g in enumerate(gaps) if abs(j-n)==1 and len(g)==len(gaps[n])
                 and np.max(np.abs(np.subtract(g,gaps[n]))) < .08*w]
        if not peers:
            continue
        cuts = [0., *gaps[n], float(w)]
        for col,(idx,rect) in enumerate(line):
            cell = [cuts[col], edges[n], cuts[col+1], edges[n+1]]
            if not (cell[0] <= rect[0] < rect[2] <= cell[2] and cell[1] <= rect[1] < rect[3] <= cell[3]):
                continue
            field, polygon = map_quad(cell, inv, dims)
            item = rows[idx]
            item.setdefault("digit_bbox", item.get("primary_row_bbox") or item["bbox"])
            item.update(primary_row_bbox=field, cell_corners=polygon)


def _matching_registers(views):
    """Match whole numbers in two projections, never mixing neighboring rows."""
    accepted = []
    for i, regs in enumerate(views):
        for reg in regs:
            if any(_overlap(reg.box, other.box) > .2 for other in accepted):
                continue
            neighbors = [(j, other) for j, group in enumerate(views) for other in group
                         if _overlap(reg.box, other.box) > .5]
            if any(other.text != reg.text for _, other in neighbors):
                continue
            if any(j != i and _overlap(reg.box, other.box) >= .8 for j, other in neighbors):
                accepted.append(reg)
    return accepted


def reflective_display(image, prior, folder, expired, ocr):
    """Find an independent passive LCD without borrowing the dial's calibration."""
    from .measurement_rows import find_registers
    from .paired_screen import map_quad
    if expired() or min(image.shape[:2]) < 80 or ocr is None:
        return prior
    existing = []
    if prior.get("kind") == "pointer" and prior.get("status") == "candidate":
        if (not prior.get("bbox") or not prior.get("review_required") or prior.get("channels")
                or prior.get("instruments") or prior.get("measurements")):
            return prior
        existing.append(prior)
    elif not _panel_eligible(prior):
        return prior
    dims = np.asarray(image.shape[1::-1])
    found = []
    for view, inv, _, w, h in _find_backlit_panels(image, reflective=True):
        screen, corners = map_quad((0,0,w,h), inv, dims)
        if expired() or any(_overlap(screen,q["bbox"]) > .05 for q in existing):
            continue
        projections = []
        green = view[:,:,1]
        # Rectification can blur the gaps between adjacent bars. A local
        # contrast view can confirm a native read, never supply one alone.
        sharp = cv2.addWeighted(green, 2., cv2.GaussianBlur(green, (0,0), .015*h), -1., 0)
        for channel in (view, green, sharp):
            src = channel if channel.ndim == 3 else cv2.cvtColor(channel, cv2.COLOR_GRAY2BGR)
            regs = [a for a in find_registers(src) if a.polarity == "dark" and a.votes >= 3
                    and a.support >= .8 and re.fullmatch(r"-?\d+\.\d+", a.text)]
            projections.append(regs)
            if expired():
                return prior
            if len(projections) == 2 and all(len(group) == 1 for group in projections):
                break
        candidates = _matching_registers(projections)
        fields = []
        for reg in candidates:
            label = _suffix(view, reg.box, folder, expired, dark=False)
            if not label or label[0] != _row_unit(view, reg.box, folder) or expired():
                continue
            if any(_overlap(label[1], q[1]) > .5 for q in fields):
                continue
            digit, _ = map_quad(reg.box, inv, dims)
            unit, _ = map_quad(label[1], inv, dims)
            row = dict(kind="digital", status="candidate", text=reg.text, value=float(reg.text),
                       bbox=digit if len(candidates)>1 else screen, screen_bbox=screen,
                       display_corners=corners, digit_bbox=digit, primary_row_bbox=digit,
                       unit=label[0], unit_bbox=unit, quantity=UNIT_QUANTITY[label[0]],
                       read_path="reflective_lcd", review_required=True, optical_only=True,
                       estimate_only=True, acceptance_passed=False, alarm=None, measurements=[])
            fields.append((row, label[1]))
        if not fields or expired():
            continue
        words = ocr.readtext(view, detail=1, paragraph=False)
        if any(_NONLIVE_LINE.search(word) or _PREFIX_EXCLUDE.search(word) for _,word,_ in words):
            continue
        found.extend(row for row, _ in fields)
    if expired() or not found:
        return prior
    return publish(existing+found, prior)


def complete_registers(image, prior, folder, expired):
    """Recover missing seven-segment rows on a panel with two established readings."""
    from .measurement_rows import find_registers
    from .paired_screen import map_quad

    known = prior.get("instruments") or []
    if (prior.get("status") != "multi_display" or len(known) < 2
            or prior.get("kind") != "digital" or prior.get("value") is not None
            or any(q.get("display_state") or q.get("unit_conflict") or not q.get("bbox")
                   or q.get("value") is None for q in known)):
        return prior
    if not any(q.get("read_path") in ("physical_display_row", "small_luminous_digits",
                                      "control_window", "lcd_glass_primary") for q in known):
        return prior
    dims = np.asarray(image.shape[1::-1])
    additions = []
    corrected = {}
    panels = []
    for view, inv, color, w, h in _find_backlit_panels(image):
        if expired():
            return prior
        region, _ = map_quad((0, 0, w, h), inv, dims)
        anchors = [q for q in known if _overlap(q["bbox"],region) > .8]
        if len(anchors) < 2:
            continue
        # Multiple threshold votes within each channel, plus agreement
        # between separate colour projections for each additional number.
        views = [view, cv2.cvtColor(view[:,:,1], cv2.COLOR_GRAY2BGR)]
        if color == "dark_led":
            _,g,r = cv2.split(view)
            # Suppress red light on the cyan channel and vice versa, while
            # retaining neutral white digits that appear next to coloured ones.
            for plane in (r, cv2.subtract(g, r // 2)):
                views.append(cv2.cvtColor(plane, cv2.COLOR_GRAY2BGR))
        hits = []
        matched = set()
        aligned = []
        for index, source in enumerate(views):
            if expired():
                return prior
            for reg in find_registers(source):
                if not re.fullmatch(r"[-+]?\d+\.\d+", reg.text):
                    continue
                box, _ = map_quad(reg.box, inv, dims)
                matches = [i for i,q in enumerate(anchors) if _overlap(q["bbox"],box) > .6]
                if len(matches) == 1 and anchors[matches[0]]["value"] == float(reg.text):
                    matched.add(matches[0])
                    aligned.append(reg.box)
                if not any(_overlap(q["bbox"],box) > .2 for q in known):
                    hits.append((index, reg, box))
        if len(matched) < 2:
            continue
        panels.append((inv, w, h))
        for _, reg, box in hits:
            if any(_overlap(q["bbox"],box) > .2 for q in additions):
                continue
            width = box[2] - box[0]
            peers = [(i,r) for i,r,b in hits if _overlap(b,box) > .6
                     and .75 * width < b[2] - b[0] < 1.33 * width]
            if len({i for i,_ in peers}) < 2 or any(r.text != reg.text for _,r in peers):
                continue
            unit = _row_unit(view, reg.box, folder)
            if not unit:
                continue
            additions.append(dict(kind="digital", status="candidate", text=reg.text,
                                  value=float(reg.text), bbox=box, primary_row_bbox=box,
                                  unit=unit, quantity=UNIT_QUANTITY.get(unit),
                                  read_path="rectified_segment_row", review_required=True,
                                  optical_only=True, estimate_only=True, alarm=None,
                                  acceptance_passed=False, measurements=[]))
            aligned.append(reg.box)
        if color not in ("dark_led", "blue"):
            continue
        for text, cell, unit, label in _verified_fields(view, aligned, color == "dark_led", folder, expired):
            box, _ = map_quad(cell, inv, dims)
            label_box, _ = map_quad(label, inv, dims)
            near = [i for i,q in enumerate(known) if _overlap(q["bbox"], box) > .2]
            evidence = dict(unit=unit, unit_bbox=label_box, quantity=UNIT_QUANTITY[unit],
                            unit_evidence="same_row_imprint", review_required=True, optical_only=True,
                            estimate_only=True, alarm=None, acceptance_passed=False, measurements=[])
            if near:
                if len(near) != 1:
                    continue
                i = near[0]
                q = known[i]
                if (q.get("value") == float(text) and _overlap(q["bbox"], box) > .7
                        and q.get("unit") != unit and _misplaced_unit(q)):
                    corrected[i] = dict(q, **evidence)
                    corrected[i].pop("unit_checks", None)
                continue
            if any(_overlap(q["bbox"],box) > .2 for q in additions):
                continue
            if _row_unit(view, cell, folder) != unit:
                continue
            # Keep the digit row distinct from the whole field. A lone digit
            # has no pitch reference, so localize it with its printed unit.
            field = [box[0], box[1], label_box[2], max(box[3], label_box[3])]
            additions.append(dict(kind="digital", status="candidate", text=text, value=float(text),
                                  bbox=field, primary_row_bbox=field if len(text)==1 else box, digit_bbox=box,
                                  read_path="verified_panel_register", **evidence))
    if not panels or expired():
        return prior
    rows = [corrected.get(i,q) for i,q in enumerate(known)] + additions
    for inv,w,h in panels:
        _locate_cells(rows, inv, dims, w, h)
    if not additions and not corrected and all(a is b for a,b in zip(known,rows)):
        return prior
    out = dict(prior, instruments=rows, instrument_count=len(rows))
    if corrected:
        # Drop the obsolete cross-line association from the aggregate as well.
        out["measurements"] = [m for m in prior.get("measurements", [])
                               if m.get("instrument_index") not in corrected]
    return out


def recover(image, p, ocr_reader, expired=lambda: False):
    """Recover >= 2 verified numeric+unit fields from backlit multi-row LCD/TFT cabinet displays."""
    if not _panel_eligible(p) or ocr_reader is None or expired() or min(image.shape[:2]) < 80:
        return p
    panels = _find_backlit_panels(image, max_panels=4)
    if not panels:
        return p
    accepted = []
    for view, inv_mat, color_name, pw, ph in panels:
        if expired():
            return p
        # Build clean high-contrast OCR input (dark text on white background works best for EasyOCR!)
        if color_name == "dark_led":
            # Glowing colored digits (yellow/orange/cyan/red/white) on black LED/OLED screen:
            # max(R, G, B) lights up ALL emissive digit hues equally, dilate subtly to bridge
            # 7-segment gaps, then invert to dark-on-white!
            lum = np.max(view, axis=2)
            p_lo, p_hi = np.percentile(lum, (15, 99))
            if p_hi - p_lo < 60:
                continue
            norm = np.clip((lum.astype(np.float32) - p_lo) * (255.0 / (p_hi - p_lo)), 0, 255).astype(np.uint8)
            norm_b = cv2.dilate(norm, np.ones((2, 2), np.uint8), iterations=1)
            ocr_views = [255 - norm, 255 - norm_b]
        elif color_name == "blue":
            # White-on-blue TFT has dark bg median on (R+G)/2; dark-on-cyan LCD has bright G bg median!
            rg = cv2.addWeighted(view[:, :, 2], 0.55, view[:, :, 1], 0.45, 0)
            p_lo_rg, p_hi_rg = np.percentile(rg, (4, 98))
            g_ch = view[:, :, 1]
            p_lo_g, p_hi_g = np.percentile(g_ch, (4, 98))
            if max(p_hi_rg - p_lo_rg, p_hi_g - p_lo_g) < 40:
                continue
            rg_norm = np.clip((rg.astype(np.float32) - p_lo_rg) * (255.0 / max(1.0, p_hi_rg - p_lo_rg)), 0, 255).astype(np.uint8)
            g_norm = np.clip((g_ch.astype(np.float32) - p_lo_g) * (255.0 / max(1.0, p_hi_g - p_lo_g)), 0, 255).astype(np.uint8)
            # Determine polarity: if most of the panel is dark in RG -> white-on-blue TFT -> invert RG
            if float(np.median(rg_norm)) < 115.0:
                ocr_views = [255 - rg_norm]
                # Mixed-colour TFT text may lose strokes under a single
                # luminance projection. Require both binary views to agree.
                for channel in (view[:, :, 2], cv2.max(view[:, :, 2], g_ch)):
                    low, high = np.percentile(channel, (15, 98))
                    if high-low < 40:
                        ocr_views = ocr_views[:1]
                        break
                    intensity = np.clip((channel.astype(np.float32)-low)*255/(high-low),0,255).astype(np.uint8)
                    ocr_views.append(cv2.threshold(intensity, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1])
            else:
                # Dark-on-cyan 7-segment LCD: bridge thin segment gaps softly with morphological erode (darkens gaps)
                bridged = cv2.erode(g_norm, np.ones((3, 3), np.uint8), iterations=1)
                ocr_views = [g_norm, bridged]
        else:
            # Dark digits on green/yellow backlight: green channel gives highest contrast
            g_ch = view[:, :, 1]
            p_lo, p_hi = np.percentile(g_ch, (2, 96))
            if p_hi - p_lo < 40:
                continue
            norm = np.clip((g_ch.astype(np.float32) - p_lo) * (255.0 / (p_hi - p_lo)), 0, 255).astype(np.uint8)
            ocr_views = [norm]

        panel_fields = []
        recognized = []
        for idx, ov in enumerate(ocr_views):
            if expired():
                return p
            # Two binarizations often collapse to the same pixels on a
            # monochrome display. Reuse the OCR result within this panel only.
            for old, items in recognized:
                if np.array_equal(old, ov):
                    raw_items = items
                    break
            else:
                raw_items = ocr_reader.readtext(ov, detail=1, paragraph=False)
                recognized.append((ov, raw_items))
            for num_s, val, unit, bbox, conf in _parse_ocr_boxes(
                raw_items, inv_mat, image.shape, pw, ph, require_decimal=(color_name == "dark_led")
            ):
                panel_fields.append({
                    "_view": idx,
                    "kind": "digital",
                    "status": "candidate",
                    "value": val,
                    "text": num_s,
                    "bbox": [round(v, 4) for v in bbox],
                    "primary_row_bbox": [round(v, 4) for v in bbox],
                    "unit": unit,
                    "quantity": UNIT_QUANTITY.get(unit),
                    "read_path": "backlit_panel_ocr",
                    "optical_only": True,
                    "estimate_only": True,
                    "review_required": True,
                    "alarm": None,
                    "acceptance_passed": False,
                    "measurements": [],
                    "ocr_conf": round(float(conf), 4),
                    "digit_evidence": "backlit_panel_easyocr",
                    "unit_evidence": "right_suffix",
                })
        if len(ocr_views) == 3:
            panel_fields = [a for a in panel_fields if not a["_view"] or any(
                b["_view"] and a["_view"] != b["_view"] and a["text"] == b["text"]
                and a["unit"] == b["unit"] and _overlap(a["bbox"], b["bbox"]) > .7
                for b in panel_fields)]
        for f in panel_fields:
            f.pop("_view")
        panel_fields = _dedup_fields(panel_fields)
        # Require >= 2 independent numeric+unit fields on the same backlit panel
        if len(panel_fields) >= 2:
            accepted.extend(panel_fields)

    accepted = _dedup_fields(accepted)
    if len(accepted) < 2 or expired():
        return p
    out = publish(accepted, p)
    out.update(prior_reason=p["reason"], review_required=True, optical_only=True, measurements=[], alarm=None)
    return out
