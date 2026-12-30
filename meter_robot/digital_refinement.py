"""Two-pass digit localization. No labels or meter-specific templates at inference."""
import cv2
import numpy as np


def select_digit_row(boxes):
    """Find a sloping row by pairwise line hypotheses; reject competing rows.

    Return original indices. Scale and residual thresholds are relative to glyph
    height, so this does not encode a particular meter's resolution or reading.
    """
    boxes = np.asarray(boxes, dtype=float)
    if len(boxes) < 3:
        return np.arange(len(boxes))
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    heights = boxes[:, 3] - boxes[:, 1]
    hypotheses = []
    for i in range(len(boxes)):
        for j in range(i+1, len(boxes)):
            dx, dy = centers[j]-centers[i]
            if abs(dx) < .5 * np.median(heights) or abs(dy/dx) > 1:
                continue
            slope = dy/dx
            residual = abs(centers[:, 1]-centers[i, 1]-slope*(centers[:, 0]-centers[i, 0]))
            scale = (heights[i]+heights[j])/2
            mask = (residual < .3*scale) & (heights > .55*scale) & (heights < 1.8*scale)
            inds = np.flatnonzero(mask)
            hypotheses.append((len(inds), -float(residual[mask].sum()), inds))
    if not hypotheses:
        return np.arange(len(boxes))
    hypotheses.sort(key=lambda item:item[:2], reverse=True)
    best = hypotheses[0][2]
    if len(best) < 3:
        return np.arange(len(boxes))
    # A second equally plausible display is ambiguous: preserve all for rejection.
    if any(n >= len(best)-1 and len(set(ids)&set(best)) == 0 for n, _, ids in hypotheses):
        return np.arange(len(boxes))
    return best


def text_of(result):
    order = result.boxes.xyxy[:, 0].argsort().cpu().tolist()
    return ''.join(str(int(result.boxes.cls[i])) for i in order)


def refine_digits(model, image):
    """Magnify the detected display region; retain disagreement as evidence.

    This is digit-only inference, not confirmation of decimal/sign absence.
    Both views share weights and must not be treated as independent models.
    """
    base = model.predict(image, imgsz=640, conf=.5, verbose=False)[0]
    original_text = text_of(base)
    selected = select_digit_row(base.boxes.xyxy.cpu().numpy())
    base = base[selected.tolist()]
    boxes = base.boxes.xyxy.cpu().numpy()
    if len(boxes) < 2:
        return base, {'base': original_text, 'row': text_of(base), 'refined': None, 'agreement': False}
    heights = boxes[:, 3] - boxes[:, 1]
    centers = (boxes[:, 1] + boxes[:, 3]) / 2
    height = float(np.median(heights))
    h, w = image.shape[:2]
    margin = height * .6
    x1 = max(0, int(boxes[:, 0].min() - margin))
    y1 = max(0, int(boxes[:, 1].min() - margin))
    x2 = min(w, int(boxes[:, 2].max() + margin))
    y2 = min(h, int(boxes[:, 3].max() + margin))
    crop = image[y1:y2, x1:x2]
    refined = model.predict(crop, imgsz=640, conf=.5, verbose=False)[0]
    evidence = {'base': original_text, 'row': text_of(base), 'refined': text_of(refined),
                'crop_xyxy': [x1, y1, x2, y2], 'shared_weights': True}
    evidence['agreement'] = evidence['base'] == evidence['refined']
    # Convert crop coordinates back to the original frame before downstream OCR.
    data = refined.boxes.data.clone()
    data[:, [0, 2]] += x1
    data[:, [1, 3]] += y1
    mapped = base.new()
    mapped.update(boxes=data)
    return mapped, evidence
