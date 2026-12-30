"""Verify an OL overload annunciation on passive multimeter glass."""
import cv2
import numpy as np
from .lcd_geometry import normal, read_glyph, STROKES


def l_templates():
    masks = []
    for aspect in (.40, .55, .67):
        for slant in (0, .10, .20):
            for thickness in (3, 6, 9):
                image = np.zeros((80, 96), np.uint8)
                for segment in 'fed':
                    x, y, a, b = STROKES[segment]
                    def point(u, v):
                        return int(12 + 64 * (u * aspect + slant * (1-v))), int(6+64*v)
                    cv2.line(image, point(x,y), point(a,b), 1, thickness)
                x, y, w, h = cv2.boundingRect(image)
                masks.append(normal(image[y:y+h, x:x+w]))
    return np.stack(masks)


L_MASKS = l_templates()
L_NORMS = np.sum(L_MASKS ** 2, axis=1)


def rows_with_ol(ink):
    height, width = ink.shape
    work = cv2.copyMakeBorder(ink, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
    for kernel in ((3,1), (5,1), (5,3), (7,3)):
        linked = cv2.morphologyEx(work, cv2.MORPH_CLOSE, np.ones(kernel, np.uint8))
        components = cv2.connectedComponentsWithStats(linked)[2][1:]
        cells = []
        for x,y,w,h,_ in components:
            if not (.23*height <= h <= .97*height and h>=13 and .22<=w/h<=.92):
                continue
            raw=work[y:y+h,x:x+w]
            x0,y0,w0,h0=cv2.boundingRect(raw)
            if not w0 or not h0:continue
            raw=raw[y0:y0+h0,x0:x0+w0]
            digit,ds,margin=read_glyph(raw)
            v=normal(raw)
            ls=float(np.max(2*(L_MASKS@v)/(L_NORMS+np.square(v).sum())))
            cls='O' if digit=='0' and ds>=.77 and margin>=.025 else 'L' if ls>=.80 and ls-ds>=.065 else None
            cells.append((x+x0-4,y+y0-4,w0,h0,cls,max(ds,ls)))
        for x,y,w,h,c,s in cells:
            if c!='O':continue
            for l,t,a,b,k,ss in cells:
                if k!='L' or not .63*h<=b<=1.27*h:continue
                if not (x+.75*w<l<x+w+.55*h and abs(t+b-y-h)<.17*h):continue
                # Any other large stroke at the same baseline makes this an
                # incomplete reading of a longer word rather than isolated OL.
                if any((xx<x-.12*h or xx>l+a+.12*h) and abs(yy+hh-y-h)<.18*h and .60*h<=hh<=1.28*h
                       for xx,yy,ww,hh,_,_ in cells):continue
                yield x,y,l+a,max(t+b,y+h),min(s,ss)


def read_tile(tile):
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    if min(h,w)<6:return None
    gray=cv2.resize(gray,(max(16,round(w*72/h)),72),interpolation=cv2.INTER_LINEAR)
    inner=gray[3:-3,4:-4]
    if inner.size==0:return None
    high=np.percentile(inner,78)
    span=high-np.percentile(inner,9)
    if span<15:return None
    otsu=cv2.threshold(inner,0,255,cv2.THRESH_OTSU)[0]
    hits=[]
    for cut in (otsu, high-.48*span, high-.67*span,high-.80*span):
        options=list(rows_with_ol((gray<cut).astype(np.uint8)))
        if options:hits.append(max(options,key=lambda x:x[-1]))
    for box in hits:
        support=sum(max(abs(np.array(h[:4])-box[:4]))<=.14*(box[3]-box[1]) for h in hits)
        if support>=2:return box
    return None


def overrange_evidence(image, prior):
    """Limit status verification to an empty reading or OCR-confusable 0/1 output."""
    word=prior.get('text')
    if prior.get('channels') or (word is not None and word.replace('.','') not in ('0','00','01','10','1')):
        return None
    from .rectified_lcd import rectified_windows
    h,w=image.shape[:2]
    box=prior.get('bbox')
    windows=[]
    if box:
        x,y,a,b=np.clip(np.rint(np.asarray(box)*[w,h,w,h]).astype(int),0,[w,h,w,h])
        if b>y+8 and a>x+14 and .8<(a-x)/(b-y)<10:
            windows.append((np.array([[x,y],[a,y],[a,b],[x,b]],np.float32),(a-x)/(b-y)))
    for quad,tile in rectified_windows(image,limit=7):
        windows.append((quad,tile.shape[1]/tile.shape[0]))
    for quad,ratio in windows:
        q=quad.mean(0)+(quad-quad.mean(0))*1.09
        width=round(72*ratio)
        target=np.array([[0,0],[width-1,0],[width-1,71],[0,71]],np.float32)
        perspective=cv2.getPerspectiveTransform(q.astype(np.float32),target)
        glass=cv2.warpPerspective(image,perspective,(width,72))
        evidence=read_tile(glass)
        if evidence is None:continue
        x,y,a,b,_=evidence
        box_points=np.array([[[x,y],[a,y],[a,b],[x,b]]],np.float32)
        pixels=cv2.perspectiveTransform(box_points,np.linalg.inv(perspective))[0]
        return np.clip(np.r_[pixels.min(0),pixels.max(0)]/[w,h,w,h],0,1).tolist()
    return None

def resolve_overrange(image, result):
    bounds = overrange_evidence(image, result)
    if bounds is None:
        return result
    status = dict(result, status='unreadable', display_state='over_range',
                text=None, value=None, digit_string=None, unit=None, alarm=None,
                acceptance_passed=False, reason='meter_indicates_over_range',
                read_path='lcd_overrange', status_bbox=bounds)
    for numeric_field in ('decimal_method', 'unit_evidence', 'unit_bbox'):
        status.pop(numeric_field, None)
    return status
