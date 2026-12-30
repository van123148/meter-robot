"""Find illuminated number rows inside separate physical display windows."""
from collections import Counter
import re
import cv2
import numpy as np
import torch
from .led_rows import LedTranscriber, decode_runs, row_crop, row_input, tensor_images


PANEL_NUMBER = re.compile(r'-?\d+(?:\.\d*)?')


def panel_windows(image):
    """Return number-row boxes and surrounding dark-window boxes in native pixels."""
    height, width = image.shape[:2]
    factor = min(1., 960 / max(width, height))
    view = cv2.resize(image, (max(1, round(width*factor)), max(1, round(height*factor))),
                      interpolation=cv2.INTER_AREA)
    h, w = view.shape[:2]
    if min(h, w) < 28:
        return []
    blue, green, red = cv2.split(view.astype(np.int16))
    excess = red - np.maximum(blue, green)
    lit = (red > 65) & (excess > np.maximum(19, red*.19))
    luminance = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    found = []
    # Bright glyphs make holes in the dark glass. Its outside contour still
    # encloses both the sign and the decimal point, including separated strokes.
    for level in (42, 55, 68, 80, 94, 105, 122):
        dark = (luminance < level).astype(np.uint8)
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours = cv2.findContours(dark, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            if bh < 9 or bw < 22 or bh > .54*h or not 1.35 < bw/bh < 10:
                continue
            if cv2.contourArea(contour) < .69*bw*bh:
                continue
            inside = lit[y:y+bh, x:x+bw]
            density = inside.mean()
            if not .025 < density < .65:
                continue
            glass = view[y:y+bh, x:x+bw]
            if np.median(np.max(glass[~inside],axis=1)) > 118:
                continue
            # Use only components near the text baseline. A single hot pixel
            # or the red wire outside a window cannot stretch the crop.
            _, _, stats, _ = cv2.connectedComponentsWithStats(inside.astype(np.uint8))
            pieces = stats[1:]
            pieces = pieces[(pieces[:,4] >= max(2, .0005*bw*bh)) & (pieces[:,3] >= 2)]
            if not len(pieces):
                continue
            p = pieces[np.argmax(pieces[:,4])]
            middle = p[1]+p[3]/2
            pieces = pieces[(pieces[:,1] <= middle+p[3]*.68) &
                            (pieces[:,1]+pieces[:,3] >= middle-p[3]*.68)]
            low = pieces[:,:2].min(0)
            high = (pieces[:,:2]+pieces[:,2:4]).max(0)
            rw, rh = high-low
            if rh < .24*bh or rw < .20*bw or not 1.0 < rw/max(1,rh) < 10:
                continue
            # Reject a fragment of a display clipped by the photograph.
            edge_margin=max(2,.34*rh)
            if (x+low[0] <= edge_margin or x+high[0] >= w-edge_margin or
                    y+low[1] <= 1 or y+high[1] >= h-1):
                continue
            row = np.r_[low+[x,y], high+[x,y]].astype(float)/factor
            window = np.array([x,y,x+bw,y+bh],dtype=float)/factor
            quality = float(cv2.contourArea(contour)/(bw*bh)) + min(density,.22)
            found.append((quality, row, window))
    kept = []
    for _, row, window in sorted(found,key=lambda item:-item[0]):
        centre = (row[:2]+row[2:])/2
        if any(np.all(centre >= prev[:2]) and np.all(centre <= prev[2:]) for _,prev in kept):
            continue
        kept.append((row,window))
    glass_windows=kept.copy()
    # A dark window may merge into the surrounding panel or indicator lamps.
    # Look for separated groups of illuminated strokes on a confirmed baseline.
    for anchor,_ in glass_windows:
        ref=anchor*factor
        rh=ref[3]-ref[1];cy=(ref[1]+ref[3])/2
        y0=max(0,int(cy-1.05*rh));y1=min(h,int(np.ceil(cy+1.05*rh)))
        strip=lit[y0:y1]
        columns=(strip.sum(axis=0)>=max(2,.09*rh)).astype(np.uint8)[None,:]
        width_kernel=max(3,round(.45*rh))
        groups=cv2.morphologyEx(columns,cv2.MORPH_CLOSE,np.ones((1,width_kernel),np.uint8))
        for contour in cv2.findContours(groups,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,_,bw,_=cv2.boundingRect(contour)
            if not 1.15*rh<bw<9.5*rh:continue
            left=max(0,x-1);right=min(w,x+bw+1)
            yy,xx=np.nonzero(strip[:,left:right])
            if not len(yy):continue
            a,b,c,d=left+int(xx.min()),y0+int(yy.min()),left+int(xx.max())+1,y0+int(yy.max())+1
            if not .64*rh<d-b<1.48*rh or a<.50*rh or w-c<.50*rh:continue
            glass=luminance[b:d,a:c]
            unlit=~lit[b:d,a:c]
            if unlit.mean()<.27 or np.median(glass[unlit])>100:continue
            row=np.array([a,b,c,d],float)/factor
            if any(min(row[2],other[2])-max(row[0],other[0])>.30*min(row[2]-row[0],other[2]-other[0])
                   and abs(row[[1,3]].mean()-other[[1,3]].mean())<rh/factor for other,_ in kept):
                continue
            kept.append((row,row.copy()))
    return kept


def clipped_neighbour(image,row):
    """Positive evidence for a second display cut by a photograph's side."""
    h,w=image.shape[:2]
    rh=row[3]-row[1];cy=(row[3]+row[1])/2
    if rh<.065*h:return False
    strip=image[max(0,int(cy-.67*rh)):min(h,int(cy+.67*rh))]
    for edge in (strip[:,:max(2,int(.66*rh))],strip[:,-max(2,int(.66*rh)):]):
        b,g,r=cv2.split(edge.astype(np.int16))
        if ((r>78)&(r-np.maximum(b,g)>28)).mean()>.085:return True
    return False


def aligned_rows(windows):
    """Find separate neighbouring displays with compatible character heights and baselines."""
    if len(windows)<2:
        return []
    best = []
    for row,_ in windows:
        height = row[3]-row[1]
        y = (row[1]+row[3])/2
        group = [(other, win) for other,win in windows
                 if .58*height <= other[3]-other[1] <= 1.72*height
                 and abs((other[1]+other[3])/2-y) <= .68*height]
        group.sort(key=lambda item:item[0][0])
        if len(group)<2 or any(a[0][2]>=b[0][0] for a,b in zip(group,group[1:])):
            continue
        if len(group)>len(best):
            best = group
    return best


class PanelTranscriber:
    def __init__(self, weights, device):
        self.device = device
        self.model = LedTranscriber().to(device).eval()
        self.model.load_state_dict(torch.load(weights,map_location=device,weights_only=True))

    @torch.inference_mode()
    def read(self, image, windows):
        margins = ((.035,.08),(.075,.17),(.12,.25))
        crops = [row_input(row_crop(image,row,margin)) for row,_ in windows for margin in margins]
        readings = decode_runs(self.model(tensor_images(crops,self.device)))
        h,w = image.shape[:2]
        results = []
        for i,(row,_) in enumerate(windows):
            variants = readings[i*len(margins):(i+1)*len(margins)]
            word,votes = Counter(s for s,_ in variants).most_common(1)[0]
            support = sorted((p for s,p in variants if s==word),reverse=True)
            accepted = votes>=2 and support[1]>=.79 and PANEL_NUMBER.fullmatch(word)
            results.append(dict(text=word if accepted else None, value=float(word) if accepted else None,
                                status='candidate' if accepted else 'unreadable',
                                bbox=(row/[w,h,w,h]).tolist(), unit=None))
        return results
