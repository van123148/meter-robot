"""Recover an omitted terminal cell from a fully imaged luminous row."""
import cv2
import numpy as np

from meter_robot.emissive_cells import candidates, extract
from meter_robot.measurement_units import inspection_result


def eligible(prior):
    text = prior.get('text') or ''
    if not (prior.get('kind') == 'digital' and prior.get('status') == 'candidate'
            and prior.get('value') is not None and text.isdigit() and 2 <= len(text) <= 7
            and prior.get('bbox') and prior.get('read_path') == 'lcd_verified_row'):
        return False
    return (not any(prior.get(k) for k in ('unit', 'state', 'display_state', 'channels', 'alarm',
            'requested_quantity', 'requested_quantities', 'active_range', 'adjacent_display_clipped'))
            and (prior.get('displays_found') or 0) <= 1)


def faint_point(tile, bounds):
    # Faint punctuators can disappear before the bright strokes. Veto a
    # repeatable isolated lower dot rather than publish an uncertain integer.
    l,t,w,h=bounds
    peak=np.percentile(tile,98)
    marks=[]
    for cut in (.44,.54,.64):
        for x,y,a,b,n in cv2.connectedComponentsWithStats(np.uint8(tile>cut*peak))[2][1:]:
            if not (.04*h<=b<=.20*h and .5<=a/b<=1.8 and n>.40*a*b):
                continue
            cx,cy=x+a*.5,y+b*.5
            if l<cx<l+w and t+.78*h<cy<t+1.10*h:
                if any(cut!=level and abs(cx-i)+abs(cy-j)<.09*h for level,i,j in marks):
                    return True
                marks.append((cut,cx,cy))
    return False


def review(reader,image,prior):
    if (not eligible(prior) or reader.target_quantity is not None or reader._over_budget()
            or image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<48):
        return prior
    old=prior['text']
    left,top,right,bottom=prior['bbox']
    accepted=[]
    for mode,index,text,support,quad,tile in candidates(image):
        if reader._over_budget():
            return prior
        cx,cy=quad.mean(0)
        if not (left<cx<right and top<cy<bottom):
            return prior
        if support<3:continue
        if not text.isdigit() or not text.startswith(old) or len(text)!=len(old)+1:
            return prior
        if quad.min()<0 or quad.max()>1:continue
        # Require the entire optical sequence to occupy the original screen.
        # A number in another window must never supply a terminal character.
        base=(quad[0,0]+quad[3,0])*.5
        end=(quad[1,0]+quad[2,0])*.5
        pitch=(end-base)/len(text)
        height=np.mean(quad[2:,1])-np.mean(quad[:2,1])
        if (pitch<=0 or height<=0 or abs(left-base)>.55*pitch
                or abs(right-end)>.55*pitch or not .48<height/(bottom-top)<1.5):
            continue
        observations=extract(tile)
        if any(word!=text for word,_,_,_ in observations):
            return prior
        if faint_point(tile, np.median([b for _,_,_,b in observations],axis=0)):
            return prior
        accepted.append((mode,index,text,quad))
    if len({(q[0],q[1]) for q in accepted})<2 or len({q[2] for q in accepted})!=1:
        return prior
    quads=np.stack([q[3] for q in accepted])
    quad=np.median(quads,axis=0)
    if np.max(np.ptp(quads,axis=0))>.12*np.linalg.norm(quad[0]-quad[3]):
        return prior
    word=accepted[0][2]
    result=dict(kind='digital',status='candidate',instrument_type='digital_meter',unit=None,
                value=float(word),text=word,digit_string=word,alarm=None,confidence_calibrated=False,
                estimate_only=True,acceptance_passed=False,bbox=np.r_[quad.min(0),quad.max(0)].tolist(),
                displays_found=1,emission_corners=quad.tolist(),read_path='emissive_right_cell',
                classification=dict(family='digital',source='emissive_right_cell'))
    return inspection_result(result)
