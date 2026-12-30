"""Count a contiguous row of physical graduations about a measured shaft when both ends are legible."""
import cv2
import numpy as np
from scipy.signal import find_peaks
from .shaft_scale_fan import scale_fans


def rows(gray,shaft):
    options=[]
    for strength,center,radius,_,line in scale_fans(gray,shaft):
        d=line[1]-line[0];d/=np.linalg.norm(d);normal=np.array([-d[1],d[0]])
        alpha=np.linspace(-1.60,1.60,961);ray=np.cos(alpha[:,None])*d+np.sin(alpha[:,None])*normal
        for factor in (.90,.96,1.,1.05,1.11):
            grid=(center+ray[:,None]*(radius*factor+np.linspace(-.035,.035,13)[None,:,None]*radius)).astype('f')
            band=cv2.remap(gray,grid[:,:,0],grid[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=244).astype('f')
            ink=cv2.GaussianBlur(band,(1,25),0)-band
            features=np.maximum(ink,0).mean(axis=1)
            threshold=max(3.,np.percentile(features,82)*.33)
            peak,_=find_peaks(features,prominence=threshold,distance=4)
            for a,b in zip(peak[:-1],peak[1:]):
                pitch=b-a
                if not 5<=pitch<=30:continue
                run=[int(a),int(b)];gap=float(pitch)
                for v in peak[peak>b]:
                    dx=v-run[-1]
                    if dx<.63*gap:continue
                    if not .63*gap<dx<1.48*gap:break
                    run.append(int(v));gap=.75*gap+.25*dx
                tang=alpha[run]
                if len(run)<13 or tang[0]>-.065 or tang[-1]<.065 or not .87<np.ptp(tang)<2.20:continue
                gaps=np.diff(tang);precision=np.median(abs(gaps-np.median(gaps)))/np.median(gaps)
                if precision>.23:continue
                contrast=float(np.median(features[run]))
                if contrast<6:continue
                # Count true tick intervals; perspective can change their angular width.
                frac=float(np.interp(0,tang,np.arange(len(run)))/(len(run)-1))
                ends=center+radius*factor*ray[[run[0],run[-1]]]
                options.append(dict(n=len(run)-1,fraction=frac,ends=ends,center=center,ray=center+radius*factor*d,
                    strength=len(run)+min(2.0,contrast/35)-precision,angles=tang[[0,-1]].tolist()))
    unique=[]
    for o in sorted(options,key=lambda o:-o['strength']):
        if any(q['n']==o['n'] and abs(q['fraction']-o['fraction'])<.012 for q in unique):continue
        unique.append(o)
        if len(unique)==8:break
    return unique


def read_endpoints(ocr,gray,candidate):
    from .electrical_arc_text import loose_text_boxes,read_patches
    ends=np.array(candidate['ends']);center=candidate['center']
    catalog=[set(),set()]
    for j,point in enumerate(ends):
        delta=point-center;rad=np.linalg.norm(delta)
        for scale in (1.09,1.17,1.25):
            p=center+delta*scale
            for angle in (0.,-40.,40.,65.):
                mat=cv2.getRotationMatrix2D(tuple(p),angle,1)
                hw,hh=np.maximum([19,14],np.rint([.17*rad,.11*rad]).astype(int))
                mat[:,2]+=np.array([hw,hh])-p
                patch=cv2.warpAffine(gray,mat,(2*hw,2*hh),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=244)
                lo,hi=np.percentile(patch,[6,90])
                if hi-lo<9:continue
                patch=np.uint8(np.clip((patch.astype('f')-lo)*255/(hi-lo),0,255))
                patch=cv2.resize(patch,(132,86),interpolation=cv2.INTER_CUBIC)
                boxes=[z for z in loose_text_boxes(patch) if 16<(z[0]+z[2])/2<116 and 12<(z[1]+z[3])/2<74]
                for word,cf,_ in read_patches(ocr,patch,boxes):
                    if cf>.74:catalog[j].add(float(word.replace(',','.')))
                out=ocr.recognize(patch,horizontal_list=[[16,116,14,74]],free_list=[],detail=1,
                                  reformat=False,allowlist='0123456789.-')
                for _,strval,cf in out:
                    try:v=float(strval)
                    except ValueError:continue
                    if cf>=.70 and np.isfinite(v):catalog[j].add(v)
    return catalog


def review(image,box,needle,ocr,prior,second):
    if not second or second.get('read_path')!='numbered_tick_grid' or second.get('exact_labels',0)<2:return None
    actual=sorted({float(row[0]) for row in second.get('printed_matches',[]) if row[2]})
    if len(actual)<2 or prior.get('value') is not None and len(prior.get('scale_values') or prior.get('anchor_values') or [])>2:return None
    x,y,r,b=box;tile=image[y:b,x:r];_,prob=needle.probabilities(tile)
    from .electrical_needle import segments
    seg=segments(prob)
    if not seg or seg[0][0]<.84:return None
    zoom=560/max(tile.shape[:2]);view=cv2.resize(tile,None,fx=zoom,fy=zoom,interpolation=cv2.INTER_CUBIC)
    shape=np.array(view.shape[1::-1]);gray=view[:,:,2]
    proposals=rows(gray,seg[0][1]*shape)
    if not proposals:return None
    c=proposals[0];n=c['n']
    if n<15 or n%5!=0:return None
    a,b=actual[0],actual[-1]
    division=(b-a)/n
    if division<=0:return None
    mantissa=division/(10.**np.floor(np.log10(division)))
    if min(abs(np.array([1.,2.,2.5,5.])-mantissa))>.04:return None
    ends=read_endpoints(ocr,gray,c)
    old_range=prior.get('scale_values') or prior.get('anchor_values') or []
    incompatible=False
    if len(old_range)>=2 and np.ptp(old_range)>0:
        old_pitch=np.ptp(old_range)/n
        m=old_pitch/10.**np.floor(np.log10(old_pitch))
        incompatible=min(abs(np.array([1.,2.,2.5,5.])-m))>.12
    # The alternate OCR range must explain an actual integer number of standard divisions.
    # When only the zero can be reread in isolation, require the explicit nonzero word
    # on the opposite side and an observed competing range incompatible with that tick count.
    printed=dict((float(z[0]),float(z[1])) for z in second['printed_matches'] if z[2])
    independent_zero=a==0 and a in ends[0] and a not in ends[1] and incompatible and printed[b]>printed[a] and (
        prior.get('unit')==second.get('unit') and max(old_range)<.55*b and c['ends'][1][0]>c['ends'][0][0])
    if a in ends[0] and b in ends[1] and b not in ends[0]:v=a+c['fraction']*(b-a)
    elif b in ends[0] and a in ends[1] and b not in ends[1]:v=b-c['fraction']*(b-a)
    elif independent_zero:v=a+c['fraction']*(b-a)
    else:return None
    size=np.array(image.shape[1::-1]);to_frame=lambda pts:((np.asarray(pts)/shape*(box[2:]-box[:2])+box[:2])/size).tolist()
    return dict(second,value=float(v),anchor_values=[a,b],anchor_xy_normalized=to_frame(c['ends']),
        pivot_xy_normalized=to_frame(c['center']),tip_xy_normalized=to_frame(c['ray']),
        counted_divisions=int(n),physical_division=float(division),read_path='visible_endpoints_counted_divisions',
        endpoint_check='zero_and_independent_range_word' if independent_zero else 'both_words')
