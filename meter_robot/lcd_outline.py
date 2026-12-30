"""Recover passive seven-segment LCD rows from four-sided glass and physical strokes."""
import cv2
import numpy as np


def _masks(g,small):
    for t in (9,30,65):
        yield cv2.Canny(g,t,t*2)
    for off in (4,-4):
        yield cv2.adaptiveThreshold(g,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY,41,off)
    for c in (0,2):
        yield cv2.Canny(cv2.GaussianBlur(small[:,:,c],(5,5),1.),18,50)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    for channel in (g,cv2.cvtColor(small,cv2.COLOR_BGR2HSV)[:,:,1]):
        for t in range(24,225,16):
            mask=cv2.threshold(channel,t,255,cv2.THRESH_BINARY)[1]
            yield cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
            yield cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)


def glasses(image):
    """Propose quadrilaterals even when a tilted screen was missed by the box detector."""
    h,w=image.shape[:2]
    scale=min(1.,1150/max(h,w))
    small=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale<1 else image
    g=cv2.GaussianBlur(cv2.cvtColor(small,cv2.COLOR_BGR2GRAY),(5,5),1.)
    boxes=[]
    for edge in _masks(g,small):
        contours=cv2.findContours(edge,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        for contour in contours:
            area=cv2.contourArea(contour)
            if not .003*g.size<area<.68*g.size:continue
            corners=cv2.approxPolyDP(contour,cv2.arcLength(contour,True)*.022,True)
            if len(corners)!=4 or not cv2.isContourConvex(corners):continue
            q=corners[:,0].astype('float32')/scale
            if cv2.contourArea(q,oriented=True)<0:q=q[::-1]
            side=np.roll(q,-1,axis=0)-q
            i=int(np.argmax(np.abs(side[:,0])*(side[:,0]>0)))
            q=np.roll(q,-i,axis=0);side=np.roll(side,-i,axis=0)
            lens=np.linalg.norm(side,axis=1)
            if min(lens[0::2])<75 or min(lens[1::2])<23:continue
            ratio=sum(lens[0::2])/sum(lens[1::2])
            if not 1.28<ratio<5.7:continue
            if not .68<lens[0]/lens[2]<1.47 or not .58<lens[1]/lens[3]<1.7:continue
            tang=side/lens[:,None]
            if min(tang[0,0],-tang[2,0])<.65 or np.max(abs((tang*np.roll(tang,1,axis=0)).sum(axis=1)))>.79:continue
            if any(np.max(np.linalg.norm(q-z,axis=1))<max(2,.02*lens[0])for z in boxes):continue
            boxes.append(q)
            if len(boxes)>=18:return boxes
    return boxes


def rectify(image,q):
    dest=np.float32([[0,0],[360,0],[360,128],[0,128]])
    warp=cv2.getPerspectiveTransform(q.astype('float32'),dest)
    return cv2.warpPerspective(image,warp,(360,128)),warp


def _zero():
    # Six active strokes; two distinct vertical electrodes on each side.
    patch=np.zeros((100,64),np.float32)
    for x in (9,54):
        for y in (13,59):cv2.line(patch,(x,y),(x,y+27),1.,15)
    for y in (7,92):cv2.line(patch,(17,y),(46,y),1.,14)
    return cv2.GaussianBlur(patch,(11,11),3.)

ZERO=_zero()


def tracks(g):
    """Use an intact repeated digit to estimate pitch; do not infer a blank digit."""
    g=cv2.GaussianBlur(g,(5,5),1.35).astype(np.float32)
    # Suppress gradual shadows without equalising away the faint electrodes.
    diff=cv2.GaussianBlur(g,(0,0),10)-g
    options=[]
    for h in (40,50,63,80,100,120):
        for w in (int(.52*h),int(.68*h),int(.85*h)):
            for dx in (.095,.20):
                m=cv2.resize(ZERO,(w,h))
                off=round(dx*h)
                m=cv2.warpAffine(m,np.float32([[1,-dx,off],[0,1,0]]),(w+off,h))
                c=cv2.matchTemplate(diff,m-m.mean(),cv2.TM_CCOEFF_NORMED)
                if c.max()<.59:continue
                yy,xx=np.where((cv2.dilate(c,np.ones((13,17),np.uint8))==c)&(c>.49))
                if not 3<=len(xx)<36:continue
                order=np.argsort(xx)
                for a in order:
                    line=[a]
                    for b in order:
                        prev=line[-1]
                        if not 1.03*w<=xx[b]-xx[prev]<=1.92*w or abs(yy[b]-yy[a])>.17*h:continue
                        if len(line)>1 and abs(xx[b]-2*xx[prev]+xx[line[-2]])>.16*w:continue
                        line.append(b)
                    if len(line)<3:continue
                    score=np.mean(c[yy[line],xx[line]])+.055*len(line)
                    options.append((float(score),np.stack([xx[line],yy[line]],axis=1),w,h,dx))
    return max(options,key=lambda z:z[0],default=None)


def read_track(a,track,debug=False):
    score,pos,w,h,dx=track
    pitch=float(np.median(np.diff(pos[:,0])))
    raw=cv2.GaussianBlur(a,(5,5),1.35).astype(np.float32)
    # Width is estimated independently of height to account for sensor tilt.
    mid=[];strength=[];background=[]
    for x,y in pos:
        def sample(u,v,r=.055):
            px=int(round(x+w*u+dx*h*(1-v)));py=int(round(y+h*v))
            rx=max(1,round(w*r));ry=max(1,round(h*r*.65))
            return float(np.median(raw[max(0,py-ry):py+ry+1,max(0,px-rx):px+rx+1]))
        bg=np.mean([sample(.5,.30),sample(.5,.70)])
        background.append(bg)
        sides=np.array([sample(u,v)for u in (.16,.84)for v in (.26,.74)])
        strokes=bg-np.r_[sides,sample(.5,.08),sample(.5,.92)]
        contrast=float(np.median(strokes))
        if contrast<4.:return None
        strength.append(contrast)
        mid.append([strokes.min()/contrast,(bg-sample(.5,.50))/contrast])
    contrast=np.median(strength)
    dots=[]
    for x,y in pos:
        gap=pitch-w
        cx=int(round(x-.5*gap+dx*h*.07))
        if cx<3 or gap<6:return None
        radius=max(2,round(.14*w))
        def sample_gap(v):
            u=int(round(cx+dx*h*(.93-v)));yy=int(round(y+h*v))
            return raw[yy-radius:min(128,yy+radius+1),max(0,u-radius):u+radius+1].mean()
        dots.append((np.mean([sample_gap(v) for v in (.52,.65,.74)])-
                     min(sample_gap(v) for v in (.865,.903,.94,.97)))/contrast)
    x,y=pos[0]
    # A true minus has no vertical extensions. Compare to the two neighboring
    # strips instead of thresholding the entire screen at a fixed gray level.
    cy=int(y+h*.5)
    r=int(x-.18*pitch)
    strip=raw[:,max(0,round(x-pitch*2.15)):r]
    if strip.shape[1]<.36*w:return None
    def band(v):
        y0=cy+round(h*v)
        rad=max(1,round(h*.032))
        return strip[y0-rad:y0+rad+1].mean(axis=0)
    flank=np.minimum(band(-.24),band(.24))
    ink=(flank-np.minimum.reduce([band(d) for d in (-.07,-.035,0,.035,.07)]))/contrast
    sign=float(np.max(np.convolve(ink,np.ones(int(w*.32))/int(w*.32),'valid')))
    mid=np.array(mid)
    if debug:return np.round([score,contrast,min(mid[:,0]),max(mid[:,1]),sign,*dots],2).tolist()
    if score<.84 or min(mid[:,0])<.38 or max(mid[:,1])>.32 or .25<sign<.40:return None
    # Do not mistake a row ending or beginning with zeroes for the whole row.
    # Check a full neighboring cell on each side for more vertical strokes.
    for j,direction in ((0,-1),(-1,1)):
        left,top=pos[j]
        xx=np.arange(round(left+direction*pitch),round(left+direction*pitch+w))
        xx=xx[(xx>=0)&(xx+dx*h<raw.shape[1]-1)]
        if len(xx)<2:continue
        vals=np.stack([raw[round(top+v*h),np.rint(xx+dx*h*(1-v)).astype(int)]
                       for v in (.19,.28,.36,.65,.73,.81)])
        dark=vals<background[j]-.49*contrast
        # A solid bezel covering the entire next cell cannot be an electrode.
        if len(xx)>.5*w and dark.mean()>.93:continue
        if np.count_nonzero(dark.sum(axis=0)>=5)>=.08*w:return None
        # A 2 or a 5 has diagonally opposite vertical strokes, never a
        # continuous column. Test each half of the neighboring cell too.
        if all(np.count_nonzero(half.all(axis=0))>=.085*w for half in np.split(dark,2)):
            return None
    rank=np.argsort(dots)
    if dots[rank[-1]]<.19 or dots[rank[-2]]>.58*dots[rank[-1]]:return None
    n=rank[-1]
    return ('-' if sign>=.40 else '')+'0'*n+'.'+'0'*(len(pos)-n)


def recover(image,prior,expired=lambda: False):
    """Read all-zero registers only with a visible decimal and agreement on the sign."""
    if (prior.get('value') is not None or prior.get('status')!='unreadable' or
        any(prior.get(k) for k in ('channels','display_state','state','active_terminal',
                                    'scale_selection_uncertain','target_face','measurements')) or
        prior.get('reason') in ('displayed_setting_or_stored_value','multiple_dials','multiple_displays')
        or (prior.get('displays_found') or 0)>1 or prior.get('adjacent_display_clipped')
        or prior.get('requested_quantity') or prior.get('requested_quantities')
        or min(image.shape[:2])<90 or expired()):
        return prior
    results=[]
    proposals=glasses(image)
    if prior.get('kind')=='digital' and (prior.get('displays_found') or 0)<=1:
        for key in ('screen_bbox','bbox'):
            if prior.get(key) is None:continue
            l,t,r,b=np.array(prior[key])*np.tile(image.shape[1::-1],2)
            if r-l>=85 and b-t>=28 and 1.32<(r-l)/(b-t)<5.4:
                proposals.append(np.float32([[l,t],[r,t],[r,b],[l,b]]))
    for q in proposals:
        for factor in (1.,1.25):
            if expired():return prior
            corners=q.mean(axis=0)+(q-q.mean(axis=0))*factor
            a,proj=rectify(image,corners)
            g=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
            line=tracks(g)
            if line is None:continue
            text=read_track(g,line)
            if not text:continue
            score,pos,w,h,dx=line
            x,y=pos.min(axis=0)
            if text.startswith('-'):x=max(0,int(x-1.5*w))
            r,b=pos.max(axis=0)+[w+dx*h,h]
            coords=np.float32([[[x,y],[r,y],[r,b],[x,b]]])
            points=cv2.perspectiveTransform(coords,np.linalg.inv(proj))[0]/image.shape[1::-1]
            box=np.r_[points.min(0),points.max(0)].clip(0,1)
            results.append((text,box,float(score-.055*len(pos))))
    if not results or expired():return prior
    text,box,corr=max(results,key=lambda v:v[2])
    if len(results)<2 and corr<.76:return prior
    if any(s!=text or np.linalg.norm(b[:2]+b[2:]-box[:2]-box[2:])>.16 for s,b,_ in results):return prior
    return dict(kind='digital',status='candidate',instrument_type='digital_meter',unit=None,
                text=text,value=float(text),digit_string=text.replace('.','').lstrip('-'),
                bbox=box.tolist(),reading_bbox=box.tolist(),classification=prior.get('classification'),
                read_path='lcd_closed_electrodes',electrode_matches=len(results),
                stroke_correlation=round(corr,4),decimal_method='visible_baseline_gap',
                alarm=None,acceptance_passed=False,original_refusal=prior.get('reason'))
