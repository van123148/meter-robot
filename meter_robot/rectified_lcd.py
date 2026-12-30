"""Locate rectangular glass in a rotated scene; verify its reading on rectified native pixels."""
from collections import Counter
import cv2
import numpy as np
import torch
from .row_ctc import RowCTC,prep,decode
from .lcd_line import dominant_row,decimal_gaps


def separated_row(result):
    """Separate an isolated status field such as '01' from a five-cell reading."""
    boxes=result.boxes.xyxy.cpu().numpy()
    cls=result.boxes.cls.cpu().numpy()
    ids=np.where(cls<10)[0]
    groups=[]
    for anchor in ids:
        heights=boxes[:,3]-boxes[:,1];y=boxes[:,[1,3]].mean(1)
        near=ids[(abs(y[ids]-y[anchor])<heights[anchor]*.42)&
                 (heights[ids]>heights[anchor]*.65)&(heights[ids]<heights[anchor]*1.4)]
        near=near[np.argsort(boxes[near,0])]
        centers=boxes[near][:,[0,2]].mean(1)
        gaps=np.diff(centers)
        if len(gaps)<2:continue
        splits=np.where(gaps>1.76*np.median(gaps))[0]+1
        if not len(splits):continue
        for group in np.split(near,splits):
            if len(group)<3:continue
            gaps=np.diff(boxes[group][:,[0,2]].mean(1))
            if min(gaps)<.61*np.median(gaps) or max(gaps)>1.45*np.median(gaps):continue
            groups.append((len(group)*np.median(heights[group]),group))
    if not groups:return None
    group=max(groups,key=lambda item:item[0])[1]
    return ''.join(str(int(k)) for k in cls[group]),boxes[group]


def rectified_windows(image, limit=12):
    h,w=image.shape[:2];scale=min(1.,850/max(h,w))
    v=cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))))
    gray=cv2.cvtColor(v,cv2.COLOR_BGR2GRAY)
    smooth=cv2.GaussianBlur(gray,(3,3),.7)
    edges=cv2.Canny(smooth,32,94)
    edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    found=[]
    contours=list(cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0])
    # A rim at one grayscale threshold may merge into the panel; a second
    # threshold can still outline the glass against its surround.
    for level in (52,85,118,150,185,215):
        binary=cv2.morphologyEx((smooth<level).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        contours.extend(cv2.findContours(binary,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0])
    for c in contours:
        if cv2.contourArea(c)<180:continue
        poly=cv2.approxPolyDP(c,.027*cv2.arcLength(c,True),True)
        if len(poly)!=4 or not cv2.isContourConvex(poly):continue
        pts=poly[:,0].astype(np.float32)
        # Choose the longer parallel pair as the top and bottom display edges.
        sides=np.linalg.norm(pts-np.roll(pts,-1,axis=0),axis=1)
        if sides[1]+sides[3]>sides[0]+sides[2]:pts=np.roll(pts,-1,axis=0)
        if pts[:2,1].mean()>pts[2:,1].mean():pts=np.roll(pts,2,axis=0)
        if pts[0,0]>pts[1,0]:pts=pts[[1,0,3,2]]
        left,topright,br,bl=pts
        bw=(np.linalg.norm(left-topright)+np.linalg.norm(br-bl))*.5
        bh=(np.linalg.norm(left-bl)+np.linalg.norm(topright-br))*.5
        if bh<7 or bw<25 or not 1.65<bw/bh<10.5 or bw*bh>.52*gray.size:continue
        if abs((topright-left)[1])>.92*bw:continue
        if cv2.contourArea(c)<.81*bw*bh:continue
        center=pts.mean(0)
        aspect=round(bw/bh*48);dst=np.array([[0,0],[aspect-1,0],[aspect-1,47],[0,47]],np.float32)
        matrix=cv2.getPerspectiveTransform(pts/scale,dst)
        tile=cv2.warpPerspective(image,matrix,(aspect,48))
        g=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)[5:-5,7:-7]
        if g.shape[1]<25:continue
        gx=cv2.Sobel(g,cv2.CV_32F,1,0);gy=cv2.Sobel(g,cv2.CV_32F,0,1)
        contrast=np.percentile(g,85)-float(np.percentile(g,10))
        if contrast<11 or np.mean(abs(gx)>30)<.045 or np.mean(abs(gy)>30)<.035:continue
        # Lettering and rulers often form a rectangle but cover the entire panel
        # with texture. Glass containing segmented glyphs has a uniform base.
        std=cv2.blur(g.astype(np.float32)**2,(3,3))-cv2.blur(g.astype(np.float32),(3,3))**2
        flats=float(np.mean(std<18))
        # Parallel dark/light transitions inside a central stripe score higher
        # than the texture on a printed ruler or the perimeter of a label.
        inner=g[:,g.shape[1]//7:-max(1,g.shape[1]//7)]
        ink=(inner<np.percentile(inner,77)-max(9,.22*contrast)).astype(np.uint8)
        transitions=float(np.mean(np.count_nonzero(np.diff(ink,axis=1),axis=1)))
        likeness=max(0.,1-abs(transitions-8)/15.)
        strength=(.37+flats)*(.48+likeness)*min(1.,contrast/36)*min(1.,bw/68)
        found.append((strength,pts/scale,bw*bh,center, tile))
    keep=[]
    for entry in sorted(found,key=lambda v:-v[0]):
        _,pts,area,center,_=entry
        if any(np.linalg.norm(c-center)<.10*area**.5 and .57<a/area<1.7 for _,_,a,c,_ in keep):continue
        keep.append(entry)
        if len(keep)>=limit:break
    return [(v[1],v[4]) for v in keep]


def visible_points(tile,cells):
    """Find a compact dark component in the gap along the glyph baseline."""
    gray=cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY)
    centers=cells[:,[0,2]].mean(1)
    gaps=set()
    for idx,(a,b) in enumerate(zip(cells,cells[1:]),1):
        height=np.median([a[3]-a[1],b[3]-b[1]])
        base=(a[3]+b[3])/2
        x=max(0,int(centers[idx-1]));r=min(gray.shape[1],int(centers[idx]))
        t=max(0,int(base-height*.52));bottom=min(gray.shape[0],int(base+height*.19)+1)
        if r-x<4 or bottom-t<4:continue
        region=gray[t:bottom,x:r]
        binary=cv2.threshold(region,0,1,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
        _,_,stats,_=cv2.connectedComponentsWithStats(binary)
        for l,top,w,h,area in stats[1:]:
            if l<=0 or l+w>=region.shape[1] or top==0:continue
            if not 1<=h<=.21*height or not 1<=w<=.22*height or max(h,w)>2.1*min(h,w):continue
            if area<2 or area<.47*h*w or not base-.22*height<=t+top+h/2<=base+.08*height:continue
            pos=(l+w/2)/(r-x)
            if .22<=pos<=.84:gaps.add(idx)
    return gaps

class RectifiedLCD:
    def __init__(self,weights,device):
        self.device=device
        self.net=RowCTC().to(device).eval()
        self.net.load_state_dict(torch.load(weights,weights_only=True,map_location=device))

    @torch.inference_mode()
    def inspect(self,reader,image,known_boxes=()):
        windows=rectified_windows(image)
        h,w=image.shape[:2]
        for box in known_boxes:
            x,y,r,b=np.round(box).astype(int)
            x=max(x,0);y=max(y,0);r=min(r,w);b=min(b,h)
            if min(r-x,b-y)<10:continue
            windows.insert(0,(np.array([[x,y],[r,y],[r,b],[x,b]],np.float32),image[y:b,x:r]))
        if not windows:return []
        evidence=[]
        # A rim may touch the bounding glyph. A second view preserves context
        # around the same glass while changing the detector's sampling grid.
        windows=[(q,tile) for q,im in windows for tile in
                 (im,cv2.copyMakeBorder(im,9,9,9,9,cv2.BORDER_REPLICATE))]
        # Batch fixed-size rectified views to amortize detector overhead on cluttered scenes.
        for start in range(0,len(windows),6):
            part=windows[start:start+6]
            predictions=reader.row_model.predict([a for _,a in part],imgsz=480,conf=.24,
                                      agnostic_nms=True,verbose=False)
            for (quad,tile),pred in zip(part,predictions):
                row=dominant_row(pred) or separated_row(pred)
                if not row:continue
                det,cells=row
                if len(cells)<2:continue
                x,y=cells[:,:2].min(0);r,b=cells[:,2:].max(0)
                hh,ww=tile.shape[:2];rh=b-y
                if rh<.21*hh or (r-x)<.18*ww or rh<5:continue
                if np.any(cells[:,0]<1) or np.any(cells[:,2]>ww-1):continue
                crops=[]
                for mx,my in ((.08,.08),(.23,.18),(.36,.30)):
                    a=max(0,round(x-mx*rh));c=min(ww,round(r+mx*rh))
                    u=max(0,round(y-my*rh));v=min(hh,round(b+my*rh))
                    crops.append(prep(tile[u:v,a:c]))
                logits=self.net(torch.from_numpy(np.stack(crops)).to(self.device)[:,None])
                strings=decode(logits);probs,classes=logits.softmax(-1).max(-1)
                conf=[]
                for pr,cl in zip(probs,classes):
                    runs=torch.unique_consecutive(cl,return_counts=True)
                    values=[]
                    for klass,chunk in zip(runs[0],torch.split(pr,runs[1].cpu().tolist())):
                        if klass:values.append(float(chunk.max()))
                    conf.append(min(values,default=0.))
                gaps=decimal_gaps(reader,tile,cells)
                # Separate OCR and symbol detection must describe the same digit cells.
                evidence.append(dict(quad=quad.tolist(),det=det,views=strings,support=conf,gaps=sorted(gaps),
                                     visible_points=sorted(visible_points(tile,cells))))
        return evidence

    def recover(self,reader,image,previous):
        if previous.get('value') is not None or previous.get('channels'):return previous
        h,w=image.shape[:2]
        known=[]
        if previous.get('bbox') and previous.get('displays_found')==1:
            known.append(np.array(previous['bbox'])*[w,h,w,h])
        evidence=self.inspect(reader,image,known)
        answers={}
        for row in evidence:
            for text in set(row['views']):
                if len(text)<2 or text.replace('.','')!=row['det'].replace('.',''):continue
                if text.count('.')>1 or not text.replace('.','',1).isdigit() or text.startswith('.') or text.endswith('.'):continue
                support=sorted([c for t,c in zip(row['views'],row['support']) if t==text],reverse=True)
                consensus=len(support)>=2 and support[1]>=.71
                if '.' in text:
                    pos=text.index('.')
                    dot=row['gaps']==[pos] or row['visible_points']==[pos]
                    glyph_evidence=(row['det']==text or dot) and support[0]>=.91
                    symbol_evidence=row['det']==text and dot and support[0]>=.42
                    if not (symbol_evidence or glyph_evidence or (consensus and row['det']==text)):continue
                    if row['gaps'] and row['gaps']!=[pos]:continue
                elif (row['gaps'] or '.' in row['det'] or len(text)<3 or not (consensus or support[0]>=.96)
                      or any(len(s.replace('.',''))>len(text) for s in row['views'])):continue
                answers.setdefault(text,[]).append(row)
        # A small decimal can disappear at detector resolution while it remains
        # visible to the sequence model. Require both registered views to agree.
        for word in {t for row in evidence for t in row['views'] if t.count('.')==1 and not t.startswith('.') and not t.endswith('.')}:
            if not word.replace('.','').isdigit():continue
            rows=[row for row in evidence if row['det']==word.replace('.','') and not row['gaps'] and
                  sum(t==word and c>.92 for t,c in zip(row['views'],row['support']))>=2]
            if len(rows)>=2:answers.setdefault(word,rows)
        if len(answers)!=1:return previous
        text,rows=next(iter(answers.items()))
        xy=np.array(rows[0]['quad']);bounds=np.r_[xy.min(0),xy.max(0)]/[w,h,w,h]
        result=dict(previous,status='candidate',text=text,value=float(text),digit_string=text.replace('.',''),
                    displays_found=1,bbox=bounds.tolist(),read_path='rectified_lcd',
                    polygon=(xy/[w,h]).tolist(),decimal_method='rectified_row_consensus')
        result.pop('reason',None)
        return result
