"""Verify a run of minor strokes adjoining two separately counted labelled intervals."""
from itertools import combinations

import cv2
import numpy as np
from scipy.signal import find_peaks


def polar(photo,base,tip):
    theta=np.linspace(-1.70,1.70,1280)
    radii=np.linspace(1.60,.65,285)
    direction=np.column_stack((np.sin(theta),-np.cos(theta)))
    xy=(base+np.linalg.norm(tip-base)*radii[:,None,None]*direction[None]).astype('f')
    strip=cv2.remap(photo,xy[:,:,0],xy[:,:,1],cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=235)
    return strip,theta,radii


def verified_count(strip,theta_grid,rad_grid,triple,shaft_angle):
    levels=np.asarray([m[0] for m in triple]);pitch=levels[1]-levels[0]
    if pitch<=0 or not np.isclose(levels[2]-levels[1],pitch):return None
    px=np.arange(len(theta_grid))
    centers=np.array([[np.interp(m[1],theta_grid,px),np.interp(m[2],rad_grid[::-1],np.arange(len(rad_grid))[::-1])] for m in triple])
    xc=centers[:,0];yc=centers[:,1];gaps=np.diff(xc)
    cross=np.interp(shaft_angle,theta_grid,px)
    if not .65<gaps[1]/gaps[0]<1.45 or min(gaps)<58 or max(gaps)>190:return None
    if not xc[0]-.95*gaps[0]<cross<xc[0]-7:return None
    y=np.polyval(np.polyfit(xc,yc,2),px)
    start=max(0,int(cross)-32);end=min(strip.shape[1],int(xc[-1])+18);x=px[start:end];y=y[start:end]
    xrows=np.tile(x,(5,1)).astype('f'); tracks=[]
    for skew in (-.12,-.08,-.04,0,.04,.08,.12):
      for dy in range(12,60,3):
        height=y+dy+skew*(x-xc[0])
        ys=(height+np.arange(-2,3)[:,None]).astype('f')
        scan=cv2.remap(strip,xrows,ys,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=235).astype('f').mean(0)
        local_bg=cv2.GaussianBlur(scan[None],(0,0),4)[0]
        signal=local_bg-scan
        peaks,stats=find_peaks(signal,distance=4,prominence=5,height=3.4)
        peaks=peaks+start
        if len(peaks)<11:continue
        ids=np.argmin(abs(peaks[:,None]-xc[None,:]),axis=0)
        n1,n2=np.diff(ids)
        if n1!=n2 or not 4<=n1<=12:continue
        vstep=pitch/n1
        scale=vstep/10**np.floor(np.log10(vstep))
        if min(abs(scale-v) for v in (1,2,2.5,4,5,10))>.02:continue
        if np.max(abs(peaks[ids]-xc)/np.r_[gaps[0],gaps]/(1/n1))>.55:continue
        k=np.searchsorted(peaks,cross)-1
        if not 0<=k<ids[0] or ids[0]-k>n1:continue
        path=peaks[k:ids[-1]+1]
        delta=np.diff(path)
        if min(delta)<.61*np.median(delta) or max(delta)>1.55*np.median(delta):continue
        if max(np.abs(np.diff(delta)))>.55*np.median(delta):continue
        ii=np.flatnonzero((peaks>=path[0])&(peaks<=path[-1]))
        if min(stats['prominences'][ii])<.13*np.median(stats['prominences'][ii]):continue
        f=(cross-path[0])/delta[0]
        low=levels[0]+(k-ids[0])*vstep
        if low<0:continue
        tracks.append(dict(value=float(low+vstep*f),bounds=[float(low),float(low+vstep)],xs=path.tolist(),ys=np.interp(path,x,height).tolist(),
                           divisions=int(n1),step=float(vstep),cross=float(cross),votes=levels.tolist(),marks=peaks[ids].tolist(),before=int(ids[0]-k),
                           level=dy,skew=skew,quality=float(np.median(stats['prominences'][ii]))))
    if not tracks:return None
    results=[]
    for n in {t['divisions'] for t in tracks}:
        part=[t for t in tracks if t['divisions']==n]
        if len({t['level'] for t in part})<3:continue
        vals=[t['value'] for t in part]
        if np.ptp(vals)>.4*part[0]['step']:continue
        best=max(part,key=lambda t:t['quality']).copy();best['support']=len(part);results.append(best)
    return results[0] if len(results)==1 else None


def extended_reading(im,p,marks):
    sz=np.array(im.shape[1::-1])
    base=np.array(p['pivot_xy_normalized'])*sz;tip=np.array(p['tip_xy_normalized'])*sz
    strip,theta,rad=polar(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),base,tip)
    known={m[0] for m in p['printed_matches'] if m[2] and m[3]==m[0]}
    ordered=sorted([m for m in marks if m[0] in known and m[-1]>=2 and 1.05<m[2]<1.53],key=lambda x:x[0])
    estimates=[]
    for triple in combinations(ordered,3):
        a,b,c=triple
        if not(a[0]<b[0]<c[0] and a[1]<b[1]<c[1] and np.isclose(c[0]-b[0],b[0]-a[0])):continue
        if max(abs(a[2]-b[2]),abs(b[2]-c[2]))>.21:continue
        estimate=verified_count(strip,theta,rad,triple,np.arctan2((tip-base)[0],-(tip-base)[1]))
        if estimate:estimates.append(estimate)
    if not estimates or np.ptp([e['value'] for e in estimates])>.25*min(e['step'] for e in estimates):return None
    result=max(estimates,key=lambda e:e['support'])
    angles=theta[result.pop('xs')]
    depths=np.interp(result.pop('ys'),np.arange(len(rad)),rad)
    coords=(base+np.linalg.norm(tip-base)*depths[:,None]*np.column_stack((np.sin(angles),-np.cos(angles))))/sz
    result['tick_xy_normalized']=coords.tolist()
    result['angles']=angles[:2].tolist()
    result['major_angles']=theta[result.pop('marks')].tolist()
    result['labels']=result.pop('votes')
    result['supporting_ribbons']=result.pop('support')
    result['method']='continuous_strokes_to_two_numbered_intervals'
    result['coordinate_system']='radians_clockwise_from_up_about_shaft_base_in_full_image'
    return result
