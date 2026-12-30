"""Read a needle between numbered marks by counting visible minor graduations."""
import cv2
import numpy as np
from scipy.signal import find_peaks


def count_graduations(gray,center,radius,needle_angle,angles,numbers):
    if np.min(np.diff(angles))<.15:return None
    phi=np.arange(angles[0]-.12,angles[-1]+.12,.0025)
    ray=np.column_stack((np.cos(phi+needle_angle),np.sin(phi+needle_angle)))
    estimates=[]
    for fraction in (.97,1.,1.035):
        r=radius*(fraction+np.linspace(-.022,.022,9))
        xy=(center+ray[:,None]*r[None,:,None]).astype('f')
        profile=-cv2.remap(gray,xy[:,:,0],xy[:,:,1],cv2.INTER_LINEAR).mean(1)
        peaks,_=find_peaks(profile,distance=6,prominence=max(4.,np.ptp(profile)*.06))
        loc=phi[peaks]
        if len(loc)<7:continue
        # Printed numbers can sit to the left/right of the longer mark. Give
        # preference to marks that continue well inside or outside the fine ring.
        depth=radius*np.linspace(.82,1.18,35)
        xy=(center+ray[peaks,None]*depth[None,:,None]).astype('f')
        side=np.column_stack((-ray[peaks,1],ray[peaks,0]))[:,None].astype('f')*max(2.,radius*.015)
        def sample(points):
            return cv2.remap(gray,points[:,:,0],points[:,:,1],cv2.INTER_LINEAR).astype('f')
        strength=(np.minimum(sample(xy+side),sample(xy-side))-sample(xy))>7
        lengths=strength.sum(1)
        if not len(lengths):continue
        idx=[]
        for angle in angles:
            near=np.where(abs(loc-angle)<.082)[0]
            if not len(near):break
            chosen=max(near,key=lambda k:lengths[k]-.85*abs(loc[k]-angle)/.011)
            idx.append(chosen)
        if len(idx)!=len(angles) or min(np.diff(idx))<2:continue
        for left,right in zip(range(len(idx)-1),range(1,len(idx))):
            if loc[idx[left]]>.01 or loc[idx[right]]<-.01:continue
            start,stop=idx[left],idx[right]
            section=loc[start:stop+1]
            gaps=np.diff(section);pitch=np.median(gaps)
            multiples=np.maximum(1,np.rint(gaps/pitch).astype(int))
            if min(gaps)<.55*pitch or max(multiples)>2 or (multiples>1).sum()>1:continue
            if max(np.abs(gaps/pitch-multiples))>.28:continue
            j=np.r_[0,np.cumsum(multiples)]
            increment=(numbers[right]-numbers[left])/j[-1]
            value=abs(increment)/10**np.floor(np.log10(abs(increment)))
            if min(abs(value-v) for v in (1.,2.,2.5,5.,10.))>.045:continue
            next_to_needle=np.interp(0.,section,j)
            estimates.append((numbers[left]+increment*next_to_needle,abs(increment)))
    if len(estimates)<2:return None
    vals,steps=np.asarray(estimates).T
    if np.ptp(vals)>.28*np.min(steps) or np.ptp(steps)>.01*np.min(steps):return None
    return float(np.median(vals))
