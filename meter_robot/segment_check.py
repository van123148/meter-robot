"""Verify a disputed LCD character from its physical seven-segment pattern."""
import cv2
import numpy as np

SEGMENTS = ("abcdef","bc","abdeg","abcdg","bcfg","acdfg","acdefg","abc","abcdefg","abcdfg")
def observe(tile,geom,height,index=-1):
    pts,f,n,pitch,_=geom
    if not .42<pitch/height<.94 or height<26:return
    p=pts[index]
    u=np.arange(-.43,.435,.01,dtype='f')
    v=np.arange(-.62,.626,.01,dtype='f')
    xy=np.float32(p+height*(f*u[None,:,None]+n*v[:,None,None]))
    if (xy<0).any() or (xy[:,:,0]>=tile.shape[1]-1).any() or (xy[:,:,1]>=tile.shape[0]-1).any():return
    a=cv2.remap(cv2.cvtColor(tile,cv2.COLOR_BGR2GRAY),xy,None,cv2.INTER_CUBIC)
    center=np.abs(u)<.072
    lo,mid,hi=np.percentile(a[np.abs(v)<.46,:][:,abs(u)<.26],[6,61,86])
    if mid-lo<24 or hi-mid>.75*(mid-lo):return
    scores=[]
    for j in range(7):
        if j in (0,3,6):
            # Horizontal strokes must extend across the middle of the character.
            zone=a[np.abs(v-({0:-.443,3:.443,6:0}[j]))<.088,:][:,center]
            ink=np.percentile(zone,15,axis=0)
        else:
            offset=(-.242 if j in (1,5) else .242)
            direction=(1 if j in (1,2) else -1)
            zone=a[abs(v-offset)<.108,:][:,(u*direction>.092)&(u*direction<.31)]
            ink=np.percentile(zone,12,axis=1)
        scores.append(float(np.clip((mid-np.percentile(ink,64))/(mid-lo),0.,1.)))
    return np.array(scores)

def choose(strength):
    """Require all seven on/off states; no guess from character frequencies."""
    if strength is None or np.shape(strength)!=(7,)or not np.isfinite(strength).all():return
    # A serif 7 can also light the upper left stroke. Both forms require
    # an open bottom, lower left and middle; neither resembles a closed 0.
    patterns=(*SEGMENTS,"abcf")
    code=np.array([[j in sym for j in 'abcdefg']for sym in patterns])
    agreement=np.where(code,strength,1.-strength)
    scores=np.mean(agreement,axis=1)
    first,second=np.argsort(-scores)[:2]
    if scores[first]<.805 or np.min(agreement[first])<.57 or scores[first]-scores[second]<.058:return
    return '7' if first==10 else str(first)
