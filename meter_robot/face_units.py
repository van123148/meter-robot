"""Read face unit words independently from the dial's geometry model."""
from pathlib import Path
import numpy as np

from . import dial_landmarks as dl, panel_lettering as pl
from .measurement_units import UNIT_QUANTITY

WORDS = ("? # bar mbar Pa kPa hPa MPa psi inHg mmHg inH2O mmH2O atm kg/cm² kgf/cm² "
    "V A mA mV kV kA µA µV VOLT AMP AMMETER VOLTMETER MILLIAMPERES MILLIVOLTS MICROAMPERES "
    "Hz W kW VACUUM PRESSURE GAUGE VAC VDC AAC ADC °C °F RPM").split()
UNITS = {k:k for k in WORDS if k in UNIT_QUANTITY}
UNITS.update(VOLT="V",AMP="A",AMMETER="A",VOLTMETER="V",MILLIAMPERES="mA",MILLIVOLTS="mV",
             MICROAMPERES="µA",VAC="V",VDC="V",AAC="A",ADC="A")


def words(image,tags,folder,expired,tokens=WORDS,weight='face_word.torchscript',mapping=UNITS):
    path=Path(folder)/weight
    if not path.is_file() or expired():return []
    import torch
    data=[];indices=[0]
    for tag in tags:
        data.extend(pl.crops(image,tag))
        indices.append(len(data))
    if not data:return [None]*len(tags)
    net=dl.load(path,"cpu")
    scores=[]
    with torch.inference_mode():
        for i in range(0,len(data),64):
            if expired():return []
            a=torch.from_numpy(np.array(data[i:i+64])).unsqueeze(1).float()/255.
            raw,_=net(a)
            scores.append(raw.softmax(1).cpu().numpy())
    s=np.concatenate(scores)
    out=[]
    for i,j in zip(indices,indices[1:]):
        if i==j:
            out.append(None)
            continue
        means=s[i:j].mean(0)
        previous,k=np.argsort(means)[-2:]
        text=tokens[k]
        out.append(dict(word=text,unit=mapping.get(text),hits=int(np.count_nonzero(s[i:j].argmax(1)==k)),views=j-i,
           score=round(float(means[k]),4),runner=round(float(means[previous]),4)))
    return out

def proposals(views):
    for g in dl.group(views,"unit",.045,.15)[:5]:
        if len(g)<2:continue
        weight=float(sum(x['heat']for x in g))
        tag=dict(xy=dl.blend(g,"xy"),axes=dl.blend(g,"axes"),support=len(g),heat=weight/len(g))
        yield tag

def bbox(wh,tag):
    delta=.5*np.abs(tag['axes']).sum(0)
    return np.clip(np.r_[tag['xy']-delta,tag['xy']+delta]/np.tile(wh,2),0.,1.).tolist()
