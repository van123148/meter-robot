"""Recover an underexposed dial using the available tonal range in the camera frame."""
import cv2
import numpy as np
from .offline import pointer_candidate


def recover(image, prior, pointer_reader):
    if prior.get('kind')!='pointer' or prior.get('value') is not None or prior.get('scale_selection_uncertain'):
        return prior
    luminance=cv2.cvtColor(image[::4,::4],cv2.COLOR_BGR2GRAY)
    low,high=np.percentile(luminance,[2,98])
    if high-low<13 or (high>106 and (high-low>78 or low<48)):
        return prior
    lut=np.uint8(np.clip((np.arange(256)-low)*225/(high-low)+12,0,255))
    result=pointer_candidate(pointer_reader,cv2.LUT(image,lut))
    limits=result.get('observed_scale_interval') or result.get('anchor_values') or []
    if (result.get('unit') not in ('V','kV','mV','A','mA','µA') or result.get('value') is None or
        len(set(limits))<2 or result.get('tip_xy_normalized') is None or result.get('scale_selection_uncertain')):
        return prior
    return dict(result,classification=prior.get('classification'),intensity_percentiles=[float(low),float(high)],
                source_read_path=result.get('read_path'),read_path='exposure_recovered_dial')
