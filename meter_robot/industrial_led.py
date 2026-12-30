"""Read a single illuminated LED row or fall back to the existing digital meter readers."""
import re
from functools import cached_property
import cv2
import numpy as np
import torch
from .main_row import MainRowReader
from .display_dot import ROOT
from .row_ctc import RowCTC,prep,decode
from .led_rows import LitRows, check_edge_repeat, check_emission_views, select_reading, single_led_shape
from .lcd_annunciator import verify_annunciator
from .lcd_geometry import read_glass
from .lcd_overrange import resolve_overrange
from .led_panel import PanelTranscriber, aligned_rows, clipped_neighbour, panel_windows
from .lcd_line import verify_display
from .rectified_lcd import RectifiedLCD
from .matrix_screen import graphic_measurement
from .lcd_closeup import recover_closeup

def red_window(im):
    h,w=im.shape[:2]
    scale=min(1.,480/max(h,w))
    a=cv2.resize(im,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    b,g,r=cv2.split(a.astype(np.int16))
    signal=np.minimum(r-g,r-b)
    mask=((signal>max(18,np.percentile(signal,99)*.24))&(r>48)).astype(np.uint8)
    ah,aw=mask.shape
    joined=cv2.dilate(mask,np.ones((3,max(5,round(aw*.055))),np.uint8))
    cs=cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    choices=[]
    for c in cs:
        x,y,bw,bh=cv2.boundingRect(c)
        if not 1.0<bw/bh<11 or bh<6 or bw<14:continue
        yy,xx=np.nonzero(mask[y:y+bh,x:x+bw])
        if len(xx)<.06*bw*bh:continue
        xl,xr=np.percentile(xx,[.5,99.5]);yt,yb=np.percentile(yy,[.5,99.5])
        if xr-xl<10 or yb-yt<5:continue
        choices.append((len(xx),np.array([x+xl,y+yt,x+xr+1,y+yb+1])/scale))
    choices.sort(key=lambda item:-item[0])
    if not choices or (len(choices)>1 and choices[1][0]>.5*choices[0][0]):return None
    return choices[0][1]

def padded(im,box,mx,my):
    h,w=im.shape[:2];pad=(box[2:]-box[:2])*[mx,my]
    l,t=np.maximum(0,np.floor(box[:2]-pad)).astype(int)
    r,b=np.minimum([w,h],np.ceil(box[2:]+pad)).astype(int)
    return im[t:b,l:r]

class LegacyIndustrialReader(MainRowReader):
    def __init__(self,device=None):
        super().__init__(device=device)
        self.led=RowCTC().to(self.device).eval()
        self.led.load_state_dict(torch.load(ROOT/'models/industrial_led_ctc.pt',map_location=self.device,weights_only=True))

    def recover(self,image,result):
        if result.get('text') is not None:return result
        box=red_window(image)
        if box is None:return result
        views=[prep(padded(image,box,x,y)) for x,y in ((.03,.09),(.09,.22),(.14,.28))]
        with torch.inference_mode():
            logits=self.led(torch.from_numpy(np.stack(views))[:,None].to(self.device))
            prob,chars=logits.softmax(-1).max(-1)
            texts=decode(logits)
        if len(set(texts))!=1 or not re.fullmatch(r'\d+(?:\.\d+)?',texts[0]):return result
        # Ignore blank CTC timesteps; require support for the weakest decoded glyph.
        for p,c in zip(prob,chars):
            mask=(c!=0)&(c!=torch.roll(c,1));mask[0]=c[0]!=0
            if not mask.any() or p[mask].min().item()<.82:return result
        h,w=image.shape[:2];text=texts[0]
        out=dict(result,status='candidate',value=float(text),text=text,read_path='industrial_led',
                 bbox=(box/[w,h,w,h]).tolist(),digit_string=text.replace('.',''),displays_found=1,
                 decimal_method='led_ctc')
        out.pop('reason',None)
        return out

    def read_frame(self,image):
        return self.recover(image,super().read_frame(image))


class SingleRowIndustrialReader(LegacyIndustrialReader):
    def __init__(self,device=None):
        super().__init__(device=device)
        self.lit_rows = LitRows(self.device)

    def illuminated_reading(self, image):
        views = self.lit_rows.evidence(image, self.led, red_window(image))
        chosen = select_reading(views)
        reviewed = check_edge_repeat(image, views, chosen[0] if chosen else None, (self.lit_rows, self.led))
        matched = reviewed or chosen
        evidence = 'aligned_emitting_slots' if reviewed else None
        if matched is None:
            recovery = check_emission_views(image, views, self.lit_rows, self.led)
            if recovery is None:
                return None
            text, support, evidence = recovery
        else:
            text, support = matched
        box = views[0]['bbox']
        if reviewed is not None:
            box = views[1]['bbox']
        return dict(kind='digital', status='candidate', text=text, value=float(text),
                    digit_string=text.replace('.', '').lstrip('-'), unit=None, alarm=None,
                    acceptance_passed=False, displays_found=1, bbox=box,
                    read_path='led_row_color_ctc', decimal_method='color_ctc_consensus',
                    weakest_glyph_support=support, **({'digit_evidence':evidence} if evidence else {}))

    def recover(self, image, result):
        return self.illuminated_reading(image) or super().recover(image, result)

    def read_frame(self, image):
        reading = self.illuminated_reading(image)
        if reading is not None:
            return reading
        return super().recover(image, MainRowReader.read_frame(self, image))


class IndustrialReader(SingleRowIndustrialReader):
    @cached_property
    def matrix_ocr(self):
        if self.ocr_provider is not None:return self.ocr_provider()
        from .offline import OfflineReader
        return OfflineReader(root=ROOT,gpu=self.device=='cuda').ocr

    def __init__(self,device=None,ocr_provider=None,target_quantity=None,use_screen_layout=True):
        from .measurement_units import normalize_target
        super().__init__(device=device)
        self.ocr_provider=ocr_provider
        self.use_screen_layout=use_screen_layout
        self.target_quantity=normalize_target(target_quantity)
        self.panel_ocr = PanelTranscriber(ROOT/'models/panel_row_ctc.pt',self.device)
        self.rectified = RectifiedLCD(ROOT/'models/rectified_lcd_ctc.pt',self.device)

    @cached_property
    def lcd_screen(self):
        from .lcd_screen_locator import ScreenLocator
        path=ROOT/'models/lcd_glass_primary.pt'
        return ScreenLocator(path,self.device) if path.is_file() else None

    @cached_property
    def display_ink(self):
        from .display_ink import InkRecognizer
        path=ROOT/'models/lcd_display_ink.torchscript'
        return InkRecognizer(path,self.device) if path.is_file() else None

    @cached_property
    def voltage_legend(self):
        from .voltage_legend import VoltageLegend
        return VoltageLegend(ROOT/'models/lcd_voltage_legend.pt',self.device)

    def read_aligned_panel(self, image, windows):
        if windows:
            channels = self.panel_ocr.read(image,windows)
            if sum(ch['text'] is not None for ch in channels)>=2:
                return dict(kind='digital',status='multi_display',value=None,text=None,unit=None,
                            channels=channels,displays_found=len(channels),read_path='led_panel',
                            alarm=None,acceptance_passed=False)
        return None

    def read_scene(self, image):
        detected = panel_windows(image)
        panel = self.read_aligned_panel(image, aligned_rows(detected))
        if panel is not None:
            return panel
        if len(detected)==1 and clipped_neighbour(image,detected[0][0]):
            channel=self.panel_ocr.read(image,detected)[0]
            if channel['text'] is not None:
                return dict(channel,kind='digital',displays_found=1,read_path='led_panel_visible_window',
                            adjacent_display_clipped=True,alarm=None,acceptance_passed=False)
        result=super().read_frame(image)
        if result.get('read_path') in ('led_row_color_ctc','main_row'):
            return result
        return self.rectified.recover(self,image,verify_display(self,image,result))

    def read_display(self, image):
        graphic=graphic_measurement(image,lambda:self.matrix_ocr)
        if graphic is not None:
            return graphic
        result = self.read_scene(image)
        text = result.get('text')
        if result.get('read_path') in ('industrial_led','led_panel_visible_window','led_row_color_ctc'):
            if text and len(text)==1 and text.isdecimal() and not single_led_shape(image,result['bbox'],text):
                # A red cable or plastic case can be transcribed as a digit.
                # Search the glass for a real LCD register before abstaining.
                retry = MainRowReader.read_frame(self, image)
                result = self.rectified.recover(self,image,verify_display(self,image,retry))
            else:
                return result
        reading = read_glass(self, image, verify_annunciator(self, image, result))
        return recover_closeup(image, resolve_overrange(image, reading))

    def read_measurement(self,image):
        from .digital_quantity import select_measurement
        from .measurement_units import inspection_result
        prior=self.read_display(image)
        result=select_measurement(self,image,prior,self.target_quantity)
        text=result.get('text') or ''
        if (self.target_quantity is None and prior.get('value') is None and result.get('read_path')=='measurement_row'
                and text.lstrip('+-').isdigit() and not result.get('unit') and not result.get('channels')):
            lit_box=red_window(image)
            if lit_box is not None:
                h,w=image.shape[:2]
                bounds=np.asarray(result['bbox'])*[w,h,w,h]
                overlap=np.maximum(0,np.minimum(bounds[2:],lit_box[2:])-np.maximum(bounds[:2],lit_box[:2]))
                if overlap.prod() > .60*np.prod(bounds[2:]-bounds[:2]):
                    word=self.lit_rows.verify_integer(image,self.led,lit_box,text)
                    if word is None:
                        return inspection_result(prior,self.target_quantity)
                    result=dict(result,text=word,value=float(word),bbox=(lit_box/[w,h,w,h]).tolist(),
                                read_path='verified_emitting_register',decimal_method='color_and_gray_ctc')
        from .passive_glass import review
        result=review(self,image,result)
        return inspection_result(result,self.target_quantity)

    def read_frame(self,image):
        from .lcd_screen_locator import revise
        screen=None
        if getattr(self,'use_screen_layout',False) and self.lcd_screen is not None:
            screen=self.lcd_screen.locate(image)
        prior=self.read_existing(image)
        if screen is not None:prior=revise(self,image,screen,prior,self.target_quantity)
        if getattr(self,'use_screen_layout',False):
            from .lcd_register_evidence import review
            from . import unread_display
            prior=review(self,image,screen,prior,self.target_quantity)
            return unread_display.review(self,image,screen,prior,self.target_quantity)
        return prior

    def read_existing(self,image):
        from .lcd_illumination import exposure_view
        prior=self.read_measurement(image)
        if (prior.get('unit') or prior.get('display_state') or prior.get('status')=='multi_display'
                or prior.get('channels') or prior.get('reason') in ('displayed_setting_or_stored_value','no_live_measurement_row')):
            return prior
        brighter=exposure_view(image)
        if brighter is None:
            return prior
        lifted=self.read_measurement(brighter)
        if lifted.get('status')!='candidate' or lifted.get('value') is None or lifted.get('display_state'):
            return prior
        # Exposure recovery models dark ink on a reflective backing. Keep the
        # original color/segment decision for a self-emitting display.
        if lifted.get('read_path') in ('industrial_led','led_row_color_ctc','led_panel',
                                      'led_panel_visible_window','verified_emitting_register'):
            return prior
        old=prior.get('text') or ''
        new=lifted.get('text') or ''
        if not new or (old.startswith('-') and not new.startswith('-')):
            return prior
        if old and old!=new:
            if (len(new.strip('+-').replace('.',''))<len(old.strip('+-').replace('.',''))
                    or ('.' in old and '.' not in new)):
                return prior
            if prior.get('digit_evidence') and not lifted.get('digit_evidence') and not lifted.get('unit'):
                return prior
            if prior.get('bbox') is not None and lifted.get('bbox') is not None:
                a,b=np.array(prior['bbox']),np.array(lifted['bbox'])
                if np.any(np.minimum(a[2:],b[2:])<=np.maximum(a[:2],b[:2])):
                    return prior
        return dict(lifted,exposure_correction='bounded_luminance_lut')
