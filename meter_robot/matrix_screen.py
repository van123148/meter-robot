"""Read a dominant proportional-font register on a blue graphical instrument screen."""
import re
import cv2
import numpy as np

NUMBER = r'[+\-]?(?:\d+(?:\.\d+)?|\.\d+)'
UNIT = r'(?:[mkµu]?[VA](?:DC|AC)?|[kM]?Ω|[kM]?Hz|°C|dBm)'
PRIMARY = re.compile(r'('+NUMBER+r')('+UNIT+r')?')
MENU = re.compile(r'\b(?:menu|setup|range|trigger|save|display|recording|voltage|resistance)\b',re.I)


def blue_screen(image):
    small=cv2.resize(image,(80,60),interpolation=cv2.INTER_AREA)
    hue,sat,val=cv2.split(cv2.cvtColor(small,cv2.COLOR_BGR2HSV))
    return np.mean((hue>=85)&(hue<=124)&(sat>=43)&(val>=55))>.32


def decode_view(ocr,image,width):
    h,w=image.shape[:2]
    view=cv2.resize(image,(width,max(1,round(h*width/w))),interpolation=cv2.INTER_CUBIC)
    height=view.shape[0]
    tokens=[]
    for poly,word,conf in ocr.readtext(view,detail=1,min_size=7):
        box=np.array(poly)
        x,y=box.min(axis=0)/[width,height]
        r,b=box.max(axis=0)/[width,height]
        tokens.append((word.strip(),conf,x,y,r,b))
    if sum(bool(MENU.search(t[0])) and t[1]>.55 for t in tokens)<2:return None
    primary=[]
    for word,conf,x,y,r,b in tokens:
        m=PRIMARY.fullmatch(word.replace(' ','').replace('−','-'))
        if m and conf>=.68 and .12<b-y<.54 and r-x>.24 and .12<(y+b)/2<.70:
            primary.append((b-y,m[1],m[2],x,y,r,b))
    if not primary:return None
    primary.sort(reverse=True)
    H,text,unit,x,y,r,b=primary[0]
    if len(primary)>1 and primary[1][0]>.70*H:return None
    signs={s for s,c,l,t,rr,bb in tokens if s in ('+','-','−') and c>.78 and
           -.03<x-rr<.10 and abs((bb+t-b-y)/2)<.4*H}
    if signs and text[0] not in '+-':
        if len(signs)!=1:return None
        text=signs.pop().replace('−','-')+text
    units={s for s,c,l,t,rr,bb in tokens if re.fullmatch(UNIT,s) and c>=.82 and
           l>r-.19 and abs(t-b)<.74*H and t>y-.18*H}
    if unit:units.add(unit)
    if len(units)>1:return None
    unit=next(iter(units),None)
    if unit:unit=re.sub(r'(?:AC|DC)$','',unit).replace('u','µ')
    return text,unit,[x,y,r,b]


def read_matrix_screen(image,ocr):
    first=decode_view(ocr,image,640)
    second=decode_view(ocr,image,512)
    views=[view for view in (first,second) if view is not None]
    if len(views)==1:
        third=decode_view(ocr,image,800)
        if third is not None:
            views.append(third)
    if len(views)!=2:
        return None
    first,second=views
    if first[0]!=second[0]:return None
    a,b=np.asarray(first[2]).reshape(2,2),np.asarray(second[2]).reshape(2,2)
    if np.max(abs(a-b))>.10:return None
    text,unit,box=first
    return dict(kind='digital',status='candidate',read_path='matrix_screen_ocr',
                text=text,value=float(text),unit=unit if unit==second[1] else None,
                bbox=list(map(float,box)),experimental=True,confidence=None,
                confidence_calibrated=False,acceptance_passed=False,alarm=None)


def graphic_measurement(image,get_ocr):
    """Verify the graphical register using only the shared OCR and the original pixels."""
    from .tft_register import color_display, light_registers, read_register
    matrix=None
    if blue_screen(image):
        matrix=read_matrix_screen(image,get_ocr())
        if matrix and matrix.get('unit'):
            return matrix
    if color_display(image):
        views=light_registers(image)
        if len(views)>=2:
            physical=read_register(views,get_ocr())
            if physical and (matrix is None or physical['text']==matrix['text']):
                return physical
    return matrix


def graphic_page_state(words,height):
    """Distinguish an open settings or stored-record page from shortcut buttons on live screens."""
    normalized=[(re.sub(r'[^a-z0-9 ]',' ',s.lower()),(b[1]+b[3])/(2*height))
                for s,c,b in words if c>=.43]
    heading=' '.join(s for s,y in normalized if .04<y<.36)
    options=' '.join(s for s,y in normalized if .43<y<.89)
    center=' '.join(s for s,y in normalized if .35<y<.70)
    if re.search(r'\bsetup\b',center) and sum(bool(re.search(p,options)) for p in
            (r'\breset\b',r'\bdisplay\b',r'\bformat\b',r'\bauto\s*off\b',r'\bbacklight\b',
             r'\binstrument\b',r'\berase\b',r'\bcontrast\b'))>=2:
        return 'setup_menu'
    if re.search(r'view\s*mem|view\s*record',heading) and sum(bool(re.search(p,options)) for p in
            (r'start\s*time',r'duration',r'interval',r'events'))>=2:
        return 'stored_record'
    return None


def can_review_graphic_page(result):
    return (result.get('kind')=='digital' and result.get('value') is not None and
            result.get('read_path')=='matrix_screen_ocr' and not result.get('display_state'))


def review_graphic_page(reader,image,result):
    if not can_review_graphic_page(result):
        return result
    from .digital_quantity import box_ocr, state_result
    height,width=image.shape[:2]
    scale=560/max(height,width)
    view=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC if scale>1 else cv2.INTER_AREA)
    state=graphic_page_state(box_ocr(reader.pointer.ocr,view),view.shape[0])
    if state is None:return result
    status=state_result(state)
    status.update({k:result[k] for k in ('classification','instrument_type','requested_quantity','requested_quantities')
                   if k in result})
    return dict(status,quantity=None,measurements=[])


def _blue_register_tokens(ocr, layer):
    """A top-level number and a separately localized engineering symbol."""
    height, width = layer.shape
    words = ocr.readtext(layer,detail=1,paragraph=False,min_size=7,
        allowlist="0123456789+-.AVDCkmµΩ",mag_ratio=1.0)
    number, units, signs = [], [], []
    for quad, word, confidence in words:
        q = np.asarray(quad)/[width,height]
        x,y = q.min(0)
        u,v = q.max(0)
        raw = word.replace(' ','').replace('−','-')
        box = np.array([x,y,u,v])
        if (re.fullmatch(NUMBER,raw) and .115<v-y<.55 and u-x>.25 and
                .10<(v+y)/2<.73 and confidence>.55):
            number.append((raw,float(confidence),box))
        if re.fullmatch(UNIT,raw) and confidence>.30 and v-y>.058:
            units.append((raw,float(confidence),box))
        if raw in ('+','-') and confidence>.35:signs.append(box)
    if len(number)!=1:return
    text,confidence,box=number[0]
    x,y,u,v=box
    if any(-.035<x-s[2]<.13 and y<(s[1]+s[3])/2<v for s in signs):return
    labels=[(s,c,b) for s,c,b in units if -.04<b[0]-u<.19 and
        y-.10<(b[1]+b[3])/2<v+.02 and b[3]-b[1]<1.05*(v-y)]
    if len(labels)!=1:return
    return text,confidence,box,*labels[0]


def pale_register(reader, image, groups):
    """Recover faint mixed-font readings inside a single detected blue LCD.

    Cross-check chromaticity and brightness independently. Neither a number
    alone nor a menu shortcut serves as evidence of an active reading.
    """
    from .measurement_units import inspection_result,UNIT_QUANTITY
    from .digital_quantity import box_ocr
    from .field_review import publish_unit
    if reader._over_budget() or not (reader.root/"models/ocr/english_g2.pth").is_file():return
    options=[]
    for g in groups[:3]:
        if g["panescore"] < .51:continue
        x,y,u,v=np.rint(g["boxes"][0][0]).astype(int)
        tile=image[max(y,0):v,max(x,0):u]
        if min(tile.shape[:2])<63 or not 1.16<tile.shape[1]/tile.shape[0]<3.7:continue
        if blue_screen(tile):
            options.append((tile,g,np.array([max(0,x),max(0,y)])))
    if len(options)!=1:return
    tile,g,offset=options[0]
    ocr=reader.pointer.ocr
    b,green,r=cv2.split(tile.astype('f'))
    chroma=np.uint8(np.clip((b-r-7)*2.2+green*.18,0,255))
    high=255-np.max(tile,axis=2)
    scale=512/tile.shape[1]
    def resize(layer):
        return cv2.resize(layer,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    outputs=[]
    for layer in [chroma,high]:
        if reader._over_budget():return
        probe=_blue_register_tokens(ocr,resize(layer))
        if not probe:return
        outputs.append(probe)
    text,c,box,word,uc,ubox=outputs[0]
    other,c2,box2,unit2,uc2,ubox2=outputs[1]
    unit=re.sub(r'(?:DC|AC)$','',word)
    if (text!=other or word!=unit2 or unit not in UNIT_QUANTITY or max(c,c2)<.88
        or max(uc,uc2)<.82 or np.max(abs(box-box2))>.055 or np.max(abs(ubox-ubox2))>.075
        or reader._over_budget()):return
    full=resize(tile)
    words=box_ocr(ocr,full)
    if graphic_page_state(words,full.shape[0]) or any(
        re.search(r'\b(?:hold|memory|recall|history|setup|stored|paused)\b',s,re.I)
        and conf>.4 and q[1]<full.shape[0]*.72 for s,conf,q in words):return
    def normalized(rect):
        return np.clip((rect*np.tile(tile.shape[1::-1],2)+np.tile(offset,2))
                         /np.tile(image.shape[1::-1],2),0.,1.).tolist()
    bbox=normalized(box)
    result=dict(kind='digital',status='candidate',read_path='matrix_screen_ocr',
        text=text,value=float(text),unit=None,bbox=bbox,primary_row_bbox=bbox,
        screen_bbox=g['rect'],displays_found=1,screen_confidence=float(g['panescore']),
        experimental=True,confidence=None,confidence_calibrated=False,acceptance_passed=False,
        alarm=None,screen_review=dict(contrast_views=2,reading_confidences=[round(c,3),round(c2,3)]))
    return publish_unit(inspection_result(result),unit,'graphical_row_and_symbol',normalized(ubox),
        dict(contrast_views=2,mark=word,scores=[round(uc,3),round(uc2,3)]))
