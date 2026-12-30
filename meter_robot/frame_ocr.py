"""Reuse identical OCR passes within a camera frame without retaining the frame."""
from contextlib import nullcontext
from contextvars import ContextVar
import hashlib
import os
import numpy as np


def _cast_float(obj):
    import torch
    if isinstance(obj, torch.Tensor):
        return obj.float() if obj.is_floating_point() else obj
    if isinstance(obj, tuple):
        return tuple(_cast_float(x) for x in obj)
    if isinstance(obj, list):
        return [_cast_float(x) for x in obj]
    return obj


def _host_sequence(layer):
    """Keep a small recurrent recognizer on CPU and put its features back on the input device.

    EasyOCR feeds dynamically sized strips into its LSTMs. Windows CUDA runs
    have failed in that path on long sessions. Keep the large convolutions
    on GPU. No retry on a poisoned CUDA context.
    """
    if getattr(layer, "_meter_host_sequence", False):
        return
    import torch
    layer.cpu().float().eval()
    original = layer.forward

    def run(features):
        with torch.no_grad():
            decoded = original(features.to(device="cpu", dtype=torch.float32))
        return decoded.to(device=features.device, dtype=features.dtype)

    layer.forward = run
    layer._meter_host_sequence = True


def _optimize_easyocr(base):
    """Unwrap single-GPU DataParallel, flatten RNN weights, and enable safe CUDA acceleration."""
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        return False
    is_easyocr = hasattr(base, "detector") and hasattr(base, "recognizer")
    for attr in ("detector", "recognizer"):
        model = getattr(base, attr, None)
        if model is None:
            continue
        if isinstance(model, nn.DataParallel) and len(getattr(model, "device_ids", ())) <= 1:
            model = model.module
            setattr(base, attr, model)
        if isinstance(model, nn.Module):
            model.eval()
            for sub in model.modules():
                if isinstance(sub, nn.RNNBase):
                    try:
                        sub.flatten_parameters()
                    except Exception:
                        pass
            try:
                p = next(model.parameters(), None)
                on_cuda = p is not None and p.is_cuda
            except Exception:
                on_cuda = False
            seq = getattr(model, "SequenceModeling", None)
            if (on_cuda and attr == "recognizer" and isinstance(seq, nn.Sequential)
                    and any(isinstance(m, nn.LSTM) for m in seq.modules())
                    and os.environ.get("METER_OCR_SEQUENCE", "cpu" if os.name == "nt" else "cuda").lower() == "cpu"):
                _host_sequence(seq)
            if on_cuda and not getattr(model, "_meter_amp_wrapped", False):
                orig_forward = model.forward

                def _infer_forward(*args, _orig=orig_forward, **kwargs):
                    with torch.no_grad():
                        return _orig(*args, **kwargs)

                model.forward = _infer_forward
                model._meter_amp_wrapped = True
    return is_easyocr


_OCR_CACHE = ContextVar("meter_frame_ocr", default=None)


def enter_ocr_cache():
    if _OCR_CACHE.get() is not None:
        return None
    return _OCR_CACHE.set({})


def exit_ocr_cache(token):
    if token is not None:
        _OCR_CACHE.reset(token)


class FrameOCR:
    def __init__(self,base):
        self.base=base
        self.cache=_OCR_CACHE
        self._is_easyocr=_optimize_easyocr(base)

    def __getattr__(self,name):
        return getattr(self.base,name)

    def _run(self,method,*args,**kwargs):
        try:
            return method(*args,**kwargs)
        except RuntimeError as exc:
            message=str(exc).upper()
            if not any(code in message for code in ('CUDNN_STATUS_EXECUTION_FAILED',
                       'CUBLAS_STATUS_ALLOC_FAILED','CUDNN_STATUS_ALLOC_FAILED','CUDA OUT OF MEMORY')):
                raise
        # Native convolution can allocate a much larger im2col buffer than
        # cuDNN. Reduce the detection canvas on memory pressure, retaining OCR
        # coordinates in the original input space (EasyOCR rescales internally).
        import torch
        torch.cuda.empty_cache()
        if self._is_easyocr and getattr(method, "__name__", None) == "readtext" and len(args)==1:
            retry = dict(kwargs)
            retry["canvas_size"] = min(int(retry.get("canvas_size", 2560)), 736)
            return method(*args, **retry)
        with torch.backends.cudnn.flags(enabled=False):
            return method(*args,**kwargs)

    def _cached(self,tag,method,image,*args,**kwargs):
        cache=self.cache.get()
        if cache is None or not isinstance(image,np.ndarray):
            return self._run(method,image,*args,**kwargs)
        digest=hashlib.blake2b(np.ascontiguousarray(image),digest_size=16).digest()
        key=(tag,digest,image.shape,image.dtype.str,repr(args),repr(sorted(kwargs.items())))
        if key not in cache:cache[key]=self._run(method,image,*args,**kwargs)
        return cache[key]

    def recognize(self,image,*args,**kwargs):
        return self._cached("recognize",self.base.recognize,image,*args,**kwargs)

    def readtext(self,image,*args,**kwargs):
        return self._cached("readtext",self.base.readtext,image,*args,**kwargs)
