"""One cache for small optical models shared by several independent checks."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import lru_cache
import io
import os

_device = ContextVar("optical_device", default="cpu")


@contextmanager
def inference_device(use_gpu):
    import torch

    device = "cpu"
    if use_gpu and torch.cuda.is_available():
        device = f"cuda:{torch.cuda.current_device()}"
    token = _device.set(device)
    try:
        with torch.inference_mode():
            yield
    finally:
        _device.reset(token)


@lru_cache(maxsize=32)
def _network(path, device):
    import torch

    # BytesIO supports non-ASCII and long paths on older PyTorch builds.
    return torch.jit.load(io.BytesIO(path.read_bytes()), map_location=device).eval()


@lru_cache(maxsize=64)
def _has_rnn(path):
    """Detect TorchScript graphs invoking RNN/GRU/LSTM ops.

    On Windows CUDA, TorchScript-traced cuDNN RNNs with non-contiguous weights
    trigger repeated memory compaction warnings and intermittent illegal
    instruction failures during long sessions. Running them with cuDNN
    disabled keeps inference on CUDA while bypassing that cuDNN RNN kernel.
    """
    net = _network(path, "cpu")
    try:
        graph = str(net.graph).lower()
    except Exception:
        return False
    return any(tok in graph for tok in ("lstm", "gru", "rnn", "cudnn"))


def rnn_cudnn_context(device_name):
    import torch

    if (os.name == "nt" and str(device_name).startswith("cuda")
            and os.environ.get("METER_CUDA_RNN_CUDNN", "0") != "1"):
        return torch.backends.cudnn.flags(enabled=False)
    return nullcontext()


def maybe_release_cuda_cache(threshold_mib=2560):
    """Release fragmented CUDA allocator blocks when reserved VRAM runs high."""
    try:
        import torch
    except ImportError:
        return False
    if not torch.cuda.is_available():
        return False
    try:
        reserved_mib = torch.cuda.memory_reserved() / (1024 * 1024)
        if reserved_mib >= threshold_mib:
            torch.cuda.empty_cache()
            return True
    except Exception:
        return False
    return False


def _to_cpu(value):
    if isinstance(value, tuple):
        return tuple(_to_cpu(v) for v in value)
    if isinstance(value, list):
        return [_to_cpu(v) for v in value]
    return value.cpu()


def load(path):
    """Keep geometry and voting on the host. Only run the small CNNs on CUDA."""
    device = _device.get()
    if device == "cpu":
        return _network(path, device)

    use_nocudnn = (
        os.name == "nt"
        and os.environ.get("METER_CUDA_RNN_CUDNN", "0") != "1"
        and _has_rnn(path)
    )

    def run(batch):
        import torch

        ctx = torch.backends.cudnn.flags(enabled=False) if use_nocudnn else nullcontext()
        try:
            with ctx:
                return _to_cpu(_network(path, device)(batch.to(device)))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
        # The main OCR reader may already own the remaining VRAM.
        return _network(path, "cpu")(batch)

    return run
