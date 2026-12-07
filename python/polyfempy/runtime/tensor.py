import importlib

import numpy as np


def _maybe_import(name: str):
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def detect_backend(x):
    """Identify NumPy, Torch or JAX without importing optional packages."""
    cls = type(x)
    if cls.__module__.startswith("torch") and cls.__name__ == "Tensor":
        return "torch"
    if cls.__module__.startswith("jax"):
        return "jax"
    return "numpy"


def _torch_to_numpy_zero_copy(t):
    """Share storage for contiguous CPU tensors, copying other tensors to that layout."""
    torch = _maybe_import("torch")
    if torch is None:
        raise RuntimeError("Torch tensor detected but 'torch' is not installed.")
    t = t.detach()
    if t.device.type != "cpu":
        t = t.cpu()
    if not t.is_contiguous():
        t = t.contiguous()
    return t.numpy()


def as_numpy(x, dtype=None):
    """Return a C-contiguous CPU array and the name of its original backend."""
    backend = detect_backend(x)
    if backend == "torch":
        arr = _torch_to_numpy_zero_copy(x)
    else:
        arr = np.asarray(x)

    if dtype is not None and arr.dtype != dtype:
        arr = arr.astype(dtype, copy=False)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return arr, backend
