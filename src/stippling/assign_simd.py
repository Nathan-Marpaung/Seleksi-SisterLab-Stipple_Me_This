"""ctypes wrapper around the AVX2 (and scalar-C++ reference) DLL kernels."""
import ctypes
import numpy as np

from .simd.build import ensure_built

_dll = None


def _lib():
    global _dll
    if _dll is None:
        path = ensure_built()
        _dll = ctypes.CDLL(str(path))
        for name in ("assign_simd", "assign_scalar"):
            fn = getattr(_dll, name)
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
            ]
            fn.restype = None
    return _dll


def _run(fn_name, px: np.ndarray, py: np.ndarray, h: int, w: int) -> np.ndarray:
    lib = _lib()
    px = np.ascontiguousarray(px, dtype=np.float64)
    py = np.ascontiguousarray(py, dtype=np.float64)
    labels = np.empty(h * w, dtype=np.int32)

    fn = getattr(lib, fn_name)
    fn(
        px.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        py.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int32(px.shape[0]),
        ctypes.c_int32(h),
        ctypes.c_int32(w),
        labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return labels.reshape(h, w)


def assign_simd(px: np.ndarray, py: np.ndarray, h: int, w: int) -> np.ndarray:
    return _run("assign_simd", px, py, h, w)


def assign_scalar_cpp(px: np.ndarray, py: np.ndarray, h: int, w: int) -> np.ndarray:
    """Non-SIMD C++ reference: same source file, same compiler and same flags
    (`-O3 -mavx2 -mfma`) as the AVX2 kernel, but written as a plain scalar
    loop instead of using intrinsics.

    Note the flags are deliberately identical, so `-mavx2` is available to
    GCC here too -- meaning this baseline is "whatever the compiler does on
    its own", not "vectorization forcibly disabled". Inspecting the emitted
    assembly confirms GCC does NOT auto-vectorize this loop (it emits only
    scalar `vmulsd`/`vaddsd`-style instructions, no packed `*pd` ones),
    because of the data-dependent argmin branch -- so the SIMD-vs-non-SIMD
    speedup measured against it is genuinely attributable to the hand-written
    intrinsics."""
    return _run("assign_scalar", px, py, h, w)
