"""GPU assignment + reduction via hand-written CUDA kernels (CuPy RawKernel).

Two kernels, both written from scratch in CUDA C:

  assign_kernel  one thread per pixel, finds that pixel's nearest point.
  reduce_kernel  one thread per pixel, atomically accumulates the pixel into
                 its cell's running sums.

Keeping the reduction on the device matters for more than tidiness: the label
array is the single biggest thing in the loop (a 400x400 image is 640 KB of
int32), and reducing on the GPU means it never crosses the PCIe bus at all.
Only the seven per-cell arrays come back, which are sized by point count, not
by pixel count.

Note: no system-wide CUDA Toolkit is required. CuPy's prebuilt cupy-cuda12x
wheel bundles the NVRTC compiler that JITs these kernels, so only the NVIDIA
driver has to be present.
"""
import numpy as np
import cupy as cp

_KERNEL_SRC = r"""
extern "C" __global__
void assign_kernel(const double* px, const double* py, int n, int h, int w, int* labels) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int total = h * w;
    if (idx >= total) return;
    int y = idx / w;
    int x = idx - y * w;

    double bx = px[0] - x;
    double by = py[0] - y;
    double best_d = bx * bx + by * by;
    int best_i = 0;

    for (int i = 1; i < n; i++) {
        double dx = px[i] - x;
        double dy = py[i] - y;
        double d = dx * dx + dy * dy;
        if (d < best_d) {
            best_d = d;
            best_i = i;
        }
    }
    labels[idx] = best_i;
}

extern "C" __global__
void reduce_kernel(const int* labels, const double* density, int h, int w,
                   double* area, double* mass, double* sx, double* sy,
                   double* sxx, double* syy, double* sxy) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int total = h * w;
    if (idx >= total) return;

    int y = idx / w;
    int x = idx - y * w;
    int i = labels[idx];
    double d = density[idx];
    double dx = d * (double)x;
    double dy = d * (double)y;

    atomicAdd(&area[i], 1.0);
    atomicAdd(&mass[i], d);
    atomicAdd(&sx[i], dx);
    atomicAdd(&sy[i], dy);
    atomicAdd(&sxx[i], dx * (double)x);
    atomicAdd(&syy[i], dy * (double)y);
    atomicAdd(&sxy[i], dx * (double)y);
}
"""

_module = cp.RawModule(code=_KERNEL_SRC)
_assign_kernel = _module.get_function("assign_kernel")
_reduce_kernel = _module.get_function("reduce_kernel")

_THREADS = 256

# One cached device copy of the density map. The host array is held alongside
# it so an identity check stays valid (and so the id() can't be recycled).
_density_cache: dict = {}


def _device_density(density: np.ndarray):
    key = id(density)
    entry = _density_cache.get(key)
    if entry is not None and entry[0] is density:
        return entry[1]
    dev = cp.asarray(np.ascontiguousarray(density.ravel(), dtype=np.float64))
    _density_cache.clear()
    _density_cache[key] = (density, dev)
    return dev


def _launch_assign(px_d, py_d, n: int, h: int, w: int):
    labels_d = cp.empty(h * w, dtype=cp.int32)
    blocks = (h * w + _THREADS - 1) // _THREADS
    _assign_kernel((blocks,), (_THREADS,),
                   (px_d, py_d, np.int32(n), np.int32(h), np.int32(w), labels_d))
    return labels_d


def assign_gpu(px: np.ndarray, py: np.ndarray, h: int, w: int) -> np.ndarray:
    """Nearest-point labels as an (h, w) int32 numpy array."""
    px_d = cp.asarray(px, dtype=cp.float64)
    py_d = cp.asarray(py, dtype=cp.float64)
    labels_d = _launch_assign(px_d, py_d, px.shape[0], h, w)
    return cp.asnumpy(labels_d).reshape(h, w)


def assign_and_reduce_gpu(px: np.ndarray, py: np.ndarray, density: np.ndarray,
                           h: int, w: int):
    """Assign every pixel and accumulate per-cell statistics without ever
    bringing the label array back to the host."""
    n = px.shape[0]
    px_d = cp.asarray(px, dtype=cp.float64)
    py_d = cp.asarray(py, dtype=cp.float64)
    density_d = _device_density(density)

    labels_d = _launch_assign(px_d, py_d, n, h, w)

    acc = [cp.zeros(n, dtype=cp.float64) for _ in range(7)]
    blocks = (h * w + _THREADS - 1) // _THREADS
    _reduce_kernel((blocks,), (_THREADS,),
                   (labels_d, density_d, np.int32(h), np.int32(w), *acc))

    return tuple(cp.asnumpy(a) for a in acc)
