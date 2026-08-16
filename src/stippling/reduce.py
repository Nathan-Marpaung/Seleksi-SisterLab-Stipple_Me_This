"""From-scratch per-cell reduction: the accumulation half of Lloyd / WLBG.

This replaces what used to be seven separate np.bincount calls. Two reasons:

1. The task allows third-party libraries for image I/O only, and a
   reduce-by-key is a real algorithm, not array plumbing.
2. bincount forced seven separate passes over the whole image, one per
   accumulator. Fusing them into a single pass reads each pixel's label and
   density exactly once and updates all seven running sums while they are
   still in registers.

Per cell we accumulate:
    area  = pixel count                    (used for adaptive dot size / split offset)
    mass  = sum of density                 (the split/merge test in WLBG)
    sx sy = density-weighted position sums (centroid, i.e. the Lloyd step)
    sxx syy sxy = second moments           (principal axis for the split direction)

Determinism note: both the serial and the parallel version split the image
into the SAME fixed number of row chunks and merge those chunk partials in the
SAME order. Floating-point addition is not associative, so this matters: it is
what makes the multi-core result bit-identical to the single-core one instead
of merely close, no matter how many threads the machine happens to have.
"""
import numpy as np
from numba import njit, prange

# Fixed regardless of core count, so results never depend on the thread pool.
N_CHUNKS = 16


@njit(inline="always")
def _accumulate_chunk(labels, density, c, n_chunks, h, w,
                       area, mass, sx, sy, sxx, syy, sxy):
    y_start = c * h // n_chunks
    y_end = (c + 1) * h // n_chunks
    for y in range(y_start, y_end):
        fy = np.float64(y)
        for x in range(w):
            i = labels[y, x]
            d = density[y, x]
            dx = d * x
            dy = d * fy
            area[c, i] += 1.0
            mass[c, i] += d
            sx[c, i] += dx
            sy[c, i] += dy
            sxx[c, i] += dx * x
            syy[c, i] += dy * fy
            sxy[c, i] += dx * fy


@njit(inline="always")
def _merge(n_chunks, n, area, mass, sx, sy, sxx, syy, sxy):
    o_area = np.zeros(n, dtype=np.float64)
    o_mass = np.zeros(n, dtype=np.float64)
    o_sx = np.zeros(n, dtype=np.float64)
    o_sy = np.zeros(n, dtype=np.float64)
    o_sxx = np.zeros(n, dtype=np.float64)
    o_syy = np.zeros(n, dtype=np.float64)
    o_sxy = np.zeros(n, dtype=np.float64)
    for c in range(n_chunks):
        for i in range(n):
            o_area[i] += area[c, i]
            o_mass[i] += mass[c, i]
            o_sx[i] += sx[c, i]
            o_sy[i] += sy[c, i]
            o_sxx[i] += sxx[c, i]
            o_syy[i] += syy[c, i]
            o_sxy[i] += sxy[c, i]
    return o_area, o_mass, o_sx, o_sy, o_sxx, o_syy, o_sxy


@njit(cache=True)
def reduce_serial(labels, density, n):
    h, w = labels.shape
    nc = N_CHUNKS
    shape = (nc, n)
    area = np.zeros(shape, dtype=np.float64)
    mass = np.zeros(shape, dtype=np.float64)
    sx = np.zeros(shape, dtype=np.float64)
    sy = np.zeros(shape, dtype=np.float64)
    sxx = np.zeros(shape, dtype=np.float64)
    syy = np.zeros(shape, dtype=np.float64)
    sxy = np.zeros(shape, dtype=np.float64)

    for c in range(nc):
        _accumulate_chunk(labels, density, c, nc, h, w, area, mass, sx, sy, sxx, syy, sxy)
    return _merge(nc, n, area, mass, sx, sy, sxx, syy, sxy)


@njit(cache=True, parallel=True)
def reduce_parallel(labels, density, n):
    """Same arithmetic as reduce_serial, one thread per row chunk.

    Each chunk owns a private slice of the accumulators, so there are no
    atomics and no races; the merge afterwards runs in fixed chunk order.
    """
    h, w = labels.shape
    nc = N_CHUNKS
    shape = (nc, n)
    area = np.zeros(shape, dtype=np.float64)
    mass = np.zeros(shape, dtype=np.float64)
    sx = np.zeros(shape, dtype=np.float64)
    sy = np.zeros(shape, dtype=np.float64)
    sxx = np.zeros(shape, dtype=np.float64)
    syy = np.zeros(shape, dtype=np.float64)
    sxy = np.zeros(shape, dtype=np.float64)

    for c in prange(nc):
        _accumulate_chunk(labels, density, c, nc, h, w, area, mass, sx, sy, sxx, syy, sxy)
    return _merge(nc, n, area, mass, sx, sy, sxx, syy, sxy)
