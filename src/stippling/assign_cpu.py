"""CPU-parallel nearest-point pixel assignment (Numba, multi-core via prange).

Identical math to assign_serial.assign_serial, but the outer loop over
pixel rows is split across CPU cores with Numba's `prange`, which lowers
to an OpenMP-style parallel loop. Each row is independent (read-only
access to px/py, writes to a disjoint row of `labels`), so there is no
race condition and no locking is needed.
"""
import numpy as np
from numba import njit, prange


@njit(cache=True, fastmath=True, parallel=True)
def assign_cpu(px, py, h, w):
    n = px.shape[0]
    labels = np.empty((h, w), dtype=np.int32)
    for y in prange(h):
        for x in range(w):
            best_i = 0
            bx = px[0] - x
            by = py[0] - y
            best_d = bx * bx + by * by
            for i in range(1, n):
                dx = px[i] - x
                dy = py[i] - y
                d = dx * dx + dy * dy
                if d < best_d:
                    best_d = d
                    best_i = i
            labels[y, x] = best_i
    return labels
