"""Serial (single-threaded) nearest-point pixel assignment.

This is the O(W*H*N) brute-force core of Lloyd's algorithm: for every
pixel, find the index of the closest point. It's intentionally brute
force (no KD-tree) so that CPU-parallel / GPU / SIMD variants have real
work to parallelize -- a KD-tree would hide the problem this assignment
is about.

Compiled with Numba (single thread, no parallel=True) so timings are
compared apples-to-apples against native code, not interpreted Python.
"""
import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def assign_serial(px, py, h, w):
    n = px.shape[0]
    labels = np.empty((h, w), dtype=np.int32)
    for y in range(h):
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
