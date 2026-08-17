"""From-scratch array folds (sum, max, argmax, counting).

These are the last few places where the algorithm asked a library to walk an
array and fold it down to one number. Each one is elementary enough to argue
it is "just arithmetic", but the rule for this task is that computation is
ours, so they are written out rather than left to numpy.

sum_compensated uses Kahan-Babuska-Neumaier summation instead of a plain
running total. Adding a long array naively lets the accumulator grow large
compared to each new term, so the low bits of every addition are rounded away
and the error grows with the array length. The compensated version tracks that
lost remainder in a second variable and folds it back at the end, which keeps
the result accurate for the whole-image sums used to calibrate the dot
diameter. It is also a fixed left-to-right order, so it stays deterministic,
unlike numpy's pairwise summation whose grouping is an implementation detail.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def sum_compensated(a):
    """Accurate, deterministic sum of a 1-D float array."""
    total = 0.0
    compensation = 0.0
    for i in range(a.shape[0]):
        value = a[i]
        t = total + value
        if abs(total) >= abs(value):
            compensation += (total - t) + value
        else:
            compensation += (value - t) + total
        total = t
    return total + compensation


@njit(cache=True)
def max_value(a):
    """Largest element of a non-empty 1-D array."""
    best = a[0]
    for i in range(1, a.shape[0]):
        if a[i] > best:
            best = a[i]
    return best


@njit(cache=True)
def argmax_value(a):
    """Index of the largest element; first occurrence wins on ties."""
    best_i = 0
    best = a[0]
    for i in range(1, a.shape[0]):
        if a[i] > best:
            best = a[i]
            best_i = i
    return best_i


@njit(cache=True)
def count_true(mask):
    """Number of True entries in a 1-D boolean array."""
    total = 0
    for i in range(mask.shape[0]):
        if mask[i]:
            total += 1
    return total


@njit(cache=True)
def any_true(mask):
    """Whether the array holds at least one True, stopping at the first hit."""
    for i in range(mask.shape[0]):
        if mask[i]:
            return True
    return False


@njit(cache=True)
def max_displacement(ax, ay, bx, by, mask):
    """Largest Euclidean distance between two point sets, over masked entries.

    Fuses the subtract, square, square-root and max into one pass so no
    temporary arrays are built for what is ultimately a single number.
    """
    best = -1.0
    for i in range(mask.shape[0]):
        if not mask[i]:
            continue
        dx = ax[i] - bx[i]
        dy = ay[i] - by[i]
        d = np.sqrt(dx * dx + dy * dy)
        if d > best:
            best = d
    return best


@njit(cache=True)
def calibration_weight(density_flat, adaptive, size_min_ratio, size_max_ratio):
    """Sum used to derive the WLBG dot diameter from a target point count.

    Computes SUM over pixels of p / (rmin + (rmax - rmin) * p)^2 for adaptive
    dot sizing, or simply SUM of p for fixed-size dots. Zero-density pixels
    contribute nothing and are skipped, so no filtered copy of the array has
    to be materialised first.
    """
    total = 0.0
    compensation = 0.0
    span = size_max_ratio - size_min_ratio
    for i in range(density_flat.shape[0]):
        p = density_flat[i]
        if p <= 0.0:
            continue
        if adaptive:
            scale = size_min_ratio + span * p
            value = p / (scale * scale)
        else:
            value = p
        t = total + value
        if abs(total) >= abs(value):
            compensation += (total - t) + value
        else:
            compensation += (value - t) + total
        total = t
    return total + compensation
