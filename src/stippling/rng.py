"""From-scratch pseudo-random generator and density-weighted sampling.

Written by hand instead of using numpy's Generator, because the task allows
third-party libraries for image I/O only: every computation step has to be
our own.

The generator is SplitMix64 (Steele, Lea & Flood 2014): a fixed odd increment
added to a 64-bit state, followed by an xor-shift-multiply finalizer. It is
tiny, has no lookup tables, passes the usual statistical batteries, and being
a pure counter-based function it is fully deterministic and reproducible from
a seed, which is what the benchmark comparisons rely on.
"""
import numpy as np
from numba import njit

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX_A = np.uint64(0xBF58476D1CE4E5B9)
_MIX_B = np.uint64(0x94D049BB133111EB)
_S30 = np.uint64(30)
_S27 = np.uint64(27)
_S31 = np.uint64(31)
_S11 = np.uint64(11)
# 2^-53, so the mantissa of a double is filled exactly once.
_TWO_POW_M53 = 1.0 / 9007199254740992.0


@njit(cache=True)
def _splitmix64(state):
    """Advance the state and return (new_state, scrambled 64-bit output)."""
    state = state + _GOLDEN
    z = state
    z = (z ^ (z >> _S30)) * _MIX_A
    z = (z ^ (z >> _S27)) * _MIX_B
    z = z ^ (z >> _S31)
    return state, z


@njit(cache=True)
def random_doubles(n, seed):
    """n uniform doubles in [0, 1), generated from scratch."""
    out = np.empty(n, dtype=np.float64)
    state = np.uint64(seed)
    for i in range(n):
        state, z = _splitmix64(state)
        out[i] = np.float64(z >> _S11) * _TWO_POW_M53
    return out


@njit(cache=True)
def sample_weighted(flat_density, n_points, seed):
    """Sample n_points flat pixel indices with probability proportional to density.

    Inverse-CDF sampling, implemented by hand: build the cumulative sum in one
    pass, then binary-search it for each uniform draw. O(P + n log P) for P
    pixels, so it runs once up front and never shows up in the hot loop.
    """
    size = flat_density.shape[0]
    cdf = np.empty(size, dtype=np.float64)
    total = 0.0
    for i in range(size):
        total += flat_density[i]
        cdf[i] = total

    idx = np.empty(n_points, dtype=np.int64)
    state = np.uint64(seed)

    if total <= 0.0:
        # Completely blank image: fall back to uniform pixel choice rather
        # than dividing by a zero total.
        for k in range(n_points):
            state, z = _splitmix64(state)
            u = np.float64(z >> _S11) * _TWO_POW_M53
            j = int(u * size)
            if j >= size:
                j = size - 1
            idx[k] = j
        return idx

    for k in range(n_points):
        state, z = _splitmix64(state)
        target = (np.float64(z >> _S11) * _TWO_POW_M53) * total

        # Lower-bound binary search: first position whose cdf >= target.
        lo = 0
        hi = size - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if cdf[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        idx[k] = lo
    return idx
