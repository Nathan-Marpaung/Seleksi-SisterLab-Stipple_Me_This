"""Lloyd's algorithm orchestration, shared across all four backends.

Each Lloyd iteration is:
  1. Assignment: label every pixel with its nearest point (the expensive
     O(W*H*N) step -- this is the part that differs between backends).
  2. Reduction: compute each point's density-weighted centroid over the
     pixels assigned to it (fast O(W*H) numpy reduction, same for everyone).
  3. Move each point to its centroid; check for early-stop via epsilon.
"""
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .ops import max_displacement

Assigner = Callable[[np.ndarray, np.ndarray, int, int], np.ndarray]

# Backends are imported lazily: `gpu` pulls in cupy and `simd`/`scalar_cpp`
# need a g++ with AVX2 on PATH. Importing them eagerly would make the whole
# program unusable (even --backend serial) on a machine without a GPU or
# without a C++ compiler, which is exactly the wrong failure mode.
BACKEND_NAMES = ("serial", "cpu", "gpu", "simd", "scalar_cpp")


def get_backend(name: str) -> Assigner:
    """Resolve a backend name to its assignment function, importing on demand."""
    if name == "serial":
        from .assign_serial import assign_serial
        return assign_serial
    if name == "cpu":
        from .assign_cpu import assign_cpu
        return assign_cpu
    if name == "gpu":
        from .assign_gpu import assign_gpu
        return assign_gpu
    if name == "simd":
        from .assign_simd import assign_simd
        return assign_simd
    if name == "scalar_cpp":
        from .assign_simd import assign_scalar_cpp
        return assign_scalar_cpp
    raise ValueError(f"Unknown backend {name!r}, expected one of {list(BACKEND_NAMES)}")


def cell_stats(backend: str, px: np.ndarray, py: np.ndarray, density: np.ndarray,
                h: int, w: int):
    """Assign every pixel to its nearest point and reduce per-cell statistics.

    Returns (area, mass, sx, sy, sxx, syy, sxy), all length-N arrays.

    Both halves are our own code: the assignment kernel per backend, and the
    fused reduction in reduce.py (or the CUDA atomicAdd kernel on GPU). The
    GPU path never copies the label array back, only the small per-cell sums.
    """
    if backend == "gpu":
        from .assign_gpu import assign_and_reduce_gpu
        return assign_and_reduce_gpu(px, py, density, h, w)

    labels = get_backend(backend)(px, py, h, w)
    n = px.shape[0]

    # `cpu` is the multi-core backend, so it uses the parallel reduction too;
    # the others stay single-threaded to keep each backend's story consistent.
    if backend == "cpu":
        from .reduce import reduce_parallel
        return reduce_parallel(labels, density, n)

    from .reduce import reduce_serial
    return reduce_serial(labels, density, n)


class _BackendRegistry:
    """Mapping-like view over BACKEND_NAMES that resolves lazily on lookup."""

    def __contains__(self, name: object) -> bool:
        return name in BACKEND_NAMES

    def __getitem__(self, name: str) -> Assigner:
        return get_backend(name)

    def __iter__(self):
        return iter(BACKEND_NAMES)

    def __len__(self) -> int:
        return len(BACKEND_NAMES)

    def keys(self):
        return BACKEND_NAMES


BACKENDS = _BackendRegistry()


@dataclass
class LloydResult:
    points: np.ndarray
    iterations_run: int
    converged: bool
    history: List[np.ndarray] = field(default_factory=list)


def _centroids(sum_w: np.ndarray, sum_x: np.ndarray, sum_y: np.ndarray,
                px: np.ndarray, py: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Move each point to the density-weighted centroid of its cell.

    Cells that ended up with no mass keep their previous position, since a
    zero-mass centroid is undefined.
    """
    has_mass = sum_w > 0
    new_px = np.where(has_mass, np.divide(sum_x, sum_w, out=np.zeros_like(sum_x), where=has_mass), px)
    new_py = np.where(has_mass, np.divide(sum_y, sum_w, out=np.zeros_like(sum_y), where=has_mass), py)
    return new_px, new_py


def run_lloyd(
    density: np.ndarray,
    points: np.ndarray,
    max_iterations: int,
    epsilon: float,
    backend: str = "serial",
    record_history: bool = False,
    progress_cb: Optional[Callable[[int, int, float], None]] = None,
) -> LloydResult:
    """Run Lloyd's algorithm to convergence (or max_iterations).

    points: (N, 2) array of (x, y) pixel coordinates, modified via a fresh
    copy internally (input array is not mutated).
    backend: one of BACKENDS keys ("serial", "cpu", "gpu", "simd", "scalar_cpp").
    """
    if backend not in BACKEND_NAMES:
        raise ValueError(f"Unknown backend {backend!r}, expected one of {list(BACKEND_NAMES)}")

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {points.shape}")
    if points.shape[0] < 1:
        # Every assignment kernel seeds its running minimum from px[0]/py[0],
        # so an empty point set would read out of bounds (Numba njit and the
        # C++ DLL do no bounds checking -- it would silently return garbage).
        raise ValueError("need at least 1 point to run Lloyd's algorithm")

    h, w = density.shape
    density = np.ascontiguousarray(density, dtype=np.float64)

    px = points[:, 0].copy().astype(np.float64)
    py = points[:, 1].copy().astype(np.float64)
    n_points = px.shape[0]
    # Lloyd keeps every point every iteration, so the displacement fold looks
    # at all of them (WLBG passes a real mask, since split points have no
    # previous position to compare against).
    all_points = np.ones(n_points, dtype=np.bool_)

    history: List[np.ndarray] = []
    if record_history:
        history.append(np.stack([px, py], axis=1).copy())

    converged = False
    it = 0
    for it in range(1, max_iterations + 1):
        _area, mass, sx, sy, _sxx, _syy, _sxy = cell_stats(backend, px, py, density, h, w)
        new_px, new_py = _centroids(mass, sx, sy, px, py)

        max_disp = max_displacement(new_px, new_py, px, py, all_points)

        px, py = new_px, new_py

        if record_history:
            history.append(np.stack([px, py], axis=1).copy())
        if progress_cb is not None:
            progress_cb(it, max_iterations, max_disp)

        if max_disp < epsilon:
            converged = True
            break

    return LloydResult(
        points=np.stack([px, py], axis=1),
        iterations_run=it,
        converged=converged,
        history=history,
    )
