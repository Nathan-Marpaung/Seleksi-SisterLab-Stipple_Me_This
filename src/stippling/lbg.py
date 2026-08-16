"""Weighted Linde-Buzo-Gray (WLBG) stippling.

Implements the algorithm from Deussen, Spicker & Zhang, "Weighted
Linde-Buzo-Gray Stippling" (ACM TOG / SIGGRAPH Asia 2017).

Difference from plain Lloyd relaxation (see lloyd.py): the number of
points is not fixed. Each iteration inspects every Voronoi cell's total
"ink mass" and either

  * splits the point in two   (cell carries more ink than one dot can represent),
  * removes the point         (cell carries too little ink to be worth a dot),
  * or keeps it and moves it to the cell's weighted centroid (the Lloyd step).

The accept band [Tl, Tu] around the ideal per-dot mass is controlled by a
hysteresis value that WIDENS every iteration, so split/merge activity dies
down over time and the point count converges instead of oscillating.

The expensive per-pixel nearest-point assignment is unchanged, so all five
parallel backends (serial / cpu / gpu / simd / scalar_cpp) are reused as-is.
"""
import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from .lloyd import BACKEND_NAMES, cell_stats


@dataclass
class LBGResult:
    points: np.ndarray                  # (N, 2) final positions
    radii: np.ndarray                   # (N,) per-point dot radius
    iterations_run: int
    converged: bool
    history: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    log: List[dict] = field(default_factory=list)

    @property
    def final_point_count(self) -> int:
        return int(self.points.shape[0])


def diameter_for_target(density: np.ndarray, target_points: int,
                         adaptive_point_size: bool = False,
                         size_min_ratio: float = 0.5,
                         size_max_ratio: float = 1.5) -> float:
    """Pick the base dot diameter that makes WLBG converge near a target count.

    This is what lets WLBG still honour the assignment's required "number of
    points" parameter even though the algorithm derives the count itself.

    At convergence every cell carries roughly one dot's worth of mass, so a
    region of local intensity p contributes about p / pointArea(p) dots. With
    pointArea(p) = pi/4 * (s * (rmin + (rmax - rmin) * p))^2 for base diameter
    s, summing over all pixels gives

        N = (4 / (pi * s^2)) * SUM_i [ p_i / (rmin + (rmax - rmin) * p_i)^2 ]

    which inverts to a closed form for s. For fixed-size dots (rmin = rmax = 1)
    this collapses to the simpler s = 2 * sqrt(total_mass / (pi * N)).
    """
    rho = density.ravel()
    rho = rho[rho > 0.0]
    if rho.size == 0:
        return 1.0

    if adaptive_point_size:
        scale = size_min_ratio + (size_max_ratio - size_min_ratio) * rho
        weighted = float(np.sum(rho / (scale * scale)))
    else:
        weighted = float(rho.sum())

    s_squared = 4.0 * weighted / (math.pi * max(1, target_points))
    return math.sqrt(max(s_squared, 1e-12))


def run_lbg(
    density: np.ndarray,
    max_iterations: int,
    epsilon: float,
    backend: str = "cpu",
    target_points: Optional[int] = None,
    initial_points: Optional[int] = None,
    point_diameter: Optional[float] = None,
    adaptive_point_size: bool = False,
    size_min_ratio: float = 0.5,
    size_max_ratio: float = 1.5,
    initial_hysteresis: float = 0.6,
    hysteresis_delta: float = 0.01,
    seed: int = 0,
    record_history: bool = False,
    progress_cb: Optional[Callable[..., None]] = None,
    max_points_factor: float = 4.0,
) -> LBGResult:
    """Run weighted Linde-Buzo-Gray stippling.

    target_points: desired final dot count; used to derive the dot diameter
    (and thus the split/merge thresholds) unless point_diameter is given.
    """
    from .density import init_points

    if backend not in BACKEND_NAMES:
        raise ValueError(f"Unknown backend {backend!r}, expected one of {list(BACKEND_NAMES)}")

    h, w = density.shape
    density = np.ascontiguousarray(density, dtype=np.float64)

    if point_diameter is None:
        if target_points is None:
            raise ValueError("need either target_points or point_diameter")
        point_diameter = diameter_for_target(
            density, target_points, adaptive_point_size=adaptive_point_size,
            size_min_ratio=size_min_ratio, size_max_ratio=size_max_ratio)

    d_min = point_diameter * size_min_ratio
    d_max = point_diameter * size_max_ratio

    # Paper seeds with very few points and lets splitting grow the set. Starting
    # from literally 1 costs ~log2(N) iterations just to reach the target count,
    # so default to a small fraction of the target as a practical compromise.
    if initial_points is None or initial_points < 1:
        initial_points = max(1, (target_points or 1) // 16)

    max_points = int((target_points or initial_points) * max_points_factor) if target_points else None

    pts = init_points(density, initial_points, seed=seed)
    px = pts[:, 0].copy()
    py = pts[:, 1].copy()
    radii = np.full(px.shape[0], point_diameter / 2.0)

    history: List[Tuple[np.ndarray, np.ndarray]] = []
    if record_history:
        history.append((np.stack([px, py], axis=1).copy(), radii.copy()))

    log: List[dict] = []
    converged = False
    it = 0

    for it in range(1, max_iterations + 1):
        n = px.shape[0]
        # One fused pass computes every accumulator WLBG needs, including the
        # second moments used for the split direction.
        area, m, sx, sy, sxx, syy, sxy = cell_stats(backend, px, py, density, h, w)

        nonempty = m > 0
        cx = np.where(nonempty, np.divide(sx, m, out=np.zeros_like(sx), where=nonempty), px)
        cy = np.where(nonempty, np.divide(sy, m, out=np.zeros_like(sy), where=nonempty), py)

        # Per-cell ideal dot size. With adaptive sizing, denser (darker) cells
        # get fatter dots, which widens their accept band so they hold more ink
        # per dot instead of just spawning more dots.
        if adaptive_point_size:
            avg_intensity = np.clip(m / np.maximum(area, 1.0), 0.0, 1.0)
            diam = d_min + (d_max - d_min) * avg_intensity
        else:
            diam = np.full(n, point_diameter)
        point_area = math.pi * (diam / 2.0) ** 2

        hysteresis = initial_hysteresis + (it - 1) * hysteresis_delta
        t_upper = (1.0 + hysteresis / 2.0) * point_area
        t_lower = (1.0 - hysteresis / 2.0) * point_area

        split_mask = m > t_upper
        remove_mask = m < t_lower

        # Hard cap: if we're already way past the requested budget, stop splitting
        # so a runaway threshold can't explode memory.
        if max_points is not None and n + int(split_mask.sum()) > max_points:
            split_mask = np.zeros_like(split_mask)

        keep_mask = ~split_mask & ~remove_mask

        # Never annihilate the whole point set.
        if not keep_mask.any() and not split_mask.any():
            keep_mask[int(np.argmax(m))] = True
            remove_mask = ~keep_mask

        new_x = [cx[keep_mask]]
        new_y = [cy[keep_mask]]
        new_r = [diam[keep_mask] / 2.0]

        n_split = int(split_mask.sum())
        if n_split:
            s = split_mask
            ms = m[s]
            # Split along the cell's principal axis, found from its weighted
            # second moments. Deterministic (unlike a random split direction),
            # which keeps every backend bit-identical.
            vxx = sxx[s] / ms - cx[s] ** 2
            vyy = syy[s] / ms - cy[s] ** 2
            vxy = sxy[s] / ms - cx[s] * cy[s]
            angle = 0.5 * np.arctan2(2.0 * vxy, vxx - vyy)

            # Offset by half the radius of an equal-area circle, as in the paper.
            offset = 0.5 * np.sqrt(np.maximum(area[s], 1.0) / math.pi)
            ox = np.cos(angle) * offset
            oy = np.sin(angle) * offset

            child_r = diam[s] / 2.0
            new_x.extend([cx[s] + ox, cx[s] - ox])
            new_y.extend([cy[s] + oy, cy[s] - oy])
            new_r.extend([child_r, child_r])

        # Max centroid movement among surviving (non-split) points -> the epsilon test.
        if keep_mask.any():
            moved = np.sqrt((cx[keep_mask] - px[keep_mask]) ** 2 + (cy[keep_mask] - py[keep_mask]) ** 2)
            max_disp = float(moved.max())
        else:
            max_disp = float("inf")

        px = np.clip(np.concatenate(new_x), 0, w - 1)
        py = np.clip(np.concatenate(new_y), 0, h - 1)
        radii = np.concatenate(new_r)

        n_removed = int(remove_mask.sum())
        log.append({
            "iteration": it, "points_before": n, "split": n_split,
            "removed": n_removed, "points_after": int(px.shape[0]),
            "max_disp": max_disp, "hysteresis": hysteresis,
        })

        if record_history:
            history.append((np.stack([px, py], axis=1).copy(), radii.copy()))
        if progress_cb is not None:
            progress_cb(it, max_iterations, int(px.shape[0]), n_split, n_removed, max_disp)

        # Converged only once the topology has settled AND the points stopped moving.
        if n_split == 0 and n_removed == 0 and max_disp < epsilon:
            converged = True
            break

    return LBGResult(
        points=np.stack([px, py], axis=1),
        radii=radii,
        iterations_run=it,
        converged=converged,
        history=history,
        log=log,
    )
