"""Sanity checks that warn before a run rather than after it.

Two mistakes are easy to make and expensive to discover late: asking for so
many dots that the result saturates to solid ink, and asking for a benchmark
whose cost is quadratic in things the user did not think were multiplied
together.
"""
import math
from typing import List, Optional

import numpy as np


def coverage_warning(density: np.ndarray, n_points: int, dot_radius: float,
                      algorithm: str) -> Optional[str]:
    """Warn when the requested dots cannot fit on the canvas without merging.

    Total ink area is n * pi * r^2. Once that passes the canvas area the dots
    necessarily overlap everywhere and the picture turns into a solid block,
    which looks like a bug but is really just an impossible request.

    WLBG derives its own dot size from the target count, so it self-regulates
    and only the pixels-per-cell floor matters there.
    """
    h, w = density.shape
    canvas = float(h) * float(w)
    px_per_cell = canvas / max(1, n_points)

    if algorithm == "lloyd":
        ink = n_points * math.pi * dot_radius ** 2
        if ink > canvas:
            suggested = int(canvas / (math.pi * dot_radius ** 2) * 0.35)
            return (
                f"{n_points:,} dots of radius {dot_radius} cover "
                f"{ink / canvas:.1f}x the {w}x{h} canvas, so the result will be "
                f"a solid block rather than stippling.\n"
                f"    Either drop to about {suggested:,} points, shrink "
                f"--dot-radius, or raise --max-dim to enlarge the canvas."
            )

    if px_per_cell < 4.0:
        return (
            f"{n_points:,} points on a {w}x{h} image leaves only "
            f"{px_per_cell:.1f} pixels per Voronoi cell. Below roughly 4 the "
            f"cells are too small to carry meaningful density, so the dots "
            f"stop tracking the image.\n"
            f"    Consider raising --max-dim or lowering --points."
        )
    return None


def format_duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} seconds"
    if seconds < 5400:
        return f"{seconds / 60:.1f} minutes"
    return f"{seconds / 3600:.1f} hours"


def benchmark_warning(density: np.ndarray, n_points: int, iterations: int,
                       backends: List[str], repeats: int) -> Optional[str]:
    """Warn when a benchmark is going to run for a long time."""
    from .benchmark import estimate_seconds

    est = estimate_seconds(density, n_points, iterations, backends) * max(1, repeats)
    if est < 120:
        return None

    slow = [b for b in backends if b in ("serial", "scalar_cpp")]
    hint = ""
    if slow and est > 600:
        hint = (
            f"\n    The single-threaded backends ({', '.join(slow)}) account for "
            f"most of it. Drop them, or cut --iterations, to shorten the run."
        )
    return f"this benchmark should take roughly {format_duration(est)}.{hint}"
