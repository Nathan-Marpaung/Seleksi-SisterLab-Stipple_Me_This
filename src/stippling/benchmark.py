"""Benchmark serial / CPU-parallel / GPU / SIMD Lloyd's-algorithm backends.

Timing runs a fixed number of iterations with epsilon disabled (so every
backend does exactly the same amount of work) and excludes one-time JIT
compilation / DLL load / CUDA kernel compile cost via a warm-up call.
"""
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from .lloyd import BACKENDS, run_lloyd


@dataclass
class BenchResult:
    backend: str
    total_seconds: float
    per_iter_seconds: float
    iterations: int
    speedup_vs_serial: float = 1.0


def _make_runner(algorithm: str, density: np.ndarray, points: np.ndarray,
                  lbg_kwargs: Optional[dict] = None):
    """Return a `run(backend, iterations)` closure for the chosen algorithm.

    Epsilon is forced to -1.0 so no run can stop early: every backend must do
    exactly the same amount of work, otherwise a faster-converging run would
    look artificially quick.
    """
    if algorithm == "lloyd":
        def run(backend: str, iterations: int) -> None:
            run_lloyd(density, points, max_iterations=iterations, epsilon=-1.0, backend=backend)
        return run

    if algorithm == "lbg":
        from .lbg import run_lbg
        kwargs = dict(lbg_kwargs or {})

        def run(backend: str, iterations: int) -> None:
            run_lbg(density, max_iterations=iterations, epsilon=-1.0, backend=backend, **kwargs)
        return run

    raise ValueError(f"Unknown algorithm {algorithm!r}, expected 'lbg' or 'lloyd'")


def benchmark_backend(backend: str, density: np.ndarray, points: np.ndarray,
                       iterations: int, repeats: int = 1, algorithm: str = "lloyd",
                       lbg_kwargs: Optional[dict] = None) -> BenchResult:
    run = _make_runner(algorithm, density, points, lbg_kwargs)

    run(backend, 1)  # warm-up: Numba JIT / DLL load / CUDA kernel compile

    best = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        run(backend, iterations)
        elapsed = time.perf_counter() - t0
        if best is None or elapsed < best:
            best = elapsed

    return BenchResult(
        backend=backend,
        total_seconds=best,
        per_iter_seconds=best / iterations,
        iterations=iterations,
    )


def estimate_seconds(density: np.ndarray, n_points: int, iterations: int,
                      backends: List[str]) -> float:
    """Rough wall-clock estimate for a benchmark run, in seconds.

    The assignment step is O(W*H*N) and dominates everything else, so a single
    measured throughput constant per backend predicts the total well enough to
    warn someone before they commit to a 40-minute run.
    """
    # Distance evaluations per second, measured on the reference machine.
    throughput = {
        "serial": 1.3e9, "scalar_cpp": 1.3e9, "simd": 2.0e9,
        "cpu": 7.1e9, "gpu": 1.9e10,
    }
    h, w = density.shape
    ops = float(h) * float(w) * float(n_points)
    total = 0.0
    for b in backends:
        rate = throughput.get(b, 1.3e9)
        total += ops / rate * (iterations + 1)  # +1 for the warm-up iteration
    return total


def run_benchmark(density: np.ndarray, points: np.ndarray, iterations: int,
                   backends: Optional[List[str]] = None, repeats: int = 1,
                   algorithm: str = "lloyd", lbg_kwargs: Optional[dict] = None,
                   progress_cb: Optional[Callable[[str, str, int, int], None]] = None
                   ) -> Dict[str, BenchResult]:
    if backends is None:
        backends = ["serial", "cpu", "gpu"]
    for b in backends:
        if b not in BACKENDS:
            raise ValueError(f"Unknown backend {b!r}")

    run = _make_runner(algorithm, density, points, lbg_kwargs)

    # Warm every backend up first (JIT / DLL load / NVRTC compile), so no
    # backend pays a one-time cost inside a timed round.
    for b in backends:
        if progress_cb is not None:
            progress_cb("warmup", b, 0, repeats)
        run(b, 1)

    # Time in interleaved rounds rather than finishing one backend before
    # starting the next. Running them back-to-back sounds harmless but is not:
    # sustained load makes a laptop drop its boost clocks after a few seconds,
    # so whichever backend runs first is measured on a cool machine and every
    # later one is quietly penalised. Round-robin spreads that drift evenly,
    # and taking the min across rounds keeps the least-disturbed sample.
    best: Dict[str, float] = {b: float("inf") for b in backends}
    for rep in range(max(1, repeats)):
        for b in backends:
            if progress_cb is not None:
                progress_cb("timing", b, rep + 1, repeats)
            t0 = time.perf_counter()
            run(b, iterations)
            elapsed = time.perf_counter() - t0
            if elapsed < best[b]:
                best[b] = elapsed

    results: Dict[str, BenchResult] = {
        b: BenchResult(backend=b, total_seconds=best[b],
                       per_iter_seconds=best[b] / iterations, iterations=iterations)
        for b in backends
    }

    if "serial" in results:
        base = results["serial"].total_seconds
        for r in results.values():
            r.speedup_vs_serial = base / r.total_seconds
    return results


def format_table(results: Dict[str, BenchResult], n_points: int, h: int, w: int) -> str:
    if not results:
        return "(no backends benchmarked)"

    lines = []
    lines.append(f"Image: {w}x{h} px, points: {n_points}, iterations: {next(iter(results.values())).iterations}")
    lines.append(f"{'Backend':<12}{'Total (s)':>12}{'Per-iter (s)':>15}{'Speedup':>10}")
    lines.append("-" * 49)
    order = {"serial": 0, "scalar_cpp": 1, "simd": 2, "cpu": 3, "gpu": 4}
    for name in sorted(results, key=lambda k: order.get(k, 99)):
        r = results[name]
        lines.append(f"{name:<12}{r.total_seconds:>12.4f}{r.per_iter_seconds:>15.6f}{r.speedup_vs_serial:>9.2f}x")
    return "\n".join(lines)
