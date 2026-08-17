#!/usr/bin/env python3
"""Weighted Linde-Buzo-Gray Stippling -- serial / CPU-parallel / GPU / SIMD.

Default algorithm is WLBG (Deussen, Spicker & Zhang 2017), which adaptively
splits and merges points instead of relaxing a fixed set. Plain Lloyd
relaxation is still available via --algorithm lloyd for comparison.

Required parameters: --input, --points, --iterations, --epsilon, --output.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import numpy as np

from stippling.density import load_density, init_points
from stippling.lloyd import run_lloyd, BACKENDS
from stippling.lbg import run_lbg
from stippling.render import save_stipple
from stippling.animate import save_animation
from stippling.benchmark import run_benchmark, format_table
from stippling.advice import coverage_warning, benchmark_warning


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", "-i", help="Path to source image")
    p.add_argument("--points", "-n", type=int,
                    help="Number of stipple points. Exact for --algorithm lloyd; "
                         "for WLBG it is the TARGET count used to derive the dot "
                         "size and split/merge thresholds")
    p.add_argument("--iterations", "-it", type=int, help="Maximum iterations")
    p.add_argument("--epsilon", "-e", type=float, help="Convergence tolerance (max point displacement, px)")
    p.add_argument("--output", "-o", help="Path to save the final stipple image")

    p.add_argument("--algorithm", "-a", choices=["lbg", "lloyd"], default="lbg",
                    help="lbg = Weighted Linde-Buzo-Gray with adaptive split/merge "
                         "(default); lloyd = fixed-count Lloyd relaxation")
    p.add_argument("--backend", "-b", choices=list(BACKENDS), default="cpu",
                    help="Assignment-step backend to run (default: cpu). "
                         "To compare all of them at once, use --benchmark instead.")

    lbg = p.add_argument_group("WLBG options (--algorithm lbg)")
    lbg.add_argument("--initial-points", type=int, default=0,
                      help="Points to seed with before splitting starts "
                           "(default 0 = auto, target/16)")
    lbg.add_argument("--adaptive-point-size", action="store_true",
                      help="Vary dot size with local density (paper's adaptive mode)")
    lbg.add_argument("--size-min-ratio", type=float, default=0.5,
                      help="Smallest dot size as a ratio of the base diameter")
    lbg.add_argument("--size-max-ratio", type=float, default=1.5,
                      help="Largest dot size as a ratio of the base diameter")
    lbg.add_argument("--hysteresis", type=float, default=0.6,
                      help="Initial hysteresis: width of the no-split/no-merge band")
    lbg.add_argument("--hysteresis-delta", type=float, default=0.01,
                      help="Per-iteration hysteresis growth (widens the band so "
                           "the point count settles)")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for initial point sampling")
    p.add_argument("--max-dim", type=int, default=600, help="Downscale image so longest side <= this")
    p.add_argument("--dot-radius", type=float, default=1.3, help="Rendered dot radius in output pixels")
    p.add_argument("--animate", metavar="GIF_PATH", help="Save a GIF of the point evolution to this path")
    p.add_argument("--benchmark", action="store_true",
                    help="Instead of a single run, benchmark serial/cpu/gpu/simd and print a comparison table")
    p.add_argument("--benchmark-backends", nargs="+", default=["serial", "scalar_cpp", "simd", "cpu", "gpu"],
                    help="Backends to include in --benchmark")
    p.add_argument("--repeats", type=int, default=1, help="Repeats per backend in --benchmark (min time kept)")
    p.add_argument("--tui", action="store_true", help="Launch interactive terminal UI instead of using CLI args")
    return p


def density_floor(args) -> float:
    """Lloyd needs a small non-zero floor so no cell has undefined mass; WLBG
    wants a true zero so empty background produces no dots at all."""
    return 0.0 if args.algorithm == "lbg" else 0.02


def lbg_kwargs_from(args) -> dict:
    return dict(
        target_points=args.points,
        initial_points=args.initial_points,
        adaptive_point_size=args.adaptive_point_size,
        size_min_ratio=args.size_min_ratio,
        size_max_ratio=args.size_max_ratio,
        initial_hysteresis=args.hysteresis,
        hysteresis_delta=args.hysteresis_delta,
        seed=args.seed,
    )


def _execute(args, density, backend: str, record_history: bool = False, verbose: bool = False):
    """Run the selected algorithm; returns (points, radii, iterations, converged, history)."""
    if args.algorithm == "lbg":
        def progress(it, total, n, n_split, n_removed, disp):
            if verbose:
                print(f"  iter {it}/{total}  points={n}  +{n_split} split  "
                      f"-{n_removed} merged  max_disp={disp:.4f}px", end="\r")

        r = run_lbg(density, max_iterations=args.iterations, epsilon=args.epsilon,
                    backend=backend, record_history=record_history,
                    progress_cb=progress if verbose else None, **lbg_kwargs_from(args))
        return r.points, r.radii, r.iterations_run, r.converged, r.history

    points = init_points(density, args.points, seed=args.seed)

    def progress(it, total, disp):
        if verbose:
            print(f"  iter {it}/{total}  max_disp={disp:.4f}px", end="\r")

    r = run_lloyd(density, points, max_iterations=args.iterations, epsilon=args.epsilon,
                  backend=backend, record_history=record_history,
                  progress_cb=progress if verbose else None)
    return r.points, None, r.iterations_run, r.converged, r.history


def do_run(args) -> None:
    density = load_density(args.input, max_dim=args.max_dim, floor=density_floor(args))
    h, w = density.shape
    record_history = bool(args.animate)

    warning = coverage_warning(density, args.points, args.dot_radius, args.algorithm)
    if warning:
        print(f"Warning: {warning}\n")

    t0 = time.perf_counter()
    pts, radii, iters, converged, history = _execute(
        args, density, args.backend, record_history=record_history, verbose=True)
    elapsed = time.perf_counter() - t0

    print()
    print(f"Done: {iters} iterations, converged={converged}, algorithm={args.algorithm}, "
          f"backend={args.backend}, points={pts.shape[0]}, wall time={elapsed:.3f}s")
    if args.algorithm == "lbg":
        print(f"      (WLBG derived {pts.shape[0]} points from a target of {args.points})")

    save_stipple(pts, h, w, args.output, radii=radii, dot_radius=args.dot_radius)
    print(f"Saved stipple image to {args.output}")

    if args.animate:
        save_animation(history, h, w, args.animate, dot_radius=args.dot_radius)
        print(f"Saved animation to {args.animate}")


def do_benchmark(args) -> None:
    density = load_density(args.input, max_dim=args.max_dim, floor=density_floor(args))
    h, w = density.shape
    points = init_points(density, args.points, seed=args.seed)

    warning = coverage_warning(density, args.points, args.dot_radius, args.algorithm)
    if warning:
        print(f"Warning: {warning}\n")

    est = benchmark_warning(density, args.points, args.iterations,
                             args.benchmark_backends, args.repeats)
    if est:
        print(f"Note: {est}\n")

    def bench_progress(phase, backend, rep, total):
        label = "warm-up" if phase == "warmup" else f"round {rep}/{max(1, total)}"
        print(f"  [{label}] {backend} ...", flush=True)

    results = run_benchmark(density, points, args.iterations, backends=args.benchmark_backends,
                             repeats=args.repeats, algorithm=args.algorithm,
                             lbg_kwargs=lbg_kwargs_from(args) if args.algorithm == "lbg" else None,
                             progress_cb=bench_progress)
    print()
    print(f"Algorithm: {args.algorithm}")
    print(format_table(results, args.points, h, w))

    # Also produce a real stippled output using the fastest available backend.
    best_backend = min(results, key=lambda k: results[k].total_seconds)
    pts, radii, _, _, _ = _execute(args, density, best_backend)
    if args.output:
        save_stipple(pts, h, w, args.output, radii=radii, dot_radius=args.dot_radius)
        print(f"\nSaved stipple image (backend={best_backend}) to {args.output}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.tui:
        from stippling.tui import run_tui
        run_tui()
        return

    required = ["input", "points", "iterations", "epsilon", "output"]
    missing = [r for r in required if getattr(args, r) in (None, "")]
    if missing:
        parser.error(f"missing required arguments: {', '.join('--' + m for m in missing)} (or use --tui)")

    if not os.path.isfile(args.input):
        parser.error(f"input image not found: {args.input}")
    if args.points < 1:
        parser.error(f"--points must be at least 1 (got {args.points})")
    if args.iterations < 1:
        parser.error(f"--iterations must be at least 1 (got {args.iterations})")
    if args.max_dim < 1:
        parser.error(f"--max-dim must be at least 1 (got {args.max_dim})")
    if args.repeats < 1:
        parser.error(f"--repeats must be at least 1 (got {args.repeats})")

    bad = [b for b in args.benchmark_backends if b not in BACKENDS]
    if bad:
        parser.error(f"invalid --benchmark-backends: {', '.join(bad)} "
                     f"(choose from {', '.join(BACKENDS)})")

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    if args.animate:
        os.makedirs(os.path.dirname(os.path.abspath(args.animate)), exist_ok=True)

    if args.benchmark:
        do_benchmark(args)
    else:
        do_run(args)


if __name__ == "__main__":
    main()
