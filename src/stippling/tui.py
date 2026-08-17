"""Interactive terminal UI (bonus): prompts for parameters, shows live progress."""
from rich.console import Console
from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn
from rich.prompt import Prompt, IntPrompt, FloatPrompt, Confirm
from rich.table import Table

from .density import load_density, init_points
from .lloyd import run_lloyd, BACKENDS
from .lbg import run_lbg
from .render import save_stipple
from .animate import save_animation
from .benchmark import run_benchmark
from .advice import coverage_warning, benchmark_warning

console = Console()


def run_tui() -> None:
    console.rule("[bold]Stripple Me This -- Weighted Linde-Buzo-Gray Stippling[/bold]")

    input_path = Prompt.ask("Input image path")
    algorithm = Prompt.ask("Algorithm", choices=["lbg", "lloyd"], default="lbg")
    n_points = IntPrompt.ask(
        "Target number of points" if algorithm == "lbg" else "Number of points",
        default=3000)
    max_iter = IntPrompt.ask("Max iterations", default=40)
    epsilon = FloatPrompt.ask("Epsilon (convergence tolerance, px)", default=0.3)
    output_path = Prompt.ask("Output image path", default="output/result.png")

    adaptive = False
    if algorithm == "lbg":
        adaptive = Confirm.ask("Adaptive point size (vary dot size with density)?", default=False)

    do_bench = Confirm.ask("Run benchmark across backends instead of a single run?", default=False)

    console.print("Loading image...")
    # WLBG deletes points in empty cells, so it wants a true zero background;
    # Lloyd needs a small floor so no cell has undefined mass.
    density = load_density(input_path, floor=0.0 if algorithm == "lbg" else 0.02)
    h, w = density.shape
    console.print(f"Image size after resize: {w}x{h}")

    warning = coverage_warning(density, n_points, 1.3, algorithm)
    if warning:
        console.print(f"[yellow]Warning: {warning}[/yellow]")
        if not Confirm.ask("Continue anyway?", default=False):
            return

    lbg_kwargs = dict(target_points=n_points, adaptive_point_size=adaptive)

    if do_bench:
        backends = Prompt.ask(
            "Backends to benchmark (space-separated)",
            default="serial scalar_cpp simd cpu gpu",
        ).split()
        bad = [b for b in backends if b not in BACKENDS]
        if bad:
            console.print(f"[red]Unknown backend(s): {', '.join(bad)}[/red]")
            return

        repeats = IntPrompt.ask("Repeats per backend (best time is kept)", default=3)

        est = benchmark_warning(density, n_points, max_iter, backends, repeats)
        if est:
            console.print(f"[yellow]Note: {est}[/yellow]")
            if not Confirm.ask("Continue?", default=True):
                return

        points = init_points(density, n_points)

        total_steps = len(backends) * (1 + max(1, repeats))
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Benchmarking", total=total_steps)

            def bench_cb(phase, backend, rep, total):
                label = "warm-up" if phase == "warmup" else f"round {rep}/{max(1, total)}"
                progress.update(task, description=f"Benchmarking [bold]{backend}[/bold] ({label})")
                progress.advance(task)

            results = run_benchmark(density, points, max_iter, backends=backends,
                                     repeats=repeats, algorithm=algorithm,
                                     lbg_kwargs=lbg_kwargs if algorithm == "lbg" else None,
                                     progress_cb=bench_cb)

        table = Table(title=f"Benchmark Results ({algorithm})")
        table.add_column("Backend")
        table.add_column("Total (s)", justify="right")
        table.add_column("Per-iter (s)", justify="right")
        table.add_column("Speedup", justify="right")
        for name, r in sorted(results.items(), key=lambda kv: kv[1].total_seconds, reverse=True):
            table.add_row(name, f"{r.total_seconds:.4f}", f"{r.per_iter_seconds:.6f}",
                          f"{r.speedup_vs_serial:.2f}x")
        console.print(table)

        best_backend = min(results, key=lambda k: results[k].total_seconds)
        console.print(f"Rendering final image with fastest backend: [bold]{best_backend}[/bold]")
        backend = best_backend
        animate_path = ""
    else:
        backend = Prompt.ask("Backend", choices=list(BACKENDS), default="cpu")
        animate_path = Prompt.ask("Animation GIF path (blank to skip)", default="")

    record_history = bool(animate_path)

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total} iters"),
        TextColumn("{task.fields[info]}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"Running {algorithm}", total=max_iter, info="")

        if algorithm == "lbg":
            def cb(it, total, n, n_split, n_removed, disp):
                progress.update(task, completed=it,
                                info=f"points={n} +{n_split}/-{n_removed} disp={disp:.2f}px")

            result = run_lbg(density, max_iterations=max_iter, epsilon=epsilon, backend=backend,
                             record_history=record_history, progress_cb=cb, **lbg_kwargs)
            pts, radii = result.points, result.radii
        else:
            def cb(it, total, disp):
                progress.update(task, completed=it, info=f"disp={disp:.2f}px")

            points = init_points(density, n_points)
            result = run_lloyd(density, points, max_iterations=max_iter, epsilon=epsilon,
                               backend=backend, record_history=record_history, progress_cb=cb)
            pts, radii = result.points, None

    console.print(f"Converged: {result.converged}, iterations run: {result.iterations_run}, "
                  f"final points: {pts.shape[0]}")
    save_stipple(pts, h, w, output_path, radii=radii)
    console.print(f"[green]Saved stipple image to {output_path}[/green]")

    if animate_path:
        save_animation(result.history, h, w, animate_path)
        console.print(f"[green]Saved animation to {animate_path}[/green]")
