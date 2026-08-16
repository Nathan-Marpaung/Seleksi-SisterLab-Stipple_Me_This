"""Density-map construction and weighted initial point sampling.

Pillow appears here only to decode the image file into a raw pixel array,
which is image I/O. Grayscale conversion, rescaling, and the weighted
sampling are all computed by our own code (see resample.py and rng.py).
"""
import numpy as np
from PIL import Image

from .resample import to_grayscale, resize_area
from .rng import sample_weighted, random_doubles


def load_density(path: str, max_dim: int = 600, floor: float = 0.0) -> np.ndarray:
    """Load an image and turn it into a density map in [0, 1].

    Darker pixels -> higher density (more stipple points), matching the
    classic "ink on paper" look of stippling. The image is downscaled so its
    longest side is at most `max_dim`, keeping the O(W*H*N) assignment step
    tractable while still giving CPU/GPU parallelism something to chew.

    floor: minimum density assigned to pure-white pixels. Lloyd needs a small
    non-zero floor, because it must place a FIXED number of points somewhere
    and a zero-mass cell has an undefined centroid. WLBG wants floor=0: it
    deletes points whose cells carry too little ink, so a floor would instead
    manufacture enough mass to justify stray dots across empty background.
    """
    with Image.open(path) as img:
        img.load()
        raw = np.asarray(img)  # decoding the file is the only job Pillow has here

    gray = to_grayscale(raw)

    h, w = gray.shape
    scale = max_dim / max(w, h)
    if scale < 1.0:
        out_h = max(1, int(h * scale))
        out_w = max(1, int(w * scale))
        gray = resize_area(gray, out_h, out_w)

    density = 1.0 - gray  # dark pixel = high density
    if floor > 0.0:
        density = density * (1.0 - floor) + floor
    return np.ascontiguousarray(density, dtype=np.float64)


def init_points(density: np.ndarray, n_points: int, seed: int = 0) -> np.ndarray:
    """Sample n_points (x, y) pixel coordinates weighted by the density map."""
    h, w = density.shape
    flat = np.ascontiguousarray(density.ravel(), dtype=np.float64)

    idx = sample_weighted(flat, n_points, seed)
    ys = (idx // w).astype(np.float64)
    xs = (idx % w).astype(np.float64)

    # Jitter within the pixel to avoid grid artifacts and duplicate points.
    jitter = random_doubles(2 * n_points, seed + 0x9E37) - 0.5

    pts = np.empty((n_points, 2), dtype=np.float64)
    pts[:, 0] = np.clip(xs + jitter[:n_points], 0.0, w - 1.0)
    pts[:, 1] = np.clip(ys + jitter[n_points:], 0.0, h - 1.0)
    return pts
