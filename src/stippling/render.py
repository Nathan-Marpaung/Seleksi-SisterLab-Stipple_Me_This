"""Turn stipple points into an image.

The pixels are computed by our own rasterizer (raster.py); Pillow is used
only to wrap the finished buffer and write the file, which is image I/O.
"""
from typing import Optional

import numpy as np
from PIL import Image

from .raster import render_gray


def render_points(points: np.ndarray, h: int, w: int, radii: Optional[np.ndarray] = None,
                   dot_radius: float = 1.3) -> Image.Image:
    """Draw anti-aliased dots on a white canvas.

    radii: optional per-point radius array (WLBG's adaptive point size). When
    omitted, every dot uses the constant `dot_radius`.
    """
    pts = np.asarray(points, dtype=np.float64)
    if radii is None:
        rad = np.full(pts.shape[0], float(dot_radius), dtype=np.float64)
    else:
        rad = np.asarray(radii, dtype=np.float64)
        # Keep sub-pixel dots visible instead of letting them vanish.
        rad = np.maximum(rad, 0.35)

    return Image.fromarray(render_gray(pts, rad, h, w), mode="L")


def save_stipple(points: np.ndarray, h: int, w: int, out_path: str, **kwargs) -> None:
    render_points(points, h, w, **kwargs).save(out_path)
