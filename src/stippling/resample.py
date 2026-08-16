"""From-scratch grayscale conversion and image resampling.

Pillow is used only to decode the file into a raw pixel array (image I/O).
Turning those pixels into a luminance map and rescaling them are computations,
so both are implemented here by hand.
"""
import numpy as np
from numba import njit, prange

# ITU-R BT.601 luma coefficients, the same weighting Pillow's "L" mode uses.
_R_W, _G_W, _B_W = 0.299, 0.587, 0.114


def to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """(H, W, C) uint8 image -> (H, W) float64 luminance in [0, 1]."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim == 2:
        return arr / 255.0
    if arr.shape[2] >= 3:
        gray = _R_W * arr[:, :, 0] + _G_W * arr[:, :, 1] + _B_W * arr[:, :, 2]
    else:
        gray = arr[:, :, 0]
    return gray / 255.0


@njit(cache=True, parallel=True)
def resize_area(src, out_h, out_w):
    """Area-average (box) resampling, written from scratch.

    Each destination pixel maps to an axis-aligned rectangle in the source
    image, and its value is the average of the source pixels weighted by how
    much of each one the rectangle actually covers. Fractional overlaps at the
    rectangle edges are handled explicitly, so it works for any non-integer
    scale factor.

    Area-averaging is the right filter for DOWNSCALING specifically: it takes
    every source pixel into account (so fine detail turns into a correct
    average instead of being point-sampled away) and, unlike Lanczos, it
    cannot overshoot and produce ringing halos, which on a density map would
    show up as phantom light or dark bands that then attract or repel dots.
    """
    h, w = src.shape
    out = np.zeros((out_h, out_w), dtype=np.float64)
    scale_y = h / out_h
    scale_x = w / out_w

    for oy in prange(out_h):
        y0 = oy * scale_y
        y1 = (oy + 1) * scale_y
        iy0 = int(np.floor(y0))
        iy1 = int(np.ceil(y1))
        if iy1 > h:
            iy1 = h

        for ox in range(out_w):
            x0 = ox * scale_x
            x1 = (ox + 1) * scale_x
            ix0 = int(np.floor(x0))
            ix1 = int(np.ceil(x1))
            if ix1 > w:
                ix1 = w

            acc = 0.0
            wsum = 0.0
            for yy in range(iy0, iy1):
                top = y0 if y0 > yy else yy
                bot = y1 if y1 < yy + 1 else yy + 1
                fy = bot - top
                if fy <= 0.0:
                    continue
                for xx in range(ix0, ix1):
                    left = x0 if x0 > xx else xx
                    right = x1 if x1 < xx + 1 else xx + 1
                    fx = right - left
                    if fx <= 0.0:
                        continue
                    weight = fy * fx
                    acc += src[yy, xx] * weight
                    wsum += weight

            out[oy, ox] = acc / wsum if wsum > 0.0 else 0.0
    return out
