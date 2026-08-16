"""From-scratch anti-aliased dot rasterizer.

Replaces PIL's ImageDraw.ellipse. Drawing the dots is a computation, so it is
done here by hand; Pillow's only remaining job is writing the finished pixel
buffer out as a PNG or GIF.

Anti-aliasing is analytic rather than supersampled. For each pixel the signed
distance to the circle edge gives a coverage value:

    coverage = clamp(radius + 0.5 - distance_to_centre, 0, 1)

so pixels well inside the disc get 1.0, pixels well outside get 0.0, and the
one-pixel band straddling the edge gets a smooth ramp. That produces the same
smooth edge the old code was buying with a 2x supersampled canvas plus a
downscale, but it touches only the pixels each dot actually covers instead of
allocating and resampling a four-times-larger image.

Overlapping dots combine with max() rather than by summing, which keeps ink
from piling up past full black where two dots touch.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def rasterize_coverage(points, radii, h, w):
    """Ink coverage in [0, 1] per pixel for a set of dots."""
    cov = np.zeros((h, w), dtype=np.float64)
    n = points.shape[0]

    for k in range(n):
        cx = points[k, 0]
        cy = points[k, 1]
        r = radii[k]
        if r <= 0.0:
            continue

        # Only visit the dot's bounding box, padded by one pixel for the
        # anti-aliased edge.
        x0 = int(np.floor(cx - r - 1.0))
        x1 = int(np.ceil(cx + r + 1.0))
        y0 = int(np.floor(cy - r - 1.0))
        y1 = int(np.ceil(cy + r + 1.0))
        if x0 < 0:
            x0 = 0
        if y0 < 0:
            y0 = 0
        if x1 > w - 1:
            x1 = w - 1
        if y1 > h - 1:
            y1 = h - 1

        for y in range(y0, y1 + 1):
            dy = y - cy
            dy2 = dy * dy
            for x in range(x0, x1 + 1):
                dx = x - cx
                dist = np.sqrt(dx * dx + dy2)
                alpha = r + 0.5 - dist
                if alpha <= 0.0:
                    continue
                if alpha > 1.0:
                    alpha = 1.0
                if alpha > cov[y, x]:
                    cov[y, x] = alpha
    return cov


def render_gray(points: np.ndarray, radii: np.ndarray, h: int, w: int) -> np.ndarray:
    """Render dots as an (h, w) uint8 grayscale image, black ink on white."""
    pts = np.ascontiguousarray(points, dtype=np.float64)
    rad = np.ascontiguousarray(radii, dtype=np.float64)
    if pts.shape[0] == 0:
        return np.full((h, w), 255, dtype=np.uint8)

    cov = rasterize_coverage(pts, rad, h, w)
    return np.clip((1.0 - cov) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
