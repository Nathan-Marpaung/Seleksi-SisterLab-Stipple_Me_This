"""Turn a stippling point-history into an animated GIF."""
from typing import List, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from .render import render_points

# A history entry is either just positions (Lloyd) or (positions, radii) (WLBG).
Frame = Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]


def save_animation(history: Sequence[Frame], h: int, w: int, out_path: str,
                    duration_ms: int = 150, dot_radius: float = 1.3) -> None:
    if len(history) == 0:
        raise ValueError("history is empty -- run the algorithm with record_history=True")

    frames: List[Image.Image] = []
    for entry in history:
        if isinstance(entry, tuple):
            pts, radii = entry
        else:
            pts, radii = entry, None
        frames.append(render_points(pts, h, w, radii=radii, dot_radius=dot_radius))

    # Hold the final frame a bit longer so the result is visible before looping.
    durations = [duration_ms] * (len(frames) - 1) + [duration_ms * 6]

    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
