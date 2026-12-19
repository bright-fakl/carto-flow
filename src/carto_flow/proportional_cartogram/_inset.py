"""The width of the band that leaves a given area inside an outline."""

from __future__ import annotations

import numpy as np
import shapely
from scipy.ndimage import distance_transform_edt
from shapely.geometry.base import BaseGeometry

_CELLS = 150  # grid cells along the longer side of the bounding box


class _Inset:
    """
    Internal: Find the inward buffer of a geometry that has a given area.

    An inward buffer by ``d`` keeps the points farther than ``d`` from the outline. The distances of the points of
    a grid over the geometry therefore give the width for any area without buffering. ``buffer`` corrects that
    estimate. The grid is computed once and serves every search on the same geometry.
    """

    def __init__(self, geom: BaseGeometry, simplify: float = 0.0) -> None:
        """
        With *simplify*, a length, the outline is simplified by at most that before it is buffered, and by at most a
        fifth of the width, which makes the buffer much faster on detailed outlines.
        """
        self.geom = geom
        self.simplify = simplify
        x0, y0, x1, y1 = geom.bounds
        # A buffer by half the shorter side of the bounding box leaves nothing
        self.upper = min(x1 - x0, y1 - y0) / 2
        step = max(x1 - x0, y1 - y0) / _CELLS
        x, y = np.meshgrid(np.arange(x0 - step, x1 + 2 * step, step), np.arange(y0 - step, y1 + 2 * step, step))
        inside = shapely.contains_xy(geom, x, y)
        self.x, self.y = x[inside], y[inside]
        self.distances = np.maximum(distance_transform_edt(inside)[inside] - 0.5, 0.0) * step

    def core(self, target: float, tolerance: float, piece: BaseGeometry | None = None) -> tuple[BaseGeometry, float]:
        """
        Return the inward buffer whose area is *target*, and the difference of the area from *target*.

        With *piece*, a part of the geometry, the area is that of the buffer within *piece*, and the returned buffer
        is only right there. The search stops once the difference is at most *tolerance*, and otherwise returns the
        closest buffer found.
        """
        total = self.geom.area if piece is None else piece.area
        keep = slice(None) if piece is None else shapely.contains_xy(piece, self.x, self.y)
        ordered = np.sort(self.distances[keep])

        def grid_area(d: float) -> float:
            return total * (len(ordered) - np.searchsorted(ordered, d)) / max(len(ordered), 1)

        low, high = 0.0, self.upper
        d = float(np.quantile(ordered, 1 - target / total)) if len(ordered) else high / 2
        source = self.geom.simplify(min(self.simplify, d / 5)) if self.simplify else self.geom
        previous: tuple[float, float] | None = None
        best_core, best_error = self.geom, total - target
        for _ in range(60):
            if not low < d < high:
                d = (low + high) / 2
            near = source
            if piece is not None:
                # The buffer within the piece depends only on the outline within d of it
                x0, y0, x1, y1 = piece.bounds
                near = source.intersection(shapely.box(x0 - 1.1 * d, y0 - 1.1 * d, x1 + 1.1 * d, y1 + 1.1 * d))
            core = near.buffer(-d)
            area = core.area if piece is None else piece.intersection(core).area
            error = area - target
            if abs(error) <= abs(best_error):
                best_core, best_error = core, error
            if abs(error) <= tolerance or high - low <= 1e-12 * self.upper:
                break
            low, high = (d, high) if error > 0 else (low, d)
            # Secant step on the square root of the area, which is close to linear in the width. The first step
            # takes its slope from the grid.
            if previous is None:
                eps = max(0.02 * d, 0.01 * self.upper)
                slope = (grid_area(d + eps) ** 0.5 - grid_area(max(d - eps, 0.0)) ** 0.5) / (
                    d + eps - max(d - eps, 0.0)
                )
            else:
                slope = (area**0.5 - previous[1] ** 0.5) / (d - previous[0])
            previous = (d, area)
            d = d - (area**0.5 - target**0.5) / slope if slope < 0 else low
        return best_core, best_error
