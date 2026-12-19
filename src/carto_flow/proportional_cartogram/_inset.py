"""The width of the band that leaves a given area inside an outline."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import shapely
from scipy.ndimage import distance_transform_edt
from shapely import affinity
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient

_CELLS = 150  # grid cells along the longer side of the bounding box


def _incircle_center(geom: BaseGeometry) -> np.ndarray | None:
    """
    Internal: The center of the circle that touches every side of *geom*, if it is a convex polygon that has one.

    Regular polygons, and so circles given as polygons, have such a circle. An inward buffer of such a polygon is
    a copy of it scaled about that center.
    """
    if geom.geom_type != "Polygon" or geom.interiors:
        return None
    origin = np.array(geom.centroid.coords[0])
    points = shapely.get_coordinates(orient(geom, 1.0).exterior) - origin
    sides = np.diff(points, axis=0)
    length = np.hypot(*sides.T)
    keep = length > 1e-9 * length.max()
    points, sides, length = points[:-1][keep], sides[keep], length[keep]
    ahead = np.roll(sides, -1, axis=0)
    turn = np.arctan2(sides[:, 0] * ahead[:, 1] - sides[:, 1] * ahead[:, 0], np.sum(sides * ahead, axis=1))
    # convex, and going around once
    if np.any(turn < -1e-9) or not np.isclose(turn.sum(), 2 * np.pi):
        return None
    # the center c and the radius r satisfy normal . c + r = offset for every side, with outward unit normals
    normals = np.column_stack([sides[:, 1], -sides[:, 0]]) / length[:, None]
    offsets = np.sum(normals * points, axis=1)
    system = np.column_stack([normals, np.ones(len(normals))])
    solution = np.linalg.lstsq(system, offsets, rcond=None)[0]
    if not np.all(np.abs(system @ solution - offsets) <= 1e-9 * solution[2]):
        return None
    return origin + solution[:2]


_UNTESTED: Any = object()


class _Inset:
    """
    Internal: Find the inward buffer of a geometry that has a given area.

    Where the geometry has a circle that touches every side (see :func:`_incircle_center`), the buffer is a scaled
    copy. Otherwise: an inward buffer by ``d`` keeps the points farther than ``d`` from the outline. The distances
    of the points of a grid over the geometry therefore give the width for any area without buffering. ``buffer``
    corrects that estimate. The grid is computed once and serves every search on the same geometry.
    """

    def __init__(self, geom: BaseGeometry, simplify: float = 0.0, center: np.ndarray | None = _UNTESTED) -> None:
        """
        With *simplify*, a length, the outline is simplified by at most that before it is buffered, and by at most a
        fifth of the width, which makes the buffer much faster on detailed outlines. *center* is the result of
        :func:`_incircle_center` for *geom*, for a caller that has it already.
        """
        self.geom = geom
        self.simplify = simplify
        self.center = _incircle_center(geom) if center is _UNTESTED else center
        x0, y0, x1, y1 = geom.bounds
        # A buffer by half the shorter side of the bounding box leaves nothing
        self.upper = min(x1 - x0, y1 - y0) / 2

    @functools.cached_property
    def _grid(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The grid points inside the geometry and their distances to the outline."""
        x0, y0, x1, y1 = self.geom.bounds
        step = max(x1 - x0, y1 - y0) / _CELLS
        x, y = np.meshgrid(np.arange(x0 - step, x1 + 2 * step, step), np.arange(y0 - step, y1 + 2 * step, step))
        inside = shapely.contains_xy(self.geom, x, y)
        distances = np.maximum(distance_transform_edt(inside)[inside] - 0.5, 0.0) * step
        return x[inside], y[inside], distances

    def core(self, target: float, tolerance: float, piece: BaseGeometry | None = None) -> tuple[BaseGeometry, float]:
        """
        Return the inward buffer whose area is *target*, and the difference of the area from *target*.

        With *piece*, a part of the geometry, the area is that of the buffer within *piece*, and the returned buffer
        is only right there. The search stops once the difference is at most *tolerance*, and otherwise returns the
        closest buffer found.
        """
        if self.center is not None and (piece is None or piece is self.geom):
            factor = float(np.sqrt(target / self.geom.area))
            core = affinity.scale(self.geom, factor, factor, origin=tuple(self.center))
            return core, core.area - target
        total = self.geom.area if piece is None else piece.area
        x, y, distances = self._grid
        keep = slice(None) if piece is None else shapely.contains_xy(piece, x, y)
        ordered = np.sort(distances[keep])

        def grid_area(d: float) -> float:
            return total * (len(ordered) - np.searchsorted(ordered, d)) / max(len(ordered), 1)

        estimate = float(np.quantile(ordered, 1 - target / total)) if len(ordered) else self.upper / 2
        if self.simplify:
            detail = min(self.simplify, estimate / 5)
            source = self.geom.simplify(detail)
            core, error, width = self._search(source, target, tolerance, piece, estimate, grid_area)
            # A ring not much wider than the detail that was removed needs the full outline
            if abs(error) <= tolerance and width >= 2 * detail:
                return core, error
        core, error, _ = self._search(self.geom, target, tolerance, piece, estimate, grid_area)
        return core, error

    def _search(
        self,
        source: BaseGeometry,
        target: float,
        tolerance: float,
        piece: BaseGeometry | None,
        estimate: float,
        grid_area: Callable[[float], float],
    ) -> tuple[BaseGeometry, float, float]:
        """Internal: Correct the *estimate* of the width by buffering *source*. Also returns the width."""
        total = self.geom.area if piece is None else piece.area
        low, high = 0.0, self.upper
        d = estimate
        previous: tuple[float, float] | None = None
        best_core, best_error, best_width = self.geom, total - target, 0.0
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
                best_core, best_error, best_width = core, error, d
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
        return best_core, best_error, best_width
