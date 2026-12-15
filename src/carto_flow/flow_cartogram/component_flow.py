"""Component scaling of the flow morph, in the plane.

Each component, a set of polygons such as a landmass, grows or shrinks about its center and moves as a whole, and the flow
is left to move area between the regions within a component.

Classes
-------
ComponentFlow
    Solver input and velocity field of the component scaling for the current geometries.

Functions
---------
component_flow
    The component scaling of a morph, or None when the geometries are one component.
blend_width
    Distance over which the velocity of a component fades away from its land.
component_reach
    Distance over which components affect each other's motion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from ..geo_utils.components import compute_polygon_components
from .density import compute_density_field_from_geometries
from .grid import Grid

__all__ = ["ComponentFlow", "blend_width", "component_flow", "component_reach"]

#: Blend width, as a fraction of ``sqrt(total land area)``, and the smallest width in grid cells.
_BLEND_WIDTH = 0.773 * 0.02
_BLEND_CELLS = 1.5
#: Reach, as a fraction of ``sqrt(total land area)``.
_REACH = 0.163
#: Spacing of the points along the outlines, as a fraction of the blend width.
_SPACING = 1 / 6
#: The velocity of a component is dropped beyond this many blend widths from its outline.
_CUT = 5.0
#: A component other than the nearest one counts less by the ratio of the distances to this power, each distance
#: increased by this fraction of the blend width.
_NEAREST_POWER = 2
_NEAREST_SOFTENING = 0.1


def blend_width(total_area: float, grid: Grid, width: float | None = None) -> float:
    """*width*, by default ``0.773 * 0.02 * sqrt(total_area)``, and at least 1.5 grid cells."""
    if width is None:
        width = _BLEND_WIDTH * float(np.sqrt(total_area))
    return max(width, _BLEND_CELLS * max(grid.dx, grid.dy))


def component_reach(total_area: float) -> float:
    """``0.163 * sqrt(total_area)``."""
    return _REACH * float(np.sqrt(total_area))


def component_flow(
    geometries: list,
    target_areas: NDArray,
    grid: Grid,
    *,
    strength: float = 1.0,
    width: float | None = None,
    reach: float | None = None,
    labels: NDArray | None = None,
) -> ComponentFlow | None:
    """The component scaling of a morph of *geometries*, or None when fewer than two components have an area.

    The components are *labels*, by default those of
    :func:`~carto_flow.geo_utils.components.compute_polygon_components`. *width* and
    *reach* default to :func:`blend_width` and :func:`component_reach` of the total area of the geometries. The other
    parameters are those of :class:`ComponentFlow`.
    """
    if labels is None:
        labels, _ = compute_polygon_components(geometries)
    areas = shapely.area(shapely.get_parts(np.asarray(geometries, dtype=object)))
    component_areas = np.bincount(labels, weights=areas)
    if np.count_nonzero(component_areas) < 2:
        return None
    total = float(areas.sum())
    return ComponentFlow(
        labels,
        target_areas,
        width=blend_width(total, grid, width),
        reach=component_reach(total) if reach is None else reach,
        strength=strength,
        # a line or a point drawn as a polygon stays unscaled, also after the flow has given it an area
        sized=component_areas > 1e-6 * grid.dx * grid.dy,
    )


@dataclass(frozen=True)
class _State:
    """The geometries of one iteration, by polygon and by component."""

    parts: Any  # the polygons of all regions, as the velocity field needs them
    region: NDArray  # per polygon, its region
    part_areas: NDArray
    areas: NDArray  # per region
    share_of_region: NDArray  # per polygon, its fraction of the area of its region
    component_areas: NDArray
    size_change: NDArray  # per component, log(target area / current area)


@dataclass(frozen=True)
class ComponentFlow:
    """Solver input and velocity field of the component scaling.

    The geometries passed to the methods are the regions in their current state, with the same polygons in the same
    order as ``shapely.get_parts`` of the input. A component's target area is the sum over its polygons of the target
    area of the region, divided among the region's polygons in proportion to their current areas.

    The velocity fields are in the units of the solver's field for the same input: their divergence is the logarithmic
    rate of area change.

    Parameters
    ----------
    labels : np.ndarray, shape (n_polygons,)
        Component of each polygon, numbered from 0 without gaps, as returned by
        :func:`~carto_flow.geo_utils.components.compute_polygon_components`.
    target_areas : np.ndarray, shape (n_regions,)
        Target area of each region. Zero is allowed.
    width : float
        Blend width, see :func:`blend_width`.
    reach : float
        Distance over which components affect each other's motion, see :func:`component_reach`.
    strength : float, default 1.0
        Fraction, 0 to 1, of the size change of a component that its scaling carries out. The solver input keeps the
        rest.
    sized : np.ndarray of bool, shape (n_components,), optional
        The components that are scaled, by default all. The flow alone sizes the others, as in the plain morph.
    """

    labels: NDArray
    target_areas: NDArray
    width: float
    reach: float
    strength: float = 1.0
    sized: NDArray | None = None

    def solver_input(self, geometries: Any) -> NDArray:
        """Input of the velocity solver per region, ``target / area / exp(share) - 1``, dimensionless, for a background
        of 0. The share is the size change that the component scaling carries out, ``strength`` times the mean of the
        size changes of the components of the region's polygons, weighted by their areas.
        """
        state = self._state(geometries)
        share = self.strength * np.bincount(
            state.region,
            weights=state.share_of_region * state.size_change[self.labels],
            minlength=len(state.areas),
        )
        return self.target_areas / np.maximum(state.areas, self.tiny_area) * np.exp(-share) - 1.0

    def velocity(self, geometries: Any, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
        """Velocity field ``(vx, vy)`` on the grid: the scaling and the motion of every component, blended.

        A component with center ``c``, size change ``d = log(target area / area)`` and shift ``t`` has the velocity
        ``0.5 * strength * d * (x - c) + t``. It counts fully on the component's own land and with the weight
        ``exp(-(distance / width)**2)`` elsewhere. Where another component is nearer, the weight is multiplied by
        ``((nearest + s) / (distance + s))**2``, with ``s = width / 10``, so that a coast across narrow water moves with
        its own component. The field is the weighted sum, divided by the sum of the weights or by 0.5, whichever is
        larger.
        """
        state = self._state(geometries)
        parts, labels = state.parts, self.labels
        n = len(state.component_areas)
        centroids = shapely.get_coordinates(shapely.centroid(parts))
        centers = (
            np.column_stack([
                np.bincount(labels, weights=state.part_areas * centroids[:, j], minlength=n) for j in (0, 1)
            ])
            / state.component_areas[:, None]
        )
        rates = 0.5 * self.strength * state.size_change
        coasts = _coast_points(parts, labels, n, self.width * _SPACING, self.width * 1e-8)
        shifts = _fit_shifts(coasts, centers, state.component_areas, rates, self.reach, self.width)
        points, part = _outline_points(parts, self.width * _SPACING)
        order = np.argsort(labels[part], kind="stable")
        around = np.split(points[order], np.cumsum(np.bincount(labels[part], minlength=n))[:-1])
        return _blend(parts, state.part_areas, labels, around, rates, centers, shifts, grid, self.width)

    @property
    def tiny_area(self) -> float:
        """Smallest area in a ratio, so that collapsed polygons give finite results."""
        return 1e-12 * self.width**2

    def _state(self, geometries: Any) -> _State:
        regions = np.asarray(geometries, dtype=object)
        parts, region = shapely.get_parts(regions, return_index=True)
        areas = shapely.area(regions)
        part_areas = shapely.area(parts)
        return self._sized_state(parts, region, part_areas, areas, part_areas / np.maximum(areas, 1e-300)[region])

    def _sized_state(
        self, parts: Any, region: NDArray, part_areas: NDArray, areas: NDArray, share_of_region: NDArray
    ) -> _State:
        """The state with the areas of the components and their size changes."""
        n = int(self.labels.max()) + 1
        current = np.maximum(np.bincount(self.labels, weights=part_areas, minlength=n), self.tiny_area)
        target = np.bincount(self.labels, weights=share_of_region * self.target_areas[region], minlength=n)
        # a component without area has no size to change: the flow treats it as in the plain morph
        sized = current > self.tiny_area if self.sized is None else self.sized & (current > self.tiny_area)
        size_change = np.where(sized, np.log(np.maximum(target, self.tiny_area) / current), 0.0)
        return _State(parts, region, part_areas, areas, share_of_region, current, size_change)


def _outline_points(polygons: NDArray, spacing: float) -> tuple[NDArray, NDArray]:
    """Points along every ring of the polygons, evenly spaced, at most *spacing* apart, at least 8 per ring, and the
    polygon of every point.
    """
    rings, polygon_of_ring = shapely.get_rings(polygons, return_index=True)
    xy, ring_of = shapely.get_coordinates(rings, return_index=True)
    step = np.hypot(*np.diff(xy, axis=0).T)
    step[ring_of[1:] != ring_of[:-1]] = 0.0  # the rings lie end to end on one axis of length
    along = np.concatenate([[0.0], np.cumsum(step)])
    size = np.bincount(ring_of, minlength=len(rings))
    first = np.concatenate([[0], np.cumsum(size)])[:-1]
    length = along[first + size - 1] - along[first]
    count = np.maximum(np.ceil(length / spacing).astype(np.int64), 8)
    ring = np.repeat(np.arange(len(rings)), count)
    number = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    at = along[first][ring] + number * (length / count)[ring]
    # the last vertex at or before each position, within its ring
    j = np.minimum(np.searchsorted(along, at, side="right") - 1, (first + size - 2)[ring])
    fraction = (at - along[j]) / np.maximum(along[j + 1] - along[j], 1e-300)
    return xy[j] + (xy[j + 1] - xy[j]) * fraction[:, None], polygon_of_ring[ring]


def _coast_points(parts: NDArray, labels: NDArray, n: int, spacing: float, tolerance: float) -> list[NDArray]:
    """Points at equal distances along the coast of each component: the ring edges that only one polygon has.

    Vertices closer than about *tolerance* are the same vertex. A component without coast gets all its vertices.
    """
    rings, part_of = shapely.get_rings(parts, return_index=True)
    xy, ring_of = shapely.get_coordinates(rings, return_index=True)
    start = np.flatnonzero(ring_of[:-1] == ring_of[1:])  # the first vertex of every edge
    start = start[_unshared(xy, start, start + 1, tolerance)]
    component = labels[part_of[ring_of[start]]]
    coasts = []
    for k in range(n):
        first = start[component == k]
        if np.hypot(*(xy[first + 1] - xy[first]).T).sum() > 0:
            coasts.append(_along_edges(xy[first], xy[first + 1], spacing))
        else:
            coasts.append(shapely.get_coordinates(parts[labels == k]))
    return coasts


def _unshared(points: NDArray, start: NDArray, end: NDArray, tolerance: float) -> NDArray:
    """Which of the edges between ``points[start]`` and ``points[end]`` occur only once. Points closer than about
    *tolerance* are the same point.
    """
    rounded = np.round(points / tolerance)
    order = np.lexsort(rounded.T)
    new = np.concatenate([[False], (rounded[order[1:]] != rounded[order[:-1]]).any(axis=1)])
    vertex = np.empty(len(points), np.int64)
    vertex[order] = np.cumsum(new)
    a, b = vertex[start], vertex[end]
    _, edge, times = np.unique(
        np.minimum(a, b) * len(points) + np.maximum(a, b), return_inverse=True, return_counts=True
    )
    return times[edge] == 1


def _along_edges(a: NDArray, b: NDArray, spacing: float, at_least: int = 8) -> NDArray:
    """Points at equal distances along the straight edges from *a* to *b*, at most *spacing* apart."""
    length = np.linalg.norm(b - a, axis=1)
    total = length.sum()
    count = max(int(np.ceil(total / spacing)), at_least)
    at = (np.arange(count) + 0.5) * total / count
    end = np.cumsum(length)
    j = np.minimum(np.searchsorted(end, at), len(end) - 1)
    fraction = 1 - (end[j] - at) / np.maximum(length[j], 1e-300)
    return a[j] + (b[j] - a[j]) * fraction[:, None]


def _fit_shifts(
    coasts: list[NDArray],
    centers: NDArray,
    areas: NDArray,
    rates: NDArray,
    reach: float,
    width: float,
) -> NDArray:
    """One shift per component, from one linear least-squares problem.

    Between a coast point ``q`` of component a and the nearest coast point ``p`` of component b the water should stretch
    at the area-weighted mean rate ``r`` of the two, ``v_b(p) - v_a(q) = r (p - q)``. The misfit counts per unit of gap,
    fades with ``exp(-(gap / reach)**2)``, and weighs small components less against large ones. Each component is also
    held in place, as strongly as a coast one reach away would hold it.
    """
    n = len(coasts)
    trees = [cKDTree(x) for x in coasts]
    low, high = np.array([x.min(0) for x in coasts]), np.array([x.max(0) for x in coasts])
    matrix, rhs = np.zeros((n, n)), np.zeros((n, 2))
    for a in range(n):
        for b in range(n):
            apart = np.maximum(0, np.maximum(low[a] - high[b], low[b] - high[a]))
            if a == b or np.linalg.norm(apart) > 3 * reach:
                continue
            gap, nearest = trees[b].query(coasts[a], distance_upper_bound=3 * reach)
            hit = np.isfinite(gap)
            if not hit.any():
                continue
            q, p, gap = coasts[a][hit], coasts[b][nearest[hit]], gap[hit]
            weight = np.exp(-((gap / reach) ** 2)) / (gap + width) ** 2 / len(coasts[a])
            weight *= areas[a] * areas[b] / (areas[a] + areas[b])
            rate = (areas[a] * rates[a] + areas[b] * rates[b]) / (areas[a] + areas[b])
            misfit = rates[b] * (p - centers[b]) - rates[a] * (q - centers[a]) - rate * (p - q)
            total, weighted = weight.sum(), (weight[:, None] * misfit).sum(0)
            matrix[a, a] += total
            matrix[b, b] += total
            matrix[a, b] -= total
            matrix[b, a] -= total
            rhs[b] -= weighted
            rhs[a] += weighted
    diagonal = np.diag_indices(n)
    matrix[diagonal] += areas * np.exp(-1) / (reach + width) ** 2
    matrix[diagonal] += 1e-9 * max(np.trace(matrix) / n, 1e-300)  # a component collapsed to nothing has no equations
    return np.linalg.solve(matrix, rhs)


def _blend(
    parts: NDArray,
    part_areas: NDArray,
    labels: NDArray,
    points: list[NDArray],
    rates: NDArray,
    centers: NDArray,
    shifts: NDArray,
    grid: Grid,
    width: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted sum of the velocities ``rate (x - center) + shift`` of the components on the grid."""
    shape = grid.X.shape
    x, y = grid.x_coords, grid.y_coords
    reach = _CUT * width
    # Components do not touch, so two rasterizations give every land cell its component.
    cover = compute_density_field_from_geometries(list(parts), part_areas, grid, 0.0)
    number = compute_density_field_from_geometries(list(parts), (labels + 1) * part_areas, grid, 0.0)
    land = np.where(cover > 0.5, np.rint(number / np.maximum(cover, 1e-9)), 0).astype(int)
    vx, vy, total = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    nearest = np.full(shape, np.inf)  # distance to the land of the nearest component
    fields = []
    component_areas = np.bincount(labels, weights=part_areas, minlength=len(points))
    for k, outline in enumerate(points):
        if not component_areas[k] > 0:  # collapsed to a point: nothing to move, and no hold on the land around it
            continue
        lower, upper = outline.min(0) - reach, outline.max(0) + reach
        i0, i1 = np.searchsorted(x, [lower[0], upper[0]])
        j0, j1 = np.searchsorted(y, [lower[1], upper[1]])
        if i1 <= i0 or j1 <= j0:
            continue
        window = (slice(j0, j1), slice(i0, i1))
        own = land[window] == k + 1
        weight = own.astype(float)
        # only the cells near a cell with an outline point can be within reach
        seen = np.zeros(own.shape, bool)
        column = np.clip(np.rint((outline[:, 0] - x[i0]) / grid.dx).astype(int), 0, i1 - i0 - 1)
        row = np.clip(np.rint((outline[:, 1] - y[j0]) / grid.dy).astype(int), 0, j1 - j0 - 1)
        seen[row, column] = True
        near = maximum_filter(seen, size=(2 * int(reach / grid.dy) + 5, 2 * int(reach / grid.dx) + 5))
        jj, ii = np.nonzero(~own & near)
        distance = cKDTree(outline).query(np.column_stack([x[i0 + ii], y[j0 + jj]]), distance_upper_bound=reach)[0]
        weight[jj, ii] = np.where(distance < reach, np.exp(-((distance / width) ** 2)), 0.0)
        away = np.where(own, 0.0, np.inf)
        away[jj, ii] = distance  # infinite beyond the reach
        nearest[window] = np.minimum(nearest[window], away)
        fields.append((k, window, (i0, i1, j0, j1), weight, away))
    soft = _NEAREST_SOFTENING * width
    for k, window, (i0, i1, j0, j1), weight, away in fields:
        weight *= ((np.minimum(nearest[window], reach) + soft) / (np.minimum(away, reach) + soft)) ** _NEAREST_POWER
        vx[window] += weight * (rates[k] * (x[i0:i1][None, :] - centers[k, 0]) + shifts[k, 0])
        vy[window] += weight * (rates[k] * (y[j0:j1][:, None] - centers[k, 1]) + shifts[k, 1])
        total[window] += weight
    total = np.maximum(total, 0.5)
    return vx / total, vy / total
