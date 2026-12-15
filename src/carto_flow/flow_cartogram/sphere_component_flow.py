"""
Component scaling of the flow morph, on the sphere.

As :mod:`.component_flow` does in the plane, each component, a set of polygons such as a landmass, grows or shrinks about
its center and moves as a whole. A component's center is a direction from the center of the earth, it grows along the
great circles through that center, stretching equally in all directions, and it moves by a rotation of the sphere. The
regions are the rings of a :class:`~carto_flow.flow_cartogram.sphere_rings.SphereRings`, and the velocity field is
``(east, north)`` in meters on the longitude-latitude grid of the sphere.

Classes
-------
SphereComponentFlow
    Solver input and velocity field of the component scaling for the current rings.

Functions
---------
sphere_component_flow
    The component scaling of a morph on the sphere, or None when the regions are one component.
sphere_polygon_components
    The components of the polygons of a set of rings.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ..geo_utils.components import compute_polygon_components
from .component_flow import (
    _CUT,
    _NEAREST_POWER,
    _NEAREST_SOFTENING,
    _SPACING,
    ComponentFlow,
    _along_edges,
    _State,
    _unshared,
    blend_width,
    component_reach,
)
from .grid import Grid
from .sphere import RADIUS
from .sphere_rings import SphereRings, _unit

__all__ = ["SphereComponentFlow", "carry_components", "sphere_component_flow", "sphere_polygon_components"]

#: The smallest mean cosine of the angle from the center that the growth of a component is corrected for.
_MIN_MEAN_COSINE = 0.5


def sphere_polygon_components(rings: SphereRings) -> NDArray:
    """Component of every polygon of *rings*, numbered as by ``rings.ring_polygon``, by the rules of
    :func:`~carto_flow.geo_utils.components.compute_polygon_components`.
    """
    # a polygon around a pole can be several pieces in the plane
    pieces, owner = shapely.get_parts(np.asarray(rings.polygons(), dtype=object), return_index=True)
    region_of_polygon = np.repeat(np.arange(len(rings.geom_off) - 1), np.diff(rings.geom_off))
    regions = [shapely.multipolygons(pieces[region_of_polygon[owner] == g]) for g in range(len(rings.geom_off) - 1)]
    labels = compute_polygon_components(regions, sphere_radius=RADIUS)[0]
    first = np.unique(owner, return_index=True)[1]
    return np.unique(labels[first], return_inverse=True)[1]


def carry_components(labels: NDArray, before: SphereRings, after: SphereRings) -> NDArray:
    """The components of the polygons of *after*, the regions of *before* in a later state, from those of *before*.

    The polygons of a region correspond one to one in order. The geometry of a morph result can split a polygon or drop
    a collapsed one: a region with another number of polygons takes, for each of them, the component of its polygon in
    *before* whose center is nearest.
    """
    count, new_count = np.diff(before.geom_off), np.diff(after.geom_off)
    region = np.repeat(np.arange(len(count)), count)
    out = np.empty(after.geom_off[-1], dtype=labels.dtype)
    same = count == new_count
    out[np.repeat(same, new_count)] = labels[same[region]]
    if not same.all():
        old = _unit_rows(before.unit_vectors(before.ring_polygon, len(labels)) + 1e-300)
        new = _unit_rows(after.unit_vectors(after.ring_polygon, len(out)) + 1e-300)
        for g in np.flatnonzero(~same):
            mine = slice(before.geom_off[g], before.geom_off[g + 1])
            theirs = slice(after.geom_off[g], after.geom_off[g + 1])
            out[theirs] = labels[mine][np.argmax(new[theirs] @ old[mine].T, axis=1)]
    return out


def sphere_component_flow(
    rings: SphereRings,
    target_areas: NDArray,
    grid: Grid,
    *,
    strength: float = 1.0,
    width: float | None = None,
    reach: float | None = None,
    labels: NDArray | None = None,
) -> SphereComponentFlow | None:
    """The component scaling of a morph of *rings* on the sphere, or None when fewer than two components have an area.

    The parameters are those of :func:`~carto_flow.flow_cartogram.component_flow.component_flow`, with areas and lengths
    on the sphere. *labels* has one entry per polygon of the rings, by default :func:`sphere_polygon_components`.
    """
    if labels is None:
        labels = sphere_polygon_components(rings)
    areas = np.maximum(rings.unit_areas(rings.ring_polygon, len(labels)), 0.0)
    component_areas = np.bincount(labels, weights=areas)
    if np.count_nonzero(component_areas) < 2:
        return None
    total = float(areas.sum())
    return SphereComponentFlow(
        labels,
        target_areas,
        width=blend_width(total, grid, width),
        reach=component_reach(total) if reach is None else reach,
        strength=strength,
        sized=component_areas > 1e-6 * grid.dx * grid.dy,
    )


@dataclass(frozen=True)
class SphereComponentFlow(ComponentFlow):
    """Solver input and velocity field of the component scaling on the sphere.

    The methods take the regions as :class:`~carto_flow.flow_cartogram.sphere_rings.SphereRings` in their current state.
    The parameters are those of :class:`~carto_flow.flow_cartogram.component_flow.ComponentFlow`; *labels* has one
    entry per polygon of the rings, and areas and lengths are on the sphere.
    """

    def _state(self, rings: SphereRings) -> _State:
        areas = rings.compute_areas()
        region = np.repeat(np.arange(len(areas)), np.diff(rings.geom_off))
        part_areas = np.maximum(rings.unit_areas(rings.ring_polygon, len(region)), 0.0)
        share_of_region = part_areas / np.maximum(np.bincount(region, part_areas, len(areas)), 1e-300)[region]
        return self._sized_state(rings, region, part_areas, areas, share_of_region)

    def velocity(self, rings: SphereRings, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
        """Velocity field ``(east, north)`` at the cell centers: the scaling and the motion of every component, blended.

        A component with center ``c``, size change ``d = log(target area / area)`` and rotation ``w`` has, at the angle
        ``t`` from its center, the velocity ``0.5 * strength * d / m * R sin(t)`` away from the center, plus
        ``R w x q``. ``m`` is the mean of ``cos(t)`` over the component's area, so that its area changes at the rate
        ``strength * d``. The components are blended as in
        :meth:`~carto_flow.flow_cartogram.component_flow.ComponentFlow.velocity`, with great-circle distances.
        """
        state = self._state(rings)
        n = len(state.component_areas)
        centers, rates = self._growth(rings, state)
        outlines, coasts = _outlines_and_coasts(rings, self.labels, n, self.width * _SPACING)
        rotations = _fit_rotations(coasts, centers, state.component_areas, rates, self.reach, self.width)
        return _blend(rings, self.labels, state.part_areas, outlines, centers, rates, rotations, grid, self.width)

    def _growth(self, rings: SphereRings, state: _State) -> tuple[NDArray, NDArray]:
        """Center of every component, a unit vector, and the rate at which it grows from there."""
        n = len(state.component_areas)
        vectors = rings.unit_vectors(rings.ring_polygon, len(self.labels))
        total = np.column_stack([np.bincount(self.labels, vectors[:, j], n) for j in range(3)])
        steradians = np.bincount(self.labels, state.part_areas, n) / RADIUS**2
        length = np.linalg.norm(total, axis=1)
        has_center = length > 1e-9 * np.maximum(steradians, 1e-300)  # none if it surrounds the earth evenly
        centers = np.where(has_center[:, None], total / np.maximum(length, 1e-300)[:, None], [0.0, 0.0, 1.0])
        mean_cosine = np.einsum("ij,ij->i", total, centers) / np.maximum(steradians, 1e-300)
        rates = 0.5 * self.strength * state.size_change / np.maximum(mean_cosine, _MIN_MEAN_COSINE)
        return centers, np.where(has_center, rates, 0.0)


def _outlines_and_coasts(
    rings: SphereRings, labels: NDArray, n: int, spacing: float
) -> tuple[list[NDArray], list[NDArray]]:
    """Unit vectors along all rings of each component and along its coast, the edges that only one polygon has, at most
    *spacing* apart.
    """
    points = _unit(rings.coords)
    count = np.diff(rings.ring_off)
    start = np.arange(len(points))
    end = start + 1
    end[rings.ring_off[1:] - 1] = rings.ring_off[:-1]  # the rings are not closed: the last edge returns to the first
    component = labels[np.repeat(rings.ring_polygon, count)]
    coast = _unshared(points * RADIUS, start, end, spacing * 1e-7)
    step = spacing / RADIUS
    outlines: list[NDArray] = []
    coasts: list[NDArray] = []
    for k in range(n):
        mine = component == k
        if not mine.any():
            outlines.append(np.zeros((0, 3)))
            coasts.append(np.zeros((0, 3)))
            continue
        outline = _unit_rows(_along_edges(points[start[mine]], points[end[mine]], step))
        edges = mine & coast
        along = np.linalg.norm(points[end[edges]] - points[start[edges]], axis=1).sum() > 0
        coasts.append(_unit_rows(_along_edges(points[start[edges]], points[end[edges]], step)) if along else outline)
        outlines.append(outline)
    return outlines, coasts


def _unit_rows(points: NDArray) -> NDArray:
    return points / np.linalg.norm(points, axis=1)[:, None]


def _chord(arc: float) -> float:
    """Straight distance between two points of the unit sphere that are *arc* meters apart on the earth."""
    return 2.0 * np.sin(min(arc / RADIUS, np.pi) / 2.0)


def _arc(chord: NDArray) -> NDArray:
    """The inverse of :func:`_chord`."""
    return 2.0 * RADIUS * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))


def _products(weight: NDArray, u: NDArray, v: NDArray) -> NDArray:
    """The sum of ``weight M(u)' M(v)`` over the rows, with ``M(u) w = w x u``: ``trace(S) I - S`` with
    ``S = sum of weight v u'``.
    """
    s = (weight[:, None] * v).T @ u
    return np.trace(s) * np.eye(3) - s


def _cross_sum(weight: NDArray, u: NDArray, v: NDArray) -> NDArray:
    """The sum of ``weight u x v`` over the rows."""
    s = (weight[:, None] * u).T @ v
    return np.array([s[1, 2] - s[2, 1], s[2, 0] - s[0, 2], s[0, 1] - s[1, 0]])


def _scaling(points: NDArray, center: NDArray, rate: float) -> NDArray:
    """Velocity ``rate R sin(t)`` away from *center* at unit vectors *points*, ``t`` their angle from it."""
    return RADIUS * rate * ((points @ center)[:, None] * points - center)


def _fit_rotations(
    coasts: list[NDArray],
    centers: NDArray,
    areas: NDArray,
    rates: NDArray,
    reach: float,
    width: float,
) -> NDArray:
    """One rotation per component, from one linear least-squares problem.

    The problem is that of :func:`~carto_flow.flow_cartogram.component_flow._fit_shifts`, with a rotation of the sphere
    in place of a shift. A rotation about a component's own center, a spin, is suppressed.
    """
    n = len(coasts)
    present = [len(x) > 0 for x in coasts]
    trees = [cKDTree(x) if ok else None for x, ok in zip(coasts, present, strict=True)]
    low = np.array([x.min(0) if ok else np.full(3, np.inf) for x, ok in zip(coasts, present, strict=True)])
    high = np.array([x.max(0) if ok else np.full(3, -np.inf) for x, ok in zip(coasts, present, strict=True)])
    matrix, rhs = np.zeros((3 * n, 3 * n)), np.zeros(3 * n)
    limit = _chord(3 * reach)
    for a in range(n):
        for b in range(n):
            if a == b or not (present[a] and present[b]):
                continue
            if np.linalg.norm(np.maximum(0, np.maximum(low[a] - high[b], low[b] - high[a]))) > limit:
                continue
            near = coasts[a]
            distance, nearest = trees[b].query(near, distance_upper_bound=limit)  # type: ignore[union-attr]
            hit = np.isfinite(distance)
            if not hit.any():
                continue
            q, p, gap = near[hit], coasts[b][nearest[hit]], _arc(distance[hit])
            weight = np.exp(-((gap / reach) ** 2)) / (gap + width) ** 2 / len(coasts[a])
            weight *= areas[a] * areas[b] / (areas[a] + areas[b])
            rate = (areas[a] * rates[a] + areas[b] * rates[b]) / (areas[a] + areas[b])
            misfit = _scaling(p, centers[b], rates[b]) - _scaling(q, centers[a], rates[a]) - RADIUS * rate * (p - q)
            # the derivative of the misfit with respect to the rotation of a is -R M(q), of b R M(p)
            rows_a, rows_b = slice(3 * a, 3 * a + 3), slice(3 * b, 3 * b + 3)
            rhs[rows_a] += RADIUS * _cross_sum(weight, q, misfit)
            rhs[rows_b] -= RADIUS * _cross_sum(weight, p, misfit)
            mixed = -(RADIUS**2) * _products(weight, q, p)
            matrix[rows_a, rows_a] += RADIUS**2 * _products(weight, q, q)
            matrix[rows_b, rows_b] += RADIUS**2 * _products(weight, p, p)
            matrix[rows_a, rows_b] += mixed
            matrix[rows_b, rows_a] += mixed.T
    for k in range(n):
        block = slice(3 * k, 3 * k + 3)
        if present[k]:
            turn = RADIUS**2 * _products(np.ones(len(coasts[k])), coasts[k], coasts[k])
            hold = areas[k] * np.exp(-1) / (reach + width) ** 2 / len(coasts[k]) * turn
            spin = 10 * max(np.trace(matrix[block, block]), np.trace(hold)) * np.outer(centers[k], centers[k])
            matrix[block, block] += hold + spin
    # a component collapsed to nothing has no equations
    matrix[np.diag_indices(3 * n)] += 1e-9 * max(np.trace(matrix) / (3 * n), 1e-300)
    return np.linalg.solve(matrix, rhs).reshape(n, 3)


#: Cells per side of the blocks that are tested before their cells.
_BLOCK = 8


@dataclass(frozen=True)
class _Cells:
    """The cell centers of a grid as unit vectors, and blocks of neighboring cells."""

    nodes: NDArray  # (ny * nx, 3)
    east: NDArray  # unit vector toward east at every cell, (ny * nx, 3)
    north: NDArray
    blocks: NDArray  # the cells of every block, padded with -1
    centers: NDArray  # of every block
    radius: float  # the largest distance, on the unit sphere, of a cell from the center of its block


@lru_cache(maxsize=2)
def _cells(nx: int, ny: int) -> _Cells:
    lon = -np.pi + (np.arange(nx) + 0.5) * 2 * np.pi / nx
    lat = -np.pi / 2 + (np.arange(ny) + 0.5) * np.pi / ny
    lo, la = (x.ravel() for x in np.meshgrid(lon, lat))
    nodes = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    east = np.column_stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)])
    north = np.column_stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    across, down = -(-nx // _BLOCK), -(-ny // _BLOCK)
    j, i = np.meshgrid(np.arange(down * _BLOCK), np.arange(across * _BLOCK), indexing="ij")
    table = np.where((j < ny) & (i < nx), j * nx + i, -1)
    blocks = table.reshape(down, _BLOCK, across, _BLOCK).swapaxes(1, 2).reshape(down * across, _BLOCK * _BLOCK)
    inside = blocks >= 0
    members = np.where(inside[:, :, None], nodes[blocks], 0.0)
    centers = _unit_rows(members.sum(1))
    radius = np.where(inside, np.linalg.norm(members - centers[:, None, :], axis=2), 0.0).max()
    return _Cells(nodes, east, north, blocks, centers, float(radius))


def _blend(
    rings: SphereRings,
    labels: NDArray,
    part_areas: NDArray,
    outlines: list[NDArray],
    centers: NDArray,
    rates: NDArray,
    rotations: NDArray,
    grid: Grid,
    width: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted sum of the velocities of the components at the cell centers, as ``(east, north)``."""
    ny, nx = grid.sy, grid.sx
    cells = _cells(nx, ny)
    nodes = cells.nodes
    polygon = rings.polygon_cells(grid).ravel()
    land = np.where(polygon >= 0, labels[np.maximum(polygon, 0)], -1)
    order = np.argsort(land, kind="stable")  # the cells by the component they are land of
    ends = np.searchsorted(land[order], np.arange(len(outlines) + 1))
    reach = _CUT * width
    limit = _chord(reach)
    nearest = np.full(nx * ny, np.inf)  # distance to the land of the nearest component
    component_areas = np.bincount(labels, weights=part_areas, minlength=len(outlines))
    fields = []
    for k, outline in enumerate(outlines):
        if not component_areas[k] > 0:  # collapsed to a point: nothing to move, and no hold on the land around it
            continue
        tree = cKDTree(outline)
        # the blocks in the box around the outline, of them those near enough, then their cells
        lower, upper = outline.min(0) - limit - cells.radius, outline.max(0) + limit + cells.radius
        near = np.flatnonzero(((cells.centers >= lower) & (cells.centers <= upper)).all(1))
        far = tree.query(cells.centers[near], distance_upper_bound=limit + cells.radius)[0]
        at = cells.blocks[near[np.isfinite(far)]].ravel()
        at = at[at >= 0]
        at = at[land[at] != k]
        distance = _arc(tree.query(nodes[at], distance_upper_bound=limit)[0])
        close = distance < reach  # no neighbor within the limit gives the largest distance, far beyond the reach
        own = order[ends[k] : ends[k + 1]]
        index = np.concatenate([own, at[close]])
        away = np.concatenate([np.zeros(len(own)), distance[close]])
        nearest[index] = np.minimum(nearest[index], away)
        fields.append((k, index, away))
    soft = _NEAREST_SOFTENING * width
    velocity, total = np.zeros((nx * ny, 3)), np.zeros(nx * ny)
    for k, index, away in fields:
        weight = np.exp(-((away / width) ** 2))  # 1 on the component's own land
        weight *= ((np.minimum(nearest[index], reach) + soft) / (away + soft)) ** _NEAREST_POWER
        points = nodes[index]
        own_velocity = _scaling(points, centers[k], rates[k]) + RADIUS * np.cross(rotations[k], points)
        velocity[index] += weight[:, None] * own_velocity
        total[index] += weight
    velocity /= np.maximum(total, 0.5)[:, None]
    east = (velocity * cells.east).sum(1)
    north = (velocity * cells.north).sum(1)
    return east.reshape(ny, nx), north.reshape(ny, nx)
