"""The regions of a morph in the plane, on the internal map (:mod:`carto_flow._map`).

The state of the morph is the positions of the points of a map: a point that neighbors share is moved once. Areas,
density and the repair of crossings run along the rings in the layout of the input, so the polygons of every state have
the vertices of the input, one for one, plus those that a validity method adds.

Classes
-------
PlaneRegions
    The map of a morph and the current positions of its points.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from .._map import Map, read_polygons
from .._map.layout import Layout
from ..geo_utils.geometry import _compute_complex_polygon_areas_serial
from .density import compute_density_field_from_geometries, exact_density_of_rings
from .displacement import displace_coords_numba
from .grid import Grid
from .validity import InsertionRound, RemovalRound

__all__ = ["PlaneRegions", "VertexSet"]


@dataclass(frozen=True, eq=False)
class VertexSet:
    """The vertices of the rings of a map and the marks of its points, as :class:`~carto_flow._map.map.Map` has them."""

    layout: Layout
    added_from: NDArray[np.int64]
    added_to: NDArray[np.int64]
    added_at: NDArray[np.float64]


@njit(cache=True)
def _areas(xy, ring_offsets, outline, geom_rings):
    """Area of every region with the arithmetic of ``shapely.area``, to the last bit: the terms of a ring are taken about
    its first vertex and added in order, and a region is its outlines less its holes.
    """
    areas = np.zeros(len(geom_rings) - 1)
    for g in range(len(geom_rings) - 1):
        area = polygon = 0.0
        for r in range(geom_rings[g], geom_rings[g + 1]):
            start, end = ring_offsets[r], ring_offsets[r + 1]
            total = 0.0
            for i in range(start + 1, end - 1):
                total += (xy[i, 0] - xy[start, 0]) * (xy[i - 1, 1] - xy[i + 1, 1])
            ring = abs(total / 2.0) if end - start > 2 else 0.0
            if outline[r]:  # the next polygon
                area += polygon
                polygon = ring
            else:
                polygon -= ring
        areas[g] = area + polygon
    return areas


class PlaneRegions:
    """The regions of a morph in the plane.

    Parameters
    ----------
    geometries : sequence of Polygon or MultiPolygon
        The regions at the start of the morph.

    Attributes
    ----------
    points : numpy.ndarray
        Current positions of the points of the map. After :attr:`coords` is assigned, they are taken from it when
        they are read.
    vertex_set : VertexSet
        The vertices of the rings, which only a validity method changes.
    """

    def __init__(self, geometries: Sequence[Any]) -> None:
        map_ = read_polygons(geometries)
        if map_.layout is None:  # a map read from polygons has one
            raise RuntimeError("the map has no layout")
        self._read = map_
        self._points: NDArray[np.float64] | None = map_.points
        self._set_vertex_set(VertexSet(map_.layout, map_.added_from, map_.added_to, map_.added_at))

    def _set_vertex_set(self, vertex_set: VertexSet) -> None:
        self.vertex_set = vertex_set
        layout = vertex_set.layout
        ring = np.arange(len(layout.ring_offsets) - 1)
        outline = np.zeros(len(ring), dtype=bool)
        outline[layout.polygon_offsets[:-1][np.diff(layout.polygon_offsets) > 0]] = True
        # [region, +1 for an outline and -1 for a hole, start, size] of every ring, as the area kernel takes it
        self._ring_info = np.column_stack([
            layout.polygon_region[layout.ring_polygon],
            np.where(outline, 1, -1),
            layout.ring_offsets[:-1],
            np.diff(layout.ring_offsets),
        ]).astype(np.int32)
        self._outline = outline
        self._geom_rings = layout.polygon_offsets[layout.region_offsets]
        self._coords: NDArray[np.float64] | None = None
        self.invalidate_cache()

    @property
    def layout(self) -> Layout:
        """The vertices of the rings, in the order of the input."""
        return self.vertex_set.layout

    @property
    def map(self) -> Map:
        """The map of the regions at the current positions, built on request."""
        vertex_set = self.vertex_set
        ring_vertices, ring_offsets = vertex_set.layout.rings()
        return replace(
            self._read,
            points=self.points,
            ring_vertices=ring_vertices,
            ring_offsets=ring_offsets,
            added_from=vertex_set.added_from,
            added_to=vertex_set.added_to,
            added_at=vertex_set.added_at,
            layout=vertex_set.layout,
        )

    @property
    def points(self) -> NDArray[np.float64]:
        """Current positions of the points of the map."""
        if self._points is None:
            points = np.empty((len(self.vertex_set.added_from), 2))
            points[self.layout.vertex] = self.coords
            self._points = points
        return self._points

    @points.setter
    def points(self, value: NDArray) -> None:
        self._points = value
        self._coords = None
        self.invalidate_cache()

    @property
    def ring_offsets(self) -> NDArray[np.int64]:
        """Start of every ring in :attr:`coords`, and the number of vertices."""
        return self.layout.ring_offsets

    @property
    def coords(self) -> NDArray[np.float64]:
        """Positions of the vertices of the rings, one per vertex of the layout, shape ``(n_vertices, 2)``."""
        if self._coords is None:
            self._coords = np.take(self.points, self.layout.vertex, axis=0)
        return self._coords

    @coords.setter
    def coords(self, value: NDArray) -> None:
        # the points are read from the vertices when needed: not after every step of a mesh
        self._coords = value
        self._points = None
        self.invalidate_cache()

    def displace(self, grid: Grid, vx: NDArray, vy: NDArray, dt: float) -> None:
        """Move the points one step of length *dt* with the velocity field."""
        self.points = displace_coords_numba(
            self.points, grid.x_coords, grid.y_coords, vx, vy, dt, grid.dx, grid.dy, use_parallel=False
        )

    def invalidate_cache(self) -> None:
        """Forget the areas and polygons of the last positions."""
        self._areas: NDArray[np.float64] | None = None
        self._geometries: list[Any] | None = None

    def compute_areas(self, use_parallel: bool = False) -> NDArray[np.float64]:
        """Area of every region: its outlines less its holes. The computation is serial in either case."""
        if self._areas is None:
            areas = _compute_complex_polygon_areas_serial(self.coords, self._ring_info)
            self._areas = np.zeros(self._read.n_regions)
            self._areas[: len(areas)] = areas
        return self._areas

    def density_areas(self) -> NDArray[np.float64]:
        """Area of every region as ``shapely.area`` computes it, which the density is defined with.

        :meth:`compute_areas`, which the errors use, differs from it by rounding.
        """
        return _areas(self.coords, self.ring_offsets, self._outline, self._geom_rings)

    def geometries(self) -> list[Any]:
        """The regions as polygons, one per region."""
        if self._geometries is None:
            self._geometries = list(self.layout.polygons(self.coords))
        return list(self._geometries)

    def density(
        self,
        values: NDArray,
        mean_density: float,
        grid: Grid,
        rasterization: str = "exact",
        use_parallel: bool = False,
        n_jobs: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Density on the grid and the region of every cell (-1: none), as
        :func:`~carto_flow.flow_cartogram.density.compute_density_field_from_geometries` gives them.
        """
        if rasterization == "exact":
            return exact_density_of_rings(
                self.coords,
                self.ring_offsets,
                self._outline,
                self._geom_rings,
                values,
                self.density_areas(),
                grid,
                mean_density,
            )
        rho, mask = compute_density_field_from_geometries(
            self.geometries(),
            values,
            grid,
            mean_density,
            return_geometry_mask=True,
            use_parallel=use_parallel,
            n_jobs=n_jobs,
            rasterization=rasterization,
        )
        return rho, mask

    def coast_edges(self) -> tuple[NDArray, NDArray, NDArray]:
        """The edges of the rings as positions of their two ends and polygon, and which of them only one ring has.

        Returns ``(start, polygon, coast)``: edge ``i`` runs from vertex ``start[i]`` to ``start[i] + 1`` of
        :attr:`coords`.
        """
        layout = self.layout
        ring = np.repeat(np.arange(len(layout.ring_offsets) - 1), np.diff(layout.ring_offsets))
        start = np.flatnonzero(ring[:-1] == ring[1:])
        a, b = layout.vertex[start], layout.vertex[start + 1]
        key = np.minimum(a, b) * len(self.vertex_set.added_from) + np.maximum(a, b)
        _, edge, times = np.unique(key, return_inverse=True, return_counts=True)
        return start, layout.ring_polygon[ring[start]], times[edge] == 1

    def set_vertices(
        self, coords: NDArray, ring_offsets: NDArray, rounds: Sequence[InsertionRound | RemovalRound]
    ) -> None:
        """Change the vertex set: apply the insertions and removals of *rounds*, then place the vertices at *coords*.

        An inserted vertex is a point of the map on an edge between two points; the rings that insert at the same place
        of the same edge share it. It is marked with the input edge it lies on and where on it.
        """
        vertex_set = self.vertex_set
        vertex = vertex_set.layout.vertex
        added_from, added_to, added_at = vertex_set.added_from, vertex_set.added_to, vertex_set.added_at
        for round_ in rounds:
            if isinstance(round_, RemovalRound):
                vertex = vertex[round_.kept_index]
                continue
            grown = np.empty(len(vertex) + len(round_.new_index), dtype=np.int64)
            kept = np.ones(len(grown), dtype=bool)
            kept[round_.new_index] = False
            grown[kept] = vertex
            left, right = vertex[round_.left], vertex[round_.left + 1]
            fraction = np.broadcast_to(np.asarray(round_.fraction, dtype=float), left.shape)
            swap = left > right
            edge = np.where(swap, right, left) * len(added_from) + np.where(swap, left, right)
            t = np.round(np.where(swap, 1.0 - fraction, fraction), 12)
            # one point for every place (edge, fraction from its first point)
            order = np.lexsort((t, edge))
            new = np.ones(len(order), dtype=bool)
            new[1:] = (edge[order[1:]] != edge[order[:-1]]) | (t[order[1:]] != t[order[:-1]])
            point = np.empty(len(order), dtype=np.int64)
            point[order] = np.cumsum(new) - 1
            grown[round_.new_index] = len(added_from) + point
            first = order[new]
            a, b = np.divmod(edge[first], len(added_from))
            t = t[first]
            # the input edge of a new point is that of its end that was added itself, if one was
            added_a, added_b = added_from[a] >= 0, added_from[b] >= 0
            u = np.where(added_a, added_from[a], np.where(added_b, added_from[b], a))
            v = np.where(added_a, added_to[a], np.where(added_b, added_to[b], b))
            at_a = np.where(added_a, added_at[a], np.where(a == u, 0.0, 1.0))
            at_b = np.where(added_b, added_at[b], np.where(b == u, 0.0, 1.0))
            added_from = np.concatenate([added_from, u])
            added_to = np.concatenate([added_to, v])
            added_at = np.concatenate([added_at, (1.0 - t) * at_a + t * at_b])
            vertex = grown

        # number the points that are left; only added points can go
        used = np.zeros(len(added_from), dtype=bool)
        used[vertex] = True
        if not used.all():
            number = np.cumsum(used) - 1
            vertex = number[vertex]
            added_from = np.where(added_from >= 0, number[added_from], -1)[used]
            added_to = np.where(added_to >= 0, number[added_to], -1)[used]
            added_at = added_at[used]
        layout = replace(vertex_set.layout, vertex=vertex, ring_offsets=np.asarray(ring_offsets, dtype=np.int64))
        self._set_vertex_set(VertexSet(layout, added_from, added_to, added_at))
        self.coords = coords

    def restore_vertex_set(self, vertex_set: VertexSet, coords: NDArray) -> None:
        """Return to an earlier :attr:`vertex_set` of this morph, with the vertices at *coords*."""
        self._set_vertex_set(vertex_set)
        self.coords = coords
